#include "alive/launch_log.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <vector>

namespace caliper_alive {

namespace {

constexpr const char* kMiddleDot = " \xC2\xB7 ";
constexpr const char* kFirstLaunchBanner = "macOS is verifying PyTorch (first launch only)";

std::string to_lower_ascii(std::string_view input) {
    std::string out;
    out.reserve(input.size());
    for (unsigned char ch : input) {
        out.push_back(static_cast<char>(std::tolower(ch)));
    }
    return out;
}

std::string_view trim_ascii(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) {
        s.remove_prefix(1);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
        s.remove_suffix(1);
    }
    return s;
}

std::string device_warmup_label(std::string_view backend) {
    const std::string lower = to_lower_ascii(trim_ascii(backend));
    if (lower == "mps" || lower == "metal") return "MPS warm-up";
    if (lower == "cuda") return "CUDA warm-up";
    if (lower == "xpu") return "XPU warm-up";
    if (lower == "cpu") return "CPU warm-up";
    return "Device warm-up";
}

bool parse_i64(std::string_view token, std::int64_t* out) {
    if (token.empty() || !out) return false;
    std::int64_t val = 0;
    const char* begin = token.data();
    const char* end = token.data() + token.size();
    const auto res = std::from_chars(begin, end, val);
    if (res.ec != std::errc{} || res.ptr != end) return false;
    *out = val;
    return true;
}

bool parse_u64(std::string_view token, std::uint64_t* out) {
    if (token.empty() || !out) return false;
    std::uint64_t val = 0;
    const char* begin = token.data();
    const char* end = token.data() + token.size();
    const auto res = std::from_chars(begin, end, val);
    if (res.ec != std::errc{} || res.ptr != end) return false;
    *out = val;
    return true;
}

double diff_ns_to_seconds(std::int64_t end_ns, std::int64_t start_ns) {
    if (end_ns <= start_ns) return 0.0;
    const std::uint64_t delta =
        static_cast<std::uint64_t>(end_ns) - static_cast<std::uint64_t>(start_ns);
    return static_cast<double>(delta) * 1e-9;
}

bool item_has_first_launch_true(std::string_view item) {
    std::size_t pos = 0;
    while (pos < item.size()) {
        std::size_t sep = item.find_first_of(" ,;", pos);
        if (sep == std::string_view::npos) sep = item.size();
        const std::string_view tok = trim_ascii(item.substr(pos, sep - pos));
        if (tok == "first_launch=1" || tok == "first_launch=true") return true;
        pos = sep + 1;
    }
    return false;
}

bool parse_keyed_i64(std::string_view item, std::string_view key, std::int64_t* out) {
    std::size_t pos = 0;
    while (pos < item.size()) {
        std::size_t sep = item.find_first_of(" ,;", pos);
        if (sep == std::string_view::npos) sep = item.size();
        const std::string_view tok = trim_ascii(item.substr(pos, sep - pos));
        if (tok.size() > key.size() + 1 && tok.substr(0, key.size()) == key && tok[key.size()] == '=') {
            return parse_i64(tok.substr(key.size() + 1), out);
        }
        pos = sep + 1;
    }
    return false;
}

bool parse_program_count(std::string_view item, int* out) {
    std::int64_t value = 0;
    if (parse_keyed_i64(item, "count", &value) && value >= 0) {
        *out = static_cast<int>(std::min<std::int64_t>(value, std::numeric_limits<int>::max()));
        return true;
    }
    const std::string_view trimmed = trim_ascii(item);
    std::size_t digits_end = 0;
    while (digits_end < trimmed.size() && std::isdigit(static_cast<unsigned char>(trimmed[digits_end]))) {
        ++digits_end;
    }
    if (digits_end > 0 && parse_i64(trimmed.substr(0, digits_end), &value) && value >= 0) {
        *out = static_cast<int>(std::min<std::int64_t>(value, std::numeric_limits<int>::max()));
        return true;
    }
    return false;
}

}  // namespace

std::string format_elapsed_seconds(double seconds) {
    if (!std::isfinite(seconds) || seconds <= 0.0) return "0.0 s";
    constexpr double kMaxFormatSeconds = 1.0e12;
    if (seconds > kMaxFormatSeconds) seconds = kMaxFormatSeconds;
    const auto tenths = static_cast<std::int64_t>(std::llround(seconds * 10.0));
    return std::to_string(tenths / 10) + "." + std::to_string(tenths % 10) + " s";
}

double LaunchStageEntry::elapsed_seconds(std::int64_t now_ns) const {
    switch (state) {
        case LaunchStageState::pending:
            return 0.0;
        case LaunchStageState::active:
            if (start_ns <= 0 || now_ns <= start_ns) return 0.0;
            return diff_ns_to_seconds(now_ns, start_ns);
        case LaunchStageState::done:
        case LaunchStageState::failed:
            if (end_ns < start_ns) return 0.0;
            return diff_ns_to_seconds(end_ns, start_ns);
    }
    return 0.0;
}

std::string LaunchStageEntry::elapsed_text(std::int64_t now_ns) const {
    if (state == LaunchStageState::pending) return "";
    return format_elapsed_seconds(elapsed_seconds(now_ns));
}

LaunchLog::LaunchLog() { reset("MPS"); }

void LaunchLog::reset(std::string_view device_backend) {
    stages_ = {
        LaunchStageEntry{LaunchStageKey::python, LaunchStageState::pending, "Python", "", 0, 0},
        LaunchStageEntry{LaunchStageKey::pytorch_import, LaunchStageState::pending, "PyTorch import", "", 0, 0},
        LaunchStageEntry{LaunchStageKey::device_warmup, LaunchStageState::pending,
                         device_warmup_label(device_backend), "", 0, 0},
        LaunchStageEntry{LaunchStageKey::gpu_programs, LaunchStageState::pending, "GPU programs installed", "", 0, 0},
        LaunchStageEntry{LaunchStageKey::first_step, LaunchStageState::pending, "First step", "", 0, 0},
    };
    has_launch_ = false;
    first_step_arrived_ = false;
    ended_ = false;
    content_bar_dismissed_ = false;
    details_open_ = false;
    first_launch_torch_ = false;
    launch_start_ns_ = 0;
    launch_end_ns_ = 0;
    last_path_.clear();
    file_offset_ = 0;
    gpu_program_ids_.clear();
    gpu_program_count_ = 0;
    gpu_program_total_ = 0;
}

void LaunchLog::note_launch_started(std::int64_t start_ns, std::string_view device_backend) {
    reset(device_backend);
    has_launch_ = true;
    launch_start_ns_ = start_ns;
    LaunchStageEntry& py = stage_mut(LaunchStageKey::python);
    py.state = LaunchStageState::active;
    py.start_ns = start_ns;
    py.end_ns = 0;
}

void LaunchLog::note_host_python_started(std::int64_t now_ns) {
    has_launch_ = true;
    if (launch_start_ns_ == 0 && now_ns > 0) launch_start_ns_ = now_ns;
    LaunchStageEntry& py = stage_mut(LaunchStageKey::python);
    if (py.state == LaunchStageState::pending) {
        py.state = LaunchStageState::active;
        py.start_ns = now_ns;
    } else if (py.state == LaunchStageState::active && py.start_ns == 0) {
        py.start_ns = now_ns;
    }
}

void LaunchLog::note_launch_ended(std::int64_t now_ns, std::string_view detail) {
    if (!has_launch_ || first_step_arrived_ || ended_) return;
    for (auto& entry : stages_) {
        if (entry.state != LaunchStageState::active) continue;
        entry.state = LaunchStageState::failed;
        entry.end_ns = std::max({entry.start_ns, entry.end_ns, now_ns});
    }
    auto& first = stage_mut(LaunchStageKey::first_step);
    first.state = LaunchStageState::failed;
    first.start_ns = now_ns;
    first.end_ns = now_ns;
    first.detail = std::string(detail);
    launch_end_ns_ = std::max(launch_start_ns_, now_ns);
    ended_ = true;
    content_bar_dismissed_ = true;
}

void LaunchLog::close_active_earlier_stages(std::int64_t close_ns) {
    for (std::size_t i = 0; i < static_cast<std::size_t>(LaunchStageKey::first_step); ++i) {
        if (stages_[i].state == LaunchStageState::active) {
            stages_[i].state = LaunchStageState::done;
            stages_[i].end_ns = std::max({stages_[i].start_ns, stages_[i].end_ns, close_ns});
            if (stages_[i].key == LaunchStageKey::pytorch_import) {
                stages_[i].label = "PyTorch import";
                if (first_launch_torch_ && stages_[i].detail.empty()) {
                    stages_[i].detail = "verified (first launch)";
                }
            }
        }
    }
}

void LaunchLog::mark_first_step_arrived() {
    has_launch_ = true;
    if (!first_step_arrived_) {
        first_step_arrived_ = true;
        if (!details_open_) {
            content_bar_dismissed_ = true;
        }
    }
}

void LaunchLog::set_details_open(bool open) {
    details_open_ = open;
    if (!details_open_ && first_step_arrived_) {
        content_bar_dismissed_ = true;
    }
}

void LaunchLog::toggle_details() {
    set_details_open(!details_open_);
}

void LaunchLog::note_first_step_received(std::int64_t step, std::int64_t now_ns) {
    if (ended_) return;
    LaunchStageEntry& fs = stage_mut(LaunchStageKey::first_step);
    if (fs.state == LaunchStageState::done) {
        mark_first_step_arrived();
        return;
    }

    // Close any still-active earlier stage cleanly once the first step lands.
    close_active_earlier_stages(now_ns);

    std::int64_t prev_end = launch_start_ns_;
    for (std::size_t i = 0; i < static_cast<std::size_t>(LaunchStageKey::first_step); ++i) {
        if (stages_[i].state == LaunchStageState::done && stages_[i].end_ns > prev_end) {
            prev_end = stages_[i].end_ns;
        }
    }

    fs.state = LaunchStageState::done;
    fs.start_ns = (prev_end > 0 && prev_end <= now_ns) ? prev_end : now_ns;
    fs.end_ns = std::max(fs.start_ns, now_ns);
    if (step >= 0) fs.detail = "step " + std::to_string(step);
    launch_end_ns_ = std::max(launch_end_ns_, fs.end_ns);
    if (launch_start_ns_ == 0 && fs.start_ns > 0) launch_start_ns_ = fs.start_ns;
    mark_first_step_arrived();
}

void LaunchLog::note_first_step_arrived(std::int64_t now_ns, std::int64_t step) {
    note_first_step_received(step, now_ns);
}

void LaunchLog::set_gpu_program_counts(int installed, int total, std::int64_t now_ns) {
    const int clamped_installed = std::max(0, installed);
    const int clamped_total = std::max(0, total);
    gpu_program_count_ = clamped_installed;
    gpu_program_total_ = clamped_total;

    const bool any_pre_stage_started =
        stage(LaunchStageKey::python).state != LaunchStageState::pending ||
        stage(LaunchStageKey::pytorch_import).state != LaunchStageState::pending ||
        stage(LaunchStageKey::device_warmup).state != LaunchStageState::pending;
    const bool pre_attach_unfinished =
        any_pre_stage_started && stage(LaunchStageKey::device_warmup).state != LaunchStageState::done;

    LaunchStageEntry& gpu = stage_mut(LaunchStageKey::gpu_programs);
    gpu.label = "GPU programs installed";
    if (clamped_total > 0) {
        has_launch_ = true;
        if (clamped_installed < clamped_total) {
            if (gpu.state == LaunchStageState::pending &&
                (clamped_installed > 0 || !pre_attach_unfinished)) {
                gpu.state = LaunchStageState::active;
                if (now_ns > 0 && gpu.start_ns == 0) gpu.start_ns = now_ns;
            }
        } else if (gpu.state == LaunchStageState::active || gpu.state == LaunchStageState::pending) {
            gpu.state = LaunchStageState::done;
            if (now_ns > 0) {
                if (gpu.start_ns == 0) gpu.start_ns = now_ns;
                gpu.end_ns = std::max(gpu.start_ns, now_ns);
            }
        }
    }
    update_gpu_programs_detail();
}

LaunchStageEntry& LaunchLog::stage_mut(LaunchStageKey key) {
    return stages_[static_cast<std::size_t>(key)];
}

const LaunchStageEntry& LaunchLog::stage(LaunchStageKey key) const {
    return stages_[static_cast<std::size_t>(key)];
}

void LaunchLog::merge_span(LaunchStageEntry& entry, std::int64_t start_ns, std::int64_t end_ns) {
    if (entry.start_ns == 0 || (start_ns > 0 && start_ns < entry.start_ns)) {
        entry.start_ns = start_ns;
    }
    if (end_ns > entry.end_ns) {
        entry.end_ns = end_ns;
    }
    if (entry.end_ns < entry.start_ns) {
        entry.end_ns = entry.start_ns;
    }
}

void LaunchLog::update_gpu_programs_detail() {
    const int installed = std::max(gpu_program_count_, static_cast<int>(gpu_program_ids_.size()));
    LaunchStageEntry& gpu = stage_mut(LaunchStageKey::gpu_programs);
    if (gpu.state == LaunchStageState::pending && installed == 0) {
        gpu.detail.clear();
        return;
    }
    if (gpu_program_total_ > 0 && installed < gpu_program_total_ && gpu.state != LaunchStageState::done) {
        gpu.detail = std::to_string(installed) + " / " + std::to_string(gpu_program_total_);
        return;
    }
    const int count = (gpu_program_total_ > 0 && gpu.state == LaunchStageState::done)
                          ? std::max(installed, gpu_program_total_)
                          : installed;
    if (count > 0) {
        gpu.detail = (count == 1) ? "1 program" : (std::to_string(count) + " programs");
    }
}

void LaunchLog::note_timestamp(std::int64_t start_ns) {
    if (start_ns <= 0) return;
    if (launch_start_ns_ == 0 || start_ns < launch_start_ns_) {
        launch_start_ns_ = start_ns;
    }
}

bool LaunchLog::ingest_tsv_line(std::string_view line) {
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) {
        line.remove_suffix(1);
    }
    if (line.empty()) return false;

    std::array<std::string_view, 7> cols{};
    std::size_t col_idx = 0;
    std::size_t start = 0;
    while (col_idx < 7) {
        const std::size_t tab = line.find('\t', start);
        if (tab == std::string_view::npos) {
            cols[col_idx++] = line.substr(start);
            break;
        }
        cols[col_idx++] = line.substr(start, tab - start);
        start = tab + 1;
        if (col_idx == 7) {
            // More than 7 columns -> malformed M27 row.
            return false;
        }
    }
    if (col_idx != 7) return false;

    const std::string_view stage_name = cols[0];
    const std::string_view item = cols[1];
    std::int64_t start_ns = 0;
    std::int64_t end_ns = 0;
    std::int64_t step = -1;
    std::int64_t pid = 0;
    std::uint64_t tid = 0;
    if (stage_name.empty() || !parse_i64(cols[2], &start_ns) || !parse_i64(cols[3], &end_ns) ||
        !parse_i64(cols[4], &step) || !parse_i64(cols[5], &pid) || !parse_u64(cols[6], &tid)) {
        return false;
    }
    if (start_ns <= 0 || end_ns < start_ns) return false;

    if (first_step_arrived_ || ended_) {
        // Well-formed post-first-step M27 row (e.g. later WGSL compile/install/warmup during the run):
        // keep the completed launch record immutable while still reporting a valid 7-column TSV row.
        return true;
    }

    note_timestamp(start_ns);

    if (stage_name == "launch.python") {
        has_launch_ = true;
        LaunchStageEntry& py = stage_mut(LaunchStageKey::python);
        py.state = LaunchStageState::done;
        py.start_ns = (py.start_ns > 0 && py.start_ns < start_ns) ? py.start_ns : start_ns;
        py.end_ns = std::max(py.start_ns, end_ns);
        if (!item.empty() && item != "ready") py.detail = std::string(item);
        return true;
    }

    if (stage_name == "launch.torch_import.begin") {
        has_launch_ = true;
        LaunchStageEntry& py = stage_mut(LaunchStageKey::python);
        if (py.state == LaunchStageState::active) {
            py.state = LaunchStageState::done;
            py.end_ns = std::max(py.start_ns, start_ns);
        }
        LaunchStageEntry& torch_stage = stage_mut(LaunchStageKey::pytorch_import);
        if (torch_stage.state != LaunchStageState::done) {
            torch_stage.state = LaunchStageState::active;
            torch_stage.start_ns = start_ns;
            torch_stage.end_ns = 0;
            if (item_has_first_launch_true(item)) {
                first_launch_torch_ = true;
                torch_stage.label = kFirstLaunchBanner;
            } else {
                torch_stage.label = "PyTorch import";
            }
        }
        return true;
    }

    if (stage_name == "launch.torch_import") {
        has_launch_ = true;
        LaunchStageEntry& py = stage_mut(LaunchStageKey::python);
        if (py.state == LaunchStageState::active) {
            py.state = LaunchStageState::done;
            py.end_ns = std::max(py.start_ns, start_ns);
        }
        if (item_has_first_launch_true(item)) {
            first_launch_torch_ = true;
        }
        LaunchStageEntry& torch_stage = stage_mut(LaunchStageKey::pytorch_import);
        torch_stage.state = LaunchStageState::done;
        torch_stage.label = "PyTorch import";
        torch_stage.start_ns = start_ns;
        torch_stage.end_ns = end_ns;
        if (first_launch_torch_) {
            torch_stage.detail = "verified (first launch)";
        }
        return true;
    }

    if (stage_name == "launch.torch_import.failed") {
        has_launch_ = true;
        LaunchStageEntry& torch_stage = stage_mut(LaunchStageKey::pytorch_import);
        torch_stage.state = LaunchStageState::failed;
        torch_stage.label = "PyTorch import";
        torch_stage.start_ns = start_ns;
        torch_stage.end_ns = end_ns;
        torch_stage.detail = item.empty() ? "failed" : std::string(item);
        return true;
    }

    if (stage_name == "launch.device_warmup.begin") {
        has_launch_ = true;
        LaunchStageEntry& torch_stage = stage_mut(LaunchStageKey::pytorch_import);
        if (torch_stage.state == LaunchStageState::active) {
            torch_stage.state = LaunchStageState::done;
            torch_stage.label = "PyTorch import";
            torch_stage.end_ns = std::max(torch_stage.start_ns, start_ns);
        }
        LaunchStageEntry& warmup = stage_mut(LaunchStageKey::device_warmup);
        warmup.label = device_warmup_label(item);
        if (warmup.state != LaunchStageState::done) {
            warmup.state = LaunchStageState::active;
            warmup.start_ns = start_ns;
            warmup.end_ns = 0;
        }
        return true;
    }

    if (stage_name == "launch.device_warmup" || stage_name == "run.warmup") {
        has_launch_ = true;
        LaunchStageEntry& warmup = stage_mut(LaunchStageKey::device_warmup);
        if (stage_name == "launch.device_warmup" && !item.empty()) {
            warmup.label = device_warmup_label(item);
        }
        merge_span(warmup, start_ns, end_ns);
        warmup.state = LaunchStageState::done;
        return true;
    }

    if (stage_name == "launch.device_warmup.failed") {
        has_launch_ = true;
        LaunchStageEntry& warmup = stage_mut(LaunchStageKey::device_warmup);
        warmup.state = LaunchStageState::failed;
        warmup.start_ns = start_ns;
        warmup.end_ns = end_ns;
        warmup.detail = item.empty() ? "failed" : std::string(item);
        return true;
    }

    if (stage_name == "launch.gpu_programs") {
        has_launch_ = true;
        LaunchStageEntry& gpu = stage_mut(LaunchStageKey::gpu_programs);
        gpu.label = "GPU programs installed";
        merge_span(gpu, start_ns, end_ns);
        gpu.state = LaunchStageState::done;
        int parsed_count = 0;
        if (parse_program_count(item, &parsed_count)) {
            gpu_program_count_ = std::max(gpu_program_count_, parsed_count);
        }
        update_gpu_programs_detail();
        return true;
    }

    if (stage_name == "run.compile") {
        has_launch_ = true;
        LaunchStageEntry& gpu = stage_mut(LaunchStageKey::gpu_programs);
        gpu.label = "GPU programs installed";
        merge_span(gpu, start_ns, end_ns);
        if (gpu.state == LaunchStageState::pending) {
            gpu.state = LaunchStageState::active;
        }
        const std::string_view clean_id = trim_ascii(item);
        if (!clean_id.empty()) {
            gpu_program_ids_.emplace(clean_id);
        }
        update_gpu_programs_detail();
        return true;
    }

    if (stage_name == "run.install") {
        has_launch_ = true;
        LaunchStageEntry& gpu = stage_mut(LaunchStageKey::gpu_programs);
        gpu.label = "GPU programs installed";
        merge_span(gpu, start_ns, end_ns);
        gpu.state = LaunchStageState::done;
        const std::string_view clean_id = trim_ascii(item);
        if (!clean_id.empty()) {
            gpu_program_ids_.emplace(clean_id);
        }
        update_gpu_programs_detail();
        return true;
    }

    if (stage_name == "run.inventory") {
        has_launch_ = true;
        LaunchStageEntry& gpu = stage_mut(LaunchStageKey::gpu_programs);
        gpu.label = "GPU programs installed";
        merge_span(gpu, start_ns, end_ns);
        std::size_t pos = 0;
        while (pos < item.size()) {
            std::size_t comma = item.find(',', pos);
            if (comma == std::string_view::npos) comma = item.size();
            const std::string_view prog = trim_ascii(item.substr(pos, comma - pos));
            if (!prog.empty()) {
                gpu_program_ids_.emplace(prog);
            }
            pos = comma + 1;
        }
        if (!gpu_program_ids_.empty() || gpu_program_count_ > 0 || gpu.state == LaunchStageState::active) {
            gpu.state = LaunchStageState::done;
        }
        update_gpu_programs_detail();
        return true;
    }

    if (stage_name == "launch.first_step") {
        LaunchStageEntry& fs = stage_mut(LaunchStageKey::first_step);
        if (fs.state != LaunchStageState::done) {
            close_active_earlier_stages(start_ns);
            fs.state = LaunchStageState::done;
            fs.start_ns = start_ns;
            fs.end_ns = end_ns;
            std::int64_t step_num = step;
            if (step_num < 0) {
                parse_keyed_i64(item, "step", &step_num);
            }
            if (step_num >= 0) {
                fs.detail = "step " + std::to_string(step_num);
            }
            launch_end_ns_ = std::max(launch_end_ns_, end_ns);
        }
        mark_first_step_arrived();
        return true;
    }

    // Valid M27 row for another subsystem stage (e.g. run.cadence, view.ready).
    return true;
}

std::size_t LaunchLog::poll_load_log_file(const std::string& path, std::int64_t now_ns) {
    (void)now_ns;
    if (path.empty()) return 0;

    if (path != last_path_) {
        last_path_ = path;
        file_offset_ = 0;
    }

    std::ifstream stream(std::filesystem::u8path(path), std::ios::binary | std::ios::ate);
    if (!stream.is_open()) return 0;

    const std::ifstream::pos_type end_pos = stream.tellg();
    if (end_pos < 0) return 0;
    const auto file_size = static_cast<std::uint64_t>(end_pos);
    if (file_size < file_offset_) {
        file_offset_ = 0;
    }
    if (file_size == file_offset_) return 0;
    if (file_offset_ > static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max())) {
        return 0;
    }

    stream.seekg(static_cast<std::streamoff>(file_offset_), std::ios::beg);
    if (!stream.good()) return 0;

    constexpr std::size_t kChunkBytes = 64 * 1024;
    constexpr std::size_t kMaxLineBytes = 1024 * 1024;
    std::array<char, kChunkBytes> chunk{};
    std::string pending;
    std::uint64_t remaining = file_size - file_offset_;
    std::uint64_t consumed_bytes = 0;
    std::size_t ingested_lines = 0;
    bool skipping_oversized_line = false;
    std::uint64_t skipped_bytes = 0;

    while (remaining > 0) {
        const std::size_t to_read = static_cast<std::size_t>(
            std::min<std::uint64_t>(remaining, static_cast<std::uint64_t>(kChunkBytes)));
        stream.read(chunk.data(), static_cast<std::streamsize>(to_read));
        const auto bytes_read = static_cast<std::size_t>(stream.gcount());
        if (bytes_read == 0) break;
        remaining -= static_cast<std::uint64_t>(bytes_read);

        std::size_t pos = 0;
        while (pos < bytes_read) {
            const void* nl_ptr = std::memchr(chunk.data() + pos, '\n', bytes_read - pos);
            if (!nl_ptr) {
                const std::size_t tail = bytes_read - pos;
                if (skipping_oversized_line) {
                    skipped_bytes += static_cast<std::uint64_t>(tail);
                } else if (pending.size() + tail > kMaxLineBytes) {
                    skipping_oversized_line = true;
                    skipped_bytes = static_cast<std::uint64_t>(pending.size() + tail);
                    pending.clear();
                } else {
                    pending.append(chunk.data() + pos, tail);
                }
                break;
            }
            const std::size_t nl_offset =
                static_cast<std::size_t>(static_cast<const char*>(nl_ptr) - chunk.data());
            const std::size_t seg_len = nl_offset - pos;
            if (skipping_oversized_line) {
                consumed_bytes += skipped_bytes + static_cast<std::uint64_t>(seg_len + 1);
                skipping_oversized_line = false;
                skipped_bytes = 0;
            } else if (pending.empty()) {
                const std::string_view line(chunk.data() + pos, seg_len);
                if (ingest_tsv_line(line)) {
                    ++ingested_lines;
                }
                consumed_bytes += static_cast<std::uint64_t>(seg_len + 1);
            } else {
                const std::size_t prev_pending = pending.size();
                if (prev_pending + seg_len <= kMaxLineBytes) {
                    pending.append(chunk.data() + pos, seg_len);
                    if (ingest_tsv_line(pending)) {
                        ++ingested_lines;
                    }
                }
                consumed_bytes += static_cast<std::uint64_t>(prev_pending + seg_len + 1);
                pending.clear();
            }
            pos = nl_offset + 1;
        }
    }

    file_offset_ += consumed_bytes;
    return ingested_lines;
}

bool LaunchLog::first_launch_scan_active() const {
    return first_launch_torch_ && stage(LaunchStageKey::pytorch_import).state == LaunchStageState::active;
}

bool LaunchLog::complete() const {
    return stage(LaunchStageKey::first_step).state == LaunchStageState::done;
}

double LaunchLog::total_elapsed_seconds(std::int64_t now_ns) const {
    if (complete() || ended_) {
        if (launch_start_ns_ > 0 && launch_end_ns_ >= launch_start_ns_) {
            return diff_ns_to_seconds(launch_end_ns_, launch_start_ns_);
        }
        double sum = 0.0;
        for (const auto& entry : stages_) {
            sum += entry.elapsed_seconds(now_ns);
        }
        return sum;
    }
    if (launch_start_ns_ > 0 && now_ns > launch_start_ns_) {
        return diff_ns_to_seconds(now_ns, launch_start_ns_);
    }
    return 0.0;
}

std::string LaunchLog::active_stage_label() const {
    if (complete()) {
        return "First step";
    }
    if (first_launch_scan_active()) {
        return std::string(kFirstLaunchBanner);
    }
    for (auto it = stages_.rbegin(); it != stages_.rend(); ++it) {
        if (it->state == LaunchStageState::failed) return it->label;
    }
    for (auto it = stages_.rbegin(); it != stages_.rend(); ++it) {
        if (it->state == LaunchStageState::active) return it->label;
    }
    for (auto it = stages_.rbegin(); it != stages_.rend(); ++it) {
        if (it->state == LaunchStageState::done) return it->label;
    }
    return "";
}

std::string LaunchLog::one_line_summary(std::int64_t now_ns) const {
    if (complete()) {
        return "First step ready" + std::string(kMiddleDot) +
               format_elapsed_seconds(total_elapsed_seconds(now_ns));
    }
    if (ended_) {
        return "Launch ended" + std::string(kMiddleDot) + format_elapsed_seconds(total_elapsed_seconds(now_ns));
    }

    if (first_launch_scan_active()) {
        const LaunchStageEntry& torch_stage = stage(LaunchStageKey::pytorch_import);
        return std::string(kFirstLaunchBanner) + kMiddleDot + torch_stage.elapsed_text(now_ns);
    }

    for (auto it = stages_.rbegin(); it != stages_.rend(); ++it) {
        if (it->state == LaunchStageState::failed) {
            return it->label + " failed" + kMiddleDot + it->elapsed_text(now_ns);
        }
    }

    for (auto it = stages_.rbegin(); it != stages_.rend(); ++it) {
        if (it->state == LaunchStageState::active) {
            return it->label + kMiddleDot + it->elapsed_text(now_ns);
        }
    }

    for (auto it = stages_.rbegin(); it != stages_.rend(); ++it) {
        if (it->state == LaunchStageState::done) {
            return it->label + kMiddleDot + it->elapsed_text(now_ns);
        }
    }

    return "";
}

}  // namespace caliper_alive
