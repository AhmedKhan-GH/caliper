#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <set>
#include <string>
#include <string_view>

namespace caliper_alive {

enum class LaunchStageKey {
    python = 0,
    pytorch_import = 1,
    device_warmup = 2,
    gpu_programs = 3,
    first_step = 4,
};

enum class LaunchStageState {
    pending,
    active,
    done,
    failed,
};

std::string format_elapsed_seconds(double seconds);

struct LaunchStageEntry {
    LaunchStageKey key = LaunchStageKey::python;
    LaunchStageState state = LaunchStageState::pending;
    std::string label;
    std::string detail;
    std::int64_t start_ns = 0;
    std::int64_t end_ns = 0;

    double elapsed_seconds(std::int64_t now_ns) const;
    std::string elapsed_text(std::int64_t now_ns) const;
};

class LaunchLog {
public:
    static constexpr std::size_t kStageCount = 5;

    LaunchLog();

    void reset(std::string_view device_backend = "MPS");
    void note_launch_started(std::int64_t start_ns, std::string_view device_backend = "MPS");
    void note_host_python_started(std::int64_t now_ns);
    void note_first_step_received(std::int64_t step, std::int64_t now_ns);

    bool ingest_tsv_line(std::string_view line);
    std::size_t poll_load_log_file(const std::string& path, std::int64_t now_ns = 0);

    std::string one_line_summary(std::int64_t now_ns) const;
    double total_elapsed_seconds(std::int64_t now_ns) const;

    const std::array<LaunchStageEntry, kStageCount>& stages() const { return stages_; }
    const LaunchStageEntry& stage(LaunchStageKey key) const;

    bool details_open() const { return details_open_; }
    void set_details_open(bool open) { details_open_ = open; }
    void toggle_details() { details_open_ = !details_open_; }

    bool first_launch_torch() const { return first_launch_torch_; }
    bool first_launch_scan_active() const;
    bool complete() const;
    std::int64_t launch_start_ns() const { return launch_start_ns_; }
    std::uint64_t file_offset() const { return file_offset_; }

private:
    LaunchStageEntry& stage_mut(LaunchStageKey key);
    void close_active_earlier_stages(std::int64_t close_ns);
    void merge_span(LaunchStageEntry& entry, std::int64_t start_ns, std::int64_t end_ns);
    void update_gpu_programs_detail();
    void note_timestamp(std::int64_t start_ns);

    std::array<LaunchStageEntry, kStageCount> stages_;
    bool details_open_ = false;
    bool first_launch_torch_ = false;
    std::int64_t launch_start_ns_ = 0;
    std::int64_t launch_end_ns_ = 0;
    std::string last_path_;
    std::uint64_t file_offset_ = 0;
    std::set<std::string> gpu_program_ids_;
    int gpu_program_count_ = 0;
};

}  // namespace caliper_alive
