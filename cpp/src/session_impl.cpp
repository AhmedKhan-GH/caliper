// session_impl.cpp: core SessionImpl and public C++ API definitions for caliper_cpp.
#include "session_impl.h"

#include "audio/audio_gate.h"
#include "caliper/live_net.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <process.h>
#else
#  include <cerrno>
#  include <cstdio>
#  include <fcntl.h>
#  include <unistd.h>
#endif
#if defined(__APPLE__)
#  include <stdlib.h>
#endif

namespace caliper {

namespace detail {

using caliper_net::ConnId;
using caliper_net::Json;
using caliper_net::NetSender;
using caliper_net::SharedBytes;
namespace wire = caliper_net::wire;

namespace {

constexpr int kWaitConnectedPollMs = 10;

static_assert(kAudioMinSampleRateHz == static_cast<int>(CALIPER_NET_AUDIO_MIN_RATE_HZ));
static_assert(kAudioMaxSampleRateHz == static_cast<int>(CALIPER_NET_AUDIO_MAX_RATE_HZ));
static_assert(kAudioMaxChannels == static_cast<int>(CALIPER_NET_AUDIO_MAX_CHANNELS));
static_assert(kAudioMaxFrames == static_cast<size_t>(CALIPER_NET_AUDIO_MAX_FRAMES));
static_assert(kAudioMaxBytes == static_cast<size_t>(CALIPER_NET_RESOURCE_MAX_BYTES));
static_assert(kViewNameMaxBytes == static_cast<size_t>(CALIPER_NET_NAME_MAX));

void validate_audio_meta(const std::string& name, int sample_rate, const AudioOptions& opts, int64_t frames,
                         int64_t channels) {
    if (!valid_view_name(name) || name.find("##") != std::string::npos ||
        name.find('\0') != std::string::npos) {
        throw std::invalid_argument("invalid audio view name: '" + name + "'");
    }
    if (sample_rate < static_cast<int>(CALIPER_NET_AUDIO_MIN_RATE_HZ) ||
        sample_rate > static_cast<int>(CALIPER_NET_AUDIO_MAX_RATE_HZ)) {
        throw std::invalid_argument("audio sample_rate must be between 8000 and 192000 Hz");
    }
    if (opts.rate_hz.has_value() && (!std::isfinite(*opts.rate_hz) || *opts.rate_hz < 0.0)) {
        throw std::invalid_argument("audio rate_hz must be finite and non-negative");
    }
    if (frames < 1) {
        throw std::invalid_argument("audio samples must contain at least one frame");
    }
    if (channels < 1 || channels > static_cast<int64_t>(CALIPER_NET_AUDIO_MAX_CHANNELS)) {
        throw std::invalid_argument("audio channels must be 1 (mono) or 2 (stereo)");
    }
    if (static_cast<uint64_t>(frames) > CALIPER_NET_AUDIO_MAX_FRAMES ||
        static_cast<uint64_t>(frames) * static_cast<uint64_t>(channels) * sizeof(float) >
            CALIPER_NET_RESOURCE_MAX_BYTES) {
        throw std::invalid_argument("audio payload exceeds maximum frame byte limit");
    }
}

void validate_audio_tensor_meta(const std::string& name, const TensorView& samples, int sample_rate,
                                const AudioOptions& opts, int64_t* out_frames, int64_t* out_channels) {
    if (samples.dtype != DType::F32 && samples.dtype != DType::F16 && samples.dtype != DType::BF16) {
        throw std::invalid_argument("audio samples must use a floating-point dtype (f32, f16, or bf16)");
    }
    int64_t frames = 0;
    int64_t channels = 0;
    if (samples.shape.size() == 1) {
        frames = samples.shape[0];
        channels = 1;
    } else if (samples.shape.size() == 2) {
        frames = samples.shape[0];
        channels = samples.shape[1];
        if (frames <= 0 || channels <= 0) {
            throw std::invalid_argument("audio samples must have positive shape");
        }
        if (channels != 1 && channels != 2) {
            if ((frames == 1 || frames == 2) && channels > 2) {
                throw std::invalid_argument(
                    "audio samples use frames-first [frames, channels] layout; transpose channels-first "
                    "input before calling audio()");
            }
            throw std::invalid_argument("audio channels must be 1 (mono) or 2 (stereo)");
        }
    } else {
        throw std::invalid_argument("audio samples must be 1-D [frames] or 2-D [frames, channels]");
    }
    if (samples.device.is_cpu() && samples.data == nullptr) {
        throw std::invalid_argument("audio CPU TensorView has null data pointer");
    }
    validate_audio_meta(name, sample_rate, opts, frames, channels);
    *out_frames = frames;
    *out_channels = channels;
}
constexpr int kSceneDrainPollMs = 4;

uint64_t process_pid() {
#if defined(_WIN32)
    return static_cast<uint64_t>(_getpid());
#else
    return static_cast<uint64_t>(getpid());
#endif
}

std::string read_env_var(const char* name) {
#if defined(_WIN32)
    char* value = nullptr;
    size_t len = 0;
    if (_dupenv_s(&value, &len, name) != 0 || !value) return {};
    std::string out(value);
    std::free(value);
    return out;
#else
    const char* value = std::getenv(name);
    return value ? std::string(value) : std::string();
#endif
}

void fill_random_bytes(uint8_t* dst, size_t n) {
#if defined(__APPLE__)
    arc4random_buf(dst, n);
#else
    std::random_device rd;
    for (size_t i = 0; i < n; ++i) dst[i] = static_cast<uint8_t>(rd());
#endif
}

std::string random_hex_str(size_t nbytes) {
    std::vector<uint8_t> buf(nbytes);
    fill_random_bytes(buf.data(), buf.size());
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(nbytes * 2);
    for (uint8_t b : buf) {
        out.push_back(kHex[(b >> 4) & 0x0Fu]);
        out.push_back(kHex[b & 0x0Fu]);
    }
    return out;
}

void write_run_link_file_if_set(const std::string& serve_url) {
    if (serve_url.empty()) return;
    const std::string link_path = read_env_var("CALIPER_RUN_LINK_FILE");
    if (link_path.empty()) return;
    namespace fs = std::filesystem;
    try {
        const fs::path target = fs::u8path(link_path);
        if (target.has_parent_path()) {
            std::error_code ec;
            fs::create_directories(target.parent_path(), ec);
        }
        const std::string line = serve_url + "\n";
        const std::string base = target.filename().u8string();
        static std::mutex link_mu;
        std::lock_guard<std::mutex> lk(link_mu);
#if defined(_WIN32)
        for (int attempt = 0; attempt < 8; ++attempt) {
            const std::string tmp_name =
                "." + base + ".tmp." + std::to_string(process_pid()) + "." + random_hex_str(8);
            const fs::path tmp = target.has_parent_path()
                                     ? (target.parent_path() / fs::u8path(tmp_name))
                                     : fs::u8path(tmp_name);
            std::error_code ec;
            if (fs::exists(tmp, ec)) continue;
            {
                std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
                if (!out) return;
                out.write(line.data(), static_cast<std::streamsize>(line.size()));
                out.flush();
                if (!out.good()) {
                    out.close();
                    fs::remove(tmp, ec);
                    return;
                }
            }
            const std::wstring tmp_w = tmp.wstring();
            const std::wstring target_w = target.wstring();
            bool moved = false;
            for (int retry = 0; retry < 5; ++retry) {
                if (MoveFileExW(tmp_w.c_str(), target_w.c_str(), MOVEFILE_REPLACE_EXISTING) != 0) {
                    moved = true;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            if (!moved) {
                fs::remove(tmp, ec);
            }
            return;
        }
#else
        int fd = -1;
        std::string tmp_str;
        int flags = O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW;
#  ifdef O_CLOEXEC
        flags |= O_CLOEXEC;
#  endif
        for (int attempt = 0; attempt < 8; ++attempt) {
            const std::string tmp_name =
                "." + base + ".tmp." + std::to_string(process_pid()) + "." + random_hex_str(8);
            const fs::path tmp = target.has_parent_path()
                                     ? (target.parent_path() / fs::u8path(tmp_name))
                                     : fs::u8path(tmp_name);
            tmp_str = tmp.string();
            fd = ::open(tmp_str.c_str(), flags, 0600);
            if (fd >= 0) break;
            if (errno != EEXIST) return;
        }
        if (fd < 0) return;

        size_t written = 0;
        bool ok = true;
        while (written < line.size()) {
            const ssize_t n = ::write(fd, line.data() + written, line.size() - written);
            if (n < 0) {
                if (errno == EINTR) continue;
                ok = false;
                break;
            }
            written += static_cast<size_t>(n);
        }
        const int close_rc = ::close(fd);
        if (!ok || close_rc != 0) {
            ::unlink(tmp_str.c_str());
            return;
        }
        const std::string target_str = target.string();
        if (::rename(tmp_str.c_str(), target_str.c_str()) != 0) {
            ::unlink(tmp_str.c_str());
        }
#endif
    } catch (...) {
    }
}

std::string normalize_hub_url(const std::string& raw, const std::string& token_opt) {
    std::string url = raw;
    if (url.compare(0, 7, "http://") == 0) {
        url = "ws://" + url.substr(7);
    } else if (url.compare(0, 8, "https://") == 0) {
        url = "wss://" + url.substr(8);
    }
    const size_t scheme_end = url.find("://");
    if (scheme_end == std::string::npos) {
        throw std::invalid_argument("connect: expected ws:// or http:// URL, got '" + raw + "'");
    }
    const size_t auth_start = scheme_end + 3;
    const size_t qpos = url.find('?', auth_start);
    const size_t path_pos = url.find('/', auth_start);
    std::string base = qpos == std::string::npos ? url : url.substr(0, qpos);
    std::string query = qpos == std::string::npos ? std::string() : url.substr(qpos + 1);

    if (path_pos == std::string::npos || path_pos > base.size()) {
        base += CALIPER_NET_PATH;
    } else if (path_pos == base.size() - 1) {
        base.pop_back();
        base += CALIPER_NET_PATH;
    }
    if (!token_opt.empty()) {
        const std::string key = std::string(CALIPER_NET_TOKEN_PARAM) + "=";
        const bool has_tok = query.compare(0, key.size(), key) == 0 ||
                             query.find("&" + key) != std::string::npos;
        if (!has_tok) {
            if (!query.empty()) query += "&";
            query += key + token_opt;
        }
    }
    return query.empty() ? base : base + "?" + query;
}

std::vector<std::tuple<std::string, std::string, std::string>> scan_assets_dir(const std::string& dir) {
    std::vector<std::tuple<std::string, std::string, std::string>> out;
    if (dir.empty()) return out;
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return out;
    auto mime_for = [](const std::string& ext) -> std::string {
        if (ext == ".html") return "text/html; charset=utf-8";
        if (ext == ".js" || ext == ".mjs") return "application/javascript; charset=utf-8";
        if (ext == ".css") return "text/css; charset=utf-8";
        if (ext == ".svg") return "image/svg+xml";
        if (ext == ".png") return "image/png";
        if (ext == ".json") return "application/json; charset=utf-8";
        if (ext == ".wasm") return "application/wasm";
        return "application/octet-stream";
    };
    for (const auto& entry : fs::recursive_directory_iterator(dir, ec)) {
        if (ec || !entry.is_regular_file(ec)) continue;
        fs::path rel = fs::relative(entry.path(), dir, ec);
        if (ec) continue;
        std::string key = rel.generic_string();
        out.emplace_back(std::move(key), mime_for(entry.path().extension().string()), entry.path().string());
    }
    return out;
}

// True when a local session shows this source of an offer. That is the source
// of the default data view. On Linux, an offer without one shows its first
// source, as a request without a source name does. The offer itself stays as
// the program gave it, so the view list on the network does not change.
bool local_selects(const OfferDesc& offer, const std::string& source) {
    const Json* def = offer.default_view.find("source");
    if (def && def->is_string()) return def->as_string() == source;
#ifdef __linux__
    return !offer.sources.empty() && offer.sources.front().name == source;
#else
    return false;
#endif
}

bool offers_equal(const OfferDesc& a, const OfferDesc& b) {
    if (a.name != b.name || a.kind != b.kind || a.sources.size() != b.sources.size()) return false;
    for (size_t i = 0; i < a.sources.size(); ++i) {
        if (a.sources[i].name != b.sources[i].name || a.sources[i].dtype != b.sources[i].dtype ||
            a.sources[i].dims != b.sources[i].dims || a.sources[i].sizes != b.sources[i].sizes) {
            return false;
        }
    }
    return a.default_view.dump() == b.default_view.dump();
}

bool rate_limited(const ViewRecord& view, std::optional<double> rate_hz, uint64_t now) {
    const double rate = rate_hz.value_or(view.rate_hz);
    if (view.seq == 0 || !(rate > 0.0)) return false;
    const uint64_t elapsed = now - std::min(now, view.last_emit_ns);
    return static_cast<double>(elapsed) < std::floor(1e9 / rate);
}

}  // namespace

uint64_t SessionImpl::mono_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

uint64_t SessionImpl::wall_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch())
            .count());
}

uint64_t SessionImpl::wall_ms() { return wall_ns() / 1000000ull; }

std::string SessionImpl::random_hex(size_t bytes) {
    std::vector<uint8_t> raw(bytes);
    fill_random_bytes(raw.data(), raw.size());
    static const char kHex[] = "0123456789abcdef";
    std::string s;
    s.reserve(bytes * 2);
    for (uint8_t b : raw) {
        s.push_back(kHex[b >> 4]);
        s.push_back(kHex[b & 0x0Fu]);
    }
    return s;
}

TensorView SessionImpl::copy_cpu_owned(const TensorView& cpu) {
    const int64_t n = cpu.numel();
    const size_t esz = dtype_size(cpu.dtype);
    const size_t total = n > 0 ? static_cast<size_t>(n) * esz : 0;
    auto buf = std::make_shared<std::vector<uint8_t>>(total);
    if (total > 0 && cpu.data) {
        const auto* base = static_cast<const uint8_t*>(cpu.data) + cpu.byte_offset;
        if (cpu.is_contiguous()) {
            std::memcpy(buf->data(), base, total);
        } else {
            const auto strides = effective_strides(cpu);
            const size_t nd = cpu.shape.size();
            std::vector<int64_t> idx(nd, 0);
            uint8_t* dst = buf->data();
            for (int64_t k = 0; k < n; ++k) {
                int64_t elem_off = 0;
                for (size_t d = 0; d < nd; ++d) elem_off += idx[d] * strides[d];
                std::memcpy(dst + static_cast<size_t>(k) * esz, base + elem_off * static_cast<int64_t>(esz), esz);
                for (size_t d = nd; d-- > 0;) {
                    if (++idx[d] < cpu.shape[d]) break;
                    idx[d] = 0;
                }
            }
        }
    }
    return TensorView::from_cpu(buf->empty() ? nullptr : buf->data(), cpu.dtype, cpu.shape, {}, buf);
}

SessionImpl::SessionImpl()
    : session_id_("clp-" + std::to_string(process_pid()) + "-" + random_hex(4)),
      start_unix_ms_(wall_ms()) {}

SessionImpl::~SessionImpl() { close(); }

void SessionImpl::init_hooks() {
    std::weak_ptr<SessionImpl> weak = shared_from_this();

    ControlsTransportHooks ch;
    ch.has_transport = [weak]() -> bool {
        auto self = weak.lock();
        if (!self) return false;
        std::lock_guard<std::mutex> lk(self->mu_);
        if (!self->net_) return false;
        if (self->net_->listening()) return true;
        const auto upstream = self->net_->upstream();
        return upstream.state == "connecting" || upstream.state == "connected" || upstream.state == "waiting";
    };
    ch.controllers_count = [weak]() -> int {
        auto self = weak.lock();
        if (!self) return 0;
        std::lock_guard<std::mutex> lk(self->mu_);
        return self->net_ ? self->net_->controllers_count() : 0;
    };
    ch.peer_may_control = [weak](ConnId c) -> bool {
        auto self = weak.lock();
        if (!self) return false;
        std::lock_guard<std::mutex> lk(self->mu_);
        return self->net_ && self->net_->peer_may_control(c);
    };
    ch.data_wait_begin = [weak]() {
        if (auto self = weak.lock()) {
            std::lock_guard<std::mutex> lk(self->mu_);
            if (self->net_) self->net_->begin_data_wait();
        }
    };
    ch.data_pending = [weak]() -> bool {
        auto self = weak.lock();
        if (!self) return false;
        std::lock_guard<std::mutex> lk(self->mu_);
        return self->net_ && (self->deferred_snapshot_active_ || !self->deferred_snaps_.empty() ||
                              self->net_->data_pending(/*ordered=*/true));
    };
    ch.data_wait_done = [weak]() {
        if (auto self = weak.lock()) {
            std::lock_guard<std::mutex> lk(self->mu_);
            if (self->net_) self->net_->reset_data_wait();
        }
    };
    ch.reply = [weak](ConnId c, const wire::Message& m) {
        auto self = weak.lock();
        if (!self) return;
        std::lock_guard<std::mutex> lk(self->mu_);
        if (self->net_) self->net_->send_message(c, m);
    };
    ch.broadcast = [weak](const wire::Message& m, const std::string& cap) {
        auto self = weak.lock();
        if (!self) return;
        std::lock_guard<std::mutex> lk(self->mu_);
        if (self->net_) self->net_->broadcast_message(m, cap, /*after_views=*/true);
    };
    ch.views_changed = [weak]() {
        if (auto self = weak.lock()) self->sync_views();
    };
    controls_->set_hooks(std::move(ch));

    ProgramCallbacks pc;
    pc.publish_view = [weak](const std::string& view_name, const TensorView& tv) {
        if (auto self = weak.lock()) {
            ShowOptions so;
            so.rate_hz = 0.0;
            self->show(tv, view_name, so);
        }
    };
    pc.remove_view = [weak](const std::string& view_name) {
        if (auto self = weak.lock()) self->remove(view_name);
    };
    pc.publish_geometry = [weak](const std::string& scene_name, const std::string& entity,
                                 const std::string& part, const TensorView& positions,
                                 const std::optional<TensorView>& colors,
                                 const std::optional<TensorView>& values,
                                 const std::optional<TensorView>& radii, const std::string& cmap,
                                 std::optional<double> vmin, std::optional<double> vmax) {
        auto self = weak.lock();
        if (!self) return;
        SceneOptions so;
        so.is_3d = true;
        self->scene(scene_name, so);
        if (part == CALIPER_NET_PART_LINES) {
            SceneLinesOptions lo;
            lo.colors = colors;
            lo.values = values;
            lo.cmap = cmap;
            lo.vmin = vmin;
            lo.vmax = vmax;
            lo.rate_hz = 0.0;
            self->scene_lines(scene_name, entity, positions, lo);
        } else {
            ScenePointsOptions po;
            po.colors = colors;
            po.values = values;
            po.radii = radii;
            po.cmap = cmap;
            po.vmin = vmin;
            po.vmax = vmax;
            po.rate_hz = 0.0;
            self->scene_points(scene_name, entity, positions, po);
        }
    };
    pc.clear_geometry = [weak](const std::string& scene_name, const std::string& entity) {
        if (auto self = weak.lock()) self->scene_clear(scene_name, entity, true, false);
    };
    pc.send_peer = [weak](ConnId c, const wire::Message& m) {
        auto self = weak.lock();
        if (!self) return;
        std::lock_guard<std::mutex> lk(self->mu_);
        if (self->net_) self->net_->send_message(c, m);
    };
    pc.broadcast = [weak](const wire::Message& m, const std::string& cap) {
        auto self = weak.lock();
        if (!self) return;
        std::lock_guard<std::mutex> lk(self->mu_);
        if (self->net_) self->net_->broadcast_message(m, cap, /*after_views=*/true);
    };
    pc.broadcast_frame = [weak](const SharedBytes& f, const std::string& cap) {
        auto self = weak.lock();
        if (!self || !f) return;
        std::lock_guard<std::mutex> lk(self->mu_);
        if (self->net_) self->net_->broadcast_bytes(f->data(), f->size(), cap, /*after_views=*/false, /*scene=*/false);
    };
    pc.peer_may_control = [weak](ConnId c) -> bool {
        auto self = weak.lock();
        if (!self) return false;
        std::lock_guard<std::mutex> lk(self->mu_);
        return self->net_ && self->net_->peer_may_control(c);
    };
    pc.current_step = [weak]() -> int64_t {
        auto self = weak.lock();
        return self ? self->controls_->current_step() : 0;
    };
    programs_.set_callbacks(std::move(pc));
}

std::string SessionImpl::build_identity_json_locked() const {
    wire::Identity id;
    id.id = session_id_;
    id.script = script_;
    id.pid = process_pid();
    id.start_unix_ms = start_unix_ms_;
    return id.to_json().dump();
}

std::string SessionImpl::build_software_json() const {
    Json sw = Json::object();
    sw.set("name", "caliper-cpp");
    sw.set("version", "0.1.0");
    return sw.dump();
}

std::function<const void*(void*)> SessionImpl::mtl_contents_fn() const {
    return [this](void* buf) -> const void* { return programs_.mtl_buffer_contents_if_loaded(buf); };
}

void SessionImpl::open_local(const LocalOptions& opts) {
    std::lock_guard<std::mutex> lk(mu_);
    ++local_gen_;
    local_.open(opts);
}

// Neither close call waits for the device. The local client keeps each pending
// slot write until a query proves its completion, and waits only at shutdown.
void SessionImpl::close_local() {
    std::lock_guard<std::mutex> lk(mu_);
    ++local_gen_;
    local_.close();
}

SessionImpl::CallEpoch SessionImpl::InitialViewCall::capture_locked(const ViewRecord* view) {
    if (view) return {session.local_gen_, view->epoch};
    auto [it, inserted] = session.initial_views_.try_emplace(name);
    if (inserted) it->second.epoch = session.next_epoch_++;
    ++it->second.callers;
    epoch = it->second.epoch;
    return {session.local_gen_, epoch};
}

SessionImpl::InitialViewCall::~InitialViewCall() {
    if (epoch == 0) return;
    std::lock_guard<std::mutex> lk(session.mu_);
    const auto it = session.initial_views_.find(name);
    if (it != session.initial_views_.end() && it->second.epoch == epoch && --it->second.callers == 0)
        session.initial_views_.erase(it);
}

SessionImpl::CallEpoch SessionImpl::call_epoch_locked(const std::string& name) const {
    const auto it = views_.find(name);
    if (it != views_.end()) return {local_gen_, it->second.epoch};
    const auto initial = initial_views_.find(name);
    return {local_gen_, initial == initial_views_.end() ? 0 : initial->second.epoch};
}

bool SessionImpl::call_current_locked(const std::string& name, const CallEpoch& call) const {
    const auto now = call_epoch_locked(name);
    return now.local == call.local && now.view == call.view;
}

bool SessionImpl::local_open() const {
    std::lock_guard<std::mutex> lk(mu_);
    return local_.is_open();
}

bool SessionImpl::local_attached() const {
    std::lock_guard<std::mutex> lk(mu_);
    return local_.attached();
}

std::string SessionImpl::local_session() const {
    std::lock_guard<std::mutex> lk(mu_);
    return local_.session();
}

std::string SessionImpl::local_session_file() const {
    std::lock_guard<std::mutex> lk(mu_);
    return local_.session_file();
}

void SessionImpl::ensure_net_started_locked(int listen_port, const std::string& assets_dir,
                                            int max_connections, size_t series_retain) {
    if (net_) return;
    if (token_.empty()) token_ = random_hex(16);
    series_retain_ = std::max<size_t>(series_retain, CALIPER_NET_SERIES_RETAIN_MIN);
    auto assets = scan_assets_dir(assets_dir);
    net_ = std::make_unique<NetSender>(listen_port, token_, build_identity_json_locked(), build_software_json(),
                                       std::move(assets), max_connections, series_retain_,
                                       CALIPER_NET_HANDSHAKE_TIMEOUT_MS, CALIPER_NET_PING_INTERVAL_MS,
                                       CALIPER_NET_PONG_TIMEOUT_MS);
    net_->enable_controls(allow_control_);
    net_->enable_programs(programs_enabled_);
    net_->enable_interventions(interventions_enabled_);
    net_->enable_audio(effective_audio_locked());
    pump_stop_.store(false, std::memory_order_release);
    std::weak_ptr<SessionImpl> weak = shared_from_this();
    pump_thread_ = std::thread([weak]() { SessionImpl::pump_loop_entry(weak); });
}

void SessionImpl::serve(const ServeOptions& opts) {
    std::string serve_url;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!opts.script.empty()) script_ = opts.script;
        if (!opts.session_id.empty()) session_id_ = opts.session_id;
        if (!opts.token.empty()) token_ = opts.token;
        allow_control_ = opts.control;
        programs_enabled_ = opts.programs;
        if (opts.audio.has_value()) audio_override_ = *opts.audio;
        if (!net_) {
            ensure_net_started_locked(static_cast<int>(opts.port), opts.assets_dir, opts.max_connections,
                                      opts.series_retain);
        } else {
            net_->enable_controls(allow_control_);
            net_->enable_programs(programs_enabled_);
            net_->enable_interventions(interventions_enabled_);
            net_->enable_audio(effective_audio_locked());
            if (!net_->listening()) net_->listen(static_cast<int>(opts.port));
        }
        if (net_ && net_->listening()) {
            serve_url = "http://127.0.0.1:" + std::to_string(net_->port()) + "/?" + CALIPER_NET_TOKEN_PARAM + "=" +
                        token_;
        }
    }
    sync_views();
    write_run_link_file_if_set(serve_url);
}

void SessionImpl::connect(const std::string& hub_url, const ConnectOptions& opts) {
    const std::string ws_url = normalize_hub_url(hub_url, opts.token);
    std::string ident_json;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!opts.script.empty()) script_ = opts.script;
        if (!opts.session_id.empty()) session_id_ = opts.session_id;
        allow_control_ = opts.control;
        programs_enabled_ = opts.programs;
        if (opts.audio.has_value()) audio_override_ = *opts.audio;
        if (!net_) {
            ensure_net_started_locked(-1, "", kDefaultMaxConnections, opts.series_retain);
        } else {
            net_->enable_controls(allow_control_);
            net_->enable_programs(programs_enabled_);
            net_->enable_interventions(interventions_enabled_);
            net_->enable_audio(effective_audio_locked());
        }
        ident_json = build_identity_json_locked();
        net_->connect_upstream(ws_url, ident_json);
    }
    sync_views();
}

void SessionImpl::disconnect() {
    controls_->flush_step_if_due(/*force=*/true);
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (net_) net_->disconnect_upstream();
    }
    controls_->notify_transport_change();
}

void SessionImpl::close() {
    closing_.store(true, std::memory_order_release);

    // Flush any trailing unreported step count before tearing down pump/net.
    controls_->flush_step_if_due(/*force=*/true);

    // 1. Stop and join pump_thread_ before shutting down programs so no concurrent
    // on_program() or control dispatch can race with teardown.
    std::thread old_pump;
    {
        std::lock_guard<std::mutex> lk(mu_);
        pump_stop_.store(true, std::memory_order_release);
        if (net_) net_->wake();
        old_pump = std::move(pump_thread_);
    }
    if (old_pump.joinable()) {
        if (old_pump.get_id() == std::this_thread::get_id()) {
            old_pump.detach();
        } else {
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (net_) net_->wake();
            }
            old_pump.join();
        }
    }

    // 2. Wake any paused training step (which skips programs_.run_at_step() because
    // closing_ is set), then shut down the GPU producer runtime and reap owners safely.
    controls_->notify_shutdown();
    programs_.shutdown();

    // 3. Close local shm and network transports and clear subscription tables.
    std::unique_ptr<NetSender> old_net;
    {
        std::lock_guard<std::mutex> lk(mu_);
        ++local_gen_;
        local_.close();
        deferred_snaps_.clear();
        old_net = std::move(net_);
        peers_.clear();
        subs_.clear();
        groups_.clear();
        group_by_key_.clear();
        for (auto& [k, v] : views_) {
            if (v.scene) v.scene->subs.clear();
        }
    }
    if (old_net) old_net->close();
}

bool SessionImpl::serving() const {
    std::lock_guard<std::mutex> lk(mu_);
    return net_ && net_->listening();
}

uint16_t SessionImpl::port() const {
    std::lock_guard<std::mutex> lk(mu_);
    return net_ ? net_->port() : 0;
}

std::string SessionImpl::url() const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!net_ || !net_->listening()) return {};
    return "http://127.0.0.1:" + std::to_string(net_->port()) + "/?" + CALIPER_NET_TOKEN_PARAM + "=" + token_;
}

std::string SessionImpl::stream_url() const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!net_ || !net_->listening()) return {};
    return "ws://127.0.0.1:" + std::to_string(net_->port()) + CALIPER_NET_PATH + "?" + CALIPER_NET_TOKEN_PARAM +
           "=" + token_;
}

std::string SessionImpl::token() const {
    std::lock_guard<std::mutex> lk(mu_);
    return token_;
}

std::string SessionImpl::session_id() const {
    std::lock_guard<std::mutex> lk(mu_);
    if (net_) {
        const auto up = net_->upstream();
        if (!up.session.empty()) return up.session;
    }
    return session_id_;
}

int SessionImpl::attached() const {
    std::lock_guard<std::mutex> lk(mu_);
    int n = net_ ? net_->attached() : 0;
    if (local_.is_open() && local_.attached()) ++n;
    return n;
}

bool SessionImpl::connected() const {
    std::lock_guard<std::mutex> lk(mu_);
    return net_ && net_->upstream().connected;
}

bool SessionImpl::wait_connected(int timeout_ms) const {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(0, timeout_ms));
    for (;;) {
        if (connected()) return true;
        if (std::chrono::steady_clock::now() >= deadline) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(kWaitConnectedPollMs));
    }
}

// ---- Pump thread ------------------------------------------------------------

bool SessionImpl::flush_scene_pending() {
    std::lock_guard<std::mutex> lk(mu_);
    if (!net_) return false;
    bool more = false;
    for (auto& [k, vr] : views_) {
        if (!vr.scene) continue;
        for (auto& ss : vr.scene->subs) {
            while (!ss.pending_state.empty() && net_->queued(ss.conn) < caliper_net::kSceneBacklog) {
                SharedBytes f = std::move(ss.pending_state.front());
                ss.pending_state.pop_front();
                if (f) net_->send_bytes(ss.conn, f->data(), f->size(), /*scene=*/true);
            }
            if (!ss.pending_state.empty()) more = true;
        }
    }
    return more;
}

void SessionImpl::pump_loop_entry(std::weak_ptr<SessionImpl> weak) {
    for (;;) {
        auto self = weak.lock();
        if (!self || self->pump_stop_.load(std::memory_order_acquire)) break;
        const bool pending_scenes = self->flush_scene_pending();
        const bool deferred = self->retry_deferred_snapshots();
        self->controls_->flush_step_if_due();
        NetSender* net = nullptr;
        {
            std::lock_guard<std::mutex> lk(self->mu_);
            net = self->net_.get();
        }
        if (!net) break;
        // A deferred snapshot waits for a slot write, as a scene batch waits for the sender.
        const int poll_ms = (pending_scenes || deferred) ? kSceneDrainPollMs : caliper_net::kMaxPollMs;
        std::vector<NetSender::Ctl> batch = net->wait_control(poll_ms);
        if (self->pump_stop_.load(std::memory_order_acquire)) break;
        for (const auto& ctl : batch) {
            if (self->pump_stop_.load(std::memory_order_acquire)) break;
            self->handle_ctl(ctl);
        }
    }
}

void SessionImpl::handle_ctl(const NetSender::Ctl& ctl) {
    if (ctl.kind == "opened") {
        PeerInfo info;
        if (!ctl.frame.empty()) {
            Json j;
            std::string err;
            if (Json::parse(reinterpret_cast<const char*>(ctl.frame.data()), ctl.frame.size(), &j, &err,
                            CALIPER_NET_MAX_JSON_DEPTH) &&
                j.is_object()) {
                auto flag = [&](const char* k) {
                    const Json* v = j.find(k);
                    return v && v->is_bool() && v->as_bool();
                };
                info.controls = flag("controls");
                info.selection = flag("selection");
                info.scenes = flag("scenes");
                info.programs = flag("programs");
                info.resources = flag("resources");
                info.scene_pieces = flag("scene_pieces");
                info.control = flag("control");
                info.upstream = flag("upstream");
                info.audio = flag("audio");
            }
        }
        std::lock_guard<std::mutex> lk(mu_);
        peers_[ctl.conn] = info;
        return;
    }

    if (ctl.kind == "attached") {
        PeerInfo info;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = peers_.find(ctl.conn);
            if (it != peers_.end()) info = it->second;
        }
        if (info.controls) {
            controls_->deliver_controls_snapshot([&](const wire::Controls& cmsg) {
                std::lock_guard<std::mutex> lk(mu_);
                if (net_) net_->send_after_views_message(ctl.conn, cmsg);
            });
        }
        if (info.selection) {
            controls_->deliver_selection_snapshot([&](const wire::Selection& smsg) {
                std::lock_guard<std::mutex> lk(mu_);
                if (net_) net_->send_after_views_message(ctl.conn, smsg);
            });
        }
        if (info.programs) {
            programs_.on_peer_attached(ctl.conn, info.programs, info.resources);
        }
        controls_->notify_transport_change();
        return;
    }

    if (ctl.kind == "detached" || ctl.kind == "closed") {
        {
            std::lock_guard<std::mutex> lk(mu_);
            drop_conn_locked(ctl.conn);
            if (ctl.kind == "closed") peers_.erase(ctl.conn);
        }
        controls_->notify_transport_change();
        return;
    }

    if (ctl.kind == "msg") {
        wire::Message m;
        const wire::DecodeResult r = wire::decode(ctl.frame.data(), ctl.frame.size(), &m);
        if (!r.ok()) return;
        if (const auto* s = std::get_if<wire::Subscribe>(&m)) {
            handle_subscribe(ctl.conn, *s);
        } else if (const auto* u = std::get_if<wire::Unsubscribe>(&m)) {
            handle_unsubscribe(ctl.conn, *u);
        } else if (const auto* vr = std::get_if<wire::ViewRequest>(&m)) {
            handle_view_request(ctl.conn, *vr);
        } else if (const auto* ev = std::get_if<wire::Event>(&m)) {
            controls_->on_select_event(*ev);
        } else if (const auto* cm = std::get_if<wire::Control>(&m)) {
            controls_->on_control(ctl.conn, *cm);
        } else if (const auto* pm = std::get_if<wire::Program>(&m)) {
            programs_.on_program(ctl.conn, *pm);
        }
    }
}

void SessionImpl::drop_sub_locked(ConnId conn, uint32_t sub) {
    auto it = subs_.find({conn, sub});
    if (it != subs_.end()) {
        const int64_t gid = it->second.group;
        if (gid >= 0) {
            auto git = groups_.find(gid);
            if (git != groups_.end()) {
                git->second.members.erase({conn, sub});
                if (git->second.members.empty()) {
                    group_by_key_.erase({git->second.view, git->second.dv_key});
                    groups_.erase(git);
                }
            }
        }
        subs_.erase(it);
    }
    for (auto& [k, vr] : views_) {
        if (!vr.scene) continue;
        auto& svec = vr.scene->subs;
        svec.erase(std::remove_if(svec.begin(), svec.end(),
                                  [&](const SceneSub& ss) { return ss.conn == conn && ss.sub == sub; }),
                   svec.end());
    }
}

void SessionImpl::drop_conn_locked(ConnId conn) {
    for (auto it = subs_.begin(); it != subs_.end();) {
        if (it->first.first == conn) {
            const uint32_t sub = it->first.second;
            ++it;
            drop_sub_locked(conn, sub);
        } else {
            ++it;
        }
    }
    for (auto& [k, vr] : views_) {
        if (!vr.scene) continue;
        auto& svec = vr.scene->subs;
        svec.erase(std::remove_if(svec.begin(), svec.end(),
                                  [&](const SceneSub& ss) { return ss.conn == conn; }),
                   svec.end());
    }
}

void SessionImpl::reconcile_groups_locked(const std::string& name, const OfferDesc& offer) {
    struct Rebind {
        ConnId conn = 0;
        uint32_t sub = 0;
        int64_t old_gid = -1;
        double max_rate = kDefaultRateHz;
        Json new_dv;
    };
    std::vector<Rebind> rebinds;
    for (const auto& [key, as] : subs_) {
        if (as.view != name || as.group < 0) continue;
        auto git = groups_.find(as.group);
        const Json cur_dv = (git != groups_.end()) ? git->second.resolved_dv : Json();
        Json next_dv;
        if (offer.kind == CALIPER_NET_KIND_AUDIO) {
            next_dv = Json::object();
        } else {
            try {
                next_dv = resolve_data_view(offer, cur_dv, series_retain_);
            } catch (const DataViewError&) {
                next_dv = offer.default_view;
            }
        }
        const std::string old_key = (git != groups_.end()) ? git->second.dv_key : std::string();
        const std::string new_key = next_dv.dump();
        if (git == groups_.end() || new_key != old_key || as.kind != offer.kind) {
            rebinds.push_back({as.conn, as.sub, as.group, as.max_rate, std::move(next_dv)});
        }
    }
    for (auto& rb : rebinds) {
        if (rb.old_gid >= 0) {
            auto ogit = groups_.find(rb.old_gid);
            if (ogit != groups_.end()) {
                ogit->second.members.erase({rb.conn, rb.sub});
                if (ogit->second.members.empty()) {
                    group_by_key_.erase({ogit->second.view, ogit->second.dv_key});
                    groups_.erase(ogit);
                }
            }
        }
        int64_t new_gid = -1;
        if (offer.kind != CALIPER_NET_KIND_SERIES) {
            const std::string new_key = rb.new_dv.dump();
            auto git = group_by_key_.find({name, new_key});
            if (git == group_by_key_.end()) {
                new_gid = next_group_id_++;
                GroupRecord gr;
                gr.id = new_gid;
                gr.view = name;
                gr.dv_key = new_key;
                gr.resolved_dv = rb.new_dv;
                gr.members.insert({rb.conn, rb.sub});
                groups_[new_gid] = std::move(gr);
                group_by_key_[{name, new_key}] = new_gid;
            } else {
                new_gid = git->second;
                groups_[new_gid].members.insert({rb.conn, rb.sub});
            }
        }
        auto sit = subs_.find({rb.conn, rb.sub});
        if (sit != subs_.end()) {
            sit->second.group = new_gid;
            sit->second.kind = offer.kind;
        }
        if (net_) {
            net_->sub_open_json(rb.conn, rb.sub, name, offer.kind, new_gid, rb.new_dv, rb.max_rate, -1);
        }
    }
}

void SessionImpl::handle_subscribe(ConnId conn, const wire::Subscribe& msg) {
    bool is_scene = false;
    int64_t group_id = -1;
    Json resolved;
    std::string view_name = msg.view;
    std::vector<SharedBytes> scene_frames;
    wire::ViewReply reply;
    reply.request_id = msg.request_id;
    reply.sub = msg.sub;
    reply.view = msg.view;

    {
        std::lock_guard<std::mutex> lk(mu_);
        drop_sub_locked(conn, msg.sub);
        if (net_) net_->sub_close(conn, msg.sub);

        auto vit = views_.find(msg.view);
        if (vit == views_.end()) {
            Json err = Json::object();
            err.set("code", CALIPER_NET_ERR_UNKNOWN_VIEW);
            err.set("message", "no view named '" + msg.view + "'");
            reply.error = std::move(err);
            if (net_) net_->send_message(conn, reply);
            return;
        }

        ViewRecord& vr = vit->second;
        const double max_rate = msg.max_rate.value_or(CALIPER_NET_DEFAULT_RATE_HZ);

        if (vr.is_scene && vr.scene) {
            is_scene = true;
            reply.data_view = Json::object();
            if (net_) net_->send_message(conn, reply);
            const auto pit = peers_.find(conn);
            const bool piece_form = pit != peers_.end() && pit->second.scene_pieces;
            scene_frames = vr.scene->initial_state_frames(msg.sub, piece_form, mono_ns(), &next_split_version_);
            SceneSub ss;
            ss.conn = conn;
            ss.sub = msg.sub;
            ss.piece_form = piece_form;
            ss.interval_s = max_rate > 0.0 ? 1.0 / max_rate : 0.0;
            for (auto& f : scene_frames) {
                if (f) ss.pending_state.push_back(std::move(f));
            }
            if (net_) {
                while (!ss.pending_state.empty() && net_->queued(conn) < caliper_net::kSceneBacklog) {
                    SharedBytes f = std::move(ss.pending_state.front());
                    ss.pending_state.pop_front();
                    if (f) net_->send_bytes(conn, f->data(), f->size(), /*scene=*/true);
                }
            }
            vr.scene->subs.push_back(std::move(ss));
            ActiveSub as;
            as.conn = conn;
            as.sub = msg.sub;
            as.view = vr.name;
            as.kind = CALIPER_NET_KIND_SCENE;
            as.group = -1;
            as.max_rate = max_rate;
            subs_[{conn, msg.sub}] = std::move(as);
            return;
        }

        if (vr.kind == CALIPER_NET_KIND_AUDIO) {
            const auto pit = peers_.find(conn);
            const bool peer_audio = pit != peers_.end() && pit->second.audio;
            if (!effective_audio_locked() || !peer_audio) {
                Json err = Json::object();
                err.set("code", CALIPER_NET_ERR_UNKNOWN_VIEW);
                err.set("message", "no view named '" + msg.view + "'");
                reply.error = std::move(err);
                if (net_) net_->send_message(conn, reply);
                return;
            }
            if (!msg.data_view.is_null() && (!msg.data_view.is_object() || msg.data_view.size() != 0)) {
                Json err = Json::object();
                err.set("code", CALIPER_NET_ERR_BAD_DATA_VIEW);
                err.set("message", "audio views do not accept a non-empty data_view");
                reply.error = std::move(err);
                if (net_) net_->send_message(conn, reply);
                return;
            }
            resolved = Json::object();
        } else {
            try {
                resolved = resolve_data_view(vr.offer, msg.data_view, series_retain_);
            } catch (const DataViewError& e) {
                Json err = Json::object();
                err.set("code", CALIPER_NET_ERR_BAD_DATA_VIEW);
                err.set("message", e.what());
                reply.error = std::move(err);
                if (net_) net_->send_message(conn, reply);
                return;
            }
        }

        reply.data_view = resolved;
        int64_t backfill = -1;
        if (vr.kind == CALIPER_NET_KIND_SERIES) {
            if (const Json* bf = resolved.find("backfill")) {
                int64_t bv = 0;
                if (bf->get_i64(&bv)) backfill = bv;
            }
        } else {
            const std::string key = resolved.dump();
            auto git = group_by_key_.find({vr.name, key});
            if (git == group_by_key_.end()) {
                group_id = next_group_id_++;
                GroupRecord gr;
                gr.id = group_id;
                gr.view = vr.name;
                gr.dv_key = key;
                gr.resolved_dv = resolved;
                gr.members.insert({conn, msg.sub});
                groups_[group_id] = std::move(gr);
                group_by_key_[{vr.name, key}] = group_id;
            } else {
                group_id = git->second;
                groups_[group_id].members.insert({conn, msg.sub});
            }
        }

        ActiveSub as;
        as.conn = conn;
        as.sub = msg.sub;
        as.view = vr.name;
        as.kind = vr.kind;
        as.group = group_id;
        as.max_rate = max_rate;
        subs_[{conn, msg.sub}] = std::move(as);

        if (net_) {
            net_->send_message(conn, reply);
            net_->sub_open_json(conn, msg.sub, vr.name, vr.kind, group_id, resolved, max_rate, backfill);
        }
    }

    if (!is_scene && group_id >= 0) {
        publish_group_snapshot(group_id, view_name, resolved);
    }
}

void SessionImpl::handle_unsubscribe(ConnId conn, const wire::Unsubscribe& msg) {
    std::lock_guard<std::mutex> lk(mu_);
    drop_sub_locked(conn, msg.sub);
    if (net_) net_->sub_close(conn, msg.sub);
}

void SessionImpl::handle_view_request(ConnId conn, const wire::ViewRequest& msg) {
    int64_t group_id = -1;
    Json resolved;
    std::string view_name;
    wire::ViewReply reply;
    reply.request_id = msg.request_id;
    reply.sub = msg.sub;
    reply.view = msg.view;

    {
        std::lock_guard<std::mutex> lk(mu_);
        auto sit = subs_.find({conn, msg.sub});
        if (sit == subs_.end()) {
            Json err = Json::object();
            err.set("code", CALIPER_NET_ERR_UNKNOWN_SUBSCRIPTION);
            err.set("message", "no open subscription " + std::to_string(msg.sub));
            reply.error = std::move(err);
            if (net_) net_->send_message(conn, reply);
            return;
        }
        view_name = msg.view.empty() ? sit->second.view : msg.view;
        reply.view = view_name;
        auto vit = views_.find(view_name);
        if (vit == views_.end()) {
            Json err = Json::object();
            err.set("code", CALIPER_NET_ERR_UNKNOWN_VIEW);
            err.set("message", "no view named '" + view_name + "'");
            reply.error = std::move(err);
            if (net_) net_->send_message(conn, reply);
            return;
        }
        ViewRecord& vr = vit->second;
        if (vr.is_scene) {
            reply.data_view = Json::object();
            if (net_) net_->send_message(conn, reply);
            return;
        }
        if (vr.kind == CALIPER_NET_KIND_AUDIO) {
            const auto pit = peers_.find(conn);
            const bool peer_audio = pit != peers_.end() && pit->second.audio;
            if (!effective_audio_locked() || !peer_audio) {
                Json err = Json::object();
                err.set("code", CALIPER_NET_ERR_UNKNOWN_VIEW);
                err.set("message", "no view named '" + view_name + "'");
                reply.error = std::move(err);
                if (net_) net_->send_message(conn, reply);
                return;
            }
            if (!msg.data_view.is_null() && (!msg.data_view.is_object() || msg.data_view.size() != 0)) {
                Json err = Json::object();
                err.set("code", CALIPER_NET_ERR_BAD_DATA_VIEW);
                err.set("message", "audio views do not accept a non-empty data_view");
                reply.error = std::move(err);
                if (net_) net_->send_message(conn, reply);
                return;
            }
            resolved = Json::object();
        } else {
            try {
                resolved = resolve_data_view(vr.offer, msg.data_view, series_retain_);
            } catch (const DataViewError& e) {
                Json err = Json::object();
                err.set("code", CALIPER_NET_ERR_BAD_DATA_VIEW);
                err.set("message", e.what());
                reply.error = std::move(err);
                if (net_) net_->send_message(conn, reply);
                return;
            }
        }

        const double max_rate = sit->second.max_rate;
        // Move subscription to new group
        const int64_t old_gid = sit->second.group;
        if (old_gid >= 0) {
            auto ogit = groups_.find(old_gid);
            if (ogit != groups_.end()) {
                ogit->second.members.erase({conn, msg.sub});
                if (ogit->second.members.empty()) {
                    group_by_key_.erase({ogit->second.view, ogit->second.dv_key});
                    groups_.erase(ogit);
                }
            }
        }

        int64_t backfill = -1;
        if (vr.kind == CALIPER_NET_KIND_SERIES) {
            if (const Json* bf = resolved.find("backfill")) {
                int64_t bv = 0;
                if (bf->get_i64(&bv)) backfill = bv;
            }
            sit->second.group = -1;
        } else {
            const std::string key = resolved.dump();
            auto git = group_by_key_.find({vr.name, key});
            if (git == group_by_key_.end()) {
                group_id = next_group_id_++;
                GroupRecord gr;
                gr.id = group_id;
                gr.view = vr.name;
                gr.dv_key = key;
                gr.resolved_dv = resolved;
                gr.members.insert({conn, msg.sub});
                groups_[group_id] = std::move(gr);
                group_by_key_[{vr.name, key}] = group_id;
            } else {
                group_id = git->second;
                groups_[group_id].members.insert({conn, msg.sub});
            }
            sit->second.group = group_id;
        }
        sit->second.view = vr.name;
        sit->second.kind = vr.kind;

        reply.data_view = resolved;
        if (net_) {
            net_->send_message(conn, reply);
            net_->sub_open_json(conn, msg.sub, vr.name, vr.kind, group_id, resolved, max_rate, backfill);
        }
    }

    if (group_id >= 0) {
        publish_group_snapshot(group_id, view_name, resolved);
    }
}

void SessionImpl::sync_views() {
    std::lock_guard<std::mutex> publish(views_publish_mu_);
    Json plain = Json::array();
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!net_) return;
        for (const auto& name : view_order_) {
            auto it = views_.find(name);
            if (it == views_.end()) continue;
            const ViewRecord& vr = it->second;
            if (vr.is_scene && vr.scene) {
                plain.push(vr.scene->to_view_json(vr.id));
            } else if (vr.kind == CALIPER_NET_KIND_AUDIO) {
                if (!effective_audio_locked()) continue;
                Json entry = vr.offer.to_view_json(vr.id);
                entry.set("sample_rate", static_cast<uint64_t>(vr.audio_sample_rate));
                entry.set("default", Json::object());
                plain.push(std::move(entry));
            } else {
                plain.push(vr.offer.to_view_json(vr.id));
            }
        }
    }

    Json annotated = Json::array();
    for (const Json& entry : plain.items()) {
        annotated.push(controls_->annotate_view_entry(entry));
    }

    std::lock_guard<std::mutex> lk(mu_);
    if (net_) net_->set_views_json(std::move(plain), std::move(annotated));
}

std::shared_ptr<NetSender::Snap> SessionImpl::make_net_snap(const std::string& view_name, uint64_t seq,
                                                            uint64_t stamp_ns, const PreparedSnapshot& ps) const {
    auto s = std::make_shared<NetSender::Snap>();
    s->view = view_name;
    s->seq = seq;
    s->stamp_ns = stamp_ns;
    s->kind = ps.kind;
    s->colormap = ps.colormap;
    s->flags = ps.flags;
    s->vmin = ps.vmin;
    s->vmax = ps.vmax;
    s->stats = ps.stats;
    s->axes = ps.axes;
    s->tile = ps.tile;
    s->points_dims = ps.points_dims;
    s->label_count = ps.label_count;
    s->dtype = ps.dtype;
    s->shape = ps.shape;
    s->data = ps.data;
    s->has_aux = ps.has_aux;
    s->aux = ps.aux;
    s->has_stamp = true;
    const int64_t st = controls_->current_step();
    constexpr int64_t kMaxSafeInt = (int64_t(1) << 53) - 1;
    s->stamp[0] = (st >= 0 && st <= kMaxSafeInt) ? st : CALIPER_NET_STAMP_ABSENT;
    s->stamp[1] = static_cast<int64_t>(wall_ns());
    if (s->stats.empty()) NetSender::host_stats(*s);
    return s;
}

void SessionImpl::publish_group_snapshot(int64_t group_id, const std::string& view_name,
                                         const Json& resolved_dv) {
    if (publish_audio_group_snapshot(group_id, view_name)) return;
    std::function<TensorView()> getter;
    std::optional<TensorView> cached_tensor;
    std::optional<TensorView> cached_aux;
    std::optional<int> cached_classes;
    std::function<PreparedSnapshot()> histogram;
    SourceDesc src_desc;
    int64_t kind = CALIPER_NET_KIND_HEATMAP;
    int32_t cmap = CALIPER_NET_COLORMAP_VIRIDIS;
    std::optional<double> vmin, vmax;
    bool raw = false;
    uint64_t seq = 0;
    CallEpoch call;
    std::optional<TensorView> histogram_input;  // Only read on Linux.

    {
        std::lock_guard<std::mutex> lk(mu_);
        auto vit = views_.find(view_name);
        if (vit == views_.end()) return;
        ViewRecord& vr = vit->second;
        call = call_epoch_locked(view_name);
        kind = vr.kind;
        cmap = vr.colormap;
        vmin = vr.vmin;
        vmax = vr.vmax;
        raw = vr.raw;
        if (kind == CALIPER_NET_KIND_POINTS) {
            cached_aux = vr.latest_aux;
            cached_classes = vr.latest_classes;
        }
        if (kind == CALIPER_NET_KIND_HISTOGRAM && vr.latest_histogram) {
            histogram = vr.latest_histogram;
            histogram_input = vr.latest_histogram_input;
        } else {
            std::string src_name;
            if (const Json* sv = resolved_dv.find("source"); sv && sv->is_string()) {
                src_name = sv->as_string();
            } else if (!vr.offer.sources.empty()) {
                src_name = vr.offer.sources[0].name;
            }
            bool found_src = false;
            for (const auto& s : vr.offer.sources) {
                if (s.name == src_name) {
                    src_desc = s;
                    found_src = true;
                    break;
                }
            }
            if (!found_src && !vr.offer.sources.empty()) {
                src_desc = vr.offer.sources[0];
                src_name = src_desc.name;
            }
            auto tit = vr.latest_tensors.find(src_name);
            if (tit != vr.latest_tensors.end()) {
                cached_tensor = tit->second;
            } else {
                auto git = vr.getters.find(src_name);
                if (git != vr.getters.end()) getter = git->second;
            }
        }
#ifdef __linux__
        // This is the pump thread. It never waits for a slot write. A snapshot
        // whose observation is not complete on the device goes to the next
        // pump pass, and the pump continues with the controls. The query does
        // not wait.
        for (const auto* input : {&cached_tensor, &cached_aux, &histogram_input}) {
            const auto* observation = *input ? cuda_observation(**input) : nullptr;
            if (!observation) continue;
            const auto state = observation->query();
            if (state == Completion::Ready) continue;
            if (state == Completion::Pending) deferred_snaps_[group_id] = {view_name, resolved_dv};
            return;
        }
#endif
        seq = ++vr.seq;
    }

    PreparedSnapshot ps;
    try {
        if (histogram) {
            ps = histogram();
        } else {
            if (!cached_tensor && !getter) return;
            auto tv = ensure_cpu(cached_tensor ? *cached_tensor : getter(), mtl_contents_fn());
            if (cached_aux) cached_aux = ensure_cpu(*cached_aux, mtl_contents_fn());
            ps = apply_data_view(tv, src_desc, kind, resolved_dv, cmap, vmin, vmax, raw,
                                 cached_aux ? &*cached_aux : nullptr, cached_classes);
        }
    } catch (...) {
        return;
    }

    auto snap = make_net_snap(view_name, seq, mono_ns(), ps);
    std::lock_guard<std::mutex> lk(mu_);
    if (net_ && call_current_locked(view_name, call)) net_->publish_snap(group_id, std::move(snap));
}

bool SessionImpl::retry_deferred_snapshots() {
    std::map<int64_t, std::pair<std::string, Json>> waiting;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (deferred_snaps_.empty()) return false;
        deferred_snapshot_active_ = true;
        waiting.swap(deferred_snaps_);
        for (auto it = waiting.begin(); it != waiting.end();) {
            const auto group = groups_.find(it->first);
            if (group == groups_.end() || group->second.members.empty()) {
                it = waiting.erase(it);
            } else {
                it->second = {group->second.view, group->second.resolved_dv};
                ++it;
            }
        }
    }
    for (const auto& [group_id, request] : waiting) publish_group_snapshot(group_id, request.first, request.second);
    std::lock_guard<std::mutex> lk(mu_);
    deferred_snapshot_active_ = false;
    return !deferred_snaps_.empty();
}

// ---- Views & DataViews ------------------------------------------------------

#ifdef __linux__
// Only a LibTorch CUDA tensor in a local session on a supported device takes
// the slot route. A network-only session keeps the caller-thread host copy.
bool SessionImpl::local_cuda(const TensorView& input) const {
    return cuda_stage(input) && local_.cuda_ready(input.device.index);
}
#endif

bool SessionImpl::show(const TensorView& tensor, const std::string& name, const ShowOptions& opts) {
    if (!valid_view_name(name)) throw std::invalid_argument("invalid view name: '" + name + "'");
    const int32_t cmap = colormap_index(opts.cmap);
    const uint64_t now = mono_ns();

    // Quick rate check when view already exists.
    InitialViewCall initial{*this, name};
    CallEpoch call;
    {
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = views_.find(name);
        call = initial.capture_locked(it == views_.end() ? nullptr : &it->second);
        if (it != views_.end() && rate_limited(it->second, opts.rate_hz, now)) return false;
    }

#ifdef __linux__
    const bool cuda_local = local_cuda(tensor);
#else
    const bool cuda_local = false;
#endif
    TensorView owned = cuda_local ? tensor : copy_cpu_owned(ensure_cpu(tensor, mtl_contents_fn()));
    if (owned.empty()) throw std::invalid_argument("show: empty tensor");

    const size_t orig_rank = owned.shape.size();
    if (orig_rank == 0) {
        owned.shape = {1, 1};
        owned.strides.clear();
    } else if (orig_rank == 1) {
        owned.shape = {1, owned.shape[0]};
        owned.strides.clear();
    }

    const bool is_u8 = (owned.dtype == DType::U8);
    const int ch_ax = image_channel_axis(owned.shape, is_u8);
    int64_t kind = CALIPER_NET_KIND_HEATMAP;
    std::vector<int64_t> src_sizes;
    std::vector<std::string> dims;

    if (opts.dims.empty()) {
        if (ch_ax >= 0) {
            kind = CALIPER_NET_KIND_IMAGE;
            auto maybe_sizes = dim_sizes_for_kind(kind, owned.shape, is_u8);
            src_sizes = std::move(*maybe_sizes);
        } else {
            kind = CALIPER_NET_KIND_HEATMAP;
            src_sizes = owned.shape;
        }
        dims = default_dim_names(src_sizes.size(), kind);
    } else if (orig_rank == 1 && opts.dims.size() == 1) {
        kind = CALIPER_NET_KIND_HEATMAP;
        src_sizes = owned.shape;
        dims = {opts.dims[0] == "row" ? "dim0" : "row", opts.dims[0]};
    } else if (opts.dims.size() == owned.shape.size()) {
        kind = CALIPER_NET_KIND_HEATMAP;
        src_sizes = owned.shape;
        dims = opts.dims;
    } else if (opts.dims.size() + 1 == owned.shape.size() && ch_ax >= 0) {
        kind = CALIPER_NET_KIND_IMAGE;
        auto maybe_sizes = dim_sizes_for_kind(kind, owned.shape, is_u8);
        src_sizes = std::move(*maybe_sizes);
        dims = opts.dims;
    } else {
        throw std::invalid_argument("dims count must match tensor rank (or rank - 1 for an image)");
    }

    SourceDesc src;
    src.name = "default";
    src.dims = std::move(dims);
    src.sizes = std::move(src_sizes);
    src.dtype = dtype_name(owned.dtype);

    OfferDesc offer;
    offer.name = name;
    offer.kind = kind;
    offer.sources = {src};
    if (!opts.data_view_json.empty()) {
        Json parsed;
        std::string err;
        if (!Json::parse(opts.data_view_json.data(), opts.data_view_json.size(), &parsed, &err,
                         CALIPER_NET_MAX_JSON_DEPTH)) {
            throw std::invalid_argument("invalid data_view JSON: " + err);
        }
        offer.default_view = resolve_data_view(offer, parsed, series_retain_);
    } else {
        offer.default_view = auto_default_data_view(offer);
    }

#ifdef __linux__
    // A transform that the slot writer does not support keeps the host route.
    std::optional<CudaPlan> plan;
    std::unique_ptr<CudaWrite> work;
    if (cuda_local) {
        plan = cuda_heatmap(src, kind, offer.default_view, cmap, opts.vmin, opts.vmax, opts.raw);
        if (plan) {
            work = cuda_stage(tensor)->begin(tensor, nullptr);
        } else {
            auto shape = owned.shape;
            owned = copy_cpu_owned(ensure_cpu(tensor, mtl_contents_fn()));
            owned.shape = std::move(shape);
            owned.strides.clear();
        }
    }
#endif

    bool views_changed = false;
    bool local_active = false;
    uint64_t seq = 0;
    std::vector<std::pair<int64_t, Json>> targets;
    Json default_dv = offer.default_view;

#ifdef __linux__
    CudaTicket ticket;
    bool network = false;
#endif
    {
        std::lock_guard<std::mutex> lk(mu_);
        // The host copy above can wait for the device. Drop the call when the
        // session was reopened or the view was removed or offered meanwhile.
        if (!call_current_locked(name, call)) return false;
        auto [it, inserted] = views_.try_emplace(name);
        ViewRecord& vr = it->second;
        // Another call can publish while this call prepares its input.
        const uint64_t emit_ns = mono_ns();
        if (rate_limited(vr, opts.rate_hz, emit_ns)) return false;
        bool offer_changed = false;
        if (inserted) {
            vr.id = next_view_id_++;
            vr.epoch = call.view;
            vr.name = name;
            view_order_.push_back(name);
            views_changed = true;
        } else if (!offers_equal(vr.offer, offer)) {
            if (initial.epoch != 0) return false;
            vr.epoch = next_epoch_++;
            views_changed = true;
            offer_changed = true;
        }
        call.view = vr.epoch;
        vr.kind = kind;
        vr.offer = offer;
        vr.colormap = cmap;
        vr.vmin = opts.vmin;
        vr.vmax = opts.vmax;
        vr.raw = opts.raw;
        vr.rate_hz = opts.rate_hz.value_or(inserted ? kDefaultRateHz : vr.rate_hz);
        vr.last_emit_ns = emit_ns;
        vr.seq++;
        seq = vr.seq;
        local_active = local_.is_open();
#ifdef __linux__
        if (work) {
            // Reserve the slot before any device work. The write starts after
            // this block, with no lock held.
            ticket = local_.reserve(name, *plan, tensor.device.index, now, vr.epoch);
            network = net_ != nullptr;
            local_active = false;
        } else
#endif
            vr.latest_tensors["default"] = owned;

        if (offer_changed) {
            reconcile_groups_locked(name, offer);
        }

        for (const auto& [gid, gr] : groups_) {
            if (gr.view == name && !gr.members.empty()) {
                targets.emplace_back(gid, gr.resolved_dv);
            }
        }
    }

#ifdef __linux__
    if (work) {
        bool observed = true;
        if (ticket) {
            ticket.write(std::move(work), owned, nullptr);
        } else if (network) {
            // No slot is free. The segment counted the drop. The call starts
            // no slot write, and its network data takes the host route.
            auto shape = owned.shape;
            owned = copy_cpu_owned(ensure_cpu(tensor, mtl_contents_fn()));
            owned.shape = std::move(shape);
            owned.strides.clear();
        } else {
            // No slot is free and the session has no network transport. The
            // call has no reader, so it reads nothing from the device.
            observed = false;
        }
        if (observed) {
            TensorView previous;  // Released after the lock.
            std::lock_guard<std::mutex> lk(mu_);
            auto it = views_.find(name);
            if (it == views_.end() || !call_current_locked(name, call)) return false;
            previous = std::exchange(it->second.latest_tensors["default"], owned);
        }
    }
#endif

    if (!opts.items.empty() || !opts.dim_items.empty()) {
        controls_->set_view_items(name, kind, opts.items, opts.dim_items);
    }
    if (views_changed) sync_views();

    // The host read of a slot observation uses the caller stream, as the host route does.
    if (local_active || !targets.empty()) owned = ensure_cpu(owned);
    if (local_active) {
        try {
            PreparedSnapshot ps =
                apply_data_view(owned, src, kind, default_dv, cmap, opts.vmin, opts.vmax, opts.raw);
            std::lock_guard<std::mutex> lk(mu_);
            if (!call_current_locked(name, call)) return false;
            if (local_.is_open()) local_.publish_snapshot(name, ps, now);
        } catch (const DataViewError&) {
        }
    }

    for (const auto& [gid, dv] : targets) {
        PreparedSnapshot ps;
        try {
            ps = apply_data_view(owned, src, kind, dv, cmap, opts.vmin, opts.vmax, opts.raw);
        } catch (const DataViewError&) {
            try {
                ps = apply_data_view(owned, src, kind, default_dv, cmap, opts.vmin, opts.vmax, opts.raw);
            } catch (const DataViewError&) {
                continue;
            }
        }
        auto snap = make_net_snap(name, seq, now, ps);
        std::lock_guard<std::mutex> lk(mu_);
        if (!call_current_locked(name, call)) return false;
        if (net_) net_->publish_snap(gid, std::move(snap));
    }
    return true;
}

bool SessionImpl::points(const TensorView& xyz, const TensorView* aux_or_labels, const std::string& name,
                         const PointsOptions& opts) {
    if (!valid_view_name(name)) throw std::invalid_argument("invalid view name: '" + name + "'");
    const int32_t cmap = colormap_index(opts.cmap);
    const uint64_t now = mono_ns();

    InitialViewCall initial{*this, name};
    CallEpoch call;
    {
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = views_.find(name);
        call = initial.capture_locked(it == views_.end() ? nullptr : &it->second);
        if (it != views_.end() && rate_limited(it->second, opts.rate_hz, now)) return false;
    }

#ifdef __linux__
    const bool cuda_local = local_cuda(xyz);
#else
    const bool cuda_local = false;
#endif
    TensorView xyz_owned = cuda_local ? xyz : copy_cpu_owned(ensure_cpu(xyz, mtl_contents_fn()));
    if (xyz_owned.shape.size() != 2 || (xyz_owned.shape[1] != 2 && xyz_owned.shape[1] != 3)) {
        throw std::invalid_argument("points() expects shape (N, 2) or (N, 3)");
    }
    std::optional<TensorView> aux_owned;
    if (aux_or_labels) {
#ifdef __linux__
        if (cuda_local) {
            // LibTorch labels on the point device stay on the device. Other
            // labels stage on the caller thread, as on the host route, into a
            // private float copy that the slot writer uploads.
            if (cuda_stage(*aux_or_labels) && aux_or_labels->device == xyz.device) {
                aux_owned = *aux_or_labels;
            } else {
                auto values = std::make_shared<std::vector<float>>(
                    copy_to_f32(ensure_cpu(*aux_or_labels, mtl_contents_fn())));
                aux_owned = TensorView::from_cpu(values->data(), DType::F32,
                                                 {static_cast<int64_t>(values->size())}, {}, values);
            }
        } else
#endif
            aux_owned = copy_cpu_owned(ensure_cpu(*aux_or_labels, mtl_contents_fn()));
    }

    SourceDesc src;
    src.name = "default";
    src.dims = {"point"};
    src.sizes = {xyz_owned.shape[0]};
    src.dtype = "f32";

    OfferDesc offer;
    offer.name = name;
    offer.kind = CALIPER_NET_KIND_POINTS;
    offer.sources = {src};
    offer.default_view = auto_default_data_view(offer);

#ifdef __linux__
    std::optional<CudaPlan> plan;
    std::unique_ptr<CudaWrite> work;
    if (cuda_local) {
        auto* aux = aux_owned ? &*aux_owned : nullptr;
        plan = cuda_points(xyz, aux, opts, cmap);
        work = cuda_stage(xyz)->begin(xyz, aux);
    }
#endif

    bool views_changed = false;
    bool local_active = false;
    uint64_t seq = 0;
    std::vector<std::pair<int64_t, Json>> targets;

#ifdef __linux__
    CudaTicket ticket;
    bool network = false;
#endif
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!call_current_locked(name, call)) return false;
        auto [it, inserted] = views_.try_emplace(name);
        ViewRecord& vr = it->second;
        const uint64_t emit_ns = mono_ns();
        if (rate_limited(vr, opts.rate_hz, emit_ns)) return false;
        bool offer_changed = false;
        if (inserted) {
            vr.id = next_view_id_++;
            vr.epoch = call.view;
            vr.name = name;
            view_order_.push_back(name);
            views_changed = true;
        } else if (!offers_equal(vr.offer, offer)) {
            if (initial.epoch != 0) return false;
            vr.epoch = next_epoch_++;
            views_changed = true;
            offer_changed = true;
        }
        call.view = vr.epoch;
        vr.kind = CALIPER_NET_KIND_POINTS;
        vr.offer = offer;
        vr.colormap = cmap;
        vr.vmin = opts.vmin;
        vr.vmax = opts.vmax;
        vr.rate_hz = opts.rate_hz.value_or(inserted ? kDefaultRateHz : vr.rate_hz);
        vr.last_emit_ns = emit_ns;
        vr.seq++;
        seq = vr.seq;
        local_active = local_.is_open();
#ifdef __linux__
        if (work) {
            ticket = local_.reserve(name, *plan, xyz.device.index, now, vr.epoch);
            network = net_ != nullptr;
            local_active = false;
        } else
#endif
        {
            vr.latest_tensors["default"] = xyz_owned;
            vr.latest_aux = aux_owned;
        }
        vr.latest_classes = opts.classes;

        if (offer_changed) {
            reconcile_groups_locked(name, offer);
        }

        for (const auto& [gid, gr] : groups_) {
            if (gr.view == name && !gr.members.empty()) {
                targets.emplace_back(gid, gr.resolved_dv);
            }
        }
    }

#ifdef __linux__
    if (work) {
        bool observed = true;
        if (ticket) {
            ticket.write(std::move(work), xyz_owned, aux_owned ? &*aux_owned : nullptr);
        } else if (network) {
            // No slot is free. The network data of the call takes the host route.
            xyz_owned = copy_cpu_owned(ensure_cpu(xyz, mtl_contents_fn()));
            if (aux_owned && !aux_owned->device.is_cpu())
                aux_owned = copy_cpu_owned(ensure_cpu(*aux_owned, mtl_contents_fn()));
        } else {
            observed = false;
        }
        if (observed) {
            std::optional<TensorView> previous, previous_aux;  // Released after the lock.
            std::lock_guard<std::mutex> lk(mu_);
            auto it = views_.find(name);
            if (it == views_.end() || !call_current_locked(name, call)) return false;
            previous = std::exchange(it->second.latest_tensors["default"], xyz_owned);
            previous_aux = std::exchange(it->second.latest_aux, aux_owned);
        }
    }
#endif

    if (!opts.items.empty()) {
        controls_->set_view_items(name, CALIPER_NET_KIND_POINTS, opts.items, {});
    }
    if (views_changed) sync_views();

    if (!targets.empty()) {
        xyz_owned = ensure_cpu(xyz_owned);
        if (aux_owned) aux_owned = ensure_cpu(*aux_owned);
    }
    if (local_active) {
        PreparedSnapshot ps = prepare_points(xyz_owned, aux_owned ? &(*aux_owned) : nullptr, opts.classes, cmap,
                                             opts.vmin, opts.vmax, /*pad_z_to_3=*/true);
        std::lock_guard<std::mutex> lk(mu_);
        if (!call_current_locked(name, call)) return false;
        if (local_.is_open()) local_.publish_snapshot(name, ps, now);
    }

    for (const auto& [gid, dv] : targets) {
        PreparedSnapshot ps;
        try {
            ps = apply_data_view(xyz_owned, src, CALIPER_NET_KIND_POINTS, dv, cmap, opts.vmin, opts.vmax, false,
                                 aux_owned ? &(*aux_owned) : nullptr, opts.classes);
        } catch (const DataViewError&) {
            try {
                ps = apply_data_view(xyz_owned, src, CALIPER_NET_KIND_POINTS, offer.default_view, cmap,
                                     opts.vmin, opts.vmax, false, aux_owned ? &(*aux_owned) : nullptr,
                                     opts.classes);
            } catch (const DataViewError&) {
                continue;
            }
        }
        auto snap = make_net_snap(name, seq, now, ps);
        std::lock_guard<std::mutex> lk(mu_);
        if (!call_current_locked(name, call)) return false;
        if (net_) net_->publish_snap(gid, std::move(snap));
    }
    return true;
}

bool SessionImpl::series(const float* values, size_t count, const std::string& name, const SeriesOptions& opts) {
    if (!valid_view_name(name)) throw std::invalid_argument("invalid view name: '" + name + "'");
    if (count == 0 || !values) return false;
    const uint64_t now = mono_ns();
    const int64_t st = controls_->current_step();
    constexpr int64_t kMaxSafeInt = (int64_t(1) << 53) - 1;
    const int64_t stamp_step = (st >= 0 && st <= kMaxSafeInt) ? st : CALIPER_NET_STAMP_ABSENT;
    const int64_t stamp_wall = static_cast<int64_t>(wall_ns());

    bool views_changed = false;
    bool emitted = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto [it, inserted] = views_.try_emplace(name);
        ViewRecord& vr = it->second;
        if (inserted) {
            vr.id = next_view_id_++;
            vr.epoch = next_epoch_++;
            vr.name = name;
            vr.kind = CALIPER_NET_KIND_SERIES;
            vr.offer.name = name;
            vr.offer.kind = CALIPER_NET_KIND_SERIES;
            vr.offer.sources.clear();
            vr.offer.default_view = Json();
            vr.rate_hz = 0.0;
            view_order_.push_back(name);
            views_changed = true;
        }
        if (opts.rate_hz.has_value()) vr.rate_hz = *opts.rate_hz;
        bool publish_local = true;
        if (vr.seq > 0 && vr.rate_hz > 0.0) {
            const uint64_t interval_ns = static_cast<uint64_t>(1e9 / vr.rate_hz);
            if (now - vr.last_emit_ns < interval_ns) publish_local = false;
        }
        if (publish_local) vr.last_emit_ns = now;
        vr.seq++;
        const bool local_pub = local_.is_open() ? local_.append_series(name, values, count, now, publish_local) : false;
        const bool net_rec = net_ != nullptr;
        if (net_) {
            std::vector<int64_t> stamps(count * 2);
            for (size_t i = 0; i < count; ++i) {
                stamps[i * 2] = stamp_step;
                stamps[i * 2 + 1] = stamp_wall;
            }
            net_->series_append_values(name, values, count, now, stamps.data());
        }
        emitted = local_pub || net_rec || (!local_.is_open() && publish_local);
    }

    if (!opts.items.empty()) {
        controls_->set_view_items(name, CALIPER_NET_KIND_SERIES, opts.items, {});
    }
    if (views_changed) sync_views();
    return emitted;
}

bool SessionImpl::series(const TensorView& values, const std::string& name, const SeriesOptions& opts) {
    TensorView cpu = ensure_cpu(values, mtl_contents_fn());
    std::vector<float> f = copy_to_f32(cpu);
    return series(f.data(), f.size(), name, opts);
}

bool SessionImpl::histogram(const TensorView& values, const std::string& name, const HistogramOptions& opts) {
    if (!valid_view_name(name)) throw std::invalid_argument("invalid view name: '" + name + "'");
    const uint64_t now = mono_ns();

    InitialViewCall initial{*this, name};
    CallEpoch call;
    {
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = views_.find(name);
        call = initial.capture_locked(it == views_.end() ? nullptr : &it->second);
        if (it != views_.end() && rate_limited(it->second, opts.rate_hz, now)) return false;
    }

    // A single fixed endpoint can invert the data-dependent range. Keep
    // synchronous host validation in that case.
    std::optional<PreparedSnapshot> ps;
#ifdef __linux__
    std::optional<CudaPlan> plan;
    std::unique_ptr<CudaWrite> work;
    if (opts.min.has_value() == opts.max.has_value() && local_cuda(values)) {
        plan = cuda_histogram(values, opts);
        work = cuda_stage(values)->begin(values, nullptr);
    } else
#endif
        ps = prepare_histogram(ensure_cpu(values, mtl_contents_fn()), opts.bins, opts.min, opts.max);

    SourceDesc src;
    src.name = "default";
    src.dims = {"bin"};
    src.sizes = {static_cast<int64_t>(opts.bins)};
    src.dtype = "f32";

    OfferDesc offer;
    offer.name = name;
    offer.kind = CALIPER_NET_KIND_HISTOGRAM;
    offer.sources = {src};
    offer.default_view = auto_default_data_view(offer);

    bool views_changed = false;
    bool local_active = false;
    uint64_t seq = 0;
    std::vector<int64_t> target_groups;
    std::function<PreparedSnapshot()> deferred;

#ifdef __linux__
    CudaTicket ticket;
    bool network = false;
#endif
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!call_current_locked(name, call)) return false;
        auto [it, inserted] = views_.try_emplace(name);
        ViewRecord& vr = it->second;
        const uint64_t emit_ns = mono_ns();
        if (rate_limited(vr, opts.rate_hz, emit_ns)) return false;
        if (inserted) {
            vr.id = next_view_id_++;
            vr.epoch = call.view;
            vr.name = name;
            view_order_.push_back(name);
            views_changed = true;
        } else if (!offers_equal(vr.offer, offer)) {
            if (initial.epoch != 0) return false;
            vr.epoch = next_epoch_++;
            views_changed = true;
        }
        call.view = vr.epoch;
        vr.kind = CALIPER_NET_KIND_HISTOGRAM;
        vr.offer = offer;
        vr.rate_hz = opts.rate_hz.value_or(inserted ? kDefaultRateHz : vr.rate_hz);
        vr.last_emit_ns = emit_ns;
        vr.seq++;
        seq = vr.seq;
        if (ps) {
            vr.latest_histogram = [snapshot = *ps] { return snapshot; };
            vr.latest_histogram_input.reset();
            local_active = local_.is_open();
        }
#ifdef __linux__
        else {
            ticket = local_.reserve(name, *plan, values.device.index, now, vr.epoch);
            network = net_ != nullptr;
        }
#endif

        for (const auto& [gid, gr] : groups_) {
            if (gr.view == name && !gr.members.empty()) target_groups.push_back(gid);
        }
    }

#ifdef __linux__
    if (work) {
        std::optional<TensorView> frozen;
        if (ticket) {
            frozen = values;
            ticket.write(std::move(work), *frozen, nullptr);
            deferred = [input = *frozen, opts] {
                return prepare_histogram(ensure_cpu(input), opts.bins, opts.min, opts.max);
            };
        } else if (network) {
            // No slot is free. The network data of the call takes the host route.
            ps = prepare_histogram(ensure_cpu(values, mtl_contents_fn()), opts.bins, opts.min, opts.max);
            deferred = [snapshot = *ps] { return snapshot; };
        }
        if (deferred) {
            auto previous = deferred;  // Released after the lock.
            auto previous_input = frozen;
            std::lock_guard<std::mutex> lk(mu_);
            auto it = views_.find(name);
            if (it == views_.end() || !call_current_locked(name, call)) return false;
            it->second.latest_histogram.swap(previous);
            it->second.latest_histogram_input.swap(previous_input);
        }
    }
#endif

    if (views_changed) sync_views();

    if (local_active) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!call_current_locked(name, call)) return false;
        if (local_.is_open()) local_.publish_snapshot(name, *ps, now);
    }

    if (!target_groups.empty()) {
        // The host read of a slot observation uses the caller stream, as the host route does.
        if (!ps) ps = deferred();
        auto snap = make_net_snap(name, seq, now, *ps);
        std::lock_guard<std::mutex> lk(mu_);
        if (!call_current_locked(name, call)) return false;
        if (net_) {
            for (int64_t gid : target_groups) net_->publish_snap(gid, snap);
        }
    }
    return true;
}

bool SessionImpl::effective_audio_locked() const {
    return audio_override_.has_value() ? *audio_override_ : caliper_audio::enabled();
}

bool SessionImpl::audio_enabled() const {
    std::lock_guard<std::mutex> lk(mu_);
    return effective_audio_locked();
}

void SessionImpl::enable_audio(bool enabled) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        audio_override_ = enabled;
        if (!enabled) {
            std::vector<std::pair<ConnId, uint32_t>> to_drop;
            for (const auto& [key, sub] : subs_) {
                if (sub.kind == CALIPER_NET_KIND_AUDIO) to_drop.push_back(key);
            }
            for (const auto& [conn, sub_id] : to_drop) {
                drop_sub_locked(conn, sub_id);
                if (net_) net_->sub_close(conn, sub_id);
            }
        }
        if (net_) net_->enable_audio(enabled);
    }
    sync_views();
}

bool SessionImpl::publish_audio_group_snapshot(int64_t group_id, const std::string& view_name) {
    std::optional<PreparedSnapshot> cached_audio;
    uint64_t seq = 0;
    uint32_t sample_rate = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto vit = views_.find(view_name);
        if (vit == views_.end() || vit->second.kind != CALIPER_NET_KIND_AUDIO) return false;
        ViewRecord& vr = vit->second;
        if (!vr.latest_audio_snap.has_value()) return true;
        cached_audio = vr.latest_audio_snap;
        sample_rate = vr.audio_sample_rate;
        seq = ++vr.seq;
    }
    auto snap = make_net_snap(view_name, seq, mono_ns(), *cached_audio);
    snap->sample_rate = sample_rate;
    std::lock_guard<std::mutex> lk(mu_);
    if (net_) net_->publish_snap(group_id, std::move(snap));
    return true;
}

bool SessionImpl::audio_publish_f32(const std::string& name, const float* samples, int64_t frames,
                                    int64_t channels, int sample_rate, const AudioOptions& opts,
                                    uint64_t now) {
    const size_t total = static_cast<size_t>(frames) * static_cast<size_t>(channels);
    float lo = samples[0];
    float hi = samples[0];
    double sum_sq = 0.0;
    for (size_t i = 0; i < total; ++i) {
        const float v = samples[i];
        if (!std::isfinite(v)) {
            throw std::invalid_argument("audio samples must be finite (no NaN or Inf)");
        }
        if (v < lo) lo = v;
        if (v > hi) hi = v;
        const double d = static_cast<double>(v);
        sum_sq += d * d;
    }
    const double rms = std::sqrt(sum_sq / static_cast<double>(total));

    PreparedSnapshot ps;
    ps.kind = CALIPER_NET_KIND_AUDIO;
    ps.dtype = CALIPER_NET_DTYPE_F32;
    ps.shape = {frames, channels};
    ps.colormap = 0;
    ps.flags = 0;
    ps.vmin = 0.0;
    ps.vmax = 1.0;
    ps.stats = {static_cast<double>(lo), static_cast<double>(hi), rms};
    ps.data.resize(total * sizeof(float));
    std::memcpy(ps.data.data(), samples, ps.data.size());

    SourceDesc src;
    src.name = "samples";
    src.dims = {"frame", "channel"};
    src.sizes = {frames, channels};
    src.dtype = "f32";

    OfferDesc offer;
    offer.name = name;
    offer.kind = CALIPER_NET_KIND_AUDIO;
    offer.sources = {src};
    offer.default_view = Json::object();

    bool views_changed = false;
    bool local_active = false;
    uint64_t seq = 0;
    std::vector<int64_t> target_groups;
    const uint32_t rate_hz_u32 = static_cast<uint32_t>(sample_rate);

    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!effective_audio_locked()) return false;
        auto [it, inserted] = views_.try_emplace(name);
        ViewRecord& vr = it->second;
        bool offer_changed = false;
        if (inserted) {
            vr.id = next_view_id_++;
            vr.name = name;
            view_order_.push_back(name);
            views_changed = true;
        } else if (!offers_equal(vr.offer, offer) || vr.audio_sample_rate != rate_hz_u32) {
            views_changed = true;
            offer_changed = !offers_equal(vr.offer, offer);
        }
        vr.kind = CALIPER_NET_KIND_AUDIO;
        vr.offer = offer;
        vr.audio_sample_rate = rate_hz_u32;
        vr.rate_hz = opts.rate_hz.value_or(inserted ? 0.0 : vr.rate_hz);
        vr.last_emit_ns = now;
        vr.seq++;
        seq = vr.seq;
        vr.latest_audio_snap = ps;
        local_active = local_.is_open();

        if (offer_changed) {
            reconcile_groups_locked(name, offer);
        }
        for (const auto& [gid, gr] : groups_) {
            if (gr.view == name && !gr.members.empty()) target_groups.push_back(gid);
        }
    }

    if (views_changed) sync_views();

    if (local_active) {
        std::lock_guard<std::mutex> lk(mu_);
        if (local_.is_open()) local_.publish_audio_snapshot(name, ps, now, rate_hz_u32);
    }

    if (!target_groups.empty()) {
        auto snap = make_net_snap(name, seq, now, ps);
        snap->sample_rate = rate_hz_u32;
        std::lock_guard<std::mutex> lk(mu_);
        if (net_) {
            for (int64_t gid : target_groups) net_->publish_snap(gid, snap);
        }
    }
    return true;
}

bool SessionImpl::audio(const std::string& name, const float* samples, size_t frames, int channels,
                        int sample_rate, const AudioOptions& opts) {
    if (!samples) throw std::invalid_argument("audio samples pointer must not be null");
    if (frames > static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
        throw std::invalid_argument("audio payload exceeds maximum frame byte limit");
    }
    validate_audio_meta(name, sample_rate, opts, static_cast<int64_t>(frames), static_cast<int64_t>(channels));

    const uint64_t now = mono_ns();
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!effective_audio_locked()) return false;
        auto it = views_.find(name);
        if (it != views_.end() && it->second.seq > 0) {
            const double rate = opts.rate_hz.value_or(it->second.rate_hz);
            if (rate > 0.0) {
                const uint64_t interval_ns = static_cast<uint64_t>(1e9 / rate);
                if (now - it->second.last_emit_ns < interval_ns) return false;
            }
        }
    }

    return audio_publish_f32(name, samples, static_cast<int64_t>(frames), static_cast<int64_t>(channels),
                             sample_rate, opts, now);
}

bool SessionImpl::audio(const std::string& name, const TensorView& samples, int sample_rate,
                        const AudioOptions& opts) {
    int64_t frames = 0;
    int64_t channels = 0;
    validate_audio_tensor_meta(name, samples, sample_rate, opts, &frames, &channels);

    const uint64_t now = mono_ns();
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!effective_audio_locked()) return false;
        auto it = views_.find(name);
        if (it != views_.end() && it->second.seq > 0) {
            const double rate = opts.rate_hz.value_or(it->second.rate_hz);
            if (rate > 0.0) {
                const uint64_t interval_ns = static_cast<uint64_t>(1e9 / rate);
                if (now - it->second.last_emit_ns < interval_ns) return false;
            }
        }
    }

    TensorView cpu = ensure_cpu(samples, mtl_contents_fn());
    const size_t expected = static_cast<size_t>(frames) * static_cast<size_t>(channels);
    if (cpu.dtype == DType::F32 && cpu.is_contiguous() && static_cast<size_t>(cpu.numel()) == expected &&
        cpu.data != nullptr) {
        const auto* ptr =
            reinterpret_cast<const float*>(static_cast<const uint8_t*>(cpu.data) + cpu.byte_offset);
        return audio_publish_f32(name, ptr, frames, channels, sample_rate, opts, now);
    }
    std::vector<float> f = copy_to_f32(cpu);
    if (f.size() != expected) {
        throw std::runtime_error("audio: staged CPU tensor element count mismatch");
    }
    return audio_publish_f32(name, f.data(), frames, channels, sample_rate, opts, now);
}

void SessionImpl::offer(const std::string& view_name, const std::vector<OfferSource>& sources,
                        const OfferOptions& opts) {
    if (!valid_view_name(view_name)) throw std::invalid_argument("invalid view name: '" + view_name + "'");
    if (sources.empty()) throw std::invalid_argument("offer() requires at least one source");
    const int32_t cmap = colormap_index(opts.cmap);
    const int64_t kind = static_cast<int64_t>(opts.kind);
    if (kind == CALIPER_NET_KIND_AUDIO) {
        throw std::invalid_argument("use Session::audio() to publish audio views");
    }

    OfferDesc offer_desc;
    offer_desc.name = view_name;
    offer_desc.kind = kind;
    std::map<std::string, std::function<TensorView()>> getters;

    for (const auto& s : sources) {
        if (s.name.empty()) throw std::invalid_argument("offer source name must not be empty");
        SourceDesc ss;
        ss.name = s.name;
        ss.sizes = s.sizes;
        ss.dims = s.dims.empty() ? default_dim_names(s.sizes.size(), kind) : s.dims;
        if (ss.dims.size() != ss.sizes.size()) {
            throw std::invalid_argument("offer source '" + s.name + "': dims length must match sizes length");
        }
        ss.dtype = dtype_name(s.dtype.value_or(DType::F32));
        offer_desc.sources.push_back(std::move(ss));
        if (s.getter) getters[s.name] = s.getter;
    }

    if (!opts.default_data_view_json.empty()) {
        Json parsed;
        std::string err;
        if (!Json::parse(opts.default_data_view_json.data(), opts.default_data_view_json.size(), &parsed, &err,
                         CALIPER_NET_MAX_JSON_DEPTH)) {
            throw std::invalid_argument("invalid default_data_view JSON: " + err);
        }
        offer_desc.default_view = resolve_data_view(offer_desc, parsed, series_retain_);
    } else {
        offer_desc.default_view = auto_default_data_view(offer_desc);
    }

    {
        std::lock_guard<std::mutex> lk(mu_);
        auto [it, inserted] = views_.try_emplace(view_name);
        ViewRecord& vr = it->second;
        if (inserted) {
            vr.id = next_view_id_++;
            vr.epoch = next_epoch_++;
            vr.name = view_name;
            view_order_.push_back(view_name);
        }
        // A call that started before this offer does not publish to it.
        vr.epoch = next_epoch_++;
#ifdef __linux__
        if (local_.is_open()) local_.set_view_epoch(view_name, vr.epoch);
#endif
        vr.kind = kind;
        vr.offer = std::move(offer_desc);
        vr.getters = std::move(getters);
        vr.colormap = cmap;
        vr.vmin = opts.vmin;
        vr.vmax = opts.vmax;
        vr.rate_hz = opts.rate_hz.value_or(kDefaultRateHz);
        vr.is_offer = true;
    }

    if (!opts.dim_items.empty()) {
        controls_->set_view_items(view_name, kind, "", opts.dim_items);
    }
    sync_views();
}

void SessionImpl::update_source(const std::string& view_name, const std::string& source_name,
                                const TensorView& tensor) {
    update_source(view_name, source_name, tensor, nullptr);
}

void SessionImpl::update_source(const std::string& view_name, const std::string& source_name,
                                const TensorView& tensor, const CallEpoch* started) {
    if (tensor.empty()) return;
    const uint64_t now = mono_ns();
    std::vector<std::pair<int64_t, Json>> targets;
    SourceDesc src_desc;
    int64_t kind = CALIPER_NET_KIND_HEATMAP;
    int32_t cmap = CALIPER_NET_COLORMAP_VIRIDIS;
    std::optional<double> vmin, vmax;
    bool raw = false;
    bool local_hit = false;
    bool offer_changed = false;
    Json default_dv;
    OfferDesc offer_snapshot;
    uint64_t seq = 0;

    std::vector<int64_t> eff_shape = tensor.shape;
    CallEpoch call;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto vit = views_.find(view_name);
        if (vit == views_.end()) return;
        // The getter of trigger_source() ran outside the lock.
        if (started && !call_current_locked(view_name, *started)) return;
        call = call_epoch_locked(view_name);
        ViewRecord& vr = vit->second;
        kind = vr.kind;
        cmap = vr.colormap;
        vmin = vr.vmin;
        vmax = vr.vmax;
        raw = vr.raw;
        if (kind == CALIPER_NET_KIND_HEATMAP) {
            if (eff_shape.empty()) eff_shape = {1, 1};
            else if (eff_shape.size() == 1) eff_shape = {1, eff_shape[0]};
        }
        auto maybe_sizes = dim_sizes_for_kind(kind, eff_shape, tensor.dtype == DType::U8);
        if (!maybe_sizes.has_value()) return;
        const std::vector<int64_t>& new_sizes = *maybe_sizes;
        const std::string new_dt = dtype_name(tensor.dtype);

        bool found = false;
        for (auto& s : vr.offer.sources) {
            if (s.name == source_name) {
                if (s.sizes != new_sizes || s.dtype != new_dt) {
                    s.sizes = new_sizes;
                    s.dtype = new_dt;
                    if (s.dims.size() != new_sizes.size()) {
                        s.dims = default_dim_names(new_sizes.size(), vr.kind);
                    }
                    offer_changed = true;
                }
                src_desc = s;
                found = true;
                break;
            }
        }
        if (!found) return;
        if (offer_changed) {
            try {
                vr.offer.default_view = resolve_data_view(vr.offer, vr.offer.default_view, series_retain_);
            } catch (const DataViewError&) {
                vr.offer.default_view = auto_default_data_view(vr.offer);
            }
        }
        offer_snapshot = vr.offer;
        if (local_.is_open() && local_selects(vr.offer, source_name)) {
            local_hit = true;
            default_dv = vr.offer.default_view;
        }
        for (const auto& [gid, gr] : groups_) {
            if (gr.view != view_name || gr.members.empty()) continue;
            const Json* sv = gr.resolved_dv.find("source");
            if (sv && sv->is_string() && sv->as_string() == source_name) {
                targets.emplace_back(gid, gr.resolved_dv);
            }
        }
        if (local_hit || !targets.empty()) {
            seq = ++vr.seq;
        }
    }

    if (!local_hit && targets.empty()) {
        if (offer_changed) sync_views();
        return;
    }

#ifdef __linux__
    // Only the local selection of a supported transform writes a CUDA slot.
    std::optional<CudaPlan> plan;
    std::unique_ptr<CudaWrite> work;
    if (local_hit && local_cuda(tensor)) {
        plan = cuda_heatmap(src_desc, kind, default_dv, cmap, vmin, vmax, raw);
        if (plan) work = cuda_stage(tensor)->begin(tensor, nullptr);
    }
    TensorView owned = work ? tensor : copy_cpu_owned(ensure_cpu(tensor, mtl_contents_fn()));
#else
    TensorView owned = copy_cpu_owned(ensure_cpu(tensor, mtl_contents_fn()));
#endif
    if (kind == CALIPER_NET_KIND_HEATMAP && owned.shape != eff_shape) {
        owned.shape = eff_shape;
        owned.strides.clear();
    }
#ifdef __linux__
    CudaTicket ticket;
    bool network = false;
#endif
    {
        // The host copy or the callback above can wait. Stop when the session
        // was reopened or the view was removed or offered again meanwhile.
        std::lock_guard<std::mutex> lk(mu_);
        auto vit = views_.find(view_name);
        if (vit == views_.end() || !call_current_locked(view_name, call)) return;
#ifdef __linux__
        if (work) {
            ticket = local_.reserve(view_name, *plan, tensor.device.index, now, call.view);
            network = net_ != nullptr;
            local_hit = false;
        } else
#endif
            vit->second.latest_tensors[source_name] = owned;
    }
#ifdef __linux__
    if (work) {
        bool observed = true;
        if (ticket) {
            ticket.write(std::move(work), owned, nullptr);
        } else if (network) {
            // No slot is free. The network data of the call takes the host route.
            owned = copy_cpu_owned(ensure_cpu(tensor, mtl_contents_fn()));
            if (kind == CALIPER_NET_KIND_HEATMAP && owned.shape != eff_shape) {
                owned.shape = eff_shape;
                owned.strides.clear();
            }
        } else {
            observed = false;
        }
        if (observed) {
            TensorView previous;  // Released after the lock.
            std::lock_guard<std::mutex> lk(mu_);
            auto vit = views_.find(view_name);
            if (vit == views_.end() || !call_current_locked(view_name, call)) return;
            previous = std::exchange(vit->second.latest_tensors[source_name], owned);
        }
    }
#endif
    if (offer_changed) sync_views();
    if (local_hit || !targets.empty()) owned = ensure_cpu(owned);

    if (local_hit) {
        try {
            PreparedSnapshot ps = apply_data_view(owned, src_desc, kind, default_dv, cmap, vmin, vmax, raw);
            std::lock_guard<std::mutex> lk(mu_);
            if (!call_current_locked(view_name, call)) return;
            if (local_.is_open()) local_.publish_snapshot(view_name, ps, now);
        } catch (...) {
        }
    }

    for (const auto& [gid, dv] : targets) {
        Json eff_dv = dv;
        try {
            eff_dv = resolve_data_view(offer_snapshot, dv, series_retain_);
        } catch (const DataViewError&) {
            Json req = Json::object();
            req.set("source", source_name);
            try {
                eff_dv = resolve_data_view(offer_snapshot, req, series_retain_);
            } catch (...) {
                continue;
            }
        }
        try {
            PreparedSnapshot ps = apply_data_view(owned, src_desc, kind, eff_dv, cmap, vmin, vmax, raw);
            auto snap = make_net_snap(view_name, seq, now, ps);
            std::lock_guard<std::mutex> lk(mu_);
            if (!call_current_locked(view_name, call)) return;
            if (net_) net_->publish_snap(gid, std::move(snap));
        } catch (...) {
        }
    }
}

void SessionImpl::trigger_source(const std::string& view_name, const std::string& source_name) {
    std::function<TensorView()> getter;
    bool needed = false;
    CallEpoch call;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto vit = views_.find(view_name);
        if (vit == views_.end()) return;
        call = call_epoch_locked(view_name);
        const ViewRecord& vr = vit->second;
        auto git = vr.getters.find(source_name);
        if (git == vr.getters.end()) return;
        getter = git->second;
        if (local_.is_open() && local_selects(vr.offer, source_name)) needed = true;
        if (!needed) {
            for (const auto& [gid, gr] : groups_) {
                if (gr.view != view_name || gr.members.empty()) continue;
                const Json* sv = gr.resolved_dv.find("source");
                if (sv && sv->is_string() && sv->as_string() == source_name) {
                    needed = true;
                    break;
                }
            }
        }
    }
    if (!needed || !getter) return;
    TensorView tv = getter();
    update_source(view_name, source_name, tv, &call);
}

void SessionImpl::set_data_view(const std::string& view_name, const std::string& data_view_json) {
    Json parsed;
    std::string err;
    if (!Json::parse(data_view_json.data(), data_view_json.size(), &parsed, &err, CALIPER_NET_MAX_JSON_DEPTH)) {
        throw std::invalid_argument("invalid data_view JSON: " + err);
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto vit = views_.find(view_name);
        if (vit == views_.end()) throw std::invalid_argument("no view named '" + view_name + "'");
        if (vit->second.kind == CALIPER_NET_KIND_AUDIO) {
            if (!parsed.is_null() && (!parsed.is_object() || parsed.size() != 0)) {
                throw std::invalid_argument("audio views do not accept a non-empty data_view");
            }
            vit->second.offer.default_view = Json::object();
        } else {
            vit->second.offer.default_view = resolve_data_view(vit->second.offer, parsed, series_retain_);
        }
    }
    sync_views();
}

std::string SessionImpl::data_view(const std::string& view_name) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto vit = views_.find(view_name);
    if (vit == views_.end()) return {};
    return vit->second.offer.default_view.is_null() ? std::string() : vit->second.offer.default_view.dump();
}

void SessionImpl::remove(const std::string& name) {
    bool existed = false;
    // The record leaves the map under the lock. Its observations release
    // their device memory after the lock.
    std::map<std::string, ViewRecord>::node_type removed;
    {
        std::lock_guard<std::mutex> lk(mu_);
        initial_views_.erase(name);
        auto vit = views_.find(name);
        if (vit != views_.end()) {
            existed = true;
            removed = views_.extract(vit);
            view_order_.erase(std::remove(view_order_.begin(), view_order_.end(), name), view_order_.end());
        }
        // Close and erase all network subscriptions and groups referencing this view.
        std::vector<std::pair<ConnId, uint32_t>> to_drop;
        for (const auto& [key, sub] : subs_) {
            if (sub.view == name) to_drop.push_back(key);
        }
        for (const auto& [conn, sub_id] : to_drop) {
            drop_sub_locked(conn, sub_id);
            if (net_) net_->sub_close(conn, sub_id);
        }
        for (auto git = groups_.begin(); git != groups_.end();) {
            if (git->second.view == name) {
                group_by_key_.erase({git->second.view, git->second.dv_key});
                git = groups_.erase(git);
            } else {
                ++git;
            }
        }
        for (auto kit = group_by_key_.begin(); kit != group_by_key_.end();) {
            if (kit->first.first == name) kit = group_by_key_.erase(kit);
            else ++kit;
        }
        if (local_.is_open()) local_.remove_view(name);
        if (net_) net_->series_drop(name);
    }
    controls_->forget_view_items(name);
    if (existed) sync_views();
}

// ---- Publish & GPU programs -------------------------------------------------

void SessionImpl::publish(const std::string& name, const TensorView& tensor) {
    programs_.publish_tensor(name, tensor);
}

void SessionImpl::unpublish(const std::string& name) { programs_.unpublish_tensor(name); }

void SessionImpl::enable_programs(bool enabled) {
    std::lock_guard<std::mutex> lk(mu_);
    programs_enabled_ = enabled;
    if (net_) net_->enable_programs(enabled);
}

void SessionImpl::enable_interventions(bool enabled) {
    std::lock_guard<std::mutex> lk(mu_);
    interventions_enabled_ = enabled;
    if (net_) net_->enable_interventions(enabled);
}

void SessionImpl::set_pre_program_sync(std::function<void()> fn) { programs_.set_pre_sync(std::move(fn)); }

bool SessionImpl::producer_loaded() const { return programs_.is_producer_loaded(); }

// ---- Scenes -----------------------------------------------------------------

std::shared_ptr<SceneImpl> SessionImpl::scene(const std::string& name, const SceneOptions& opts) {
    if (!valid_view_name(name)) throw std::invalid_argument("invalid scene name: '" + name + "'");
    std::optional<Json> parsed_view_camera;
    if (!opts.view_camera_json.empty()) {
        Json vc;
        std::string err;
        if (!Json::parse(opts.view_camera_json.data(), opts.view_camera_json.size(), &vc, &err,
                         CALIPER_NET_MAX_JSON_DEPTH) ||
            !vc.is_object()) {
            throw std::invalid_argument("invalid view_camera JSON: " +
                                        (err.empty() ? std::string("expected a JSON object") : err));
        }
        parsed_view_camera = std::move(vc);
    }
    bool views_changed = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto [it, inserted] = views_.try_emplace(name);
        ViewRecord& vr = it->second;
        if (inserted) {
            vr.id = next_view_id_++;
            vr.epoch = next_epoch_++;
            vr.name = name;
            vr.kind = CALIPER_NET_KIND_SCENE;
            vr.is_scene = true;
            vr.scene = std::make_shared<SceneRecord>();
            vr.scene->name = name;
            vr.scene->is_3d = opts.is_3d;
            vr.scene->up = opts.up.empty() ? (opts.is_3d ? "+y" : "-y") : opts.up;
            vr.scene->units = opts.units.empty() ? "m" : opts.units;
            vr.scene->rate_hz = opts.rate_hz.value_or(kDefaultRateHz);
            if (parsed_view_camera.has_value()) {
                vr.scene->view_camera = std::move(*parsed_view_camera);
            }
            view_order_.push_back(name);
            views_changed = true;
        } else if (!vr.is_scene || !vr.scene) {
            throw std::invalid_argument("view '" + name + "' already exists and is not a scene");
        }
    }
    if (views_changed) sync_views();

    auto si = std::make_shared<SceneImpl>();
    si->session = shared_from_this();
    si->name = name;
    return si;
}

bool SessionImpl::scene_is_3d(const std::string& name) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = views_.find(name);
    return it != views_.end() && it->second.scene && it->second.scene->is_3d;
}

bool SessionImpl::scene_watched(const std::string& name) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = views_.find(name);
    return it != views_.end() && it->second.scene && !it->second.scene->subs.empty();
}

bool SessionImpl::emit_scene_batch(
    const std::string& scene_name, const std::string& path, const std::string& part, bool is_static,
    std::optional<double> rate_hz,
    const std::function<SceneBatch(int dims, const std::string& prog_id, uint64_t seq, uint64_t stamp_ns,
                                   uint64_t step)>& builder) {
    const uint64_t now = mono_ns();
    int dims = 3;
    std::string prog_id;
    uint64_t seq = 0;

    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = views_.find(scene_name);
        if (it == views_.end() || !it->second.scene) return false;
        ViewRecord& vr = it->second;
        const auto key = std::make_pair(path, part);
        if (!is_static && part != CALIPER_NET_PART_CAMERA) {
            const double r = rate_hz.value_or(vr.scene->rate_hz);
            auto lit = vr.scene_last_emit_ns.find(key);
            if (r > 0.0 && lit != vr.scene_last_emit_ns.end()) {
                const uint64_t interval_ns = static_cast<uint64_t>(1e9 / r);
                if (now - lit->second < interval_ns) return false;
            }
        }
        dims = vr.scene->dims_at(path);
        auto pit = vr.scene_prog_ids.find(key);
        if (pit == vr.scene_prog_ids.end()) {
            prog_id = "scene." + std::to_string(next_scene_prog_++);
            vr.scene_prog_ids[key] = prog_id;
        } else {
            prog_id = pit->second;
        }
        seq = vr.scene->next_seq();
        vr.scene_last_emit_ns[key] = now;
    }

    const int64_t step_val = std::max<int64_t>(0, controls_->current_step());
    SceneBatch batch = builder(dims, prog_id, seq, now, static_cast<uint64_t>(step_val));

    std::lock_guard<std::mutex> lk(mu_);
    auto it = views_.find(scene_name);
    if (it == views_.end() || !it->second.scene) return false;
    SceneRecord& sr = *it->second.scene;

    if (part == CALIPER_NET_PART_CAMERA) {
        sr.cameras[path] = batch;
    } else if (is_static) {
        sr.static_batches[{path, part}] = batch;
    } else {
        sr.held_batches[{path, part}] = batch;
    }

    if (net_) {
        const auto pkey = std::make_pair(path, part);
        const bool must_deliver = is_static || part == CALIPER_NET_PART_CAMERA;
        bool wake_pump = false;
        for (auto& sub : sr.subs) {
            if (!must_deliver && sub.interval_s > 0.0) {
                auto lit = sub.last_sent_ns.find(pkey);
                const uint64_t min_ns = static_cast<uint64_t>(sub.interval_s * 1e9);
                if (lit != sub.last_sent_ns.end() && now - lit->second < min_ns) continue;
            }
            const bool backlogged = !sub.pending_state.empty() || net_->queued(sub.conn) >= caliper_net::kSceneBacklog;
            if (!must_deliver && backlogged) continue;
            auto frames = encode_scene_batch(sub.sub, sr.name, batch, /*state=*/false, sub.piece_form,
                                             &next_split_version_);
            sub.last_sent_ns[pkey] = now;
            for (auto& f : frames) {
                if (!f) continue;
                if (sub.pending_state.empty() && net_->queued(sub.conn) < caliper_net::kSceneBacklog) {
                    net_->send_bytes(sub.conn, f->data(), f->size(), /*scene=*/true);
                } else {
                    sub.pending_state.push_back(std::move(f));
                    wake_pump = true;
                }
            }
        }
        if (wake_pump) net_->wake();
    }
    return true;
}

bool SessionImpl::scene_boxes(const std::string& name, const std::string& path, const TensorView& centers,
                              const TensorView& half_sizes, const SceneBoxesOptions& opts) {
    auto mtl = mtl_contents_fn();
    TensorView c_cpu = ensure_cpu(centers, mtl);
    TensorView h_cpu = ensure_cpu(half_sizes, mtl);
    SceneBoxesOptions cpu_opts = opts;
    if (opts.rotations) cpu_opts.rotations = ensure_cpu(*opts.rotations, mtl);
    if (opts.colors) cpu_opts.colors = ensure_cpu(*opts.colors, mtl);
    if (opts.class_ids) cpu_opts.class_ids = ensure_cpu(*opts.class_ids, mtl);
    return emit_scene_batch(
        name, path, CALIPER_NET_PART_BOXES, opts.is_static, opts.rate_hz,
        [&](int dims, const std::string& prog_id, uint64_t seq, uint64_t stamp_ns, uint64_t step) {
            return build_boxes_batch(name, path, dims, prog_id, seq, stamp_ns, step, c_cpu, h_cpu, cpu_opts);
        });
}

bool SessionImpl::scene_points(const std::string& name, const std::string& path, const TensorView& positions,
                               const ScenePointsOptions& opts) {
    auto mtl = mtl_contents_fn();
    TensorView p_cpu = ensure_cpu(positions, mtl);
    ScenePointsOptions cpu_opts = opts;
    if (opts.colors) cpu_opts.colors = ensure_cpu(*opts.colors, mtl);
    if (opts.values) cpu_opts.values = ensure_cpu(*opts.values, mtl);
    if (opts.class_ids) cpu_opts.class_ids = ensure_cpu(*opts.class_ids, mtl);
    if (opts.radii) cpu_opts.radii = ensure_cpu(*opts.radii, mtl);
    return emit_scene_batch(
        name, path, CALIPER_NET_PART_POINTS, opts.is_static, opts.rate_hz,
        [&](int dims, const std::string& prog_id, uint64_t seq, uint64_t stamp_ns, uint64_t step) {
            return build_points_batch(name, path, dims, prog_id, seq, stamp_ns, step, p_cpu, cpu_opts);
        });
}

bool SessionImpl::scene_lines(const std::string& name, const std::string& path, const TensorView& positions,
                              const SceneLinesOptions& opts) {
    auto mtl = mtl_contents_fn();
    TensorView p_cpu = ensure_cpu(positions, mtl);
    SceneLinesOptions cpu_opts = opts;
    if (opts.strip_lengths) cpu_opts.strip_lengths = ensure_cpu(*opts.strip_lengths, mtl);
    if (opts.indices) cpu_opts.indices = ensure_cpu(*opts.indices, mtl);
    if (opts.colors) cpu_opts.colors = ensure_cpu(*opts.colors, mtl);
    if (opts.values) cpu_opts.values = ensure_cpu(*opts.values, mtl);
    return emit_scene_batch(
        name, path, CALIPER_NET_PART_LINES, opts.is_static, opts.rate_hz,
        [&](int dims, const std::string& prog_id, uint64_t seq, uint64_t stamp_ns, uint64_t step) {
            return build_lines_batch(name, path, dims, prog_id, seq, stamp_ns, step, p_cpu, cpu_opts);
        });
}

bool SessionImpl::scene_arrows(const std::string& name, const std::string& path, const TensorView& origins,
                               const TensorView& vectors, const SceneArrowsOptions& opts) {
    auto mtl = mtl_contents_fn();
    TensorView o_cpu = ensure_cpu(origins, mtl);
    TensorView v_cpu = ensure_cpu(vectors, mtl);
    SceneArrowsOptions cpu_opts = opts;
    if (opts.colors) cpu_opts.colors = ensure_cpu(*opts.colors, mtl);
    if (opts.values) cpu_opts.values = ensure_cpu(*opts.values, mtl);
    return emit_scene_batch(
        name, path, CALIPER_NET_PART_ARROWS, opts.is_static, opts.rate_hz,
        [&](int dims, const std::string& prog_id, uint64_t seq, uint64_t stamp_ns, uint64_t step) {
            return build_arrows_batch(name, path, dims, prog_id, seq, stamp_ns, step, o_cpu, v_cpu, cpu_opts);
        });
}

bool SessionImpl::scene_mesh(const std::string& name, const std::string& path, const TensorView& positions,
                             const SceneMeshOptions& opts) {
    auto mtl = mtl_contents_fn();
    TensorView p_cpu = ensure_cpu(positions, mtl);
    SceneMeshOptions cpu_opts = opts;
    if (opts.indices) cpu_opts.indices = ensure_cpu(*opts.indices, mtl);
    if (opts.normals) cpu_opts.normals = ensure_cpu(*opts.normals, mtl);
    if (opts.colors) cpu_opts.colors = ensure_cpu(*opts.colors, mtl);
    if (opts.values) cpu_opts.values = ensure_cpu(*opts.values, mtl);
    if (opts.uvs) cpu_opts.uvs = ensure_cpu(*opts.uvs, mtl);
    if (opts.texture) cpu_opts.texture = ensure_cpu(*opts.texture, mtl);
    return emit_scene_batch(
        name, path, CALIPER_NET_PART_MESH, opts.is_static, opts.rate_hz,
        [&](int dims, const std::string& prog_id, uint64_t seq, uint64_t stamp_ns, uint64_t step) {
            return build_mesh_batch(name, path, dims, prog_id, seq, stamp_ns, step, p_cpu, cpu_opts);
        });
}

bool SessionImpl::scene_image(const std::string& name, const std::string& path, const TensorView& pixels,
                              const SceneImageOptions& opts) {
    TensorView px_cpu = ensure_cpu(pixels, mtl_contents_fn());
    return emit_scene_batch(
        name, path, CALIPER_NET_PART_IMAGE, opts.is_static, opts.rate_hz,
        [&](int, const std::string& prog_id, uint64_t seq, uint64_t stamp_ns, uint64_t step) {
            return build_image_batch(name, path, prog_id, seq, stamp_ns, step, px_cpu, opts);
        });
}

bool SessionImpl::scene_depth(const std::string& name, const std::string& path, const TensorView& pixels,
                              const SceneDepthOptions& opts) {
    TensorView px_cpu = ensure_cpu(pixels, mtl_contents_fn());
    return emit_scene_batch(
        name, path, CALIPER_NET_PART_IMAGE, opts.is_static, opts.rate_hz,
        [&](int, const std::string& prog_id, uint64_t seq, uint64_t stamp_ns, uint64_t step) {
            return build_depth_batch(name, path, prog_id, seq, stamp_ns, step, px_cpu, opts);
        });
}

bool SessionImpl::scene_segmentation(const std::string& name, const std::string& path, const TensorView& pixels,
                                     const SceneSegmentationOptions& opts) {
    TensorView px_cpu = ensure_cpu(pixels, mtl_contents_fn());
    return emit_scene_batch(
        name, path, CALIPER_NET_PART_IMAGE, opts.is_static, opts.rate_hz,
        [&](int, const std::string& prog_id, uint64_t seq, uint64_t stamp_ns, uint64_t step) {
            return build_segmentation_batch(name, path, prog_id, seq, stamp_ns, step, px_cpu, opts);
        });
}

bool SessionImpl::scene_camera(const std::string& name, const std::string& path, const SceneCameraOptions& opts) {
    return emit_scene_batch(
        name, path, CALIPER_NET_PART_CAMERA, opts.is_static, std::nullopt,
        [&](int, const std::string&, uint64_t seq, uint64_t stamp_ns, uint64_t step) {
            return build_camera_batch(name, path, seq, stamp_ns, step, opts);
        });
}

bool SessionImpl::scene_transform(const std::string& name, const std::string& path,
                                  const std::array<float, 16>& col_major_4x4, bool is_static) {
    if (path.empty()) throw std::invalid_argument("transform() requires a non-empty entity path");
    std::lock_guard<std::mutex> lk(mu_);
    auto it = views_.find(name);
    if (it == views_.end() || !it->second.scene) return false;
    SceneRecord& sr = *it->second.scene;
    SceneTransformItem item;
    item.path = path;
    item.seq = sr.next_seq();
    item.stamp_ns = mono_ns();
    item.is_static = is_static;
    item.matrix = col_major_4x4;
    sr.transforms[path] = item;
    if (net_) {
        bool wake_pump = false;
        for (auto& sub : sr.subs) {
            SharedBytes f = encode_scene_transforms(sub.sub, sr.name, {item}, is_static, /*state=*/false);
            if (!f) continue;
            if (sub.pending_state.empty() && net_->queued(sub.conn) < caliper_net::kSceneBacklog) {
                net_->send_bytes(sub.conn, f->data(), f->size(), /*scene=*/true);
            } else {
                sub.pending_state.push_back(std::move(f));
                wake_pump = true;
            }
        }
        if (wake_pump) net_->wake();
    }
    return true;
}

bool SessionImpl::scene_classes(const std::string& name, const std::vector<SceneClassEntry>& entries,
                                bool is_static) {
    std::map<int32_t, SceneClassEntry> sorted;
    for (const auto& e : entries) {
        if (e.id >= 0) sorted[e.id] = e;
    }
    Json arr = Json::array();
    for (const auto& [id, e] : sorted) {
        Json item = Json::object();
        item.set("id", static_cast<int64_t>(e.id));
        item.set("label", e.label);
        const auto col = e.color.value_or(kSceneDefaultPalette[static_cast<size_t>(e.id) % kSceneDefaultPalette.size()]);
        Json c = Json::array();
        for (uint8_t v : col) c.push(static_cast<int64_t>(v));
        item.set("color", std::move(c));
        arr.push(std::move(item));
    }
    std::lock_guard<std::mutex> lk(mu_);
    auto it = views_.find(name);
    if (it == views_.end() || !it->second.scene) return false;
    SceneRecord& sr = *it->second.scene;
    SceneClassesItem item;
    item.seq = sr.next_seq();
    item.stamp_ns = mono_ns();
    item.is_static = is_static;
    item.classes = std::move(arr);
    sr.classes = item;
    if (net_) {
        bool wake_pump = false;
        for (auto& sub : sr.subs) {
            SharedBytes f = encode_scene_classes(sub.sub, sr.name, item, /*state=*/false);
            if (!f) continue;
            if (sub.pending_state.empty() && net_->queued(sub.conn) < caliper_net::kSceneBacklog) {
                net_->send_bytes(sub.conn, f->data(), f->size(), /*scene=*/true);
            } else {
                sub.pending_state.push_back(std::move(f));
                wake_pump = true;
            }
        }
        if (wake_pump) net_->wake();
    }
    return true;
}

bool SessionImpl::scene_clear(const std::string& name, const std::string& path, bool recursive, bool is_static) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = views_.find(name);
    if (it == views_.end() || !it->second.scene) return false;
    SceneRecord& sr = *it->second.scene;
    SceneClearItem item;
    item.path = path;
    item.seq = sr.next_seq();
    item.stamp_ns = mono_ns();
    item.recursive = recursive;
    item.is_static = is_static;
    sr.apply_clear(item);
    if (net_) {
        bool wake_pump = false;
        for (auto& sub : sr.subs) {
            SharedBytes f = encode_scene_clear(sub.sub, sr.name, item, /*state=*/false, /*reset=*/false);
            if (!f) continue;
            if (sub.pending_state.empty() && net_->queued(sub.conn) < caliper_net::kSceneBacklog) {
                net_->send_bytes(sub.conn, f->data(), f->size(), /*scene=*/true);
            } else {
                sub.pending_state.push_back(std::move(f));
                wake_pump = true;
            }
        }
        if (wake_pump) net_->wake();
    }
    return true;
}

// ---- Controls ---------------------------------------------------------------

std::shared_ptr<ParamImpl> SessionImpl::param_double(const std::string& name, double v, const ParamOptions& opts) {
    return controls_->register_number(name, v, opts);
}

std::shared_ptr<ParamImpl> SessionImpl::param_int(const std::string& name, int64_t v, const ParamOptions& opts) {
    return controls_->register_integer(name, v, opts);
}

std::shared_ptr<ParamImpl> SessionImpl::param_bool(const std::string& name, bool v, const ParamOptions& opts) {
    return controls_->register_boolean(name, v, opts);
}

std::shared_ptr<ParamImpl> SessionImpl::param_string(const std::string& name, const std::string& v,
                                                     const ParamOptions& opts) {
    return controls_->register_string(name, v, opts);
}

std::shared_ptr<ActionImpl> SessionImpl::action(const std::string& name, std::function<std::string()> fn,
                                                const ActionOptions& opts) {
    return controls_->register_action(name, std::move(fn), opts);
}

std::shared_ptr<ItemSpaceImpl> SessionImpl::items(const std::string& name, const ItemSpaceOptions& opts) {
    return controls_->register_items(name, opts);
}

bool SessionImpl::pause() { return controls_->pause(); }
void SessionImpl::resume() { controls_->resume(); }
bool SessionImpl::paused() const { return controls_->paused(); }
int64_t SessionImpl::current_step() const { return controls_->current_step(); }

void SessionImpl::step(std::optional<int64_t> step_number) {
    controls_->step(step_number, [this]() {
        if (!closing_.load(std::memory_order_acquire)) {
            programs_.run_at_step(controls_->current_step());
        }
    });
}

void SessionImpl::set_release_grace_ms(int ms) { controls_->set_release_grace_ms(ms); }

}  // namespace detail

// ---- Public handle classes --------------------------------------------------

namespace {

template <typename T>
T json_to_typed(const caliper_net::Json& j);

template <>
double json_to_typed<double>(const caliper_net::Json& j) {
    return j.is_number() ? j.as_double() : 0.0;
}

template <>
int64_t json_to_typed<int64_t>(const caliper_net::Json& j) {
    int64_t v = 0;
    j.get_i64(&v);
    return v;
}

template <>
bool json_to_typed<bool>(const caliper_net::Json& j) {
    return j.is_bool() ? j.as_bool() : false;
}

template <>
std::string json_to_typed<std::string>(const caliper_net::Json& j) {
    return j.is_string() ? j.as_string() : std::string();
}

template <typename T>
caliper_net::Json typed_to_json(const T& v) {
    return caliper_net::Json(v);
}

}  // namespace

template <typename T>
std::string ParamHandle<T>::name() const {
    return impl_ ? impl_->name : std::string();
}

template <typename T>
T ParamHandle<T>::value() const {
    auto owner = impl_ ? impl_->owner.lock() : nullptr;
    if (!owner) return T{};
    return json_to_typed<T>(owner->read_param_value(*impl_));
}

template <typename T>
std::optional<T> ParamHandle<T>::pending() const {
    auto owner = impl_ ? impl_->owner.lock() : nullptr;
    if (!owner) return std::nullopt;
    auto p = owner->read_param_pending(*impl_);
    if (!p.has_value()) return std::nullopt;
    return json_to_typed<T>(*p);
}

template <typename T>
T ParamHandle<T>::set(const T& v) {
    auto owner = impl_ ? impl_->owner.lock() : nullptr;
    if (!owner) throw std::runtime_error("parameter handle is unbound");
    return json_to_typed<T>(owner->script_set_param(*impl_, typed_to_json(v)));
}

template <typename T>
bool ParamHandle<T>::remove() {
    auto owner = impl_ ? impl_->owner.lock() : nullptr;
    if (!owner) return false;
    return owner->remove_param(*impl_);
}

template <typename T>
uint64_t ParamHandle<T>::version() const {
    auto owner = impl_ ? impl_->owner.lock() : nullptr;
    if (!owner) return 0;
    return owner->read_param_version(*impl_);
}

template <typename T>
bool ParamHandle<T>::removed() const {
    auto owner = impl_ ? impl_->owner.lock() : nullptr;
    if (!owner) return true;
    return owner->read_param_removed(*impl_);
}

template class CALIPER_CPP_API ParamHandle<double>;
template class CALIPER_CPP_API ParamHandle<int64_t>;
template class CALIPER_CPP_API ParamHandle<bool>;
template class CALIPER_CPP_API ParamHandle<std::string>;

std::string ActionHandle::name() const { return impl_ ? impl_->name : std::string(); }

std::string ActionHandle::operator()() const {
    if (!impl_ || !impl_->fn) throw std::runtime_error("action handle is unbound");
    return impl_->fn();
}

bool ActionHandle::remove() {
    auto owner = impl_ ? impl_->owner.lock() : nullptr;
    if (!owner) return false;
    return owner->remove_action(*impl_);
}

bool ActionHandle::removed() const {
    auto owner = impl_ ? impl_->owner.lock() : nullptr;
    if (!owner) return true;
    return owner->read_action_removed(*impl_);
}

std::string ItemSpace::name() const { return impl_ ? impl_->name : std::string(); }

std::vector<int64_t> ItemSpace::selection() const {
    auto owner = impl_ ? impl_->owner.lock() : nullptr;
    if (!owner) return {};
    return owner->read_selection(*impl_);
}

bool ItemSpace::truncated() const {
    auto owner = impl_ ? impl_->owner.lock() : nullptr;
    if (!owner) return false;
    return owner->read_truncated(*impl_);
}

std::vector<int64_t> ItemSpace::select(const std::vector<int64_t>& items) {
    auto owner = impl_ ? impl_->owner.lock() : nullptr;
    if (!owner) return {};
    return owner->script_select(*impl_, items);
}

void ItemSpace::clear() {
    auto owner = impl_ ? impl_->owner.lock() : nullptr;
    if (!owner) return;
    owner->script_select(*impl_, {});
}

// ---- Public Scene -----------------------------------------------------------

std::string Scene::name() const { return impl_ ? impl_->name : std::string(); }

bool Scene::is_3d() const {
    auto sess = impl_ ? impl_->session.lock() : nullptr;
    return sess && sess->scene_is_3d(impl_->name);
}

bool Scene::watched() const {
    auto sess = impl_ ? impl_->session.lock() : nullptr;
    return sess && sess->scene_watched(impl_->name);
}

bool Scene::boxes(const std::string& path, const TensorView& centers, const TensorView& half_sizes,
                  const SceneBoxesOptions& opts) {
    auto sess = impl_ ? impl_->session.lock() : nullptr;
    return sess && sess->scene_boxes(impl_->name, path, centers, half_sizes, opts);
}

bool Scene::points(const std::string& path, const TensorView& positions, const ScenePointsOptions& opts) {
    auto sess = impl_ ? impl_->session.lock() : nullptr;
    return sess && sess->scene_points(impl_->name, path, positions, opts);
}

bool Scene::lines(const std::string& path, const TensorView& positions, const SceneLinesOptions& opts) {
    auto sess = impl_ ? impl_->session.lock() : nullptr;
    return sess && sess->scene_lines(impl_->name, path, positions, opts);
}

bool Scene::arrows(const std::string& path, const TensorView& origins, const TensorView& vectors,
                   const SceneArrowsOptions& opts) {
    auto sess = impl_ ? impl_->session.lock() : nullptr;
    return sess && sess->scene_arrows(impl_->name, path, origins, vectors, opts);
}

bool Scene::mesh(const std::string& path, const TensorView& positions, const SceneMeshOptions& opts) {
    auto sess = impl_ ? impl_->session.lock() : nullptr;
    return sess && sess->scene_mesh(impl_->name, path, positions, opts);
}

bool Scene::image(const std::string& path, const TensorView& pixels, const SceneImageOptions& opts) {
    auto sess = impl_ ? impl_->session.lock() : nullptr;
    return sess && sess->scene_image(impl_->name, path, pixels, opts);
}

bool Scene::depth(const std::string& path, const TensorView& pixels, const SceneDepthOptions& opts) {
    auto sess = impl_ ? impl_->session.lock() : nullptr;
    return sess && sess->scene_depth(impl_->name, path, pixels, opts);
}

bool Scene::segmentation(const std::string& path, const TensorView& pixels, const SceneSegmentationOptions& opts) {
    auto sess = impl_ ? impl_->session.lock() : nullptr;
    return sess && sess->scene_segmentation(impl_->name, path, pixels, opts);
}

bool Scene::camera(const std::string& path, const SceneCameraOptions& opts) {
    auto sess = impl_ ? impl_->session.lock() : nullptr;
    return sess && sess->scene_camera(impl_->name, path, opts);
}

bool Scene::transform(const std::string& path, const std::array<float, 16>& col_major_4x4, bool is_static) {
    auto sess = impl_ ? impl_->session.lock() : nullptr;
    return sess && sess->scene_transform(impl_->name, path, col_major_4x4, is_static);
}

bool Scene::classes(const std::vector<SceneClassEntry>& entries, bool is_static) {
    auto sess = impl_ ? impl_->session.lock() : nullptr;
    return sess && sess->scene_classes(impl_->name, entries, is_static);
}

bool Scene::clear(const std::string& path, bool recursive, bool is_static) {
    auto sess = impl_ ? impl_->session.lock() : nullptr;
    return sess && sess->scene_clear(impl_->name, path, recursive, is_static);
}

// ---- detail::SessionLease and detail::WeakSession ---------------------------

namespace detail {

SessionLease::SessionLease(std::shared_ptr<SessionImpl> impl) : impl_(std::move(impl)) {}
SessionLease::~SessionLease() = default;
SessionLease::SessionLease(SessionLease&&) noexcept = default;
SessionLease& SessionLease::operator=(SessionLease&&) noexcept = default;

bool SessionLease::serving() const { return impl_ && impl_->serving(); }
bool SessionLease::connected() const { return impl_ && impl_->connected(); }
void SessionLease::serve(const ServeOptions& opts) {
    if (impl_) impl_->serve(opts);
}
bool SessionLease::show(const TensorView& tensor, const std::string& name, const ShowOptions& opts) {
    return impl_ && impl_->show(tensor, name, opts);
}
bool SessionLease::series(double value, const std::string& name, const SeriesOptions& opts) {
    if (!impl_) return false;
    const float v = static_cast<float>(value);
    return impl_->series(&v, 1, name, opts);
}
void SessionLease::offer(const std::string& view_name, const std::vector<OfferSource>& sources,
                         const OfferOptions& opts) {
    if (impl_) impl_->offer(view_name, sources, opts);
}
void SessionLease::update_source(const std::string& view_name, const std::string& source_name,
                                 const TensorView& tensor) {
    if (impl_) impl_->update_source(view_name, source_name, tensor);
}
void SessionLease::trigger_source(const std::string& view_name, const std::string& source_name) {
    if (impl_) impl_->trigger_source(view_name, source_name);
}
void SessionLease::remove(const std::string& name) {
    if (impl_) impl_->remove(name);
}
void SessionLease::publish(const std::string& name, const TensorView& tensor) {
    if (impl_) impl_->publish(name, tensor);
}
void SessionLease::unpublish(const std::string& name) {
    if (impl_) impl_->unpublish(name);
}
void SessionLease::enable_programs(bool enabled) {
    if (impl_) impl_->enable_programs(enabled);
}
void SessionLease::set_pre_program_sync(std::function<void()> fn) {
    if (impl_) impl_->set_pre_program_sync(std::move(fn));
}
Scene SessionLease::scene(const std::string& name, const SceneOptions& opts) {
    return impl_ ? Scene(impl_->scene(name, opts)) : Scene();
}
ParamHandle<double> SessionLease::param(const std::string& name, double value, const ParamOptions& opts) {
    return impl_ ? ParamHandle<double>(impl_->param_double(name, value, opts)) : ParamHandle<double>();
}
void SessionLease::step(std::optional<int64_t> step_number) {
    if (impl_) impl_->step(step_number);
}

WeakSession::WeakSession(const Session& s) : weak_(s.impl_) {}
WeakSession::~WeakSession() = default;
WeakSession::WeakSession(const WeakSession&) = default;
WeakSession& WeakSession::operator=(const WeakSession&) = default;
WeakSession::WeakSession(WeakSession&&) noexcept = default;
WeakSession& WeakSession::operator=(WeakSession&&) noexcept = default;

SessionLease WeakSession::lock() const { return SessionLease(weak_.lock()); }
bool WeakSession::expired() const noexcept { return weak_.expired(); }

}  // namespace detail

// ---- Public Session ---------------------------------------------------------

Session::Session() : impl_(std::make_shared<detail::SessionImpl>()) { impl_->init_hooks(); }
Session::~Session() {
    if (impl_) impl_->close();
}
Session::Session(Session&&) noexcept = default;
Session& Session::operator=(Session&&) noexcept = default;

void Session::open_local(const LocalOptions& opts) { impl_->open_local(opts); }
void Session::close_local() { impl_->close_local(); }
bool Session::local_open() const { return impl_->local_open(); }
bool Session::local_attached() const { return impl_->local_attached(); }
std::string Session::local_session() const { return impl_->local_session(); }
std::string Session::local_session_file() const { return impl_->local_session_file(); }

void Session::serve(const ServeOptions& opts) { impl_->serve(opts); }
void Session::connect(const std::string& hub_url, const ConnectOptions& opts) { impl_->connect(hub_url, opts); }
void Session::disconnect() { impl_->disconnect(); }
void Session::close() { impl_->close(); }

bool Session::serving() const { return impl_->serving(); }
uint16_t Session::port() const { return impl_->port(); }
std::string Session::url() const { return impl_->url(); }
std::string Session::stream_url() const { return impl_->stream_url(); }
std::string Session::token() const { return impl_->token(); }
std::string Session::session_id() const { return impl_->session_id(); }
int Session::attached() const { return impl_->attached(); }
bool Session::connected() const { return impl_->connected(); }
bool Session::wait_connected(int timeout_ms) const { return impl_->wait_connected(timeout_ms); }

bool Session::show(const TensorView& tensor, const std::string& name, const ShowOptions& opts) {
    return impl_->show(tensor, name, opts);
}

bool Session::points(const TensorView& xyz, const std::string& name, const PointsOptions& opts) {
    return impl_->points(xyz, nullptr, name, opts);
}

bool Session::points(const TensorView& xyz, const TensorView& aux_or_labels, const std::string& name,
                     const PointsOptions& opts) {
    return impl_->points(xyz, &aux_or_labels, name, opts);
}

bool Session::series(double value, const std::string& name, const SeriesOptions& opts) {
    const float v = static_cast<float>(value);
    return impl_->series(&v, 1, name, opts);
}

bool Session::series(const float* values, size_t count, const std::string& name, const SeriesOptions& opts) {
    return impl_->series(values, count, name, opts);
}

bool Session::series(const TensorView& values, const std::string& name, const SeriesOptions& opts) {
    return impl_->series(values, name, opts);
}

bool Session::histogram(const TensorView& values, const std::string& name, const HistogramOptions& opts) {
    return impl_->histogram(values, name, opts);
}

bool Session::audio(const std::string& name, const float* samples, size_t frames, int channels,
                    int sample_rate, const AudioOptions& opts) {
    return impl_->audio(name, samples, frames, channels, sample_rate, opts);
}

bool Session::audio(const std::string& name, const TensorView& samples, int sample_rate,
                    const AudioOptions& opts) {
    return impl_->audio(name, samples, sample_rate, opts);
}

void Session::offer(const std::string& view_name, const std::vector<OfferSource>& sources,
                    const OfferOptions& opts) {
    impl_->offer(view_name, sources, opts);
}

void Session::update_source(const std::string& view_name, const std::string& source_name,
                            const TensorView& tensor) {
    impl_->update_source(view_name, source_name, tensor);
}

void Session::trigger_source(const std::string& view_name, const std::string& source_name) {
    impl_->trigger_source(view_name, source_name);
}

void Session::set_data_view(const std::string& view_name, const std::string& data_view_json) {
    impl_->set_data_view(view_name, data_view_json);
}

std::string Session::data_view(const std::string& view_name) const { return impl_->data_view(view_name); }

void Session::remove(const std::string& name) { impl_->remove(name); }

void Session::publish(const std::string& name, const TensorView& tensor) { impl_->publish(name, tensor); }
void Session::unpublish(const std::string& name) { impl_->unpublish(name); }
void Session::enable_programs(bool enabled) { impl_->enable_programs(enabled); }
void Session::enable_interventions(bool enabled) { impl_->enable_interventions(enabled); }
void Session::enable_audio(bool enabled) { impl_->enable_audio(enabled); }
bool Session::audio_enabled() const { return impl_->audio_enabled(); }
void Session::set_pre_program_sync(std::function<void()> fn) { impl_->set_pre_program_sync(std::move(fn)); }
bool Session::producer_loaded() const { return impl_->producer_loaded(); }

Scene Session::scene(const std::string& name, const SceneOptions& opts) {
    return Scene(impl_->scene(name, opts));
}

Scene Session::scene(const std::string& name, bool is_3d) {
    SceneOptions opts;
    opts.is_3d = is_3d;
    return Scene(impl_->scene(name, opts));
}

ParamHandle<double> Session::param(const std::string& name, double value, const ParamOptions& opts) {
    return ParamHandle<double>(impl_->param_double(name, value, opts));
}

ParamHandle<int64_t> Session::param(const std::string& name, int64_t value, const ParamOptions& opts) {
    return ParamHandle<int64_t>(impl_->param_int(name, value, opts));
}

ParamHandle<bool> Session::param(const std::string& name, bool value, const ParamOptions& opts) {
    return ParamHandle<bool>(impl_->param_bool(name, value, opts));
}

ParamHandle<std::string> Session::param(const std::string& name, const std::string& value,
                                        const ParamOptions& opts) {
    return ParamHandle<std::string>(impl_->param_string(name, value, opts));
}

ParamHandle<std::string> Session::param(const std::string& name, const char* value, const ParamOptions& opts) {
    return ParamHandle<std::string>(impl_->param_string(name, value ? std::string(value) : std::string(), opts));
}

ActionHandle Session::register_action_impl(const std::string& name, std::function<std::string()> fn,
                                           const ActionOptions& opts) {
    return ActionHandle(impl_->action(name, std::move(fn), opts));
}

ItemSpace Session::items(const std::string& name, const ItemSpaceOptions& opts) {
    return ItemSpace(impl_->items(name, opts));
}

bool Session::pause() { return impl_->pause(); }
void Session::resume() { impl_->resume(); }
bool Session::paused() const { return impl_->paused(); }
int64_t Session::current_step() const { return impl_->current_step(); }
void Session::step(std::optional<int64_t> step_number) { impl_->step(step_number); }
void Session::set_release_grace_ms(int ms) { impl_->set_release_grace_ms(ms); }

Session& default_session() {
    static Session instance;
    return instance;
}

}  // namespace caliper
