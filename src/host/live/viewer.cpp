#include "live/viewer.h"

#include <caliper/live_views.h>

#include "embed/render_stats.h"
#include "env_gen.h"
#include "live/live_shm.h"
#include "names_gen.h"

#ifdef __APPLE__
#include <mach/mach.h>
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <vector>

namespace caliper_viewer {

CaliperCore* g_core = nullptr;
Options g_opt;
unsigned long long g_input_events = 0;

void viewer_log(void*, int level, const char* msg) {
    static const char* kTag[] = {"debug", "info", "warn", "error"};
    if (level < 1) return;
    std::fprintf(stderr, "[caliper-viewer] %s: %s\n", kTag[(level >= 0 && level <= 3) ? level : 1], msg);
}

static void rss_mb(double* rss, double* footprint) {
#ifdef __APPLE__
    mach_task_basic_info_data_t bi{};
    mach_msg_type_number_t n = MACH_TASK_BASIC_INFO_COUNT;
    *rss = task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&bi, &n) == KERN_SUCCESS
               ? (double)bi.resident_size / 1048576.0 : -1.0;
    task_vm_info_data_t vi{};
    n = TASK_VM_INFO_COUNT;
    *footprint = task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vi, &n) == KERN_SUCCESS
                     ? (double)vi.phys_footprint / 1048576.0 : -1.0;
#else
    *rss = -1.0;
    *footprint = -1.0;
    std::ifstream statm("/proc/self/statm");
    unsigned long total_pages = 0, resident_pages = 0;
    const long page_size = sysconf(_SC_PAGESIZE);
    if (page_size > 0 && (statm >> total_pages >> resident_pages))
        *rss = static_cast<double>(resident_pages) * page_size / 1048576.0;
#endif
}

static CaliperLiveStatus live_status(int reset = 0) {
    CaliperLiveStatus st{};
    st.struct_size = sizeof st;
    caliper_core_live_status(g_core, &st, reset);
    return st;
}

std::string window_title() {
    const CaliperLiveStatus st = live_status();
    const std::string viewer_title(caliper_names::kProductViewerTitle);
    char title[256];
    if (st.attached) {
        std::snprintf(title, sizeof title, "%s: %s (%d)%s", viewer_title.c_str(),
                      st.script && st.script[0] ? st.script : st.session,
                      st.client_pid, !st.client_alive ? " - session ended" : (st.pending ? " - starting" : ""));
    } else {
        std::snprintf(title, sizeof title, "%s: live sessions", viewer_title.c_str());
    }
    return title;
}

// Renderer path / imported of a view: the typed live view first, the v1.2
// view of the same name otherwise.
static void view_path(const char* name, std::string* path, int* imported) {
    CaliperLiveViewInfo li{};
    li.struct_size = sizeof li;
    if (caliper_core_live_view_info(g_core, name, &li) == 1 && li.path) {
        *path = li.path;
        *imported = li.imported;
        return;
    }
    CaliperViewInfo vi{};
    vi.struct_size = sizeof vi;
    if (caliper_core_view_info(g_core, name, &vi) == 1) {
        *path = vi.path;
        *imported = vi.imported;
        return;
    }
    *path = "-";
    *imported = 0;
}

void print_stats(double t) {
    // Per-view counters first: the overall status call below resets the window.
    CaliperLiveStatus st = live_status(0);
    if (!st.attached) {
        std::fprintf(stderr, "[caliper-viewer] stats t=%.1f attached=0 picker=%d sessions=%d\n", t, st.picker,
                     st.sessions_listed);
        return;
    }
    std::string per;
    for (int i = 0; i < st.views; ++i) {
        CaliperLiveViewStatus vs{};
        vs.struct_size = sizeof vs;
        if (!caliper_core_live_view_status(g_core, i, &vs)) continue;
        std::string path = "-";
        int imported = 0;
        if (vs.apply && vs.apply[0]) view_path(vs.name, &path, &imported);   // applied at least once
        caliper_stats::ViewCopies vc{};
        caliper_stats::view_copies(g_core, vs.name, &vc);
        char buf[640];
        std::snprintf(buf, sizeof buf,
                      " %s:upd=%llu,seq=%llu,skipped=%llu,dropped=%llu,path=%s,imported=%d,copies=%llu,"
                      "copy_bytes=%llu%s%s",
                      vs.name, (unsigned long long)vs.window_updates, (unsigned long long)vs.seq,
                      (unsigned long long)vs.skipped, (unsigned long long)vs.client_dropped, path.c_str(),
                      imported, (unsigned long long)vc.total.copies, (unsigned long long)vc.total.bytes,
                      vs.error[0] ? ",error=" : "", vs.error);
        per += buf;
    }
    // The core's copies per frame and the renderer's frame statistics over the
    // same window (both reset here, like the status window below).
    std::string render;
    caliper_stats::FrameCopies fc{};
    if (caliper_stats::frame_copies(g_core, &fc, true)) {
        char buf[160];
        std::snprintf(buf, sizeof buf, " copies=%llu copy_bytes=%llu copy_frames=%llu",
                      (unsigned long long)fc.window.copies, (unsigned long long)fc.window.bytes,
                      (unsigned long long)fc.window_frames);
        render += buf;
    }
    // Use the producer's monotonic clock for the end of the stats window.
    render += " now_ns=" + std::to_string(caliper_live::now_ns());
    caliper_host::HostRenderer::FrameStats fs;
    if (caliper_stats::frame_stats(g_core, &fs, true)) {
        char buf[640];
        std::snprintf(buf, sizeof buf,
                      " frame_ms_p50=%.3f frame_ms_p99=%.3f frame_ms_max=%.3f gpu_update_ms_p50=%.4f "
                      "gpu_update_ms_p99=%.4f gpu_update_n=%llu gpu_draw_ms_p50=%.4f gpu_draw_ms_p99=%.4f "
                      "gpu_draw_n=%llu gpu_frame_ms_p50=%.4f gpu_frame_ms_p99=%.4f gpu_frame_n=%llu",
                      fs.frame_ms_p50, fs.frame_ms_p99, fs.frame_ms_max, fs.update_gpu_ms_p50,
                      fs.update_gpu_ms_p99, (unsigned long long)fs.update_gpu_n, fs.draw_gpu_ms_p50,
                      fs.draw_gpu_ms_p99, (unsigned long long)fs.draw_gpu_n, fs.frame_gpu_ms_p50,
                      fs.frame_gpu_ms_p99, (unsigned long long)fs.frame_gpu_n);
        render += buf;
        for (const auto& kv : fs.updates) render += " upd_" + kv.first + "=" + std::to_string(kv.second);
    }
    const bool stream = caliper_live_stream(g_core) != nullptr;
    if (!stream && !g_opt.latency_log.empty()) {
        const size_t n = caliper_core_live_window_latencies(g_core, nullptr, nullptr, 0);
        std::vector<uint64_t> ts(n);
        std::vector<double> ms(n);
        caliper_core_live_window_latencies(g_core, ts.data(), ms.data(), n);
        if (FILE* f = std::fopen(g_opt.latency_log.c_str(), "a")) {
            for (size_t i = 0; i < n; ++i) std::fprintf(f, "%llu %.4f\n", (unsigned long long)ts[i], ms[i]);
            std::fclose(f);
        }
    }
    st = live_status(1);
    char timing[160] = {};
    if (stream) {
        if (const auto rtt = caliper_live_rtt_ms(g_core))
            std::snprintf(timing, sizeof timing, " rtt_ms=%.3f", *rtt);
    } else {
        std::snprintf(timing, sizeof timing, " lat_ms_median=%.3f lat_ms_p95=%.3f lat_ms_max=%.3f lat_n=%llu",
                      st.latency_ms_median, st.latency_ms_p95, st.latency_ms_max,
                      (unsigned long long)st.latency_samples);
    }
    double rss = 0, fp = 0;
    rss_mb(&rss, &fp);
    std::fprintf(stderr,
                 "[caliper-viewer] stats t=%.1f fps=%.1f frames=%llu updates=%llu%s skipped=%llu client_dropped=%llu "
                 "errors=%llu client=%s rss_mb=%.1f footprint_mb=%.1f input_events=%llu views=%d pending=%d%s%s\n",
                 t, st.fps, (unsigned long long)st.window_frames, (unsigned long long)st.window_updates,
                 timing, (unsigned long long)st.skipped,
                 (unsigned long long)st.client_dropped, (unsigned long long)st.errors,
                 st.client_alive ? "alive" : "exited", rss, fp, g_input_events, st.views, st.pending,
                 render.c_str(), per.c_str());
}

// --dump-dir: write each view whose seq changed since the last dump.
static std::map<std::string, uint64_t> g_dumped;

static bool write_atomic(const std::string& path, const void* data, size_t n) {
    const std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return false;
    const bool ok = std::fwrite(data, 1, n, f) == n;
    std::fclose(f);
    return ok && std::rename(tmp.c_str(), path.c_str()) == 0;
}

void dump_views() {
    if (g_opt.dump_dir.empty()) return;
    const CaliperLiveStatus st = live_status(0);
    if (!st.attached) return;
    for (int i = 0; i < st.views; ++i) {
        CaliperLiveViewStatus vs{};
        vs.struct_size = sizeof vs;
        // A failed scene update can advance the source sequence without new pixels.
        if (!caliper_core_live_view_status(g_core, i, &vs) || vs.seq == 0 || vs.error[0]) continue;
        const std::string name = vs.name;
        const std::string apply = vs.apply;
        CaliperLiveViewInfo li{};
        li.struct_size = sizeof li;
        if (caliper_core_live_view_info(g_core, name.c_str(), &li) != 1) continue;
        if (!li.seq || g_dumped[name] == li.seq) continue;
        const std::string path = li.path;
        const std::string base = g_opt.dump_dir + "/" + name;
        bool ok = false;
        const char* ext = "";
        if (li.kind == CALIPER_LIVE_KIND_SERIES || li.kind == CALIPER_LIVE_KIND_HISTOGRAM) {
            size_t count = 0;
            caliper_core_live_view_values(g_core, name.c_str(), nullptr, 0, &count);
            std::vector<float> v(count);
            ok = caliper_core_live_view_values(g_core, name.c_str(), v.data(), v.size(), &count) == 1 &&
                 write_atomic(base + ".f32", v.data(), count * sizeof(float));
            ext = "f32";
        } else if (li.width > 0 && li.height > 0) {
            std::vector<uint8_t> px((size_t)li.width * li.height * 4);
            ok = caliper_core_live_view_readback(g_core, name.c_str(), px.data(), px.size()) == 1 &&
                 write_atomic(base + ".rgba", px.data(), px.size());
            ext = "rgba";
        }
        if (!ok) continue;
        char js[512];
        const int n = std::snprintf(js, sizeof js,
                                    "{\"seq\": %llu, \"kind\": %d, \"width\": %d, \"height\": %d, \"count\": %lld, "
                                    "\"path\": \"%s\", \"imported\": %d, \"file\": \"%s.%s\", \"apply\": \"%s\"}\n",
                                    (unsigned long long)li.seq, li.kind, li.width, li.height, (long long)li.count,
                                    path.c_str(), li.imported, name.c_str(), ext, apply.c_str());
        if (n > 0 && static_cast<size_t>(n) < sizeof js &&
            write_atomic(base + ".json", js, static_cast<size_t>(n)))
            g_dumped[name] = li.seq;
    }
}

std::string session_display() {
    // Omit the stream token from the ready line.
    if (!g_opt.url.empty()) return g_opt.url.substr(0, g_opt.url.find('?'));
    return g_opt.session.empty() ? "-" : g_opt.session;
}

bool attach_requested() {
    if (!g_opt.url.empty()) return caliper_core_live_attach_url(g_core, g_opt.url.c_str()) == 1;
    if (!g_opt.session.empty()) return caliper_core_live_attach(g_core, g_opt.session.c_str()) == 1;
    return true;
}

// One line per view: what this viewer received.
static void print_received() {
    const CaliperLiveStatus st = live_status(0);
    std::fprintf(stderr, "[caliper-viewer] received session=%s script=%s pid=%d alive=%d views=%d updates=%llu\n",
                 st.session ? st.session : "", st.script ? st.script : "", st.client_pid, st.client_alive, st.views,
                 (unsigned long long)st.updates);
    static const char* kKind[] = {"none", "heatmap", "image", "points", "series", "histogram"};
    for (int i = 0; i < st.views; ++i) {
        CaliperLiveViewStatus vs{};
        vs.struct_size = sizeof vs;
        if (!caliper_core_live_view_status(g_core, i, &vs)) continue;
        std::fprintf(stderr, "[caliper-viewer] received view=%s kind=%s updates=%llu seq=%llu series=%llu%s%s\n",
                     vs.name, vs.kind <= 5 ? kKind[vs.kind] : "?", (unsigned long long)vs.updates,
                     (unsigned long long)vs.seq, (unsigned long long)vs.series_total, vs.error[0] ? " error=" : "",
                     vs.error);
    }
}

// Exit 2 before any window when --session names nothing: no control segment
// and no session file for that token.
static bool session_known(const std::string& token) {
    const std::string ctl = caliper_live::ctl_name(token);
    const int fd = shm_open(ctl.c_str(), O_RDONLY, 0);
    if (fd >= 0) { close(fd); return true; }
    const int n = caliper_live_list_sessions_in(g_opt.data_root.c_str(), nullptr, 0);
    if (n <= 0) return false;
    std::vector<CaliperLiveSessionInfo> v((size_t)n + 4);
    for (auto& e : v) e.struct_size = sizeof e;
    const int m = caliper_live_list_sessions_in(g_opt.data_root.c_str(), v.data(), (int)v.size());
    for (int i = 0; i < m && i < (int)v.size(); ++i)
        if (token == v[(size_t)i].session) return true;
    return false;
}

// Keep the viewer's stores separate from the app and the producer.
std::string make_private_root() {
    std::string t = "/tmp/caliper-viewer-" + std::to_string((int)getpid()) + "-XXXXXX";
    std::vector<char> buf(t.begin(), t.end());
    buf.push_back('\0');
    return mkdtemp(buf.data()) ? std::string(buf.data()) : std::string();
}

void remove_private_root(const std::string& dir) {
    if (dir.empty()) return;
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

CaliperCore* make_core(const std::string& data_dir) {
    CaliperCoreDesc desc{};
    desc.struct_size = sizeof desc;
    desc.renderer = CALIPER_RENDERER_DEFAULT;
    desc.data_dir = data_dir.empty() ? nullptr : data_dir.c_str();
    desc.log_fn = &viewer_log;
    return caliper_core_create(&desc);
}

static volatile sig_atomic_t g_stop = 0;
static void on_stop(int) { g_stop = 1; }

void install_stop_signals() {
    signal(SIGTERM, on_stop);
    signal(SIGINT, on_stop);
}

bool stop_requested() { return g_stop != 0; }

void draw_headless_frame() {
    caliper_core_live_poll(g_core);
    caliper_core_frame(g_core);
    dump_views();
}

static double now_seconds() { return caliper_live::now_ns() * 1e-9; }

static int run_headless(void (*frame)()) {
    install_stop_signals();
    const std::string dir = make_private_root();
    if (dir.empty()) {
        std::fprintf(stderr, "[caliper-viewer] could not create a private data directory\n");
        return 3;
    }
    g_core = make_core(dir);
    if (!g_core) {
        std::fprintf(stderr, "[caliper-viewer] core create failed\n");
        remove_private_root(dir);
        return 3;
    }
    CaliperCanvasDesc canvas{};
    canvas.struct_size = sizeof canvas;
    canvas.mode = CALIPER_CANVAS_OFFSCREEN;
    canvas.width = g_opt.width;
    canvas.height = g_opt.height;
    canvas.content_scale = 1.0f;
    int rc = 0;
    if (!caliper_core_attach_canvas(g_core, nullptr, &canvas)) {
        std::fprintf(stderr, "[caliper-viewer] no GPU for an offscreen canvas: %s\n", caliper_core_last_error(g_core));
        rc = 3;
    } else if (!attach_requested()) {
        std::fprintf(stderr, "[caliper-viewer] %s\n", caliper_core_last_error(g_core));
        rc = 2;
    } else {
        std::fprintf(stderr, "[caliper-viewer] ready pid=%d headless session=%s\n", (int)getpid(),
                     session_display().c_str());
        const double t0 = now_seconds();
        double last_stats = t0;
        while (!stop_requested()) {
            frame();
            const double now = now_seconds();
            if (g_opt.stats && now - last_stats >= 2.0) {
                last_stats = now;
                print_stats(now - t0);
            }
            if (g_opt.exit_after > 0 && now - t0 >= g_opt.exit_after) break;
            usleep(16000);
        }
        if (g_opt.stats) print_stats(now_seconds() - t0);
        print_received();
    }
    caliper_core_shutdown(g_core);
    g_core = nullptr;
    remove_private_root(dir);
    return rc;
}

static void usage() {
    std::fprintf(stderr, "%.*s: standalone live session viewer\n"
                         "usage: caliper-viewer [--session <token> | --url <link>] [--data-dir <root>] "
                         "[--exit-after <seconds>] [--stats] [--size <w>x<h>] [--latency-log <file>] "
                         "[--headless --dump-dir <dir>]"
#ifdef __APPLE__
                         " [--probe-file <file>]"
#endif
                         "\n",
                 static_cast<int>(caliper_names::kProductViewerTitle.size()),
                 caliper_names::kProductViewerTitle.data());
}

int run(int argc, const char* argv[], int (*window)(), void (*headless_frame)()) {
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
        if (!std::strcmp(a, "--session")) {
            const char* v = next(); if (!v) { usage(); return 64; } g_opt.session = v;
        } else if (!std::strcmp(a, "--url")) {
            const char* v = next(); if (!v) { usage(); return 64; } g_opt.url = v;
        } else if (!std::strcmp(a, "--data-dir")) {
            const char* v = next(); if (!v) { usage(); return 64; } g_opt.data_root = v;
        } else if (!std::strcmp(a, "--exit-after")) {
            const char* v = next(); if (!v) { usage(); return 64; } g_opt.exit_after = std::atof(v);
        } else if (!std::strcmp(a, "--stats")) {
            g_opt.stats = true;
        } else if (!std::strcmp(a, "--latency-log")) {
            const char* v = next(); if (!v) { usage(); return 64; } g_opt.latency_log = v; g_opt.stats = true;
        } else if (!std::strcmp(a, "--size")) {
            const char* v = next();
            if (!v || std::sscanf(v, "%dx%d", &g_opt.width, &g_opt.height) != 2) { usage(); return 64; }
        } else if (!std::strcmp(a, "--headless")) {
            g_opt.headless = true;
        } else if (!std::strcmp(a, "--dump-dir")) {
            const char* v = next(); if (!v) { usage(); return 64; } g_opt.dump_dir = v;
#ifdef __APPLE__
        } else if (!std::strcmp(a, "--probe-file")) {
            const char* v = next(); if (!v) { usage(); return 64; } g_opt.probe_file = v;
#endif
        } else if (!std::strcmp(a, "--help") || !std::strcmp(a, "-h")) {
            usage(); return 0;
        } else {
            std::fprintf(stderr, "caliper-viewer: unknown argument '%s'\n", a);
            usage();
            return 64;
        }
    }
    if (!g_opt.session.empty() && !g_opt.url.empty()) {
        std::fprintf(stderr, "caliper-viewer: give --session or --url, not both\n");
        return 64;
    }
    if (g_opt.headless && g_opt.session.empty() && g_opt.url.empty()) {
        std::fprintf(stderr, "caliper-viewer: --headless needs --session or --url\n");
        return 64;
    }
    // Resolve the session-file root before the core sets its private data root.
    if (g_opt.data_root.empty()) g_opt.data_root = caliper_live_data_root();
    setenv(caliper_env::kDataDir, g_opt.data_root.c_str(), 1);
#ifdef __APPLE__
    // Enable Metal frame statistics before the core exists.
    if (g_opt.stats) setenv(caliper_env::kMetalStats, "1", 0);
#endif
    if (!g_opt.session.empty() && !session_known(g_opt.session)) {
        // Fail before any window appears when there is no such session.
        std::fprintf(stderr, "[caliper-viewer] no live session '%s' (no control segment, no session file under %s/live)\n",
                     g_opt.session.c_str(), g_opt.data_root.c_str());
        return 2;
    }
    return g_opt.headless ? run_headless(headless_frame) : window();
}

}  // namespace caliper_viewer
