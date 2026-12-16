#pragma once

#include <caliper/embed.h>

#include <string>

namespace caliper_viewer {

struct Options {
    std::string session;
    std::string url;
    std::string data_root;
    double exit_after = 0.0;
    bool stats = false;
    std::string latency_log;
    int width = 1280, height = 800;
    bool headless = false;
    std::string dump_dir;
    std::string probe_file;
};

extern Options g_opt;
extern CaliperCore* g_core;
extern unsigned long long g_input_events;

void viewer_log(void*, int level, const char* msg);
std::string make_private_root();
void remove_private_root(const std::string& dir);
CaliperCore* make_core(const std::string& data_dir);

bool attach_requested();
std::string window_title();
std::string session_display();
void dump_views();
void print_stats(double elapsed);

void install_stop_signals();
bool stop_requested();
void draw_headless_frame();
int run(int argc, const char* argv[], int (*window)(), void (*headless_frame)() = draw_headless_frame);

}  // namespace caliper_viewer
