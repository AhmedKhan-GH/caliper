// GLFW window for the desktop Vulkan renderer.
#include "live/viewer.h"

#include <caliper/live.h>

#include "core_lifecycle.h"
#include "embed/render_stats.h"
#include "host_services.h"
#include "names_gen.h"

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include <imgui_internal.h>

#include <cstdio>
#include <unistd.h>

namespace {

using namespace caliper_viewer;

void draw_window(GLFWwindow* window, caliper_host::HostRenderer& renderer) {
    std::string title = window_title();
    glfwSetWindowTitle(window, title.c_str());
    glfwShowWindow(window);
    std::fprintf(stderr, "[caliper-viewer] ready pid=%d session=%s data_root=%s\n",
                 static_cast<int>(getpid()), session_display().c_str(), g_opt.data_root.c_str());

    const double t0 = glfwGetTime();
    double last_stats = t0;
    double next_frame = t0;
    while (!stop_requested() && !glfwWindowShouldClose(window)) {
        caliper_core_live_poll(g_core);
        renderer.new_frame_with_input([&] {
            auto& events = ImGui::GetCurrentContext()->InputEventsQueue;
            const int before = events.Size;
            // Pace the viewer at the app's live page rate and let GLFW wake for input.
            const double remaining = next_frame - glfwGetTime();
            if (remaining > 0.0) glfwWaitEventsTimeout(remaining);
            else glfwPollEvents();
            g_input_events += events.Size - before;
        });
        next_frame = glfwGetTime() + 1.0 / 60.0;

        const ImGuiIO& io = ImGui::GetIO();
        caliper_core_hosted_frame(g_core, 0.0f, 0.0f, io.DisplaySize.x, io.DisplaySize.y,
                                  io.DisplayFramebufferScale.x);
        int width, height;
        glfwGetFramebufferSize(window, &width, &height);
        renderer.render(width, height);
        caliper_stats::end_frame(g_core);
        dump_views();

        const std::string updated = window_title();
        if (title != updated) {
            title = updated;
            glfwSetWindowTitle(window, title.c_str());
        }
        const double now = glfwGetTime();
        if (g_opt.stats && now - last_stats >= 2.0) {
            last_stats = now;
            print_stats(now - t0);
        }
        if (g_opt.exit_after > 0.0 && now - t0 >= g_opt.exit_after) break;
    }
    if (g_opt.stats) print_stats(glfwGetTime() - t0);
}

int run_hosted(GLFWwindow* window, caliper_host::HostRenderer& renderer) {
    g_core = caliper_core_create_hosted(&renderer);
    if (!g_core) {
        std::fprintf(stderr, "[caliper-viewer] core create failed\n");
        return 3;
    }
    g_core->log_fn = &viewer_log;
    // The viewer needs the tensor bridge. The app owns the service stores.
    caliper_host::services_set_renderer(&renderer);
    caliper_core_live_picker(g_core, 1, g_opt.data_root.c_str());
    int rc = 0;
    if (attach_requested()) {
        draw_window(window, renderer);
    } else {
        std::fprintf(stderr, "[caliper-viewer] %s\n", caliper_core_last_error(g_core));
        rc = 2;
    }
    caliper_core_destroy_hosted(g_core);
    g_core = nullptr;
    caliper_host::services_set_renderer(nullptr);
    return rc;
}

int run_window() {
    install_stop_signals();
    std::string refusal;
    auto renderer = caliper_host::core_select_renderer(&refusal);
    if (!renderer) {
        viewer_log(nullptr, 3, refusal.c_str());
        return 3;
    }
    glfwSetErrorCallback([](int, const char* message) { viewer_log(nullptr, 3, message); });
    if (!glfwInit()) return 3;

    caliper_host::core_create_ui_context();
    ImGui::GetIO().IniFilename = nullptr;
    renderer->window_hints();
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    GLFWwindow* window = glfwCreateWindow(g_opt.width, g_opt.height,
                                           caliper_names::kProductViewerTitle.data(), nullptr, nullptr);
    int rc = 3;
    if (window) {
        if (renderer->init(window)) {
            rc = run_hosted(window, *renderer);
            renderer->shutdown();
        } else {
            refusal = caliper_host::renderer_start_refusal(renderer->name(), renderer->start_error());
            viewer_log(nullptr, 3, refusal.c_str());
        }
    }
    renderer.reset();
    caliper_host::core_destroy_ui_context();
    if (window) glfwDestroyWindow(window);
    glfwTerminate();
    return rc;
}

}  // namespace

int main(int argc, const char* argv[]) {
    return caliper_viewer::run(argc, argv, run_window);
}
