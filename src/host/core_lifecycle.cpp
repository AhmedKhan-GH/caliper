#include "core_lifecycle.h"

#include "env_gen.h"

#include <cstdlib>
#include <cstring>

#include <imgui.h>
#include <implot.h>
#include <implot3d.h>

namespace caliper_host {

namespace {

// What a refusal calls each renderer.
const char* display_name(const char* name) {
    if (std::strcmp(name, "metal") == 0) return "Metal";
    if (std::strcmp(name, "vulkan") == 0) return "Vulkan";
    return name;
}

}  // namespace

std::unique_ptr<HostRenderer> core_select_renderer(std::string* why) {
    // Renderer seam (docs/instruments/rendering.md): backend hints run before
    // the window exists; init() runs after. Metal on Apple and Vulkan on
    // Windows and supported Linux builds.
    const char* want = std::getenv(caliper_env::kRenderer);
    if (want && std::strcmp(want, "gl") == 0) {
        if (why)
            *why = std::string(caliper_env::kRenderer) +
                   "=gl asks for the OpenGL renderer, which was removed; "
#if defined(__linux__) && defined(CALIPER_HAVE_VULKAN)
                   "unset it to use Vulkan on Linux";
#else
                   "unset it, and Caliper draws with Metal on macOS and Vulkan on Windows";
#endif
        return nullptr;
    }
#ifdef __APPLE__
    return make_metal_renderer();
#elif defined(_WIN32) || (defined(__linux__) && defined(CALIPER_HAVE_VULKAN))
    return make_vulkan_renderer();
#else
    if (why)
        *why = "this platform has no renderer: Caliper draws with Metal on macOS and "
               "Vulkan on Windows";
    return nullptr;
#endif
}

std::string renderer_start_refusal(const char* name, const std::string& why) {
    return std::string("the ") + display_name(name) + " renderer could not start (" +
           (why.empty() ? std::string("no reason given") : why) +
#if defined(__linux__) && defined(CALIPER_HAVE_VULKAN)
           ")";
#else
           "), and there is no fallback renderer until the WebGPU fallback through Dawn lands";
#endif
}

void core_create_ui_context() {
    // Host-owned ImGui/ImPlot contexts must exist before the renderer
    // initializes its ImGui backends. None of these touch the GPU.
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImPlot::CreateContext();
    ImPlot3D::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    // Docking (ImGui docking branch): the instrument page hosts a docked
    // desktop — instrument windows tile into a central node + side column.
    // Persisted per-window/dockspace layout lives in imgui.ini (host-owned).
    io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
}

void core_destroy_ui_context() {
    ImPlot3D::DestroyContext();
    ImPlot::DestroyContext();
    ImGui::DestroyContext();
}

}  // namespace caliper_host
