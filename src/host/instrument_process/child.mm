#include "protocol.h"
#include "shared_surface.h"

#include "core_lifecycle.h"
#include "host_services.h"
#include "host_version.h"
#include "instrument_loader.h"
#include "ui/dock_layout.h"
#include "ui/sternbild_fonts.h"
#include "ui/sternbild_theme.h"
#include "ui/work_area.h"
#include <backends/imgui_impl_metal.h>
#include <servers/bootstrap.h>
#include <sys/event.h>
#include <sys/socket.h>
#include <unistd.h>
#include <cmath>
#include <thread>

using namespace caliper_host;

namespace caliper_surface {
namespace {

// The model runner watches the parent in its Python child. Keep the native
// watch independent of the instrument thread, including a hung frame().
bool watch_parent(pid_t parent) {
    const int queue = kqueue();
    if (queue < 0) return false;
    struct kevent event;
    EV_SET(&event, parent, EVFILT_PROC, EV_ADD, NOTE_EXIT, 0, nullptr);
    if (kevent(queue, &event, 1, nullptr, 0, nullptr) != 0 || getppid() != parent) {
        close(queue);
        return false;
    }
    std::thread([queue] {
        struct kevent exit_event;
        while (kevent(queue, nullptr, 0, &exit_event, 1, nullptr) < 0 && errno == EINTR) {}
        _exit(0);
    }).detach();
    return true;
}

void input(const Request& r, ImGuiIO& io) {
    switch (r.kind) {
    case Kind::pointer: io.AddMousePosEvent(r.x, r.y); break;
    case Kind::button: io.AddMouseButtonEvent(r.code, r.x != 0); break;
    case Kind::wheel: io.AddMouseWheelEvent(r.x, r.y); break;
    case Kind::key: {
        // The app already applied the macOS Ctrl/Super mapping to its event trail.
        const bool mac = io.ConfigMacOSXBehaviors;
        io.ConfigMacOSXBehaviors = false;
        io.AddKeyAnalogEvent(static_cast<ImGuiKey>(r.code), r.x != 0, r.y);
        io.ConfigMacOSXBehaviors = mac;
        break;
    }
    case Kind::text: io.AddInputCharacter(r.code); break;
    case Kind::focus: io.AddFocusEvent(r.code != 0); break;
    case Kind::frame: break;
    }
}

int serve(char** argv) {
    if (!watch_parent(atoi(argv[1]))) return 1;
    mach_port_t receiver = MACH_PORT_NULL;
    if (bootstrap_look_up(bootstrap_port, argv[2], &receiver) != KERN_SUCCESS) return 2;
    auto device = MTLCreateSystemDefaultDevice();
    auto queue = [device newCommandQueue];
    if (!queue) return 3;

    core_create_ui_context();
    auto& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    sternbild::load_fonts();
    sternbild::apply_style();
    if (!ImGui_ImplMetal_Init(device)) return 4;

    DockLayout layout;
    set_dock_hint_sink([](void* ctx, const char* title, uint32_t role) {
        static_cast<DockLayout*>(ctx)->hint(title, role);
    }, &layout);

    auto caps = host_caps();
    caps.services = {CALIPER_UI_V1, CALIPER_UI_V1_1, CALIPER_LOG_V1};
    InstrumentLoader loader(caps, argv[5]);
    loader.scan(std::string(argv[3]));
    const int index = loader.find(argv[4]);
    CaliperHost host{};
    host.struct_size = sizeof(host);
    host.abi_epoch = CALIPER_ABI_EPOCH;
    host.host_version = kHostVersionU32;
    host.get_service = [](const CaliperHost*, const char* id) -> const void* {
        if (!id || (strcmp(id, CALIPER_UI_V1) && strcmp(id, CALIPER_UI_V1_1) && strcmp(id, CALIPER_LOG_V1)))
            return nullptr;
        return services_get(id);
    };
    if (index < 0 || !loader.launch(index, host)) return 5;

    id<MTLTexture> slots[2]{};
    Request r;
#ifdef CALIPER_SURFACE_PROBE
    const char* mode = getenv("CALIPER_S1_PROBE");
    const bool trace_input = mode && !strcmp(mode, "events");
#endif
    for (;;) @autoreleasepool {
        const auto bytes = recv(STDIN_FILENO, &r, sizeof(r), 0);
        if (bytes < 0 && errno == EINTR) continue;
        if (bytes != sizeof(r)) break;
        if (r.kind != Kind::frame) {
            input(r, io);
            continue;
        }
        if (r.code >= 2 || r.x <= 0 || r.y <= 0 || r.scale_x <= 0 || r.scale_y <= 0) return 6;
        const size_t w = std::lround(r.x * r.scale_x), h = std::lround(r.y * r.scale_y);
        auto texture = slots[r.code];
        Ready ready{r.code};
        if (!texture || texture.width != w || texture.height != h) {
            IOSurfaceRef surface = create_surface(w, h);
            if (!surface) return 7;
            texture = make_texture(device, surface);
            ready.surface_id = IOSurfaceGetID(surface);
            ready.new_surface = texture && send_surface(receiver, surface);
            CFRelease(surface);
            if (!ready.new_surface) return 8;
            slots[r.code] = texture;
        }

        auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = texture;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        pass.colorAttachments[0].clearColor = MTLClearColorMake(0.05, 0.05, 0.08, 1);
        io.DisplaySize = {r.x, r.y};
        io.DisplayFramebufferScale = {r.scale_x, r.scale_y};
        if (r.frame.delta_sec > 0) io.DeltaTime = r.frame.delta_sec;
        ImGui_ImplMetal_NewFrame(pass);
        ImGui::NewFrame();
#ifdef CALIPER_SURFACE_PROBE
        if (trace_input) {
            for (const auto& event : ImGui::GetCurrentContext()->InputEventsTrail) {
                if (event.Type == ImGuiInputEventType_Text)
                    fprintf(stderr, "[input] text U+%04X\n", event.Text.Char);
                if (event.Type == ImGuiInputEventType_Focus)
                    fprintf(stderr, "[input] focus %d\n", event.AppFocused.Focused);
            }
        }
#endif
        layout.apply(dock_space_over_work_area(0, ImGuiDockNodeFlags_PassthruCentralNode));
        layout.begin_instrument_frame();
        if (!loader.frame(index, r.frame)) return 9;
        layout.end_instrument_frame();
        ImGui::Render();
        auto cmd = [queue commandBuffer];
        auto enc = [cmd renderCommandEncoderWithDescriptor:pass];
        if (!enc) return 10;
        ImGui_ImplMetal_RenderDrawData(ImGui::GetDrawData(), cmd, enc);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted ||
            send(STDIN_FILENO, &ready, sizeof(ready), 0) != sizeof(ready)) return 11;
    }
    loader.close_all();
    ImGui_ImplMetal_Shutdown();
    core_destroy_ui_context();
    mach_port_deallocate(mach_task_self(), receiver);
    return 0;
}
} // namespace
} // namespace caliper_surface

int main(int argc, char** argv) {
    @autoreleasepool { return argc == 6 ? caliper_surface::serve(argv) : 1; }
}
