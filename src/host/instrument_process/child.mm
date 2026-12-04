#include "protocol.h"
#include "shared_surface.h"

#include "core_lifecycle.h"
#include "host_services.h"
#include "host_version.h"
#include "job_system.h"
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
    case Kind::accept_service:
    case Kind::frame: break;
    }
}

bool receive(Request& request) {
    auto* data = reinterpret_cast<char*>(&request);
    size_t remaining = sizeof(request);
    while (remaining) {
        const auto n = recv(STDIN_FILENO, data, remaining, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        remaining -= n;
        data += n;
    }
    return true;
}

bool reply(const Reply& message) {
    const auto* data = reinterpret_cast<const char*>(&message);
    size_t remaining = sizeof(message);
    while (remaining) {
        const auto n = send(STDIN_FILENO, data, remaining, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        remaining -= n;
        data += n;
    }
    return true;
}

void fault(const std::string& reason) {
    Reply message{ReplyKind::fault};
    std::snprintf(message.text, sizeof(message.text), "%s", reason.c_str());
    reply(message);
    // Instrument state can be corrupt. Do not run destructors in this image.
    _exit(EXIT_FAILURE);
}

bool approve_service(const char* name) {
    Reply message{ReplyKind::service};
    std::snprintf(message.text, sizeof(message.text), "%s", name);
    Request ack;
    return reply(message) && receive(ack) && ack.kind == Kind::accept_service && serves(name);
}

int serve(char** argv) {
    int one = 1;
    if (setsockopt(STDIN_FILENO, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one))) return 1;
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

    InstrumentLoader loader(host_caps(), argv[5]);
    loader.set_service_check(approve_service);
    if (!loader.scan_selected(argv[3])) fault("Could not read the selected instrument manifest.");
    const int index = loader.find(argv[4]);
    CaliperHost host{};
    host.struct_size = sizeof(host);
    host.abi_epoch = CALIPER_ABI_EPOCH;
    host.host_version = kHostVersionU32;
    host.get_service = [](const CaliperHost*, const char* id) -> const void* {
        return id && serves(id) ? services_get(id) : nullptr;
    };
    if (index < 0) fault("The instrument manifest is missing.");
    if (loader.at(index).manifest.kind != InstrumentKind::Library) fault("The selected instrument has no library.");
    for (const auto& required : loader.at(index).manifest.required_services)
        if (!serves(required) && !approve_service(required.c_str())) fault(missing_service_reason(required));
    if (!loader.launch(index, host)) fault(loader.at(index).status_text);
    const bool connected = reply({ReplyKind::started});

    id<MTLTexture> slots[2]{};
    Request r;
    while (connected) @autoreleasepool {
        if (!receive(r)) break;
        if (r.kind != Kind::frame) {
            input(r, io);
            continue;
        }
        if (r.code >= 2 || r.x <= 0 || r.y <= 0 || r.scale_x <= 0 || r.scale_y <= 0) return 6;
        const size_t w = std::lround(r.x * r.scale_x), h = std::lround(r.y * r.scale_y);
        auto texture = slots[r.code];
        Reply ready{ReplyKind::ready, r.code};
        if (!texture || texture.width != w || texture.height != h) {
            IOSurfaceRef surface = create_surface(w, h);
            if (!surface) return 7;
            texture = make_texture(device, surface);
            ready.surface_id = IOSurfaceGetID(surface);
            const bool sent = texture && send_surface(receiver, surface);
            CFRelease(surface);
            if (!sent) return 8;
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
        layout.apply(dock_space_over_work_area(0, ImGuiDockNodeFlags_PassthruCentralNode));
        layout.begin_instrument_frame();
        if (!loader.frame(index, r.frame)) fault(loader.at(index).status_text);
        layout.end_instrument_frame();
        ImGui::Render();
        auto cmd = [queue commandBuffer];
        auto enc = [cmd renderCommandEncoderWithDescriptor:pass];
        if (!enc) return 10;
        ImGui_ImplMetal_RenderDrawData(ImGui::GetDrawData(), cmd, enc);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) fault("Metal could not draw the instrument frame.");
        ready.captures_escape = io.WantTextInput || ImGui::IsPopupOpen(nullptr,
            ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel);
        if (!reply(ready)) break;
    }
    host_job_system().cancel_all_and_join();
    loader.teardown(index);
    const bool cleaned = loader.at(index).status == InstrumentStatus::Ready;
    loader.close_all();
    ImGui_ImplMetal_Shutdown();
    core_destroy_ui_context();
    mach_port_deallocate(mach_task_self(), receiver);
    return cleaned ? 0 : EXIT_FAILURE;
}
} // namespace
} // namespace caliper_surface

int main(int argc, char** argv) {
    @autoreleasepool { return argc == 6 ? caliper_surface::serve(argv) : 1; }
}
