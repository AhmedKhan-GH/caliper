// The Linux caliper-instrument-host. It follows child.mm. Each slot is Vulkan
// memory that goes to the app as an opaque descriptor with its ready reply
// (shared_surface_linux.h).
#include "input.h"
#include "shared_surface_linux.h"
#include "service_proxy.h"
#include "renderer/host_renderer.h"
#include "renderer/linux_vulkan.h"

#include "core_lifecycle.h"
#include "host_services.h"
#include "host_version.h"
#include "job_system.h"
#include "instrument_loader.h"
#include "ui/dock_layout.h"
#include "ui/sternbild_fonts.h"
#include "ui/sternbild_theme.h"
#include "ui/work_area.h"
#include <backends/imgui_impl_vulkan.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <string>
#include <thread>

using namespace caliper_host;

namespace caliper_surface {
namespace {

// The clear color of the Mac child.
constexpr VkClearColorValue kClear{{0.05f, 0.05f, 0.08f, 1.0f}};

// The model runner watches the parent in its Python child. Keep the native
// watch independent of the instrument thread, including a hung frame().
// pidfd_open(2) gives a descriptor that becomes readable when the app ends.
// PR_SET_PDEATHSIG follows the thread that started the child (prctl(2)), thus
// it does not apply.
bool watch_parent(pid_t parent) {
    const int process = static_cast<int>(syscall(SYS_pidfd_open, parent, 0));
    if (process < 0) return false;
    if (getppid() != parent) {
        close(process);
        return false;
    }
    std::thread([process] {
        pollfd exit_event{process, POLLIN, 0};
        while (poll(&exit_event, 1, -1) < 0 && errno == EINTR) {}
        _exit(0);
    }).detach();
    return true;
}

enum class RequestRead { complete, closed, failed };

RequestRead receive(Request& request) {
    auto* data = reinterpret_cast<char*>(&request);
    size_t remaining = sizeof(request);
    while (remaining) {
        const auto n = recv(STDIN_FILENO, data, remaining, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) return RequestRead::failed;
        if (n == 0) return remaining == sizeof(request) ? RequestRead::closed : RequestRead::failed;
        remaining -= n;
        data += n;
    }
    return RequestRead::complete;
}

bool reply(const Reply& message) { return send_reply(STDIN_FILENO, message, -1); }

[[noreturn]] void fault(const std::string& reason) {
    Reply message{ReplyKind::fault};
    std::snprintf(message.text, sizeof(message.text), "%s", reason.c_str());
    if (!reply(message)) std::fprintf(stderr, "[instrument] %s\n", reason.c_str());
    // Instrument state can be corrupt. Do not run destructors in this image.
    _exit(EXIT_FAILURE);
}

bool approve_service(const char* name, bool& startup_closed) {
    Reply message{ReplyKind::service};
    std::snprintf(message.text, sizeof(message.text), "%s", name);
    Request ack;
    if (!reply(message)) return false;
    const auto result = receive(ack);
    startup_closed = result == RequestRead::closed;
    return result == RequestRead::complete && ack.kind == Kind::accept_service && serves(name);
}

int serve(char** argv) {
    if (!watch_parent(atoi(argv[1]))) fault("Could not watch the app process.");
    DeviceIds expected{};
    if (!parse_ids(argv[2], expected)) return 2;
    core_create_ui_context();
    auto& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    sternbild::load_fonts();
    sternbild::apply_style();
    auto renderer = make_vulkan_renderer();
    if (!renderer->canvas_init(nullptr, HostRenderer::CANVAS_OFFSCREEN, 1, 1)) return 4;
    auto* vulkan = dynamic_cast<LinuxVulkanRenderer*>(renderer.get());
    auto device = vulkan ? vulkan->device() : nullptr;
    DeviceIds ids{};
    if (!device || !device_ids(*device, ids) || ids != expected)
        fault("The instrument process opened a different Vulkan device than the app.");
    std::string error;
    auto writer = SlotWriter::create(device, &error);
    if (!writer) fault(error);
    services_set_renderer(renderer.get());
    std::string service_error;
    if (!service::start_client(STDIN_FILENO, &service_error)) fault(service_error);
    struct ClientScope { ~ClientScope() { service::stop_client(); } } client_scope;

    DockLayout layout;
    set_dock_hint_sink([](void* ctx, const char* title, uint32_t role) {
        static_cast<DockLayout*>(ctx)->hint(title, role);
    }, &layout);

    bool startup_closed = false;
    InstrumentLoader loader(host_caps(), argv[5]);
    const auto approve = [&](const char* name) { return approve_service(name, startup_closed); };
    loader.set_service_check(approve);
    if (!loader.scan_selected(argv[3])) fault("Could not read the selected instrument manifest.");
    const int index = loader.find(argv[4]);
    CaliperHost host{};
    host.struct_size = sizeof(host);
    host.abi_epoch = CALIPER_ABI_EPOCH;
    host.host_version = kHostVersionU32;
    host.get_service = [](const CaliperHost*, const char* id) -> const void* {
        if (!id) return nullptr;
        if (auto* proxy = service::proxy_table(id)) return proxy;
        return services_get(id);
    };
    if (index < 0) fault("The instrument manifest is missing.");
    if (loader.at(index).manifest.kind != InstrumentKind::Library) fault("The selected instrument has no library.");
    for (const auto& required : loader.at(index).manifest.required_services) {
        if (serves(required.c_str()) || approve(required.c_str())) continue;
        if (!startup_closed) fault(missing_service_reason(required));
        break;
    }
    if (!startup_closed) {
        if (!loader.launch(index, host) && !startup_closed) fault(loader.at(index).status_text);
    }
    const bool connected = !startup_closed && reply({ReplyKind::started});

    std::unique_ptr<SlotImage> slots[2];
    uint32_t surfaces = 0;
    Request r;
    while (connected) {
        if (receive(r) != RequestRead::complete) break;
        if (!service::client_connected()) fault("The app service channel disconnected or timed out.");
        if (r.kind != Kind::frame) {
            apply_input(r, io);
            continue;
        }
        if (r.code >= 2 || r.x <= 0 || r.y <= 0 || r.scale_x <= 0 || r.scale_y <= 0)
            fault("Invalid geometry for the instrument frame.");
        const auto size = slot_extent(r.x, r.y, r.scale_x, r.scale_y);
        auto& slot = slots[r.code];
        Reply ready{ReplyKind::ready, r.code};
        int descriptor = -1;
        if (!slot || slot->extent.width != size.width || slot->extent.height != size.height) {
            // The fence of the last frame ended each use of the old image.
            slot.reset();
            slot = create_slot(device, size, writer->pass(), &error);
            if (!slot) fault("Could not create the instrument surface.");
            descriptor = export_slot(*slot);
            if (descriptor < 0) fault("Could not transfer the instrument surface.");
            ready.surface_id = ++surfaces;
        }

        io.DisplaySize = {r.x, r.y};
        io.DisplayFramebufferScale = {r.scale_x, r.scale_y};
        if (r.frame.delta_sec > 0) io.DeltaTime = r.frame.delta_sec;
        // This frame draws outside the canvas render, thus the canvas records no
        // last use of a sampled texture. That is safe only because each frame
        // waits for its fence before the next canvas_new_frame().
        renderer->canvas_new_frame();
        layout.apply(dock_space_over_work_area(0, ImGuiDockNodeFlags_PassthruCentralNode));
        layout.begin_instrument_frame();
        if (!loader.frame(index, r.frame)) fault(loader.at(index).status_text);
        layout.end_instrument_frame();
        ImGui::Render();
        auto cmd = writer->begin(*slot, kClear);
        if (!cmd) fault("Could not record the instrument frame.");
        // The ImGui backend calls volk globals. The renderer binds them to its
        // device for each use (Display::bind), and an instrument can load
        // another device during its frame.
        if (volkGetLoadedInstance() != device->instance) volkLoadInstanceOnly(device->instance);
        if (volkGetLoadedDevice() != device->device) volkLoadDevice(device->device);
        try {
            ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd);
        } catch (const std::exception& e) {
            fault(e.what());
        }
        if (!writer->finish(*slot)) fault("Vulkan could not draw the instrument frame.");
        ready.captures_escape = io.WantTextInput || ImGui::IsPopupOpen(nullptr,
            ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel);
        if (!send_reply(STDIN_FILENO, ready, descriptor)) break;
    }
    // An active store call may still need its reply before the job can observe cancellation.
    const auto cleanup = std::chrono::milliseconds(service::kCallTimeoutMs) + JobSystem::kShutdownDeadline;
    if (!host_job_system().cancel_all_and_join(cleanup, true))
        fault("An instrument worker did not stop during cleanup.");
    loader.teardown(index);
    const bool cleaned = startup_closed || loader.at(index).status == InstrumentStatus::Ready;
    loader.close_all();
    // Each frame waited for its fence, thus the device is idle for these objects.
    for (auto& slot : slots) slot.reset();
    writer.reset();
    device.reset();
    services_set_renderer(nullptr);
    renderer->canvas_shutdown();
    core_destroy_ui_context();
    return cleaned ? 0 : EXIT_FAILURE;
}
} // namespace
} // namespace caliper_surface

int main(int argc, char** argv) {
    return argc == 6 ? caliper_surface::serve(argv) : 1;
}
