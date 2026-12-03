#include "session.h"
#include "protocol.h"
#include "shared_surface.h"
#include "app_paths.h"
#include "instrument_loader.h"
#include "renderer/host_renderer.h"
#include "runner/child_process.h"
#include "ui/work_area.h"
#include <filesystem>
#include <sys/socket.h>
#include <unistd.h>

namespace caliper_surface {
using namespace caliper_host;

struct Session::State {
    Receiver receiver;
    std::unique_ptr<caliper_runner::ChildProcess> child;
    int socket = -1;
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLCommandBuffer> fence;
    id<MTLTexture> slots[2]{};
    int front = -1;
    int pending = -1;
    double elapsed = 0;
    bool exited = false;
    std::string error;
    caliper_runner::ChildSpec spec;

    ~State() {
        if (socket >= 0) close(socket);
        if (child) {
            child->kill();
            int64_t status;
            child->wait(10000, &status);  // teardown hang guard, outside the frame loop
        }
    }

    void start() {
        int pair[2];
        if (socketpair(AF_UNIX, SOCK_DGRAM, 0, pair)) {
            error = strerror(errno);
            return;
        }
        socket = pair[0];
        int one = 1;
        if (setsockopt(socket, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one)) != 0) {
            error = strerror(errno);
            close(pair[1]);
            return;
        }
        spec.input_fd = pair[1];
        child = caliper_runner::start_child(spec, &error);
        close(pair[1]);
        if (child) std::fprintf(stderr, "[surface] started pid %lld\n", (long long)child->pid());
    }

    bool send_request(const Request& request) {
        if (send(socket, &request, sizeof(request), MSG_DONTWAIT) == sizeof(request)) return true;
        error = strerror(errno);
        return false;
    }

    void forward(const ImRect& area) {
        for (const auto& event : ImGui::GetCurrentContext()->InputEventsTrail) {
            Request r;
            switch (event.Type) {
            case ImGuiInputEventType_MousePos:
                r.kind = Kind::pointer;
                r.x = event.MousePos.PosX - area.Min.x;
                r.y = event.MousePos.PosY - area.Min.y;
                break;
            case ImGuiInputEventType_MouseButton:
                r.kind = Kind::button;
                r.code = event.MouseButton.Button;
                r.x = event.MouseButton.Down;
                break;
            case ImGuiInputEventType_MouseWheel:
                r.kind = Kind::wheel;
                r.x = event.MouseWheel.WheelX;
                r.y = event.MouseWheel.WheelY;
                break;
            case ImGuiInputEventType_Key:
                r.kind = Kind::key;
                r.code = event.Key.Key;
                r.x = event.Key.Down;
                r.y = event.Key.AnalogValue;
                break;
            case ImGuiInputEventType_Text:
                r.kind = Kind::text;
                r.code = event.Text.Char;
                break;
            case ImGuiInputEventType_Focus:
                r.kind = Kind::focus;
                r.code = event.AppFocused.Focused;
                break;
            default: continue;
            }
            if (!send_request(r)) return;
        }
    }

    void poll_exit() {
        int64_t status;
        if (child && !exited && child->poll(&status)) {
            exited = true;
            error = "Instrument process exited (" + std::to_string(status) + ").";
            std::fprintf(stderr, "[surface] %s\n", error.c_str());
        }
    }

    void advance(const CaliperFrameInfo& frame, const ImRect& area) {
        elapsed += frame.delta_sec;
        forward(area);
        if (!error.empty()) return;
        if (pending >= 0) {
            Ready ready{};
            const ssize_t n = recv(socket, &ready, sizeof(ready), MSG_DONTWAIT);
            if (n < 0 && (errno == EAGAIN || errno == EINTR)) return;
            if (n != sizeof(ready) || ready.slot != pending) {
                error = "Invalid frame reply.";
                return;
            }
            if (ready.new_surface) {
                IOSurfaceRef surface = receiver.take(ready.surface_id);
                if (surface) {
                    slots[pending] = make_texture(device, surface);
                    CFRelease(surface);
                }
                if (!surface || !slots[pending]) {
                    error = "Could not import the Metal texture.";
                    return;
                }
                std::fprintf(stderr, "[surface] slot %d surface %u size %lux%lu\n",
                    pending, ready.surface_id, slots[pending].width, slots[pending].height);
            }
            // The former front may still be sampled by a committed app frame.
            // The marker on that same queue retires every such read.
            if (front >= 0) {
                fence = [queue commandBuffer];
                if (!fence) {
                    error = "Could not track the last GPU read.";
                    return;
                }
                [fence commit];
            }
            front = pending;
            pending = -1;
        }
        if (fence && fence.status < MTLCommandBufferStatusCompleted) return;
        if (fence.status == MTLCommandBufferStatusError) {
            error = "The Metal command queue failed.";
            return;
        }
        if (area.GetWidth() <= 0 || area.GetHeight() <= 0) return;
        Request r{Kind::frame};
        r.code = front == 0 ? 1 : 0;
        r.x = area.GetWidth();
        r.y = area.GetHeight();
        const auto scale = ImGui::GetIO().DisplayFramebufferScale;
        r.scale_x = scale.x;
        r.scale_y = scale.y;
        r.frame = frame;
        r.frame.delta_sec = elapsed;
        if (send_request(r)) {
            pending = r.code;
            elapsed = 0;
        }
    }
};

Session::Session() = default;
Session::~Session() = default;

bool Session::requested(const InstrumentEntry& entry, bool hidden) {
    const char* flag = getenv("CALIPER_S1_SURFACE");
    return hidden && flag && !strcmp(flag, "1") && entry.status == InstrumentStatus::Ready
        && entry.manifest.kind == InstrumentKind::Library && entry.manifest.id == "ai.caliperapp.hello-world";
}

void Session::open(const InstrumentEntry& entry, HostRenderer& renderer) {
    state_ = std::make_unique<State>();
    auto& s = *state_;
    s.device = (__bridge id<MTLDevice>)renderer.native_device();
    s.queue = (__bridge id<MTLCommandQueue>)renderer.native_queue();
    if (!s.queue || !s.receiver.open()) {
        s.error = "Could not open the surface receiver.";
        return;
    }
    s.spec.program = (std::filesystem::path(caliper::executable_dir()) / "caliper-instrument-host").string();
    s.spec.args = {std::to_string(getpid()), s.receiver.name(), entry.folder, entry.manifest.id,
                   std::filesystem::path(entry.data_dir).parent_path().string()};
    s.spec.env = caliper_runner::current_environment();
#ifdef CALIPER_SURFACE_PROBE
    if (const char* log = getenv("CALIPER_S1_CHILD_LOG")) s.spec.output = log;
#endif
    s.start();
}

void Session::draw(const CaliperFrameInfo& frame) {
    @autoreleasepool {
        auto& s = *state_;
        const auto area = work_area();
        s.poll_exit();
        if (s.error.empty()) s.advance(frame, area);
        if (s.front >= 0 && s.error.empty()) {
            ImGui::GetBackgroundDrawList()->AddImage((ImTextureID)(__bridge void*)s.slots[s.front], area.Min, area.Max);
            return;
        }
        ImGui::SetNextWindowPos(area.Min);
        ImGui::SetNextWindowSize(area.GetSize());
        ImGui::Begin("##instrument-process", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings);
        if (s.error.empty()) {
            ImGui::ProgressBar(-static_cast<float>(ImGui::GetTime()), {-1, 0}, "Loading instrument");
        } else {
            ImGui::TextUnformatted(s.error.c_str());
            if (s.child && ImGui::Button("Restart")) {
                auto next = std::make_unique<State>();
                next->spec = s.spec;
                next->queue = s.queue;
                next->device = s.device;
                if (next->receiver.open()) {
                    next->spec.args[1] = next->receiver.name();
                    next->start();
                } else next->error = "Could not open the surface receiver.";
                state_ = std::move(next);
            }
        }
        ImGui::End();
    }
}
} // namespace caliper_surface
