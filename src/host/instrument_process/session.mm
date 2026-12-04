#include "session.h"
#include "input.h"
#include "shared_surface.h"
#include "app_paths.h"
#include "caliper_codes.gen.h"
#include "env_gen.h"
#include "instrument_loader.h"
#include "pages/landing_screen.h"
#include "renderer/host_renderer.h"
#include "runner/child_process.h"
#include "ui/work_area.h"
#if CALIPER_WITH_BUILDER
#include "ui_piece/ui_imgui.h"
#endif

#include <chrono>
#include <filesystem>
#include <fcntl.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

namespace caliper_surface {
using namespace caliper_host;
namespace {

using Clock = std::chrono::steady_clock;
// Estimate for showing the Stop control. This delay never ends a process.
constexpr std::chrono::milliseconds kShowStopDelay{500};

class MetalSession final : public Session {
public:
    MetalSession(HostRenderer& renderer, std::function<bool()> overlay)
        : renderer_(renderer), overlay_(std::move(overlay)) {}

    ~MetalSession() override {
        if (socket_ >= 0) {
            // EOF asks the child to join jobs, clean up the instance and exit.
            shutdown(socket_, SHUT_WR);
            close(socket_);
        }
        if (!child_) return;
        int64_t status;
        if (!child_->poll(&status)) {
            // A close never waits on instrument code on the app thread.
            std::thread([child = std::move(child_)] {
                int64_t status;
                child->wait(-1, &status);
            }).detach();
        }
    }

    void start(InstrumentEntry& entry) {
        device_ = (__bridge id<MTLDevice>)renderer_.native_device();
        if (!device_ || !receiver_.open()) return fail(entry, "Could not open the Metal surface receiver.");
        int pair[2];
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, pair)) return fail(entry, strerror(errno));
        socket_ = pair[0];
        int one = 1;
        // Darwin can block a stream write against a full peer buffer with MSG_DONTWAIT alone.
        const int flags = fcntl(socket_, F_GETFL);
        if (flags == -1 || fcntl(socket_, F_SETFL, flags | O_NONBLOCK) == -1 ||
            setsockopt(socket_, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one))) {
            const int error = errno;
            close(pair[1]);
            return fail(entry, strerror(error));
        }
        caliper_runner::ChildSpec spec;
        spec.program = (std::filesystem::path(caliper::executable_dir()) / "caliper-instrument-host").string();
        spec.args = {std::to_string(getpid()), receiver_.name(), entry.manifest_path, entry.manifest.id,
                     std::filesystem::path(entry.data_dir).parent_path().string()};
        spec.env = caliper_runner::current_environment();
        spec.input_fd = pair[1];
        spec.inherit_stderr = true;
        std::string error;
        child_ = caliper_runner::start_child(spec, &error);
        close(pair[1]);
        if (!child_) fail(entry, error);
    }

    bool waiting() const override { return front_ < 0; }
    bool captures_escape() const override { return input_.focused() && child_captures_escape_; }

    void close_page() override {
        shutdown(socket_, SHUT_WR);
    }

    void stop(InstrumentEntry& entry) override {
        child_->kill();
        fail(entry, "The instrument process was stopped.");
    }

    void poll(InstrumentEntry& entry) override {
        if (entry.status == InstrumentStatus::Closing) {
            int64_t status;
            if (child_->poll(&status)) {
                if (status == 0) {
                    entry.status = InstrumentStatus::Ready;
                    entry.status_text.clear();
                } else {
                    fail(entry, "Instrument process exited during cleanup (" + std::to_string(status) + ").");
                }
            }
            return;
        }
        if (entry.status != InstrumentStatus::Active) return;
        // Consume a final refusal or fault message before reaping the process.
        for (;;) {
            auto* bytes = reinterpret_cast<char*>(&reply_);
            const auto n = recv(socket_, bytes + received_, sizeof(reply_) - received_, 0);
            if (n <= 0) {
                if (n < 0 && errno == EINTR) continue;
                break;
            }
            received_ += n;
            if (received_ < sizeof(reply_)) continue;
            received_ = 0;
            on_reply(entry);
            if (entry.status != InstrumentStatus::Active) return;
        }
        int64_t status;
        if (child_->poll(&status))
            fail(entry, "Instrument process exited (" + std::to_string(status) + ").");
    }

    void draw(InstrumentEntry& entry, const CaliperFrameInfo& frame) override {
        const auto area = work_area();
        elapsed_ += frame.delta_sec;
        if (started_) {
            if (!waiting()) input_.collect(area, overlay_(), requests_);
            request_frame(entry, frame, area);
        }
        flush(entry);
        if (entry.status != InstrumentStatus::Active) return;
        if (!waiting())
            ImGui::GetBackgroundDrawList()->AddImage((ImTextureID)(__bridge void*)slots_[front_], area.Min, area.Max);
        const bool stalled = Clock::now() - last_frame_ >= kShowStopDelay;
        if (!waiting() && !stalled) return;
        if (waiting()) {
            ImGui::SetNextWindowPos(area.Min);
            ImGui::SetNextWindowSize(area.GetSize());
        } else {
            ImGui::SetNextWindowPos(area.Min);
        }
        ImGui::Begin("##instrument-process-state", nullptr, ImGuiWindowFlags_NoDecoration |
                     ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_AlwaysAutoResize);
        if (waiting()) {
#if CALIPER_WITH_BUILDER
            caliper::SourceGate first_frame;
            first_frame.total = 1;
            caliper_ui::draw_ui_loading_state(area.Min, area.Max, first_frame, caliper_ui::sternbild_ui_look());
#else
            ImGui::ProgressBar(-static_cast<float>(ImGui::GetTime()), {-1, 0}, "Loading instrument");
#endif
        }
        if (stalled) {
            ImGui::TextUnformatted("Waiting for an instrument frame.");
            ImGui::SameLine();
            if (ImGui::Button("Stop")) stop(entry);
        }
        ImGui::End();
    }

private:
    static void fail(InstrumentEntry& entry, std::string message) {
        entry.status = InstrumentStatus::Quarantined;
        entry.process_fault = true;
        entry.status_text = std::move(message);
    }

    void flush(InstrumentEntry& entry) {
        while (!requests_.empty()) {
            const auto* bytes = reinterpret_cast<const char*>(&requests_.front());
            const auto n = send(socket_, bytes + sent_, sizeof(Request) - sent_, 0);
            if (n < 0 && errno == EINTR) continue;
            if (n < 0 && errno == EAGAIN) return;
            if (n <= 0) return fail(entry, "The instrument process disconnected.");
            sent_ += n;
            if (sent_ == sizeof(Request)) {
                requests_.pop_front();
                sent_ = 0;
            }
        }
    }

    void on_reply(InstrumentEntry& entry) {
        reply_.text[sizeof(reply_.text) - 1] = '\0';
        switch (reply_.kind) {
        case ReplyKind::service:
            if (started_ || !serves(reply_.text)) {
                entry.status = InstrumentStatus::Refused;
                entry.refusal_code = caliper_codes::kAppInstrumentProcessService;
                entry.status_text = entry.refusal_code + ": " + missing_service_reason(reply_.text);
                shutdown(socket_, SHUT_WR);
            } else {
                requests_.push_back({Kind::accept_service});
                flush(entry);
            }
            return;
        case ReplyKind::started:
            started_ = true;
            return;
        case ReplyKind::fault:
            return fail(entry, reply_.text);
        case ReplyKind::ready:
            if (pending_ < 0 || reply_.slot != static_cast<uint32_t>(pending_))
                return fail(entry, "Invalid frame reply from the instrument process.");
            if (reply_.surface_id) {
                auto surface = receiver_.take(reply_.surface_id);
                if (!surface) return fail(entry, "Could not import the instrument surface.");
                slots_[pending_] = make_texture(device_, surface);
                CFRelease(surface);
            }
            if (!slots_[pending_]) return fail(entry, "Could not import the instrument texture.");
            // All draws of the former front precede this submission on the app queue.
            if (front_ >= 0) fence_ = (__bridge id<MTLCommandBuffer>)renderer_.last_frame_submission();
            front_ = pending_;
            pending_ = -1;
            child_captures_escape_ = reply_.captures_escape != 0;
            last_frame_ = Clock::now();
            return;
        }
        fail(entry, "Unknown instrument process reply.");
    }

    void request_frame(InstrumentEntry& entry, const CaliperFrameInfo& frame, const ImRect& area) {
        if (pending_ >= 0 || area.GetWidth() <= 0 || area.GetHeight() <= 0) return;
        if (fence_ && fence_.status < MTLCommandBufferStatusCompleted) return;
        if (fence_.status == MTLCommandBufferStatusError) return fail(entry, "The Metal command queue failed.");
        const auto scale = ImGui::GetIO().DisplayFramebufferScale;
        Request r{Kind::frame};
        r.code = front_ == 0 ? 1 : 0;
        r.x = area.GetWidth();
        r.y = area.GetHeight();
        r.scale_x = scale.x;
        r.scale_y = scale.y;
        r.frame = frame;
        r.frame.delta_sec = elapsed_;
        requests_.push_back(r);
        pending_ = r.code;
        elapsed_ = 0;
    }

    HostRenderer& renderer_;
    std::function<bool()> overlay_;
    Receiver receiver_;
    std::unique_ptr<caliper_runner::ChildProcess> child_;
    int socket_ = -1;
    id<MTLDevice> device_;
    id<MTLCommandBuffer> fence_;
    id<MTLTexture> slots_[2]{};
    int front_ = -1;
    int pending_ = -1;
    double elapsed_ = 0;
    Input input_;
    bool started_ = false;
    bool child_captures_escape_ = false;
    std::deque<Request> requests_;
    size_t sent_ = 0;
    Reply reply_{};
    size_t received_ = 0;
    Clock::time_point last_frame_ = Clock::now();
};
} // namespace

void configure(InstrumentLoader& loader, HostRenderer& renderer, LandingScreen& landing,
               std::function<bool()> overlay_open) {
    const char* flag = std::getenv(caliper_env::kInstrumentProcess);
    if (!flag || strcmp(flag, "1")) return;
    loader.set_process_factory([&renderer, &landing, overlay_open = std::move(overlay_open)]
                               (InstrumentEntry& entry) -> std::unique_ptr<Session> {
        for (const auto& service : entry.manifest.required_services) {
            if (!serves(service)) {
                landing.log("in-process launch", entry.manifest.name, "The instrument process cannot serve " + service + ".");
                return nullptr;
            }
        }
        auto session = std::make_unique<MetalSession>(renderer, overlay_open);
        session->start(entry);
        return session;
    });
}

} // namespace caliper_surface
