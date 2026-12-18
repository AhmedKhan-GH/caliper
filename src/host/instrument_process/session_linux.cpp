// The Linux session of the instrument host process. It follows session.mm. The
// child shares each slot as Vulkan memory with an opaque descriptor on the
// frame socket (shared_surface_linux.h) instead of an IOSurface over Mach.
#include "session.h"
#include "service_proxy.h"
#include "input.h"
#include "shared_surface_linux.h"
#include "app_paths.h"
#include "caliper_codes.gen.h"
#include "instrument_loader.h"
#include "renderer/host_renderer.h"
#include "renderer/linux_vulkan.h"
#include "runner/child_process.h"
#include "ui/work_area.h"
#if CALIPER_WITH_BUILDER
#include "ui_piece/ui_imgui.h"
#endif

#include <cerrno>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fcntl.h>
#include <sys/socket.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace caliper_surface {
using namespace caliper_host;
namespace {

using Clock = std::chrono::steady_clock;
// Estimate for showing the Stop control. This delay never ends a process.
constexpr std::chrono::milliseconds kShowStopDelay{500};

struct Geometry {
    float width{}, height{}, scale_x{}, scale_y{};

    bool operator==(const Geometry& other) const {
        return width == other.width && height == other.height &&
               scale_x == other.scale_x && scale_y == other.scale_y;
    }
};

struct Slot {
    std::shared_ptr<SlotImage> image;
    uint64_t texture = 0;
};

struct Descriptor {
    int fd = -1;
    ~Descriptor() {
        if (fd >= 0) close(fd);
    }
    int release() { return std::exchange(fd, -1); }
};

class VulkanSession final : public Session {
public:
    VulkanSession(HostRenderer& renderer, std::function<bool()> overlay, StopCommand stop_command)
        : renderer_(renderer), overlay_(std::move(overlay)), stop_command_(std::move(stop_command)) {}

    ~VulkanSession() override {
        if (socket_ >= 0) close(socket_);
        // The reader retires its acquire independently of the renderer's UI draws.
        reader_.reset();
    }

    bool reaped() override {
        int64_t status;
        if (child_ && !child_->poll(&status)) return false;
        return !services_ || services_->finish();
    }

    void start(InstrumentEntry& entry) {
        vulkan_ = dynamic_cast<LinuxVulkanRenderer*>(&renderer_);
        device_ = vulkan_ ? vulkan_->device() : nullptr;
        DeviceIds ids{};
        if (!device_ || !device_ids(*device_, ids) || !(reader_ = SlotReader::create(device_, nullptr)))
            return fail(entry, "Could not open the Vulkan surface receiver.");
        int pair[2];
        // Linux has no POSIX_SPAWN_CLOEXEC_DEFAULT. Only the copy on the stdin of the child reaches it.
        if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, pair)) return fail(entry, strerror(errno));
        socket_ = pair[0];
        // The display thread never waits on the frame socket. Linux has no
        // SO_NOSIGPIPE, thus each send uses MSG_NOSIGNAL.
        const int flags = fcntl(socket_, F_GETFL);
        if (flags == -1 || fcntl(socket_, F_SETFL, flags | O_NONBLOCK) == -1) {
            const int error = errno;
            close(pair[1]);
            return fail(entry, strerror(error));
        }
        services_ = service::Server::start(socket_);
        if (!services_) {
            close(pair[1]);
            return fail(entry, "Could not open the instrument service channel.");
        }
        caliper_runner::ChildSpec spec;
        spec.program = (std::filesystem::path(caliper::executable_dir()) / "caliper-instrument-host").string();
        spec.args = {std::to_string(getpid()), format_ids(ids), entry.manifest_path, entry.manifest.id,
                     std::filesystem::path(entry.data_dir).parent_path().string()};
        spec.env = caliper_runner::current_environment();
        spec.input_fd = pair[1];
        spec.inherit_stderr = true;
        std::string error;
        child_ = caliper_runner::start_child(spec, &error);
        close(pair[1]);
        if (!child_) fail(entry, error);
    }

    bool waiting() const override { return front_ < 0 || !(front_geometry_ == geometry_); }
    bool captures_escape() const override { return input_.focused() && child_captures_escape_; }

    void close_page() override {
        shutdown(socket_, SHUT_WR);
    }

    bool stop(InstrumentEntry& entry) override {
        int64_t status;
        if (!child_ || child_->poll(&status)) return false;
        child_->kill();
        fail(entry, "The instrument process was stopped.");
        return true;
    }

    void poll(InstrumentEntry& entry) override {
        if (entry.status == InstrumentStatus::Closing) {
            int64_t status;
            if (!child_->poll(&status)) return;
            if (status != 0) {
                fail(entry, "Instrument process exited during cleanup (" + std::to_string(status) + ").");
            } else if (services_->finish()) {
                // Launch can replace a Ready session. Keep Closing until both workers finish.
                entry.status = InstrumentStatus::Ready;
                entry.status_text.clear();
            }
            return;
        }
        if (entry.status != InstrumentStatus::Active) return;
        // Check for exit before the read. If the child exits during the read,
        // the next poll drains its final refusal or fault before reporting exit.
        int64_t status;
        const bool exited = child_->poll(&status);
        for (size_t i = 0; i < kFrameInputLimit; ++i) {
            auto* bytes = reinterpret_cast<char*>(&reply_);
            const auto n = descriptors_.receive(socket_, bytes + received_, sizeof(reply_) - received_);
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
        if (exited)
            fail(entry, "Instrument process exited (" + std::to_string(status) + ").");
    }

    void draw(InstrumentEntry& entry, const CaliperFrameInfo& frame) override {
        const auto area = work_area();
        const auto scale = ImGui::GetIO().DisplayFramebufferScale;
        const Geometry current{area.GetWidth(), area.GetHeight(), scale.x, scale.y};
        if (!(current == geometry_)) {
            if (front_ >= 0) input_.geometry_changed(input_queue_);
            geometry_ = current;
        }
        if (ready_) {
            if (pending_geometry_ == geometry_) {
                // The previous front can still be in the last app frame. The
                // acquire comes after that frame on the same queue, thus its
                // fence replaces last_frame_submission(), which is null on Linux.
                if (reader_->acquire(slots_[pending_].image)) {
                    front_ = pending_;
                    front_geometry_ = pending_geometry_;
                    child_captures_escape_ = ready_captures_escape_;
                    last_frame_ = Clock::now();
                } else {
                    fail(entry, "The Vulkan command queue failed.");
                }
            }
            pending_ = -1;
            ready_ = false;
            if (entry.status != InstrumentStatus::Active) return;
        }
        elapsed_ += frame.delta_sec;
        if (started_) {
            if (front_ >= 0) input_.collect(area, overlay_(), input_queue_);
            request_frame(entry, frame);
        }
        flush(entry);
        if (entry.status != InstrumentStatus::Active) return;
        if (!waiting())
            ImGui::GetBackgroundDrawList()->AddImage(static_cast<ImTextureID>(slots_[front_].texture),
                                                     area.Min, area.Max);
        const bool stalled = Clock::now() - last_frame_ >= kShowStopDelay;
        const auto flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings;
        if (waiting()) {
            ImGui::SetNextWindowPos(area.Min);
            ImGui::SetNextWindowSize(area.GetSize());
            ImGui::Begin("##instrument-process-loading", nullptr, flags | ImGuiWindowFlags_NoInputs);
#if CALIPER_WITH_BUILDER
            caliper::SourceGate first_frame;
            caliper_ui::draw_ui_loading_state(area.Min, area.Max, first_frame, caliper_ui::sternbild_ui_look());
#else
            ImGui::ProgressBar(-static_cast<float>(ImGui::GetTime()), {-1, 0}, "Loading instrument");
#endif
            ImGui::End();
        }
        if (stalled) {
            ImGui::SetNextWindowPos(area.Min);
            ImGui::Begin("##instrument-process-stop", nullptr, flags | ImGuiWindowFlags_AlwaysAutoResize);
            ImGui::TextUnformatted("Waiting for an instrument frame.");
            ImGui::SameLine();
            if (ImGui::Button("Stop")) stop_command_(entry.manifest.id);
            ImGui::End();
        }
    }

private:
    static void fail(InstrumentEntry& entry, std::string message) {
        entry.status = InstrumentStatus::Quarantined;
        entry.process_fault = true;
        entry.status_text = std::move(message);
    }

    void flush(InstrumentEntry& entry) {
        if (requests_.empty()) return;
        const auto* bytes = reinterpret_cast<const char*>(requests_.data());
        const size_t size = requests_.size() * sizeof(Request);
        const auto n = send(socket_, bytes + sent_, size - sent_, MSG_NOSIGNAL);
        if (n < 0 && (errno == EAGAIN || errno == EINTR)) return;
        if (n <= 0) return fail(entry, "The instrument process disconnected.");
        sent_ += n;
        if (sent_ == size) {
            requests_.clear();
            sent_ = 0;
        }
    }

    void on_reply(InstrumentEntry& entry) {
        reply_.text[sizeof(reply_.text) - 1] = '\0';
        // A descriptor comes only with a ready reply that names a new surface.
        // Each descriptor that the app does not import closes here.
        Descriptor descriptor;
        const bool one = descriptors_.take(descriptor.fd);
        if (!one || (descriptor.fd >= 0 && (reply_.kind != ReplyKind::ready || !reply_.surface_id)))
            return fail(entry, "Invalid frame reply from the instrument process.");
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
                if (descriptor.fd < 0) return fail(entry, "Could not import the instrument surface.");
                const auto extent = slot_extent(pending_geometry_.width, pending_geometry_.height,
                                                pending_geometry_.scale_x, pending_geometry_.scale_y);
                auto image = import_slot(device_, extent, descriptor.release(), nullptr);
                if (!image) return fail(entry, "Could not import the instrument surface.");
                const auto view = image->view;
                // The renderer keeps the import until the last frame that read it retires.
                slots_[pending_] = {image, vulkan_->sample(view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, image)};
            }
            if (!slots_[pending_].texture) return fail(entry, "Could not import the instrument texture.");
            ready_ = true;
            ready_captures_escape_ = reply_.captures_escape != 0;
            return;
        }
        fail(entry, "Unknown instrument process reply.");
    }

    void request_frame(InstrumentEntry& entry, const CaliperFrameInfo& frame) {
        if (pending_ >= 0 || !requests_.empty() || geometry_.width <= 0 || geometry_.height <= 0) return;
        const VkResult acquired = reader_->status();
        if (acquired == VK_NOT_READY) return;
        if (acquired != VK_SUCCESS) return fail(entry, "The Vulkan command queue failed.");
        Request r{Kind::frame};
        r.code = front_ == 0 ? 1 : 0;
        r.x = geometry_.width;
        r.y = geometry_.height;
        r.scale_x = geometry_.scale_x;
        r.scale_y = geometry_.scale_y;
        r.frame = frame;
        r.frame.delta_sec = elapsed_;
        input_queue_.append_to(requests_, !waiting());
        requests_.push_back(r);
        pending_geometry_ = geometry_;
        pending_ = r.code;
        elapsed_ = 0;
    }

    HostRenderer& renderer_;
    std::function<bool()> overlay_;
    StopCommand stop_command_;
    LinuxVulkanRenderer* vulkan_ = nullptr;
    std::shared_ptr<caliper_gfx::VulkanDevice> device_;
    std::unique_ptr<caliper_runner::ChildProcess> child_;
    std::unique_ptr<service::Server> services_;
    int socket_ = -1;
    Slot slots_[2]{};
    // Declared after the slots, thus it ends first.
    std::unique_ptr<SlotReader> reader_;
    int front_ = -1;
    int pending_ = -1;
    double elapsed_ = 0;
    Input input_;
    bool started_ = false;
    bool child_captures_escape_ = false;
    Geometry geometry_, pending_geometry_, front_geometry_;
    bool ready_ = false;
    bool ready_captures_escape_ = false;
    InputQueue input_queue_;
    std::vector<Request> requests_;
    size_t sent_ = 0;
    Reply reply_{};
    size_t received_ = 0;
    DescriptorReader descriptors_;
    Clock::time_point last_frame_ = Clock::now();
};
} // namespace

void configure(InstrumentLoader& loader, HostRenderer& renderer,
               std::function<bool()> overlay_open, StopCommand stop_command) {
    loader.set_process_factory([&renderer, overlay_open = std::move(overlay_open),
                                stop_command = std::move(stop_command)]
                               (InstrumentEntry& entry) -> std::unique_ptr<Session> {
        auto session = std::make_unique<VulkanSession>(renderer, overlay_open, stop_command);
        session->start(entry);
        return session;
    });
}

} // namespace caliper_surface
