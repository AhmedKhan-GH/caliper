#include "remote_jobs.h"

#include "host_services.h"
#include "job_system.h"
#include <algorithm>
#include <cmath>
#include <list>
#include <utility>

namespace caliper_surface::service {
namespace {
using JobView = caliper_host::JobSystem::JobView;
using Clock = std::chrono::steady_clock;
constexpr uint32_t kRunning = 1u << 0;
constexpr uint32_t kFailed = 1u << 1;
constexpr uint32_t kCancel = 1u << 0;

bool send_job(JobView& view) {
    Message request{};
    request.op = Op::job;
    request.id = view.id;
    request.flags = (view.running ? kRunning : 0u) | (view.failed ? kFailed : 0u);
    request.value = view.progress;
    request.name = std::move(view.label);
    request.text = std::move(view.message);
    const Message reply = call(std::move(request));
    if (reply.op != Op::ok || reply.id != view.id) return false;
    if (view.running && (reply.flags & kCancel))
        caliper_host::host_job_system().request_cancel(view.id);
    return true;
}
} // namespace

RemoteJobs::RemoteJobs() : jobs_(caliper_host::host_job_system()) {}

RemoteJobs::~RemoteJobs() {
    for (const auto& entry : active_) jobs_.disconnect_remote_view(entry.second);
}

Message RemoteJobs::job_update(const Message& request) {
    if (request.op != Op::job || request.id == 0 || !request.bytes.empty() ||
        (request.flags & ~(kRunning | kFailed)) || !fits(request))
        return failure("Invalid job update.");

    Message reply{};
    reply.op = Op::ok;
    reply.id = request.id;
    const auto active = active_.find(request.id);
    // The publisher announces new IDs in order. An older ID outside the
    // active set reached a terminal state, even if the tray has cleared it.
    if (active == active_.end() && request.id <= newest_) return reply;

    JobView view;
    view.label = request.name;
    view.message = request.text;
    if (std::isfinite(request.value))
        view.progress = static_cast<float>(std::clamp(request.value, 0.0, 1.0));
    view.running = (request.flags & kRunning) != 0;
    view.failed = (request.flags & kFailed) != 0;
    if (active == active_.end()) {
        const uint64_t app_id = jobs_.add_remote_view(std::move(view));
        if (request.flags & kRunning) {
            if (!app_id) return failure("The remote job limit is full.");
            active_.emplace(request.id, app_id);
        }
        newest_ = request.id;
    } else {
        if (jobs_.update_remote_view(active->second, std::move(view))) reply.flags = kCancel;
        if (!(request.flags & kRunning)) active_.erase(active);
    }
    return reply;
}

void JobPublisher::publish(bool flush) {
    auto& jobs = caliper_host::host_job_system();
    const auto until = Clock::now() + std::chrono::milliseconds{kRefreshMs};
    std::size_t remaining = running.size();
    bool more_new = true;
    while ((remaining || more_new) && (flush || Clock::now() < until)) {
        // Alternate the two sources, even if one call uses the full period.
        if (more_new && (announce || !remaining)) {
            announce = false;
            auto view = jobs.next_local_view(newest, kStringBytes);
            if (!view) {
                more_new = false;
                continue;
            }
            if (!send_job(*view)) return;
            newest = view->id;
            if (view->running) running.push_back(view->id);
            continue;
        }

        announce = true;
        --remaining;
        const uint64_t id = running.front();
        auto view = jobs.next_local_view(id - 1, kStringBytes);
        if (!view || view->id != id) {
            // The join can take a job out of the list until it has a final
            // view. Keep its ID until the final flush has checked the list.
            if (flush) running.pop_front();
            else running.splice(running.end(), running, running.begin());
            continue;
        }
        if (!send_job(*view)) return;
        if (view->running) running.splice(running.end(), running, running.begin());
        else running.pop_front();
    }
}

} // namespace caliper_surface::service
