// The writer of deferred command results (snapshot_encoder.h).
#include "api/snapshot_encoder.h"

#include "../../caliper_codes.gen.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <thread>
#include <utility>

namespace caliper_api {

using caliper_builder::CommandResult;
using caliper_builder::DeferredResult;
using nlohmann::json;

namespace {

// One deferred result to write, and its text once written. A waiting job that a newer one of the same
// slot replaced names its successor, whose text answers it.
struct Job {
    std::shared_ptr<const DeferredResult> deferred;
    std::string text;
    bool done = false;
    bool failed = false;        // the write threw
    bool shut_down = false;     // the writer stopped before it was written
    std::shared_ptr<Job> replaced_by;
};

struct Slot {
    std::shared_ptr<Job> running, waiting;
    bool queued = false;   // in State::ready
};

std::string dump(const json& value) {
    try {
        return value.dump(-1, ' ', false, json::error_handler_t::replace);
    } catch (...) {
        return "null";
    }
}

std::string envelope_text(const CommandResult& r) {
    try {
        return dump(caliper_builder::command_result_to_json(r));
    } catch (...) {
        return command_error_json(r.id, caliper_codes::kCommandHandlerFailed, "The result could not be written as JSON.", "");
    }
}

}  // namespace

struct SnapshotEncoder::State {
    std::mutex m;
    std::condition_variable cv;
    bool stop = false;
    std::thread thread;
    std::map<std::string, Slot> slots;
    std::deque<std::string> ready;   // slots with a waiting job and none running
    std::uint64_t writes = 0;

    // Under m: hands a job to `slot`, replacing the job that waits there. The thread starts with the
    // first job; it ends in shutdown(), which the owner of this state calls while it holds it.
    void submit(const std::string& slot, const std::shared_ptr<Job>& job) {
        if (stop) {
            job->done = job->shut_down = true;
            return;
        }
        if (!thread.joinable()) thread = std::thread([this] { run(); });
        Slot& s = slots[slot];
        if (s.waiting) s.waiting->replaced_by = job;
        s.waiting = job;
        if (!s.running && !s.queued) {
            s.queued = true;
            ready.push_back(slot);
        }
        cv.notify_one();
    }

    void run() {
        std::unique_lock<std::mutex> lock(m);
        for (;;) {
            cv.wait(lock, [this] { return stop || !ready.empty(); });
            if (stop) return;
            const std::string key = ready.front();
            ready.pop_front();
            auto it = slots.find(key);
            if (it == slots.end()) continue;
            Slot& s = it->second;
            s.queued = false;
            if (!s.waiting || s.running) continue;
            std::shared_ptr<Job> job = std::move(s.waiting);
            s.running = job;
            lock.unlock();
            std::string text;
            bool failed = false;
            try {
                text = dump(job->deferred->write());
            } catch (...) {
                failed = true;
            }
            lock.lock();
            job->text = std::move(text);
            job->failed = failed;
            job->done = true;
            job->deferred.reset();
            ++writes;
            // The slot is still there: only this thread erases slots.
            Slot& after = slots.at(key);
            after.running.reset();
            if (after.waiting) {
                after.queued = true;
                ready.push_back(key);
            } else {
                slots.erase(key);
            }
        }
    }

    // Stops the thread and answers every job that still waits.
    void shutdown() {
        std::thread t;
        {
            std::lock_guard<std::mutex> lock(m);
            stop = true;
            t = std::move(thread);
            cv.notify_all();
        }
        if (t.joinable()) t.join();
        std::lock_guard<std::mutex> lock(m);
        for (auto& [key, s] : slots) {
            for (auto* j : {&s.running, &s.waiting})
                if (*j && !(*j)->done) {
                    (*j)->done = (*j)->shut_down = true;
                    (*j)->deferred.reset();
                }
        }
        slots.clear();
        ready.clear();
    }
};

namespace {

class EncodedCommand final : public PendingCommand {
public:
    EncodedCommand(std::shared_ptr<SnapshotEncoder::State> state, std::future<CommandResult> result, std::string slot)
        : state_(std::move(state)), result_(std::move(result)), slot_(std::move(slot)) {}

    bool ready() override {
        std::lock_guard<std::mutex> own(m_);
        if (!job_ && envelope_.empty() && !answered_) {
            if (!result_.valid() || result_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return false;
            CommandResult r;
            try {
                r = result_.get();
            } catch (...) {
                envelope_ = command_error_json("", caliper_codes::kCommandShutdown,
                                               "The command layer went away before this completed.", "");
                answered_ = true;
                return true;
            }
            id_ = r.id;
            if (!r.ok || !r.deferred) {
                envelope_ = envelope_text(r);
                answered_ = true;
                return true;
            }
            job_ = std::make_shared<Job>();
            job_->deferred = std::move(r.deferred);
            std::lock_guard<std::mutex> lock(state_->m);
            state_->submit(slot_, job_);
        }
        if (answered_) return true;
        std::lock_guard<std::mutex> lock(state_->m);
        return current()->done;
    }

    std::string envelope() override {
        std::lock_guard<std::mutex> own(m_);
        if (answered_) return std::move(envelope_);
        std::shared_ptr<Job> job;
        {
            std::lock_guard<std::mutex> lock(state_->m);
            job = current();
            if (!job->done) return command_error_json(id_, caliper_codes::kCommandShutdown, "The result is not written yet.", "");
        }
        if (job->shut_down)
            return command_error_json(id_, caliper_codes::kCommandShutdown, "The app closed before the result was written.", "");
        if (job->failed)
            return command_error_json(id_, caliper_codes::kCommandHandlerFailed, "The result could not be written as JSON.", "");
        // The envelope of command_result_to_json(), with the written text as its result.
        return "{\"id\":" + dump(json(id_)) + ",\"ok\":true,\"result\":" + job->text + "}";
    }

private:
    // Under the state's lock: the job whose text answers this request, following the replacements.
    const std::shared_ptr<Job>& current() {
        while (job_->replaced_by) job_ = job_->replaced_by;
        return job_;
    }

    std::mutex m_;                  // ready() and envelope() may come from two threads
    bool answered_ = false;         // envelope_ holds the answer, with no write
    std::shared_ptr<SnapshotEncoder::State> state_;
    std::future<CommandResult> result_;
    std::string slot_;
    std::string id_;
    std::string envelope_;
    std::shared_ptr<Job> job_;
};

}  // namespace

SnapshotEncoder::SnapshotEncoder() : state_(std::make_shared<State>()) {}

SnapshotEncoder::~SnapshotEncoder() { shutdown(); }

std::unique_ptr<PendingCommand> SnapshotEncoder::pending(std::future<CommandResult> result, std::string slot) {
    return std::make_unique<EncodedCommand>(state_, std::move(result), std::move(slot));
}

void SnapshotEncoder::shutdown() { state_->shutdown(); }

std::size_t SnapshotEncoder::slots() const {
    std::lock_guard<std::mutex> lock(state_->m);
    return state_->slots.size();
}

std::uint64_t SnapshotEncoder::writes() const {
    std::lock_guard<std::mutex> lock(state_->m);
    return state_->writes;
}

bool SnapshotEncoder::running() const {
    std::lock_guard<std::mutex> lock(state_->m);
    return state_->thread.joinable();
}

std::string snapshot_slot(const caliper_builder::CommandInvocation& invocation) {
    return !invocation.session.empty() ? "session:" + invocation.session : "request:" + invocation.id;
}

}  // namespace caliper_api
