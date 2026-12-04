#include <caliper_builder/commands/queue.h>

#include "../../caliper_codes.gen.h"

#include <algorithm>
#include <utility>
#include <vector>

namespace caliper_builder {

namespace {

CommandResult shutdown_result(const std::string& id) {
    return CommandResult::failure(id, Error(caliper_codes::kCommandShutdown, "The command queue shut down before this completed.", ""));
}

std::future<CommandResult> ready(CommandResult result) {
    std::promise<CommandResult> p;
    p.set_value(std::move(result));
    return p.get_future();
}

}  // namespace

CommandQueue::CommandQueue(CommandRegistry& registry) : CommandQueue(registry, Options{}) {}

CommandQueue::CommandQueue(CommandRegistry& registry, Options options) : registry_(registry), options_(options) {
    if (options_.max_waiting == 0) options_.max_waiting = 1;
    if (!options_.now) options_.now = [] { return std::chrono::steady_clock::now(); };
}

CommandQueue::~CommandQueue() { shutdown(); }

std::future<CommandResult> CommandQueue::enqueue(Item item) {
    std::lock_guard<std::mutex> lock(mutex_);
    const std::string id = item.kind == Kind::invoke ? item.invocation.id : std::string();
    if (shut_) return ready(shutdown_result(id));
    if (items_.size() >= options_.max_waiting)
        return ready(CommandResult::failure(
            id, Error(caliper_codes::kCommandQueueFull, "Too many commands already wait to run; try again later.", "")));
    std::future<CommandResult> f = item.promise.get_future();
    items_.push_back(std::move(item));
    return f;
}

std::future<CommandResult> CommandQueue::submit(CommandInvocation invocation, SubmitOptions options) {
    Item item;
    item.kind = Kind::invoke;
    item.invocation = std::move(invocation);
    item.wait = options.wait_for_approval;
    item.timeout = options.approval_timeout;
    return enqueue(std::move(item));
}

std::future<CommandResult> CommandQueue::approve(std::string approval_id) {
    Item item;
    item.kind = Kind::approve;
    item.approval = std::move(approval_id);
    return enqueue(std::move(item));
}

std::future<CommandResult> CommandQueue::deny(std::string approval_id) {
    Item item;
    item.kind = Kind::deny;
    item.approval = std::move(approval_id);
    return enqueue(std::move(item));
}

void CommandQueue::remember(const std::string& approval, const CommandResult& result) {
    outcomes_.emplace_back(approval, result);
    while (outcomes_.size() > options_.max_outcomes) outcomes_.pop_front();
}

void CommandQueue::expire_waits() {
    std::vector<std::pair<std::string, std::promise<CommandResult>>> expired;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (waiting_approval_.empty()) return;
        const auto now = options_.now();
        for (auto it = waiting_approval_.begin(); it != waiting_approval_.end();) {
            if (it->second.deadline && now >= *it->second.deadline) {
                expired.emplace_back(it->first, std::move(it->second.promise));
                it = waiting_approval_.erase(it);
            } else {
                ++it;
            }
        }
    }
    for (auto& e : expired) {
        CommandResult r = registry_.expire_approval(e.first);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (r.error.code != caliper_codes::kCommandUnknownApproval) remember(e.first, r);
        }
        e.second.set_value(std::move(r));
    }
}

std::size_t CommandQueue::drain(std::size_t max) {
    expire_waits();
    std::size_t ran = 0;
    while (ran < max && !registry_.checkpoint_pending()) {
        Item item;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (shut_ || items_.empty()) break;
            item = std::move(items_.front());
            items_.pop_front();
            ++running_;
        }
        ++ran;
        auto work = std::make_shared<Item>(std::move(item));
        auto reply = [this, work](CommandResult r) {
            if (work->kind == Kind::invoke) finish_invocation(*work, std::move(r));
            else finish_decision(*work, std::move(r));
            std::lock_guard<std::mutex> lock(mutex_);
            --running_;
            idle_.notify_all();
        };
        if (work->kind == Kind::invoke) {
            registry_.dispatch(std::move(work->invocation), std::move(reply));
        } else {
            bool waited;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                waited = waiting_approval_.count(work->approval) > 0;
            }
            if (work->kind == Kind::approve) registry_.dispatch_approval(work->approval, waited, std::move(reply));
            else reply(registry_.deny(work->approval));
        }
    }
    return ran;
}

void CommandQueue::finish_invocation(Item& item, CommandResult r) {
    if (r.error.code == caliper_codes::kCommandNeedsApproval && item.wait) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!shut_) {
                Waiting w;
                w.promise = std::move(item.promise);
                w.timeout = item.timeout;
                if (item.timeout.count() > 0) w.deadline = options_.now() + item.timeout;
                waiting_approval_.emplace(r.approval, std::move(w));
                return;
            }
        }
        registry_.cancel_approval(r.approval);
        r = shutdown_result(r.id);
    }
    item.promise.set_value(std::move(r));
}

void CommandQueue::finish_decision(Item& item, CommandResult r) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (r.error.code != caliper_codes::kCommandUnknownApproval && r.error.code != caliper_codes::kCommandWrongThread) {
            remember(item.approval, r);
            const auto it = waiting_approval_.find(item.approval);
            if (it != waiting_approval_.end()) {
                if (r.error.code == caliper_codes::kCommandNeedsApproval && !r.approval.empty() && r.approval != item.approval) {
                    Waiting w = std::move(it->second);
                    waiting_approval_.erase(it);
                    if (w.timeout.count() > 0) w.deadline = options_.now() + w.timeout;
                    waiting_approval_.emplace(r.approval, std::move(w));
                } else {
                    it->second.promise.set_value(r);
                    waiting_approval_.erase(it);
                }
            }
        }
    }
    item.promise.set_value(std::move(r));
}

void CommandQueue::shutdown() {
    std::deque<Item> items;
    std::map<std::string, Waiting> waiting;
    {
        std::unique_lock<std::mutex> lock(mutex_);
        shut_ = true;
        idle_.wait(lock, [this] { return running_ == 0; });
        items.swap(items_);
        waiting.swap(waiting_approval_);
    }
    for (auto& item : items)
        item.promise.set_value(shutdown_result(item.kind == Kind::invoke ? item.invocation.id : std::string()));
    for (auto& w : waiting) w.second.promise.set_value(shutdown_result(""));
    registry_.cancel_pending();
}

std::optional<QueuedItem> CommandQueue::peek() const {
    if (registry_.checkpoint_pending()) return std::nullopt;
    std::lock_guard<std::mutex> lock(mutex_);
    if (shut_ || items_.empty()) return std::nullopt;
    const Item& front = items_.front();
    QueuedItem out;
    out.kind = front.kind == Kind::invoke ? QueuedItem::Kind::invoke
               : front.kind == Kind::approve ? QueuedItem::Kind::approve
                                             : QueuedItem::Kind::deny;
    if (front.kind == Kind::invoke) out.invocation = front.invocation;
    out.approval = front.approval;
    return out;
}

bool CommandQueue::is_shut_down() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return shut_;
}

std::size_t CommandQueue::waiting() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return items_.size();
}

std::optional<CommandResult> CommandQueue::approval_outcome(const std::string& approval_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = outcomes_.rbegin(); it != outcomes_.rend(); ++it)
        if (it->first == approval_id) return it->second;
    return std::nullopt;
}

std::optional<std::chrono::milliseconds> CommandQueue::approval_time_left(const std::string& approval_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = waiting_approval_.find(approval_id);
    if (it == waiting_approval_.end() || !it->second.deadline) return std::nullopt;
    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(*it->second.deadline - options_.now());
    return std::max(left, std::chrono::milliseconds(0));
}

}  // namespace caliper_builder
