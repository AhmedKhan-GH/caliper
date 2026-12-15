// The writer of deferred command results (src/host/api/snapshot_encoder.h): one thread writes them,
// one write runs and one waits in each browser session's slot, a newer result replaces the waiting one
// and answers its request too, a closed request and a shutdown in the middle of a write release
// everything, and a result that is not deferred is answered without the thread.
#include "api/snapshot_encoder.h"

#include <doctest/doctest.h>
#include <nlohmann/json.hpp>

#include <condition_variable>
#include <future>
#include <mutex>
#include <string>
#include <thread>

using caliper_api::PendingCommand;
using caliper_api::SnapshotEncoder;
using caliper_builder::CommandResult;
using caliper_builder::DeferredResult;
using nlohmann::json;

namespace {

// Holds every write until it opens, and counts the writes that started.
struct Gate {
    std::mutex m;
    std::condition_variable cv;
    bool open = false;
    int started = 0;
    void wait_started(int n) {
        std::unique_lock<std::mutex> lock(m);
        cv.wait(lock, [&] { return started >= n; });
    }
    void release() {
        std::lock_guard<std::mutex> lock(m);
        open = true;
        cv.notify_all();
    }
};

class HeldResult final : public DeferredResult {
public:
    HeldResult(Gate& gate, int n) : gate_(gate), n_(n) {}
    json write() const override {
        std::unique_lock<std::mutex> lock(gate_.m);
        ++gate_.started;
        gate_.cv.notify_all();
        gate_.cv.wait(lock, [&] { return gate_.open; });
        return {{"n", n_}};
    }

private:
    Gate& gate_;
    const int n_;
};

// A request whose command answered with a deferred result `n`, handed to the encoder at once.
std::unique_ptr<PendingCommand> request(SnapshotEncoder& encoder, const std::string& slot, const std::string& id,
                                        std::shared_ptr<const DeferredResult> deferred) {
    std::promise<CommandResult> answered;
    CommandResult r = CommandResult::success(id, json::object());
    r.deferred = std::move(deferred);
    answered.set_value(std::move(r));
    std::unique_ptr<PendingCommand> p = encoder.pending(answered.get_future(), slot);
    p->ready();   // the first look hands the result to the writer
    return p;
}

// The envelope once the request is ready; the loop ends when the writer answers.
json answer(PendingCommand& p) {
    while (!p.ready()) std::this_thread::yield();
    return json::parse(p.envelope());
}

}  // namespace

TEST_CASE("snapshot encoder: one write runs for each session, and a newer result replaces the waiting one") {
    Gate gate;
    SnapshotEncoder encoder;
    CHECK_FALSE(encoder.running());
    auto a = request(encoder, "session:one", "api-1", std::make_shared<HeldResult>(gate, 1));
    gate.wait_started(1);   // a is written now, and holds the thread
    auto b = request(encoder, "session:one", "api-2", std::make_shared<HeldResult>(gate, 2));
    auto c = request(encoder, "session:one", "api-3", std::make_shared<HeldResult>(gate, 3));
    auto d = request(encoder, "session:two", "api-4", std::make_shared<HeldResult>(gate, 4));
    CHECK(encoder.running());
    CHECK(encoder.slots() == 2);
    CHECK_FALSE(b->ready());
    gate.release();
    const json ja = answer(*a), jb = answer(*b), jc = answer(*c), jd = answer(*d);
    CHECK(ja == json{{"id", "api-1"}, {"ok", true}, {"result", {{"n", 1}}}});
    // b waited and was replaced by c: both get c's result, each with its own id.
    CHECK(jb == json{{"id", "api-2"}, {"ok", true}, {"result", {{"n", 3}}}});
    CHECK(jc == json{{"id", "api-3"}, {"ok", true}, {"result", {{"n", 3}}}});
    // Another session's request is its own.
    CHECK(jd["result"]["n"] == 4);
    CHECK(encoder.writes() == 3);   // a, c and d; b was never written
    CHECK(encoder.slots() == 0);
}

TEST_CASE("snapshot encoder: a request closed while its result is written releases its slot") {
    Gate gate;
    SnapshotEncoder encoder;
    auto a = request(encoder, "session:one", "api-1", std::make_shared<HeldResult>(gate, 1));
    gate.wait_started(1);
    a.reset();   // the browser went away
    gate.release();
    // A later request of the same session is written in the slot that the closed one released.
    auto b = request(encoder, "session:one", "api-2", std::make_shared<HeldResult>(gate, 2));
    CHECK(answer(*b)["result"]["n"] == 2);
    CHECK(encoder.writes() == 2);
    CHECK(encoder.slots() == 0);
}

TEST_CASE("snapshot encoder: shutdown during a write ends it, and what waits answers command.shutdown") {
    Gate gate;
    SnapshotEncoder encoder;
    auto a = request(encoder, "session:one", "api-1", std::make_shared<HeldResult>(gate, 1));
    gate.wait_started(1);
    auto b = request(encoder, "session:one", "api-2", std::make_shared<HeldResult>(gate, 2));
    // Shutdown takes the thread before it joins. Keep the first write blocked until
    // then, or the writer can finish both jobs before shutdown starts.
    std::future<void> stopped = std::async(std::launch::async, [&] { encoder.shutdown(); });
    while (encoder.running()) std::this_thread::yield();
    gate.release();
    stopped.get();
    CHECK_FALSE(encoder.running());
    CHECK(answer(*a)["result"]["n"] == 1);
    const json jb = answer(*b);
    REQUIRE(jb.at("ok") == false);
    CHECK(jb.at("error").at("code") == "command.shutdown");
    // After the shutdown, a new request is answered at once without a thread.
    auto c = request(encoder, "session:one", "api-3", std::make_shared<HeldResult>(gate, 3));
    CHECK(answer(*c)["error"]["code"] == "command.shutdown");
    CHECK_FALSE(encoder.running());
    CHECK(encoder.slots() == 0);
}

TEST_CASE("snapshot encoder: a result that is not deferred is answered without the writer's thread") {
    SnapshotEncoder encoder;
    std::promise<CommandResult> answered;
    answered.set_value(CommandResult::success("api-1", json{{"plain", true}}));
    auto p = encoder.pending(answered.get_future(), "session:one");
    CHECK(answer(*p) == json{{"id", "api-1"}, {"ok", true}, {"result", {{"plain", true}}}});
    std::promise<CommandResult> refused;
    refused.set_value(CommandResult::failure("api-2", caliper_builder::Error("panel.not_found", "No panel.", "args.panel")));
    auto q = encoder.pending(refused.get_future(), "session:one");
    CHECK(answer(*q)["error"]["code"] == "panel.not_found");
    CHECK_FALSE(encoder.running());
    CHECK(encoder.writes() == 0);
}
