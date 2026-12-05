// test_cpp_controls.cpp: run control publish order at the transport hooks of ControlsState. ControlsState is
// internal to Caliper::Caliper (hidden symbols), thus this target compiles it from source and gives it fake hooks.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "controls_state.h"

#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace wire = caliper_net::wire;
using caliper::detail::ControlsState;
using caliper::detail::ControlsTransportHooks;

namespace {

// A hang guard only: each wait ends on an event that the test causes, and the test fails when a guard expires.
constexpr auto kHangGuard = std::chrono::seconds(10);
// How often the held pump thread looks at the trainer's state. With the fix the trainer cannot hand "paused" off
// while the pump holds its frame, thus this tick ends the hold, and the test cannot fail. Without the fix the
// trainer's "paused" delivery usually wakes the pump first, and the test fails. When a tick falls in the few
// microseconds between the trainer's data_pending call and its delivery, the old code passes this run. Thus the test
// fails nearly always without the fix (1000 of 1000 runs on the development machine), not always.
constexpr auto kHoldTick = std::chrono::milliseconds(5);

std::string run_state(const wire::Message& m) {
    const auto* c = std::get_if<wire::Controls>(&m);
    const caliper_net::Json* st = c ? c->run.find("state") : nullptr;
    return st && st->is_string() ? st->as_string() : std::string();
}

}  // namespace

TEST_CASE("run controls: a frame built before a state change never reaches the transport after the newer state") {
    // The transport keeps the newest CONTROLS frame that it receives for a link. The pump thread builds "pausing"
    // for a viewer's PAUSE and is held between the build and the hand-off until the trainer thread has set
    // "paused" (the data_pending hook runs after that and before the trainer publishes). When the trainer could
    // hand "paused" off first, the stale "pausing" arrived last and the viewer showed "pausing" for a paused run
    // (caliper_cpp_sending_tests, CI run 47525282639).
    auto cs = std::make_shared<ControlsState>();
    std::mutex mu;
    std::condition_variable cv;
    std::vector<std::string> delivered;
    bool pump_holds_pausing = false;
    bool trainer_paused = false;
    bool hold_expired = false;

    ControlsTransportHooks hooks;
    hooks.has_transport = [] { return true; };
    hooks.controllers_count = [] { return 1; };
    hooks.peer_may_control = [](caliper_net::ConnId) { return true; };
    hooks.data_pending = [&] {
        std::lock_guard<std::mutex> lk(mu);
        trainer_paused = true;  // no notify: the held pump thread sees this at the next delivery or tick
        return false;
    };
    hooks.reply = [](caliper_net::ConnId, const wire::Message&) {};
    hooks.broadcast = [&](const wire::Message& m, const std::string&) {
        const std::string st = run_state(m);
        std::unique_lock<std::mutex> lk(mu);
        if (st == CALIPER_NET_RUN_PAUSING && !pump_holds_pausing) {
            pump_holds_pausing = true;
            cv.notify_all();
            const auto give_up = std::chrono::steady_clock::now() + kHangGuard;
            while (!trainer_paused && std::chrono::steady_clock::now() < give_up) cv.wait_for(lk, kHoldTick);
            hold_expired = !trainer_paused;
        }
        delivered.push_back(st);
        cv.notify_all();
    };
    cs->set_hooks(std::move(hooks));

    // Resumes the run and joins both threads also when an assertion ends the test early.
    struct Threads {
        ControlsState& cs;
        std::thread pump, trainer;
        ~Threads() {
            cs.resume();
            if (pump.joinable()) pump.join();
            if (trainer.joinable()) trainer.join();
        }
    } threads{*cs};

    cs->step(1);  // the first checkpoint publishes "running"
    threads.pump = std::thread([&] {
        wire::Control pause;
        pause.request_id = 1;
        pause.op = CALIPER_NET_OP_PAUSE;
        cs->on_control(1, pause);
    });
    {
        std::unique_lock<std::mutex> lk(mu);
        REQUIRE(cv.wait_for(lk, kHangGuard, [&] { return pump_holds_pausing; }));
    }
    threads.trainer = std::thread([&] { cs->step(2); });  // sets "paused", publishes it and waits while paused
    threads.pump.join();  // the pump thread has handed its frame off

    // The run is paused and nothing publishes again until it resumes. Thus once "paused" has reached the transport,
    // every later frame must also say "paused", and the newest frame, the one a viewer keeps, says "paused".
    std::unique_lock<std::mutex> lk(mu);
    CHECK_FALSE(hold_expired);
    const auto has_paused = [&] {
        for (const auto& st : delivered)
            if (st == CALIPER_NET_RUN_PAUSED) return true;
        return false;
    };
    REQUIRE(cv.wait_for(lk, kHangGuard, has_paused));
    std::string order;
    bool stale_after_paused = false, seen_paused = false;
    for (const auto& st : delivered) {
        order += (order.empty() ? "" : ",") + st;
        stale_after_paused |= seen_paused && st != CALIPER_NET_RUN_PAUSED;
        seen_paused |= st == CALIPER_NET_RUN_PAUSED;
    }
    INFO("delivered: " << order);
    CHECK_FALSE(stale_after_paused);
    CHECK(delivered.back() == CALIPER_NET_RUN_PAUSED);
}
