// test_cpp_controls.cpp: run control and selection publish order at the transport hooks of ControlsState.
// ControlsState is internal to Caliper::Caliper (hidden symbols), thus this target compiles it from source and
// gives it fake hooks.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include "../../tests/test_notice.h"

#include "controls_state.h"

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <variant>
#include <vector>

namespace wire = caliper_net::wire;
using caliper::detail::ControlsState;
using caliper::detail::ControlsTransportHooks;

namespace {

std::string run_state(const wire::Message& m) {
    const auto* c = std::get_if<wire::Controls>(&m);
    const caliper_net::Json* st = c ? c->run.find("state") : nullptr;
    return st && st->is_string() ? st->as_string() : std::string();
}

// The items of a SELECTION frame, as "1,2".
std::string selected_items(const wire::Selection& s) {
    std::string items;
    for (const caliper_net::Json& id : s.items.items()) {
        int64_t v = -1;
        id.get_i64(&v);
        items += (items.empty() ? "" : ",") + std::to_string(v);
    }
    return items;
}

// Transport hooks that give the items of each SELECTION frame of the space "cells" to `sink`, in hand-off order.
ControlsTransportHooks selection_hooks(std::function<void(const std::string&)> sink) {
    ControlsTransportHooks hooks;
    hooks.has_transport = [] { return true; };
    hooks.controllers_count = [] { return 1; };
    hooks.peer_may_control = [](caliper_net::ConnId) { return true; };
    hooks.data_pending = [] { return false; };
    hooks.reply = [](caliper_net::ConnId, const wire::Message&) {};
    hooks.broadcast = [sink = std::move(sink)](const wire::Message& m, const std::string&) {
        const auto* s = std::get_if<wire::Selection>(&m);
        if (s && s->space == "cells") sink(selected_items(*s));
    };
    return hooks;
}

// Fails the test when an older selection follows the newest one ("2"), or when the last one is not the newest.
void check_newest_last(const std::vector<std::string>& frames) {
    REQUIRE_FALSE(frames.empty());
    std::string order;
    bool stale_after_newest = false, seen_newest = false;
    for (const auto& items : frames) {
        order += (order.empty() ? "" : " | ") + items;
        stale_after_newest |= seen_newest && items != "2";
        seen_newest |= items == "2";
    }
    INFO("frames in hand-off order: " << order);
    CHECK_FALSE(stale_after_newest);
    CHECK(frames.back() == "2");
}

// The wait of a test for a selection details callback. Empty: wait until the callback returns.
std::function<bool(std::future<caliper::detail::SelectionDetailsOutcome>&)> details_wait;

}  // namespace

// The library defines this wait in selection_details_wait.cpp with the CALIPER_NET_DETAILS_TIMEOUT_MS limit. This
// target compiles ControlsState from source, thus a test can hold the pump in the wait and choose its result.
bool caliper::detail::await_selection_details(std::future<SelectionDetailsOutcome>& outcome) {
    if (details_wait) return details_wait(outcome);
    outcome.wait();
    return true;
}

TEST_CASE("run controls: a frame built before a state change never reaches the transport after the newer state") {
    // The transport keeps the newest CONTROLS frame that it receives for a link. The pump thread builds "pausing"
    // for a viewer's PAUSE and is held between the build and the hand-off until the trainer thread reaches
    // the data wait (the data_pending hook runs before the trainer publishes "paused"). When the trainer could
    // hand "paused" off first, the stale "pausing" arrived last and the viewer showed "pausing" for a paused run
    // (caliper_cpp_sending_tests, CI run 47525282639). With the publish lock the order is fixed and the test cannot
    // fail. Without it, the released pump and the trainer race for the test's lock after data_pending, thus the
    // test finds the old order only in the runs where the trainer hands "paused" off first: 40 of 200 runs on one
    // Spark core against a library without the publish lock of broadcast_controls.
    std::mutex mu;
    std::condition_variable cv;
    std::vector<std::string> delivered;
    bool pump_holds_pausing = false;
    bool pump_released = false;
    bool pump_returned = false;
    bool trainer_returned = false;
    auto cs = std::make_shared<ControlsState>();

    ControlsTransportHooks hooks;
    hooks.has_transport = [] { return true; };
    hooks.controllers_count = [] { return 1; };
    hooks.peer_may_control = [](caliper_net::ConnId) { return true; };
    hooks.data_pending = [&] {
        std::lock_guard<std::mutex> lk(mu);
        pump_released = true;
        cv.notify_all();
        return false;
    };
    hooks.reply = [](caliper_net::ConnId, const wire::Message&) {};
    hooks.broadcast = [&](const wire::Message& m, const std::string&) {
        const std::string st = run_state(m);
        std::unique_lock<std::mutex> lk(mu);
        if (st == CALIPER_NET_RUN_PAUSING && !pump_holds_pausing) {
            pump_holds_pausing = true;
            cv.notify_all();
            cv.wait(lk, [&] { return pump_released; });
        }
        delivered.push_back(st);
        cv.notify_all();
    };
    cs->set_hooks(std::move(hooks));

    // Release the pump before resume(), which can take the publish lock.
    struct Threads {
        ControlsState& cs;
        std::mutex& mu;
        std::condition_variable& cv;
        bool& pump_released;
        std::thread pump, trainer;
        ~Threads() {
            {
                std::lock_guard<std::mutex> lk(mu);
                pump_released = true;
            }
            cv.notify_all();
            cs.resume();
            if (pump.joinable()) pump.join();
            if (trainer.joinable()) trainer.join();
        }
    } threads{*cs, mu, cv, pump_released};

    cs->step(1);  // the first checkpoint publishes "running"
    threads.pump = std::thread([&] {
        wire::Control pause;
        pause.request_id = 1;
        pause.op = CALIPER_NET_OP_PAUSE;
        cs->on_control(1, pause);
        std::lock_guard<std::mutex> lk(mu);
        pump_returned = true;
        cv.notify_all();
    });
    {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return pump_holds_pausing || pump_returned; });
        REQUIRE(pump_holds_pausing);
    }
    threads.trainer = std::thread([&] {
        cs->step(2);  // sets "paused", publishes it and waits while paused
        std::lock_guard<std::mutex> lk(mu);
        trainer_returned = true;
        cv.notify_all();
    });
    {
        std::unique_lock<std::mutex> lk(mu);
        const auto has_paused = [&] {
            for (const auto& st : delivered)
                if (st == CALIPER_NET_RUN_PAUSED) return true;
            return false;
        };
        cv.wait(lk, [&] { return has_paused() || trainer_returned; });
        REQUIRE(has_paused());
        REQUIRE(pump_released);
    }
    threads.pump.join();

    // The run is paused and nothing publishes again until it resumes. Thus once "paused" has reached the transport,
    // every later frame must also say "paused", and the newest frame, the one a viewer keeps, says "paused".
    std::lock_guard<std::mutex> lk(mu);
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

TEST_CASE("run controls: earlier data precedes pause and resume or route loss cancels the wait") {
    enum class Release { Data, Resume, Route };
    Release release = Release::Data;
    SUBCASE("Earlier data leaves") {}
    SUBCASE("Resume cancels the pending pause") { release = Release::Resume; }
    SUBCASE("The last route disappears") { release = Release::Route; }

    std::mutex mu;
    std::condition_variable cv;
    bool captured = false;
    bool data_pending = true, route = true, observed = false, paused = false, returned = false;
    auto cs = std::make_shared<ControlsState>();
    ControlsTransportHooks hooks;
    hooks.has_transport = [&] { std::lock_guard<std::mutex> lock(mu); return route; };
    hooks.controllers_count = [] { return 0; };  // A route holds the pause through controller absence.
    hooks.data_wait_begin = [&] { std::lock_guard<std::mutex> lock(mu); captured = true; };
    hooks.data_pending = [&] {
        std::lock_guard<std::mutex> lock(mu);
        observed = true;
        cv.notify_all();
        return data_pending;
    };
    hooks.broadcast = [&](const wire::Message& message, const std::string&) {
        if (run_state(message) == CALIPER_NET_RUN_PAUSED) {
            std::lock_guard<std::mutex> lock(mu);
            paused = true;
            cv.notify_all();
        }
    };
    cs->set_hooks(std::move(hooks));
    cs->step(1);
    REQUIRE(cs->pause());
    struct Trainer {
        std::shared_ptr<ControlsState> state;
        std::thread thread;
        ~Trainer() { state->notify_shutdown(); if (thread.joinable()) thread.join(); }
    } trainer{cs, std::thread([&] {
        cs->step(2);
        std::lock_guard<std::mutex> lock(mu);
        returned = true;
        cv.notify_all();
    })};
    {
        std::unique_lock<std::mutex> lock(mu);
        cv.wait(lock, [&] { return observed || returned; });
        REQUIRE(observed);
        CHECK(captured);
        CHECK_FALSE(paused);
        CHECK_FALSE(returned);
    }
    cs->deliver_controls_snapshot([&](const wire::Controls& snapshot) {
        CHECK(run_state(snapshot) == CALIPER_NET_RUN_PAUSING);
    });
    if (release == Release::Resume) {
        cs->resume();
    } else {
        {
            std::lock_guard<std::mutex> lock(mu);
            if (release == Release::Data) data_pending = false;
            else route = false;
        }
        cs->notify_transport_change();
        if (release == Release::Data) {
            std::unique_lock<std::mutex> lock(mu);
            cv.wait(lock, [&] { return paused || returned; });
            CHECK(paused);
            CHECK_FALSE(returned);
            lock.unlock();
            cs->resume();
        }
    }
    std::unique_lock<std::mutex> lock(mu);
    cv.wait(lock, [&] { return returned; });
    CHECK(paused == (release == Release::Data));
}

TEST_CASE("selection: a frame built before a newer selection never reaches the transport after it") {
    // The transport keeps the newest SELECTION frame that it receives for a space. A viewer selects item 1: the pump
    // thread sets it, builds its frame and waits for the script's details callback before the hand-off. The pump is
    // held in that wait while the script selects item 2 and publishes it. When the pump could then hand item 1 off,
    // the viewer kept item 1 while the script's selection was item 2. The library ends the wait when the callback
    // returns or after CALIPER_NET_DETAILS_TIMEOUT_MS. The test holds the pump in the wait, thus a slow host cannot
    // end the hold, and it then gives the wait each of the two results.
    bool callback_returned = true;
    SUBCASE("The details callback returns") {}
    SUBCASE("The details wait reaches its limit") { callback_returned = false; }

    struct Hold {
        std::mutex mu;
        std::condition_variable cv;
        int waits = 0;
        bool held = false;
        bool released = false;
        bool pump_returned = false;
    };
    auto hold = std::make_shared<Hold>();
    std::mutex mu;
    std::vector<std::string> delivered;

    auto cs = std::make_shared<ControlsState>();
    cs->set_hooks(selection_hooks([&](const std::string& items) {
        std::lock_guard<std::mutex> lk(mu);
        delivered.push_back(items);
    }));
    caliper::ItemSpaceOptions opts;
    opts.details_json = [](const std::vector<int64_t>&) { return std::string(); };
    auto space = cs->register_items("cells", opts);

    // Releases the held wait, joins the pump thread and removes the wait also when an assertion ends the test early.
    struct Pump {
        std::shared_ptr<Hold> hold;
        std::thread thread;
        void release() {
            std::lock_guard<std::mutex> lk(hold->mu);
            hold->released = true;
            hold->cv.notify_all();
        }
        ~Pump() {
            release();
            if (thread.joinable()) thread.join();
            details_wait = nullptr;
        }
    } pump{hold};

    // The first wait is the pump's wait for item 1. The script's wait for item 2 follows it.
    details_wait = [hold, callback_returned](std::future<caliper::detail::SelectionDetailsOutcome>& outcome) {
        {
            std::unique_lock<std::mutex> lk(hold->mu);
            if (hold->waits++ == 0) {
                hold->held = true;
                hold->cv.notify_all();
                hold->cv.wait(lk, [&] { return hold->released; });
                if (!callback_returned) return false;
            }
        }
        outcome.wait();
        return true;
    };

    pump.thread = std::thread([&] {
        wire::Event ev;
        ev.type = CALIPER_NET_EVENT_SELECT;
        ev.view = "grid";
        ev.detail = caliper_net::Json::object();
        ev.detail.set("space", "cells");
        caliper_net::Json items = caliper_net::Json::array();
        items.push(uint64_t{1});
        ev.detail.set("items", std::move(items));
        cs->on_select_event(ev);
        std::lock_guard<std::mutex> lk(hold->mu);
        hold->pump_returned = true;
        hold->cv.notify_all();
    });
    {
        // A pump that returns without the details wait fails the test and does not hold it.
        std::unique_lock<std::mutex> lk(hold->mu);
        hold->cv.wait(lk, [&] { return hold->held || hold->pump_returned; });
        REQUIRE(hold->held);
    }
    cs->script_select(*space, {2});  // the newer selection, set and handed off while the pump is held
    {
        // The pump still holds its frame of item 1 between the build and the hand-off.
        std::lock_guard<std::mutex> lk(mu);
        REQUIRE(delivered == std::vector<std::string>{"2"});
    }
    pump.release();
    pump.thread.join();

    // Item 2 is the newest selection. Once it has reached the transport, no frame with an older selection may
    // follow it, and the newest frame, the one a viewer keeps, holds item 2.
    CHECK(cs->read_selection(*space) == std::vector<int64_t>{2});
    std::lock_guard<std::mutex> lk(mu);
    check_newest_last(delivered);
}

TEST_CASE("selection: a snapshot for a newly attached viewer never reaches it after a newer selection") {
    // The sender marks a link attached before the pump thread hands the link its snapshot, thus a broadcast can
    // reach a new viewer first. The pump is held in the hand-off of a snapshot that shows item 1 while the script
    // selects item 2. When a snapshot built before that selection could reach the viewer after its broadcast, the
    // viewer kept item 1. With the fix the script's hand-off waits for the snapshot, thus the test releases the pump
    // once the script has set item 2 and built its frame. Without the fix the order depends on which thread runs
    // first after the release, thus the test fails without the fix in part of its runs, not in all of them.
    struct Script {  // shared with the details thread, which ControlsState detaches
        std::mutex mu;
        std::condition_variable cv;
        bool built = false;
    };
    auto script = std::make_shared<Script>();
    std::mutex mu;
    std::condition_variable cv;
    std::vector<std::string> viewer;  // the frames that reach the new viewer, in order
    bool pump_holds = false;
    bool released = false;

    auto cs = std::make_shared<ControlsState>();
    cs->set_hooks(selection_hooks([&](const std::string& items) {
        std::lock_guard<std::mutex> lk(mu);
        viewer.push_back(items);
    }));
    caliper::ItemSpaceOptions opts;
    opts.details_json = [script](const std::vector<int64_t>& ids) {
        if (ids == std::vector<int64_t>{2}) {  // item 2 is set and its frame is built, before its hand-off
            std::lock_guard<std::mutex> lk(script->mu);
            script->built = true;
            script->cv.notify_all();
        }
        return std::string();
    };
    auto space = cs->register_items("cells", opts);
    cs->script_select(*space, {1});
    {
        std::lock_guard<std::mutex> lk(mu);
        viewer.clear();  // the viewer attaches now, and the earlier frames did not reach it
    }

    // Releases the pump and joins both threads also when an assertion ends the test early.
    struct Threads {
        std::mutex& mu;
        std::condition_variable& cv;
        bool& released;
        std::thread pump, scripter;
        void release() {
            std::lock_guard<std::mutex> lk(mu);
            released = true;
            cv.notify_all();
        }
        ~Threads() {
            release();
            if (pump.joinable()) pump.join();
            if (scripter.joinable()) scripter.join();
        }
    } threads{mu, cv, released};

    threads.pump = std::thread([&] {
        cs->deliver_selection_snapshot([&](const wire::Selection& s) {
            std::unique_lock<std::mutex> lk(mu);
            pump_holds = true;
            cv.notify_all();
            cv.wait(lk, [&] { return released; });
            viewer.push_back(selected_items(s));
        });
    });
    {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return pump_holds; });
    }
    threads.scripter = std::thread([&] { cs->script_select(*space, {2}); });
    {
        std::unique_lock<std::mutex> lk(script->mu);
        script->cv.wait(lk, [&] { return script->built; });
    }
    threads.release();
    threads.pump.join();
    threads.scripter.join();

    CHECK(cs->read_selection(*space) == std::vector<int64_t>{2});
    std::lock_guard<std::mutex> lk(mu);
    check_newest_last(viewer);
}
