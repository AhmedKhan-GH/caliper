// Tests of the builder session in the app (src/host/builder/app_session.h).
//
// The unit cases drive AppSession with a fake frame loop: a thread that calls
// frame() about every two milliseconds, as the app's frame loop does between
// two frames, hands over a "read-back" after a frame when a capture was asked
// for, and closes the session on its own thread at the end. Commands come from
// the test's thread through the session's queue, as Caliper API's will. A
// JobSystem of the test's own stands in for the host's.
//
// The process case runs the real app hidden on a workspace of its own and
// drives the session through the command script (CALIPER_COMMAND_SCRIPT).
// It checks the final launch state through Caliper API, stops the app with
// SIGTERM, and reads what the app left in the workspace.
#include <doctest/doctest.h>

#include "../src/caliper_versions.gen.h"

#include "api/command_gateway.h"
#include "app/stream_attach.h"
#include "builder/app_session.h"
#include "builder/panel_renderer.h"
#include "builder/blueprint_page.h"
#include "live/live_attach.h"
#include "live/live_programs.h"
#include "job_system.h"
#include "test_temp.h"
#include "probe_metadata.h"
#include "intervention_metadata.h"
#ifndef _WIN32
#include "test_proc.h"
#endif

#include <caliper_builder/commands/approval.h>
#include <caliper_builder/commands/journal.h>
#include <caliper_builder/commands/command_table.h>
#include <caliper_builder/commands/schema.h>
#include <caliper_builder/mcp/loopback_http.h>
#include <caliper_builder/operators/operators.h>
#include <caliper_builder/programs/pieces.h>
#include <caliper_builder/session/session.h>
#include <caliper_builder/blueprint/format.h>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include "test_wait.h"

namespace fs = std::filesystem;
namespace cb = caliper_builder;
using caliper_host::AppSession;
using caliper_host::LaunchOutcome;
using nlohmann::json;
using namespace std::chrono_literals;

namespace {

// Activity displays a leading home directory as "~". Diagnostic logs retain the full path.
std::string activity_path(const std::string& path) {
#ifdef _WIN32
    const char* home = std::getenv("USERPROFILE");
#else
    const char* home = std::getenv("HOME");
#endif
    if (!home || !*home) return path;
    std::string prefix(home);
    while (prefix.size() > 1 && (prefix.back() == '/' || prefix.back() == '\\')) prefix.pop_back();
    if (path == prefix) return "~";
    if (path.size() <= prefix.size() || path.compare(0, prefix.size(), prefix) != 0) return path;
    const char separator = path[prefix.size()];
    return separator == '/' || separator == '\\' ? "~" + path.substr(prefix.size()) : path;
}

// A folder of this run's own (test_temp.h), removed when the case ends.
struct TempDir {
    fs::path path;
    explicit TempDir(const std::string& name) : path(caliper_test::unique_temp_path("caliper-session-" + name)) {
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    std::string str(const std::string& sub) const { return (path / sub).string(); }
};

std::string read_text(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

void write_text(const std::string& path, const std::string& text) {
    fs::create_directories(fs::path(path).parent_path());
    std::ofstream out(path, std::ios::binary);
    out << text;
}

std::string b64(const std::string& in) {
    static const char* k = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    unsigned val = 0;
    int bits = -6;
    for (unsigned char c : in) {
        val = (val << 8) + c;
        bits += 8;
        while (bits >= 0) {
            out.push_back(k[(val >> bits) & 0x3F]);
            bits -= 6;
        }
    }
    if (bits > -6) out.push_back(k[((val << 8) >> (bits + 8)) & 0x3F]);
    while (out.size() % 4) out.push_back('=');
    return out;
}

std::string unb64(const std::string& in) {
    std::string out;
    unsigned val = 0;
    int bits = -8;
    for (unsigned char c : in) {
        int d;
        if (c >= 'A' && c <= 'Z') d = c - 'A';
        else if (c >= 'a' && c <= 'z') d = c - 'a' + 26;
        else if (c >= '0' && c <= '9') d = c - '0' + 52;
        else if (c == '+') d = 62;
        else if (c == '/') d = 63;
        else break;
        val = (val << 6) + d;
        bits += 6;
        if (bits >= 0) {
            out.push_back(char((val >> bits) & 0xFF));
            bits -= 8;
        }
    }
    return out;
}

cb::CommandInvocation inv(const std::string& name, json args = json::object(),
                          cb::CommandOrigin origin = cb::CommandOrigin::ui) {
    cb::CommandInvocation i;
    i.name = name;
    i.args = std::move(args);
    i.origin = origin;
    return i;
}

cb::CommandDescriptor toy(const std::string& name, bool frame_thread) {
    cb::CommandDescriptor d;
    d.name = name;
    d.brief = "Runs a test command.";
    d.summary = "A test command.";
    d.args = json::parse(R"({"type": "object", "properties": {"n": {"type": "integer"}}})");
    d.result = json::parse(R"({"type": "object"})");
    d.frame_thread = frame_thread;
    return d;
}

// The app's frame loop, faked: frame() between two "frames" on a thread of its
// own, and the read-back of a capture after the frame that follows its request.
struct FrameLoop {
    caliper_host::JobSystem jobs;
    AppSession session;
    std::thread thread;
    std::thread::id frame_id;
    std::atomic<bool> stop{false};
    std::atomic<bool> started{false};
    std::atomic<uint64_t> frames{0};
    std::atomic<bool> capture_armed{false};
    std::atomic<int> capture_requests{0};
    std::mutex m;
    std::vector<std::array<std::string, 3>> activity;
    std::ostringstream err;   // read only after finish()

    void run(AppSession::Options o, AppSession::Hooks h = {}) {
        h.err = &err;
        h.log = [this](const std::string& e, const std::string& ob, const std::string& d) {
            std::lock_guard<std::mutex> lock(m);
            activity.push_back({e, ob, d});
        };
        h.run_job = [this](const std::string& label, std::function<void()> fn) {
            return jobs.submit(label, std::move(fn)).refusal;
        };
        if (!h.request_capture)
            h.request_capture = [this] {
                capture_armed = true;
                ++capture_requests;
            };
        if (!h.encode_png)
            h.encode_png = [](const uint8_t*, uint32_t w, uint32_t hh, std::string* png) {
                *png = "PNG:" + std::to_string(w) + "x" + std::to_string(hh);
                return true;
            };
        thread = std::thread([this, o, h]() mutable {
            frame_id = std::this_thread::get_id();
            session.start(o, h);
            started = true;
            while (!stop) {
                session.frame();
                if (capture_armed.exchange(false)) session.capture_ready(4, 2, std::vector<uint8_t>(32, 7));
                ++frames;
                std::this_thread::sleep_for(2ms);
            }
            session.close();   // on the frame thread, as the app does
        });
        while (!started) std::this_thread::sleep_for(1ms);
    }

    // Waits until the open ends: the session is adopted, the open failed, or it was closed.
    // wait_open asks for the open first, so the state has left idle before the loop reads it.
    cb::Session* open_wait() {
        cb::Session* s = session.wait_open(std::chrono::milliseconds(1));
        while (!s && session.open_error().empty() && session.opening())
            s = session.wait_open(std::chrono::milliseconds(1));
        // The open can end between wait_open and the reads of the state. The last
        // call reads the end state without a wait.
        return s ? s : session.wait_open(std::chrono::milliseconds(0));
    }

    cb::Session& open() {
        cb::Session* s = open_wait();
        REQUIRE_MESSAGE(s != nullptr, session.open_error());
        return *s;
    }

    void finish() {
        stop = true;
        if (thread.joinable()) thread.join();
    }

    std::vector<std::array<std::string, 3>> lines() {
        std::lock_guard<std::mutex> lock(m);
        return activity;
    }

    ~FrameLoop() { finish(); }
};

AppSession::Options options(const std::string& workspace, bool chosen = true) {
    AppSession::Options o;
    o.workspace = workspace;
    o.chosen = chosen;
    o.from = chosen ? "--workspace" : "default";
    return o;
}

cb::CommandResult call(cb::Session& s, cb::CommandInvocation i) {
    auto f = s.queue().submit(std::move(i));
    f.wait();
    return f.get();
}

}  // namespace

// ---- the program host: the programs of operators and params (live/live_programs.h)

namespace {

// A ProgramLink that records each PROGRAM and hands back the answers a case queues.
struct RecordingProgramLink final : caliper_live::ProgramLink {
    std::vector<caliper_net::wire::Program> sent;
    std::vector<caliper_live::ProgramAnswer> answers;
    uint32_t next = 1;
    bool ready() override { return true; }
    uint64_t epoch() override { return 1; }
    uint32_t send(caliper_net::wire::Program m) override {
        m.request_id = next++;
        sent.push_back(std::move(m));
        return sent.back().request_id;
    }
    std::vector<caliper_live::ProgramAnswer> take() override {
        std::vector<caliper_live::ProgramAnswer> out;
        out.swap(answers);
        return out;
    }
    std::vector<caliper_net::wire::Program> of(const std::string& op, const std::string& id) const {
        std::vector<caliper_net::wire::Program> out;
        for (const auto& m : sent)
            if (m.op == op && m.id == id) out.push_back(m);
        return out;
    }
};

const char* kProgramBlueprint = R"(caliper_blueprint = 4
[[source]]
id = "w"
catalog = "live:blocks.0.attn.proj.weight"
transform = [{ op = "surface", max_cells = 64 }]
[[program]]
id = "rows"
wgsl = """
struct Params { level: f32, count: u32 }
@group(0) @binding(0) var<storage, read> w: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;
@compute @workgroup_size(16)
fn run(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x < params.count) { out[id.x] = w[id.x] * params.level; }
}
"""
inputs = [{ var = "w", source = "live:layers.0.weight" }]
output = { kind = "tensor", shape = [16] }
params = { level = { control = "gain", default = 0.5 }, count = 16 }
)";

double number_of(const caliper_net::Json& o, const char* key) {
    const caliper_net::Json* j = o.is_object() ? o.find(key) : nullptr;
    return j && j->is_number() ? j->as_double() : -1.0;
}

}  // namespace

TEST_CASE("app session: the program host sends an operator's program once the catalog gives its shape, and params as op params") {
    const cb::blueprint::ParseResult parsed = cb::blueprint::parse_toml(kProgramBlueprint);
    REQUIRE(parsed.ok());
    caliper_live::AppProgramHost host;
    RecordingProgramLink link;
    host.reconcile(parsed.blueprint);
    host.pump(link, static_cast<cb::EventSink*>(nullptr));

    // The program goes out with its params at their defaults; the operator waits for a shape.
    auto sets = link.of(CALIPER_NET_PROGRAM_SET, "rows");
    REQUIRE(sets.size() == 1);
    const caliper_net::Json* params = sets[0].declaration.find("params");
    REQUIRE(params);
    CHECK(number_of(*params, "level") == 0.5);
    CHECK(number_of(*params, "count") == 16);
    CHECK(link.of(CALIPER_NET_PROGRAM_SET, "operator.w.0").empty());
    std::vector<cb::ProgramStatus> st = host.status();
    REQUIRE(st.size() == 1);
    CHECK(st[0].kind == "tensor");

    // A control moves, and the catalog gives (12, 40): op params for the program, a set for the operator.
    const cb::blueprint::SourceResolver resolver = [](const std::string& id) -> std::optional<cb::blueprint::ResolvedSource> {
        if (id != "live:blocks.0.attn.proj.weight") return std::nullopt;
        cb::blueprint::ResolvedSource r;
        r.kind = "live";
        r.dtype = "f32";
        r.shape = std::vector<std::int64_t>{12, 40};
        return r;
    };
    double gain = 0.75;
    const caliper_live::AppProgramHost::Evaluate evaluate = [&](const cb::blueprint::Reference& r) {
        return r.target == "gain" ? nlohmann::json(gain) : r.fallback;
    };
    CHECK(host.refresh(evaluate, &resolver));
    host.pump(link, static_cast<cb::EventSink*>(nullptr));
    CHECK(link.of(CALIPER_NET_PROGRAM_SET, "rows").size() == 1);   // no new set, no new hash
    auto ops = link.of(CALIPER_NET_PROGRAM_PARAMS, "rows");
    REQUIRE(ops.size() == 1);
    CHECK(number_of(ops[0].params, "level") == 0.75);
    auto op_sets = link.of(CALIPER_NET_PROGRAM_SET, "operator.w.0");
    REQUIRE(op_sets.size() == 1);
    const caliper_net::Json& d = op_sets[0].declaration;
    REQUIRE(d.find("builtin"));
    CHECK(d.find("builtin")->as_string() == "surface@1");
    const caliper_net::Json* shape = d.find("output")->find("shape");
    REQUIRE(shape);
    REQUIRE(shape->size() == 2);
    CHECK(shape->at(0).as_double() == 4);   // 12 by 40 in at most 64 cells pools with f = 3
    CHECK(shape->at(1).as_double() == 14);
    CHECK(op_sets[0].sha256.value_or("") == cb::operators::builtin_sha256("surface"));
    CHECK(number_of(*d.find("params"), "factor") == 3);

    // The same value again sends nothing; the script reports the operator running.
    CHECK_FALSE(host.refresh(evaluate, &resolver));
    caliper_live::ProgramAnswer a;
    a.programs = caliper_net::Json::array();
    caliper_net::Json item = caliper_net::Json::object();
    item.set("id", "operator.w.0");
    item.set("kind", "operator");
    item.set("state", "running");
    item.set("sha256", cb::operators::builtin_sha256("surface"));
    a.programs.push(std::move(item));
    link.answers.push_back(std::move(a));
    host.pump(link, static_cast<cb::EventSink*>(nullptr));
    st = host.status();
    REQUIRE(st.size() == 2);
    CHECK(st[1].id == "operator.w.0");
    CHECK(st[1].kind == "operator");
    CHECK(st[1].host == "script");
    CHECK(st[1].state == "running");

    // A new shape sends the operator again.
    const cb::blueprint::SourceResolver wider = [](const std::string&) -> std::optional<cb::blueprint::ResolvedSource> {
        cb::blueprint::ResolvedSource r;
        r.shape = std::vector<std::int64_t>{12, 50};
        return r;
    };
    CHECK(host.refresh(evaluate, &wider));
    host.pump(link, static_cast<cb::EventSink*>(nullptr));
    CHECK(link.of(CALIPER_NET_PROGRAM_SET, "operator.w.0").size() == 2);
}

TEST_CASE("app session: commands from another thread run on the frame thread, in order, a few per frame") {
    TempDir t("order");
    FrameLoop loop;
    AppSession::Options o = options(t.str("ws"));
    o.budget_ms = 4.0;
    loop.run(o);
    cb::Session& s = loop.open();

    std::mutex m;
    std::vector<std::pair<int, uint64_t>> runs;   // (n, the frame it ran in)
    std::vector<std::thread::id> threads;
    REQUIRE(s.registry().add(toy("toy.slow", true), [&](const cb::CommandContext& ctx) {
                             std::this_thread::sleep_for(3ms);
                             std::lock_guard<std::mutex> lock(m);
                             runs.emplace_back(ctx.invocation.args.value("n", -1), loop.frames.load());
                             threads.push_back(std::this_thread::get_id());
                             return cb::CommandOutput::ok({});
                         }).ok());
    std::vector<std::future<cb::CommandResult>> futures;
    for (int n = 0; n < 20; ++n) futures.push_back(s.queue().submit(inv("toy.slow", {{"n", n}})));
    for (auto& f : futures) {
        f.wait();
        CHECK(f.get().ok);
    }
    loop.finish();
    REQUIRE(runs.size() == 20);
    std::map<uint64_t, int> per_frame;
    for (size_t i = 0; i < runs.size(); ++i) {
        CHECK(runs[i].first == (int)i);   // in submission order
        CHECK(threads[i] == loop.frame_id);
        ++per_frame[runs[i].second];
    }
    // 3 ms each against a budget of 4 ms: at most two per frame, so the queue
    // took at least half as many frames as commands and never held one for long.
    for (const auto& f : per_frame) CHECK(f.second <= 2);
    CHECK(per_frame.size() >= runs.size() / 2);
}

TEST_CASE("app session: deferred managed streams preserve blueprint navigation") {
    using caliper_host::StreamAttachIntent;
    using caliper_host::StreamAttachRequest;

    std::optional<StreamAttachRequest> pending = StreamAttachRequest{"managed stream", StreamAttachIntent::Managed};
    auto request = std::move(*pending);
    pending.reset();
    CHECK(request.link == "managed stream");
    CHECK_FALSE(request.keeps_page(false, false));
    CHECK(request.keeps_page(false, true));
    CHECK(request.keeps_page(true, false));

    pending = StreamAttachRequest{"explicit stream"};
    request = std::move(*pending);
    CHECK(request.link == "explicit stream");
    CHECK_FALSE(request.keeps_page(true, false));
    CHECK_FALSE(request.keeps_page(false, true));

    // The demo workspace can finish its switch before the save prompt opens the tab.
    const StreamAttachRequest demo{"external stream", StreamAttachIntent::Demo};
    CHECK(demo.keeps_page(false, false));
    CHECK(demo.keeps_page(false, true));
    CHECK(demo.keeps_page(true, false));
}

TEST_CASE("app session: a long loader runs on the job system and never holds a frame") {
    TempDir t("worker");
    FrameLoop loop;
    loop.run(options(t.str("ws")));
    cb::Session& s = loop.open();

    std::atomic<bool> loader_running{false};
    std::thread::id loader_thread, mark_thread;
    std::atomic<bool> mark_ran_during_loader{false};
    std::atomic<bool> release{false};   // the test thread has read the worker state
    std::atomic<uint64_t> frames_at_start{0};
    REQUIRE(s.registry().bind("loader.run", [&](const cb::CommandContext& ctx) {
                             loader_running = true;
                             loader_thread = std::this_thread::get_id();
                             // On the frame thread this would never end, so it fails at once.
                             if (loader_thread == loop.frame_id) {
                                 loader_running = false;
                                 return cb::CommandOutput::fail(cb::Error("test.loader_on_frame_thread", "the loader ran on the frame thread"));
                             }
                             // The loader holds until two frames passed while it runs and the
                             // test read the worker state. A frame thread that waited for the
                             // loader would stop the test here.
                             frames_at_start = loop.frames.load();
                             while (loop.frames < frames_at_start + 2 || !release) std::this_thread::sleep_for(1ms);
                             loader_running = false;
                             return cb::CommandOutput::ok({{"id", ctx.invocation.args.at("id")}, {"outputs", json::array()},
                                                           {"elapsed_ms", 600}});
                         }).ok());
    REQUIRE(s.registry().add(toy("toy.mark", true), [&](const cb::CommandContext&) {
                             mark_thread = std::this_thread::get_id();
                             if (loader_running) mark_ran_during_loader = true;
                             return cb::CommandOutput::ok({});
                         }).ok());

    auto ran = s.queue().submit(inv("loader.run", {{"id", "slow"}}));
    auto mark = s.queue().submit(inv("toy.mark"));
    // The worker starts at the next frame; while it runs, frames keep coming.
    while (!loader_running) {
        REQUIRE_MESSAGE(ran.wait_for(0s) != std::future_status::ready, "the loader command ended without a start");
        std::this_thread::sleep_for(1ms);
    }
    CHECK(loop.session.worker_busy());
    bool labelled = false;
    for (const auto& v : loop.jobs.views()) labelled = labelled || (v.running && v.label == "loader.run slow");
    CHECK(labelled);
    release = true;
    ran.wait();
    const cb::CommandResult r = ran.get();
    CHECK(r.ok);
    const uint64_t frames_during = loop.frames.load() - frames_at_start;
    mark.wait();
    CHECK(mark.get().ok);
    loop.finish();

    CHECK(loader_thread != loop.frame_id);
    CHECK(mark_thread == loop.frame_id);
    CHECK_FALSE(mark_ran_during_loader);   // the later command waited, in order
    // The loader ends only after two frames. A frame thread that waited for the
    // loader would thus stop this test before it gets here.
    CHECK(frames_during >= 2);
}

TEST_CASE("app session: critical pressure refuses a workspace open and lets the session close") {
    TempDir t("refused-workspace");
    const std::string workspace = t.str("ws");
    FrameLoop loop;
    loop.jobs.on_memory_pressure(caliper_host::MemoryPressureLevel::kCritical);
    loop.run(options(workspace));

    CHECK(loop.open_wait() == nullptr);
    CHECK_FALSE(loop.session.opening());
    CHECK(loop.session.open_error().find("critical system memory pressure") != std::string::npos);
    CHECK_FALSE(fs::exists(workspace));
    loop.finish();

    FrameLoop next;
    next.run(options(workspace));
    CHECK(call(next.open(), inv("blueprint.new", {{"title", "Recovered"}})).ok);
    next.finish();
}

TEST_CASE("app session: critical pressure refuses queue workers and leaves the session usable") {
    TempDir t("refused-worker");
    const std::string workspace = t.str("ws");
    FrameLoop loop;
    loop.run(options(workspace));
    cb::Session& s = loop.open();
    REQUIRE(call(s, inv("blueprint.new", {{"title", "Draft"}})).ok);
    loop.jobs.on_memory_pressure(caliper_host::MemoryPressureLevel::kCritical);

    auto save_call = inv("instrument.save", {{"id", "unsaved"}});
    save_call.id = "save-under-pressure";
    auto save = s.queue().submit(std::move(save_call));
    auto list = s.queue().submit(inv("piece.list"));
    auto read = s.queue().submit(inv("blueprint.get"));
    save.wait();
    const auto refused_save = save.get();
    CHECK(refused_save.id == "save-under-pressure");
    CHECK(refused_save.error.code == "command.failed");
    CHECK(refused_save.error.message.find("critical system memory pressure") != std::string::npos);
    list.wait();
    CHECK(list.get().error.code == "command.failed");
    read.wait();
    CHECK(read.get().ok);
    CHECK_FALSE(loop.session.worker_busy());
    CHECK_FALSE(fs::exists(fs::path(workspace) / "instruments" / "unsaved"));

    loop.jobs.on_memory_pressure(caliper_host::MemoryPressureLevel::kNormal);
    CHECK(call(s, inv("piece.list")).ok);
    loop.finish();

    const auto jobs = loop.jobs.views();
    CHECK(std::count_if(jobs.begin(), jobs.end(), [](const auto& job) {
        return job.failed && !job.running &&
               (job.label == "piece.list" || job.label == "instrument.save unsaved");
    }) == 2);
    CHECK(cb::Session::open(workspace).session != nullptr);
}

TEST_CASE("app session: a refused worker settles the approval and the original save call") {
    TempDir t("refused-approval");
    FrameLoop loop;
    loop.run(options(t.str("ws")));
    cb::Session& s = loop.open();
    REQUIRE(call(s, inv("blueprint.new", {{"title", "Draft"}})).ok);
    REQUIRE(call(s, inv("instrument.save", {{"id", "draft"}})).ok);

    auto save_call = inv("instrument.save", {{"id", "draft"}, {"overwrite", true}}, cb::CommandOrigin::mcp);
    save_call.id = "approved-save-under-pressure";
    auto save = s.queue().submit(std::move(save_call));
    std::string approval;
    while (approval.empty()) {
        // An answered save means no approval card can come.
        REQUIRE_MESSAGE(save.wait_for(0s) != std::future_status::ready, "the save ended without an approval card");
        for (const auto& pending : s.registry().pending_approvals()) approval = pending.approval;
        std::this_thread::sleep_for(2ms);
    }
    REQUIRE_FALSE(approval.empty());
    loop.jobs.on_memory_pressure(caliper_host::MemoryPressureLevel::kCritical);
    auto decide = s.queue().approve(approval);
    decide.wait();
    save.wait();
    const auto decision = decide.get();
    CHECK(decision.id == "approved-save-under-pressure");
    CHECK(decision.error.code == "command.failed");
    CHECK(save.get().error.code == decision.error.code);
    CHECK(s.registry().pending_approvals().empty());
    const auto saved = s.queue().approval_outcome(approval);
    REQUIRE(saved);
    CHECK(saved->error.code == decision.error.code);
    CHECK(call(s, inv("blueprint.get")).ok);
    CHECK_FALSE(loop.session.worker_busy());
    loop.finish();
}

TEST_CASE("app session: shutdown answers waiting commands and closes the journal and the database") {
    TempDir t("shutdown");
    const std::string ws = t.str("ws");
    std::future<cb::CommandResult> slow, b, c;
    std::shared_future<cb::CommandResult> a;
    std::string err;
    {
        FrameLoop loop;
        loop.run(options(ws));
        cb::Session& s = loop.open();
        CHECK(call(s, inv("blueprint.new", {{"title", "Kept"}})).ok);
        std::atomic<bool> running{false};
        std::atomic<bool> a_queued{false};
        REQUIRE(s.registry().bind("loader.run", [&](const cb::CommandContext&) {
                                 running = true;
                                 // The shutdown answers a before it waits for this loader.
                                 while (!a_queued) std::this_thread::sleep_for(1ms);
                                 a.wait();
                                 return cb::CommandOutput::ok({{"id", "x"}, {"outputs", json::array()}, {"elapsed_ms", 400}});
                             }).ok());
        slow = s.queue().submit(inv("loader.run", {{"id", "x"}}));
        a = s.queue().submit(inv("blueprint.get")).share();
        a_queued = true;
        b = s.queue().submit(inv("panel.create", {{"id", "late"}, {"primitive", "text"}, {"options", {{"text", "t"}}}}));
        c = s.queue().submit(inv("history.undo"));
        while (!running) {
            REQUIRE_MESSAGE(slow.wait_for(0s) != std::future_status::ready, "the loader ended without a start");
            std::this_thread::sleep_for(1ms);
        }
        loop.finish();   // closes the session on the frame thread while the loader runs
        err = loop.err.str();
    }
    // The running command finished; the waiting ones were answered.
    REQUIRE(slow.wait_for(0s) == std::future_status::ready);
    CHECK(slow.get().ok);
    CHECK(a.get().error.code == "command.shutdown");
    CHECK(b.get().error.code == "command.shutdown");
    CHECK(c.get().error.code == "command.shutdown");
    CHECK(err.find("[session] workspace " + ws) != std::string::npos);
    CHECK(err.find("closed") != std::string::npos);

    // The journal holds what ran, and the database is closed: the workspace
    // opens again in this process.
    const auto read = cb::read_journal(ws + "/journal/commands.jsonl");
    REQUIRE(read.error.ok());
    std::vector<std::string> names;
    for (const auto& e : read.events) names.push_back(e.name);
    CHECK(names == std::vector<std::string>{"blueprint.new", "loader.run"});
    auto again = cb::Session::open(ws);
    REQUIRE_MESSAGE(again.session != nullptr, again.error.message);
    const cb::BlueprintReplay replay = cb::replay_blueprint_journal(ws);
    REQUIRE(replay.blueprint.has_value());
    CHECK(replay.blueprint->instrument.title == std::optional<std::string>("Kept"));
}

namespace {
struct FakeRenderer final : caliper_host::PanelRenderSeam {
    std::string panel;
    cb::CommandOutput render_panel(const cb::blueprint::Blueprint&, const cb::PanelData& data, int width, int height) override {
        panel = data.panel;
        return cb::CommandOutput::ok({{"png_base64", "AAAA"}, {"width", width}, {"height", height}});
    }
};
}  // namespace

TEST_CASE("app session: the host serves app.info, app.instruments, app.launch, capture.frame and panel.render") {
    TempDir t("host");
    FrameLoop loop;
    AppSession::Hooks h;
    h.info_json = [] {
        return std::string(R"({"abi_epoch":)" CALIPER_VERSION_ABI_EPOCH_STR
                           R"(,"host":"0.6.0","libtorch":null,"sdk":")" CALIPER_VERSION_SDK_VERSION
                           R"(","services":["caliper.log.v1"],"ui_stack":null,"version":")" CALIPER_VERSION_PRODUCT R"("})");
    };
    h.instruments_json = [] {
        return std::string(R"({"instruments":[{"status":"READY","id":"dev.example.one","version":"1.0.0",)"
                           R"("folder":"/x","reason":""}]})");
    };
    h.launch = [](const std::string& id, const caliper_api::CommandSource&) -> LaunchOutcome {
        if (id == "dev.example.one")
            return {200, R"({"id":"dev.example.one","version":"1.0.0","status":"ACTIVE","already_open":false})", ""};
        if (id == "dev.example.bad") return {409, "dev.example.bad cannot be launched (REFUSED): too new", "app.launch_refused"};
        return {404, "no instrument with the id " + id, "app.instrument_not_found"};
    };
    loop.run(options(t.str("ws")), h);
    cb::Session& s = loop.open();

    const cb::CommandResult info = call(s, inv("app.info"));
    REQUIRE(info.ok);
    CHECK(info.result["host"] == "0.6.0");
    CHECK(info.result["libtorch"].is_null());
    const cb::CommandResult instruments = call(s, inv("app.instruments"));
    REQUIRE(instruments.ok);
    CHECK(instruments.result["instruments"][0]["id"] == "dev.example.one");
    const cb::CommandResult launched = call(s, inv("app.launch", {{"id", "dev.example.one"}}));
    REQUIRE(launched.ok);
    CHECK(launched.result["status"] == "ACTIVE");
    const cb::CommandResult refused = call(s, inv("app.launch", {{"id", "dev.example.bad"}}));
    CHECK(refused.error.code == "app.launch_refused");
    CHECK(refused.error.message.find("too new") != std::string::npos);
    CHECK(refused.error.where == "args.id");
    CHECK(call(s, inv("app.launch", {{"id", "dev.example.none"}})).error.code == "app.instrument_not_found");

    // capture.frame waits for the read-back of the next frame.
    const cb::CommandResult frame = call(s, inv("capture.frame"));
    REQUIRE_MESSAGE(frame.ok, frame.error.message);
    CHECK(frame.result["png_base64"] == b64("PNG:4x2"));
    CHECK(frame.result["width"] == 4);
    CHECK(frame.result["height"] == 2);
    CHECK(loop.capture_requests == 1);

    // panel.render: command.not_available until the blueprint runtime gives a renderer.
    REQUIRE(call(s, inv("blueprint.new", {{"title", "Demo"}})).ok);
    REQUIRE(call(s, inv("panel.create", {{"id", "note"}, {"primitive", "text"}, {"options", {{"text", "a note"}}}})).ok);
    const cb::CommandResult none = call(s, inv("panel.render", {{"id", "note"}}));
    CHECK(none.error.code == "command.not_available");
    CHECK(none.error.message.find("blueprint runtime") != std::string::npos);
    CHECK(call(s, inv("panel.render", {{"id", "missing"}})).error.code == "panel.not_found");
    auto fake = std::make_shared<FakeRenderer>();
    loop.session.set_panel_renderer(fake);
    const cb::CommandResult drawn = call(s, inv("panel.render", {{"id", "note"}, {"width", 320}, {"height", 200}}));
    REQUIRE(drawn.ok);
    CHECK(drawn.result["width"] == 320);
    CHECK(fake->panel == "note");
    loop.session.set_panel_renderer(nullptr);
    CHECK(call(s, inv("panel.render", {{"id", "note"}})).error.code == "command.not_available");
}

TEST_CASE("app session: where the app cannot read its frame back, capture.frame says why at once") {
    TempDir t("nocapture");
    FrameLoop loop;
    AppSession::Hooks h;
    h.capture_unavailable = "the gl renderer cannot read the window's frame back";
    loop.run(options(t.str("ws")), h);
    cb::Session& s = loop.open();
    const cb::CommandResult r = call(s, inv("capture.frame"));
    CHECK(r.error.code == "capture.unavailable");
    CHECK(r.error.message == "the gl renderer cannot read the window's frame back");
    CHECK(loop.capture_requests == 0);
}

TEST_CASE("app session: one Activity line per journaled command, with its origin and its error") {
    TempDir t("activity");
    FrameLoop loop;
    loop.run(options(t.str("ws")));
    cb::Session& s = loop.open();
    const json note = {{"id", "note"}, {"primitive", "text"}, {"options", {{"text", "a note"}}}};
    REQUIRE(call(s, inv("blueprint.new", {{"title", "Demo"}})).ok);
    json dry = note;
    dry["dry_run"] = true;
    REQUIRE(call(s, inv("panel.create", dry, cb::CommandOrigin::mcp)).ok);   // a preview: no line
    // From api, whose blueprint edits are not reviewed, so the edit runs at once.
    REQUIRE(call(s, inv("panel.create", note, cb::CommandOrigin::api)).ok);
    CHECK(call(s, inv("panel.create", note, cb::CommandOrigin::agent)).error.code == "panel.exists");
    REQUIRE(call(s, inv("blueprint.get")).ok);   // a read: no line
    REQUIRE(call(s, inv("history.undo")).ok);
    // The lines reach the Activity pane at the frame after the command.
    while (loop.lines().size() < 5) std::this_thread::sleep_for(2ms);
    loop.finish();
    const auto lines = loop.lines();
    REQUIRE(lines.size() == 5);
    CHECK(lines[0] == std::array<std::string, 3>{"workspace", activity_path(t.str("ws")), "--workspace"});
    CHECK(lines[1] == std::array<std::string, 3>{"ui command", "blueprint.new", ""});
    CHECK(lines[2] == std::array<std::string, 3>{"api command", "panel.create", ""});
    CHECK(lines[3] == std::array<std::string, 3>{"agent command", "panel.create", "panel.exists"});
    CHECK(lines[4] == std::array<std::string, 3>{"ui command", "history.undo", ""});
    const std::string err = loop.err.str();
    CHECK(err.find("[session] command blueprint.new (ui)\n") != std::string::npos);
    CHECK(err.find("[session] command panel.create (agent): panel.exists\n") != std::string::npos);
}

// A command of the person's own that succeeded, from the "ui" origin, goes to
// log_own, which the start screen's status bar skips; its failure and the other
// origins go to log, so an error always shows. Without log_own every line goes
// to log (the test above).
TEST_CASE("app session: the journal line of a command from the ui origin goes to log_own, and its failure to log") {
    TempDir t("own");
    std::mutex m;
    std::vector<std::array<std::string, 3>> own;
    auto own_lines = [&] {
        std::lock_guard<std::mutex> lock(m);
        return own;
    };
    FrameLoop loop;
    AppSession::Hooks h;
    h.log_own = [&](const std::string& e, const std::string& ob, const std::string& d) {
        std::lock_guard<std::mutex> lock(m);
        own.push_back({e, ob, d});
    };
    loop.run(options(t.str("ws")), h);
    cb::Session& s = loop.open();
    const json note = {{"id", "note"}, {"primitive", "text"}, {"options", {{"text", "a note"}}}};
    REQUIRE(call(s, inv("blueprint.new", {{"title", "Demo"}})).ok);
    REQUIRE(call(s, inv("panel.create", note, cb::CommandOrigin::api)).ok);
    CHECK(call(s, inv("panel.create", note)).error.code == "panel.exists");   // the person's own, failed
    while (own_lines().empty() || loop.lines().size() < 3) std::this_thread::sleep_for(2ms);
    loop.finish();
    const auto mine = own_lines();
    REQUIRE(mine.size() == 1);
    CHECK(mine[0] == std::array<std::string, 3>{"ui command", "blueprint.new", ""});
    const auto lines = loop.lines();
    REQUIRE(lines.size() == 3);
    CHECK(lines[0][0] == "workspace");
    CHECK(lines[1] == std::array<std::string, 3>{"api command", "panel.create", ""});
    CHECK(lines[2] == std::array<std::string, 3>{"ui command", "panel.create", "panel.exists"});
}

TEST_CASE("app session: the default workspace opens only on demand, a chosen one after the first frame") {
    TempDir t("lazy");
    {
        FrameLoop loop;
        loop.run(options(t.str("default-ws"), false));
        // A frame that ran with no call shows that nothing opens by itself.
        const uint64_t f0 = loop.frames.load();
        while (loop.frames < f0 + 2) std::this_thread::sleep_for(1ms);
        // An open sets its state at once, so these checks also see an open that its worker has yet to run.
        CHECK_FALSE(loop.session.opening());
        CHECK(loop.session.open_error().empty());
        CHECK_FALSE(fs::exists(t.str("default-ws")));   // nothing is created until something needs it
        CHECK(loop.session.session() == nullptr);
        loop.open();
        CHECK(fs::exists(t.str("default-ws") + "/journal/commands.jsonl"));
    }
    // A chosen workspace: nothing before the first frame has been drawn, then
    // opened on a worker and adopted by a later frame. This thread is the
    // frame thread here.
    std::ostringstream err;
    auto session = std::make_unique<AppSession>();
    AppSession::Hooks h;
    h.err = &err;
    session->start(options(t.str("chosen")), h);
    session->frame();
    CHECK(session->session() == nullptr);
    CHECK_FALSE(fs::exists(t.str("chosen")));
    auto adopt = [&] {
        while (!session->session()) {
            REQUIRE_MESSAGE(session->open_error().empty(), session->open_error());
            session->frame();
            std::this_thread::sleep_for(2ms);
        }
    };
    adopt();
    REQUIRE(session->session() != nullptr);
    CHECK(session->wait_open(0ms) == session->session());   // never waits on the frame thread
    REQUIRE(session->session()->invoke(inv("blueprint.new", {{"title", "Before switch"}})).ok);
    session = std::make_unique<AppSession>(std::move(session));
    session->start(options(t.str("chosen")), h);
    session->ensure_open();
    adopt();
    REQUIRE(session->session() != nullptr);
    const auto restored = session->session()->open_blueprint();
    REQUIRE(restored);
    CHECK(restored->blueprint.instrument.title == "Before switch");
    session->close();
    CHECK(err.str().find("[session] workspace " + t.str("chosen") + " (--workspace) opened in ") != std::string::npos);
}

TEST_CASE("app session: a workspace that cannot be opened leaves the app running without the builder") {
    TempDir t("bad");
    write_text(t.str("file"), "not a folder");
    FrameLoop loop;
    loop.run(options(t.str("file")));
    CHECK(loop.open_wait() == nullptr);
    CHECK_FALSE(loop.session.open_error().empty());
    while (loop.lines().empty()) std::this_thread::sleep_for(2ms);
    const uint64_t frames = loop.frames;
    while (loop.frames == frames) std::this_thread::sleep_for(2ms);
    CHECK(loop.frames > frames);   // the frames go on
    loop.finish();
    const auto lines = loop.lines();
    REQUIRE(lines.size() == 1);
    CHECK(lines[0][0] == "workspace not opened");
    CHECK(lines[0][1] == activity_path(t.str("file")));
    CHECK(lines[0][2] == loop.session.open_error());
    CHECK(loop.err.str().find("[session] workspace not opened: " + t.str("file") + ": ") != std::string::npos);
}

TEST_CASE("app session: the command script runs through the queue and writes each result") {
    TempDir t("script");
    write_text(t.str("script.jsonl"),
               "# a demo\n"
               "{\"name\": \"blueprint.new\", \"args\": {\"title\": \"Demo\"}}\n"
               "\n"
               "not json\n"
               // An agent's blueprint edit is reviewed: approved by the script...
               "{\"name\": \"panel.create\", \"origin\": \"mcp\", \"approve\": true, \"args\": {\"id\": \"note\", "
               "\"primitive\": \"text\", \"options\": {\"text\": \"a note\"}}}\n"
               // ...or left pending, and the script goes on.
               "{\"name\": \"panel.create\", \"origin\": \"mcp\", \"args\": {\"id\": \"note2\", "
               "\"primitive\": \"text\", \"options\": {\"text\": \"another\"}}}\n"
               "{\"name\": \"capture.frame\"}\n");
    FrameLoop loop;
    AppSession::Options o = options(t.str("ws"));
    o.script = t.str("script.jsonl");
    o.results = t.str("results.jsonl");
    loop.run(o);
    CHECK(loop.session.script_running());
    while (loop.session.script_running()) std::this_thread::sleep_for(2ms);
    CHECK_FALSE(loop.session.script_running());
    loop.finish();

    std::vector<json> results;
    std::istringstream in(read_text(t.str("results.jsonl")));
    for (std::string line; std::getline(in, line);) results.push_back(json::parse(line));
    REQUIRE(results.size() == 6);
    CHECK(results[0]["line"] == 2);
    CHECK(results[0]["name"] == "blueprint.new");
    CHECK(results[0]["ok"] == true);
    CHECK(results[1]["line"] == 4);
    CHECK(results[1]["error"]["code"] == "command.invalid_invocation");
    CHECK(results[2]["name"] == "panel.create");
    CHECK(results[2]["ok"] == true);
    CHECK(results[2]["approved"].get<std::string>().rfind("ap-", 0) == 0);
    CHECK(results[3]["name"] == "panel.create");
    CHECK(results[3]["error"]["code"] == "command.needs_approval");
    CHECK(results[3]["error"]["approval"].get<std::string>().rfind("ap-", 0) == 0);
    CHECK(results[4]["name"] == "capture.frame");
    CHECK(results[4]["result"]["png_base64"] == b64("PNG:4x2"));
    CHECK(results[5] == json{{"done", true}, {"commands", 5}, {"failed", 2}});
    const auto read = cb::read_journal(t.str("ws") + "/journal/commands.jsonl");
    REQUIRE(read.events.size() >= 2);
    CHECK(read.events[1].name == "panel.create");
    CHECK(read.events[1].origin == cb::CommandOrigin::mcp);
    CHECK(read.events[1].ok);
    CHECK(loop.err.str().find("[session] script done: 5 commands, 2 failed") != std::string::npos);
}

TEST_CASE("app session: an agent's blueprint edit is held with its diff in the pending list and runs on approval") {
    TempDir t("review");
    FrameLoop loop;
    loop.run(options(t.str("ws")));
    cb::Session& s = loop.open();
    REQUIRE(call(s, inv("blueprint.new", {{"title", "Demo"}})).ok);
    const auto gateway = loop.session.command_gateway();
    REQUIRE(gateway);

    // From mcp, reviewed by default: the edit waits for the person.
    auto held = s.queue().submit(
        inv("panel.create", {{"id", "note"}, {"primitive", "text"}, {"options", {{"text", "a note"}}}},
            cb::CommandOrigin::mcp));
    std::string id;
    json pending;
    while (id.empty()) {
        // An answered edit means no approval card can come.
        REQUIRE_MESSAGE(held.wait_for(0s) != std::future_status::ready, "the edit ended without an approval card");
        for (const auto& p : s.registry().pending_approvals()) {
            id = p.approval;
            pending = cb::pending_approval_to_json(p);
        }
        std::this_thread::sleep_for(2ms);
    }
    REQUIRE_FALSE(id.empty());
    // The queue runs in order, so this answer shows the held edit is parked.
    REQUIRE(call(s, inv("blueprint.get")).ok);
    CHECK(held.wait_for(std::chrono::seconds(0)) == std::future_status::timeout);
    INFO(pending.dump());
    CHECK(pending["invocation"]["name"] == "panel.create");
    REQUIRE(pending["review"].is_object());
    const std::string diff = pending["review"]["diff"].get<std::string>();
    CHECK(diff.find("+id = \"note\"") != std::string::npos);
    CHECK(s.open_blueprint()->blueprint.panels.empty());

    // GET /v0/approvals/{id} gives the same review, read from the pending
    // approvals of the last frame.
    json looked = json::object();
    while (looked.value("state", "") != "pending") {
        REQUIRE_MESSAGE(held.wait_for(0s) != std::future_status::ready, "the edit ended before its card showed");
        looked = json::parse(gateway->approval_json(id));
        std::this_thread::sleep_for(2ms);
    }
    CHECK(looked["state"] == "pending");
    CHECK(looked["name"] == "panel.create");
    CHECK(looked["origin"] == "mcp");
    CHECK(looked["review"]["diff"] == diff);

    // Approved, it runs as it was shown.
    REQUIRE(s.queue().approve(id).get().ok);
    held.wait();
    CHECK(held.get().ok);
    CHECK(s.open_blueprint()->blueprint.panels.size() == 1);
    CHECK(json::parse(gateway->approval_json(id))["state"] == "decided");
}

// The app shows the blueprint page for every instrument.open that succeeds, from any
// origin, and for a new or opened blueprint of an agent (the origins agent and
// mcp), since the person reviews an agent's edits on that page and would
// otherwise not see the blueprint the side chat's agent builds from the live page.
// The person's own blueprint.new (F3, a drop) shows the page by its own path, in
// build mode, and a program with the person's token (api) leaves the page alone.
TEST_CASE("app session: the blueprint page shows for every instrument.open and for an agent's new or opened blueprint") {
    TempDir t("blueprints-opened");
    FrameLoop loop;
    loop.run(options(t.str("ws")));
    cb::Session& s = loop.open();
    // The command counts the page before its answer comes, so the count is final after call().
    REQUIRE(call(s, inv("blueprint.new", {{"title", "Mine"}})).ok);   // ui
    CHECK(loop.session.blueprints_opened() == 0);
    REQUIRE(call(s, inv("instrument.save")).ok);
    REQUIRE(call(s, inv("blueprint.new", {{"title", "Theirs"}}, cb::CommandOrigin::agent)).ok);
    CHECK(loop.session.blueprints_opened() == 1);
    REQUIRE(call(s, inv("instrument.save")).ok);
    REQUIRE(call(s, inv("blueprint.open", {{"path", "instruments/mine/mine.blueprint.toml"}}, cb::CommandOrigin::mcp)).ok);
    CHECK(loop.session.blueprints_opened() == 2);
    REQUIRE(call(s, inv("blueprint.new", {{"title", "Program"}}, cb::CommandOrigin::api)).ok);
    CHECK(loop.session.blueprints_opened() == 2);
    CHECK_FALSE(call(s, inv("blueprint.new", {{"id", "Bad Id"}}, cb::CommandOrigin::agent)).ok);
    CHECK(loop.session.blueprints_opened() == 2);
    REQUIRE(call(s, inv("instrument.save")).ok);
    REQUIRE(call(s, inv("instrument.open", {{"id", "theirs"}})).ok);   // ui
    CHECK(loop.session.blueprints_opened() == 3);
}

TEST_CASE("app session: staged blueprint stays offscreen until blueprint.check passes cleanly") {
    TempDir t("staged-gate");
    FrameLoop loop;
    loop.run(options(t.str("ws")));
    cb::Session& s = loop.open();
    s.set_review(cb::CommandOrigin::agent, false);

    // Tiny valid 2x3 PNG base64 for the fake seam.
    const std::string tiny_png_b64 = b64(std::string("\x89PNG\r\n\x1a\n", 8) + std::string("\0\0\0\x0d", 4) +
                                         "IHDR" + std::string("\0\0\0\x02", 4) + std::string("\0\0\0\x03", 4) +
                                         std::string(17, '\0'));

    class FakeCheckSeam final : public caliper_host::PanelRenderSeam {
    public:
        std::atomic<bool> fail_render{true};
        std::string png_b64;
        explicit FakeCheckSeam(std::string png) : png_b64(std::move(png)) {}
        cb::CommandOutput render_panel(const cb::blueprint::Blueprint&, const cb::PanelData&, int width,
                                       int height) override {
            return cb::CommandOutput::ok({{"png_base64", png_b64}, {"width", width}, {"height", height}});
        }
        cb::CommandOutput check_blueprint(const cb::blueprint::Blueprint& bp, const std::vector<cb::PanelData>&,
                                          int width, int height) override {
            json panels = json::array();
            json runtime_errors = json::array();
            for (const auto& p : bp.panels) {
                const std::string err = fail_render.load() ? "ui.runtime_error: boom" : "";
                if (!err.empty()) runtime_errors.push_back(p.id + ": " + err);
                panels.push_back({
                    {"id", p.id},
                    {"primitive", cb::blueprint::to_string(p.primitive)},
                    {"width", width},
                    {"height", height},
                    {"png_base64", png_b64},
                    {"frame_ms", 1.2},
                    {"runtime_error", err},
                    {"missing_sources", json::array()},
                    {"empty_sources", json::array()},
                    {"nan_sources", json::array()},
                    {"clipped_text", json::array()},
                    {"overlapping_text", json::array()},
                });
            }
            return cb::CommandOutput::ok({
                {"total_frame_ms", 1.2 * static_cast<double>(bp.panels.size())},
                {"panels", std::move(panels)},
                {"runtime_errors", std::move(runtime_errors)},
                {"missing_sources", json::array()},
                {"empty_sources", json::array()},
                {"nan_values", json::array()},
                {"clipped_text", json::array()},
                {"overlapping_text", json::array()},
                {"lint", json::array()},
            });
        }
    };

    auto seam = std::make_shared<FakeCheckSeam>(tiny_png_b64);
    loop.session.set_panel_renderer(seam);

    // 1. Agent stages a new blueprint: blueprints_opened stays 0 and displayed_open_blueprint is empty.
    REQUIRE(call(s, inv("blueprint.new", {{"title", "Staged Draft"}, {"staged", true}}, cb::CommandOrigin::agent)).ok);
    CHECK(s.open_blueprint_staged());
    CHECK_FALSE(s.displayed_open_blueprint().has_value());
    CHECK(loop.session.blueprints_opened() == 0);
    CHECK(loop.session.agent_blueprints_opened() == 0);

    // 2. Adding a state, a panel, and an interactive UI piece edits the staged draft without revealing it.
    REQUIRE(call(s, inv("state.create", {{"id", "v"}, {"type", "number"}, {"default", 0.0}}, cb::CommandOrigin::agent))
                .ok);
    REQUIRE(call(s, inv("panel.create", {{"id", "stage"}, {"primitive", "ui"}, {"title", "Stage"}},
                        cb::CommandOrigin::agent))
                .ok);
    REQUIRE(call(s, inv("program.create",
                        {{"id", "stage_ui"},
                         {"panel", "stage"},
                         {"piece", {{"name", "staged_demo"}, {"version", 1}, {"from", "inline"}}},
                         {"inline",
                          {{"name", "staged_demo"},
                           {"version", 1},
                           {"ui", {{"frame_ms", 8.0}}},
                           {"files",
                            {{"ui",
                              "--!strict\nreturn {\n  draw = function(_ctx: UiContext): ()\n"
                              "    local cur = state.get(\"v\")\n"
                              "    local _ = canvas.begin(\"c\", 240, 140)\n"
                              "    local lp = canvas.local_pointer()\n"
                              "    if lp.active then state.set(\"v\", lp.x) end\n"
                              "    canvas.rect_filled(8, 8, 40, 40, theme.accent)\n"
                              "    canvas.text(12, 64, tostring(cur), theme.text, { size = 14 })\n"
                              "    canvas.finish()\n"
                              "  end,\n}\n"}}}}}},
                        cb::CommandOrigin::agent))
                .ok);
    CHECK(s.open_blueprint_staged());
    CHECK_FALSE(s.displayed_open_blueprint().has_value());
    CHECK(loop.session.blueprints_opened() == 0);

    // 3. Failing blueprint.check leaves blueprint staged and blueprints_opened == 0.
    const cb::CommandResult bad_check = call(s, inv("blueprint.check", json::object(), cb::CommandOrigin::agent));
    REQUIRE(bad_check.ok);
    CHECK(bad_check.result["ok"] == false);
    CHECK(bad_check.result["staged"] == true);
    CHECK(bad_check.result["revealed"] == false);
    CHECK(s.open_blueprint_staged());
    CHECK_FALSE(s.displayed_open_blueprint().has_value());
    CHECK(loop.session.blueprints_opened() == 0);

    // 4. Passing blueprint.check promotes the staged blueprint and increments blueprints_opened to 1.
    seam->fail_render.store(false);
    const cb::CommandResult good_check = call(s, inv("blueprint.check", json::object(), cb::CommandOrigin::agent));
    REQUIRE(good_check.ok);
    INFO("good_check=", good_check.result.dump());
    CHECK(good_check.result["ok"] == true);
    CHECK(good_check.result["staged"] == false);
    CHECK(good_check.result["revealed"] == true);
    CHECK_FALSE(s.open_blueprint_staged());
    REQUIRE(s.displayed_open_blueprint().has_value());
    CHECK(s.displayed_open_blueprint()->blueprint.instrument.title == "Staged Draft");
    CHECK(loop.session.blueprints_opened() == 1);
    CHECK(loop.session.agent_blueprints_opened() == 1);

    // 5. Staged blueprint.set_text holds replacement offscreen while displayed_open_blueprint keeps the verified one.
    std::string updated_text = s.open_blueprint()->text;
    const auto pos = updated_text.find("Staged Draft");
    REQUIRE(pos != std::string::npos);
    updated_text.replace(pos, std::string("Staged Draft").size(), "Verified V2");
    seam->fail_render.store(true);
    REQUIRE(call(s, inv("blueprint.set_text", {{"text", updated_text}, {"staged", true}}, cb::CommandOrigin::agent)).ok);
    CHECK(s.open_blueprint_staged());
    CHECK(s.open_blueprint()->blueprint.instrument.title == "Verified V2");
    REQUIRE(s.displayed_open_blueprint().has_value());
    CHECK(s.displayed_open_blueprint()->blueprint.instrument.title == "Staged Draft");
    CHECK(loop.session.blueprints_opened() == 1);

    seam->fail_render.store(false);
    const cb::CommandResult reveal_v2 = call(s, inv("blueprint.check", json::object(), cb::CommandOrigin::agent));
    REQUIRE(reveal_v2.ok);
    CHECK(reveal_v2.result["ok"] == true);
    CHECK(reveal_v2.result["revealed"] == true);
    CHECK_FALSE(s.open_blueprint_staged());
    REQUIRE(s.displayed_open_blueprint().has_value());
    CHECK(s.displayed_open_blueprint()->blueprint.instrument.title == "Verified V2");
    CHECK(loop.session.blueprints_opened() == 2);

    // 6. Staged blueprint.new preserves the previously displayed blueprint until blueprint.check reveals the new one.
    seam->fail_render.store(true);
    REQUIRE(call(s, inv("blueprint.new", {{"title", "Staged V3"}, {"staged", true}}, cb::CommandOrigin::agent)).ok);
    CHECK(s.open_blueprint_staged());
    CHECK(s.open_blueprint()->blueprint.instrument.title == "Staged V3");
    REQUIRE(s.displayed_open_blueprint().has_value());
    CHECK(s.displayed_open_blueprint()->blueprint.instrument.title == "Verified V2");
    CHECK(loop.session.blueprints_opened() == 2);

    REQUIRE(call(s, inv("state.create", {{"id", "v"}, {"type", "number"}, {"default", 0.0}}, cb::CommandOrigin::agent))
                .ok);
    REQUIRE(call(s, inv("panel.create", {{"id", "stage3"}, {"primitive", "ui"}, {"title", "Stage 3"}},
                        cb::CommandOrigin::agent))
                .ok);
    REQUIRE(call(s, inv("program.create",
                        {{"id", "stage3_ui"},
                         {"panel", "stage3"},
                         {"piece", {{"name", "staged_demo_v3"}, {"version", 1}, {"from", "inline"}}},
                         {"inline",
                          {{"name", "staged_demo_v3"},
                           {"version", 1},
                           {"ui", {{"frame_ms", 8.0}}},
                           {"files",
                            {{"ui",
                              "--!strict\nreturn {\n  draw = function(_ctx: UiContext): ()\n"
                              "    local cur = state.get(\"v\")\n"
                              "    local _ = canvas.begin(\"c\", 240, 140)\n"
                              "    local lp = canvas.local_pointer()\n"
                              "    if lp.active then state.set(\"v\", lp.x) end\n"
                              "    canvas.rect_filled(8, 8, 40, 40, theme.accent)\n"
                              "    canvas.text(12, 64, tostring(cur), theme.text, { size = 14 })\n"
                              "    canvas.finish()\n"
                              "  end,\n}\n"}}}}}},
                        cb::CommandOrigin::agent))
                .ok);
    CHECK(s.open_blueprint_staged());
    REQUIRE(s.displayed_open_blueprint().has_value());
    CHECK(s.displayed_open_blueprint()->blueprint.instrument.title == "Verified V2");
    CHECK(loop.session.blueprints_opened() == 2);

    seam->fail_render.store(false);
    const cb::CommandResult reveal_v3 = call(s, inv("blueprint.check", json::object(), cb::CommandOrigin::agent));
    REQUIRE(reveal_v3.ok);
    CHECK(reveal_v3.result["ok"] == true);
    CHECK(reveal_v3.result["staged"] == false);
    CHECK(reveal_v3.result["revealed"] == true);
    CHECK_FALSE(s.open_blueprint_staged());
    REQUIRE(s.displayed_open_blueprint().has_value());
    CHECK(s.displayed_open_blueprint()->blueprint.instrument.title == "Staged V3");
    CHECK(loop.session.blueprints_opened() == 3);
}

TEST_CASE("app session: undo and redo after blueprint.check reveal keep displayed blueprint live") {
    TempDir t("staged-undo-redo");
    FrameLoop loop;
    loop.run(options(t.str("ws")));
    cb::Session& s = loop.open();
    s.set_review(cb::CommandOrigin::agent, false);

    const std::string tiny_png_b64 = b64(std::string("\x89PNG\r\n\x1a\n", 8) + std::string("\0\0\0\x0d", 4) +
                                         "IHDR" + std::string("\0\0\0\x02", 4) + std::string("\0\0\0\x03", 4) +
                                         std::string(17, '\0'));

    class PassCheckSeam final : public caliper_host::PanelRenderSeam {
    public:
        std::string png_b64;
        explicit PassCheckSeam(std::string png) : png_b64(std::move(png)) {}
        cb::CommandOutput render_panel(const cb::blueprint::Blueprint&, const cb::PanelData&, int width,
                                       int height) override {
            return cb::CommandOutput::ok({{"png_base64", png_b64}, {"width", width}, {"height", height}});
        }
        cb::CommandOutput check_blueprint(const cb::blueprint::Blueprint& bp, const std::vector<cb::PanelData>&,
                                          int width, int height) override {
            json panels = json::array();
            for (const auto& p : bp.panels) {
                panels.push_back({
                    {"id", p.id},
                    {"primitive", cb::blueprint::to_string(p.primitive)},
                    {"width", width},
                    {"height", height},
                    {"png_base64", png_b64},
                    {"frame_ms", 1.0},
                    {"runtime_error", ""},
                    {"missing_sources", json::array()},
                    {"empty_sources", json::array()},
                    {"nan_sources", json::array()},
                    {"clipped_text", json::array()},
                    {"overlapping_text", json::array()},
                });
            }
            return cb::CommandOutput::ok({
                {"total_frame_ms", static_cast<double>(bp.panels.size())},
                {"panels", std::move(panels)},
                {"runtime_errors", json::array()},
                {"missing_sources", json::array()},
                {"empty_sources", json::array()},
                {"nan_values", json::array()},
                {"clipped_text", json::array()},
                {"overlapping_text", json::array()},
                {"lint", json::array()},
            });
        }
    };
    loop.session.set_panel_renderer(std::make_shared<PassCheckSeam>(tiny_png_b64));

    REQUIRE(call(s, inv("blueprint.new", {{"title", "Undo Live"}, {"staged", true}}, cb::CommandOrigin::agent)).ok);
    REQUIRE(call(s, inv("state.create", {{"id", "v"}, {"type", "number"}, {"default", 0.0}}, cb::CommandOrigin::agent))
                .ok);
    REQUIRE(call(s, inv("panel.create", {{"id", "stage"}, {"primitive", "ui"}, {"title", "Stage"}},
                        cb::CommandOrigin::agent))
                .ok);
    REQUIRE(call(s, inv("program.create",
                        {{"id", "stage_ui"},
                         {"panel", "stage"},
                         {"piece", {{"name", "undo_demo"}, {"version", 1}, {"from", "inline"}}},
                         {"inline",
                          {{"name", "undo_demo"},
                           {"version", 1},
                           {"ui", {{"frame_ms", 8.0}}},
                           {"files",
                            {{"ui",
                              "--!strict\nreturn {\n  draw = function(_ctx: UiContext): ()\n"
                              "    local cur = state.get(\"v\")\n"
                              "    local _ = canvas.begin(\"c\", 240, 140)\n"
                              "    local lp = canvas.local_pointer()\n"
                              "    if lp.active then state.set(\"v\", lp.x) end\n"
                              "    canvas.rect_filled(8, 8, 40, 40, theme.accent)\n"
                              "    canvas.text(12, 64, tostring(cur), theme.text, { size = 14 })\n"
                              "    canvas.finish()\n"
                              "  end,\n}\n"}}}}}},
                        cb::CommandOrigin::agent))
                .ok);
    const cb::CommandResult revealed = call(s, inv("blueprint.check", json::object(), cb::CommandOrigin::agent));
    REQUIRE(revealed.ok);
    REQUIRE(revealed.result["revealed"] == true);
    CHECK_FALSE(s.open_blueprint_staged());
    REQUIRE(s.displayed_open_blueprint().has_value());
    CHECK(s.displayed_open_blueprint()->blueprint.programs.size() == 1);

    // Undo of an edit originally recorded while staged must not re-stage or wipe displayed_open_blueprint().
    REQUIRE(call(s, inv("history.undo")).ok);
    CHECK_FALSE(s.open_blueprint_staged());
    REQUIRE(s.displayed_open_blueprint().has_value());
    CHECK(s.displayed_open_blueprint()->blueprint.programs.empty());
    CHECK(s.displayed_open_blueprint()->blueprint == s.open_blueprint()->blueprint);

    // Redo must also keep the document revealed and update displayed_open_blueprint().
    REQUIRE(call(s, inv("history.redo")).ok);
    CHECK_FALSE(s.open_blueprint_staged());
    REQUIRE(s.displayed_open_blueprint().has_value());
    CHECK(s.displayed_open_blueprint()->blueprint.programs.size() == 1);
    CHECK(s.displayed_open_blueprint()->blueprint == s.open_blueprint()->blueprint);

    // Staged blueprint.set_text -> reveal -> undo/redo also stays revealed and tracks live edits.
    std::string v2_text = s.open_blueprint()->text;
    const auto pos = v2_text.find("Undo Live");
    REQUIRE(pos != std::string::npos);
    v2_text.replace(pos, std::string("Undo Live").size(), "Undo Live V2");
    REQUIRE(call(s, inv("blueprint.set_text", {{"text", v2_text}, {"staged", true}}, cb::CommandOrigin::agent)).ok);
    const cb::CommandResult revealed_v2 = call(s, inv("blueprint.check", json::object(), cb::CommandOrigin::agent));
    REQUIRE(revealed_v2.ok);
    REQUIRE(revealed_v2.result["revealed"] == true);
    CHECK_FALSE(s.open_blueprint_staged());
    REQUIRE(s.displayed_open_blueprint().has_value());
    CHECK(s.displayed_open_blueprint()->blueprint.instrument.title == "Undo Live V2");

    REQUIRE(call(s, inv("history.undo")).ok);
    CHECK_FALSE(s.open_blueprint_staged());
    REQUIRE(s.displayed_open_blueprint().has_value());
    CHECK(s.displayed_open_blueprint()->blueprint.instrument.title == "Undo Live");

    REQUIRE(call(s, inv("history.redo")).ok);
    CHECK_FALSE(s.open_blueprint_staged());
    REQUIRE(s.displayed_open_blueprint().has_value());
    CHECK(s.displayed_open_blueprint()->blueprint.instrument.title == "Undo Live V2");
}

TEST_CASE("app session: displayed panel resolution stays on displayed blueprint during staged set_text") {
    TempDir t("staged-resolve-displayed");
    FrameLoop loop;
    loop.run(options(t.str("ws")));
    cb::Session& s = loop.open();
    s.set_review(cb::CommandOrigin::agent, false);

    const std::string tiny_png_b64 = b64(std::string("\x89PNG\r\n\x1a\n", 8) + std::string("\0\0\0\x0d", 4) +
                                         "IHDR" + std::string("\0\0\0\x02", 4) + std::string("\0\0\0\x03", 4) +
                                         std::string(17, '\0'));

    class PassSeam final : public caliper_host::PanelRenderSeam {
    public:
        std::string png_b64;
        explicit PassSeam(std::string png) : png_b64(std::move(png)) {}
        cb::CommandOutput render_panel(const cb::blueprint::Blueprint&, const cb::PanelData&, int width,
                                       int height) override {
            return cb::CommandOutput::ok({{"png_base64", png_b64}, {"width", width}, {"height", height}});
        }
        cb::CommandOutput check_blueprint(const cb::blueprint::Blueprint& bp, const std::vector<cb::PanelData>&,
                                          int width, int height) override {
            json panels = json::array();
            for (const auto& p : bp.panels) {
                panels.push_back({
                    {"id", p.id},
                    {"primitive", cb::blueprint::to_string(p.primitive)},
                    {"width", width},
                    {"height", height},
                    {"png_base64", png_b64},
                    {"frame_ms", 1.0},
                    {"runtime_error", ""},
                    {"missing_sources", json::array()},
                    {"empty_sources", json::array()},
                    {"nan_sources", json::array()},
                    {"clipped_text", json::array()},
                    {"overlapping_text", json::array()},
                });
            }
            return cb::CommandOutput::ok({
                {"total_frame_ms", static_cast<double>(bp.panels.size())},
                {"panels", std::move(panels)},
                {"runtime_errors", json::array()},
                {"missing_sources", json::array()},
                {"empty_sources", json::array()},
                {"nan_values", json::array()},
                {"clipped_text", json::array()},
                {"overlapping_text", json::array()},
                {"lint", json::array()},
            });
        }
    };
    loop.session.set_panel_renderer(std::make_shared<PassSeam>(tiny_png_b64));

    REQUIRE(call(s, inv("blueprint.new", {{"title", "Displayed V1"}})).ok);
    REQUIRE(call(s, inv("state.create", {{"id", "v"}, {"type", "number"}, {"default", 0.0}})).ok);
    REQUIRE(call(s, inv("source.add", {{"id", "s1"}, {"sql", "SELECT 10 AS x"}})).ok);
    REQUIRE(call(s, inv("panel.create", {{"id", "tbl"}, {"primitive", "table"}, {"bind", {{"rows", "s1"}}}})).ok);
    REQUIRE(call(s, inv("panel.create", {{"id", "ctrl"}, {"primitive", "ui"}, {"title", "Control"}})).ok);
    REQUIRE(call(s, inv("program.create",
                        {{"id", "ctrl_ui"},
                         {"panel", "ctrl"},
                         {"piece", {{"name", "disp_ctrl"}, {"version", 1}, {"from", "inline"}}},
                         {"inline",
                          {{"name", "disp_ctrl"},
                           {"version", 1},
                           {"ui", {{"frame_ms", 8.0}}},
                           {"files",
                            {{"ui",
                              "--!strict\nreturn {\n  draw = function(_ctx: UiContext): ()\n"
                              "    local cur = state.get(\"v\")\n"
                              "    local _ = canvas.begin(\"c\", 240, 140)\n"
                              "    local lp = canvas.local_pointer()\n"
                              "    if lp.active then state.set(\"v\", lp.x) end\n"
                              "    canvas.rect_filled(8, 8, 40, 40, theme.accent)\n"
                              "    canvas.text(12, 64, tostring(cur), theme.text, { size = 14 })\n"
                              "    canvas.finish()\n"
                              "  end,\n}\n"}}}}}}))
                .ok);

    const cb::PanelData v1_disp = s.resolve_displayed("tbl");
    REQUIRE_MESSAGE(v1_disp.error.ok(), v1_disp.error.message);
    REQUIRE(v1_disp.slots.size() == 1);
    CHECK(v1_disp.slots[0].values == json{{10}});

    std::string v2_text = s.open_blueprint()->text;
    const auto pos = v2_text.find("SELECT 10 AS x");
    REQUIRE(pos != std::string::npos);
    v2_text.replace(pos, std::string("SELECT 10 AS x").size(), "SELECT 99 AS x");
    REQUIRE(call(s, inv("blueprint.set_text", {{"text", v2_text}, {"staged", true}}, cb::CommandOrigin::agent)).ok);
    CHECK(s.open_blueprint_staged());

    // Live displayed resolution stays on displayed_blueprint (V1), while resolve() and panel.data inspect the staged draft (V2).
    const cb::PanelData during_disp = s.resolve_displayed("tbl");
    REQUIRE_MESSAGE(during_disp.error.ok(), during_disp.error.message);
    REQUIRE(during_disp.slots.size() == 1);
    CHECK(during_disp.slots[0].values == json{{10}});

    const cb::PanelData during_draft = s.resolve("tbl");
    REQUIRE_MESSAGE(during_draft.error.ok(), during_draft.error.message);
    REQUIRE(during_draft.slots.size() == 1);
    CHECK(during_draft.slots[0].values == json{{99}});

    const cb::CommandResult pd_res = call(s, inv("panel.data", {{"panel", "tbl"}}, cb::CommandOrigin::agent));
    REQUIRE_MESSAGE(pd_res.ok, pd_res.error.message);
    CHECK(pd_res.result["data"]["rows"] == json{{99}});

    // Once revealed, resolve_displayed switches to V2.
    const cb::CommandResult checked = call(s, inv("blueprint.check", json::object(), cb::CommandOrigin::agent));
    REQUIRE(checked.ok);
    CHECK(checked.result["revealed"] == true);
    CHECK_FALSE(s.open_blueprint_staged());
    const cb::PanelData after_disp = s.resolve_displayed("tbl");
    REQUIRE_MESSAGE(after_disp.error.ok(), after_disp.error.message);
    REQUIRE(after_disp.slots.size() == 1);
    CHECK(after_disp.slots[0].values == json{{99}});
}

TEST_CASE("app session: non-boolean staged argument on blueprint.new fails cleanly without throwing") {
    TempDir t("bad-staged-type");
    FrameLoop loop;
    loop.run(options(t.str("ws")));
    cb::Session& s = loop.open();
    s.set_review(cb::CommandOrigin::agent, false);

    const cb::CommandResult bad_str =
        call(s, inv("blueprint.new", {{"title", "Bad Staged"}, {"staged", "bad"}}, cb::CommandOrigin::agent));
    CHECK_FALSE(bad_str.ok);
    CHECK(bad_str.error.code == "command.invalid_args");
    CHECK(loop.session.blueprints_opened() == 0);

    const cb::CommandResult bad_num =
        call(s, inv("blueprint.new", {{"title", "Bad Staged Num"}, {"staged", 5}}, cb::CommandOrigin::agent));
    CHECK_FALSE(bad_num.ok);
    CHECK(bad_num.error.code == "command.invalid_args");
    CHECK(loop.session.blueprints_opened() == 0);

    REQUIRE(call(s, inv("blueprint.new", {{"title", "Recovered"}}, cb::CommandOrigin::agent)).ok);
    CHECK(loop.session.blueprints_opened() == 1);
}

TEST_CASE("app session: blueprint.check with reveal=false keeps blueprint staged until reveal=true") {
    TempDir t("staged-reveal-flag");
    FrameLoop loop;
    loop.run(options(t.str("ws")));
    cb::Session& s = loop.open();
    s.set_review(cb::CommandOrigin::agent, false);

    const std::string tiny_png_b64 = b64(std::string("\x89PNG\r\n\x1a\n", 8) + std::string("\0\0\0\x0d", 4) +
                                         "IHDR" + std::string("\0\0\0\x02", 4) + std::string("\0\0\0\x03", 4) +
                                         std::string(17, '\0'));

    class PassSeam final : public caliper_host::PanelRenderSeam {
    public:
        std::string png_b64;
        explicit PassSeam(std::string png) : png_b64(std::move(png)) {}
        cb::CommandOutput render_panel(const cb::blueprint::Blueprint&, const cb::PanelData&, int width,
                                       int height) override {
            return cb::CommandOutput::ok({{"png_base64", png_b64}, {"width", width}, {"height", height}});
        }
        cb::CommandOutput check_blueprint(const cb::blueprint::Blueprint& bp, const std::vector<cb::PanelData>&,
                                          int width, int height) override {
            json panels = json::array();
            for (const auto& p : bp.panels) {
                panels.push_back({
                    {"id", p.id},
                    {"primitive", cb::blueprint::to_string(p.primitive)},
                    {"width", width},
                    {"height", height},
                    {"png_base64", png_b64},
                    {"frame_ms", 1.0},
                    {"runtime_error", ""},
                    {"missing_sources", json::array()},
                    {"empty_sources", json::array()},
                    {"nan_sources", json::array()},
                    {"clipped_text", json::array()},
                    {"overlapping_text", json::array()},
                });
            }
            return cb::CommandOutput::ok({
                {"total_frame_ms", static_cast<double>(bp.panels.size())},
                {"panels", std::move(panels)},
                {"runtime_errors", json::array()},
                {"missing_sources", json::array()},
                {"empty_sources", json::array()},
                {"nan_values", json::array()},
                {"clipped_text", json::array()},
                {"overlapping_text", json::array()},
                {"lint", json::array()},
            });
        }
    };

    loop.session.set_panel_renderer(std::make_shared<PassSeam>(tiny_png_b64));

    REQUIRE(call(s, inv("blueprint.new", {{"title", "Reveal Flag"}, {"staged", true}}, cb::CommandOrigin::agent)).ok);
    REQUIRE(call(s, inv("state.create", {{"id", "v"}, {"type", "number"}, {"default", 0.0}}, cb::CommandOrigin::agent))
                .ok);
    REQUIRE(call(s, inv("panel.create", {{"id", "stage"}, {"primitive", "ui"}, {"title", "Original"}},
                        cb::CommandOrigin::agent))
                .ok);
    REQUIRE(call(s, inv("program.create",
                        {{"id", "stage_ui"},
                         {"panel", "stage"},
                         {"piece", {{"name", "reveal_flag_demo"}, {"version", 1}, {"from", "inline"}}},
                         {"inline",
                          {{"name", "reveal_flag_demo"},
                           {"version", 1},
                           {"ui", {{"frame_ms", 8.0}}},
                           {"files",
                            {{"ui",
                              "--!strict\nreturn {\n  draw = function(_ctx: UiContext): ()\n"
                              "    local cur = state.get(\"v\")\n"
                              "    local _ = canvas.begin(\"c\", 240, 140)\n"
                              "    local lp = canvas.local_pointer()\n"
                              "    if lp.active then state.set(\"v\", lp.x) end\n"
                              "    canvas.rect_filled(8, 8, 40, 40, theme.accent)\n"
                              "    canvas.text(12, 64, tostring(cur), theme.text, { size = 14 })\n"
                              "    canvas.finish()\n"
                              "  end,\n}\n"}}}}}},
                        cb::CommandOrigin::agent))
                .ok);

    // Check with reveal=false passes without revealing.
    const cb::CommandResult dry_check =
        call(s, inv("blueprint.check", {{"reveal", false}}, cb::CommandOrigin::agent));
    REQUIRE(dry_check.ok);
    CHECK(dry_check.result["ok"] == true);
    CHECK(dry_check.result["revealed"] == false);
    CHECK(dry_check.result["staged"] == true);
    CHECK(s.open_blueprint_staged());
    CHECK_FALSE(s.displayed_open_blueprint().has_value());
    CHECK(loop.session.blueprints_opened() == 0);

    // Edit title, then check with reveal=true promotes the verified draft.
    REQUIRE(call(s, inv("panel.patch", {{"id", "stage"}, {"patch", {{"title", "Updated"}}}}, cb::CommandOrigin::agent))
                .ok);
    const cb::CommandResult reveal_check = call(s, inv("blueprint.check", json::object(), cb::CommandOrigin::agent));
    REQUIRE(reveal_check.ok);
    CHECK(reveal_check.result["ok"] == true);
    CHECK(reveal_check.result["revealed"] == true);
    CHECK(reveal_check.result["staged"] == false);
    CHECK_FALSE(s.open_blueprint_staged());
    const auto displayed = s.displayed_open_blueprint();
    REQUIRE(displayed.has_value());
    const cb::blueprint::Panel* shown = displayed->blueprint.find_panel("stage");
    REQUIRE(shown != nullptr);
    CHECK(shown->title == "Updated");
    CHECK(loop.session.blueprints_opened() == 1);
}

TEST_CASE("app session: blueprint.check reveals staged blueprint on design warnings and blocks on correctness errors") {
    TempDir t("staged-design-warnings");
    FrameLoop loop;
    loop.run(options(t.str("ws")));
    cb::Session& s = loop.open();
    s.set_review(cb::CommandOrigin::agent, false);

    const std::string tiny_png_b64 = b64(std::string("\x89PNG\r\n\x1a\n", 8) + std::string("\0\0\0\x0d", 4) +
                                         "IHDR" + std::string("\0\0\0\x02", 4) + std::string("\0\0\0\x03", 4) +
                                         std::string(17, '\0'));

    class LintSeam final : public caliper_host::PanelRenderSeam {
    public:
        std::atomic<bool> emit_blank_error{false};
        std::atomic<bool> emit_runtime_error{false};
        std::atomic<bool> emit_loading{false};
        std::atomic<bool> emit_partial_frame{false};
        std::atomic<double> panel_frame_ms{1.0};
        std::string png_b64;
        explicit LintSeam(std::string png) : png_b64(std::move(png)) {}
        cb::CommandOutput render_panel(const cb::blueprint::Blueprint&, const cb::PanelData&, int width,
                                       int height) override {
            return cb::CommandOutput::ok({{"png_base64", png_b64}, {"width", width}, {"height", height}});
        }
        cb::CommandOutput check_blueprint(const cb::blueprint::Blueprint& bp, const std::vector<cb::PanelData>&,
                                          int width, int height) override {
            json panels = json::array();
            json lint = json::array();
            json runtime_errors = json::array();
            const double fms = panel_frame_ms.load();
            for (const auto& p : bp.panels) {
                const std::string error = emit_runtime_error.load() ? "program.ui_error: Draw failed." : "";
                if (!error.empty()) runtime_errors.push_back(p.id + ": " + error);
                panels.push_back({
                    {"id", p.id},
                    {"primitive", cb::blueprint::to_string(p.primitive)},
                    {"width", width},
                    {"height", height},
                    {"png_base64", png_b64},
                    {"frame_ms", fms},
                    {"loading", emit_loading.load()},
                    {"partial_frame", emit_partial_frame.load()},
                    {"runtime_error", error},
                    {"missing_sources", json::array()},
                    {"empty_sources", json::array()},
                    {"nan_sources", json::array()},
                    {"clipped_text", json::array()},
                    {"overlapping_text", json::array()},
                });
                if (emit_blank_error.load()) {
                    lint.push_back({
                        {"severity", "error"},
                        {"code", "blueprint.lint_empty_render"},
                        {"message", "Panel '" + p.id + "' rendered a blank content area."},
                        {"where", "panel." + p.id},
                        {"line", 0},
                        {"column", 0},
                    });
                }
            }
            return cb::CommandOutput::ok({
                {"total_frame_ms", fms * static_cast<double>(bp.panels.size())},
                {"panels", std::move(panels)},
                {"runtime_errors", std::move(runtime_errors)},
                {"missing_sources", json::array()},
                {"empty_sources", json::array()},
                {"nan_values", json::array()},
                {"clipped_text", json::array()},
                {"overlapping_text", json::array()},
                {"lint", std::move(lint)},
            });
        }
    };

    auto seam = std::make_shared<LintSeam>(tiny_png_b64);
    loop.session.set_panel_renderer(seam);

    // 1. Staged blueprint with no slider or transport emits blueprint.lint_no_continuous_link as a warning,
    //    passes blueprint.check, and reveals the staged blueprint.
    REQUIRE(call(s, inv("blueprint.new", {{"title", "Confusion Pair"}, {"staged", true}}, cb::CommandOrigin::agent)).ok);
    REQUIRE(call(s, inv("source.add", {{"id", "one"}, {"sql", "SELECT 1 AS x, 2 AS y"}}, cb::CommandOrigin::agent)).ok);
    REQUIRE(call(s,
                 inv("panel.create",
                     {{"id", "pair"}, {"primitive", "series"}, {"bind", {{"x", "one.x"}, {"y", {"one.y"}}}}},
                     cb::CommandOrigin::agent))
                .ok);
    CHECK(s.open_blueprint_staged());

    // When both a warning and a correctness lint are present, blueprint.check fails and returns both.
    seam->emit_blank_error.store(true);
    const cb::CommandResult both = call(s, inv("blueprint.check", json::object(), cb::CommandOrigin::agent));
    REQUIRE(both.ok);
    CHECK(both.result["ok"] == false);
    CHECK(both.result["staged"] == true);
    CHECK(both.result["revealed"] == false);
    REQUIRE(both.result["lint"].size() == 2);
    CHECK(both.result["lint"][0]["code"] == "blueprint.lint_no_continuous_link");
    CHECK(both.result["lint"][0]["severity"] == "warning");
    CHECK(both.result["lint"][1]["code"] == "blueprint.lint_empty_render");
    CHECK(both.result["lint"][1]["severity"] == "error");

    // When only the continuous-link warning remains, blueprint.check passes and reveals the blueprint.
    seam->emit_blank_error.store(false);
    const cb::CommandResult warn_only = call(s, inv("blueprint.check", json::object(), cb::CommandOrigin::agent));
    REQUIRE(warn_only.ok);
    CHECK(warn_only.result["ok"] == true);
    CHECK(warn_only.result["staged"] == false);
    CHECK(warn_only.result["revealed"] == true);
    REQUIRE(warn_only.result["lint"].size() == 1);
    CHECK(warn_only.result["lint"][0]["code"] == "blueprint.lint_no_continuous_link");
    CHECK(warn_only.result["lint"][0]["severity"] == "warning");
    CHECK(warn_only.result["lint"][0]["message"].get<std::string>().find(
              "add a slider or the step transport and link it to a view") != std::string::npos);
    CHECK(loop.session.blueprints_opened() == 1);

    // The session fallback reports small host timing overruns with their full precision.
    REQUIRE(call(s, inv("blueprint.new", {{"title", "Slow Warning"}, {"staged", true}}, cb::CommandOrigin::agent)).ok);
    REQUIRE(call(s, inv("source.add", {{"id", "one"}, {"sql", "SELECT 1 AS x, 2 AS y"}}, cb::CommandOrigin::agent)).ok);
    REQUIRE(call(s,
                 inv("panel.create",
                     {{"id", "pair"}, {"primitive", "series"}, {"bind", {{"x", "one.x"}, {"y", {"one.y"}}}}},
                     cb::CommandOrigin::agent))
                .ok);
    CHECK(s.open_blueprint_staged());
    seam->panel_frame_ms.store(16.004);
    const cb::CommandResult slow_only = call(s, inv("blueprint.check", json::object(), cb::CommandOrigin::agent));
    REQUIRE(slow_only.ok);
    CHECK(slow_only.result["ok"] == true);
    CHECK(slow_only.result["staged"] == false);
    CHECK(slow_only.result["revealed"] == true);
    bool saw_slow_warning = false;
    for (const auto& item : slow_only.result["lint"]) {
        if (item["code"] == "piece.ui_lint_slow_frame") {
            saw_slow_warning = true;
            CHECK(item["severity"] == "warning");
            const std::string msg = item["message"].get<std::string>();
            CHECK(msg.find("16.004 ms") != std::string::npos);
            CHECK(msg.find("16.0 ms") != std::string::npos);
            CHECK(msg.find("host-reported") != std::string::npos);
            CHECK(msg.find("draw less in a frame or move the work into a program") != std::string::npos);
        }
    }
    CHECK(saw_slow_warning);

    // A runtime error from the host blocks reveal. A long host time alone reports a warning.
    REQUIRE(call(s, inv("blueprint.new", {{"title", "Host Timing"}, {"staged", true}}, cb::CommandOrigin::agent)).ok);
    REQUIRE(call(s, inv("source.add", {{"id", "one"}, {"sql", "SELECT 1 AS x, 2 AS y"}}, cb::CommandOrigin::agent)).ok);
    REQUIRE(call(s,
                 inv("panel.create",
                     {{"id", "pair"}, {"primitive", "series"}, {"bind", {{"x", "one.x"}, {"y", {"one.y"}}}}},
                     cb::CommandOrigin::agent))
                .ok);
    CHECK(s.open_blueprint_staged());
    seam->panel_frame_ms.store(120.0);
    seam->emit_runtime_error.store(true);
    const cb::CommandResult host_error = call(s, inv("blueprint.check", json::object(), cb::CommandOrigin::agent));
    REQUIRE(host_error.ok);
    CHECK(host_error.result["ok"] == false);
    CHECK(host_error.result["staged"] == true);
    CHECK(host_error.result["revealed"] == false);
    CHECK(s.open_blueprint_staged());
    CHECK(host_error.result["runtime_errors"] == json::array({"pair: program.ui_error: Draw failed."}));
    REQUIRE(host_error.result["panels"].size() == 1);
    CHECK(host_error.result["panels"][0]["runtime_error"] == "program.ui_error: Draw failed.");
    CHECK(host_error.result["lint"].dump().find("piece.ui_lint_slow_frame") == std::string::npos);

    seam->emit_runtime_error.store(false);
    const cb::CommandResult long_draw = call(s, inv("blueprint.check", json::object(), cb::CommandOrigin::agent));
    REQUIRE(long_draw.ok);
    CHECK(long_draw.result["ok"] == true);
    CHECK(long_draw.result["staged"] == false);
    CHECK(long_draw.result["revealed"] == true);
    CHECK(long_draw.result["runtime_errors"].empty());
    bool saw_long_draw = false;
    for (const auto& item : long_draw.result["lint"]) {
        if (item["code"] != "piece.ui_lint_slow_frame") continue;
        saw_long_draw = true;
        CHECK(item["severity"] == "warning");
        const std::string message = item["message"].get<std::string>();
        CHECK(message.find("host-reported") != std::string::npos);
        CHECK(message.find("120.0 ms") != std::string::npos);
    }
    CHECK(saw_long_draw);

    // Incomplete (loading or partial_frame) panels block reveal and skip the session slow-frame warning fallback.
    REQUIRE(call(s, inv("blueprint.new", {{"title", "Incomplete Frame"}, {"staged", true}}, cb::CommandOrigin::agent)).ok);
    REQUIRE(call(s, inv("source.add", {{"id", "one"}, {"sql", "SELECT 1 AS x, 2 AS y"}}, cb::CommandOrigin::agent)).ok);
    REQUIRE(call(s,
                 inv("panel.create",
                     {{"id", "pair"}, {"primitive", "series"}, {"bind", {{"x", "one.x"}, {"y", {"one.y"}}}}},
                     cb::CommandOrigin::agent))
                .ok);
    CHECK(s.open_blueprint_staged());
    seam->panel_frame_ms.store(120.0);
    seam->emit_loading.store(true);
    const cb::CommandResult loading_draw = call(s, inv("blueprint.check", json::object(), cb::CommandOrigin::agent));
    REQUIRE(loading_draw.ok);
    CHECK(loading_draw.result["ok"] == false);
    CHECK(loading_draw.result["staged"] == true);
    CHECK(loading_draw.result["revealed"] == false);
    CHECK(s.open_blueprint_staged());
    CHECK(loading_draw.result["lint"].dump().find("piece.ui_lint_slow_frame") == std::string::npos);

    seam->emit_loading.store(false);
    seam->emit_partial_frame.store(true);
    const cb::CommandResult partial_draw = call(s, inv("blueprint.check", json::object(), cb::CommandOrigin::agent));
    REQUIRE(partial_draw.ok);
    CHECK(partial_draw.result["ok"] == false);
    CHECK(partial_draw.result["staged"] == true);
    CHECK(partial_draw.result["revealed"] == false);
    CHECK(s.open_blueprint_staged());
    CHECK(partial_draw.result["lint"].dump().find("piece.ui_lint_slow_frame") == std::string::npos);

    seam->emit_loading.store(false);
    seam->emit_partial_frame.store(false);

    // A declared UI quality budget of 0.0014 ms retains its value in the session fallback.
    {
        cb::blueprint::Piece piece;
        piece.name = "subtenth_fallback";
        piece.version = 1;
        piece.ui = cb::blueprint::Ui{0.0014};
        piece.files["ui.luau"] =
            "return { draw = function(_ctx: UiContext) "
            "canvas.begin('c', 120, 80) "
            "local nx, _ny, d = canvas.drag('h', 20, 20) "
            "if d.changed then state.set('v', nx) end "
            "canvas.rect_filled(4, 4, 40, 20, theme.accent) "
            "canvas.finish() end }\n";
        piece.hash = cb::programs::piece_hash(piece);

        cb::blueprint::Blueprint bp;
        bp.version = cb::blueprint::kFormatVersion;
        bp.instrument.title = "Subtenth Fallback";
        cb::blueprint::StateVar sv;
        sv.id = "v";
        sv.type = cb::blueprint::StateType::number;
        sv.default_value = 0.0;
        bp.states.push_back(sv);
        cb::blueprint::Panel panel;
        panel.id = "main";
        panel.primitive = cb::blueprint::Primitive::ui;
        panel.title = "Main";
        bp.panels.push_back(panel);
        bp.pieces.push_back(piece);
        cb::blueprint::Program prog;
        prog.id = "main_ui";
        prog.panel = "main";
        prog.piece = cb::blueprint::PieceRef{piece.name, piece.version, piece.hash,
                                             cb::blueprint::PieceFrom::inline_piece};
        bp.programs.push_back(prog);

        seam->panel_frame_ms.store(0.25);
        const cb::CommandResult sub = call(
            s, inv("blueprint.check", {{"text", cb::blueprint::to_toml(bp)}}, cb::CommandOrigin::agent));
        REQUIRE(sub.ok);
        CHECK(sub.result["ok"] == true);
        bool saw_sub = false;
        for (const auto& item : sub.result["lint"]) {
            if (item["code"] == "piece.ui_lint_slow_frame") {
                saw_sub = true;
                CHECK(item["severity"] == "warning");
                const std::string msg = item["message"].get<std::string>();
                CHECK(msg.find("0.25 ms") != std::string::npos);
                CHECK(msg.find("exceeding its 0.0014 ms") != std::string::npos);
            }
        }
        CHECK(saw_sub);
    }
}

TEST_CASE("blueprint page: Command K and Escape have one meaning each, by whether a panel has the focus") {
    using caliper_host::blueprint_key_action;
    using A = caliper_host::BlueprintKeyAction;
    CHECK(blueprint_key_action(true, false, true) == A::panel_prompt);    // the inline prompt in the panel
    CHECK(blueprint_key_action(true, false, false) == A::page_command);   // the page's command input
    CHECK(blueprint_key_action(false, true, true) == A::unfocus);         // Escape gives the focus up first
    CHECK(blueprint_key_action(false, true, false) == A::none);            // no focused panel
    CHECK(blueprint_key_action(false, false, true) == A::none);
    CHECK(blueprint_key_action(true, true, true) == A::panel_prompt);     // both in one frame: the command key
}

TEST_CASE("app session: Caliper API's gateway opens the default workspace on the first command") {
    TempDir t("gateway");
    FrameLoop loop;
    loop.run(options(t.str("default-ws"), false));
    const auto gateway = loop.session.command_gateway();
    REQUIRE(gateway);
    CHECK(json::parse(gateway->table_json())["commands"].size() > 30);
    // A frame that ran after the table call shows that the table opens nothing.
    const uint64_t f0 = loop.frames.load();
    while (loop.frames < f0 + 2) std::this_thread::sleep_for(1ms);
    CHECK_FALSE(loop.session.opening());
    CHECK_FALSE(fs::exists(t.str("default-ws")));   // the table needs no workspace

    caliper_api::CommandRequest r;
    r.id = "api-1";
    r.name = "blueprint.new";
    r.args = R"({"title": "Demo"})";
    r.origin = "api";
    std::unique_ptr<caliper_api::PendingCommand> p = gateway->submit(r);
    while (!p->ready()) std::this_thread::sleep_for(2ms);
    const json env = json::parse(p->envelope());
    CHECK(env["id"] == "api-1");
    CHECK(env["ok"] == true);
    CHECK(fs::exists(t.str("default-ws") + "/journal/commands.jsonl"));
    CHECK(json::parse(gateway->approval_json("ap-9")) ==
          json{{"approval", "ap-9"}, {"state", "unknown"}, {"result", nullptr}});

    // A refused request answers at once; after the session closes, commands
    // answer command.shutdown. The server never sends the origin builder (the
    // browser session's token sends ui, so ui is no longer refused).
    r.origin = "builder";
    std::unique_ptr<caliper_api::PendingCommand> bad = gateway->submit(r);
    REQUIRE(bad->ready());
    CHECK(json::parse(bad->envelope())["error"]["code"] == "command.invalid_invocation");
    loop.finish();
    r.origin = "api";
    std::unique_ptr<caliper_api::PendingCommand> late = gateway->submit(r);
    REQUIRE(late->ready());
    CHECK(json::parse(late->envelope())["error"]["code"] == "command.shutdown");
}

#ifndef _WIN32
TEST_CASE("app session: the hidden app runs a command script on its workspace and closes it on SIGTERM") {
    const char* exe = std::getenv("CALIPER_TEST_CALIPER_EXE");
    const char* instruments = std::getenv("CALIPER_TEST_INSTRUMENTS");
    if (!exe || !*exe || !instruments || !*instruments) {
        MESSAGE("CALIPER_TEST_CALIPER_EXE or CALIPER_TEST_INSTRUMENTS is not set: run the ctest entry "
                "caliper_app_session_hidden");
        return;
    }
    TempDir t("app");
    const std::string ws = t.str("ws");
    const std::string data = t.str("data");
    const std::string csv = t.str("inputs/temps.csv");
    std::string rows = "step,temp,pressure\n";
    for (int i = 0; i < 50; ++i)
        rows += std::to_string(i) + "," + std::to_string(20.0 + 0.1 * i) + "," + std::to_string(1.0 + 0.01 * i) + "\n";
    write_text(csv, rows);
    const std::vector<json> script = {
        {{"name", "data.import"}, {"args", {{"paths", {csv}}, {"run", false}}}},
        {{"name", "loader.run"}, {"args", {{"id", "temps"}}}},
        {{"name", "blueprint.new"}, {"args", {{"title", "Temperatures"}}}},
        {{"name", "source.add"}, {"args", {{"id", "t"}, {"catalog", "table:temps"}}}},
        {{"name", "panel.create"},
         {"args", {{"id", "curve"}, {"primitive", "series"}, {"title", "Temperature"},
                   {"bind", {{"x", "t.step"}, {"y", {"t.temp"}}}}}}},
        {{"name", "panel.create"},
         {"args", {{"id", "rows"}, {"primitive", "table"}, {"bind", {{"rows", "t"}}},
                   {"options", {{"columns", {"step", "temp"}}}}}}},
        {{"name", "instrument.save"}, {"args", {{"id", "temps-board"}}}},
        {{"name", "app.info"}},
        {{"name", "app.instruments"}},
        {{"name", "app.launch"}, {"args", {{"id", "ai.caliperapp.hello-world"}}}},
        {{"name", "capture.frame"}},
        {{"name", "panel.render"}, {"args", {{"id", "curve"}}}},
    };
    std::string text;
    for (const json& j : script) text += j.dump() + "\n";
    write_text(t.str("script.jsonl"), text);
    fs::create_directories(t.str("user-instruments"));

    Proc p;
    REQUIRE(p.start(exe, {"--hidden", "--instruments", instruments, "--workspace", ws, "--api", "--api-port", "0"},
                    {"CALIPER_DATA_DIR=" + data, "CALIPER_USER_INSTRUMENTS_DIR=" + t.str("user-instruments"),
                     "CALIPER_WINDOW_SIZE=640x400", "CALIPER_COMMAND_SCRIPT=" + t.str("script.jsonl"),
                     "CALIPER_COMMAND_RESULTS=" + t.str("results.jsonl")}));
    REQUIRE_MESSAGE(p.read_until("[session] script done:"), p.text);
    const bool metal = p.text.find("[renderer] metal") != std::string::npos;

    std::vector<json> results;
    std::istringstream in(read_text(t.str("results.jsonl")));
    for (std::string line; std::getline(in, line);) results.push_back(json::parse(line));
    REQUIRE(results.size() == script.size() + 1);
    for (size_t i = 0; i + 4 < script.size(); ++i) {
        CAPTURE(results[i].dump());
        CHECK(results[i]["ok"] == true);
    }
    CHECK(results[1]["result"]["outputs"][0]["rows"] == 50);
    CHECK(results[6]["result"]["manifest"] == "instruments/temps-board/temps-board.caliper.toml");
    CHECK(results[7]["result"]["services"].size() > 0);
    CHECK(results[8]["ok"] == true);
    // app.launch opens the fixture's page, as POST /v0/instruments/{id}/launch does.
    // A library host reports PENDING until its first complete frame arrives.
    REQUIRE_MESSAGE(results[9]["ok"] == true, results[9].dump());
    CHECK(results[9]["result"]["id"] == "ai.caliperapp.hello-world");
    CHECK((results[9]["result"]["status"] == "ACTIVE" || results[9]["result"]["status"] == "PENDING"));
    if (metal) {
        REQUIRE_MESSAGE(results[10]["ok"] == true, results[10].dump());
        const std::string png = unb64(results[10]["result"]["png_base64"].get<std::string>());
        int w = 0, h = 0, n = 0;
        unsigned char* px = stbi_load_from_memory((const unsigned char*)png.data(), (int)png.size(), &w, &h, &n, 4);
        REQUIRE(px != nullptr);
        stbi_image_free(px);
        CHECK(((w == 640 && h == 400) || (w == 1280 && h == 800)));
        CHECK(results[10]["result"]["width"] == w);
    } else {
        CHECK(results[10]["error"]["code"] == "capture.unavailable");
    }
    // panel.render draws the panel with the blueprint runtime on a canvas that
    // shares the app's font atlas.
    if (metal) {
        REQUIRE_MESSAGE(results[11]["ok"] == true, results[11].dump());
        CHECK(results[11]["result"]["width"] == 800);
        CHECK(results[11]["result"]["height"] == 500);
    } else {
        CHECK(results[11]["error"]["code"] == "panel.render_failed");
    }
    CHECK(results.back() == json{{"done", true}, {"commands", (int)script.size()}, {"failed", metal ? 0 : 2}});

    const json api = json::parse(read_text(t.str("data") + "/api.json"));
    const int port = api["port"].get<int>();
    const std::string token = api["token"].get<std::string>();
    json instrument_rows = json::array();
    bool active = false;
    do {
        cb::mcp::HttpRequest request;
        request.method = "POST";
        request.target = "/v0/commands/app.instruments";
        request.body = "{}";
        request.headers = {{"Authorization", "Bearer " + token}, {"Content-Type", "application/json"}};
        cb::mcp::HttpLimits limits;
        const auto response = cb::mcp::loopback_http_request("127.0.0.1", port, request, limits);
        REQUIRE_MESSAGE(response.ok(), response.error.message);
        REQUIRE(response.status == 200);
        const json reply = json::parse(response.body);
        REQUIRE(reply["ok"] == true);
        instrument_rows = reply["result"]["instruments"];
        std::string status = "absent";
        for (const auto& entry : instrument_rows)
            if (entry["id"] == "ai.caliperapp.hello-world") status = entry["status"].get<std::string>();
        active = status == "ACTIVE";
        if (!active) {
            CAPTURE(instrument_rows.dump());
            // The script launched the instrument, so only PENDING can still become ACTIVE.
            REQUIRE_MESSAGE(status == "PENDING", "ai.caliperapp.hello-world is " << status);
            // The app is gone, so the status cannot change any more.
            REQUIRE_MESSAGE(!(p.eof || p.exited()), p.text);
            p.read_some(20);
        }
    } while (!active);

    // SIGTERM closes the hidden window as a click would; the session closes
    // its journal and its database before the process ends.
    REQUIRE(p.stop());   // the app still runs when the test stops it
    CHECK_MESSAGE(p.wait() == 0, p.text);
    CHECK(p.text.find("[session] workspace " + ws + " (--workspace) opened in ") != std::string::npos);
    CHECK(p.text.find("[session] command loader.run (ui)") != std::string::npos);
    CHECK(p.text.find("[session] command instrument.save (ui)") != std::string::npos);
    CHECK(p.text.find("[session] workspace " + ws + " closed") != std::string::npos);

    CHECK(fs::is_regular_file(ws + "/instruments/temps-board/temps-board.blueprint.toml"));
    CHECK(fs::is_regular_file(ws + "/instruments/temps-board/temps-board.caliper.toml"));
    CHECK(fs::is_regular_file(ws + "/loaders/temps.loader.toml"));
    CHECK(fs::is_regular_file(ws + "/workspace.duckdb"));
    CHECK_FALSE(fs::exists(data + "/workspace"));   // the chosen workspace, not the default one
    const auto read = cb::read_journal(ws + "/journal/commands.jsonl");
    REQUIRE(read.error.ok());
    std::vector<std::string> names;
    for (const auto& e : read.events) {
        CHECK(e.origin == cb::CommandOrigin::ui);
        CHECK(e.ok);
        names.push_back(e.name);
    }
    CHECK(names == std::vector<std::string>{"data.import", "loader.run", "blueprint.new", "source.add", "panel.create",
                                            "panel.create", "instrument.save"});
    // The workspace the app left opens here to the same blueprint.
    const cb::BlueprintReplay replay = cb::replay_blueprint_journal(ws);
    REQUIRE(replay.blueprint.has_value());
    CHECK(replay.blueprint->panels.size() == 2);
    auto again = cb::Session::open(ws);
    REQUIRE_MESSAGE(again.session != nullptr, again.error.message);
    const cb::CommandResult listed = again.session->invoke(inv("instrument.list"));
    REQUIRE(listed.ok);
    CHECK(listed.result["instruments"][0]["id"] == "temps-board");
}
#endif

// The command script may claim the ui origin and approve what waits, so the
// app runs it only where CALIPER_TEST_APPROVALS works: hidden, or in caliper
// shot. No test opens a visible window, so the gate is checked where it is
// decided, in app_session_options().
TEST_CASE("app session: the command script runs only in the hidden app or caliper shot, never in a visible app") {
    std::string refused;
    // A visible app: refused whole, with the reason.
    AppSession::Options visible;
    visible.script = "script.jsonl";
    visible.results = "results.jsonl";
    caliper_host::gate_command_script(&visible, /*scripts_allowed=*/false, &refused);
    CHECK(visible.script.empty());
    CHECK(visible.results.empty());
    CHECK(refused.find("--hidden") != std::string::npos);
    // The hidden app and caliper shot run it.
    refused.clear();
    AppSession::Options hidden;
    hidden.script = "script.jsonl";
    hidden.results = "results.jsonl";
    caliper_host::gate_command_script(&hidden, /*scripts_allowed=*/true, &refused);
    CHECK(hidden.script == "script.jsonl");
    CHECK(hidden.results == "results.jsonl");
    CHECK(refused.empty());
    // Without a script there is nothing to refuse.
    AppSession::Options none;
    caliper_host::gate_command_script(&none, false, &refused);
    CHECK(refused.empty());
}

// ---- the app's run control (design/instruments.md, Run Control in App) ----------------

namespace {

// The attached script's run, faked: its CONTROLS, its access, what each
// request answers, and what was sent. The frame thread and the test's thread
// both read it, so it has a lock.
struct FakeLink final : caliper_live::RunLink {
    mutable std::mutex m;
    bool is_attached = true;
    std::string name = "train.py";
    caliper_live::ControlAccess acc{true, ""};
    bool have = true;
    caliper_live::Controls ctl;
    std::string refuse;   // what a request answers; "" sends it
    struct Sent {
        std::string op, name, value;
        uint32_t count = 0;
    };
    std::vector<Sent> sent;
    std::map<std::string, ActionResult> results;
    std::map<std::string, std::string> param_errors;
    std::string session = "first";
    std::string param_error(const std::string& name) const override {
        const auto it = param_errors.find(name);
        return it == param_errors.end() ? std::string() : it->second;
    }
    std::string control_session() const override { return session; }

    FakeLink() {
        ctl.run_state = "running";
        ctl.has_step = true;
        ctl.step = 12;
        ctl.version = 1;
        caliper_live::ControlParam lr;
        lr.name = "lr";
        lr.type = "number";
        lr.value = caliper_net::Json(0.01);
        lr.has_min = lr.has_max = true;
        lr.min = 1e-5;
        lr.max = 0.1;
        lr.log = true;
        lr.help = "learning rate";
        caliper_live::ControlParam batch;
        batch.name = "batch";
        batch.type = "integer";
        batch.value = caliper_net::Json(int64_t(32));
        batch.pending = caliper_net::Json(int64_t(64));
        caliper_live::ControlParam opt;
        opt.name = "optimizer";
        opt.type = "choice";
        opt.value = caliper_net::Json("adam");
        opt.choices = {"adam", "sgd"};
        ctl.params = {lr, batch, opt};
        caliper_live::ControlAction save;
        save.name = "save";
        save.help = "writes a checkpoint";
        ctl.actions = {save};
    }
    bool attached() const override {
        std::lock_guard<std::mutex> lock(m);
        return is_attached;
    }
    std::string script() const override {
        std::lock_guard<std::mutex> lock(m);
        return name;
    }
    const caliper_live::Controls* controls() const override {
        std::lock_guard<std::mutex> lock(m);
        return have ? &ctl : nullptr;
    }
    caliper_live::ControlAccess access() const override {
        std::lock_guard<std::mutex> lock(m);
        return acc;
    }
    std::string send(const std::string& op, const std::string& n, const caliper_net::Json& value,
                     uint32_t count) override {
        std::lock_guard<std::mutex> lock(m);
        if (!refuse.empty()) return refuse;
        sent.push_back({op, n, value.dump(), count});
        return "";
    }
    ActionResult action_result(const std::string& n) const override {
        std::lock_guard<std::mutex> lock(m);
        const auto it = results.find(n);
        return it == results.end() ? ActionResult{} : it->second;
    }
};

struct Recorder final : cb::EventSink {
    std::vector<cb::Event> events;
    std::uint64_t push(cb::Event e) override {
        e.seq = events.size() + 1;
        events.push_back(std::move(e));
        return events.back().seq;
    }
    std::vector<json> fields() const {
        std::vector<json> out;
        for (const auto& e : events) out.push_back(e.fields);
        return out;
    }
};

}  // namespace

TEST_CASE("app session: the run control reads the attached script's CONTROLS as run.state") {
    caliper_host::AppRunControl rc;
    CHECK_FALSE(rc.state().attached);
    FakeLink link;
    rc.set_link(&link);
    cb::RunState st = rc.state();
    CHECK(st.attached);
    CHECK(st.script == "train.py");
    CHECK(st.control);
    CHECK(st.why_not.empty());
    CHECK(st.state == "running");
    CHECK(st.step == std::optional<std::int64_t>(12));
    CHECK_FALSE(st.steps_left);
    REQUIRE(st.params.size() == 3);
    CHECK(st.params[0].value == 0.01);
    CHECK(st.params[0].pending.is_null());
    CHECK(st.params[0].min == std::optional<double>(1e-5));
    CHECK(st.params[0].log);
    CHECK(st.params[0].help == "learning rate");
    CHECK(st.params[1].value == 32);
    CHECK(st.params[1].value.is_number_integer());
    CHECK(st.params[1].pending == 64);
    CHECK_FALSE(st.params[1].min);
    CHECK(st.params[2].value == "adam");
    CHECK(st.params[2].choices == std::vector<std::string>{"adam", "sgd"});
    REQUIRE(st.actions.size() == 1);
    CHECK(st.actions[0].name == "save");
    CHECK(cb::run_state_json(st)["params"][0]["max"] == 0.1);

    link.ctl.run_state = "stepping";
    link.ctl.steps_left = 3;
    CHECK(rc.state().steps_left == std::optional<std::int64_t>(3));
    // A connection that takes no control says why, as a sentence.
    link.acc = {false, "the server did not grant control"};
    st = rc.state();
    CHECK_FALSE(st.control);
    CHECK(st.why_not == "The server did not grant control.");
    link.acc = {true, ""};
    link.have = false;
    st = rc.state();
    CHECK_FALSE(st.control);
    CHECK(st.why_not == "The script has sent no controls yet.");
    CHECK(st.params.empty());
    link.is_attached = false;
    CHECK_FALSE(rc.state().attached);
}

TEST_CASE("app session: the run control sends CONTROL requests and maps the refusals to run errors") {
    caliper_host::AppRunControl rc;
    CHECK(rc.set_param("lr", 0.02).code == cb::kRunNotAttached);
    FakeLink link;
    rc.set_link(&link);
    CHECK(rc.set_param("lr", 0.02).ok());
    CHECK(rc.set_param("batch", 128).ok());
    CHECK(rc.set_param("optimizer", "sgd").ok());
    CHECK(rc.run_action("save").ok());
    CHECK(rc.pause(cb::RunPauseOp::pause, 0).ok());
    CHECK(rc.pause(cb::RunPauseOp::resume, 0).ok());
    CHECK(rc.pause(cb::RunPauseOp::step, 5).ok());
    REQUIRE(link.sent.size() == 7);
    CHECK(link.sent[0].op == "set");
    CHECK(link.sent[0].name == "lr");
    CHECK(link.sent[0].value == "0.02");
    CHECK(link.sent[1].value == "128");
    CHECK(link.sent[2].value == "\"sgd\"");
    CHECK(link.sent[3].op == "run");
    CHECK(link.sent[3].name == "save");
    CHECK(link.sent[4].op == "pause");
    CHECK(link.sent[5].op == "resume");
    CHECK(link.sent[6].op == "step");
    CHECK(link.sent[6].count == 5);

    link.refuse = "set lr: the hub refused it";
    cb::Error e = rc.set_param("lr", 0.03);
    CHECK(e.code == cb::kRunRefused);
    CHECK(e.message == "Set lr: the hub refused it.");
    // Before the first step, RunControls takes no pause, step or action.
    link.ctl.run_state = "none";
    link.refuse = "pause: the script has called no checkpoint yet";
    CHECK(rc.pause(cb::RunPauseOp::pause, 0).code == cb::kRunNoStep);
    CHECK(rc.run_action("save").code == cb::kRunNoStep);
    link.acc = {false, "the stream takes no control"};
    e = rc.pause(cb::RunPauseOp::resume, 0);
    CHECK(e.code == cb::kRunControlNotAllowed);
    CHECK(e.message == "The stream takes no control.");
}

TEST_CASE("app session: the run control exposes parameter refusals and session changes") {
    caliper_host::AppRunControl rc;
    FakeLink link;
    CHECK(rc.param_error("prompt").empty());
    rc.set_link(&link);
    CHECK(rc.set_param("prompt", "draft").ok());
    link.param_errors["prompt"] = "bad_value: refused";
    CHECK(rc.param_error("prompt") == "bad_value: refused");
    CHECK(rc.param_error("other").empty());
    const auto session = rc.control_session();
    link.session = "second";
    link.param_errors.clear();
    CHECK(rc.control_session() != session);
    CHECK(rc.param_error("prompt").empty());
    CHECK(link.sent.size() == 1);
    rc.set_link(nullptr);
    CHECK(rc.control_session().empty());
}

TEST_CASE("app session: the run control turns CONTROLS and action results into run events") {
    caliper_host::AppRunControl rc;
    FakeLink link;
    Recorder rec;
    rc.feed(rec);
    CHECK(rec.events.empty());   // no link: nothing attached, nothing changed

    // The attach, then the first CONTROLS as the baseline: the run state is
    // news, the registered values are not.
    rc.set_link(&link);
    rc.feed(rec);
    REQUIRE(rec.events.size() == 2);
    CHECK(rec.events[0].kind == cb::EventKind::run);
    CHECK(rec.events[0].origin == "script");
    CHECK(rec.events[0].panel.empty());
    CHECK(rec.fields()[0] == json{{"change", "attach"}, {"attached", true}, {"script", "train.py"}});
    CHECK(rec.fields()[1] == json{{"change", "state"}, {"state", "running"}, {"step", 12}});
    rc.feed(rec);
    CHECK(rec.events.size() == 2);   // nothing new

    // The script applies a pending value and a new one, and pauses.
    link.ctl.version = 2;
    link.ctl.step = 13;
    link.ctl.params[0].value = caliper_net::Json(0.05);   // lr, clamped by the script
    link.ctl.params[1].value = caliper_net::Json(int64_t(64));
    link.ctl.params[1].pending = caliper_net::Json();
    link.ctl.run_state = "paused";
    rc.feed(rec);
    REQUIRE(rec.events.size() == 5);
    CHECK(rec.fields()[2] == json{{"change", "state"}, {"state", "paused"}, {"step", 13}});
    CHECK(rec.fields()[3] == json{{"change", "param"}, {"name", "lr"}, {"value", 0.05}, {"step", 13}});
    CHECK(rec.fields()[4] == json{{"change", "param"}, {"name", "batch"}, {"value", 64}, {"step", 13}});

    // A value the script holds as pending is not applied yet.
    link.ctl.version = 3;
    link.ctl.params[0].pending = caliper_net::Json(0.001);
    rc.feed(rec);
    CHECK(rec.events.size() == 5);
    link.ctl.version = 4;
    link.ctl.params[0].pending = caliper_net::Json();
    link.ctl.params[0].value = caliper_net::Json(0.001);
    rc.feed(rec);
    REQUIRE(rec.events.size() == 6);
    CHECK(rec.fields()[5]["value"] == 0.001);

    // An action's end, once.
    link.results["save"] = {"saved at step 13", false, 100};
    rc.feed(rec);
    rc.feed(rec);
    REQUIRE(rec.events.size() == 7);
    CHECK(rec.fields()[6] == json{{"change", "action"}, {"name", "save"}, {"status", "ok"}, {"text", "saved at step 13"}});
    link.results["save"] = {"disk full", true, 200};
    rc.feed(rec);
    REQUIRE(rec.events.size() == 8);
    CHECK(rec.fields()[7]["status"] == "error");

    // The detach names the script that went.
    link.is_attached = false;
    rc.feed(rec);
    REQUIRE(rec.events.size() == 9);
    CHECK(rec.fields()[8] == json{{"change", "attach"}, {"attached", false}, {"script", "train.py"}});
}

TEST_CASE("app session: the session holds the app's run control, and the run commands act through it") {
    TempDir t("run");
    FakeLink link;   // outlives the frame loop, which reads it until it stops
    FrameLoop loop;
    loop.session.set_run_link(&link);   // before the frame thread starts
    loop.run(options(t.str("ws")));
    cb::Session& s = loop.open();
    CHECK(s.run_control() == loop.session.run_control());

    cb::CommandResult r = call(s, inv("run.state"));
    REQUIRE(r.ok);
    CHECK(r.result["script"] == "train.py");
    CHECK(r.result["params"].size() == 3);
    r = call(s, inv("run.set_param", {{"name", "lr"}, {"value", 0.02}}));
    REQUIRE(r.ok);
    CHECK(r.result["pending"] == true);
    r = call(s, inv("run.action", {{"name", "evaluate"}}));
    CHECK(r.error.code == cb::kRunUnknownAction);

    // An mcp client's request waits for the person's card, then runs.
    auto held = s.queue().submit(inv("run.set_param", {{"name", "lr"}, {"value", 0.03}}, cb::CommandOrigin::mcp));
    std::string id;
    while (id.empty()) {
        // An answered request means no approval card can come.
        REQUIRE_MESSAGE(held.wait_for(0s) != std::future_status::ready, "the request ended without an approval card");
        for (const auto& p : s.registry().pending_approvals())
            if (p.invocation.name == "run.set_param") id = p.approval;
        std::this_thread::sleep_for(2ms);
    }
    REQUIRE_FALSE(id.empty());
    // The queue runs in order, so this answer shows the held request is parked.
    REQUIRE(call(s, inv("run.state")).ok);
    CHECK(held.wait_for(std::chrono::seconds(0)) == std::future_status::timeout);
    {
        std::lock_guard<std::mutex> lock(link.m);
        REQUIRE(link.sent.size() == 1);
        CHECK(link.sent[0].value == "0.02");
    }
    REQUIRE(s.queue().approve(id).get().ok);
    held.wait();
    CHECK(held.get().ok);
    std::lock_guard<std::mutex> lock(link.m);
    REQUIRE(link.sent.size() == 2);
    CHECK(link.sent[1].value == "0.03");
}

TEST_CASE("app session: the run control reads the CONTROLS key interventions in the run control's form") {
    // The key as the script sends it (tests/fixtures/wire_v3/v3_2/controls_interventions.json).
    const json iv = json::parse(R"({"points": [
        {"point": "blocks.0.attn", "kind": "module", "module": "blocks.0.attn", "head": null, "type": "Attention",
         "shape": [8, 64, 128]},
        {"point": "blocks.0.attn#3", "kind": "head", "module": "blocks.0.attn", "head": 3, "type": "Attention",
         "shape": null}],
      "active": [
        {"point": "blocks.0.attn", "op": "ablate", "from_step": null, "until_step": null, "since_step": 1190,
         "state": "active"},
        {"point": "blocks.0.attn#3", "op": "ablate", "from_step": 1201, "until_step": 1300, "since_step": null,
         "state": "pending"}]})");
    const std::vector<cb::InterventionPoint> pts = caliper_host::intervention_points_of(iv);
    REQUIRE(pts.size() == 2);
    CHECK(pts[0].point == "blocks.0.attn");
    CHECK(pts[0].kind == "module");
    CHECK_FALSE(pts[0].head);
    CHECK(pts[0].shape == std::optional<std::vector<std::int64_t>>(std::vector<std::int64_t>{8, 64, 128}));
    CHECK(pts[1].kind == "head");
    CHECK(pts[1].head == std::optional<std::int64_t>(3));
    CHECK(pts[1].module == "blocks.0.attn");
    CHECK(pts[1].type == "Attention");
    CHECK_FALSE(pts[1].shape);
    const std::vector<cb::Intervention> ivs = caliper_host::interventions_of(iv);
    REQUIRE(ivs.size() == 2);
    CHECK(ivs[0].point == "blocks.0.attn#3");   // the pending one first
    CHECK(ivs[0].from_step == std::optional<std::int64_t>(1201));
    CHECK(ivs[0].until_step == std::optional<std::int64_t>(1300));
    CHECK_FALSE(ivs[0].since_step);
    CHECK(ivs[1].state == "active");
    CHECK(ivs[1].since_step == std::optional<std::int64_t>(1190));
    CHECK(caliper_host::intervention_points_of(json()).empty());
    CHECK(caliper_host::interventions_of(json::array()).empty());
}

TEST_CASE("app session: semantic probe metadata survives native commands") {
    TempDir temp("probe-metadata");
    FakeLink link;
    caliper_host::AppRunControl control;
    control.set_link(&link);
    auto opened = cb::Session::open(temp.str("workspace"));
    REQUIRE(opened.session);
    opened.session->set_run_control(&control);
    json expected = caliper_test::probe_descriptors();
    SUBCASE("Complete Metadata") {}
    SUBCASE("Metadata Fields Are Optional") {
        expected[2].erase("pattern");
        expected[3].erase("probe");
        expected[4].erase("layer");
    }
    const std::string text = json{{"points", expected}, {"active", json::array()}}.dump();
    std::string why;
    REQUIRE(caliper_net::Json::parse(text.data(), text.size(), &link.ctl.interventions, &why));
    cb::CommandInvocation command;
    command.name = "intervene.points";
    command.args = json::object();
    command.origin = cb::CommandOrigin::mcp;
    const auto reply = opened.session->invoke(command);
    REQUIRE_MESSAGE(reply.ok, reply.error.message);
    CHECK(reply.result.at("points") == expected);
    const auto* descriptor = cb::find_command_descriptor(command.name);
    REQUIRE(descriptor);
    CHECK(cb::validate_command_value(descriptor->result, reply.result).ok());
    command.args = {{"match", "model.layers.*"}};
    const auto filtered = opened.session->invoke(command);
    REQUIRE(filtered.ok);
    CHECK(filtered.result.at("points") == json::array({expected[6], expected[7]}));
}

TEST_CASE("app session: the run control reports each applied and each stopped intervention as a run event") {
    caliper_host::AppRunControl rc;
    Recorder rec;
    const auto key = [](const std::string& active) {
        return json::parse(R"({"points": [], "active": )" + active + "}");
    };
    // The first key is the baseline: what was applied before is no event.
    rc.feed_interventions(key(R"([{"point": "head", "op": "ablate", "from_step": null, "until_step": null,
                                   "since_step": 4, "state": "active"}])"),
                          12, true, rec);
    CHECK(rec.events.empty());
    rc.feed_interventions(key(R"([{"point": "head", "op": "ablate", "from_step": null, "until_step": null,
                                   "since_step": 4, "state": "active"},
                                  {"point": "blocks.0.attn#1", "op": "ablate", "from_step": null, "until_step": null,
                                   "since_step": null, "state": "pending"}])"),
                          13, false, rec);
    CHECK(rec.events.empty());   // pending is no change yet
    rc.feed_interventions(key(R"([{"point": "head", "op": "ablate", "from_step": null, "until_step": null,
                                   "since_step": 4, "state": "active"},
                                  {"point": "blocks.0.attn#1", "op": "ablate", "from_step": null, "until_step": null,
                                   "since_step": 15, "state": "active"}])"),
                          14, false, rec);
    REQUIRE(rec.events.size() == 1);
    CHECK(rec.events[0].kind == cb::EventKind::run);
    CHECK(rec.events[0].origin == "script");
    CHECK(rec.fields()[0] ==
          json{{"change", "intervene"}, {"point", "blocks.0.attn#1"}, {"op", "ablate"}, {"step", 15}});
    // A cleared point and an ended one stop: op null at the script's step.
    rc.feed_interventions(key(R"([{"point": "blocks.0.attn#1", "op": "ablate", "from_step": null,
                                   "until_step": 20, "since_step": 15, "state": "ended"}])"),
                          20, false, rec);
    REQUIRE(rec.events.size() == 3);
    CHECK(rec.fields()[1] == json{{"change", "intervene"}, {"point", "blocks.0.attn#1"}, {"op", nullptr}, {"step", 20}});
    CHECK(rec.fields()[2] == json{{"change", "intervene"}, {"point", "head"}, {"op", nullptr}, {"step", 20}});
}

TEST_CASE("app session: positioned feature events preserve the published group identity") {
    caliper_host::AppRunControl rc;
    Recorder rec;
    const auto member = [](const char* point, int feature, json positions) {
        return json{{"point", point}, {"kind", "clamp"}, {"feature", feature}, {"positions", positions},
                    {"value", 0.0}, {"state", "active"}, {"since_step", 1}};
    };
    json active = json::array({
        member("layers.4.mlp_out", 4257, {9}), member("layers.4.mlp_out", 11570, {9}),
        member("layers.4.mlp_out", 13154, {9}), member("layers.19.mlp_out", 12274, {9}),
        member("layers.19.mlp_out", 12274, {10})});
    rc.feed_interventions({{"active", active}}, 1, false, rec);
    REQUIRE(rec.events.size() == 5);
    rc.feed_interventions({{"active", active}}, 2, false, rec);
    CHECK(rec.events.size() == 5);
    active.erase(active.begin() + 3);
    rc.feed_interventions({{"active", active}}, 3, false, rec);
    REQUIRE(rec.events.size() == 6);
    CHECK(rec.fields().back() == json{{"change", "intervene"}, {"point", "layers.19.mlp_out"}, {"op", nullptr}, {"step", 3}});
    active.back()["since_step"] = 4;
    rc.feed_interventions({{"active", active}}, 4, false, rec);
    REQUIRE(rec.events.size() == 7);
    rc.feed_interventions({{"active", json::array()}}, 5, true, rec);
    CHECK(rec.events.size() == 11);
}

TEST_CASE("app session: position order and specification values do not change event identity") {
    caliper_host::AppRunControl rc;
    Recorder rec;
    json positioned{{"point", "layer|\"name"}, {"op", "scale"}, {"feature", 7}, {"positions", {10, 9}},
                    {"multiplier", 2.0}, {"state", "active"}, {"since_step", 1}};
    auto legacy = positioned;
    legacy.erase("positions");
    auto empty = positioned;
    empty["positions"] = json::array();
    json active = json::array({positioned, legacy, empty});
    rc.feed_interventions({{"active", active}}, 1, true, rec);
    active[0]["positions"] = {9, 10};
    active[0]["multiplier"] = 3.0;
    active[1]["feature"] = 8;
    rc.feed_interventions({{"active", active}}, 2, false, rec);
    CHECK(rec.events.empty());
    active.erase(active.begin());
    rc.feed_interventions({{"active", active}}, 3, false, rec);
    CHECK(rec.events.size() == 1);
    rc.feed_interventions({{"active", json::array()}}, 4, false, rec);
    CHECK(rec.events.size() == 3);
}

TEST_CASE("app session: an intervention that the script ended while the link was down is a run event at its return") {
    caliper_host::AppRunControl rc;
    FakeLink link;
    Recorder rec;
    const auto set = [&](const char* state) {
        const std::string text = std::string(R"({"points": [], "active": [{"point": "head", "op": "ablate",
            "from_step": null, "until_step": null, "since_step": 4, "state": ")") + state + R"("}]})";
        std::string err;
        REQUIRE(caliper_net::Json::parse(text.data(), text.size(), &link.ctl.interventions, &err));
        ++link.ctl.version;
    };
    set("active");
    rc.set_link(&link);
    rc.feed(rec);   // the attach and the baseline: no intervene event
    const auto intervene = [&]() {
        std::vector<json> out;
        for (const json& f : rec.fields())
            if (f.value("change", "") == "intervene") out.push_back(f);
        return out;
    };
    CHECK(intervene().empty());
    link.is_attached = false;   // the viewer's link drops; the script ends it after the linger time
    rc.feed(rec);
    set("ended");
    link.ctl.step = 30;
    link.is_attached = true;
    rc.feed(rec);
    REQUIRE(intervene().size() == 1);
    CHECK(intervene()[0] == json{{"change", "intervene"}, {"point", "head"}, {"op", nullptr}, {"step", 30}});

    // Another script after a drop reports nothing of the first one's.
    set("active");
    rc.feed(rec);
    REQUIRE(intervene().size() == 2);   // applied again, at its step 4
    CHECK(intervene()[1]["op"] == "ablate");
    link.is_attached = false;
    rc.feed(rec);
    link.name = "other.py";
    set("ended");
    link.is_attached = true;
    rc.feed(rec);
    CHECK(intervene().size() == 2);
}

TEST_CASE("app session: the run control refuses interventions from a script that did not announce them") {
    caliper_host::AppRunControl rc;
    cb::Intervention i;
    i.point = "head";
    CHECK_FALSE(rc.interventions_supported());
    CHECK(rc.intervene_set(i).code == cb::kRunNotAttached);
    FakeLink link;   // its CONTROLS carry no key interventions
    rc.set_link(&link);
    CHECK_FALSE(rc.interventions_supported());
    CHECK(rc.intervention_points().empty());
    CHECK(rc.interventions().empty());
    CHECK(rc.intervene_set(i).code == cb::kInterveneNotSupported);
    CHECK(rc.intervene_clear("").code == cb::kInterveneNotSupported);
    CHECK(link.sent.empty());
}

TEST_CASE("app session: the run control reads the link's key interventions and sends intervene through the link") {
    caliper_host::AppRunControl rc;
    FakeLink link;
    const std::string text = R"({"points": [{"point": "blocks.0.attn", "kind": "module", "module": "blocks.0.attn",
        "head": null, "type": "Attention", "shape": null}], "active": []})";
    std::string err;
    REQUIRE(caliper_net::Json::parse(text.data(), text.size(), &link.ctl.interventions, &err));
    rc.set_link(&link);
    CHECK(rc.interventions_supported());
    const std::vector<cb::InterventionPoint> pts = rc.intervention_points();
    REQUIRE(pts.size() == 1);
    CHECK(pts[0].point == "blocks.0.attn");
    CHECK(rc.interventions().empty());
    cb::Intervention i;
    i.point = "blocks.0.attn";
    CHECK(rc.intervene_set(i).ok());
    CHECK(rc.intervene_clear("blocks.0.attn").ok());
    CHECK(rc.intervene_clear("").ok());
    REQUIRE(link.sent.size() == 3);
    CHECK(link.sent[0].op == "intervene");
    CHECK(json::parse(link.sent[0].value) == json{{"set", {{"point", "blocks.0.attn"}, {"op", "ablate"},
                                                           {"from_step", nullptr}, {"until_step", nullptr}}}});
    CHECK(json::parse(link.sent[1].value) == json{{"clear", "blocks.0.attn"}});
    CHECK(json::parse(link.sent[2].value) == json{{"clear_all", true}});
}

TEST_CASE("app session: the status bar and the settings say when the file still holds Allow all") {
    const fs::path root = caliper_test::unique_temp_path("caliper-app-session-allow-all");
    fs::create_directories(root / "app-data");
    cb::SessionOptions o;
    o.permissions_file = (root / "app-data" / "agent-permissions.json").string();
    cb::Session::Open opened = cb::Session::open((root / "ws").string(), o);
    REQUIRE(opened.error.ok());
    cb::Session& s = *opened.session;
    CHECK(caliper_host::allow_all_status(s).empty());
    CHECK(caliper_host::permission_save_note(s).empty());
    REQUIRE(s.set_agent_mode(cb::AgentPrincipal::chat, cb::AgentMode::allow_all).ok());
    CHECK(caliper_host::allow_all_status(s) == "allow all for side chat");
    REQUIRE(s.set_agent_mode(cb::AgentPrincipal::mcp, cb::AgentMode::allow_all).ok());
    CHECK(caliper_host::allow_all_status(s) == "allow all for side chat and MCP clients");
    // The person ends the chat's Allow all and the save fails: both places say
    // that the file still holds it.
    std::error_code ec;
    fs::remove(o.permissions_file + ".lock", ec);
    fs::create_directories(o.permissions_file + ".lock/keep");
    CHECK_FALSE(s.set_agent_mode(cb::AgentPrincipal::chat, cb::AgentMode::ask).ok());
    CHECK(caliper_host::allow_all_status(s) == "allow all for MCP clients  \xc2\xb7  allow all in the saved file for side chat");
    const std::string note = caliper_host::permission_save_note(s);
    CHECK(note.find("could not be saved") != std::string::npos);
    CHECK(note.find("The file still says Allow all for Side chat, which returns at the next launch.") != std::string::npos);
    CHECK(note.find("Choose the mode again to save it.") != std::string::npos);
    // Choosing the mode again once the save works clears both.
    fs::remove_all(o.permissions_file + ".lock", ec);
    REQUIRE(s.set_agent_mode(cb::AgentPrincipal::chat, cb::AgentMode::ask).ok());
    CHECK(caliper_host::allow_all_status(s) == "allow all for MCP clients");
    CHECK(caliper_host::permission_save_note(s).empty());
    // The person edits the file and leaves errors: the note names their count
    // and the first, and the file grants nothing, Allow all included.
    std::ofstream(o.permissions_file, std::ios::binary | std::ios::trunc)
        << R"({"version": 1, "extra": 1, "modes": {"mcp": "allow_all"},
              "rules": [{"agent": "claude", "command": "blueprint.open"}]})";
    fs::permissions(o.permissions_file, fs::perms::owner_read | fs::perms::owner_write, fs::perm_options::replace);
    CHECK(s.refresh_permissions());
    const std::string errors = caliper_host::permission_save_note(s);
    CHECK(errors.rfind("The agent permissions file has 2 errors, so it grants nothing until you fix them. "
                       "First error: Ignored the unknown field extra.",
                       0) == 0);
    CHECK(caliper_host::allow_all_status(s).empty());
    // A mode chosen while the file has errors is not saved. Once the person
    // fixes the file to another mode, the note still names the file's mode.
    CHECK(s.set_agent_mode(cb::AgentPrincipal::chat, cb::AgentMode::read_only).code == "permissions.read_failed");
    std::ofstream(o.permissions_file, std::ios::binary | std::ios::trunc)
        << R"({"version": 1, "modes": {"chat": "accept_edits"}})";
    CHECK(s.refresh_permissions());
    const std::string kept = caliper_host::permission_save_note(s);
    CHECK(kept.find("could not be saved") == std::string::npos);
    CHECK(kept.find("The file still says Accept edits for Side chat, which returns at the next launch.") !=
          std::string::npos);
    CHECK(kept.find("Choose the mode again to save it.") != std::string::npos);
    s.close();
    opened.session.reset();
    fs::remove_all(root, ec);
}

TEST_CASE("app session: the notice names what another writer changed in agent-permissions.json, and its buttons act") {
    using Notice = std::vector<std::pair<std::string, std::string>>;
    const fs::path root = caliper_test::unique_temp_path("caliper-app-session-notice");
    fs::create_directories(root / "app-data");
    cb::SessionOptions o;
    o.permissions_file = (root / "app-data" / "agent-permissions.json").string();
    auto write_by_hand = [&](const std::string& text) {
        std::ofstream(o.permissions_file, std::ios::binary | std::ios::trunc) << text;
        fs::permissions(o.permissions_file, fs::perms::owner_read | fs::perms::owner_write, fs::perm_options::replace);
    };
    auto file_rules = [&] { return cb::read_agent_permissions(o.permissions_file).file.rules; };
    cb::Session::Open opened = cb::Session::open((root / "ws").string(), o);
    REQUIRE(opened.error.ok());
    cb::Session& s = *opened.session;
    // The app's own save shows no notice.
    REQUIRE(s.set_agent_mode(cb::AgentPrincipal::chat, cb::AgentMode::accept_edits).ok());
    CHECK_FALSE(s.refresh_permissions());
    CHECK(caliper_host::permission_notice(s).empty());
    // A rule that another writer adds shows with Revoke, which removes it from the file.
    write_by_hand(R"({"version": 1, "modes": {"chat": "accept_edits"},
                      "rules": [{"agent": "opencode", "command": "panel.patch"}]})");
    CHECK(s.refresh_permissions());
    CHECK(caliper_host::permission_notice(s) == Notice{{"Always allow panel.patch for opencode", "Revoke"}});
    // A button acts only on the line that it showed.
    CHECK_FALSE(caliper_host::permission_notice_act(s, 0, "Always allow panel.create for opencode"));
    CHECK(caliper_host::permission_notice_act(s, 0, "Always allow panel.patch for opencode"));
    CHECK(file_rules().empty());
    CHECK(caliper_host::permission_notice(s).empty());
    CHECK_FALSE(s.refresh_permissions());
    // A switch to Allow all from outside shows with End, which sets Ask.
    write_by_hand(R"({"version": 1, "modes": {"chat": "allow_all", "mcp": "read_only"}})");
    CHECK(s.refresh_permissions());
    CHECK(caliper_host::permission_notice(s) ==
          Notice{{"Side chat: Allow all, was Accept edits", "End"}, {"MCP clients: Read only, was Ask", ""}});
    CHECK_FALSE(caliper_host::permission_notice_act(s, 1, "MCP clients: Read only, was Ask"));
    CHECK(caliper_host::permission_notice_act(s, 0, "Side chat: Allow all, was Accept edits"));
    CHECK(cb::read_agent_permissions(o.permissions_file).file.chat == cb::AgentMode::ask);
    CHECK(caliper_host::permission_notice(s) == Notice{{"MCP clients: Read only, was Ask", ""}});
    // Dismiss makes the file as read what the person knows; a removal then shows with no button.
    s.dismiss_permission_change();
    CHECK(caliper_host::permission_notice(s).empty());
    write_by_hand(R"({"version": 1, "modes": {"mcp": "read_only"},
                      "rules": [{"agent": "mcp", "command": "panel.patch"}]})");
    CHECK(s.refresh_permissions());
    s.dismiss_permission_change();
    write_by_hand(R"({"version": 1, "modes": {"mcp": "read_only"}})");
    CHECK(s.refresh_permissions());
    CHECK(caliper_host::permission_notice(s) == Notice{{"Removed: Always allow panel.patch for MCP clients", ""}});
    s.dismiss_permission_change();
    // An edit that the app's own save reads before any reload stays another
    // writer's change, and the person's own choice in that save shows none.
    write_by_hand(R"({"version": 1, "modes": {"mcp": "read_only"},
                      "rules": [{"agent": "claude", "command": "panel.patch"}]})");
    REQUIRE(s.set_agent_mode(cb::AgentPrincipal::mcp, cb::AgentMode::ask).ok());
    CHECK(caliper_host::permission_notice(s) == Notice{{"Always allow panel.patch for claude", "Revoke"}});
    s.dismiss_permission_change();
    // A rule for a command that can run Python code is no error of the file,
    // so the other rules apply, but it never applies: the notice and the
    // Settings note say so, and Revoke removes it.
    write_by_hand(R"({"version": 1, "rules": [{"agent": "claude", "command": "panel.patch"},
                                             {"agent": "claude", "command": "loader.run"}]})");
    CHECK(s.refresh_permissions());
    CHECK(s.permission_errors().count == 0);
    const std::string code_line =
        "Rule error: Always allow loader.run for claude never applies, because it can run Python";
    CHECK(caliper_host::permission_notice(s) == Notice{{code_line, "Revoke"}});
    CHECK(caliper_host::permission_save_note(s) ==
          "A rule of the agent permissions file has an error: Always allow loader.run for claude never applies, "
          "because no rule lets a Python loader or a run start run without a card. The other rules apply.");
    CHECK(caliper_host::permission_notice_act(s, 0, code_line));
    CHECK(file_rules() == std::vector<cb::AgentRule>{{"claude", "panel.patch"}});
    CHECK(caliper_host::permission_save_note(s).empty());
    write_by_hand(R"({"version": 1, "modes": {"mcp": "allow_all"},
                      "rules": [{"agent": "opencode", "command": "panel.patch"}]})");
    CHECK(s.refresh_permissions());
    CHECK(caliper_host::permission_notice(s) == Notice{{"MCP clients: Allow all, was Ask", "End"},
                                                       {"Always allow panel.patch for opencode", "Revoke"},
                                                       {"Removed: Always allow panel.patch for claude", ""}});
    // A change that the writer undoes before the person acts still shows,
    // with no End once the file no longer holds Allow all.
    write_by_hand(R"({"version": 1, "rules": [{"agent": "opencode", "command": "panel.patch"}]})");
    CHECK(s.refresh_permissions());
    const Notice before = caliper_host::permission_notice(s);
    CHECK(before == Notice{{"MCP clients: Allow all, was Ask", ""},
                           {"MCP clients: Ask, was Allow all", ""},
                           {"Always allow panel.patch for opencode", "Revoke"},
                           {"Removed: Always allow panel.patch for claude", ""}});
    CHECK_FALSE(caliper_host::permission_notice_act(s, 0, "MCP clients: Allow all, was Ask"));
    // A file with errors grants nothing and leaves the lines as they were,
    // with no Revoke while there is nothing to revoke.
    write_by_hand(R"({"version": 1, "extra": 1})");
    CHECK(s.refresh_permissions());
    CHECK(s.saved_agent_rules().empty());
    CHECK(caliper_host::permission_notice(s) == Notice{{"MCP clients: Allow all, was Ask", ""},
                                                       {"MCP clients: Ask, was Allow all", ""},
                                                       {"Always allow panel.patch for opencode", ""},
                                                       {"Removed: Always allow panel.patch for claude", ""}});
    // Fixed again, the lines come back with Revoke.
    write_by_hand(R"({"version": 1, "rules": [{"agent": "opencode", "command": "panel.patch"}]})");
    CHECK(s.refresh_permissions());
    CHECK(caliper_host::permission_notice(s) == before);
    s.close();
    opened.session.reset();
    std::error_code ec;
    fs::remove_all(root, ec);
}

TEST_CASE("app session: structured intervention fields survive both adapters") {
    caliper_host::AppRunControl control;
    FakeLink link;
    control.set_link(&link);
    const json specification{{"point","layers.0.mlp_out"},{"kind","clamp"},{"feature",3},{"value",-.5},
                             {"positions",{1}},{"dictionary","fixture"}};
    json entry = specification;
    entry.update(json{{"op","clamp"},{"from_step",nullptr},{"until_step",nullptr},
                      {"since_step",12},{"state","active"}});
    const auto metadata = json{{"points",json::array()},{"active",json::array({entry})}}.dump();
    std::string error;
    REQUIRE(caliper_net::Json::parse(metadata.data(),metadata.size(),&link.ctl.interventions,&error));
    const auto list = control.interventions();
    REQUIRE(list.size() == 1);
    CHECK(list[0].specification == entry);
    CHECK_FALSE(control.intervene_set(list[0]));
    REQUIRE(link.sent.size() == 1);
    const auto sent = json::parse(link.sent[0].value).at("set");
    for (auto it = specification.begin(); it != specification.end(); ++it) CHECK(sent[it.key()] == it.value());
    CHECK_FALSE(sent.contains("state"));
    CHECK_FALSE(sent.contains("since_step"));
}

TEST_CASE("app session: intervention discriminators survive the attached route") {
    TempDir temp("intervention-discriminators");
    FakeLink link;
    const auto records = caliper_test::intervention_records();
    link.ctl.interventions = caliper_test::intervention_controls(records).interventions;
    caliper_host::AppRunControl control(&link);
    auto opened = cb::Session::open(temp.str("workspace"));
    REQUIRE(opened.session);
    opened.session->set_run_control(&control);
    const auto interventions = caliper_test::check_intervention_records(control, *opened.session, records);
    for (const auto& intervention : interventions) REQUIRE(control.intervene_set(intervention).ok());
    REQUIRE(link.sent.size() == interventions.size());
    for (std::size_t index = 0; index < link.sent.size(); ++index) {
        CHECK(link.sent[index].op == "intervene");
        CHECK(json::parse(link.sent[index].value).at("set") == cb::intervention_set_spec(interventions[index]));
    }
}
