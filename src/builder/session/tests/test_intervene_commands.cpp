// Tests of the intervention commands (intervene_commands.h,
// design/gpu-programs.md, Intervention Commands): the session binds all four;
// intervene.points and intervene.list give the script's points and
// interventions in the table's form; intervene.set and intervene.clear check
// the request, send it through the run control and say it is pending; the
// refusals carry their codes; and the effect run asks an agent with the rule
// key of the point.
#include "helpers.h"

#include <caliper_builder/commands/command_table.h>
#include <caliper_builder/commands/journal.h>
#include <caliper_builder/commands/permissions.h>
#include <caliper_builder/session/intervene_commands.h>
#include <caliper_builder/session/session.h>

#include <chrono>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>

#include <doctest/doctest.h>

using namespace caliper_builder;
using namespace session_test;
using nlohmann::json;

namespace {

struct PlainRun final : RunControl {
    RunState state() override { return {}; }
    Error set_param(const std::string&, const nlohmann::json&) override { return {}; }
    Error run_action(const std::string&) override { return {}; }
    Error pause(RunPauseOp, std::int64_t) override { return {}; }
};

// A run control with interventions that records what it sends.
struct FakeRun final : RunControl {
    RunState run;
    bool supported = true;
    std::vector<InterventionPoint> pts;
    std::vector<Intervention> ivs;
    std::vector<Intervention> sets;
    std::vector<std::string> clears;
    Error answer;
    std::vector<json> interpretations;
    std::vector<EvalBinaryPayload> binary_payloads;
    std::map<std::uint32_t, std::string> interpretation_methods;

    RunState state() override { return run; }
    Error set_param(const std::string&, const json&) override { return {}; }
    Error run_action(const std::string&) override { return {}; }
    Error pause(RunPauseOp, std::int64_t) override { return {}; }
    bool interventions_supported() override { return supported; }
    std::vector<InterventionPoint> intervention_points() override { return pts; }
    std::vector<Intervention> interventions() override { return ivs; }
    Error intervene_set(const Intervention& i) override {
        sets.push_back(i);
        return answer;
    }
    Error intervene_clear(const std::string& point) override {
        clears.push_back(point);
        return answer;
    }
    CommandOutput interpret(const std::string& method, const json& params, std::uint32_t request) override {
        if (!request) {
            interpretations.push_back(params);
            request = static_cast<std::uint32_t>(interpretations.size());
            interpretation_methods[request] = method;
        }
        const auto found = interpretation_methods.find(request);
        if (found == interpretation_methods.end() || found->second != method)
            return CommandOutput::fail(Error("interpret.unknown_request", "No matching request is retained."));
        return CommandOutput::ok({{"request_id", request}, {"pending", true}, {"result", nullptr}});
    }
    CommandOutput interpret_with_binary(
        const std::string& method,
        const json& params,
        std::uint32_t request,
        const EvalBinaryPayload& payload) override {
        binary_payloads.push_back(payload);
        return interpret(method, params, request);
    }
};

InterventionPoint point(const std::string& module, std::optional<std::int64_t> head = std::nullopt) {
    InterventionPoint p;
    p.module = module;
    p.type = head ? "Attention" : "Linear";
    if (head) {
        p.point = module + "#" + std::to_string(*head);
        p.kind = "head";
        p.head = head;
    } else {
        p.point = module;
        p.shape = std::vector<std::int64_t>{8, 64, 128};
    }
    return p;
}

FakeRun training() {
    FakeRun f;
    f.run.attached = true;
    f.run.script = "train.py";
    f.run.control = true;
    f.run.state = "running";
    f.run.step = 1200;
    f.pts = {point("blocks.0.attn"), point("blocks.0.attn", 0), point("blocks.0.attn", 1), point("blocks.0.mlp"),
             point("head")};
    Intervention active;
    active.point = "blocks.0.attn#1";
    active.since_step = 1201;
    active.state = "active";
    Intervention ended;
    ended.point = "head";
    ended.from_step = 10;
    ended.until_step = 20;
    ended.since_step = 10;
    ended.state = "ended";
    f.ivs = {active, ended};
    return f;
}

}  // namespace

TEST_CASE("interventions: the session binds the four commands") {
    auto s = open_session(fresh_dir("intervene_bound") + "/workspace");
    for (const char* name : {"intervene.points", "intervene.set", "intervene.clear", "intervene.list"}) {
        const CommandDescriptor* d = find_command_descriptor(name);
        REQUIRE(d);
        CAPTURE(name);
        const auto r = invoke(*s, name, d->examples.front());
        CHECK((r.ok || r.error.code != "command.not_bound"));
        CHECK(r.error.code == "command.not_available");   // no run control
    }
}

TEST_CASE("interventions: a run control without them has no points and refuses a change") {
    PlainRun run;
    CHECK_FALSE(run.interventions_supported());
    CHECK(run.intervention_points().empty());
    CHECK(run.interventions().empty());
    Intervention i;
    i.point = "blocks.0.attn#3";
    CHECK(run.intervene_set(i).code == "command.not_available");
    CHECK(run.intervene_clear("blocks.0.attn#3").code == "command.not_available");
}

#ifndef _WIN32

TEST_CASE("interventions: intervene.points and intervene.list read the script's state in the table's form") {
    auto s = open_session(fresh_dir("intervene_read") + "/workspace");
    FakeRun fake = training();
    s->set_run_control(&fake);

    const json all = ok(*s, "intervene.points");
    CHECK(all["step"] == 1200);
    REQUIRE(all["points"].size() == 5);
    CHECK(all["points"][0] == json{{"point", "blocks.0.attn"},
                                   {"kind", "module"},
                                   {"module", "blocks.0.attn"},
                                   {"head", nullptr},
                                   {"type", "Linear"},
                                   {"shape", {8, 64, 128}}});
    CHECK(all["points"][2] == json{{"point", "blocks.0.attn#1"},
                                   {"kind", "head"},
                                   {"module", "blocks.0.attn"},
                                   {"head", 1},
                                   {"type", "Attention"},
                                   {"shape", nullptr}});
    const json some = ok(*s, "intervene.points", {{"match", "blocks.*#?"}});
    CHECK(some["points"].size() == 2);
    CHECK(ok(*s, "intervene.points", {{"match", "*.mlp"}})["points"].size() == 1);
    CHECK(ok(*s, "intervene.points", {{"match", "nothing*"}})["points"].empty());

    const json list = ok(*s, "intervene.list", json::object(), CommandOrigin::mcp);   // a read
    REQUIRE(list["interventions"].size() == 2);
    CHECK(list["interventions"][0] == json{{"point", "blocks.0.attn#1"},
                                           {"op", "ablate"},
                                           {"from_step", nullptr},
                                           {"until_step", nullptr},
                                           {"since_step", 1201},
                                           {"state", "active"}});
    CHECK(list["interventions"][1]["state"] == "ended");

    // Without a script, or a script without interventions.
    fake.run.attached = false;
    CHECK(err(*s, "intervene.points") == kRunNotAttached);
    fake.run.attached = true;
    fake.supported = false;
    CHECK(err(*s, "intervene.list") == kInterveneNotSupported);
    CHECK(err(*s, "intervene.set", {{"point", "head"}, {"op", "ablate"}}) == kInterveneNotSupported);
    CHECK(fake.sets.empty());
    s->set_run_control(nullptr);
}

TEST_CASE("interventions: intervene.set checks the op, the point and the range, and says it is pending") {
    auto s = open_session(fresh_dir("intervene_set") + "/workspace");
    FakeRun fake = training();
    s->set_run_control(&fake);

    const json r = ok(*s, "intervene.set", {{"point", "blocks.0.attn#0"}, {"op", "ablate"}});
    CHECK(r == json{{"point", "blocks.0.attn#0"}, {"op", "ablate"}, {"pending", true}});
    REQUIRE(fake.sets.size() == 1);
    CHECK(fake.sets[0].point == "blocks.0.attn#0");
    CHECK(fake.sets[0].op == "ablate");
    CHECK_FALSE(fake.sets[0].from_step);
    CHECK_FALSE(fake.sets[0].until_step);

    ok(*s, "intervene.set", {{"point", "head"}, {"op", "ablate"}, {"from_step", 1300}, {"until_step", 1400}});
    REQUIRE(fake.sets.size() == 2);
    CHECK(fake.sets[1].from_step == 1300);
    CHECK(fake.sets[1].until_step == 1400);

    for (const char* op : {"steer"})
        CHECK(err(*s, "intervene.set", {{"point", "head"}, {"op", op}}) == kInterveneOpReserved);
    CHECK(err(*s, "intervene.set", {{"point", "blocks.9"}, {"op", "ablate"}}) == kInterveneUnknownPoint);
    CHECK(err(*s, "intervene.set", {{"point", "head"}, {"op", "ablate"}, {"from_step", 1500}, {"until_step", 1500}}) ==
          kInterveneBadRange);
    CHECK(err(*s, "intervene.set", {{"point", "head"}, {"op", "ablate"}, {"until_step", 1201}}) == kInterveneBadRange);
    CHECK(fake.sets.size() == 2);

    // Before the script lists its points, the script decides.
    fake.pts.clear();
    ok(*s, "intervene.set", {{"point", "blocks.9"}, {"op", "ablate"}});
    CHECK(fake.sets.size() == 3);

    // A connection without control, and a refusal of the run control.
    fake.run.control = false;
    fake.run.why_not = "The hub does not forward controls.";
    const CommandResult no = invoke(*s, "intervene.set", {{"point", "head"}, {"op", "ablate"}});
    CHECK(no.error.code == kRunControlNotAllowed);
    CHECK(no.error.message == "The hub does not forward controls.");
    fake.run.control = true;
    fake.answer = Error(kRunRefused, "too many controls wait to be sent");
    CHECK(err(*s, "intervene.set", {{"point", "head"}, {"op", "ablate"}}) == kRunRefused);
    s->set_run_control(nullptr);
}

TEST_CASE("interventions: intervene.clear names the points it clears, one or all") {
    auto s = open_session(fresh_dir("intervene_clear") + "/workspace");
    FakeRun fake = training();
    s->set_run_control(&fake);

    CHECK(ok(*s, "intervene.clear", {{"point", "blocks.0.attn#1"}}) ==
          json{{"cleared", {"blocks.0.attn#1"}}, {"pending", true}});
    CHECK(ok(*s, "intervene.clear", {{"point", "blocks.0.mlp"}})["cleared"].empty());
    // an ended intervention is not cleared again
    CHECK(ok(*s, "intervene.clear", {{"all", true}})["cleared"] == json{"blocks.0.attn#1"});
    CHECK(fake.clears == std::vector<std::string>{"blocks.0.attn#1", "blocks.0.mlp", ""});

    CHECK(err(*s, "intervene.clear") == "command.invalid_args");
    CHECK(err(*s, "intervene.clear", {{"point", "head"}, {"all", true}}) == "command.invalid_args");
    CHECK(err(*s, "intervene.clear", {{"point", "blocks.9"}}) == kInterveneUnknownPoint);
    CHECK(fake.clears.size() == 3);
    s->set_run_control(nullptr);
}

TEST_CASE("interventions: the effect run asks an agent, with a rule key for one point") {
    auto s = open_session(fresh_dir("intervene_policy") + "/workspace");
    FakeRun fake = training();
    s->set_run_control(&fake);
    const json args{{"point", "blocks.0.attn#0"}, {"op", "ablate"}};
    CHECK(err(*s, "intervene.set", args, CommandOrigin::mcp) == "command.needs_approval");
    CHECK(err(*s, "intervene.clear", {{"all", true}}, CommandOrigin::agent) == "command.needs_approval");
    CHECK(fake.sets.empty());
    CHECK(fake.clears.empty());
    // the reads run for an agent
    ok(*s, "intervene.points", json::object(), CommandOrigin::agent);
    ok(*s, "intervene.list", json::object(), CommandOrigin::mcp);

    CommandInvocation inv;
    inv.name = "intervene.set";
    inv.args = args;
    CHECK(permission_rule_key(inv) == "intervene.set:blocks.0.attn#0");
    s->set_run_control(nullptr);
}

#endif

TEST_CASE("interpretation: every command binds with bounded schema and correct effects") {
    auto session = open_session(fresh_dir("interpret_bound") + "/workspace");
    for (const char* name : {"feature.dictionary", "feature.show", "feature.examples", "trace.run", "trace.status", "trace.read", "patch.sweep", "trace.validate", "run.eval"}) {
        CAPTURE(name);
        const auto* descriptor = find_command_descriptor(name);
        REQUIRE(descriptor);
        CHECK(descriptor->effect == (std::string(name) == "trace.run" || std::string(name) == "patch.sweep" || std::string(name) == "trace.validate" ? CommandEffect::run : CommandEffect::read));
        CHECK(descriptor->frame_thread);
        auto result = invoke(*session, name, descriptor->examples.front());
        CHECK_FALSE(result.ok);
        CHECK(result.error.code == "interpret.unsupported");
    }
    CHECK(err(*session, "trace.read", {{"node_limit", 257}}) == "command.invalid_args");
    CHECK(err(*session, "feature.examples", {{"layer", 0}, {"feature", 0}, {"limit", 17}}) == "command.invalid_args");
    CHECK(err(*session, "trace.run", {{"prompt", "x"}, {"max_nodes", true}}) == "command.invalid_args");
}

TEST_CASE("interpretation: invalid prompt bytes stop before the run transport") {
    auto session = open_session(fresh_dir("interpret_bytes") + "/workspace");
    auto run = training();
    session->set_run_control(&run);
    std::string multibyte;
    for (unsigned i = 0; i < 2048; ++i) multibyte += "\xc3\xa9";
    CHECK(ok(*session, "trace.run", {{"prompt", multibyte}})["pending"] == true);
    REQUIRE(run.interpretations.size() == 1);
    for (const auto& prompt : {std::string("a\0b", 3), multibyte + "\xc3\xa9", std::string("\xc3\x28", 2)}) {
        const auto result = invoke(*session, "trace.run", {{"prompt", prompt}});
        CHECK_FALSE(result.ok);
        CHECK(result.error.code == "command.invalid_args");
        CHECK(result.error.message.size() <= 1024);
        CHECK(run.interpretations.size() == 1);
    }
    session->set_run_control(nullptr);
}

TEST_CASE("interventions: all supported kinds retain their fields and reject incompatible fields") {
    auto session = open_session(fresh_dir("intervene_m8") + "/workspace");
    auto run = training();
    run.pts.clear();
    session->set_run_control(&run);
    std::vector<json> specifications = {
        {{"point","layers.0.mlp"},{"kind","ablate"}},
        {{"point","layers.0.mlp_out"},{"kind","add"},{"vector",{1.,-1.}},{"coefficient",.5}},
        {{"point","layers.0.mlp_out"},{"kind","scale"},{"feature",0},{"multiplier",2.},{"positions",{0,1}},{"dictionary","fixture"}},
        {{"point","layers.0.mlp_out"},{"kind","clamp"},{"feature",0},{"value",0.}},
        {{"point","layers.0.mlp_out"},{"kind","patch"},{"source_prompt","AB"},{"source_position",1}}};
    for (const auto& spec : specifications) {
        ok(*session,"intervene.set",spec);
        CHECK(run.sets.back().specification == spec);
        const auto sent = intervention_set_spec(run.sets.back());
        CHECK(sent["kind"] == spec["kind"]);
        CHECK(sent["op"] == spec["kind"]);
        CHECK_FALSE(check_intervention_spec(sent,"args"));
    }
    auto invalid = specifications[1];
    invalid["positions"] = {0,0};
    CHECK(err(*session,"intervene.set",invalid) == "command.invalid_args");
    invalid = specifications[3]; invalid["value"] = true;
    CHECK(err(*session,"intervene.set",invalid) == "command.invalid_args");
    invalid = specifications[4]; invalid["source_prompt"] = std::string(4097,'x');
    CHECK(err(*session,"intervene.set",invalid) == "command.invalid_args");
    invalid = specifications[1]; invalid["op"] = "scale";
    CHECK(err(*session,"intervene.set",invalid) == "command.invalid_args");
    CHECK(run.sets.size() == 5);
    CHECK(err(*session,"patch.sweep",{{"clean_prompt","A"}},CommandOrigin::ui) == "command.invalid_args");
    CHECK(err(*session,"patch.sweep",{{"request_id",1}},CommandOrigin::mcp) == "interpret.unknown_request");
    CHECK(err(*session,"trace.validate",json::object(),CommandOrigin::agent) == "command.needs_approval");
    session->set_run_control(nullptr);
}

TEST_CASE("interventions: command handlers refuse null discriminator fields") {
    auto run = training();
    run.pts.clear();
    const auto* descriptor = find_command_descriptor("intervene.set");
    REQUIRE(descriptor);
    for (const bool null_kind : {false, true}) {
        CommandInvocation request;
        request.name = "intervene.set";
        request.args = {{"point", "layers.0.mlp_out"}, {"feature", 0}, {"value", 0.},
                        {"kind", null_kind ? json() : json("clamp")},
                        {"op", null_kind ? json("clamp") : json()}};
        const auto result = intervene_command(CommandContext{request, *descriptor}, &run);
        CHECK(result.error.code == "command.invalid_args");
        CHECK(run.sets.empty());
    }
}

TEST_CASE("interpretation: one approval admits a request and polling cannot submit work") {
    auto session = open_session(fresh_dir("interpret_poll") + "/workspace");
    auto run = training();
    session->set_run_control(&run);
    const auto requested = invoke(*session, "trace.run", {{"prompt", "fixture"}}, CommandOrigin::mcp);
    REQUIRE(requested.error.code == "command.needs_approval");
    CHECK(run.interpretations.empty());
    const auto approved = session->registry().approve(requested.approval);
    REQUIRE(approved.ok);
    REQUIRE(run.interpretations.size() == 1);
    const auto id = approved.result["request_id"];
    CHECK(ok(*session, "trace.run", {{"request_id", id}}, CommandOrigin::mcp)["pending"] == true);
    CHECK(ok(*session, "trace.run", {{"request_id", id}}, CommandOrigin::agent)["pending"] == true);
    CHECK(session->registry().pending_approvals().empty());
    CHECK(run.interpretations.size() == 1);
    CHECK(err(*session, "trace.run", {{"request_id", 99}}, CommandOrigin::mcp) == "interpret.unknown_request");
    CHECK(err(*session, "trace.validate", {{"request_id", id}}, CommandOrigin::mcp) == "interpret.unknown_request");
    const auto mixed = invoke(*session, "trace.run", {{"request_id", id}, {"prompt", "new"}}, CommandOrigin::mcp);
    REQUIRE(mixed.error.code == "command.needs_approval");
    CHECK(session->registry().approve(mixed.approval).error.code == "command.invalid_args");
    CHECK(err(*session, "trace.run", {{"request_id", 0}, {"prompt", "new"}}, CommandOrigin::mcp) == "command.invalid_args");
    CHECK(err(*session, "trace.run", {{"prompt", "new"}}, CommandOrigin::mcp) == "command.needs_approval");
    CHECK(run.interpretations.size() == 1);
    auto other = training();
    session->set_run_control(&other);
    CHECK(err(*session, "trace.run", {{"request_id", id}}, CommandOrigin::mcp) == "interpret.unknown_request");
    CHECK(other.interpretations.empty());
    REQUIRE(session->set_agent_mode(AgentPrincipal::mcp, AgentMode::read_only).ok());
    CHECK(err(*session, "trace.run", {{"request_id", id}}, CommandOrigin::mcp) == "command.denied");
    session->set_run_control(nullptr);
}


TEST_CASE("interpretation: trace settings reach the transport with unified limits") {
    auto session = open_session(fresh_dir("reference_trace") + "/workspace");
    FakeRun run = training();
    session->set_run_control(&run);
    const json params{{"prompt", "Fact: the capital of the state containing Dallas is"},
        {"max_targets", 5000}, {"max_nodes", 8192},
        {"max_edges", 262144}, {"max_n_logits", 10}, {"desired_logit_prob", 0.95},
        {"node_threshold", 0.7}, {"edge_threshold", 0.9}, {"batch_size", 512}, {"update_interval", 4}};
    CHECK(ok(*session, "trace.run", params)["pending"] == true);
    REQUIRE(run.interpretations.size() == 1);
    CHECK(run.interpretations.back() == params);
    auto with_profile = params;
    with_profile["profile"] = "caliper";
    CHECK(err(*session, "trace.run", with_profile) == "command.invalid_args");
    for (const auto* field : {"max_n_logits", "batch_size", "update_interval"}) {
        auto malformed = params;
        malformed[field] = 4.0;
        CHECK(err(*session, "trace.run", malformed) == "command.invalid_args");
    }
    auto automatic = params;
    automatic["batch_size"] = nullptr;
    CHECK(ok(*session, "trace.run", automatic)["pending"] == true);
    CHECK(run.interpretations.back() == automatic);
    CHECK(ok(*session, "trace.read", {{"node_offset", 8192}, {"edge_offset", 262144},
                                     {"node_limit", 256}, {"edge_limit", 256}})["pending"] == true);
    CHECK(err(*session, "trace.read", {{"edge_limit", 257}}) == "command.invalid_args");
    session->set_run_control(nullptr);
}

TEST_CASE("interpretation: run.eval encodes float32 chunks, validates inputs, and runs without approval cards") {
    auto session = open_session(fresh_dir("run_eval") + "/workspace");
    FakeRun run = training();
    run.run.control = false;  // Read-only stream still allows run.eval.
    session->set_run_control(&run);

    // MCP origin succeeds immediately with zero review cards, even in AgentMode::read_only.
    {
        const json args = {{"shape", {1, 1, 2, 2}}, {"values", {0.0, 0.5, 0.5, 1.0}}};
        const CommandResult r = invoke(*session, "run.eval", args, CommandOrigin::mcp);
        REQUIRE_MESSAGE(r.ok, r.error.code << ": " << r.error.message);
        CHECK(session->registry().pending_approvals().empty());
        CHECK(r.result["pending"] == true);
        REQUIRE(run.interpretations.size() == 1);
        CHECK(run.interpretations.back()["shape"] == json::array({1, 1, 2, 2}));
        REQUIRE(run.interpretations.back()["data_b64"].is_array());
        REQUIRE(run.interpretations.back()["data_b64"].size() == 1);
        // Little-endian IEEE-754 float32 for [0.0, 0.5, 0.5, 1.0]:
        // 00 00 00 00 | 00 00 00 3f | 00 00 00 3f | 00 00 80 3f -> base64 "AAAAAAAAAD8AAAA/AACAPw==".
        CHECK(run.interpretations.back()["data_b64"][0] == "AAAAAAAAAD8AAAA/AACAPw==");

        // Poll retained request_id without submitting new work.
        const auto id = r.result["request_id"];
        const CommandResult polled = invoke(*session, "run.eval", {{"request_id", id}}, CommandOrigin::mcp);
        REQUIRE(polled.ok);
        CHECK(polled.result["request_id"] == id);
        CHECK(run.interpretations.size() == 1);
    }

    // AgentMode::read_only still admits run.eval for MCP.
    REQUIRE(session->set_agent_mode(AgentPrincipal::mcp, AgentMode::read_only).ok());
    {
        const CommandResult r = invoke(*session, "run.eval", {{"values", {1.0, 2.0, 3.0}}}, CommandOrigin::mcp);
        REQUIRE_MESSAGE(r.ok, r.error.code << ": " << r.error.message);
        CHECK(session->registry().pending_approvals().empty());
        REQUIRE(run.interpretations.size() == 2);
        // Omitted shape defaults to [values.size()].
        CHECK(run.interpretations.back()["shape"] == json::array({3}));
    }

    // UI piece origin (CommandOrigin::agent, client = "piece") runs with zero review cards.
    {
        CommandInvocation inv;
        inv.name = "run.eval";
        inv.args = {{"shape", {1, 1, 28, 28}}, {"values", json::array()}};
        for (int i = 0; i < 784; ++i) inv.args["values"].push_back(static_cast<double>(i) / 784.0);
        inv.origin = CommandOrigin::agent;
        inv.client = "piece";
        const CommandResult r = session->registry().invoke(inv);
        REQUIRE_MESSAGE(r.ok, r.error.code << ": " << r.error.message);
        CHECK(session->registry().pending_approvals().empty());
        REQUIRE(run.interpretations.size() == 3);
        const auto& chunks = run.interpretations.back()["data_b64"];
        REQUIRE(chunks.size() == 2);
        CHECK(chunks[0].get<std::string>().size() == 4096);
        CHECK(chunks[1].get<std::string>().size() == 88);
    }

    // Max size (16,384 floats) packs into exactly 22 chunks <= 4,096 chars each.
    {
        json values = json::array();
        for (int i = 0; i < 16384; ++i) values.push_back(0.25);
        const CommandResult r = invoke(*session, "run.eval", {{"shape", {1, 1, 128, 128}}, {"values", values}},
                                       CommandOrigin::mcp);
        REQUIRE_MESSAGE(r.ok, r.error.code << ": " << r.error.message);
        REQUIRE(run.interpretations.size() == 4);
        const auto& chunks = run.interpretations.back()["data_b64"];
        REQUIRE(chunks.size() == 22);
        for (const auto& c : chunks) CHECK(c.get<std::string>().size() <= 4096);
    }

    // Invalid requests stop before the transport with command.invalid_args.
    CHECK(err(*session, "run.eval", json::object(), CommandOrigin::mcp) == "command.invalid_args");
    CHECK(err(*session, "run.eval", {{"values", json::array()}}, CommandOrigin::mcp) == "command.invalid_args");
    CHECK(err(*session, "run.eval", {{"shape", {2, 2}}, {"values", {1.0, 2.0, 3.0}}}, CommandOrigin::mcp) ==
          "command.invalid_args");
    CHECK(err(*session, "run.eval", {{"shape", {1, 1, 1, 1, 1, 1, 1, 1, 1}}, {"values", {1.0}}}, CommandOrigin::mcp) ==
          "command.invalid_args");
    CHECK(err(*session, "run.eval", {{"shape", {1.0, 2.0}}, {"values", {1.0, 2.0}}}, CommandOrigin::mcp) ==
          "command.invalid_args");
    CHECK(err(*session, "run.eval", {{"values", {1e300}}}, CommandOrigin::mcp) == "command.invalid_args");
    CHECK(err(*session, "run.eval", {{"request_id", 1}, {"values", {1.0}}}, CommandOrigin::mcp) ==
          "command.invalid_args");
    {
        // Inputs above 16,384 elements route through binary section "input" up to 4,194,304.
        json large_vals = json::array();
        for (int i = 0; i < 16385; ++i) large_vals.push_back(0.0);
        const CommandResult r = invoke(*session, "run.eval", {{"values", large_vals}}, CommandOrigin::mcp);
        REQUIRE_MESSAGE(r.ok, r.error.code << ": " << r.error.message);
        REQUIRE(run.interpretations.size() == 5);
        CHECK(run.interpretations.back()["section"] == "input");
        REQUIRE(run.binary_payloads.size() == 1);
        CHECK(run.binary_payloads.back().bytes->size() == 16385u * 4u);
    }
    CHECK(run.interpretations.size() == 5);

    // A scores request keeps reply, tag and expand in the wire parameters beside its payload.
    {
        const json expand = {{"occlude", {{"size", 1}, {"stride", 1}, {"fill", -0.5}}}};
        const CommandResult r = invoke(*session, "run.eval",
            {{"shape", {1, 1, 2, 2}}, {"values", {0.0, 0.5, 0.5, 1.0}}, {"reply", "scores"}, {"tag", 16777215},
             {"expand", expand}}, CommandOrigin::mcp);
        REQUIRE_MESSAGE(r.ok, r.error.code << ": " << r.error.message);
        REQUIRE(run.interpretations.size() == 6);
        const json& sent = run.interpretations.back();
        CHECK(sent["reply"] == "scores");
        CHECK(sent["tag"] == 16777215);
        CHECK(sent["expand"] == expand);
        CHECK(sent["data_b64"][0] == "AAAAAAAAAD8AAAA/AACAPw==");
    }
    CHECK(err(*session, "run.eval", {{"values", {1.0}}, {"reply", "logits"}}, CommandOrigin::mcp) ==
          "command.invalid_args");
    CHECK(err(*session, "run.eval", {{"values", {1.0}}, {"tag", 1}}, CommandOrigin::mcp) == "command.invalid_args");
    CHECK(err(*session, "run.eval", {{"values", {1.0}}, {"reply", "full"}, {"expand", {{"occlude", json::object()}}}},
              CommandOrigin::mcp) == "command.invalid_args");
    CHECK(err(*session, "run.eval", {{"values", {1.0}}, {"reply", "scores"}, {"tag", 16777216}}, CommandOrigin::mcp) ==
          "command.invalid_args");
    CHECK(err(*session, "run.eval", {{"values", {1.0}}, {"reply", "scores"}, {"expand", {1, 2}}}, CommandOrigin::mcp) ==
          "command.invalid_args");
    {
        // A scores reply above 4,096 rows is refused before the transport, by its row count.
        json dx = json::array(), dy = json::array();
        for (int i = 0; i < 64; ++i) {
            dx.push_back(i);
            dy.push_back(i);
        }
        const json args = {{"shape", {1, 1, 2, 2}}, {"values", {0.0, 0.5, 0.5, 1.0}}, {"reply", "scores"},
                           {"expand", {{"affine", {{"dx", dx}, {"dy", dy}, {"angles", {0}}, {"fill", 0}}}}}};
        const CommandResult r = invoke(*session, "run.eval", args, CommandOrigin::mcp);
        REQUIRE_FALSE(r.ok);
        CHECK(r.error.code == "command.invalid_args");
        CHECK(r.error.message == "This evaluation asks for 4,097 rows. The limit is 4,096.");
    }
    CHECK(run.interpretations.size() == 6);
    session->set_run_control(nullptr);
}

TEST_CASE("interpretation: run.eval sends the key of a scores request and refuses a key that names no view") {
    auto session = open_session(fresh_dir("run_eval_key") + "/workspace");
    FakeRun run = training();
    session->set_run_control(&run);
    const json values = {0.0, 0.5, 0.5, 1.0};
    auto scores = [&](json key) {
        json args = {{"shape", {1, 1, 2, 2}}, {"values", values}, {"reply", "scores"}, {"tag", 3}};
        if (!key.is_null()) args["key"] = std::move(key);
        return args;
    };
    // eval.reply.<key> fills the 63 bytes of a view name with a key of 52 bytes.
    const std::string longest(52, 'k');
    for (const std::string key : {std::string("scan"), std::string("_Az09.-_"), longest}) {
        const CommandResult r = invoke(*session, "run.eval", scores(key), CommandOrigin::mcp);
        REQUIRE_MESSAGE(r.ok, key << ": " << r.error.code << ": " << r.error.message);
        CHECK(run.interpretations.back()["key"] == key);
        CHECK(run.interpretations.back()["reply"] == "scores");
        CHECK(run.interpretations.back()["tag"] == 3);
    }
    // A request without a key, or with a null key, sends none, as before keys.
    REQUIRE(invoke(*session, "run.eval", scores(json()), CommandOrigin::mcp).ok);
    CHECK_FALSE(run.interpretations.back().contains("key"));
    json null_key = scores(json());
    null_key["key"] = nullptr;
    REQUIRE(invoke(*session, "run.eval", null_key, CommandOrigin::mcp).ok);
    CHECK_FALSE(run.interpretations.back().contains("key"));
    REQUIRE(run.interpretations.size() == 5);

    auto refusal = [&](const json& args) {
        const CommandResult r = invoke(*session, "run.eval", args, CommandOrigin::mcp);
        return r.ok ? std::string("sent") : r.error.code + " at " + r.error.where;
    };
    const std::string refused = "command.invalid_args at args.key";
    CHECK(refusal({{"values", values}, {"key", "scan"}}) == refused);
    CHECK(refusal({{"values", values}, {"reply", "full"}, {"key", "scan"}}) == refused);
    CHECK(refusal(scores(longest + "k")) == refused);
    // An empty key is refused too: it never joins the requester without a key, which Draw's full form is.
    for (const char* key : {"", ".scan", "-scan", "a b", "a/b", "\xc3\xa9"}) CHECK(refusal(scores(key)) == refused);
    CHECK(refusal(scores(1)) == refused);
    CHECK(run.interpretations.size() == 5);
    session->set_run_control(nullptr);
}

TEST_CASE("interpretation: full occlusion requires an owned single-image request") {
    FakeRun run = training();
    CommandDescriptor descriptor;
    CommandInvocation invocation;
    invocation.name = "run.eval";
    invocation.args = {{"values", {0, 1, 2, 3}}, {"shape", {1, 1, 2, 2}}, {"reply", "full"},
                       {"tag", 12}, {"expand", {{"occlude", {{"size", 1}, {"stride", 1}, {"fill", 0}}}}}};
    const CommandContext context{invocation, descriptor};
    CHECK(interpretation_command(context, &run).error.code == "command.invalid_args");
    invocation.evaluation_owner = "stroke";
    CHECK(interpretation_command(context, &run).error.code == "command.invalid_args");

    invocation.evaluation_id = std::string(32, 'a');
    REQUIRE(interpretation_command(context, &run).error.ok());
    REQUIRE(run.interpretations.size() == 1);
    CHECK(run.interpretations.back().at("eval_id") == invocation.evaluation_id);
    CHECK(run.interpretations.back().at("key").get<std::string>().size() == 52);
    CHECK(run.interpretations.back().at("expand") == invocation.args.at("expand"));
    CHECK(run.interpretations.back().at("tag") == 12);

    invocation.evaluation_id = std::string(32, 'A');
    CHECK(interpretation_command(context, &run).error.code == "command.invalid_args");
    invocation.evaluation_id = std::string(32, 'a');
    invocation.parent_evaluation = std::string(32, 'b');
    CHECK(interpretation_command(context, &run).error.code == "command.invalid_args");
    invocation.parent_evaluation.clear();

    invocation.args["shape"] = {2, 1, 1, 2};
    CHECK(interpretation_command(context, &run).error.code == "command.invalid_args");
    invocation.args["shape"] = {1, 1, 2, 2};
    invocation.args["expand"]["occlude"].erase("fill");
    CHECK(interpretation_command(context, &run).error.code == "command.invalid_args");
    invocation.args["expand"] = {{"affine", {{"dx", {0}}, {"dy", {0}}, {"angles", {0}}, {"fill", 0}}}};
    CHECK(interpretation_command(context, &run).error.code == "command.invalid_args");
    CHECK(run.interpretations.size() == 1);
}

TEST_CASE("interpretation: an inline full occlusion needs a live registration at execution") {
    FakeRun run = training();
    CommandDescriptor descriptor;
    CommandInvocation invocation;
    invocation.name = "run.eval";
    invocation.evaluation_owner = "stroke";
    invocation.evaluation_id = std::string(32, 'a');
    invocation.args = {{"shape", {1, 1, 28, 28}}, {"reply", "full"}, {"tag", 1},
                       {"expand", {{"occlude", {{"size", 3}, {"stride", 1}, {"fill", 0}}}}}};
    invocation.buffers["values"] = std::make_shared<std::vector<std::uint8_t>>(784 * sizeof(float));
    const CommandContext context{invocation, descriptor};
    DataSources sources;
    CommandSourceContext scope;
    scope.sources = &sources;
    CHECK_FALSE(watch_evaluation(&sources, invocation));
    const auto result = interpretation_command(context, &run, &scope);
    CHECK(result.error.code == "program.resources_unavailable");
    CHECK(result.error.message == "This model cannot show live stroke evidence. Your drawing is still here.");
    CHECK(run.interpretations.empty());
}

TEST_CASE("interpretation: source slots use the caller panel and reject ambiguity") {
    auto opened = Session::open(fresh_dir("eval_panel_slots") + "/workspace");
    REQUIRE(opened.error.ok());
    auto& session = *opened.session;
    FakeRun run = training();
    run.run.control = true;
    session.set_run_control(&run);
    struct Source final : CatalogDataSource {
        std::uint64_t generation(const std::string&) override { return 1; }
        ServedData read(const std::string& id, const ServedRequest&) override {
            ServedData data;
            const int n = id == "live:first" ? 2 : 3;
            auto result = TensorData::from_bytes(DType::f32, {n}, std::vector<std::uint8_t>(n * 4));
            data.tensor = std::move(result.tensor);
            return data;
        }
    };
    session.data_sources().set(CatalogKind::live, std::make_shared<Source>());
    ok(session, "blueprint.new");
    for (const char* id : {"first", "second"}) {
        ok(session, "source.add", {{"id", id}, {"catalog", std::string("live:") + id}});
        ok(session, "panel.create", {{"id", id}, {"primitive", "heatmap"}, {"bind", {{"values", id}}}});
    }
    CommandInvocation request;
    request.name = "run.eval";
    request.args = {{"source", "values"}};
    request.origin = CommandOrigin::ui;
    request.source_panel = "second";
    auto result = session.registry().invoke(request);
    REQUIRE_MESSAGE(result.ok, result.error.message);
    CHECK(run.interpretations.back()["shape"] == json::array({3}));
    request.source_panel = "first";
    REQUIRE(session.registry().invoke(request).ok);
    CHECK(run.interpretations.back()["shape"] == json::array({2}));
    request.source_panel.clear();
    CHECK(session.registry().invoke(request).error.code == "resolve.unknown_source");
    CHECK(run.interpretations.size() == 2);
    request.args = {{"source", "second"}};
    REQUIRE(session.registry().invoke(request).ok);
    CHECK(run.interpretations.back()["shape"] == json::array({3}));
    session.set_run_control(nullptr);
}

TEST_CASE("interpretation: run.eval and intervene.set accept 3x512x512 buffer or source slot with tiny CommandJournal cost") {
    const std::string dir = fresh_dir("run_eval_large_journal");
    SessionOptions opts;
    opts.journal.include_read_only = true;
    auto opened = Session::open(dir + "/workspace", opts);
    REQUIRE_MESSAGE(opened.error.ok(), opened.error.message);
    auto session = std::move(opened.session);

    FakeRun run = training();
    run.run.control = true;
    run.pts.clear();
    session->set_run_control(&run);

    // 1. 3x512x512 float32 binary buffer (786,432 floats = 3,145,728 B).
    constexpr std::size_t kRgbNumel = 3u * 512u * 512u;
    auto rgb_bytes = std::make_shared<std::vector<std::uint8_t>>(kRgbNumel * sizeof(float));
    for (std::size_t i = 0; i < kRgbNumel; ++i) {
        const float v = (i == 0) ? 0.125f : ((i + 1 == kRgbNumel) ? 0.875f : 0.25f);
        std::memcpy(rgb_bytes->data() + i * sizeof(float), &v, sizeof(float));
    }

    CommandInvocation buf_inv;
    buf_inv.name = "run.eval";
    buf_inv.args = {{"shape", {3, 512, 512}}};
    buf_inv.buffers["buffer"] = rgb_bytes;
    buf_inv.origin = CommandOrigin::agent;
    buf_inv.client = "piece";

    const auto t0 = std::chrono::steady_clock::now();
    const CommandResult buf_res = session->registry().invoke(buf_inv);
    const double buf_ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
    REQUIRE_MESSAGE(buf_res.ok, buf_res.error.code << ": " << buf_res.error.message);
    REQUIRE(run.interpretations.size() == 1);
    CHECK(run.interpretations.back() == json{{"shape", {3, 512, 512}}, {"section", "input"}});
    REQUIRE(run.binary_payloads.size() == 1);
    CHECK(run.binary_payloads.back().shape == std::vector<std::int64_t>{3, 512, 512});
    REQUIRE(run.binary_payloads.back().bytes != nullptr);
    CHECK(run.binary_payloads.back().bytes->size() == kRgbNumel * sizeof(float));
    float first_f = 0.0f, last_f = 0.0f;
    std::memcpy(&first_f, run.binary_payloads.back().bytes->data(), sizeof(float));
    std::memcpy(&last_f, run.binary_payloads.back().bytes->data() + (kRgbNumel - 1) * sizeof(float), sizeof(float));
    CHECK(first_f == doctest::Approx(0.125f));
    CHECK(last_f == doctest::Approx(0.875f));

    // Also verify failing buffer (NaN) logs compact metadata on error path too.
    auto bad_bytes = std::make_shared<std::vector<std::uint8_t>>(*rgb_bytes);
    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    std::memcpy(bad_bytes->data() + 16, &nan_f, sizeof(float));
    CommandInvocation bad_inv;
    bad_inv.name = "run.eval";
    bad_inv.args = {{"shape", {3, 512, 512}}};
    bad_inv.buffers["buffer"] = bad_bytes;
    bad_inv.origin = CommandOrigin::agent;
    bad_inv.client = "piece";
    const CommandResult bad_res = session->registry().invoke(bad_inv);
    CHECK_FALSE(bad_res.ok);
    CHECK(bad_res.error.code == "command.invalid_args");

    // 2. 3x512x512 live source slot ({source: "rgb_512"} and {values: {source: "rgb_512"}}).
    struct LiveRgbSource final : CatalogDataSource {
        TensorData rgb;
        TensorData steer;
        std::uint64_t generation(const std::string& id) override {
            return (id == "live:rgb_512" || id == "live:steer_vec") ? 1 : 0;
        }
        ServedData read(const std::string& id, const ServedRequest&) override {
            ServedData out;
            out.generation = 1;
            if (id == "live:rgb_512") {
                out.tensor = rgb;
            } else if (id == "live:steer_vec") {
                out.tensor = steer;
            } else {
                out.error = Error("resolve.unavailable", "missing");
            }
            return out;
        }
    };
    auto live_src = std::make_shared<LiveRgbSource>();
    {
        auto tr = TensorData::from_bytes(DType::f32, {3, 512, 512}, *rgb_bytes);
        REQUIRE(tr.error.ok());
        live_src->rgb = std::move(tr.tensor);
        std::vector<std::uint8_t> sv(4 * sizeof(float));
        const float vals[4] = {1.0f, -2.0f, 3.0f, 0.5f};
        std::memcpy(sv.data(), vals, sizeof(vals));
        auto st = TensorData::from_bytes(DType::f32, {4}, std::move(sv));
        REQUIRE(st.error.ok());
        live_src->steer = std::move(st.tensor);
    }
    session->data_sources().set(CatalogKind::live, live_src);

    // Direct source slot (inferred shape [3, 512, 512]).
    const CommandResult src_res = invoke(*session, "run.eval", {{"source", "rgb_512"}}, CommandOrigin::mcp);
    REQUIRE_MESSAGE(src_res.ok, src_res.error.code << ": " << src_res.error.message);
    REQUIRE(run.binary_payloads.size() == 2);
    CHECK(run.binary_payloads.back().shape == std::vector<std::int64_t>{3, 512, 512});
    CHECK(run.binary_payloads.back().bytes->size() == kRgbNumel * sizeof(float));

    // values = {source: "rgb_512"} with explicit reshape [1, 3, 512, 512].
    const CommandResult src_res2 = invoke(
        *session, "run.eval", {{"values", {{"source", "rgb_512"}}}, {"shape", {1, 3, 512, 512}}}, CommandOrigin::mcp);
    REQUIRE_MESSAGE(src_res2.ok, src_res2.error.code << ": " << src_res2.error.message);
    REQUIRE(run.binary_payloads.size() == 3);
    CHECK(run.binary_payloads.back().shape == std::vector<std::int64_t>{1, 3, 512, 512});

    // 3. intervene.set accepts both binary float32 buffer and {source: "steer_vec"} for vector.
    {
        auto vec_buf = std::make_shared<std::vector<std::uint8_t>>(4 * sizeof(float));
        const float vals[4] = {0.5f, -0.5f, 1.0f, 2.0f};
        std::memcpy(vec_buf->data(), vals, sizeof(vals));
        CommandInvocation iv;
        iv.name = "intervene.set";
        iv.args = {{"point", "layers.0.mlp_out"}, {"kind", "add"}, {"coefficient", 0.25}};
        iv.buffers["vector"] = vec_buf;
        iv.origin = CommandOrigin::ui;
        const CommandResult r = session->registry().invoke(iv);
        REQUIRE_MESSAGE(r.ok, r.error.code << ": " << r.error.message);
        REQUIRE(run.sets.size() == 1);
        CHECK(run.sets.back().specification["vector"] == json::array({0.5, -0.5, 1.0, 2.0}));
    }
    {
        const CommandResult r = invoke(
            *session,
            "intervene.set",
            {{"point", "layers.0.mlp_out"}, {"kind", "add"}, {"vector", {{"source", "steer_vec"}}}, {"coefficient", 0.5}},
            CommandOrigin::ui);
        REQUIRE_MESSAGE(r.ok, r.error.code << ": " << r.error.message);
        REQUIRE(run.sets.size() == 2);
        CHECK(run.sets.back().specification["vector"] == json::array({1.0, -2.0, 3.0, 0.5}));
    }

    // Early run.eval rejections with huge values arrays must also record compact args in CommandJournal.
    {
        json huge_vals = json::array();
        huge_vals.get_ref<json::array_t&>().assign(4096, 0.5);
        const CommandResult r_req =
            invoke(*session, "run.eval", {{"request_id", 7}, {"values", huge_vals}}, CommandOrigin::mcp);
        CHECK_FALSE(r_req.ok);
        CHECK(r_req.error.code == "command.invalid_args");

        const CommandResult r_unk =
            invoke(*session, "run.eval", {{"bogus", true}, {"values", huge_vals}}, CommandOrigin::mcp);
        CHECK_FALSE(r_unk.ok);
        CHECK(r_unk.error.code == "command.invalid_args");

        CommandInvocation bad_buf_inv;
        bad_buf_inv.name = "run.eval";
        bad_buf_inv.args = {{"values", huge_vals}};
        bad_buf_inv.buffers["bogus"] = std::make_shared<std::vector<std::uint8_t>>(16, 0);
        bad_buf_inv.origin = CommandOrigin::agent;
        bad_buf_inv.client = "piece";
        const CommandResult r_bad_buf = session->registry().invoke(bad_buf_inv);
        CHECK_FALSE(r_bad_buf.ok);
        CHECK(r_bad_buf.error.code == "command.invalid_args");

        const CommandResult r_both =
            invoke(*session, "run.eval", {{"source", "rgb_512"}, {"values", huge_vals}}, CommandOrigin::mcp);
        CHECK_FALSE(r_both.ok);
        CHECK(r_both.error.code == "command.invalid_args");
    }

    // 4. Inspect CommandJournal file: every recorded line (including 3 MiB buffer ok/err and early rejections) is < 512 B!
    const std::string journal_path = dir + "/workspace/journal/commands.jsonl";
    std::ifstream jf(journal_path);
    REQUIRE(jf.good());
    std::string line;
    std::size_t max_line_bytes = 0;
    std::size_t eval_lines = 0;
    while (std::getline(jf, line)) {
        if (line.empty()) continue;
        if (line.size() > max_line_bytes) max_line_bytes = line.size();
        const json entry = json::parse(line);
        if (entry.value("name", "") == "run.eval") {
            ++eval_lines;
            CHECK(entry["args"].dump().size() < 256u);
            CHECK_FALSE(entry["args"].contains("values"));
            CHECK_FALSE(entry["args"].contains("data_b64"));
        }
    }
    CHECK(eval_lines == 7);
    CHECK(max_line_bytes < 512u);
    MESSAGE("3x512x512 run.eval buffer invoke+journal: " << buf_ms << " ms, max journal line: " << max_line_bytes << " B");
    session->set_run_control(nullptr);
}
