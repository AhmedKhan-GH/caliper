// The tools made from the command table, read generically: every command
// becomes one valid tool, and results and errors become CallToolResults.
#include <caliper_builder/mcp/tools.h>

#include "../codec.h"
#include "../../commands/tests/agent_exposure.h"
#include "schema_sample.h"

#include <caliper_builder/commands/command_table.h>
#include <caliper_builder/commands/schema.h>

#include <doctest/doctest.h>

#include <set>

using namespace caliper_builder;
using namespace caliper_builder::mcp;
using nlohmann::json;

namespace {

CommandDescriptor png_descriptor() {
    CommandDescriptor d;
    d.name = "test.picture";
    d.brief = "Returns a picture.";
    d.summary = "Returns a picture.";
    d.args = {{"type", "object"}, {"properties", json::object()}, {"required", json::array()}, {"additionalProperties", false}};
    d.result = {{"type", "object"},
                {"properties",
                 {{"png_base64", {{"type", "string"}, {"description", "The PNG."}}},
                  {"width", {{"type", "integer"}, {"description", "Width."}}},
                  {"height", {{"type", "integer"}, {"description", "Height."}}}}},
                {"required", {"png_base64", "width", "height"}},
                {"additionalProperties", false}};
    d.examples = {json::object()};
    return d;
}

std::string tiny_png() {
    return std::string("\x89PNG\r\n\x1a\n", 8) + std::string("\0\0\0\x0d", 4) + "IHDR" + std::string("\0\0\0\x02", 4) +
           std::string("\0\0\0\x03", 4) + std::string(17, '\0');
}

json error_of(const json& tool_result) {
    REQUIRE(tool_result.value("isError", false));
    REQUIRE(tool_result["content"].size() == 1);
    const json e = json::parse(tool_result["content"][0]["text"].get<std::string>());
    return e["error"];
}

}  // namespace

TEST_CASE("every command of the table that agents may run becomes one valid tool") {
    // The agent's tool list follows the exposure contract.
    std::vector<CommandDescriptor> table;
    for (const auto& d : command_table()) {
        CAPTURE(d.name);
        const bool allowed = !exposure_test::excluded_from_agents(d.name);
        CHECK(d.agents == allowed);
        if (allowed) table.push_back(d);
    }
    REQUIRE(table.size() == exposure_test::agent_commands().size());
    ToolTableBuild b = build_tool_table(command_table(), "built-in");
    REQUIRE(b.error.ok());
    REQUIRE(b.table);
    CHECK(b.dropped.empty());
    CHECK(b.table->commands.size() == table.size());
    CHECK(b.table->tools.size() == table.size() + 1);
    CHECK(b.table->source == "built-in");
    CHECK(b.table->fingerprint.size() == 64);

    std::set<std::string> names;
    std::set<std::string> descriptions;
    for (std::size_t i = 0; i < table.size(); ++i) {
        const CommandDescriptor& d = table[i];
        const json& tool = b.table->tools[i];
        const std::string name = tool["name"];
        CAPTURE(name);
        CHECK(d.name.substr(0, d.name.find('.')) != "tool");
        CHECK(is_valid_mcp_tool_name(name));
        CHECK(names.insert(name).second);
        CHECK(command_name_from_tool(name) == d.name);
        CHECK(b.table->find_tool(name) == &b.table->commands[i]);
        CHECK(tool["title"] == d.name);
        CHECK(tool["description"] == d.brief);
        const std::string desc = tool["description"].get<std::string>();
        CHECK(command_code_points(desc) <= kMaxCommandBriefChars);
        CHECK(command_code_points(desc) <= ToolTableLimits::max_description_chars);
        CHECK(descriptions.insert(desc).second);

        // The declared input schema is a top-level relaxation of d.args.
        const json& decl = tool["inputSchema"];
        REQUIRE(decl.is_object());
        CHECK(check_command_schema(decl).ok());
        CHECK(decl["type"] == "object");
        for (const auto& item : decl.items()) {
            const std::string& key = item.key();
            CHECK((key == "type" || key == "properties" || key == "required"));
        }
        CHECK(decl.value("required", json::array()) == d.args.value("required", json::array()));
        if (d.args.value("required", json::array()).empty()) CHECK_FALSE(decl.contains("required"));
        const json full_props = d.args.value("properties", json::object());
        REQUIRE(decl.contains("properties"));
        REQUIRE(decl["properties"].is_object());
        CHECK(decl["properties"].size() == full_props.size());
        for (const auto& prop : full_props.items()) {
            REQUIRE(decl["properties"].contains(prop.key()));
            const json& dp = decl["properties"][prop.key()];
            if (prop.value().is_object() && prop.value().contains("type")) {
                CHECK(dp == json{{"type", prop.value()["type"]}});
            } else {
                CHECK(dp == json::object());
            }
        }
        // Annotations follow the flags; app.launch changes what the app shows.
        const json& ann = tool["annotations"];
        CHECK(ann["readOnlyHint"] == (!d.mutates && d.name != "app.launch" && d.effect != caliper_builder::CommandEffect::run));
        CHECK(ann["destructiveHint"] == d.destructive);
        CHECK(ann["openWorldHint"] == false);
        // The output schema is the result schema, without a PNG's bytes.
        REQUIRE(tool.contains("outputSchema"));
        const json& out = tool["outputSchema"];
        CHECK(out["type"] == "object");
        CHECK(check_command_schema(out).ok());
        if (command_returns_png(d)) {
            CHECK_FALSE(out["properties"].contains("png_base64"));
            for (const auto& r : out.value("required", json::array())) CHECK(r != "png_base64");
            if (out["properties"].contains("panels") && out["properties"]["panels"].contains("items")) {
                const json& item = out["properties"]["panels"]["items"];
                CHECK_FALSE(item["properties"].contains("png_base64"));
                for (const auto& r : item.value("required", json::array())) CHECK(r != "png_base64");
            }
        } else {
            CHECK(out == d.result);
        }
        for (const auto& ex : d.examples) {
            REQUIRE(validate_command_value(d.args, ex).ok());
            CHECK(validate_command_value(decl, ex).ok());
        }
        // Relaxation check over calls constructed from the full schema: minimal
        // required call, maximal call with every optional top-level property,
        // and calls exercising each alternative of union-typed properties.
        const json minimal = test::sample_for_schema(d.args);
        CHECK(validate_command_value(decl, minimal).ok());
        json maximal = minimal;
        for (const auto& prop : full_props.items()) {
            maximal[prop.key()] = test::sample_for_schema(prop.value());
        }
        CHECK(validate_command_value(decl, maximal).ok());
        for (const auto& prop : full_props.items()) {
            if (!prop.value().is_object() || !prop.value().contains("type") || !prop.value()["type"].is_array()) continue;
            for (const auto& alt : prop.value()["type"]) {
                json alt_schema = {{"type", alt}};
                json alt_call = minimal;
                alt_call[prop.key()] = test::sample_for_schema(alt_schema);
                CHECK(validate_command_value(decl, alt_call).ok());
            }
        }
    }
    const json& schema_tool = b.table->tools.back();
    CHECK(schema_tool["name"] == "tool_schema");
    CHECK(schema_tool["title"] == "tool_schema");
    CHECK(names.insert(schema_tool["name"].get<std::string>()).second);
    const std::string schema_desc = schema_tool["description"].get<std::string>();
    CHECK_FALSE(schema_desc.empty());
    CHECK(command_code_points(schema_desc) <= kMaxCommandBriefChars);
    CHECK(command_code_points(schema_desc) <= ToolTableLimits::max_description_chars);
    CHECK(descriptions.insert(schema_desc).second);
    CHECK(schema_tool["inputSchema"] ==
          json{{"type", "object"},
               {"properties",
                {{"name", {{"type", "string"}}}, {"path", {{"type", "string"}}}, {"depth", {{"type", "integer"}}}}},
               {"required", json::array({"name"})}});
    CHECK(schema_tool["annotations"] ==
          json{{"readOnlyHint", true}, {"destructiveHint", false}, {"openWorldHint", false}});
    CHECK(schema_tool["_meta"] == json{{"anthropic/alwaysLoad", true}, {"antigravity/alwaysLoad", true}});
    REQUIRE(schema_tool.contains("outputSchema"));
    CHECK(check_command_schema(schema_tool["outputSchema"]).ok());
    CHECK(tool_declarations_bytes(b.table->tools) <= ToolTableLimits::max_declarations_bytes);

    CommandDescriptor reserved = table.front();
    reserved.name = "tool.custom";
    reserved.brief = "Test reserved group rejection.";
    ToolTableBuild reserved_build = build_tool_table({reserved}, "test");
    REQUIRE(reserved_build.error.ok());
    REQUIRE(reserved_build.dropped.size() == 1);
    CHECK(reserved_build.dropped[0].code == "mcp.bad_descriptor");
}

TEST_CASE("tool names follow MCP's rule") {
    CHECK(is_valid_mcp_tool_name("panel_create"));
    CHECK(is_valid_mcp_tool_name("admin.tools-list_v2"));
    CHECK(is_valid_mcp_tool_name(std::string(128, 'a')));
    CHECK_FALSE(is_valid_mcp_tool_name(""));
    CHECK_FALSE(is_valid_mcp_tool_name(std::string(129, 'a')));
    CHECK_FALSE(is_valid_mcp_tool_name("panel create"));
    CHECK_FALSE(is_valid_mcp_tool_name("panel/create"));
    CHECK_FALSE(is_valid_mcp_tool_name("caf\xc3\xa9"));
}

TEST_CASE("the person's commands, undo and redo, are no tools for an agent") {
    ToolTableBuild built = build_tool_table(command_table(), "built-in");
    REQUIRE(built.table);
    ToolTableBuild app = parse_app_command_table(command_table_to_json());
    REQUIRE(app.table);
    for (const ToolTable* t : {built.table.get(), app.table.get()}) {
        CHECK(t->find_command("history.undo") == nullptr);
        CHECK(t->find_command("history.redo") == nullptr);
        CHECK(t->find_command("history.list") != nullptr);
        for (const auto& tool : t->tools) CHECK(tool["name"] != "history_undo");
    }
}

TEST_CASE("the app's table is parsed strictly and a bad command is dropped alone") {
    const json body = command_table_to_json();
    const std::size_t agent_command_count = exposure_test::agent_commands().size();
    ToolTableBuild ok = parse_app_command_table(body);
    REQUIRE(ok.error.ok());
    CHECK(ok.table->source == "app");
    CHECK(exposure_test::listed_names(ok.table->tools) == exposure_test::agent_tools());
    CHECK(ok.dropped.empty());
    // The same table from the app and built in has the same fingerprint.
    CHECK(ok.table->fingerprint == build_tool_table(command_table(), "built-in").table->fingerprint);
    json shown = body;
    json kept = json::array();
    for (const auto& c : body["commands"])
        if (!exposure_test::excluded_from_agents(c["name"].get<std::string>())) kept.push_back(c);
    shown["commands"] = kept;
    CHECK(ok.table->to_json() == shown);
    // An app that predates the flag: every command it sends is an agent's.
    json older = body;
    for (auto& c : older["commands"]) c.erase("agents");
    CHECK(parse_app_command_table(older).table->commands.size() == command_table().size());

    // An app that predates brief: parse_app_command_table derives a one-sentence brief at a word boundary.
    json no_brief = body;
    for (auto& c : no_brief["commands"]) c.erase("brief");
    ToolTableBuild fallback = parse_app_command_table(no_brief);
    REQUIRE(fallback.error.ok());
    CHECK(fallback.dropped.empty());
    CHECK(fallback.table->commands.size() == agent_command_count);
    for (const auto& d : fallback.table->commands) {
        CAPTURE(d.name);
        CHECK_FALSE(d.brief.empty());
        CHECK(command_code_points(d.brief) <= kMaxCommandBriefChars);
        CHECK(d.brief.back() == '.');
    }

    json bad_brief = body;
    bad_brief["commands"][0]["brief"] = 123;
    bad_brief["commands"][1]["brief"] = std::string(kMaxCommandBriefChars + 1, 'a') + ".";
    ToolTableBuild dropped_brief = parse_app_command_table(bad_brief);
    REQUIRE(dropped_brief.error.ok());
    CHECK(dropped_brief.dropped.size() == 2);

    CHECK(parse_app_command_table(json::array()).error.code == "mcp.bad_command_table");
    json v1 = body;
    v1["version"] = 1;
    CHECK(parse_app_command_table(v1).error.code == "mcp.bad_command_table");
    json none = body;
    none.erase("commands");
    CHECK(parse_app_command_table(none).error.code == "mcp.bad_command_table");
    json many = {{"version", 0}, {"commands", json::array()}};
    for (std::size_t i = 0; i <= ToolTableLimits::max_commands; ++i) many["commands"].push_back(json::object());
    CHECK(parse_app_command_table(many).error.code == "mcp.bad_command_table");

    json mixed = body;
    REQUIRE(mixed["commands"].size() == command_table().size());
    mixed["commands"][0].erase("summary");                                        // a missing field
    mixed["commands"][1]["args"] = {{"type", "object"}, {"oneOf", json::array()}};  // outside the subset
    mixed["commands"].push_back(mixed["commands"][2]);                             // listed twice
    mixed["commands"].push_back(42);                                               // not an object
    ToolTableBuild part = parse_app_command_table(mixed);
    REQUIRE(part.error.ok());
    CHECK(part.dropped.size() == 4);
    CHECK(part.table->commands.size() == agent_command_count - 2);
    CHECK(part.table->find_command(command_table()[0].name) == nullptr);
    CHECK(part.table->find_command(command_table()[2].name) != nullptr);
}

TEST_CASE("a command's result becomes structured content and text") {
    for (const CommandDescriptor& d : command_table()) {
        if (command_returns_png(d)) continue;
        const json sample = test::sample_for_schema(d.result);
        if (!validate_command_value(d.result, sample, "result").ok()) continue;
        CAPTURE(d.name);
        const json r = tool_result_from_command(d, sample);
        CHECK(r["isError"] == false);
        CHECK(r["structuredContent"] == sample);
        REQUIRE(r["content"].size() == 1);
        CHECK(r["content"][0]["type"] == "text");
        CHECK(json::parse(r["content"][0]["text"].get<std::string>()) == sample);
    }
    // A result that breaks the schema is a tool error that still shows it.
    const CommandDescriptor& any = command_table().front();
    json wrong = test::sample_for_schema(any.result);
    wrong["not_a_field"] = "surprise";
    const json e = error_of(tool_result_from_command(any, wrong));
    CHECK(e["code"] == "mcp.invalid_result");
    CHECK(e["message"].get<std::string>().find("surprise") != std::string::npos);
    CHECK(error_of(tool_result_from_command(any, json::array()))["code"] == "mcp.invalid_result");
}

TEST_CASE("a PNG result becomes image content and its size stays structured") {
    const CommandDescriptor d = png_descriptor();
    const std::string b64 = detail::base64_encode(tiny_png());
    const json r = tool_result_from_command(d, {{"png_base64", b64}, {"width", 2}, {"height", 3}});
    REQUIRE(r["isError"] == false);
    REQUIRE(r["content"].size() == 2);
    CHECK(r["content"][0] == json{{"type", "image"}, {"data", b64}, {"mimeType", "image/png"}});
    CHECK(r["structuredContent"] == json{{"width", 2}, {"height", 3}});
    CHECK(json::parse(r["content"][1]["text"].get<std::string>()) == json{{"width", 2}, {"height", 3}});

    CHECK(error_of(tool_result_from_command(d, {{"png_base64", "bm90IGEgcG5n"}, {"width", 2}, {"height", 3}}))["code"] ==
          "mcp.invalid_result");
    CHECK(error_of(tool_result_from_command(d, {{"png_base64", "%%%"}, {"width", 2}, {"height", 3}}))["code"] ==
          "mcp.invalid_result");
    CHECK(error_of(tool_result_from_command(d, {{"width", 2}, {"height", 3}}))["code"] == "mcp.invalid_result");
}

TEST_CASE("blueprint.check emits one image block per panel and strips png_base64 from structuredContent") {
    const CommandDescriptor* d = find_command_descriptor("blueprint.check");
    REQUIRE(d != nullptr);
    CHECK(command_returns_png(*d));

    const json schema = tool_output_schema(*d);
    REQUIRE(schema.is_object());
    const json& item_schema = schema["properties"]["panels"]["items"];
    CHECK_FALSE(item_schema["properties"].contains("png_base64"));
    for (const auto& r : item_schema["required"]) CHECK(r != "png_base64");
    const json& replay_schema = schema["properties"]["replay"]["items"];
    CHECK_FALSE(replay_schema["properties"].contains("png_base64"));
    for (const auto& r : replay_schema["required"]) CHECK(r != "png_base64");

    const std::string b64 = detail::base64_encode(tiny_png());
    const json sample_guards = {
        {"memory_bytes", {{"used", 312000}, {"limit", 67108864}, {"ratio", 312000.0 / 67108864.0}}},
        {"commands", {{"used", 3}, {"limit", 256}, {"ratio", 3.0 / 256.0}}},
    };
    const json panel_a = {
        {"id", "stage"},        {"primitive", "ui"},         {"width", 960},
        {"height", 900},        {"png_base64", b64},         {"frame_ms", 2.4},
        {"peak_heap_bytes", 312000}, {"heap_growth_bytes", 0}, {"guard_usage", sample_guards},
        {"runtime_error", ""},  {"missing_sources", json::array()},
        {"empty_sources", json::array()}, {"nan_sources", json::array()},
        {"clipped_text", json::array()},  {"overlapping_text", json::array()},
    };
    const json panel_b = {
        {"id", "inspector"},    {"primitive", "ui"},         {"width", 480},
        {"height", 900},        {"png_base64", b64},         {"frame_ms", 1.8},
        {"peak_heap_bytes", 280000}, {"heap_growth_bytes", 0}, {"guard_usage", sample_guards},
        {"runtime_error", ""},  {"missing_sources", json::array()},
        {"empty_sources", json::array()}, {"nan_sources", json::array()},
        {"clipped_text", json::array()},  {"overlapping_text", json::array()},
    };
    const json raw = {
        {"ok", true},
        {"staged", false},
        {"revealed", true},
        {"total_frame_ms", 4.2},
        {"peak_heap_bytes", 592000},
        {"heap_growth_bytes", 0},
        {"guard_usage", sample_guards},
        {"panels", json::array({panel_a, panel_b})},
        {"replay", json::array()},
        {"runtime_errors", json::array()},
        {"missing_sources", json::array()},
        {"empty_sources", json::array()},
        {"nan_values", json::array()},
        {"clipped_text", json::array()},
        {"overlapping_text", json::array()},
        {"lint", json::array()},
    };
    const json r = tool_result_from_command(*d, raw);
    REQUIRE(r["isError"] == false);
    REQUIRE(r["content"].size() == 3);
    CHECK(r["content"][0] == json{{"type", "image"}, {"data", b64}, {"mimeType", "image/png"}});
    CHECK(r["content"][1] == json{{"type", "image"}, {"data", b64}, {"mimeType", "image/png"}});
    CHECK(r["content"][2]["type"] == "text");

    const json& sc = r["structuredContent"];
    REQUIRE(sc["panels"].size() == 2);
    CHECK_FALSE(sc["panels"][0].contains("png_base64"));
    CHECK_FALSE(sc["panels"][1].contains("png_base64"));
    CHECK(sc["panels"][0]["id"] == "stage");
    CHECK(sc["panels"][1]["id"] == "inspector");
    CHECK(sc["peak_heap_bytes"] == 592000);
    CHECK(sc["heap_growth_bytes"] == 0);
    CHECK(sc["guard_usage"]["commands"]["used"] == 3);
    CHECK(sc["replay"].empty());
    CHECK(json::parse(r["content"][2]["text"].get<std::string>()) == sc);

    // Size and fixture images follow the same image-block contract.
    json with_checks = raw;
    with_checks["checks"] = json::array({{
        {"fixture", "empty"}, {"width", 960}, {"height", 600},
        {"panels", json::array({{{"id", "stage"}, {"width", 960}, {"height", 600}, {"png_base64", b64}}})},
        {"replay", json::array()},
    }});
    const auto checked = tool_result_from_command(*d, with_checks);
    REQUIRE_MESSAGE(checked["isError"] == false, checked.dump());
    REQUIRE(checked["content"].size() == 4);
    CHECK(checked["content"][2]["type"] == "image");
    CHECK_FALSE(checked["structuredContent"]["checks"][0]["panels"][0].contains("png_base64"));
    CHECK_FALSE(schema["properties"]["checks"]["items"]["properties"]["panels"]["items"]["properties"].contains("png_base64"));
    with_checks["checks"][0]["panels"][0]["png_base64"] = "invalid";
    CHECK(tool_result_from_command(*d, with_checks)["isError"] == true);

    // Replay steps emit additional image blocks and strip png_base64 from structuredContent.
    json with_replay = raw;
    with_replay["replay"] = json::array({{
        {"step", 0},
        {"op", "drag"},
        {"png_base64", b64},
        {"changed_panels", json::array({"stage", "inspector"})},
        {"mutated_links", true},
        {"linked_changed", true},
        {"anim_settled", true},
    }});
    const json rr = tool_result_from_command(*d, with_replay);
    REQUIRE(rr["isError"] == false);
    REQUIRE(rr["content"].size() == 4);
    CHECK(rr["content"][2] == json{{"type", "image"}, {"data", b64}, {"mimeType", "image/png"}});
    REQUIRE(rr["structuredContent"]["replay"].size() == 1);
    CHECK_FALSE(rr["structuredContent"]["replay"][0].contains("png_base64"));
    CHECK(rr["structuredContent"]["replay"][0]["linked_changed"] == true);
    CHECK(rr["structuredContent"]["replay"][0]["anim_settled"] == true);

    // Invalid PNG in one panel produces mcp.invalid_result.
    json bad = raw;
    bad["panels"][1]["png_base64"] = "bm90IGEgcG5n";
    const json err = error_of(tool_result_from_command(*d, bad));
    CHECK(err["code"] == "mcp.invalid_result");
    CHECK(err["where"] == "result.panels[1].png_base64");

    // Lint items carry severity ("warning" or "error") in both top-level lint and checks[*].lint.
    json with_lint = raw;
    with_lint["lint"] = json::array({{
        {"severity", "warning"},
        {"code", "blueprint.lint_no_continuous_link"},
        {"message", "Add a slider or the step transport and link it to a view."},
        {"where", ""},
        {"line", 0},
        {"column", 0},
    }});
    with_lint["checks"] = json::array({{
        {"fixture", "live"},
        {"width", 960},
        {"height", 600},
        {"panels", json::array({{{"id", "stage"}, {"width", 960}, {"height", 600}, {"png_base64", b64}}})},
        {"replay", json::array()},
        {"lint", json::array({{
            {"severity", "error"},
            {"code", "piece.ui_lint_text_clipped"},
            {"message", "Panel 'stage': Clipped label."},
            {"where", "panel.stage"},
            {"line", 0},
            {"column", 0},
        }})},
    }});
    const json lint_res = tool_result_from_command(*d, with_lint);
    REQUIRE_MESSAGE(lint_res["isError"] == false, lint_res.dump());
    CHECK(lint_res["structuredContent"]["lint"][0]["severity"] == "warning");
    CHECK(lint_res["structuredContent"]["checks"][0]["lint"][0]["severity"] == "error");
}

TEST_CASE("an error becomes a tool error that carries its code") {
    const json r = tool_error_result({"command.denied", "The person denied it.", "args"}, "a-7");
    CHECK(r["isError"] == true);
    const json e = error_of(r);
    CHECK(e == json{{"code", "command.denied"}, {"message", "The person denied it."}, {"where", "args"}, {"approval", "a-7"}});
    CHECK_FALSE(error_of(tool_error_result({"x.y", "m", ""})).contains("approval"));
}
