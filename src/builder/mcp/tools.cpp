// MCP tools from the command table (tools.h).
#include <caliper_builder/mcp/tools.h>

#include "caliper_codes.gen.h"
#include "codec.h"

#include <caliper_builder/commands/schema.h>
#include <caliper_builder/commands/sha256.h>

#include <set>

namespace caliper_builder::mcp {

using nlohmann::json;

namespace {

std::string dump(const json& j) { return j.dump(-1, ' ', false, json::error_handler_t::replace); }

std::size_t spaced_json_chars(const json& v) {
    if (v.is_object()) {
        std::size_t total = 2;
        bool first = true;
        for (const auto& item : v.items()) {
            if (!first) total += 2;
            first = false;
            total += json(item.key()).dump(-1, ' ', true, json::error_handler_t::replace).size();
            total += 2;
            total += spaced_json_chars(item.value());
        }
        return total;
    }
    if (v.is_array()) {
        std::size_t total = 2;
        for (std::size_t i = 0; i < v.size(); ++i) {
            if (i > 0) total += 2;
            total += spaced_json_chars(v[i]);
        }
        return total;
    }
    return v.dump(-1, ' ', true, json::error_handler_t::replace).size();
}

// Commands that do not mutate the workspace but change what the app shows, or
// act on the running script (the effect run), so they are not read-only in
// MCP's sense.
bool changes_the_app_view(const CommandDescriptor& d) {
    return d.name == "app.launch" || d.effect == CommandEffect::run;
}

bool has_top_level_png(const CommandDescriptor& d) {
    const auto props = d.result.find("properties");
    return props != d.result.end() && props->is_object() && props->contains("png_base64");
}

bool has_array_item_pngs(const CommandDescriptor& d, const char* key) {
    const auto props = d.result.find("properties");
    if (props == d.result.end() || !props->is_object()) return false;
    const auto arr = props->find(key);
    if (arr == props->end() || !arr->is_object()) return false;
    const auto items = arr->find("items");
    if (items == arr->end() || !items->is_object()) return false;
    const auto iprops = items->find("properties");
    return iprops != items->end() && iprops->is_object() && iprops->contains("png_base64");
}

bool has_panel_pngs(const CommandDescriptor& d) {
    return has_array_item_pngs(d, "panels");
}

bool has_replay_pngs(const CommandDescriptor& d) {
    return has_array_item_pngs(d, "replay");
}

void strip_png_base64_from_object_schema(json& obj) {
    if (!obj.is_object()) return;
    if (auto props = obj.find("properties"); props != obj.end() && props->is_object()) {
        props->erase("png_base64");
    }
    if (auto req = obj.find("required"); req != obj.end() && req->is_array()) {
        json kept = json::array();
        for (const auto& r : *req)
            if (r != "png_base64") kept.push_back(r);
        *req = std::move(kept);
    }
}

bool is_valid_png_base64(const json& val) {
    if (!val.is_string()) return false;
    const std::string& b64 = val.get_ref<const std::string&>();
    if (b64.empty() || b64.size() % 4 != 0) return false;
    std::string bytes;
    std::uint32_t w = 0, h = 0;
    return detail::base64_decode(b64.substr(0, 64), &bytes) && detail::png_size(bytes, &w, &h);
}

std::string fallback_brief_from_summary(std::string_view summary) {
    std::string s;
    for (char c : summary) {
        const char ch = (c == '\r' || c == '\n' || c == '\t') ? ' ' : c;
        if (ch == ' ' && (s.empty() || s.back() == ' ')) continue;
        s.push_back(ch);
    }
    while (!s.empty() && s.back() == ' ') s.pop_back();
    if (s.empty()) return {};

    for (std::size_t i = 0; i < s.size(); ++i) {
        if ((s[i] == '.' || s[i] == '!' || s[i] == '?') && (i + 1 == s.size() || s[i + 1] == ' ')) {
            s.resize(i + 1);
            break;
        }
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == ',' || s.back() == ';' || s.back() == ':' ||
                          s.back() == '-' || s.back() == '.' || s.back() == '!' || s.back() == '?')) {
        s.pop_back();
    }
    if (s.empty()) return {};
    if (command_code_points(s) + 1 <= kMaxCommandBriefChars) return s + ".";

    std::size_t bytes = 0;
    std::size_t cps = 0;
    std::size_t last_space = 0;
    while (bytes < s.size() && cps < kMaxCommandBriefChars - 1) {
        const unsigned char b = static_cast<unsigned char>(s[bytes]);
        if (s[bytes] == ' ') last_space = bytes;
        std::size_t width = 1;
        if ((b & 0xE0) == 0xC0) width = 2;
        else if ((b & 0xF0) == 0xE0) width = 3;
        else if ((b & 0xF8) == 0xF0) width = 4;
        if (bytes + width > s.size()) break;
        bytes += width;
        ++cps;
    }
    std::string cut = s.substr(0, last_space > 0 ? last_space : bytes);
    while (!cut.empty() && (cut.back() == ' ' || cut.back() == ',' || cut.back() == ';' || cut.back() == ':' ||
                            cut.back() == '-' || cut.back() == '.' || cut.back() == '!' || cut.back() == '?')) {
        cut.pop_back();
    }
    return cut.empty() ? std::string() : cut + ".";
}

}  // namespace

bool is_valid_mcp_tool_name(std::string_view name) {
    if (name.empty() || name.size() > 128) return false;
    for (char c : name) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' ||
                        c == '-' || c == '.';
        if (!ok) return false;
    }
    return true;
}

bool command_returns_png(const CommandDescriptor& d) {
    return has_top_level_png(d) || has_panel_pngs(d) || has_replay_pngs(d);
}

json tool_input_schema(const CommandDescriptor& d) {
    json props = json::object();
    if (const auto p = d.args.find("properties"); p != d.args.end() && p->is_object()) {
        for (const auto& item : p->items()) {
            json entry = json::object();
            if (item.value().is_object()) {
                if (const auto t = item.value().find("type"); t != item.value().end()) {
                    entry["type"] = *t;
                }
            }
            props[item.key()] = std::move(entry);
        }
    }
    json schema = {{"type", "object"}, {"properties", std::move(props)}};
    if (const auto req = d.args.find("required"); req != d.args.end() && req->is_array() && !req->empty()) {
        schema["required"] = *req;
    }
    return schema;
}

json tool_output_schema(const CommandDescriptor& d) {
    const auto type = d.result.find("type");
    if (!d.result.is_object() || type == d.result.end() || *type != "object") return nullptr;
    json schema = d.result;
    if (has_top_level_png(d)) {
        strip_png_base64_from_object_schema(schema);
    }
    if (has_panel_pngs(d)) {
        strip_png_base64_from_object_schema(schema["properties"]["panels"]["items"]);
    }
    if (has_replay_pngs(d)) {
        strip_png_base64_from_object_schema(schema["properties"]["replay"]["items"]);
    }
    if (schema["properties"].contains("checks")) {
        auto& check = schema["properties"]["checks"]["items"]["properties"];
        strip_png_base64_from_object_schema(check["panels"]["items"]);
        strip_png_base64_from_object_schema(check["replay"]["items"]);
    }
    return schema;
}

json tool_definition(const CommandDescriptor& d) {
    const bool read_only = !d.mutates && !changes_the_app_view(d);
    json tool = {
        {"name", command_tool_name(d.name)},
        {"title", d.name},
        {"description", d.brief},
        {"inputSchema", tool_input_schema(d)},
        {"annotations",
         {{"readOnlyHint", read_only}, {"destructiveHint", d.destructive}, {"openWorldHint", false}}},
    };
    json out = tool_output_schema(d);
    if (!out.is_null()) tool["outputSchema"] = std::move(out);
    return tool;
}

std::size_t tool_declaration_bytes(const json& tool) {
    if (!tool.is_object()) return 0;
    std::size_t total = 0;
    if (const auto d = tool.find("description"); d != tool.end() && d->is_string()) {
        total += command_code_points(d->get_ref<const std::string&>());
    }
    if (const auto s = tool.find("inputSchema"); s != tool.end()) {
        total += spaced_json_chars(*s);
    }
    return total;
}

std::size_t tool_declarations_bytes(const json& tools) {
    if (!tools.is_array()) return 0;
    std::size_t total = 0;
    for (const auto& t : tools) total += tool_declaration_bytes(t);
    return total;
}

const CommandDescriptor* ToolTable::find_tool(std::string_view tool_name) const {
    for (std::size_t i = 0; i < tool_names.size(); ++i)
        if (tool_names[i] == tool_name) return &commands[i];
    return nullptr;
}

const CommandDescriptor* ToolTable::find_command(std::string_view command_name) const {
    for (const auto& d : commands)
        if (d.name == command_name) return &d;
    return nullptr;
}

json ToolTable::to_json() const {
    json list = json::array();
    for (const auto& d : commands) list.push_back(command_descriptor_to_json(d));
    return {{"version", 0}, {"commands", std::move(list)}};
}

ToolTableBuild build_tool_table(std::vector<CommandDescriptor> descriptors, std::string source) {
    ToolTableBuild out;
    if (descriptors.size() > ToolTableLimits::max_commands) {
        out.error = {caliper_codes::kMcpBadCommandTable,
                     "The command table has more than " + std::to_string(ToolTableLimits::max_commands) + " commands.",
                     source};
        return out;
    }
    auto table = std::make_shared<ToolTable>();
    table->source = std::move(source);
    std::set<std::string> names;
    for (auto& d : descriptors) {
        // The person's own commands (history.undo, history.redo) are no tools
        // for an agent; the app refuses them to the agent and mcp origins.
        if (!d.agents) continue;
        if (Error err = check_command_descriptor(d)) {
            out.dropped.push_back({caliper_codes::kMcpBadDescriptor, err.message, d.name.size() <= 64 ? d.name : std::string()});
            continue;
        }
        const std::string tool = command_tool_name(d.name);
        if (!is_valid_mcp_tool_name(tool)) {
            out.dropped.push_back({caliper_codes::kMcpBadDescriptor, "The command's tool name breaks MCP's name rule.", d.name});
            continue;
        }
        if (!names.insert(tool).second) {
            out.dropped.push_back({caliper_codes::kMcpBadDescriptor, "The command is listed twice.", d.name});
            continue;
        }
        table->tools.push_back(tool_definition(d));
        table->tool_names.push_back(tool);
        table->commands.push_back(std::move(d));
    }
    table->fingerprint = command_sha256_hex(dump(table->to_json()));
    out.table = std::move(table);
    return out;
}

ToolTableBuild parse_app_command_table(const json& body) {
    ToolTableBuild out;
    auto refuse = [&](const std::string& why) {
        out.error = {caliper_codes::kMcpBadCommandTable, "The app's command table is malformed: " + why + ".", "GET /v0/commands"};
        return out;
    };
    if (!body.is_object()) return refuse("it is not a JSON object");
    const auto version = body.find("version");
    if (version == body.end() || !version->is_number_integer() || version->get<std::int64_t>() != 0)
        return refuse("its version is not 0");
    const auto commands = body.find("commands");
    if (commands == body.end() || !commands->is_array()) return refuse("it has no list of commands");
    if (commands->size() > ToolTableLimits::max_commands)
        return refuse("it has more than " + std::to_string(ToolTableLimits::max_commands) + " commands");
    std::vector<CommandDescriptor> descriptors;
    std::vector<Error> dropped;
    std::size_t index = 0;
    for (const auto& c : *commands) {
        const std::string where = "commands[" + std::to_string(index++) + "]";
        auto field = [&](const char* name, json::value_t type) -> const json* {
            if (!c.is_object()) return nullptr;
            const auto it = c.find(name);
            if (it == c.end()) return nullptr;
            if (type == json::value_t::boolean ? !it->is_boolean()
                : type == json::value_t::string ? !it->is_string()
                : type == json::value_t::array  ? !it->is_array()
                                                : !it->is_object())
                return nullptr;
            return &*it;
        };
        const json* name = field("name", json::value_t::string);
        const json* summary = field("summary", json::value_t::string);
        const json* args = field("args", json::value_t::object);
        const json* result = field("result", json::value_t::object);
        const json* examples = field("examples", json::value_t::array);
        const json* mutates = field("mutates", json::value_t::boolean);
        const json* destructive = field("destructive", json::value_t::boolean);
        const json* frame_thread = field("frame_thread", json::value_t::boolean);
        if (!name || !summary || !args || !result || !examples || !mutates || !destructive || !frame_thread) {
            dropped.push_back({caliper_codes::kMcpBadDescriptor, "The command lacks a descriptor field or has one of the wrong type.", where});
            continue;
        }
        CommandDescriptor d;
        d.name = name->get<std::string>();
        d.summary = summary->get<std::string>();
        if (const auto brief = c.find("brief"); brief != c.end()) {
            if (!brief->is_string()) {
                dropped.push_back({caliper_codes::kMcpBadDescriptor, "The command's brief is not a string.", where});
                continue;
            }
            d.brief = brief->get<std::string>();
        } else {
            d.brief = fallback_brief_from_summary(d.summary);
        }
        d.args = *args;
        d.result = *result;
        for (const auto& e : *examples) d.examples.push_back(e);
        d.mutates = mutates->get<bool>();
        d.destructive = destructive->get<bool>();
        d.frame_thread = frame_thread->get<bool>();
        // An app that predates the flag sends none; its commands are agents'.
        const auto agents = c.find("agents");
        if (agents != c.end() && agents->is_boolean()) d.agents = agents->get<bool>();
        // What it does, for an agent's mode; an app that predates it sends none (unset, read as change).
        const auto effect = c.find("effect");
        if (effect != c.end() && effect->is_string())
            d.effect = command_effect_from_name(effect->get<std::string>()).value_or(CommandEffect::unset);
        descriptors.push_back(std::move(d));
    }
    out = build_tool_table(std::move(descriptors), "app");
    out.dropped.insert(out.dropped.begin(), dropped.begin(), dropped.end());
    return out;
}

json tool_error_result(const Error& error, const std::string& approval) {
    json e = {{"code", error.code}, {"message", error.message}, {"where", error.where}};
    if (!approval.empty()) e["approval"] = approval;
    return {{"content", json::array({{{"type", "text"}, {"text", dump(json{{"error", std::move(e)}})}}})},
            {"isError", true}};
}

json tool_result_from_command(const CommandDescriptor& d, const json& result) {
    if (!result.is_object()) {
        return tool_error_result({caliper_codes::kMcpInvalidResult, "The app answered with a result that is not a JSON object: " +
                                                            dump(result).substr(0, 4096),
                                  "result"});
    }
    json structured = result;
    json content = json::array();
    if (has_top_level_png(d)) {
        const auto png = structured.find("png_base64");
        if (png == structured.end() || !is_valid_png_base64(*png)) {
            structured.erase("png_base64");
            return tool_error_result({caliper_codes::kMcpInvalidResult,
                                      "The app's result has no PNG in png_base64. The rest of the result: " +
                                          dump(structured).substr(0, 4096),
                                      "result.png_base64"});
        }
        content.push_back({{"type", "image"}, {"data", png->get<std::string>()}, {"mimeType", "image/png"}});
        structured.erase("png_base64");
    }
    if (has_panel_pngs(d)) {
        const auto panels = structured.find("panels");
        if (panels != structured.end() && panels->is_array()) {
            for (std::size_t i = 0; i < panels->size(); ++i) {
                json& panel = (*panels)[i];
                if (!panel.is_object()) continue;
                const auto png = panel.find("png_base64");
                if (png == panel.end() || !is_valid_png_base64(*png)) {
                    panel.erase("png_base64");
                    return tool_error_result({caliper_codes::kMcpInvalidResult,
                                              "The app's result has no PNG in panels[" + std::to_string(i) +
                                                  "].png_base64. The rest of the result: " +
                                                  dump(structured).substr(0, 4096),
                                              "result.panels[" + std::to_string(i) + "].png_base64"});
                }
                content.push_back({{"type", "image"}, {"data", png->get<std::string>()}, {"mimeType", "image/png"}});
                panel.erase("png_base64");
            }
        }
    }
    if (has_replay_pngs(d)) {
        const auto replay = structured.find("replay");
        if (replay != structured.end() && replay->is_array()) {
            for (std::size_t i = 0; i < replay->size(); ++i) {
                json& step = (*replay)[i];
                if (!step.is_object()) continue;
                const auto png = step.find("png_base64");
                if (png == step.end() || !is_valid_png_base64(*png)) {
                    step.erase("png_base64");
                    return tool_error_result({caliper_codes::kMcpInvalidResult,
                                              "The app's result has no PNG in replay[" + std::to_string(i) +
                                                  "].png_base64. The rest of the result: " +
                                                  dump(structured).substr(0, 4096),
                                              "result.replay[" + std::to_string(i) + "].png_base64"});
                }
                content.push_back({{"type", "image"}, {"data", png->get<std::string>()}, {"mimeType", "image/png"}});
                step.erase("png_base64");
            }
        }
    }
    if (d.result.value("properties", json::object()).contains("checks") && structured.contains("checks") &&
        structured["checks"].is_array()) {
        for (std::size_t i = 0; i < structured["checks"].size(); ++i) {
            auto& check = structured["checks"][i];
            if (!check.is_object()) continue;
            for (const char* key : {"panels", "replay"}) {
                if (!check.contains(key) || !check[key].is_array()) continue;
                for (std::size_t j = 0; j < check[key].size(); ++j) {
                    auto& item = check[key][j];
                    if (!item.is_object()) continue;
                    auto png = item.find("png_base64");
                    if (png == item.end() || !is_valid_png_base64(*png)) {
                        return tool_error_result({caliper_codes::kMcpInvalidResult,
                            "The app's check result has no valid PNG.",
                            "result.checks[" + std::to_string(i) + "]." + key + "[" + std::to_string(j) + "].png_base64"});
                    }
                    content.push_back({{"type", "image"}, {"data", *png}, {"mimeType", "image/png"}});
                    item.erase("png_base64");
                }
            }
        }
    }
    const json schema = tool_output_schema(d);
    if (!schema.is_null()) {
        if (Error err = validate_command_value(schema, structured, "result")) {
            return tool_error_result({caliper_codes::kMcpInvalidResult,
                                      "The app's result does not match the command's result schema (" + err.message +
                                          "). The result: " + dump(structured).substr(0, 65536),
                                      err.where});
        }
    }
    content.push_back({{"type", "text"}, {"text", dump(structured)}});
    return {{"content", std::move(content)}, {"structuredContent", std::move(structured)}, {"isError", false}};
}

}  // namespace caliper_builder::mcp
