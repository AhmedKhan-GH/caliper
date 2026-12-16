// agent_settings.cpp: the widget agent's settings in the app (agent_settings.h).
#include "builder/agent_settings.h"

#include "../../caliper_codes.gen.h"
#include "app/desktop_settings.h"
#include "blueprint_runtime/blueprint_runtime.h"
#include "env_gen.h"
#include "names_gen.h"
#include "ui/sternbild_theme.h"

#include <caliper_builder/agent/key_store.h>
#include <caliper_builder/mcp/loopback_http.h>

#include <imgui.h>
#include <imgui_internal.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>

#ifndef _WIN32
#include <csignal>
#include <sys/types.h>
#endif

namespace caliper_host {

using nlohmann::json;
namespace agent = caliper_builder::agent;
namespace acp = caliper_builder::acp;

namespace {

constexpr double kProbeTtlSeconds = 30.0 * 24 * 3600;   // as the sidecar's cache (capabilities.py)
constexpr const char* kClaudeWidgetModel = "claude-haiku-5-5";   // the sidecar's widget default
constexpr const char* kCacheFile = "model-capabilities.json";
constexpr const char* kZoomLabel = "Interface Size";
constexpr const char* kZoomOut = "\xe2\x88\x92";  // minus

std::string zoom_percent(const sternbild::DesktopZoom& zoom) {
    return std::to_string(zoom.percent()) + "%";
}

std::string lower(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

std::string strip_slashes(std::string s) {
    while (!s.empty() && s.back() == '/') s.pop_back();
    return s;
}

struct UrlParts {
    bool ok = false;
    std::string scheme, host, port, path;
};

UrlParts parse_url(const std::string& u) {
    UrlParts p;
    if (u.empty() || u.size() > 2048) return p;
    for (unsigned char c : u)
        if (c <= 0x20 || c == 0x7F) return p;
    const size_t sep = u.find("://");
    if (sep == std::string::npos) return p;
    p.scheme = lower(u.substr(0, sep));
    const std::string after = u.substr(sep + 3);
    const size_t end = after.find_first_of("/?#");
    const std::string authority = after.substr(0, end);
    const std::string rest = end == std::string::npos ? std::string() : after.substr(end);
    if (authority.find('@') != std::string::npos) return p;                               // a user name or password
    if (rest.find('?') != std::string::npos || rest.find('#') != std::string::npos) return p;   // a query or a fragment
    std::string host, port;
    if (!authority.empty() && authority[0] == '[') {
        const size_t close = authority.find(']');
        if (close == std::string::npos) return p;
        host = authority.substr(1, close - 1);
        if (close + 1 < authority.size()) {
            if (authority[close + 1] != ':') return p;
            port = authority.substr(close + 2);
        }
    } else {
        const size_t colon = authority.find(':');
        host = authority.substr(0, colon);
        if (colon != std::string::npos) port = authority.substr(colon + 1);
    }
    if (!port.empty()) {
        if (port.size() > 5 || !std::all_of(port.begin(), port.end(), [](char c) { return std::isdigit((unsigned char)c); }) ||
            std::stol(port) > 65535)
            return p;
    }
    p.host = lower(host);
    p.port = port;
    p.path = rest;
    p.ok = (p.scheme == "http" || p.scheme == "https") && !p.host.empty();
    return p;
}

bool loopback_host(const std::string& host) {
    if (host == "localhost" || host == "::1") return true;
    if (host.rfind("127.", 0) != 0) return false;
    int dots = 0;
    for (char c : host) {
        if (c == '.') ++dots;
        else if (!std::isdigit((unsigned char)c)) return false;
    }
    return dots == 3;
}

std::string read_file(const std::string& path, size_t limit) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    std::string s(limit + 1, '\0');
    in.read(&s[0], (std::streamsize)s.size());
    s.resize((size_t)in.gcount());
    return s;
}

bool write_atomic(const std::string& path, const std::string& text, std::string* why) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(fs::path(path).parent_path(), ec);
    const std::string tmp = path + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!(out << text)) {
            if (why) *why = "cannot write " + fs::path(path).filename().string();
            return false;
        }
    }
    fs::rename(tmp, path, ec);
    if (ec) {
        if (why) *why = ec.message();
        fs::remove(tmp, ec);
        return false;
    }
    return true;
}

std::string model_for_cache(const AgentChoice& c) {
    if (c.preset && c.preset->api == "claude" && c.model.empty()) return kClaudeWidgetModel;
    return c.model;
}

std::string base_for_cache(const AgentChoice& c) {
    if (c.preset && c.preset->api == "claude") return strip_slashes(c.preset->base_url);
    return c.base_url;
}

// What a probe's answer belongs to: the base URL and the model it checked,
// or, for a list, the preset and the base URL.
std::string probe_key(const AgentChoice& c) { return base_for_cache(c) + " " + model_for_cache(c); }
std::string list_key(const AgentChoice& c) { return c.preset ? c.preset->id + " " + c.base_url : std::string(); }

// Why the key store could not place a key, as the probe's tag.
std::string key_failure(const caliper_builder::Error& e) {
    if (e.code == caliper_codes::kKeystoreNotFound) return "No key";
    if (e.code == caliper_codes::kKeystoreBadKey) return "Malformed key";
    return "Unreadable key";
}

// The id the key store places the key under: the choice's account, or the
// preset's own for a server that takes none (place_key_in_environment() then
// places nothing and removes every key variable).
std::string placement_id(const AgentChoice& c) {
    if (!c.account.empty()) return c.account;
    return c.preset && c.preset->id != "custom" ? c.preset->id : std::string();
}

}  // namespace

// ---- storage ------------------------------------------------------------------------------

AgentProviderChoice AgentSettingsData::current() const {
    const auto it = providers.find(preset);
    return it == providers.end() ? AgentProviderChoice{} : it->second;
}

json agent_settings_to_json(const AgentSettingsData& d) {
    json providers = json::object();
    for (const auto& [id, c] : d.providers) {
        json p = json::object();
        if (!c.base_url.empty()) p["base_url"] = c.base_url;
        if (!c.model.empty()) p["model"] = c.model;
        if (!c.effort.empty()) p["effort"] = c.effort;
        providers[id] = p;
    }
    return {{"version", 1}, {"preset", d.preset}, {"providers", providers}};
}

bool read_agent_settings(const std::string& path, AgentSettingsData* out, std::string* why) {
    *out = AgentSettingsData{};
    const std::string text = read_file(path, 64 << 10);
    if (text.empty()) return true;
    const json j = json::parse(text, nullptr, false);
    if (!j.is_object() || j.value("version", 0) != 1) {
        if (why) *why = "widget-agent.json does not parse";
        return false;
    }
    auto bounded = [](const json& o, const char* key) {
        return o.contains(key) && o[key].is_string() && o[key].get<std::string>().size() <= 2048 ? o[key].get<std::string>()
                                                                                                  : std::string();
    };
    const std::string preset = bounded(j, "preset");
    if (agent::find_preset(preset)) out->preset = preset;
    if (j.contains("providers") && j["providers"].is_object()) {
        for (auto it = j["providers"].begin(); it != j["providers"].end(); ++it) {
            if (!agent::find_preset(it.key()) || !it.value().is_object()) continue;
            AgentProviderChoice c;
            c.base_url = bounded(it.value(), "base_url");
            c.model = bounded(it.value(), "model");
            c.effort = bounded(it.value(), "effort");
            out->providers[it.key()] = c;
        }
    }
    return true;
}

bool write_agent_settings(const std::string& path, const AgentSettingsData& d, std::string* why) {
    return write_atomic(path, agent_settings_to_json(d).dump(1) + "\n", why);
}

// ---- the choice ---------------------------------------------------------------------------

bool agent_base_url_valid(const std::string& url) { return parse_url(url).ok; }

bool agent_url_is_loopback(const std::string& url) {
    const UrlParts p = parse_url(url);
    return p.ok && loopback_host(p.host);
}

AgentChoice agent_choice(const AgentSettingsData& d) {
    AgentChoice c;
    c.preset = agent::find_preset(d.preset);
    if (!c.preset) return c;
    const AgentProviderChoice pc = d.current();
    const agent::ProviderPreset& p = *c.preset;
    if (p.api == "claude") {
        c.base_url.clear();
    } else if (p.id == "custom") {
        c.base_url = strip_slashes(pc.base_url);
        c.base_url_editable = true;
    } else if (p.local) {
        c.base_url = strip_slashes(pc.base_url.empty() ? p.base_url : pc.base_url);
        c.base_url_editable = true;
    } else {
        c.base_url = strip_slashes(p.base_url);
    }
    c.model = pc.model;
    if (!p.efforts.empty()) c.effort = pc.effort;
    if (p.id == "custom") {
        c.key = agent::KeyNeed::optional;
        if (agent_base_url_valid(c.base_url)) c.account = agent::custom_key_account(c.base_url);
    } else {
        c.key = p.key;
        if (p.key != agent::KeyNeed::none) c.account = p.id;
    }
    c.loopback = p.api != "claude" && agent_url_is_loopback(c.base_url);
    return c;
}

std::vector<std::string> agent_base_url_warnings(const AgentChoice& c) {
    std::vector<std::string> out;
    if (!c.preset || c.preset->api == "claude" || !c.base_url_editable) return out;
    if (c.base_url.empty()) return out;
    const UrlParts u = parse_url(c.base_url);
    if (!u.ok) return {"Invalid address"};
    if (!loopback_host(u.host)) {
        out.push_back("Remote address");
        if (u.scheme == "http") out.push_back("Unencrypted");
    }
    return out;
}

std::string agent_gpu_note(bool live_attached, const AgentChoice& c) {
    return live_attached && c.preset && c.loopback ? "Shared GPU" : std::string();
}

std::string agent_cache_note(const AgentChoice& c, const AgentCapabilities& caps) {
    if (!c.preset || !c.loopback || !caps.context || !caps.kv_bytes_per_token) return {};
    if (*caps.context <= 0 || *caps.kv_bytes_per_token <= 0) return {};
    const double bytes = (double)*caps.context * (double)*caps.kv_bytes_per_token;
    if (bytes < (double)kLargeCacheBytes) return {};
    const double gb = bytes / 1e9;
    char text[64];
    std::snprintf(text, sizeof text, "Context cache about %.0f GB", std::round(gb));
    return text;
}

AgentCapabilities read_cached_capabilities(const std::string& cache_dir, const std::string& base_url,
                                           const std::string& model, double now) {
    AgentCapabilities caps;
    if (cache_dir.empty() || model.empty()) return caps;
    const std::string text = read_file((std::filesystem::path(cache_dir) / kCacheFile).string(), 1 << 20);
    const json j = json::parse(text, nullptr, false);
    if (!j.is_object() || j.value("version", 0) != 1 || !j.contains("entries") || !j["entries"].is_array()) return caps;
    for (const json& e : j["entries"]) {
        if (!e.is_object() || e.value("base_url", "") != strip_slashes(base_url) || e.value("model", "") != model) continue;
        const json result = e.value("result", json::object());
        const json over = e.value("overrides", json::object());
        const bool fresh = e.contains("probed_at") && e["probed_at"].is_number() &&
                           now - e["probed_at"].get<double>() <= kProbeTtlSeconds;
        caps.overrides = over.is_object() ? over : json::object();
        auto pick_bool = [&](const char* name, std::optional<bool>* value, std::string* source) {
            if (over.is_object() && over.contains(name) && over[name].is_boolean()) {
                *value = over[name].get<bool>();
                *source = "override";
            } else if (fresh && result.contains(name) && result[name].is_object() && result[name].contains("value") &&
                       result[name]["value"].is_boolean()) {
                *value = result[name]["value"].get<bool>();
                *source = result[name].value("source", "probe");
            }
        };
        if (fresh && result.contains("quirks") && result["quirks"].is_object() &&
            result["quirks"].contains("kv_bytes_per_token") && result["quirks"]["kv_bytes_per_token"].is_number_integer())
            caps.kv_bytes_per_token = result["quirks"]["kv_bytes_per_token"].get<long long>();
        pick_bool("tools", &caps.tools, &caps.tools_source);
        pick_bool("vision", &caps.vision, &caps.vision_source);
        if (over.is_object() && over.contains("context_length") && over["context_length"].is_number_integer()) {
            caps.context = over["context_length"].get<long long>();
            caps.context_source = "override";
        } else if (fresh && result.contains("context_length") && result["context_length"].is_object() &&
                   result["context_length"].contains("value") && result["context_length"]["value"].is_number_integer()) {
            caps.context = result["context_length"]["value"].get<long long>();
            caps.context_source = result["context_length"].value("source", "server");
        }
        break;
    }
    return caps;
}

AgentLaunch agent_launch(const AgentSettingsData& d, agent::KeyStore* keys, const std::string& cache_dir, double now) {
    AgentLaunch L;
    const AgentChoice c = agent_choice(d);
    if (!c.preset) return L.why = "No provider", L;
    L.local = c.loopback;
    L.args = {"--preset", c.preset->id};
    if (c.preset->api != "claude") {
        if (!agent_base_url_valid(c.base_url)) return L.why = "Invalid address", L;
        if (c.base_url_editable) L.args.insert(L.args.end(), {"--base-url", c.base_url});
        if (c.model.empty()) return L.why = "No model", L;
    }
    if (!c.model.empty()) L.args.insert(L.args.end(), {"--model", c.model});
    if (!c.effort.empty()) L.args.insert(L.args.end(), {"--effort", c.effort});
    if (!cache_dir.empty()) L.args.insert(L.args.end(), {"--cache-dir", cache_dir});
    L.account = placement_id(c);
    L.key_required = c.key == agent::KeyNeed::required;
    if (keys && L.key_required && !keys->has(c.account).present) return L.why = "No key", L;
    const AgentCapabilities caps = read_cached_capabilities(cache_dir, base_for_cache(c), model_for_cache(c), now);
    if (caps.tools && !*caps.tools) return L.why = "No tool calling", L;
    L.usable = true;
    return L;
}

agent::KeyStore* app_key_store(bool hidden) {
    if (hidden) {
        static agent::MemoryKeyStore memory;   // a hidden app never touches the system's store
        return &memory;
    }
    static std::unique_ptr<agent::KeyStore> system = agent::make_system_key_store();
    return system.get();
}

// ---- local Ollama first-run detection -----------------------------------------------------

namespace {

bool is_default_ollama_url(const std::string& url) {
    const UrlParts p = parse_url(url);
    return p.ok && p.scheme == "http" && (p.host == "localhost" || p.host == "127.0.0.1") && p.port == "11434" &&
           strip_slashes(p.path) == "/v1";
}

}  // namespace

LocalOllamaOffer probe_local_ollama(const std::string& address, int timeout_ms, const std::atomic<bool>* cancel) {
    LocalOllamaOffer out;
    const UrlParts u = parse_url(address);
    // Strict local-only guard: plain HTTP on 127.0.0.1 or localhost only, never DNS or remote hosts.
    if (!u.ok || u.scheme != "http" || (u.host != "127.0.0.1" && u.host != "localhost") || u.port.empty()) return out;
    const int port = std::stoi(u.port);
    if (port < 1 || port > 65535) return out;
    std::string base = "http://" + u.host + ":" + u.port;
    std::string path = strip_slashes(u.path);
    if (path.empty()) path = "/v1";
    else if (path.size() < 3 || path.compare(path.size() - 3, 3, "/v1") != 0) path += "/v1";
    const std::string normalized_base = base + path;

    caliper_builder::mcp::HttpLimits lim;
    const int total = std::clamp(timeout_ms, 50, 5000);
    lim.connect_timeout_ms = std::min(total, 250);
    lim.read_timeout_ms = total;
    lim.total_timeout_ms = total;
    lim.max_body_bytes = 1u << 20;

    caliper_builder::mcp::HttpRequest req;
    req.method = "GET";
    req.target = "/api/tags";
    const caliper_builder::mcp::HttpResponse resp =
        caliper_builder::mcp::loopback_http_request("127.0.0.1", port, req, lim, cancel);
    if (resp.ok() && resp.status == 200) {
        const json j = json::parse(resp.body, nullptr, false);
        if (!j.is_object() || !j.contains("models") || !j["models"].is_array()) return out;
        out.detected = true;
        out.base_url = normalized_base;
        std::string tool_candidate;
        std::string any_candidate;
        for (const json& item : j["models"]) {
            if (!item.is_object()) continue;
            std::string name;
            if (item.contains("name") && item["name"].is_string()) name = item["name"].get<std::string>();
            else if (item.contains("model") && item["model"].is_string()) name = item["model"].get<std::string>();
            if (name.empty() || name.size() > 256) continue;
            if (out.models.size() < 256) out.models.push_back(name);
            bool has_caps = false;
            bool supports_tools = false;
            if (item.contains("capabilities") && item["capabilities"].is_array()) {
                has_caps = true;
                for (const json& cap : item["capabilities"])
                    if (cap.is_string() && cap.get_ref<const std::string&>() == "tools") supports_tools = true;
            }
            if (supports_tools && tool_candidate.empty()) tool_candidate = name;
            if (!has_caps && any_candidate.empty()) any_candidate = name;
        }
        out.model = !tool_candidate.empty() ? tool_candidate : any_candidate;
        return out;
    }
    // Fallback when a very large /api/tags reply uses chunked transfer encoding:
    // GET /api/version is ~20 bytes with Content-Length and confirms Ollama.
    if (resp.error.code == caliper_codes::kHttpBadResponse && resp.error.message.find("transfer coding") != std::string::npos) {
        req.target = "/api/version";
        const caliper_builder::mcp::HttpResponse ver =
            caliper_builder::mcp::loopback_http_request("127.0.0.1", port, req, lim, cancel);
        if (ver.ok() && ver.status == 200) {
            const json j = json::parse(ver.body, nullptr, false);
            if (j.is_object() && j.contains("version") && j["version"].is_string()) {
                out.detected = true;
                out.base_url = normalized_base;
            }
        }
    }
    return out;
}

// ---- the probe's answer -------------------------------------------------------------------

std::string probe_problem_name(const std::string& code) {
    if (code == caliper_codes::kProbeUnreachable) return "Server unreachable";
    if (code == caliper_codes::kProbeTimeout) return "Timeout";
    if (code == caliper_codes::kProbeKeyRejected) return "Key rejected";
    if (code == caliper_codes::kProbeForbidden) return "Access refused";
    if (code == caliper_codes::kProbeModelUnavailable) return "Model unavailable";
    if (code == caliper_codes::kProbeServerError) return "Server error";
    if (code == caliper_codes::kProbeCutOff) return "Reply cut off";
    if (code == caliper_codes::kProbeNoKey) return "No key";
    if (code == caliper_codes::kAgentOffline) return "Offline";
    return "Probe failed";
}

AgentProbeAnswer parse_probe_answer(const std::string& text) {
    AgentProbeAnswer a;
    const json j = json::parse(text, nullptr, false);
    if (!j.is_object()) {
        a.failure = "No answer";
        return a;
    }
    a.ran = true;
    if (j.contains("models") && j["models"].is_array())
        for (const json& m : j["models"])
            if (m.is_string()) a.models.push_back(m.get<std::string>());
    const json caps = j.value("capabilities", json::object());
    auto cap = [&](const char* name) { return caps.is_object() && caps.contains(name) ? caps[name] : json::object(); };
    auto as_bool = [](const json& c, std::optional<bool>* v, std::string* src) {
        if (c.contains("value") && c["value"].is_boolean()) *v = c["value"].get<bool>();
        *src = c.value("source", std::string("unknown"));
    };
    as_bool(cap("tools"), &a.caps.tools, &a.caps.tools_source);
    as_bool(cap("vision"), &a.caps.vision, &a.caps.vision_source);
    const json ctx = cap("context_length");
    if (ctx.contains("value") && ctx["value"].is_number_integer()) a.caps.context = ctx["value"].get<long long>();
    a.caps.context_source = ctx.value("source", std::string("unknown"));
    if (j.contains("overrides") && j["overrides"].is_object()) a.caps.overrides = j["overrides"];
    const json quirks = j.value("quirks", json::object());
    if (quirks.is_object() && quirks.contains("kv_bytes_per_token") && quirks["kv_bytes_per_token"].is_number_integer())
        a.caps.kv_bytes_per_token = quirks["kv_bytes_per_token"].get<long long>();
    for (const json& e : j.value("errors", json::array())) {
        if (!e.is_object()) continue;
        const std::string name = probe_problem_name(e.value("code", ""));
        if (std::find(a.problems.begin(), a.problems.end(), name) == a.problems.end()) a.problems.push_back(name);
    }
    for (const json& w : j.value("warnings", json::array()))
        if (w.is_string()) a.warnings.push_back(w.get<std::string>());
    a.can_drive = j.value("can_drive_caliper", true);
    return a;
}

// ---- the layout ---------------------------------------------------------------------------

AgentSettingsMetrics AgentSettingsMetrics::for_text_scale(float s) {
    if (!(s > 0.0f)) s = 1.0f;
    AgentSettingsMetrics m;
    auto r = [s](float v) { return std::round(v * s); };
    m.row = r(m.row);
    m.line = r(m.line);
    m.pad = r(m.pad);
    m.gap = r(m.gap);
    m.button_pad = r(m.button_pad);
    m.label = r(m.label);
    m.field = r(m.field);
    m.column = r(m.column);
    m.min_w = r(m.min_w);
    m.margin = r(m.margin);
    return m;
}

namespace {

// The rows inside a window whose x, y and width are given; `bottom` gets the
// content's lowest edge.
AgentSettingsLayout layout_in_window(const AgentSettingsLayoutInput& in, const AgentSettingsMetrics& m,
                                     const WidgetMeasure& measure, const WidgetRect& window, float* bottom) {
    AgentSettingsLayout L;
    L.window = window;
    const WidgetRect& W = L.window;
    auto bw = [&](const std::string& label) { return std::round(measure(label, WidgetFont::label) + 2 * m.button_pad); };

    L.title = {W.x + m.pad, W.y + m.pad, W.w - 2 * m.pad, m.row};
    const float close_w = bw("Close");
    L.close = {L.title.right() - close_w, L.title.y, close_w, m.row};

    // Two columns when the window holds the left rows and the capabilities.
    const float inner = W.w - 2 * m.pad;
    L.two_columns = inner >= m.label + m.field + m.gap * 3 + m.column;
    const float left_w = L.two_columns ? inner - m.column - m.gap * 3 : inner;
    const float x0 = W.x + m.pad;
    const float fx = x0 + m.label;            // fields start after the label column
    const float fw = left_w - m.label;        // and take the rest of the left column
    float y = L.title.bottom() + m.gap * 2;

    // Keep the size selector above the scroll area and give it room for every choice.
    if (!in.zoom_choices.empty()) {
        float choice_w = 0.0f;
        for (const auto& choice : in.zoom_choices)
            choice_w = std::max(choice_w, measure(choice, WidgetFont::label));
        const float combo_w = std::ceil(choice_w) + 2 * m.button_pad + m.row;
        const float label_w = std::ceil(measure(kZoomLabel, WidgetFont::label));
        const float selector_w = label_w + m.gap + combo_w;
        const float side = std::max({m.row, bw(kZoomOut), bw("+")});
        const float reset_w = bw("Reset");
        const float full_w = selector_w + 2 * side + reset_w + 3 * m.gap;
        const float title_w = std::ceil(measure(std::string(caliper_names::kProductAgentTitle), WidgetFont::label));
        float right = L.close.x - 2 * m.gap;
        float top = L.title.y;
        if (right - x0 < title_w + m.gap + full_w) {
            right = L.title.right();
            top = L.title.bottom() + m.gap;
        }
        const bool show_buttons = full_w <= right - x0;
        const bool stack_label = selector_w > right - x0;
        const float left = std::max(x0, right - (show_buttons ? full_w : selector_w));
        L.zoom_label = {left, top, label_w, m.row};
        L.zoom_combo = {stack_label ? left : L.zoom_label.right() + m.gap,
                        stack_label ? L.zoom_label.bottom() + m.gap : top, combo_w, m.row};
        if (show_buttons) {
            L.zoom_out = {L.zoom_combo.right() + m.gap, top, side, m.row};
            L.zoom_in = {L.zoom_out.right() + m.gap, top, side, m.row};
            L.zoom_reset = {L.zoom_in.right() + m.gap, top, reset_w, m.row};
        }
        y = L.zoom_combo.bottom() + m.gap * 2;
        if (!in.zoom_note.empty() && inner > 0.0f) {
            const float text_w = measure(in.zoom_note, WidgetFont::label);
            const float lines = text_w <= inner ? 1.0f : std::ceil(text_w / inner) + 1.0f;
            L.zoom_note = {x0, L.zoom_combo.bottom() + m.gap, inner, lines * m.line};
            y = L.zoom_note.bottom() + m.gap * 2;
        }
    }

    // Buttons laid out in rows that wrap inside [fx, fx + fw).
    auto flow = [&](const std::vector<std::string>& labels, std::vector<WidgetRect>* out, int max_rows, int* folded) {
        float x = fx, row_y = y;
        int rows = 1;
        for (size_t i = 0; i < labels.size(); ++i) {
            const float b = std::min(bw(labels[i]), fw);
            if (x > fx && x + b > fx + fw) {
                if (rows == max_rows) {
                    if (folded) *folded = (int)(labels.size() - i);
                    break;
                }
                ++rows;
                x = fx;
                row_y += m.row + m.gap;
            }
            out->push_back({x, row_y, b, m.row});
            x += b + m.gap;
        }
        y = row_y + m.row + m.gap;
    };

    flow(in.presets, &L.presets, 3, nullptr);
    if (in.note) {
        L.note = {fx, y, std::min(fw, bw("Shared GPU")), m.line};
        y += m.line + m.gap;
    }
    if (in.ollama_offer) {
        const float tw = std::min(fw, bw("Ollama detected"));
        const float uw = std::min(fw, bw("Use Ollama"));
        L.ollama_tag = {fx, y, tw, m.row};
        if (tw + m.gap + uw <= fw) {
            L.use_ollama = {fx + tw + m.gap, y, uw, m.row};
        } else {
            y += m.row + m.gap;
            L.use_ollama = {fx, y, uw, m.row};
        }
        y += m.row + m.gap;
    }
    y += m.gap;

    L.base_url_label = {x0, y, m.label - m.gap, m.row};
    L.base_url = {fx, y, fw, m.row};
    y += m.row + m.gap;
    if (in.warnings > 0) {
        float x = fx;
        for (int i = 0; i < in.warnings; ++i) {
            const float b = bw(i == 0 ? "Remote address" : "Unencrypted");
            L.warnings.push_back({x, y, b, m.line});
            x += b + m.gap;
        }
        y += m.line + m.gap;
    }
    y += m.gap;

    L.model_label = {x0, y, m.label - m.gap, m.row};
    const float list_w = bw("List");
    L.model = {fx, y, std::max(0.0f, fw - list_w - m.gap), m.row};
    L.list = {fx + fw - list_w, y, list_w, m.row};
    y += m.row + m.gap;
    if (!in.models.empty()) flow(in.models, &L.models, 3, &L.models_folded);
    y += m.gap;

    if (!in.efforts.empty()) {
        L.effort_label = {x0, y, m.label - m.gap, m.row};
        flow(in.efforts, &L.efforts, 1, nullptr);
        y += m.gap;
    }

    if (in.key_row) {
        L.key_label = {x0, y, m.label - m.gap, m.row};
        const float status_w = std::max(bw("Not set"), bw("Set"));
        L.key_status = {fx, y, status_w, m.row};
        float x = L.key_status.right() + m.gap;
        if (in.key_field) {
            const float save = bw("Save"), cancel = in.key_set ? bw("Cancel") : 0.0f;
            const float field = std::max(0.0f, fx + fw - x - save - m.gap - (cancel > 0 ? cancel + m.gap : 0.0f));
            L.key_field = {x, y, field, m.row};
            x += field + m.gap;
            L.key_buttons.push_back({x, y, save, m.row});
            x += save + m.gap;
            if (cancel > 0) L.key_buttons.push_back({x, y, cancel, m.row});
        } else if (in.key_set) {
            for (const char* b : {"Replace", "Remove"}) {
                L.key_buttons.push_back({x, y, bw(b), m.row});
                x += bw(b) + m.gap;
            }
        }
        y += m.row + m.gap * 2;
    }

    // The capabilities: beside the model in two columns, else below.
    const float cx = L.two_columns ? x0 + left_w + m.gap * 3 : x0;
    const float cw = L.two_columns ? inner - left_w - m.gap * 3 : inner;
    float cy = L.two_columns ? L.base_url.y : y;
    L.caps = {cx, cy, cw, 0};
    L.caps_title = {cx, cy, cw, m.line};
    cy += m.line + m.gap;
    const float yes = bw("Yes"), no = bw("No"), autob = bw("Auto");
    auto cap_row = [&](WidgetRect* row, std::vector<WidgetRect>* buttons) {
        *row = {cx, cy, cw, m.row};
        float x = cx + cw - (yes + no + autob + 2 * m.gap);
        for (float b : {yes, no, autob}) {
            buttons->push_back({x, cy, b, m.row});
            x += b + m.gap;
        }
        cy += m.row + m.gap;
    };
    cap_row(&L.tools, &L.tools_buttons);
    cap_row(&L.vision, &L.vision_buttons);
    L.context = {cx, cy, cw, m.row};
    const float digits = std::round(measure("10000000", WidgetFont::mono) + 2 * m.button_pad);
    L.context_auto = {cx + cw - autob, cy, autob, m.row};
    L.context_field = {L.context_auto.x - m.gap - digits, cy, digits, m.row};
    cy += m.row + m.gap * 2;
    L.probe = {cx, cy, bw("Probe"), m.row};
    cy += m.row + m.gap;
    float px = cx;
    for (int i = 0; i < in.problems; ++i) {
        const float b = std::min(bw("Server unreachable"), cw);
        if (px > cx && px + b > cx + cw) {
            px = cx;
            cy += m.line + m.gap;
        }
        L.problems.push_back({px, cy, b, m.line});
        px += b + m.gap;
    }
    if (in.problems > 0) cy += m.line + m.gap;
    if (in.state) {
        L.state = {cx, cy, std::min(cw, bw("No tool calling")), m.line};
        cy += m.line + m.gap;
    }
    if (!in.cache_note.empty()) {
        L.cache_note = {cx, cy, std::min(cw, bw(in.cache_note)), m.line};
        cy += m.line + m.gap;
    }
    L.caps.h = cy - L.caps.y;

    // Permissions: in the left column under the key when there are two
    // columns, where the capabilities leave room; else under everything.
    if (in.permissions) {
        const float pw = L.two_columns ? left_w : inner;
        if (!L.two_columns) y = std::max(y, cy);
        y += m.gap * 2;
        L.perm_title = {x0, y, pw, m.line};
        y += m.line + m.gap;
        if (!in.perm_note.empty()) {
            // Room for the wrapped note: its width over the column's, with a
            // line to spare for the words a wrap moves down.
            const float width = measure(in.perm_note, WidgetFont::label);
            const float lines = std::ceil(width / std::max(1.0f, pw)) + 1.0f;
            L.perm_note = {x0, y, pw, lines * m.line};
            y += lines * m.line + m.gap;
        }
        const std::vector<std::string> modes = {"Ask", "Accept edits", "Read only", "Allow all"};
        auto mode_row = [&](WidgetRect* label, std::vector<WidgetRect>* buttons) {
            *label = {x0, y, m.label - m.gap, m.row};
            float x = fx;
            for (const auto& b : modes) {
                // A button that would pass the column's edge starts a line of its own.
                if (x > fx && x + bw(b) > x0 + pw) {
                    x = fx;
                    y += m.row + m.gap;
                }
                buttons->push_back({x, y, bw(b), m.row});
                x += bw(b) + m.gap;
            }
            y += m.row + m.gap;
        };
        mode_row(&L.chat_label, &L.chat_modes);
        mode_row(&L.mcp_label, &L.mcp_modes);
        L.rules_label = {x0, y, m.label - m.gap, m.row};
        const float revoke = bw("Revoke");
        const int shown = std::min(in.rules, kMaxRulesShown);
        for (int i = 0; i < shown; ++i) {
            L.rules.push_back({fx, y, std::max(0.0f, x0 + pw - fx - revoke - m.gap), m.row});
            L.revokes.push_back({x0 + pw - revoke, y, revoke, m.row});
            y += m.row + m.gap;
        }
        if (in.rules == 0 || in.rules > shown) {
            L.rules_more = {fx, y, std::max(0.0f, x0 + pw - fx), m.row};
            y += m.row + m.gap;
        }
    }
    // Python Features: below Permissions (when shown) and both columns, across
    // the full window width.
    if (!in.feature_titles.empty()) {
        const float fw_full = std::max(0.0f, inner);
        y = std::max(y, cy) + m.gap * 2;
        L.features_title = {x0, y, fw_full, m.line};
        y += m.line + m.gap;
        if (!in.feature_note.empty()) {
            const float width = measure(in.feature_note, WidgetFont::label);
            const float lines = std::ceil(width / std::max(1.0f, fw_full)) + 1.0f;
            L.features_note = {x0, y, fw_full, lines * m.line};
            y += lines * m.line + m.gap;
        }
        const size_t count = in.feature_titles.size();
        L.feature_labels.reserve(count);
        L.feature_buttons.reserve(count);
        L.feature_secondary_buttons.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            const std::string action = (i < in.feature_actions.size() && !in.feature_actions[i].empty())
                                           ? in.feature_actions[i]
                                           : std::string("Install");
            const std::string secondary =
                (i < in.feature_secondary_actions.size()) ? in.feature_secondary_actions[i] : std::string();
            WidgetRect pri_rect{};
            WidgetRect sec_rect{};
            float label_w = 0.0f;
            if (!secondary.empty()) {
                float pri_w = bw(action);
                float sec_w = bw(secondary);
                const float max_ctrl = fw_full * 0.45f;
                if (pri_w + m.gap + sec_w > max_ctrl) {
                    const float scale = max_ctrl / std::max(1.0f, pri_w + m.gap + sec_w);
                    pri_w = std::floor(pri_w * scale);
                    sec_w = std::floor(sec_w * scale);
                }
                sec_rect = {x0 + fw_full - sec_w, y, sec_w, m.row};
                pri_rect = {sec_rect.x - m.gap - pri_w, y, pri_w, m.row};
                label_w = std::max(0.0f, pri_rect.x - m.gap - x0);
            } else {
                const float btn_w = std::min(fw_full * 0.45f, bw(action));
                pri_rect = {x0 + fw_full - btn_w, y, btn_w, m.row};
                label_w = std::max(0.0f, fw_full - btn_w - m.gap);
            }
            const bool wrap = i < in.feature_wrap_summary.size() && in.feature_wrap_summary[i] &&
                              i < in.feature_summaries.size() && !in.feature_summaries[i].empty();
            float row_h = m.row;
            if (wrap) {
                const float sw = measure(in.feature_summaries[i], WidgetFont::label);
                const float lines = std::ceil(sw / std::max(1.0f, label_w)) + 1.0f;
                row_h = std::max(m.row, m.line + lines * m.line);
            }
            L.feature_labels.push_back({x0, y, label_w, row_h});
            L.feature_buttons.push_back(pri_rect);
            L.feature_secondary_buttons.push_back(sec_rect);
            y += row_h + m.gap;
        }
    }
    // Demos: below Python Features (or below Permissions/Capabilities), across
    // the full window width.
    if (in.show_demos) {
        const float fw_full = std::max(0.0f, inner);
        auto wrapped_lines = [&](const std::string& text, float col_w) -> float {
            if (text.empty()) return 0.0f;
            const float tw = measure(text, WidgetFont::label);
            if (tw <= col_w * 0.85f) return 1.0f;
            return std::ceil(tw / std::max(1.0f, col_w)) + 1.0f;
        };
        y = std::max(y, cy) + m.gap * 2;
        L.demos_title = {x0, y, fw_full, m.line};
        y += m.line + m.gap;
        if (!in.demo_note.empty()) {
            const float lines = wrapped_lines(in.demo_note, fw_full);
            L.demos_note = {x0, y, fw_full, lines * m.line};
            y += lines * m.line + m.gap;
        }
        if (!in.demo_progress.empty()) {
            const float lines = wrapped_lines(in.demo_progress, fw_full);
            L.demos_progress = {x0, y, fw_full, lines * m.line};
            y += lines * m.line + m.gap;
        }
        L.demo_rows.reserve(in.demos.size());
        for (const DemoRowLayoutInput& d : in.demos) {
            DemoRowLayout row;
            float rx = x0 + fw_full;
            if (!d.secondary_action.empty()) {
                const float w = std::min(fw_full * 0.25f, bw(d.secondary_action));
                row.secondary_button = {rx - w, y, w, m.row};
                rx = row.secondary_button.x - m.gap;
            }
            if (!d.primary_action.empty()) {
                const float w = std::min(fw_full * 0.30f, bw(d.primary_action));
                row.primary_button = {rx - w, y, w, m.row};
                rx = row.primary_button.x - m.gap;
            }
            if (!d.status.empty()) {
                const float w = std::min(fw_full * 0.35f, bw(d.status));
                row.status = {rx - w, y, w, m.row};
                rx = row.status.x - m.gap;
            }
            const float label_w = std::max(0.0f, rx - x0);
            float label_h = m.row;
            if (!d.meta.empty()) {
                const float meta_lines = wrapped_lines(d.meta, label_w);
                label_h = std::max(m.row, m.line + 2.0f + meta_lines * m.line);
            }
            row.label = {x0, y, label_w, label_h};
            y += label_h + m.gap;

            if (!d.license_prompt.empty()) {
                const float box_pad = m.gap;
                const float box_inner = std::max(0.0f, fw_full - 2.0f * box_pad);
                const float accept_w = bw("Accept & Install");
                const float cancel_w = bw("Cancel");
                const float btns_w = accept_w + m.gap + cancel_w;
                if (box_inner - btns_w - m.gap >= 160.0f) {
                    const float text_w = box_inner - btns_w - m.gap;
                    const float text_lines = wrapped_lines(d.license_prompt, text_w);
                    const float inner_h = std::max(m.row, text_lines * m.line);
                    row.license_box = {x0, y, fw_full, inner_h + 2.0f * box_pad};
                    row.license_text = {x0 + box_pad, y + box_pad, text_w, inner_h};
                    const float btn_y = y + box_pad + std::round((inner_h - m.row) * 0.5f);
                    row.license_cancel = {x0 + fw_full - box_pad - cancel_w, btn_y, cancel_w, m.row};
                    row.license_accept = {row.license_cancel.x - m.gap - accept_w, btn_y, accept_w, m.row};
                } else {
                    const float text_w = box_inner;
                    const float text_lines = std::max(1.0f, wrapped_lines(d.license_prompt, text_w));
                    const float text_h = text_lines * m.line;
                    row.license_box = {x0, y, fw_full, text_h + m.gap + m.row + 2.0f * box_pad};
                    row.license_text = {x0 + box_pad, y + box_pad, text_w, text_h};
                    const float btn_y = row.license_text.bottom() + m.gap;
                    const float aw = std::min(accept_w, box_inner);
                    const float cw = std::min(cancel_w, std::max(0.0f, box_inner - aw - m.gap));
                    row.license_accept = {x0 + box_pad, btn_y, aw, m.row};
                    row.license_cancel = {row.license_accept.right() + m.gap, btn_y, cw, m.row};
                }
                y = row.license_box.bottom() + m.gap;
            }
            L.demo_rows.push_back(row);
        }
    }
    *bottom = std::max(y, cy);
    return L;
}

}  // namespace

AgentSettingsLayout layout_agent_settings(const AgentSettingsLayoutInput& in, const AgentSettingsMetrics& m,
                                          const WidgetMeasure& measure) {
    // One placement rule at every size: a share of the work area's width,
    // centred across it; the top at a fixed share of its height from its top
    // edge; as tall as the content, moving up only when the content would
    // pass the area's bottom margin.
    const WidgetRect& A = in.area;
    const float w = std::round(std::max(std::min(m.min_w, A.w - 2 * m.margin), std::min(A.w * m.share_w, A.w - 2 * m.margin)));
    const float avail = std::max(0.0f, A.h - 2 * m.margin);
    const float x = std::round(A.x + (A.w - w) * 0.5f);
    float bottom = 0;
    layout_in_window(in, m, measure, {x, A.y + m.margin, w, avail}, &bottom);
    const float content_h = std::round(bottom - (A.y + m.margin) + m.pad);
    const float h = std::round(std::min(avail, content_h));
    float top = A.y + std::max(m.margin, std::round(A.h * m.top_share));
    if (top + h > A.bottom() - m.margin) top = std::max(A.y + m.margin, A.bottom() - m.margin - h);
    AgentSettingsLayout L = layout_in_window(in, m, measure, {x, std::round(top), w, h}, &bottom);
    L.content_h = content_h;
    return L;
}

namespace {

FirstLaunchLayout layout_first_launch_in_window(const FirstLaunchLayoutInput& in, const AgentSettingsMetrics& m,
                                                const WidgetMeasure& measure, const WidgetRect& window,
                                                float* bottom) {
    FirstLaunchLayout L;
    L.window = window;
    const WidgetRect& W = L.window;
    auto bw = [&](const std::string& label) {
        return std::round(measure(label, WidgetFont::label) + 2 * m.button_pad);
    };
    auto wrapped_h = [&](const std::string& text, float col_w) -> float {
        if (text.empty()) return 0.0f;
        const float tw = measure(text, WidgetFont::label);
        const float lines = std::ceil(tw / std::max(1.0f, col_w)) + 1.0f;
        return lines * m.line;
    };

    const float x0 = W.x + m.pad;
    const float inner = std::max(0.0f, W.w - 2 * m.pad);
    const std::string close_label = in.close_label.empty() ? std::string("Later") : in.close_label;
    const float close_w = std::min(inner * 0.45f, bw(close_label));
    L.title = {x0, W.y + m.pad, std::max(0.0f, inner - close_w - m.gap), m.row};
    L.close = {x0 + inner - close_w, W.y + m.pad, close_w, m.row};

    float y = L.title.bottom() + m.gap * 2;
    if (!in.subtitle.empty()) {
        const float sh = wrapped_h(in.subtitle, inner);
        L.subtitle = {x0, y, inner, sh};
        y += sh + m.gap * 2;
    }

    auto place_step = [&](const std::string& title, const std::string& summary, const std::string& action,
                          bool show_skip, WidgetRect* r_title, WidgetRect* r_summary, WidgetRect* r_action,
                          WidgetRect* r_skip) {
        if (title.empty()) return;
        const std::string act_label = action.empty() ? std::string("Install") : action;
        float skip_w = 0.0f;
        float act_w = bw(act_label);
        if (show_skip) {
            skip_w = bw("Skip");
            const float max_ctrl = inner * 0.50f;
            if (act_w + m.gap + skip_w > max_ctrl) {
                const float scale = max_ctrl / std::max(1.0f, act_w + m.gap + skip_w);
                act_w = std::floor(act_w * scale);
                skip_w = std::floor(skip_w * scale);
            }
            *r_skip = {x0 + inner - skip_w, y, skip_w, m.row};
            *r_action = {r_skip->x - m.gap - act_w, y, act_w, m.row};
        } else {
            act_w = std::min(inner * 0.45f, act_w);
            *r_action = {x0 + inner - act_w, y, act_w, m.row};
            *r_skip = {};
        }
        const float title_w = std::max(0.0f, r_action->x - m.gap - x0);
        *r_title = {x0, y, title_w, m.row};
        y += m.row + m.gap * 0.5f;
        if (!summary.empty()) {
            const float sh = wrapped_h(summary, inner);
            *r_summary = {x0, y, inner, sh};
            y += sh + m.gap * 2;
        } else {
            y += m.gap;
        }
    };

    place_step(in.cli_title, in.cli_summary, in.cli_action, in.cli_skip, &L.cli_title, &L.cli_summary, &L.cli_action,
               &L.cli_skip);
    place_step(in.python_title, in.python_summary, in.python_action, in.python_skip, &L.python_title, &L.python_summary,
               &L.python_action, &L.python_skip);

    if (!in.feature_titles.empty()) {
        y += m.gap;
        L.features_title = {x0, y, inner, m.line};
        y += m.line + m.gap;
        const size_t count = in.feature_titles.size();
        L.feature_labels.reserve(count);
        L.feature_buttons.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            const std::string action = (i < in.feature_actions.size() && !in.feature_actions[i].empty())
                                           ? in.feature_actions[i]
                                           : std::string("Install");
            const float btn_w = std::min(inner * 0.45f, bw(action));
            const float label_w = std::max(0.0f, inner - btn_w - m.gap);
            L.feature_labels.push_back({x0, y, label_w, m.row});
            L.feature_buttons.push_back({x0 + inner - btn_w, y, btn_w, m.row});
            y += m.row + m.gap;
        }
    }

    if (!in.note.empty()) {
        y += m.gap;
        const float nh = wrapped_h(in.note, inner);
        L.note = {x0, y, inner, nh};
        y += nh + m.gap;
    }

    *bottom = y;
    return L;
}

}  // namespace

FirstLaunchLayout layout_first_launch_setup(const FirstLaunchLayoutInput& in, const AgentSettingsMetrics& m,
                                            const WidgetMeasure& measure) {
    const WidgetRect& A = in.area;
    const float max_w = std::max(0.0f, A.w - 2 * m.margin);
    const float target_w = std::min(A.w * m.share_w, std::round(m.min_w * 1.32f));
    const float w = std::round(std::min(max_w, std::max(std::min(m.min_w, max_w), target_w)));
    const float avail = std::max(0.0f, A.h - 2 * m.margin);
    const float x = std::round(A.x + (A.w - w) * 0.5f);
    float bottom = 0.0f;
    layout_first_launch_in_window(in, m, measure, {x, A.y + m.margin, w, avail}, &bottom);
    const float content_h = std::round(bottom - (A.y + m.margin) + m.pad);
    const float h = std::round(std::min(avail, content_h));
    float top = A.y + std::max(m.margin, std::round(A.h * m.top_share));
    if (top + h > A.bottom() - m.margin) top = std::max(A.y + m.margin, A.bottom() - m.margin - h);
    FirstLaunchLayout L = layout_first_launch_in_window(in, m, measure, {x, std::round(top), w, h}, &bottom);
    L.content_h = content_h;
    return L;
}

// ---- the component ------------------------------------------------------------------------

namespace {

// What the frame thread and a probe's thread share; the thread may outlive
// the settings.
struct ProbeShared {
    std::mutex m;
    bool done = false;
    acp::RunResult result;
    bool cancel = false;     // the settings went or the app quits: end the child
    std::int64_t pid = 0;    // the child's, while it runs and is not reaped
};

// Ends a probe's child and the processes it started, at once and without
// waiting; its thread reaps it.
void end_child(std::int64_t pid) {
#ifndef _WIN32
    if (pid <= 0) return;
    ::kill(-(pid_t)pid, SIGKILL);   // its own process group
    ::kill((pid_t)pid, SIGKILL);
#else
    (void)pid;
#endif
}

// The probe's child, on the probe's own thread: run_process()'s reading loop,
// which also ends the child when the settings ask it to. While it reads, the
// child is never reaped, so its pid, published in `shared`, names it alone
// and shutdown() may signal it from the frame thread; the pid is withdrawn
// before this thread reaps it.
void run_probe_child(const std::shared_ptr<ProbeShared>& shared, const acp::SpawnOptions& spawn,
                     int timeout_ms) {
    constexpr std::size_t kMaxOutput = 4u << 20;
    acp::RunResult r;
    std::unique_ptr<acp::Process> p = acp::Process::spawn(spawn, &r.error);
    if (p) {
        bool cancelled = false;
        {
            std::lock_guard<std::mutex> lock(shared->m);
            shared->pid = p->pid();
            cancelled = shared->cancel;
        }
        p->close_stdin();
        caliper_host::ProgressWatchdog watchdog(timeout_ms);
        bool out_open = true, err_open = true;
        std::vector<char> buf(16 * 1024);
        auto take = [&](acp::IoStatus st, std::size_t got, std::string* sink, bool* truncated, bool* open) {
            if (st == acp::IoStatus::ok) {
                if (got > 0) watchdog.touch(static_cast<std::uint64_t>(got));
                const std::size_t room = kMaxOutput > sink->size() ? kMaxOutput - sink->size() : 0;
                sink->append(buf.data(), std::min(got, room));
                if (got > room) *truncated = true;
            } else if (st == acp::IoStatus::eof || st == acp::IoStatus::error) {
                *open = false;
            }
        };
        while (!cancelled && (out_open || err_open)) {
            if (watchdog.expired()) {
                r.timed_out = true;
                break;
            }
            std::size_t got = 0;
            if (out_open) {
                const acp::IoStatus st = p->read_stdout(buf.data(), buf.size(), &got, 50);
                take(st, got, &r.out, &r.out_truncated, &out_open);
            }
            if (err_open) {
                got = 0;
                const acp::IoStatus st = p->read_stderr(buf.data(), buf.size(), &got, out_open ? 0 : 50);
                take(st, got, &r.err, &r.err_truncated, &err_open);
            }
            std::lock_guard<std::mutex> lock(shared->m);
            cancelled = shared->cancel;
        }
        {
            std::lock_guard<std::mutex> lock(shared->m);
            shared->pid = 0;
            cancelled = cancelled || shared->cancel;
        }
        if (cancelled || r.timed_out) {
            r.status = p->terminate(2000);
        } else {
            // Both streams closed: the child is ending. Wait for it within a
            // bounded reaping window, and end it if the settings go meanwhile.
            const std::int64_t reap_ms = timeout_ms > 0 ? std::min<std::int64_t>(timeout_ms, 5000) : 5000;
            watchdog.reset(reap_ms);
            while (!p->wait_for(50, &r.status)) {
                bool c = false;
                {
                    std::lock_guard<std::mutex> lock(shared->m);
                    c = shared->cancel;
                }
                if (c || watchdog.expired()) {
                    r.timed_out = !c;
                    r.status = p->terminate(2000);
                    break;
                }
            }
        }
    }
    std::lock_guard<std::mutex> lock(shared->m);
    shared->result = std::move(r);
    shared->done = true;
}

constexpr const char* kUvMissingNote = "uv was not found in the managed runtime or on PATH";
constexpr int kFeatureInstallTimeoutMs = 30 * 60 * 1000;

std::string trim_ascii(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && static_cast<unsigned char>(s[a]) <= 0x20) ++a;
    size_t b = s.size();
    while (b > a && static_cast<unsigned char>(s[b - 1]) <= 0x20) --b;
    return s.substr(a, b - a);
}

std::string sanitize_single_line(const std::string& s) {
    std::string out;
    out.reserve(std::min<size_t>(s.size(), 180));
    bool prev_space = false;
    for (unsigned char c : s) {
        if (c <= 0x20 || c == 0x7F) {
            if (!out.empty() && !prev_space) {
                out.push_back(' ');
                prev_space = true;
            }
            continue;
        }
        if (out.size() >= 160 && (c & 0xC0) != 0x80) {
            out += "...";
            break;
        }
        out.push_back(static_cast<char>(c));
        prev_space = false;
    }
    return trim_ascii(out);
}

std::string last_non_empty_line(const std::string& text) {
    std::string last;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t end = text.find_first_of("\r\n", pos);
        if (end == std::string::npos) end = text.size();
        const std::string line = sanitize_single_line(text.substr(pos, end - pos));
        if (!line.empty()) last = line;
        pos = end + 1;
    }
    return last;
}

std::string strip_caliper_prefix(std::string line) {
    constexpr const char* kPrefix = "caliper: ";
    if (line.rfind(kPrefix, 0) == 0) line.erase(0, 9);
    return trim_ascii(line);
}

std::string extract_install_error_note(const std::string& err, const std::string& out,
                                       bool timed_out, const caliper_builder::Error& spawn_err,
                                       const char* verb = "Install") {
    if (spawn_err) {
        const std::string msg = sanitize_single_line(spawn_err.message);
        return msg.empty() ? (std::string(verb) + " failed") : msg;
    }
    if (timed_out) return std::string(verb) + " timed out";
    if (const std::string line = last_non_empty_line(err); !line.empty()) return strip_caliper_prefix(line);
    if (const std::string line = last_non_empty_line(out); !line.empty()) return strip_caliper_prefix(line);
    return std::string(verb) + " failed";
}

std::string demo_kind_label(const std::string& kind) {
    if (kind == "built in") return "Built in";
    if (kind == "external") return "External";
    return kind;
}

std::string demo_status_label(DemoInstallStatus status) {
    switch (status) {
        case DemoInstallStatus::BuiltIn: return "Built in";
        case DemoInstallStatus::NotInstalled: return "Not installed";
        case DemoInstallStatus::Installed: return "Installed";
        case DemoInstallStatus::UpdateAvailable: return "Update available";
    }
    return "Not installed";
}

std::string join_demo_licenses(const std::vector<std::string>& licenses) {
    std::string out;
    for (size_t i = 0; i < licenses.size(); ++i) {
        if (i > 0) out += ", ";
        out += licenses[i];
    }
    return out;
}

std::string demo_meta_line(const DemoStatus& d) {
    std::string out = demo_kind_label(d.spec.kind);
    out += " \xc2\xb7 ";
    out += format_demo_size(d.total_download_bytes, d.any_size_estimate);
    const std::string lics = join_demo_licenses(d.combined_licenses);
    if (!lics.empty()) {
        out += " \xc2\xb7 ";
        out += lics;
    }
    return out;
}

std::string demo_license_prompt_text(const DemoStatus& d) {
    const std::string lics = join_demo_licenses(d.combined_licenses);
    return lics.empty() ? std::string("License: Review demo repository terms before installing.")
                        : ("License: " + lics);
}

constexpr const char* kFirstLaunchSubtitle =
    "Optional setup for a disk-image install. Skipped steps stay available in Settings (\xe2\x8c\x98,).";

bool read_first_launch_state(const std::string& path, bool* cli_skipped, bool* python_skipped) {
    *cli_skipped = false;
    *python_skipped = false;
    if (path.empty()) return true;
    const std::string text = read_file(path, 64 << 10);
    if (text.empty()) return true;
    const json j = json::parse(text, nullptr, false);
    if (!j.is_object()) return false;
    if (j.contains("cli_skipped") && j["cli_skipped"].is_boolean()) {
        *cli_skipped = j["cli_skipped"].get<bool>();
    }
    if (j.contains("python_skipped") && j["python_skipped"].is_boolean()) {
        *python_skipped = j["python_skipped"].get<bool>();
    }
    return true;
}

bool write_first_launch_state(const std::string& path, bool cli_skipped, bool python_skipped, std::string* why) {
    if (path.empty()) return true;
    const json j = {{"cli_skipped", cli_skipped}, {"python_skipped", python_skipped}};
    return write_atomic(path, j.dump(1) + "\n", why);
}

}  // namespace

struct AgentSettings::OllamaDetectShared {
    std::mutex m;
    std::atomic<bool> cancel{false};
    bool done = false;
    LocalOllamaOffer offer;
};

struct AgentSettings::FeatureProbeShared {
    std::mutex m;
    std::atomic<bool> cancel{false};
    bool done = false;
    bool probe_setup = false;
    SetupEnvironmentState state;
    bool probe_demos_flag = false;
    DemoCatalogState demos;
    std::string demo_error;
};

struct AgentSettings::FeatureInstallShared {
    enum class Kind { feature, remove_feature, cli, runtime };

    std::mutex m;
    std::atomic<bool> cancel{false};
    bool done = false;
    std::int64_t pid = 0;   // active child pid while running and not yet reaped
    Kind kind = Kind::feature;
    bool from_first_launch = false;
    std::string feature_id;
    std::string feature_title;
    bool ok = false;
    std::string note;
    SetupEnvironmentState state;
    DemoCatalogState demos;
    std::string demo_error;

    static void run(const std::shared_ptr<FeatureInstallShared>& shared,
                    const acp::SpawnOptions& spawn,
                    const std::string& runtime_dir,
                    const std::string& installer_script,
                    const std::string& home_dir,
                    const std::string& demo_catalog_path) {
        constexpr std::size_t kMaxOutput = 4u << 20;
        if (shared->cancel.load()) {
            std::lock_guard<std::mutex> lock(shared->m);
            shared->done = true;
            return;
        }

        acp::RunResult r;
        std::unique_ptr<acp::Process> p = acp::Process::spawn(spawn, &r.error);
        if (p) {
            bool cancelled = false;
            {
                std::lock_guard<std::mutex> lock(shared->m);
                cancelled = shared->cancel.load();
                if (!cancelled) shared->pid = p->pid();
            }
            if (cancelled) {
                end_child(p->pid());
                r.status = p->terminate(0);
            } else {
                p->close_stdin();
                const auto deadline =
                    std::chrono::steady_clock::now() + std::chrono::milliseconds(kFeatureInstallTimeoutMs);
                bool out_open = true, err_open = true;
                std::vector<char> buf(16 * 1024);
                auto take = [&](acp::IoStatus st, std::size_t got, std::string* sink, bool* truncated, bool* open) {
                    if (st == acp::IoStatus::ok) {
                        const std::size_t room = kMaxOutput > sink->size() ? kMaxOutput - sink->size() : 0;
                        sink->append(buf.data(), std::min(got, room));
                        if (got > room) *truncated = true;
                    } else if (st == acp::IoStatus::eof || st == acp::IoStatus::error) {
                        *open = false;
                    }
                };
                while (!cancelled && (out_open || err_open)) {
                    if (std::chrono::steady_clock::now() >= deadline) {
                        r.timed_out = true;
                        break;
                    }
                    if (out_open) {
                        std::size_t got = 0;
                        acp::IoStatus st = p->read_stdout(buf.data(), buf.size(), &got, 50);
                        take(st, got, &r.out, &r.out_truncated, &out_open);
                        while (out_open && st == acp::IoStatus::ok && !shared->cancel.load()) {
                            got = 0;
                            st = p->read_stdout(buf.data(), buf.size(), &got, 0);
                            take(st, got, &r.out, &r.out_truncated, &out_open);
                        }
                    }
                    if (err_open && !shared->cancel.load()) {
                        std::size_t got = 0;
                        acp::IoStatus st = p->read_stderr(buf.data(), buf.size(), &got, out_open ? 0 : 50);
                        take(st, got, &r.err, &r.err_truncated, &err_open);
                        while (err_open && st == acp::IoStatus::ok && !shared->cancel.load()) {
                            got = 0;
                            st = p->read_stderr(buf.data(), buf.size(), &got, 0);
                            take(st, got, &r.err, &r.err_truncated, &err_open);
                        }
                    }
                    cancelled = shared->cancel.load();
                }
                {
                    std::lock_guard<std::mutex> lock(shared->m);
                    shared->pid = 0;
                    cancelled = cancelled || shared->cancel.load();
                }
                if (cancelled) {
                    r.status = p->terminate(0);
                } else if (r.timed_out) {
                    r.status = p->terminate(2000);
                } else {
                    const auto reap_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                    while (!p->wait_for(50, &r.status)) {
                        if (shared->cancel.load()) {
                            cancelled = true;
                            r.status = p->terminate(0);
                            break;
                        }
                        if (std::chrono::steady_clock::now() >= reap_deadline) {
                            r.timed_out = true;
                            r.status = p->terminate(2000);
                            break;
                        }
                    }
                }
            }
        }

        if (shared->cancel.load()) {
            std::lock_guard<std::mutex> lock(shared->m);
            shared->done = true;
            return;
        }

        const bool ok = r.error.ok() && !r.timed_out && r.status.success();
        std::string note;
        if (!ok) {
            const char* verb = shared->kind == Kind::remove_feature ? "Remove" : "Install";
            note = extract_install_error_note(r.err, r.out, r.timed_out, r.error, verb);
        }
        SetupEnvironmentState refreshed = probe_setup_environment(runtime_dir, installer_script, home_dir);
        if (shared->cancel.load()) {
            std::lock_guard<std::mutex> lock(shared->m);
            shared->done = true;
            return;
        }
        std::string demo_err;
        const std::string resolved_rt = refreshed.runtime_dir.empty() ? runtime_dir : refreshed.runtime_dir;
        DemoCatalogState refreshed_demos =
            probe_demos(resolved_rt, demo_catalog_path, &refreshed, &demo_err);
        if (shared->cancel.load()) {
            std::lock_guard<std::mutex> lock(shared->m);
            shared->done = true;
            return;
        }
        std::lock_guard<std::mutex> lock(shared->m);
        shared->ok = ok;
        shared->note = std::move(note);
        shared->state = std::move(refreshed);
        shared->demos = std::move(refreshed_demos);
        shared->demo_error = std::move(demo_err);
        shared->done = true;
    }
};

struct AgentSettings::DemoActionShared {
    enum class Kind { install, update, remove };

    std::mutex m;
    std::atomic<bool> cancel{false};
    bool done = false;
    std::int64_t pid = 0;   // active child pid while running and not yet reaped
    Kind kind = Kind::install;
    std::string demo_id;
    std::string demo_title;
    std::string progress;
    bool ok = false;
    std::string note;
    bool has_setup_state = false;
    SetupEnvironmentState setup_state;
    DemoCatalogState demos_state;
    std::string demo_probe_error;

    static void run(const std::shared_ptr<DemoActionShared>& shared,
                    const std::string& runtime_dir,
                    const std::string& installer_script,
                    const std::string& home_dir,
                    const std::string& demo_catalog_path,
                    bool probe_setup) {
        if (shared->cancel.load()) {
            std::lock_guard<std::mutex> lock(shared->m);
            shared->done = true;
            return;
        }

        DemoInstallOptions opts;
        opts.accept_license = true;
        opts.no_models = false;
        opts.json_output = false;
        opts.override_runtime_dir = runtime_dir;
        opts.override_catalog_path = demo_catalog_path;
        opts.cancel = &shared->cancel;
        opts.on_child_pid = [shared](std::int64_t child_pid) {
            std::lock_guard<std::mutex> lock(shared->m);
            if (child_pid > 0 && shared->cancel.load()) {
                end_child(child_pid);
                shared->pid = 0;
            } else {
                shared->pid = child_pid;
            }
        };
        opts.on_progress = [shared](const std::string& line) {
            const std::string clean = sanitize_single_line(line);
            if (clean.empty()) return;
            std::lock_guard<std::mutex> lock(shared->m);
            shared->progress = clean;
        };

        std::ostringstream out_ss;
        std::ostringstream err_ss;
        int rc = 1;
        if (shared->kind == Kind::install) {
            rc = caliper_host::install_demo(shared->demo_id, opts, out_ss, err_ss);
        } else if (shared->kind == Kind::update) {
            rc = caliper_host::update_demos(shared->demo_id, opts, out_ss, err_ss);
        } else {
            rc = caliper_host::remove_demo(shared->demo_id, opts, out_ss, err_ss);
        }

        if (shared->cancel.load()) {
            std::lock_guard<std::mutex> lock(shared->m);
            shared->done = true;
            return;
        }

        const bool ok = (rc == 0);
        std::string note;
        if (!ok) {
            const char* verb = shared->kind == Kind::install ? "Install"
                               : shared->kind == Kind::update ? "Update"
                                                              : "Remove";
            note = extract_install_error_note(err_ss.str(), out_ss.str(), false, {}, verb);
        }

        SetupEnvironmentState refreshed_setup;
        if (probe_setup) {
            refreshed_setup = probe_setup_environment(runtime_dir, installer_script, home_dir);
            if (shared->cancel.load()) {
                std::lock_guard<std::mutex> lock(shared->m);
                shared->done = true;
                return;
            }
        }
        std::string probe_err;
        const SetupEnvironmentState empty_setup;
        const std::string resolved_rt =
            (probe_setup && !refreshed_setup.runtime_dir.empty()) ? refreshed_setup.runtime_dir : runtime_dir;
        DemoCatalogState refreshed_demos = probe_demos(
            resolved_rt, demo_catalog_path, probe_setup ? &refreshed_setup : &empty_setup, &probe_err);
        if (shared->cancel.load()) {
            std::lock_guard<std::mutex> lock(shared->m);
            shared->done = true;
            return;
        }

        std::lock_guard<std::mutex> lock(shared->m);
        shared->ok = ok;
        shared->note = std::move(note);
        shared->has_setup_state = probe_setup;
        shared->setup_state = std::move(refreshed_setup);
        shared->demos_state = std::move(refreshed_demos);
        shared->demo_probe_error = std::move(probe_err);
        shared->done = true;
    }
};

struct AgentSettings::Runner {
    std::shared_ptr<ProbeShared> shared;
    bool list_only = false;
    std::string list_key;   // the preset and base URL a list belongs to
    std::string for_key;    // the base URL and model a probe belongs to
};

AgentSettings::AgentSettings() = default;

AgentSettings::~AgentSettings() { shutdown(); }

void AgentSettings::start(Options o) {
    shutdown();
    options_ = std::move(o);
    ollama_offer_ = {};
    setup_state_ = {};
    setup_probed_ = false;
    cli_skipped_ = false;
    python_skipped_ = false;
    first_launch_dismissed_ = false;
    first_launch_features_session_ = false;
    first_launch_shown_ = false;
    installing_step_.clear();
    installing_feature_.clear();
    removing_feature_.clear();
    feature_note_.clear();
    demos_state_ = {};
    demos_probed_ = false;
    active_demo_id_.clear();
    active_demo_verb_.clear();
    demo_progress_.clear();
    demo_note_.clear();
    pending_license_demo_id_.clear();
    std::string why;
    if (!read_agent_settings(options_.settings_path, &data_, &why) && options_.log)
        options_.log("settings", std::string(caliper_names::kProductAgentTitle), why);
    read_first_launch_state(options_.first_launch_path, &cli_skipped_, &python_skipped_);
    // First run with no provider set up: one short local-only probe on loopback.
    if (data_.preset.empty() && !options_.ollama_detect_url.empty()) {
        auto shared = std::make_shared<OllamaDetectShared>();
        ollama_detect_ = shared;
        const std::string url = options_.ollama_detect_url;
        const int timeout_ms = options_.ollama_detect_timeout_ms;
        std::thread([shared, url, timeout_ms] {
            LocalOllamaOffer found = probe_local_ollama(url, timeout_ms, &shared->cancel);
            std::lock_guard<std::mutex> lock(shared->m);
            if (!shared->cancel.load()) shared->offer = std::move(found);
            shared->done = true;
        }).detach();
    }
    if (has_demos_source()) {
        refresh_features();
    }
}

bool AgentSettings::ollama_detecting() const {
    if (!ollama_detect_) return false;
    std::lock_guard<std::mutex> lock(ollama_detect_->m);
    return !ollama_detect_->done;
}

bool AgentSettings::accept_ollama_offer() {
    if (!ollama_offer_.detected) return false;
    cancel_key();
    data_.preset = "ollama";
    AgentProviderChoice& pc = data_.providers["ollama"];
    if (!is_default_ollama_url(ollama_offer_.base_url)) pc.base_url = ollama_offer_.base_url;
    else pc.base_url.clear();
    if (!ollama_offer_.model.empty() && pc.model.empty()) pc.model = ollama_offer_.model;
    const AgentChoice c = choice();
    if (!ollama_offer_.models.empty()) listed_[list_key(c)] = ollama_offer_.models;
    answer_ = {};
    changed();
    if (options_.log) options_.log("provider", "Ollama", "first-run offer");
    return true;
}

bool AgentSettings::has_demos_source() const {
    return !options_.setup_runtime_dir.empty() || !options_.installer_script.empty() ||
           !options_.demo_catalog_path.empty();
}

bool AgentSettings::has_demos() const {
    return has_demos_source() && demos_probed_ && (!demos_state_.demos.empty() || !demo_note_.empty());
}

bool AgentSettings::has_setup_controls() const {
    return setup_probed_ && (!setup_state_.installer_script.empty() || setup_state_.has_python);
}

bool AgentSettings::has_python_features() const {
    return (!options_.setup_runtime_dir.empty() || !options_.installer_script.empty()) &&
           setup_probed_ && setup_state_.has_python;
}

const std::vector<SetupFeatureStatus>& AgentSettings::python_features() const {
    static const std::vector<SetupFeatureStatus> kEmpty;
    return has_python_features() ? setup_state_.features : kEmpty;
}

bool AgentSettings::features_busy() const {
    if (feature_probe_) {
        std::lock_guard<std::mutex> lock(feature_probe_->m);
        if (!feature_probe_->done) return true;
    }
    if (feature_install_) {
        std::lock_guard<std::mutex> lock(feature_install_->m);
        if (!feature_install_->done) return true;
    }
    return false;
}

bool AgentSettings::demos_busy() const {
    if (feature_probe_) {
        std::lock_guard<std::mutex> lock(feature_probe_->m);
        if (!feature_probe_->done) return true;
    }
    if (demo_action_) {
        std::lock_guard<std::mutex> lock(demo_action_->m);
        if (!demo_action_->done) return true;
    }
    return false;
}

bool AgentSettings::setup_or_demo_busy() const {
    return features_busy() || demos_busy() || !installing_feature_.empty() || !removing_feature_.empty() ||
           !installing_step_.empty() || !active_demo_id_.empty() || feature_install_ != nullptr ||
           demo_action_ != nullptr;
}

std::string AgentSettings::cli_action_text() const {
    if (setup_state_.has_cli) return "Installed";
    if (installing_step_ == "cli") return "Installing...";
    return "Install";
}

std::string AgentSettings::runtime_action_text() const {
    if (setup_state_.has_python) return "Installed";
    if (installing_step_ == "python") return "Setting up...";
    return "Set Up";
}

std::string AgentSettings::first_launch_cli_action_text() const {
    if (setup_state_.has_cli) return "Installed";
    if (installing_step_ == "cli") return "Installing...";
    if (cli_skipped_) return "Skipped";
    return "Install";
}

std::string AgentSettings::first_launch_runtime_action_text() const {
    if (setup_state_.has_python) return "Installed";
    if (installing_step_ == "python") return "Setting up...";
    if (python_skipped_) return "Skipped";
    return "Set Up";
}

std::string AgentSettings::first_launch_close_label() const {
    const bool cli_settled = setup_state_.has_cli || cli_skipped_;
    const bool py_settled = setup_state_.has_python || python_skipped_;
    return (cli_settled && py_settled) ? std::string("Done") : std::string("Later");
}

std::string AgentSettings::feature_action_text(const SetupFeatureStatus& feature) const {
    if (removing_feature_ == feature.id) return "Removing...";
    if (feature.installed) return "Installed";
    if (installing_feature_ == feature.id) return "Installing...";
    if (setup_state_.uv_exe.empty()) return "Unavailable";
    return "Install";
}

bool AgentSettings::feature_removable(const SetupFeatureStatus& feature) const {
    return feature.installed && removing_feature_ != feature.id && setup_state_.has_python &&
           !setup_state_.uv_exe.empty();
}

bool AgentSettings::has_first_launch_offer() const {
    if (!setup_probed_ || setup_state_.installer_script.empty() || first_launch_dismissed_) return false;
    return (!setup_state_.has_cli && !cli_skipped_) ||
           (!setup_state_.has_python && !python_skipped_) ||
           first_launch_features_session_;
}

void AgentSettings::save_first_launch() {
    if (options_.first_launch_path.empty()) return;
    std::string why;
    if (!write_first_launch_state(options_.first_launch_path, cli_skipped_, python_skipped_, &why) && options_.log) {
        options_.log("setup", "first-launch", why);
    }
}

void AgentSettings::skip_cli_setup() {
    cli_skipped_ = true;
    save_first_launch();
    bump();
}

void AgentSettings::skip_python_setup() {
    python_skipped_ = true;
    save_first_launch();
    bump();
}

void AgentSettings::dismiss_first_launch() {
    first_launch_dismissed_ = true;
    first_launch_shown_ = false;
}

void AgentSettings::refresh_features() {
    if (!has_demos_source() || !installing_feature_.empty() || !removing_feature_.empty() ||
        !installing_step_.empty() || !active_demo_id_.empty() || feature_install_ || demo_action_) {
        return;
    }
    if (feature_probe_) {
        feature_probe_->cancel.store(true);
    }
    auto shared = std::make_shared<FeatureProbeShared>();
    const bool probe_setup = !options_.setup_runtime_dir.empty() || !options_.installer_script.empty();
    shared->probe_setup = probe_setup;
    shared->probe_demos_flag = true;
    feature_probe_ = shared;
    const std::string runtime_dir = options_.setup_runtime_dir;
    const std::string installer_script = options_.installer_script;
    const std::string home_dir = options_.setup_home_dir;
    const std::string demo_catalog_path = options_.demo_catalog_path;
    std::thread([shared, probe_setup, runtime_dir, installer_script, home_dir, demo_catalog_path] {
        if (shared->cancel.load()) {
            std::lock_guard<std::mutex> lock(shared->m);
            shared->done = true;
            return;
        }
        SetupEnvironmentState found;
        if (probe_setup) {
            found = probe_setup_environment(runtime_dir, installer_script, home_dir);
            if (shared->cancel.load()) {
                std::lock_guard<std::mutex> lock(shared->m);
                shared->done = true;
                return;
            }
        }
        std::string demo_err;
        const SetupEnvironmentState empty_setup;
        const std::string resolved_rt =
            (probe_setup && !found.runtime_dir.empty()) ? found.runtime_dir : runtime_dir;
        DemoCatalogState found_demos =
            probe_demos(resolved_rt, demo_catalog_path, probe_setup ? &found : &empty_setup, &demo_err);
        std::lock_guard<std::mutex> lock(shared->m);
        if (!shared->cancel.load()) {
            if (probe_setup) shared->state = std::move(found);
            shared->demos = std::move(found_demos);
            shared->demo_error = std::move(demo_err);
        }
        shared->done = true;
    }).detach();
}

void AgentSettings::refresh_demos() { refresh_features(); }

bool AgentSettings::install_cli() {
    if (setup_or_demo_busy()) {
        return false;
    }
    if (setup_state_.has_cli) return false;
    if (setup_state_.installer_script.empty()) {
        feature_note_ = "Bundled installer not found";
        return false;
    }
    const std::vector<std::string> argv = build_cli_install_argv(setup_state_);
    if (argv.empty()) {
        feature_note_ = "Install command unavailable";
        return false;
    }
    if (feature_probe_) {
        feature_probe_->cancel.store(true);
        feature_probe_.reset();
    }
    feature_note_.clear();
    pending_license_demo_id_.clear();
    installing_step_ = "cli";

    const std::string runtime_dir =
        setup_state_.runtime_dir.empty() ? options_.setup_runtime_dir : setup_state_.runtime_dir;
    const std::string installer_script = options_.installer_script;
    const std::string home_override = options_.setup_home_dir;
    const std::string home_env = !setup_state_.home_dir.empty() ? setup_state_.home_dir : options_.setup_home_dir;
    const std::string demo_catalog_path = options_.demo_catalog_path;

    acp::SpawnOptions spawn;
    spawn.argv = argv;
    spawn.inherit_environment = true;
    spawn.new_process_group = true;
    if (!home_env.empty()) {
        spawn.env.push_back({"HOME", home_env});
    }
    if (!runtime_dir.empty()) {
        spawn.env.push_back({caliper_env::kDataDir, runtime_dir});
    }

    auto shared = std::make_shared<FeatureInstallShared>();
    shared->kind = FeatureInstallShared::Kind::cli;
    shared->feature_title = "caliper command";
    feature_install_ = shared;
    std::thread([shared, spawn, runtime_dir, installer_script, home_override, demo_catalog_path] {
        FeatureInstallShared::run(shared, spawn, runtime_dir, installer_script, home_override, demo_catalog_path);
    }).detach();
    return true;
}

bool AgentSettings::install_runtime() {
    if (setup_or_demo_busy()) {
        return false;
    }
    if (setup_state_.has_python) return false;
    if (setup_state_.installer_script.empty()) {
        feature_note_ = "Bundled installer not found";
        return false;
    }
    const std::vector<std::string> argv = build_runtime_install_argv(setup_state_);
    if (argv.empty()) {
        feature_note_ = "Install command unavailable";
        return false;
    }
    const bool from_first_launch = has_first_launch_offer() && !open_;
    if (feature_probe_) {
        feature_probe_->cancel.store(true);
        feature_probe_.reset();
    }
    feature_note_.clear();
    pending_license_demo_id_.clear();
    installing_step_ = "python";

    const std::string runtime_dir =
        setup_state_.runtime_dir.empty() ? options_.setup_runtime_dir : setup_state_.runtime_dir;
    const std::string installer_script = options_.installer_script;
    const std::string home_override = options_.setup_home_dir;
    const std::string home_env = !setup_state_.home_dir.empty() ? setup_state_.home_dir : options_.setup_home_dir;
    const std::string demo_catalog_path = options_.demo_catalog_path;

    acp::SpawnOptions spawn;
    spawn.argv = argv;
    spawn.inherit_environment = true;
    spawn.new_process_group = true;
    if (!home_env.empty()) {
        spawn.env.push_back({"HOME", home_env});
    }
    if (!runtime_dir.empty()) {
        spawn.env.push_back({caliper_env::kDataDir, runtime_dir});
        spawn.env.push_back(
            {"UV_PYTHON_INSTALL_DIR", (std::filesystem::path(runtime_dir) / "python").string()});
    }

    auto shared = std::make_shared<FeatureInstallShared>();
    shared->kind = FeatureInstallShared::Kind::runtime;
    shared->from_first_launch = from_first_launch;
    shared->feature_title = "Python environment";
    feature_install_ = shared;
    std::thread([shared, spawn, runtime_dir, installer_script, home_override, demo_catalog_path] {
        FeatureInstallShared::run(shared, spawn, runtime_dir, installer_script, home_override, demo_catalog_path);
    }).detach();
    return true;
}

bool AgentSettings::install_feature(const std::string& id) {
    if (!has_python_features() || setup_or_demo_busy()) {
        return false;
    }
    const SetupFeatureStatus* target = nullptr;
    for (const SetupFeatureStatus& f : setup_state_.features) {
        if (f.id == id) {
            target = &f;
            break;
        }
    }
    if (!target || target->installed) return false;
    if (setup_state_.uv_exe.empty()) {
        feature_note_ = kUvMissingNote;
        return false;
    }
    const std::vector<std::string> argv = build_feature_install_argv(setup_state_, {id});
    if (argv.empty()) {
        feature_note_ = "Install command unavailable";
        return false;
    }
    if (feature_probe_) {
        feature_probe_->cancel.store(true);
        feature_probe_.reset();
    }
    feature_note_.clear();
    pending_license_demo_id_.clear();
    installing_feature_ = id;

    const std::string runtime_dir =
        setup_state_.runtime_dir.empty() ? options_.setup_runtime_dir : setup_state_.runtime_dir;
    const std::string installer_script = options_.installer_script;
    const std::string home_override = options_.setup_home_dir;
    const std::string demo_catalog_path = options_.demo_catalog_path;
    acp::SpawnOptions spawn;
    spawn.argv = argv;
    spawn.inherit_environment = true;
    spawn.new_process_group = true;
    if (!runtime_dir.empty()) {
        spawn.env.push_back(
            {"UV_PYTHON_INSTALL_DIR", (std::filesystem::path(runtime_dir) / "python").string()});
    }

    auto shared = std::make_shared<FeatureInstallShared>();
    shared->kind = FeatureInstallShared::Kind::feature;
    shared->feature_id = target->id;
    shared->feature_title = target->title;
    feature_install_ = shared;
    std::thread([shared, spawn, runtime_dir, installer_script, home_override, demo_catalog_path] {
        FeatureInstallShared::run(shared, spawn, runtime_dir, installer_script, home_override, demo_catalog_path);
    }).detach();
    return true;
}

bool AgentSettings::remove_feature(const std::string& id) {
    if (!has_python_features() || setup_or_demo_busy()) {
        return false;
    }
    const SetupFeatureStatus* target = nullptr;
    for (const SetupFeatureStatus& f : setup_state_.features) {
        if (f.id == id) {
            target = &f;
            break;
        }
    }
    if (!target || !target->installed) return false;
    if (setup_state_.uv_exe.empty()) {
        feature_note_ = kUvMissingNote;
        return false;
    }
    const std::vector<std::string> argv = build_feature_remove_argv(setup_state_, {id});
    if (argv.empty()) {
        feature_note_ = "Packages are still required by other installed features";
        return false;
    }
    if (feature_probe_) {
        feature_probe_->cancel.store(true);
        feature_probe_.reset();
    }
    feature_note_.clear();
    pending_license_demo_id_.clear();
    removing_feature_ = id;

    const std::string runtime_dir =
        setup_state_.runtime_dir.empty() ? options_.setup_runtime_dir : setup_state_.runtime_dir;
    const std::string installer_script = options_.installer_script;
    const std::string home_override = options_.setup_home_dir;
    const std::string demo_catalog_path = options_.demo_catalog_path;
    acp::SpawnOptions spawn;
    spawn.argv = argv;
    spawn.inherit_environment = true;
    spawn.new_process_group = true;
    if (!runtime_dir.empty()) {
        spawn.env.push_back(
            {"UV_PYTHON_INSTALL_DIR", (std::filesystem::path(runtime_dir) / "python").string()});
    }

    auto shared = std::make_shared<FeatureInstallShared>();
    shared->kind = FeatureInstallShared::Kind::remove_feature;
    shared->feature_id = target->id;
    shared->feature_title = target->title;
    feature_install_ = shared;
    std::thread([shared, spawn, runtime_dir, installer_script, home_override, demo_catalog_path] {
        FeatureInstallShared::run(shared, spawn, runtime_dir, installer_script, home_override, demo_catalog_path);
    }).detach();
    return true;
}

const DemoStatus* AgentSettings::find_demo_status(const std::string& id) const {
    for (const DemoStatus& d : demos_state_.demos) {
        if (d.spec.id == id) return &d;
    }
    for (const DemoStatus& d : demos_state_.demos) {
        if (!d.spec.example_id.empty() && d.spec.example_id == id) return &d;
    }
    for (const DemoStatus& d : demos_state_.demos) {
        if (!d.spec.id.empty() && ("ai.caliperapp." + d.spec.id) == id) return &d;
    }
    return nullptr;
}

bool AgentSettings::request_install_demo(const std::string& id) {
    if (!has_demos() || setup_or_demo_busy()) return false;
    const DemoStatus* target = find_demo_status(id);
    if (!target || target->spec.kind == "built in" || target->status != DemoInstallStatus::NotInstalled) {
        return false;
    }
    if (!setup_state_.has_python) {
        demo_note_ = "Set up the Python environment before installing external demos";
        return false;
    }
    if (setup_state_.uv_exe.empty()) {
        demo_note_ = kUvMissingNote;
        return false;
    }
    demo_note_.clear();
    pending_license_demo_id_ = target->spec.id;
    return true;
}

void AgentSettings::cancel_demo_license() { pending_license_demo_id_.clear(); }

bool AgentSettings::confirm_install_demo() {
    if (pending_license_demo_id_.empty()) return false;
    const std::string id = pending_license_demo_id_;
    pending_license_demo_id_.clear();
    return install_demo(id);
}

bool AgentSettings::start_demo_action(const DemoStatus& target, int kind_code, const std::string& verb) {
    if (feature_probe_) {
        feature_probe_->cancel.store(true);
        feature_probe_.reset();
    }
    demo_note_.clear();
    pending_license_demo_id_.clear();
    active_demo_id_ = target.spec.id;
    active_demo_verb_ = verb;
    const std::string initial_progress =
        (kind_code == 0 ? "Installing " : kind_code == 1 ? "Updating " : "Removing ") + target.spec.title + "...";
    demo_progress_ = initial_progress;

    const std::string runtime_dir = !setup_state_.runtime_dir.empty() ? setup_state_.runtime_dir
                                    : !demos_state_.runtime_dir.empty() ? demos_state_.runtime_dir
                                                                        : options_.setup_runtime_dir;
    const std::string installer_script = options_.installer_script;
    const std::string home_override = options_.setup_home_dir;
    const std::string demo_catalog_path = options_.demo_catalog_path;
    const bool probe_setup = !options_.setup_runtime_dir.empty() || !options_.installer_script.empty();

    auto shared = std::make_shared<DemoActionShared>();
    shared->kind = kind_code == 0 ? DemoActionShared::Kind::install
                   : kind_code == 1 ? DemoActionShared::Kind::update
                                    : DemoActionShared::Kind::remove;
    shared->demo_id = target.spec.id;
    shared->demo_title = target.spec.title;
    shared->progress = initial_progress;
    demo_action_ = shared;
    std::thread([shared, runtime_dir, installer_script, home_override, demo_catalog_path, probe_setup] {
        DemoActionShared::run(shared, runtime_dir, installer_script, home_override, demo_catalog_path, probe_setup);
    }).detach();
    return true;
}

bool AgentSettings::install_demo(const std::string& id) {
    if (!has_demos() || setup_or_demo_busy()) return false;
    const DemoStatus* target = find_demo_status(id);
    if (!target || target->spec.kind == "built in" || target->status != DemoInstallStatus::NotInstalled) {
        return false;
    }
    if (!setup_state_.has_python) {
        demo_note_ = "Set up the Python environment before installing external demos";
        return false;
    }
    if (setup_state_.uv_exe.empty()) {
        demo_note_ = kUvMissingNote;
        return false;
    }
    return start_demo_action(*target, 0, "Installing...");
}

bool AgentSettings::update_demo(const std::string& id) {
    if (!has_demos() || setup_or_demo_busy()) return false;
    const DemoStatus* target = find_demo_status(id);
    if (!target || target->spec.kind == "built in" ||
        (target->status != DemoInstallStatus::UpdateAvailable && target->status != DemoInstallStatus::Installed)) {
        return false;
    }
    if (!setup_state_.has_python) {
        demo_note_ = "Set up the Python environment before updating external demos";
        return false;
    }
    if (setup_state_.uv_exe.empty()) {
        demo_note_ = kUvMissingNote;
        return false;
    }
    return start_demo_action(*target, 1, "Updating...");
}

bool AgentSettings::remove_demo(const std::string& id) {
    if (!has_demos() || setup_or_demo_busy()) return false;
    const DemoStatus* target = find_demo_status(id);
    if (!target || target->spec.kind == "built in" ||
        (target->status != DemoInstallStatus::Installed && target->status != DemoInstallStatus::UpdateAvailable)) {
        return false;
    }
    return start_demo_action(*target, 2, "Removing...");
}

void AgentSettings::set_open(bool open) {
    if (open && !open_) focus_ = true;
    open_ = open;
    if (!open) {
        cancel_key();
        cancel_demo_license();
    }
}

void AgentSettings::changed() {
    save();
    bump();
}

void AgentSettings::bump() {
    ++revision_;
    if (on_change_) on_change_();
}

void AgentSettings::save() {
    if (options_.settings_path.empty()) return;
    std::string why;
    if (!write_agent_settings(options_.settings_path, data_, &why) && options_.log)
        options_.log("settings", std::string(caliper_names::kProductAgentTitle), why);
}

void AgentSettings::choose_preset(const std::string& id) {
    if (!agent::find_preset(id) || data_.preset == id) return;
    cancel_key();
    data_.preset = id;
    data_.providers[id];   // remembered from now on
    answer_ = {};
    changed();
    if (options_.log) options_.log("provider", agent::find_preset(id)->name, std::string(caliper_names::kProductAgentTitle));
}

void AgentSettings::set_base_url(std::string url) {
    const AgentChoice c = choice();
    if (!c.preset || !c.base_url_editable) return;
    if (url.size() > 2048) url.resize(2048);
    if (data_.providers[data_.preset].base_url == url) return;
    data_.providers[data_.preset].base_url = std::move(url);
    answer_ = {};
    changed();
}

void AgentSettings::set_model(std::string model) {
    if (data_.preset.empty()) return;
    if (model.size() > 256) model.resize(256);
    if (data_.providers[data_.preset].model == model) return;
    data_.providers[data_.preset].model = std::move(model);
    answer_ = {};
    changed();
}

void AgentSettings::set_effort(std::string effort) {
    const AgentChoice c = choice();
    if (!c.preset || std::find(c.preset->efforts.begin(), c.preset->efforts.end(), effort) == c.preset->efforts.end())
        return;
    if (data_.providers[data_.preset].effort == effort) return;
    data_.providers[data_.preset].effort = std::move(effort);
    changed();
}

std::string AgentSettings::cache_note() const { return agent_cache_note(choice(), capabilities()); }

std::string AgentSettings::gpu_note() const {
    return agent_gpu_note(options_.live_attached && options_.live_attached(), choice());
}

AgentSettings::KeyStatus AgentSettings::key_status() const {
    const AgentChoice c = choice();
    // No row for a local server, nor for Custom before its address is valid
    // (its key is named by the address).
    if (!c.preset || c.key == agent::KeyNeed::none || c.account.empty()) return KeyStatus::none;
    if (!options_.keys) return KeyStatus::unknown;
    if (key_revision_seen_ != revision_) {   // the store is asked again after a change only
        const agent::KeyPresence p = options_.keys->has(c.account);
        key_status_ = p.error ? KeyStatus::unknown : p.present ? KeyStatus::set : KeyStatus::not_set;
        key_revision_seen_ = revision_;
    }
    return key_status_;
}

void AgentSettings::begin_key_entry() {
    if (key_status() == KeyStatus::none || key_status() == KeyStatus::unknown) return;
    agent::wipe(&key_text_);
    key_problem_.clear();
    key_editing_ = true;
}

void AgentSettings::set_key_text(std::string text) {
    agent::wipe(&key_text_);
    key_text_ = std::move(text);
    agent::wipe(&text);
}

bool AgentSettings::save_key() {
    const AgentChoice c = choice();
    if (!options_.keys || c.account.empty() || key_text_.empty()) return false;
    const caliper_builder::Error e = options_.keys->set(c.account, key_text_);
    agent::wipe(&key_text_);
    if (e) {
        key_problem_ = e.code == caliper_codes::kKeystoreBadKey ? "Malformed key" : "Not saved";
        return false;
    }
    key_problem_.clear();
    key_editing_ = false;
    if (options_.log) options_.log("key", c.preset ? c.preset->name : c.account, "set");
    bump();   // the key's row and the widget agent; nothing is written to the settings file
    return true;
}

void AgentSettings::cancel_key() {
    agent::wipe(&key_text_);
    key_editing_ = false;
}

bool AgentSettings::remove_key() {
    const AgentChoice c = choice();
    if (!options_.keys || c.account.empty()) return false;
    cancel_key();
    const caliper_builder::Error e = options_.keys->remove(c.account);
    if (e) {
        key_problem_ = "Not removed";
        return false;
    }
    if (options_.log) options_.log("key", c.preset ? c.preset->name : c.account, "removed");
    bump();   // the widget agent's sidecar, which holds the key, ends now
    return true;
}

std::vector<std::string> AgentSettings::model_choices() const {
    const AgentChoice c = choice();
    std::vector<std::string> out;
    if (!c.preset) return out;
    if (!c.preset->models.empty()) {
        for (const auto& m : c.preset->models) out.push_back(m.first);
        return out;
    }
    const auto it = listed_.find(c.preset->id + " " + c.base_url);
    return it == listed_.end() ? out : it->second;
}

bool AgentSettings::busy() const {
    if (!runner_ || !runner_->shared) return false;
    std::lock_guard<std::mutex> lock(runner_->shared->m);
    return !runner_->shared->done;
}

void AgentSettings::run_probe(std::vector<std::string> extra, bool list_only) {
    if (busy()) return;
    const AgentChoice c = choice();
    if (!c.preset) return;
    if (options_.python.empty()) {
        answer_ = {};
        answer_.failure = "No caliper-agent";
        return;
    }
    if (c.preset->api != "claude" && !agent_base_url_valid(c.base_url)) return;
    acp::SpawnOptions spawn;
    namespace fs = std::filesystem;
    spawn.argv = {options_.python, "-P", "-m", "caliper.agent", "probe", "--preset", c.preset->id};
    if (c.base_url_editable) spawn.argv.insert(spawn.argv.end(), {"--base-url", c.base_url});
    const std::string model = model_for_cache(c);
    spawn.argv.insert(spawn.argv.end(), {"--model", model.empty() ? std::string("any") : model});
    if (!options_.cache_dir.empty()) spawn.argv.insert(spawn.argv.end(), {"--cache-dir", options_.cache_dir});
    for (auto& a : extra) spawn.argv.push_back(std::move(a));
    if (!options_.source.empty()) {
        const fs::path source(options_.source);
        spawn.env = {{"PYTHONPATH", (source / "python").string()},
                     {"PYTHONDONTWRITEBYTECODE", "1"},
                     {caliper_env::kProbeHeartbeat, "1"}};
    } else {
        spawn.env = {{"PYTHONDONTWRITEBYTECODE", "1"}, {caliper_env::kProbeHeartbeat, "1"}};
    }
    for (const auto& v : options_.probe_env) spawn.env.push_back(v);
    spawn.env_remove = options_.probe_env_remove;
    // The child's environment is the sidecar's: the provider's key, placed by
    // the store, and none of the key or endpoint variables of the app's own
    // environment; the offline switch passes through. When the store cannot
    // place a key, or a key is required and there is no store, the probe
    // does not run, as the sidecar's start does not (AcpWidgetAgent::start()).
    const std::string id = placement_id(c);
    if (options_.keys && !id.empty()) {
        if (const caliper_builder::Error e = agent::place_key_in_environment(*options_.keys, id, &spawn)) {
            answer_ = {};
            answer_.failure = key_failure(e);
            return;
        }
    } else if (c.key == agent::KeyNeed::required) {
        answer_ = {};
        answer_.failure = "No key";
        return;
    } else {
        agent::strip_key_environment(&spawn);
    }
    runner_ = std::make_unique<Runner>();
    runner_->shared = std::make_shared<ProbeShared>();
    runner_->list_only = list_only;
    runner_->list_key = list_key(c);
    runner_->for_key = probe_key(c);
    const int timeout = options_.probe_timeout_ms;
    std::thread([shared = runner_->shared, spawn, timeout] { run_probe_child(shared, spawn, timeout); }).detach();
}

void AgentSettings::list_models() {
    const AgentChoice c = choice();
    if (!c.preset || !c.preset->models.empty()) return;   // the preset's own list
    run_probe({"--list-models"}, true);
}

void AgentSettings::probe(bool refresh) {
    const AgentChoice c = choice();
    if (!c.preset || model_for_cache(c).empty()) return;
    run_probe(refresh ? std::vector<std::string>{"--refresh"} : std::vector<std::string>{}, false);
}

void AgentSettings::set_override(const std::string& name, const std::string& value) {
    const AgentChoice c = choice();
    if (!c.preset || model_for_cache(c).empty()) return;
    if (name != "tools" && name != "vision" && name != "context_length") return;
    run_probe({"--set", name + "=" + value}, false);
}

void AgentSettings::frame() {
    if (ollama_detect_) {
        bool ready = false;
        LocalOllamaOffer found;
        {
            std::lock_guard<std::mutex> lock(ollama_detect_->m);
            if (ollama_detect_->done) {
                ready = true;
                found = std::move(ollama_detect_->offer);
            }
        }
        if (ready) {
            ollama_detect_.reset();
            if (data_.preset.empty() && found.detected) ollama_offer_ = std::move(found);
        }
    }
    if (feature_probe_) {
        bool ready = false;
        bool probe_setup = false;
        SetupEnvironmentState found;
        bool probe_demos_flag = false;
        DemoCatalogState found_demos;
        std::string demo_err;
        {
            std::lock_guard<std::mutex> lock(feature_probe_->m);
            if (feature_probe_->done) {
                ready = true;
                probe_setup = feature_probe_->probe_setup;
                found = std::move(feature_probe_->state);
                probe_demos_flag = feature_probe_->probe_demos_flag;
                found_demos = std::move(feature_probe_->demos);
                demo_err = std::move(feature_probe_->demo_error);
            }
        }
        if (ready) {
            feature_probe_.reset();
            if (probe_setup) {
                setup_probed_ = true;
                setup_state_ = std::move(found);
                if (options_.python.empty() && setup_state_.has_python && !setup_state_.python_exe.empty()) {
                    options_.python = setup_state_.python_exe;
                }
                if (has_python_features() && setup_state_.uv_exe.empty()) {
                    feature_note_ = kUvMissingNote;
                } else if (feature_note_ == kUvMissingNote) {
                    feature_note_.clear();
                }
            }
            if (probe_demos_flag) {
                demos_probed_ = true;
                demos_state_ = std::move(found_demos);
                demo_note_ = std::move(demo_err);
                if (!pending_license_demo_id_.empty()) {
                    const DemoStatus* d = find_demo_status(pending_license_demo_id_);
                    if (!d || d->status != DemoInstallStatus::NotInstalled) {
                        pending_license_demo_id_.clear();
                    }
                }
            }
            bump();
        }
    }
    if (feature_install_) {
        bool ready = false;
        FeatureInstallShared::Kind kind = FeatureInstallShared::Kind::feature;
        bool from_first_launch = false;
        std::string title;
        bool ok = false;
        std::string note;
        SetupEnvironmentState found;
        DemoCatalogState found_demos;
        std::string demo_err;
        {
            std::lock_guard<std::mutex> lock(feature_install_->m);
            if (feature_install_->done) {
                ready = true;
                kind = feature_install_->kind;
                from_first_launch = feature_install_->from_first_launch;
                title = std::move(feature_install_->feature_title);
                ok = feature_install_->ok;
                note = std::move(feature_install_->note);
                found = std::move(feature_install_->state);
                found_demos = std::move(feature_install_->demos);
                demo_err = std::move(feature_install_->demo_error);
            }
        }
        if (ready) {
            feature_install_.reset();
            installing_feature_.clear();
            removing_feature_.clear();
            installing_step_.clear();
            setup_probed_ = true;
            setup_state_ = std::move(found);
            demos_probed_ = true;
            demos_state_ = std::move(found_demos);
            if (!demo_err.empty()) {
                demo_note_ = std::move(demo_err);
            } else {
                demo_note_.clear();
            }
            if (ok) {
                feature_note_.clear();
                if (kind == FeatureInstallShared::Kind::runtime) {
                    if (from_first_launch && setup_state_.has_python) {
                        first_launch_features_session_ = true;
                    }
                    if (options_.python.empty() && setup_state_.has_python && !setup_state_.python_exe.empty()) {
                        options_.python = setup_state_.python_exe;
                    }
                }
            } else {
                const char* fallback =
                    kind == FeatureInstallShared::Kind::remove_feature ? "Remove failed" : "Install failed";
                feature_note_ = note.empty() ? std::string(fallback) : note;
            }
            if (options_.log) {
                if (kind == FeatureInstallShared::Kind::cli) {
                    options_.log("setup", "caliper command", ok ? "installed" : feature_note_);
                } else if (kind == FeatureInstallShared::Kind::runtime) {
                    options_.log("setup", "Python environment", ok ? "installed" : feature_note_);
                } else if (kind == FeatureInstallShared::Kind::remove_feature) {
                    options_.log("python feature", title, ok ? "removed" : feature_note_);
                } else {
                    options_.log("python feature", title, ok ? "installed" : feature_note_);
                }
            }
            bump();
        }
    }
    if (demo_action_) {
        bool ready = false;
        DemoActionShared::Kind kind = DemoActionShared::Kind::install;
        std::string title;
        std::string progress_line;
        bool ok = false;
        std::string note;
        bool has_setup = false;
        SetupEnvironmentState found_setup;
        DemoCatalogState found_demos;
        std::string demo_probe_err;
        {
            std::lock_guard<std::mutex> lock(demo_action_->m);
            progress_line = demo_action_->progress;
            if (demo_action_->done) {
                ready = true;
                kind = demo_action_->kind;
                title = std::move(demo_action_->demo_title);
                ok = demo_action_->ok;
                note = std::move(demo_action_->note);
                has_setup = demo_action_->has_setup_state;
                found_setup = std::move(demo_action_->setup_state);
                found_demos = std::move(demo_action_->demos_state);
                demo_probe_err = std::move(demo_action_->demo_probe_error);
            }
        }
        if (!ready) {
            if (!progress_line.empty()) demo_progress_ = std::move(progress_line);
        } else {
            demo_action_.reset();
            active_demo_id_.clear();
            active_demo_verb_.clear();
            demo_progress_.clear();
            pending_license_demo_id_.clear();
            if (has_setup) {
                setup_probed_ = true;
                setup_state_ = std::move(found_setup);
            }
            demos_probed_ = true;
            demos_state_ = std::move(found_demos);
            if (!ok) {
                const char* fallback = kind == DemoActionShared::Kind::install ? "Install failed"
                                       : kind == DemoActionShared::Kind::update ? "Update failed"
                                                                                : "Remove failed";
                demo_note_ = note.empty() ? std::string(fallback) : note;
            } else if (!demo_probe_err.empty()) {
                demo_note_ = std::move(demo_probe_err);
            } else {
                demo_note_.clear();
            }
            if (options_.log) {
                const char* ok_word = kind == DemoActionShared::Kind::install ? "installed"
                                      : kind == DemoActionShared::Kind::update ? "updated"
                                                                               : "removed";
                options_.log("demo", title, ok ? ok_word : demo_note_);
            }
            bump();
        }
    }
    if (!runner_ || !runner_->shared) return;
    acp::RunResult r;
    {
        std::lock_guard<std::mutex> lock(runner_->shared->m);
        if (!runner_->shared->done) return;
        r = std::move(runner_->shared->result);
    }
    std::unique_ptr<Runner> done = std::move(runner_);
    AgentProbeAnswer a = parse_probe_answer(r.out);
    if (!a.ran) a.failure = r.timed_out ? "Timeout" : "No answer";
    // An answer for a choice that is no longer the current one (the model or
    // the address changed while it ran) leaves the tags as they are; a list
    // is still kept under its own preset and address.
    const AgentChoice c = choice();
    if (done->list_only) {
        if (a.ran) listed_[done->list_key] = a.models;
        if (done->list_key == list_key(c) && (!a.problems.empty() || !a.failure.empty())) {
            answer_.problems = a.problems;
            answer_.failure = a.failure;
        }
    } else if (done->for_key == probe_key(c)) {
        answer_ = std::move(a);
        answer_for_ = done->for_key;
        bump();   // the widget agent reads the cache again
    }
}

AgentCapabilities AgentSettings::capabilities() const {
    const AgentChoice c = choice();
    if (answer_.ran && answer_for_ == probe_key(c)) return answer_.caps;
    if (caps_revision_seen_ != revision_) {   // the cache file is read again after a change only
        const double now = options_.now ? options_.now()
                                        : (double)std::chrono::duration_cast<std::chrono::seconds>(
                                              std::chrono::system_clock::now().time_since_epoch())
                                              .count();
        caps_cached_ = read_cached_capabilities(options_.cache_dir, base_for_cache(c), model_for_cache(c), now);
        // Every model the Claude preset offers calls tools and reads images,
        // as the sidecar assumes without a probe.
        if (c.preset && c.preset->api == "claude") {
            if (!caps_cached_.tools) caps_cached_.tools = true, caps_cached_.tools_source = "known";
            if (!caps_cached_.vision) caps_cached_.vision = true, caps_cached_.vision_source = "known";
        }
        // A preset that loads the model with a context length of its own
        // (Ollama) has that one until the person sets another, as the sidecar.
        if (c.preset && c.preset->context_length > 0 && caps_cached_.context_source != "override")
            caps_cached_.context = c.preset->context_length, caps_cached_.context_source = "preset";
        caps_revision_seen_ = revision_;
    }
    return caps_cached_;
}

std::string AgentSettings::state() const {
    const AgentChoice c = choice();
    if (!c.preset) return "No provider";
    if (c.preset->api != "claude") {
        if (!agent_base_url_valid(c.base_url)) return "Invalid address";
        if (c.model.empty()) return "No model";
    }
    if (c.key == agent::KeyNeed::required && key_status() != KeyStatus::set) return "No key";
    const AgentCapabilities caps = capabilities();
    if (caps.tools && !*caps.tools) return "No tool calling";
    return {};
}

namespace {

std::string yes_no(const std::optional<bool>& v) { return !v ? "Unknown" : *v ? "Yes" : "No"; }

std::string tokens_text(const std::optional<long long>& v) {
    if (!v) return "Unknown";
    std::string digits = std::to_string(*v), out;
    for (size_t i = 0; i < digits.size(); ++i) {
        if (i > 0 && (digits.size() - i) % 3 == 0) out += ',';
        out += digits[i];
    }
    return out + " tokens";
}

std::string source_text(const std::string& s) {
    if (s == "probe") return "probe";
    if (s == "server") return "server";
    if (s == "known") return "known";
    if (s == "override") return "override";
    if (s == "default") return "assumed";
    if (s == "preset") return "preset";
    return "unknown";
}

const char* key_status_text(AgentSettings::KeyStatus s) {
    switch (s) {
        case AgentSettings::KeyStatus::set: return "Set";
        case AgentSettings::KeyStatus::not_set: return "Not set";
        case AgentSettings::KeyStatus::unknown: return "Unknown";
        case AgentSettings::KeyStatus::none: return "";
    }
    return "";
}

std::string model_name(const AgentChoice& c, const std::string& id) {
    if (c.preset)
        for (const auto& m : c.preset->models)
            if (m.first == id) return m.second;
    return id;
}

}  // namespace

std::vector<std::string> AgentSettings::visible_text() const {
    const AgentChoice c = choice();
    std::vector<std::string> out = {std::string(caliper_names::kProductAgentTitle), "Close", "Provider", "Base URL",
                                    "Model", "List"};
    if (options_.desktop_settings) {
        const auto& settings = *options_.desktop_settings;
        out.insert(out.end(), {kZoomLabel, zoom_percent(settings.zoom()), kZoomOut, "+", "Reset"});
        if (!settings.note().empty()) out.push_back(settings.note());
    }
    for (const auto& p : agent::provider_presets()) out.push_back(p.name);
    const std::string note = gpu_note();
    if (!note.empty()) out.push_back(note);
    if (has_ollama_offer()) {
        out.push_back("Ollama detected");
        out.push_back("Use Ollama");
    }
    if (c.preset) out.push_back(c.preset->api == "claude" ? c.preset->base_url : c.base_url);
    for (const auto& w : warnings()) out.push_back(w);
    out.push_back(c.model.empty() && c.preset && c.preset->api == "claude" ? model_name(c, kClaudeWidgetModel)
                                                                            : model_name(c, c.model));
    for (const auto& m : model_choices()) out.push_back(model_name(c, m));
    if (c.preset && !c.preset->efforts.empty()) {
        out.push_back("Effort");
        for (const auto& e : c.preset->efforts) out.push_back(e);
    }
    const KeyStatus ks = key_status();
    if (ks != KeyStatus::none) {
        out.push_back("Key");
        out.push_back(key_status_text(ks));
        if (key_editing_ || ks == KeyStatus::not_set) out.push_back("Save");
        if (key_editing_ && ks == KeyStatus::set) out.push_back("Cancel");
        if (!key_editing_ && ks == KeyStatus::set) {
            out.push_back("Replace");
            out.push_back("Remove");
        }
        if (!key_problem_.empty()) out.push_back(key_problem_);
    }
    const AgentCapabilities caps = capabilities();
    for (const char* s : {"Capabilities", "Tool calling", "Vision", "Context length", "Yes", "No", "Auto", "Probe"})
        out.push_back(s);
    if (has_permissions()) {
        for (const char* s :
             {"Permissions", "Side chat", "MCP clients", "Ask", "Accept edits", "Read only", "Allow all", "Saved rules"})
            out.push_back(s);
        const auto rules = permissions_.rules();
        for (const auto& r : rules) out.push_back((r.first == "mcp" ? std::string("MCP clients") : r.first) + " " + r.second);
        if (rules.empty()) out.push_back("None");
        if (permissions_.note)
            if (const std::string note = permissions_.note(); !note.empty()) out.push_back(note);
    }
    out.push_back(yes_no(caps.tools) + " " + source_text(caps.tools_source));
    out.push_back(yes_no(caps.vision) + " " + source_text(caps.vision_source));
    out.push_back(tokens_text(caps.context) + " " + source_text(caps.context_source));
    for (const auto& p : answer_.problems) out.push_back(p);
    if (!answer_.failure.empty()) out.push_back(answer_.failure);
    const std::string st = state();
    if (!st.empty()) out.push_back(st);
    const std::string cache = cache_note();
    if (!cache.empty()) out.push_back(cache);
    if (has_setup_controls()) {
        const bool has_installer = !setup_state_.installer_script.empty();
        out.push_back(has_installer ? "Command Line & Python" : "Python Features");
        if (!feature_note_.empty()) out.push_back(feature_note_);
        if (has_installer) {
            out.push_back("caliper Command");
            out.push_back(cli_setup_change_summary(setup_state_));
            out.push_back(cli_action_text());
            out.push_back("Python Environment");
            out.push_back(runtime_setup_change_summary(setup_state_));
            out.push_back(runtime_action_text());
        }
        if (has_python_features()) {
            for (const SetupFeatureStatus& f : setup_state_.features) {
                out.push_back(f.title);
                out.push_back(feature_action_text(f));
                if (feature_removable(f)) out.push_back("Remove");
            }
        }
    }
    if (has_demos()) {
        out.push_back("Demos");
        if (!demo_note_.empty()) out.push_back(demo_note_);
        if (!demo_progress_.empty()) out.push_back(demo_progress_);
        const bool can_run_demo_env = setup_state_.has_python && !setup_state_.uv_exe.empty();
        for (const DemoStatus& d : demos_state_.demos) {
            out.push_back(d.spec.title);
            out.push_back(demo_kind_label(d.spec.kind));
            out.push_back(format_demo_size(d.total_download_bytes, d.any_size_estimate));
            const std::string lics = join_demo_licenses(d.combined_licenses);
            if (!lics.empty()) out.push_back(lics);
            out.push_back(demo_meta_line(d));
            if (active_demo_id_ == d.spec.id && !active_demo_verb_.empty()) {
                out.push_back(active_demo_verb_);
            } else {
                out.push_back(demo_status_label(d.status));
                if (d.status == DemoInstallStatus::NotInstalled) {
                    if (pending_license_demo_id_ == d.spec.id) {
                        out.push_back(demo_license_prompt_text(d));
                        out.push_back("Accept & Install");
                        out.push_back("Cancel");
                    } else {
                        out.push_back(can_run_demo_env ? "Install" : "Unavailable");
                    }
                } else if (d.status == DemoInstallStatus::Installed) {
                    out.push_back("Remove");
                } else if (d.status == DemoInstallStatus::UpdateAvailable) {
                    out.push_back(can_run_demo_env ? "Update" : "Unavailable");
                    out.push_back("Remove");
                }
            }
        }
    }
    return out;
}

std::vector<std::string> AgentSettings::first_launch_visible_text() const {
    if (!has_first_launch_offer()) return {};
    std::vector<std::string> out;
    out.push_back("First-Launch Setup");
    out.push_back(first_launch_close_label());
    out.push_back(kFirstLaunchSubtitle);

    out.push_back("caliper Command");
    out.push_back(cli_setup_change_summary(setup_state_));
    const std::string cli_act = first_launch_cli_action_text();
    out.push_back(cli_act);
    if (cli_act == "Install") out.push_back("Skip");

    out.push_back("Private Python Environment");
    out.push_back(runtime_setup_change_summary(setup_state_));
    const std::string py_act = first_launch_runtime_action_text();
    out.push_back(py_act);
    if (py_act == "Set Up") out.push_back("Skip");

    if (setup_state_.has_python) {
        out.push_back("Python Features");
        for (const SetupFeatureStatus& f : setup_state_.features) {
            out.push_back(f.title);
            out.push_back(feature_action_text(f));
        }
    }
    if (!feature_note_.empty()) out.push_back(feature_note_);
    return out;
}

FirstLaunchLayoutInput AgentSettings::first_launch_layout_input(const WidgetRect& area) const {
    FirstLaunchLayoutInput in;
    in.area = area;
    if (!has_first_launch_offer()) return in;
    in.close_label = first_launch_close_label();
    in.subtitle = kFirstLaunchSubtitle;
    in.cli_title = "caliper Command";
    in.cli_summary = cli_setup_change_summary(setup_state_);
    in.cli_action = first_launch_cli_action_text();
    in.cli_skip = in.cli_action == "Install";
    in.python_title = "Private Python Environment";
    in.python_summary = runtime_setup_change_summary(setup_state_);
    in.python_action = first_launch_runtime_action_text();
    in.python_skip = in.python_action == "Set Up";
    if (setup_state_.has_python) {
        for (const SetupFeatureStatus& f : setup_state_.features) {
            in.feature_titles.push_back(f.title);
            in.feature_summaries.push_back(f.summary);
            in.feature_actions.push_back(feature_action_text(f));
        }
    }
    in.note = feature_note_;
    return in;
}

AgentSettingsLayoutInput AgentSettings::layout_input(const WidgetRect& area) const {
    const AgentChoice c = choice();
    AgentSettingsLayoutInput in;
    in.area = area;
    if (options_.desktop_settings) {
        auto choice = options_.desktop_settings->zoom();
        in.zoom_note = options_.desktop_settings->note();
        for (int step = choice.minimum; step <= choice.maximum; ++step) {
            choice.half_steps = step;
            in.zoom_choices.push_back(zoom_percent(choice));
        }
    }
    for (const auto& p : agent::provider_presets()) in.presets.push_back(p.name);
    in.base_url_field = c.base_url_editable;
    in.warnings = (int)warnings().size();
    for (const auto& m : model_choices()) in.models.push_back(model_name(c, m));
    if (c.preset) in.efforts = c.preset->efforts;
    const KeyStatus ks = key_status();
    in.key_row = ks != KeyStatus::none;
    in.key_set = ks == KeyStatus::set;
    in.key_field = in.key_row && (key_editing_ || ks == KeyStatus::not_set);
    in.note = !gpu_note().empty();
    in.ollama_offer = has_ollama_offer();
    in.problems = (int)answer_.problems.size() + (answer_.failure.empty() ? 0 : 1);
    in.state = !state().empty();
    in.cache_note = cache_note();
    if (has_permissions()) {
        in.permissions = true;
        in.rules = (int)permissions_.rules().size();
        if (permissions_.note) in.perm_note = permissions_.note();
    }
    if (has_setup_controls()) {
        const bool has_installer = !setup_state_.installer_script.empty();
        if (has_installer) {
            in.feature_titles.push_back("caliper Command");
            in.feature_summaries.push_back(cli_setup_change_summary(setup_state_));
            in.feature_actions.push_back(cli_action_text());
            in.feature_secondary_actions.emplace_back();
            in.feature_wrap_summary.push_back(true);

            in.feature_titles.push_back("Python Environment");
            in.feature_summaries.push_back(runtime_setup_change_summary(setup_state_));
            in.feature_actions.push_back(runtime_action_text());
            in.feature_secondary_actions.emplace_back();
            in.feature_wrap_summary.push_back(true);
        }
        if (has_python_features()) {
            for (const SetupFeatureStatus& f : setup_state_.features) {
                in.feature_titles.push_back(f.title);
                in.feature_summaries.push_back(f.summary);
                in.feature_actions.push_back(feature_action_text(f));
                in.feature_secondary_actions.push_back(feature_removable(f) ? std::string("Remove") : std::string());
                if (has_installer) in.feature_wrap_summary.push_back(false);
            }
        }
        in.feature_actions_enabled = !setup_or_demo_busy() && (has_installer || !setup_state_.uv_exe.empty());
        in.feature_note = feature_note_;
    }
    if (has_demos()) {
        in.show_demos = true;
        in.demo_note = demo_note_;
        in.demo_progress = demo_progress_;
        const bool can_run_demo_env = setup_state_.has_python && !setup_state_.uv_exe.empty();
        in.demos.reserve(demos_state_.demos.size());
        for (const DemoStatus& d : demos_state_.demos) {
            DemoRowLayoutInput row;
            row.title = d.spec.title;
            row.meta = demo_meta_line(d);
            if (active_demo_id_ == d.spec.id && !active_demo_verb_.empty()) {
                row.primary_action = active_demo_verb_;
            } else {
                row.status = demo_status_label(d.status);
                if (d.status == DemoInstallStatus::NotInstalled) {
                    if (pending_license_demo_id_ == d.spec.id) {
                        row.license_prompt = demo_license_prompt_text(d);
                    } else {
                        row.primary_action = can_run_demo_env ? "Install" : "Unavailable";
                    }
                } else if (d.status == DemoInstallStatus::Installed) {
                    row.secondary_action = "Remove";
                } else if (d.status == DemoInstallStatus::UpdateAvailable) {
                    row.primary_action = can_run_demo_env ? "Update" : "Unavailable";
                    row.secondary_action = "Remove";
                }
            }
            in.demos.push_back(std::move(row));
        }
    }
    return in;
}

void AgentSettings::shutdown() {
    cancel_key();
    cancel_demo_license();
    if (ollama_detect_) {
        ollama_detect_->cancel.store(true);
        ollama_detect_.reset();
    }
    if (feature_probe_) {
        feature_probe_->cancel.store(true);
        feature_probe_.reset();
    }
    if (feature_install_) {
        {
            std::lock_guard<std::mutex> lock(feature_install_->m);
            feature_install_->cancel.store(true);
            end_child(feature_install_->pid);
        }
        feature_install_.reset();
    }
    if (demo_action_) {
        {
            std::lock_guard<std::mutex> lock(demo_action_->m);
            demo_action_->cancel.store(true);
            end_child(demo_action_->pid);
        }
        demo_action_.reset();
    }
    installing_step_.clear();
    installing_feature_.clear();
    removing_feature_.clear();
    active_demo_id_.clear();
    active_demo_verb_.clear();
    demo_progress_.clear();
    if (runner_ && runner_->shared) {
        // A probe still running: its child, which may hold the key in its
        // environment, ends now; its thread reaps it. Nothing here waits.
        std::lock_guard<std::mutex> lock(runner_->shared->m);
        runner_->shared->cancel = true;
        end_child(runner_->shared->pid);
    }
    runner_.reset();
}

// ---- the ImGui side -----------------------------------------------------------------------

namespace {

int resize_callback(ImGuiInputTextCallbackData* data) {
    if (data->EventFlag == ImGuiInputTextFlags_CallbackResize) {
        auto* s = static_cast<std::string*>(data->UserData);
        s->resize((size_t)data->BufTextLen);
        data->Buf = &(*s)[0];
    }
    return 0;
}

ImVec2 extent(ImFont* font, float size, const std::string& t) {
    if (!font) font = ImGui::GetFont();
    return font->CalcTextSizeA(size, FLT_MAX, 0.0f, t.c_str());
}

void text_at(ImDrawList* dl, ImFont* font, float size, ImVec2 p, ImU32 col, const std::string& t) {
    if (!font) font = ImGui::GetFont();
    dl->AddText(font, size, ImVec2(std::round(p.x), std::round(p.y)), col, t.c_str());
}

// A button in the house's look: a 1 px outline, bronze when lit.
bool house_button(const BlueprintLook& L, ImDrawList* dl, const WidgetRect& r, const char* id, const std::string& label,
                  bool enabled = true, bool lit = false) {
    if (r.w < 1.0f) return false;
    ImGui::SetCursorScreenPos(ImVec2(r.x, r.y));
    const bool clicked = ImGui::InvisibleButton(id, ImVec2(r.w, r.h)) && enabled;
    const bool hovered = enabled && ImGui::IsItemHovered();
    if (hovered) dl->AddRectFilled(ImVec2(r.x, r.y), ImVec2(r.right(), r.bottom()), L.plate_hover);
    dl->AddRect(ImVec2(r.x, r.y), ImVec2(r.right(), r.bottom()), lit ? L.accent : enabled ? L.rule : L.rule_faint, 0.0f, 0,
                1.0f);
    const ImVec2 e = extent(L.ui, L.ui_size, label);
    text_at(dl, L.ui, L.ui_size, ImVec2(r.x + (r.w - e.x) * 0.5f, r.y + (r.h - e.y) * 0.5f),
            !enabled ? L.faint : lit ? L.text : L.secondary, label);
    return clicked;
}

void tag(const BlueprintLook& L, ImDrawList* dl, const WidgetRect& r, const std::string& label, ImU32 col) {
    if (r.w < 1.0f) return;
    dl->AddRect(ImVec2(r.x, r.y), ImVec2(r.right(), r.bottom()), col, 0.0f, 0, 1.0f);
    const ImVec2 e = extent(L.ui, L.small_size, label);
    text_at(dl, L.ui, L.small_size, ImVec2(r.x + (r.w - e.x) * 0.5f, r.y + (r.h - e.y) * 0.5f), col, label);
}

bool field(const BlueprintLook& L, const WidgetRect& r, const char* id, std::string* value, ImGuiInputTextFlags flags = 0) {
    if (r.w < 1.0f) return false;
    ImGui::SetCursorScreenPos(ImVec2(r.x, r.y));
    ImGui::PushItemWidth(r.w);
    ImGui::PushStyleColor(ImGuiCol_FrameBg, ImGui::ColorConvertU32ToFloat4(L.deep));
    ImGui::PushStyleColor(ImGuiCol_Border, ImGui::ColorConvertU32ToFloat4(L.rule));
    ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 1.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(std::round(8.0f * L.text_scale),
                                                           std::max(0.0f, (r.h - L.ui_size) * 0.5f)));
    if (L.ui) ImGui::PushFont(L.ui, L.ui_size);
    if (value->capacity() < 64) value->reserve(64);
    const bool done = ImGui::InputText(id, &(*value)[0], value->capacity() + 1,
                                       flags | ImGuiInputTextFlags_CallbackResize, resize_callback, value);
    if (L.ui) ImGui::PopFont();
    ImGui::PopStyleVar(2);
    ImGui::PopStyleColor(2);
    ImGui::PopItemWidth();
    return done;
}

void shift_body_layout(AgentSettingsLayout* L, float dy) {
    auto s = [dy](WidgetRect& r) {
        if (!r.empty()) r.y += dy;
    };
    auto sv = [dy](std::vector<WidgetRect>& v) {
        for (WidgetRect& r : v) {
            if (!r.empty()) r.y += dy;
        }
    };
    sv(L->presets);
    s(L->note);
    s(L->ollama_tag);
    s(L->use_ollama);
    s(L->base_url);
    s(L->base_url_label);
    sv(L->warnings);
    s(L->model);
    s(L->model_label);
    s(L->list);
    sv(L->models);
    s(L->effort_label);
    sv(L->efforts);
    s(L->key_label);
    s(L->key_status);
    s(L->key_field);
    sv(L->key_buttons);
    s(L->caps);
    s(L->caps_title);
    s(L->tools);
    s(L->vision);
    s(L->context);
    sv(L->tools_buttons);
    sv(L->vision_buttons);
    s(L->context_field);
    s(L->context_auto);
    s(L->probe);
    sv(L->problems);
    s(L->state);
    s(L->cache_note);
    s(L->perm_title);
    s(L->perm_note);
    s(L->chat_label);
    s(L->mcp_label);
    sv(L->chat_modes);
    sv(L->mcp_modes);
    s(L->rules_label);
    sv(L->rules);
    sv(L->revokes);
    s(L->rules_more);
    s(L->features_title);
    s(L->features_note);
    sv(L->feature_labels);
    sv(L->feature_buttons);
    sv(L->feature_secondary_buttons);
    s(L->demos_title);
    s(L->demos_note);
    s(L->demos_progress);
    for (DemoRowLayout& d : L->demo_rows) {
        s(d.label);
        s(d.status);
        s(d.primary_button);
        s(d.secondary_button);
        s(d.license_box);
        s(d.license_text);
        s(d.license_accept);
        s(d.license_cancel);
    }
}

}  // namespace

void AgentSettings::read_keys() {
    // ImGuiMod_Ctrl is the Command key on macOS, as the page's ⌘K reads it.
    if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_Comma)) set_open(!open_);
}

void AgentSettings::draw(float x, float y, float w, float h, const BlueprintLook& L) {
    if (!open_) return;
    const AgentSettingsMetrics m = AgentSettingsMetrics::for_text_scale(L.text_scale);
    const WidgetMeasure measure = [&L](const std::string& t, WidgetFont f) {
        return f == WidgetFont::mono ? extent(L.mono, L.mono_size, t).x : extent(L.ui, L.ui_size, t).x;
    };
    const AgentSettingsLayoutInput input = layout_input({x, y, w, h});
    AgentSettingsLayout lay = layout_agent_settings(input, m, measure);
    const WidgetRect& W = lay.window;
    ImGui::SetNextWindowPos(ImVec2(W.x, W.y));
    ImGui::SetNextWindowSize(ImVec2(W.w, W.h));
    if (focus_) ImGui::SetNextWindowFocus();
    focus_ = false;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::PushStyleColor(ImGuiCol_WindowBg, ImGui::ColorConvertU32ToFloat4(L.ground));
    const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize |
                                   ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoDocking |
                                   ImGuiWindowFlags_NoScrollWithMouse;
    const bool shown = ImGui::Begin("##widget.agent.settings", nullptr, flags);
    ImGui::PopStyleColor();
    ImGui::PopStyleVar(2);
    if (!shown) {
        ImGui::End();
        return;
    }
    ImDrawList* outer_dl = ImGui::GetWindowDrawList();
    outer_dl->AddRect(ImVec2(W.x, W.y), ImVec2(W.right(), W.bottom()), L.rule, 0.0f, 0, 1.0f);
    const AgentChoice c = choice();
    const float ty = (m.row - extent(L.ui, L.ui_size, "Ag").y) * 0.5f;

    // The title strip.
    text_at(outer_dl, L.ui, L.ui_size, ImVec2(lay.title.x, lay.title.y + ty), L.text,
            std::string(caliper_names::kProductAgentTitle));
    if (house_button(L, outer_dl, lay.close, "##settings.close", "Close")) set_open(false);
    sternbild::item_help("Esc");
    if (auto* settings = options_.desktop_settings) {
        auto zoom = settings->zoom();
        text_at(outer_dl, L.ui, L.ui_size, ImVec2(lay.zoom_label.x, lay.zoom_label.y + ty), L.secondary, kZoomLabel);
        ImGui::BeginDisabled(!settings->zoom_editable());
        if (!lay.zoom_out.empty()) {
            const char* modifier = ImGui::GetIO().ConfigMacOSXBehaviors ? "\xe2\x8c\x98" : "Ctrl+";
            const auto zoom_button = [&](const WidgetRect& r, const char* id, const char* label, bool enabled) {
                enabled = enabled && settings->zoom_editable();
                ImGui::BeginDisabled(!enabled);
                const bool clicked = house_button(L, outer_dl, r, id, label, enabled);
                ImGui::EndDisabled();
                return clicked;
            };
            if (zoom_button(lay.zoom_out, "##zoom.out", kZoomOut, zoom.half_steps > zoom.minimum))
                --zoom.half_steps;
            ImGui::SetItemTooltip("Zoom out (%s-)", modifier);
            if (zoom_button(lay.zoom_in, "##zoom.in", "+", zoom.half_steps < zoom.maximum))
                ++zoom.half_steps;
            ImGui::SetItemTooltip("Zoom in (%s+ or %s=)", modifier, modifier);
            if (zoom_button(lay.zoom_reset, "##zoom.reset", "Reset", zoom.half_steps != zoom.default_steps))
                zoom.half_steps = zoom.default_steps;
            ImGui::SetItemTooltip("Actual size (%s0)", modifier);
        }

        const WidgetRect& r = lay.zoom_combo;
        ImGui::SetCursorScreenPos(ImVec2(r.x, r.y));
        ImGui::SetNextItemWidth(r.w);
        ImGui::PushFont(L.ui, L.ui_size);
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding,
                            ImVec2(m.button_pad, std::max(0.0f, (r.h - ImGui::GetFontSize()) * 0.5f)));
        const std::string& current = input.zoom_choices[zoom.half_steps - zoom.minimum];
        if (ImGui::BeginCombo("##zoom.size", current.c_str())) {
            for (int step = zoom.minimum; step <= zoom.maximum; ++step) {
                const bool selected = step == zoom.half_steps;
                const std::string label = input.zoom_choices[step - zoom.minimum] + "###zoom.choice." + std::to_string(step);
                if (ImGui::Selectable(label.c_str(), selected)) zoom.half_steps = step;
                if (selected) ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }
        ImGui::PopStyleVar();
        ImGui::PopFont();
        ImGui::EndDisabled();
        settings->set_zoom(zoom);
        if (!lay.zoom_note.empty()) {
            ImGui::SetCursorScreenPos(ImVec2(lay.zoom_note.x, lay.zoom_note.y));
            ImGui::PushFont(L.ui, L.ui_size);
            ImGui::PushStyleColor(ImGuiCol_Text, L.accent);
            ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + lay.zoom_note.w);
            ImGui::TextUnformatted(input.zoom_note.c_str());
            ImGui::PopTextWrapPos();
            ImGui::PopStyleColor();
            ImGui::PopFont();
        }
    }
    const float divider_y = std::max({lay.title.bottom(), lay.zoom_combo.bottom(), lay.zoom_note.bottom()}) + m.gap;
    outer_dl->AddLine(ImVec2(W.x + m.pad, divider_y), ImVec2(W.right() - m.pad, divider_y), L.rule_faint);

    const bool scrollable = lay.content_h > W.h + 0.5f;
    float scroll_y = 0.0f;
    ImDrawList* dl = outer_dl;
    bool body_open = true;
    if (scrollable) {
        const float body_y = divider_y + 1.0f;
        const float body_h = std::max(1.0f, W.bottom() - body_y - 1.0f);
        ImGui::SetCursorScreenPos(ImVec2(W.x + 1.0f, body_y));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
        body_open = ImGui::BeginChild("##settings.body", ImVec2(std::max(1.0f, W.w - 2.0f), body_h),
                                      ImGuiChildFlags_None, ImGuiWindowFlags_NoBackground);
        ImGui::PopStyleVar();
        if (body_open) {
            scroll_y = ImGui::GetScrollY();
            if (scroll_y != 0.0f) shift_body_layout(&lay, -scroll_y);
            dl = ImGui::GetWindowDrawList();
        }
    }
    auto label = [&](const WidgetRect& r, const char* t) { text_at(dl, L.ui, L.ui_size, ImVec2(r.x, r.y + ty), L.faint, t); };
    if (body_open) {

    // Provider.
    label({W.x + m.pad, lay.presets.empty() ? 0 : lay.presets[0].y, m.label, m.row}, "Provider");
    const auto& presets = agent::provider_presets();
    for (size_t i = 0; i < presets.size() && i < lay.presets.size(); ++i) {
        const bool lit = c.preset && c.preset->id == presets[i].id;
        if (house_button(L, dl, lay.presets[i], ("##preset." + presets[i].id).c_str(), presets[i].name, true, lit))
            choose_preset(presets[i].id);
    }
    if (!lay.note.empty()) tag(L, dl, lay.note, gpu_note(), L.accent);
    if (!lay.ollama_tag.empty()) tag(L, dl, lay.ollama_tag, "Ollama detected", L.accent);
    if (!lay.use_ollama.empty() && house_button(L, dl, lay.use_ollama, "##settings.use_ollama", "Use Ollama", true, true))
        accept_ollama_offer();

    // Base URL.
    label(lay.base_url_label, "Base URL");
    if (c.preset) {
        if (c.base_url_editable) {
            if (!base_url_active_) base_url_edit_ = c.base_url;
            const bool entered = field(L, lay.base_url, "##settings.base_url", &base_url_edit_,
                                       ImGuiInputTextFlags_EnterReturnsTrue);
            base_url_active_ = ImGui::IsItemActive();
            if (entered || ImGui::IsItemDeactivatedAfterEdit()) set_base_url(base_url_edit_);
        } else {
            text_at(dl, L.mono, L.mono_size, ImVec2(lay.base_url.x, lay.base_url.y + ty), L.secondary,
                    c.preset->api == "claude" ? c.preset->base_url : c.base_url);
        }
    }
    const std::vector<std::string> warns = warnings();
    for (size_t i = 0; i < warns.size() && i < lay.warnings.size(); ++i) tag(L, dl, lay.warnings[i], warns[i], L.accent);

    // Model.
    label(lay.model_label, "Model");
    if (c.preset) {
        if (!model_active_) model_edit_ = c.model;
        const bool entered = field(L, lay.model, "##settings.model", &model_edit_, ImGuiInputTextFlags_EnterReturnsTrue);
        model_active_ = ImGui::IsItemActive();
        if (entered || ImGui::IsItemDeactivatedAfterEdit()) set_model(model_edit_);
        const bool can_list = c.preset->models.empty() && !busy() && !options_.python.empty();
        if (house_button(L, dl, lay.list, "##settings.list", "List", can_list)) list_models();
        const std::vector<std::string> choices = model_choices();
        for (size_t i = 0; i < choices.size() && i < lay.models.size(); ++i) {
            const bool lit = choices[i] == c.model || (c.model.empty() && choices[i] == kClaudeWidgetModel &&
                                                       c.preset->api == "claude");
            if (house_button(L, dl, lay.models[i], ("##model." + std::to_string(i)).c_str(), model_name(c, choices[i]),
                             true, lit))
                set_model(choices[i]);
        }
        if (lay.models_folded > 0 && !lay.models.empty()) {
            const WidgetRect& last = lay.models.back();
            text_at(dl, L.ui, L.small_size, ImVec2(last.right() + m.gap, last.y + ty), L.faint,
                    "+" + std::to_string(lay.models_folded));
        }
    }

    // Effort.
    if (c.preset && !c.preset->efforts.empty()) {
        label(lay.effort_label, "Effort");
        for (size_t i = 0; i < c.preset->efforts.size() && i < lay.efforts.size(); ++i) {
            const std::string& e = c.preset->efforts[i];
            const bool lit = c.effort == e || (c.effort.empty() && e == "low");
            if (house_button(L, dl, lay.efforts[i], ("##effort." + e).c_str(), e, true, lit)) set_effort(e);
        }
    }

    // Key: write only.
    const KeyStatus ks = key_status();
    if (ks != KeyStatus::none) {
        label(lay.key_label, "Key");
        text_at(dl, L.ui, L.ui_size, ImVec2(lay.key_status.x, lay.key_status.y + ty),
                ks == KeyStatus::set ? L.text : L.faint, key_status_text(ks));
        if (!lay.key_field.empty()) {
            const bool entered = field(L, lay.key_field, "##settings.key", &key_text_,
                                       ImGuiInputTextFlags_Password | ImGuiInputTextFlags_EnterReturnsTrue);
            if (!key_editing_ && ImGui::IsItemActive()) key_editing_ = true;
            if ((house_button(L, dl, lay.key_buttons.empty() ? WidgetRect{} : lay.key_buttons[0], "##key.save", "Save",
                              !key_text_.empty()) ||
                 entered) &&
                !key_text_.empty())
                save_key();
            if (lay.key_buttons.size() > 1 && house_button(L, dl, lay.key_buttons[1], "##key.cancel", "Cancel"))
                cancel_key();
        } else if (lay.key_buttons.size() == 2) {
            if (house_button(L, dl, lay.key_buttons[0], "##key.replace", "Replace")) begin_key_entry();
            if (house_button(L, dl, lay.key_buttons[1], "##key.remove", "Remove")) remove_key();
        }
        if (!key_problem_.empty())
            text_at(dl, L.ui, L.small_size, ImVec2(lay.key_status.x, lay.key_status.bottom() + 2), L.accent, key_problem_);
    }

    // Capabilities, beside the model.
    const AgentCapabilities caps = capabilities();
    text_at(dl, L.ui, L.small_size, ImVec2(lay.caps_title.x, lay.caps_title.y), L.faint, "Capabilities");
    const bool can_probe = c.preset && !busy() && !options_.python.empty() && !model_for_cache(c).empty();
    // A row's name, then its value and, where it fits before the row's first
    // control, where the value came from.
    const float name_w = extent(L.ui, L.ui_size, "Context length").x + m.gap * 2;
    auto value_text = [&](const WidgetRect& row, float end, const std::string& value, const std::string& source) {
        const float vx = row.x + name_w;
        const float vw = extent(L.ui, L.ui_size, value).x;
        if (vx + vw > end) return;
        text_at(dl, L.ui, L.ui_size, ImVec2(vx, row.y + ty), L.text, value);
        const float sx = vx + vw + m.gap;
        if (source != "unknown" && sx + extent(L.ui, L.small_size, source).x <= end)
            text_at(dl, L.ui, L.small_size, ImVec2(sx, row.y + ty), L.faint, source);
    };
    auto cap_row = [&](const WidgetRect& row, const std::vector<WidgetRect>& buttons, const char* name,
                       const std::string& value, const std::string& source, const char* key, const json& over) {
        text_at(dl, L.ui, L.ui_size, ImVec2(row.x, row.y + ty), L.secondary, name);
        value_text(row, (buttons.empty() ? row.right() : buttons[0].x) - m.gap, value, source);
        const std::string current = over.is_boolean() ? (over.get<bool>() ? "yes" : "no") : "auto";
        const char* values[] = {"yes", "no", "auto"};
        const char* labels[] = {"Yes", "No", "Auto"};
        for (size_t i = 0; i < 3 && i < buttons.size(); ++i)
            if (house_button(L, dl, buttons[i], (std::string("##") + key + "." + values[i]).c_str(), labels[i], can_probe,
                             current == values[i]))
                set_override(key, values[i]);
    };
    cap_row(lay.tools, lay.tools_buttons, "Tool calling", yes_no(caps.tools), source_text(caps.tools_source), "tools",
            caps.overrides.value("tools", json()));
    cap_row(lay.vision, lay.vision_buttons, "Vision", yes_no(caps.vision), source_text(caps.vision_source), "vision",
            caps.overrides.value("vision", json()));
    {
        const WidgetRect& row = lay.context;
        text_at(dl, L.ui, L.ui_size, ImVec2(row.x, row.y + ty), L.secondary, "Context length");
        value_text(row, lay.context_field.x - m.gap, tokens_text(caps.context), source_text(caps.context_source));
        if (field(L, lay.context_field, "##settings.context", &context_text_,
                  ImGuiInputTextFlags_CharsDecimal | ImGuiInputTextFlags_EnterReturnsTrue) &&
            !context_text_.empty() && can_probe)
            set_override("context_length", context_text_);
        if (house_button(L, dl, lay.context_auto, "##context.auto", "Auto", can_probe,
                         !caps.overrides.contains("context_length")))
            set_override("context_length", "auto");
    }
    if (house_button(L, dl, lay.probe, "##settings.probe", busy() ? "Probing" : "Probe", can_probe)) probe(true);
    {
        std::vector<std::string> problems = answer_.problems;
        if (!answer_.failure.empty()) problems.push_back(answer_.failure);
        for (size_t i = 0; i < problems.size() && i < lay.problems.size(); ++i) tag(L, dl, lay.problems[i], problems[i], L.faint);
    }
    const std::string st = state();
    if (!lay.state.empty() && !st.empty()) tag(L, dl, lay.state, st, L.accent);
    const std::string cache = cache_note();
    if (!lay.cache_note.empty() && !cache.empty()) tag(L, dl, lay.cache_note, cache, L.accent);

    // Permissions: the two modes and the saved rules, each with Revoke.
    // Allow all is the last mode of each row.
    if (!lay.perm_title.empty() && has_permissions()) {
        dl->AddLine(ImVec2(lay.perm_title.x, lay.perm_title.y - m.gap),
                    ImVec2(lay.perm_title.right(), lay.perm_title.y - m.gap), L.rule_faint);
        text_at(dl, L.ui, L.small_size, ImVec2(lay.perm_title.x, lay.perm_title.y), L.faint, "Permissions");
        if (!lay.perm_note.empty() && permissions_.note) {
            const std::string note = permissions_.note();
            // Clipped to its box, so that it never draws over the mode buttons.
            dl->PushClipRect(ImVec2(lay.perm_note.x, lay.perm_note.y), ImVec2(lay.perm_note.right(), lay.perm_note.bottom()),
                             true);
            dl->AddText(L.ui ? L.ui : ImGui::GetFont(), L.ui_size, ImVec2(lay.perm_note.x, lay.perm_note.y), L.accent,
                        note.c_str(), nullptr, lay.perm_note.w);
            dl->PopClipRect();
        }
        const char* names[] = {"ask", "accept_edits", "read_only", "allow_all"};
        const char* words[] = {"Ask", "Accept edits", "Read only", "Allow all"};
        auto modes = [&](const WidgetRect& lr, const char* text, const std::vector<WidgetRect>& buttons, const char* who) {
            label(lr, text);
            const std::string now = permissions_.mode(who);
            for (size_t i = 0; i < 4 && i < buttons.size(); ++i)
                if (house_button(L, dl, buttons[i], (std::string("##perm.") + who + "." + names[i]).c_str(), words[i], true,
                                 now == names[i]))
                    permissions_.set_mode(who, names[i]);
        };
        modes(lay.chat_label, "Side chat", lay.chat_modes, "chat");
        modes(lay.mcp_label, "MCP clients", lay.mcp_modes, "mcp");
        label(lay.rules_label, "Saved rules");
        const auto rules = permissions_.rules();
        for (size_t i = 0; i < rules.size() && i < lay.rules.size(); ++i) {
            const std::string agent = rules[i].first == "mcp" ? "MCP clients" : rules[i].first;
            text_at(dl, L.ui, L.ui_size, ImVec2(lay.rules[i].x, lay.rules[i].y + ty), L.secondary, agent);
            const float ax = lay.rules[i].x + extent(L.ui, L.ui_size, agent).x + m.gap;
            text_at(dl, L.mono, L.mono_size, ImVec2(ax, lay.rules[i].y + ty), L.text, rules[i].second);
            if (i < lay.revokes.size() && permissions_.revoke &&
                house_button(L, dl, lay.revokes[i], ("##perm.revoke." + std::to_string(i)).c_str(), "Revoke"))
                permissions_.revoke(rules[i].first, rules[i].second);
        }
        if (!lay.rules_more.empty())
            text_at(dl, L.ui, L.ui_size, ImVec2(lay.rules_more.x, lay.rules_more.y + ty), L.faint,
                    rules.empty() ? std::string("None") : "+" + std::to_string(rules.size() - lay.rules.size()));
    }

    // Command Line & Python / Python Features: setup actions and optional packages.
    if (!lay.features_title.empty() && has_setup_controls()) {
        const bool has_installer = !setup_state_.installer_script.empty();
        dl->AddLine(ImVec2(lay.features_title.x, lay.features_title.y - m.gap),
                    ImVec2(lay.features_title.right(), lay.features_title.y - m.gap), L.rule_faint);
        text_at(dl, L.ui, L.small_size, ImVec2(lay.features_title.x, lay.features_title.y), L.faint,
                has_installer ? "Command Line & Python" : "Python Features");
        if (!lay.features_note.empty() && !feature_note_.empty()) {
            dl->PushClipRect(ImVec2(lay.features_note.x, lay.features_note.y),
                             ImVec2(lay.features_note.right(), lay.features_note.bottom()), true);
            dl->AddText(L.ui ? L.ui : ImGui::GetFont(), L.ui_size,
                        ImVec2(lay.features_note.x, lay.features_note.y), L.accent,
                        feature_note_.c_str(), nullptr, lay.features_note.w);
            dl->PopClipRect();
        }
        struct SetupRow {
            enum class Kind { cli, runtime, feature };
            Kind kind = Kind::feature;
            std::string id;
            std::string title;
            std::string summary;
            std::string action;
            std::string secondary_action;
            bool wrap_summary = false;
        };
        std::vector<SetupRow> rows;
        if (has_installer) {
            rows.push_back({SetupRow::Kind::cli, "cli", "caliper Command",
                            cli_setup_change_summary(setup_state_), cli_action_text(), "", true});
            rows.push_back({SetupRow::Kind::runtime, "python", "Python Environment",
                            runtime_setup_change_summary(setup_state_), runtime_action_text(), "", true});
        }
        if (has_python_features()) {
            for (const SetupFeatureStatus& f : python_features()) {
                rows.push_back({SetupRow::Kind::feature, f.id, f.title, f.summary, feature_action_text(f),
                                feature_removable(f) ? std::string("Remove") : std::string(), false});
            }
        }
        const float small_ty = (m.row - extent(L.ui, L.small_size, "Ag").y) * 0.5f;
        const float line_ty = (m.line - extent(L.ui, L.ui_size, "Ag").y) * 0.5f;
        const bool idle = !setup_or_demo_busy();
        for (size_t i = 0; i < rows.size() && i < lay.feature_labels.size() && i < lay.feature_buttons.size(); ++i) {
            const SetupRow& row = rows[i];
            const WidgetRect& lr = lay.feature_labels[i];
            const WidgetRect& br = lay.feature_buttons[i];
            const WidgetRect sbr =
                i < lay.feature_secondary_buttons.size() ? lay.feature_secondary_buttons[i] : WidgetRect{};
            if (!lr.empty()) {
                dl->PushClipRect(ImVec2(lr.x, lr.y), ImVec2(lr.right(), lr.bottom()), true);
                if (row.wrap_summary) {
                    text_at(dl, L.ui, L.ui_size, ImVec2(lr.x, lr.y + line_ty), L.text, row.title);
                    if (!row.summary.empty()) {
                        dl->AddText(L.ui ? L.ui : ImGui::GetFont(), L.small_size,
                                    ImVec2(std::round(lr.x), std::round(lr.y + m.line)), L.faint,
                                    row.summary.c_str(), nullptr, lr.w);
                    }
                } else {
                    text_at(dl, L.ui, L.ui_size, ImVec2(lr.x, lr.y + ty), L.text, row.title);
                    if (!row.summary.empty()) {
                        const float sx = lr.x + extent(L.ui, L.ui_size, row.title).x + m.gap;
                        if (sx < lr.right()) {
                            text_at(dl, L.ui, L.small_size, ImVec2(sx, lr.y + small_ty), L.faint,
                                    "\xe2\x80\x94 " + row.summary);
                        }
                    }
                }
                dl->PopClipRect();
            }
            if (row.action == "Installed" || row.action == "Unavailable") {
                const ImVec2 e = extent(L.ui, L.ui_size, row.action);
                text_at(dl, L.ui, L.ui_size,
                        ImVec2(br.x + (br.w - e.x) * 0.5f, br.y + (br.h - e.y) * 0.5f), L.faint, row.action);
                if (!sbr.empty() && row.kind == SetupRow::Kind::feature && row.secondary_action == "Remove") {
                    const bool can_remove = idle && !setup_state_.uv_exe.empty();
                    if (house_button(L, dl, sbr, ("##feature.remove." + row.id).c_str(), "Remove", can_remove)) {
                        remove_feature(row.id);
                    }
                }
            } else if (row.action == "Installing..." || row.action == "Removing..." ||
                       row.action == "Setting up...") {
                tag(L, dl, br, row.action, L.accent);
            } else if (row.kind == SetupRow::Kind::cli) {
                if (house_button(L, dl, br, "##setup.install.cli", row.action, idle)) {
                    install_cli();
                }
            } else if (row.kind == SetupRow::Kind::runtime) {
                if (house_button(L, dl, br, "##setup.install.python", row.action, idle)) {
                    install_runtime();
                }
            } else {
                const bool can_install = idle && !setup_state_.uv_exe.empty();
                if (house_button(L, dl, br, ("##feature.install." + row.id).c_str(), row.action, can_install)) {
                    install_feature(row.id);
                }
            }
        }
    }

    // Demos: built-in and external demo environments.
    if (!lay.demos_title.empty() && has_demos()) {
        dl->AddLine(ImVec2(lay.demos_title.x, lay.demos_title.y - m.gap),
                    ImVec2(lay.demos_title.right(), lay.demos_title.y - m.gap), L.rule_faint);
        text_at(dl, L.ui, L.small_size, ImVec2(lay.demos_title.x, lay.demos_title.y), L.faint, "Demos");
        if (!lay.demos_note.empty() && !demo_note_.empty()) {
            dl->PushClipRect(ImVec2(lay.demos_note.x, lay.demos_note.y),
                             ImVec2(lay.demos_note.right(), lay.demos_note.bottom()), true);
            dl->AddText(L.ui ? L.ui : ImGui::GetFont(), L.ui_size,
                        ImVec2(lay.demos_note.x, lay.demos_note.y), L.accent,
                        demo_note_.c_str(), nullptr, lay.demos_note.w);
            dl->PopClipRect();
        }
        if (!lay.demos_progress.empty() && !demo_progress_.empty()) {
            dl->PushClipRect(ImVec2(lay.demos_progress.x, lay.demos_progress.y),
                             ImVec2(lay.demos_progress.right(), lay.demos_progress.bottom()), true);
            dl->AddText(L.ui ? L.ui : ImGui::GetFont(), L.small_size,
                        ImVec2(std::round(lay.demos_progress.x), std::round(lay.demos_progress.y)), L.secondary,
                        demo_progress_.c_str(), nullptr, lay.demos_progress.w);
            dl->PopClipRect();
        }
        const float line_ty = (m.line - extent(L.ui, L.ui_size, "Ag").y) * 0.5f;
        const bool idle = !setup_or_demo_busy();
        const bool can_run_demo_env = setup_state_.has_python && !setup_state_.uv_exe.empty();
        for (size_t i = 0; i < demos_state_.demos.size() && i < lay.demo_rows.size(); ++i) {
            const DemoStatus& d = demos_state_.demos[i];
            const DemoRowLayout& dr = lay.demo_rows[i];
            if (!dr.label.empty()) {
                dl->PushClipRect(ImVec2(dr.label.x, dr.label.y), ImVec2(dr.label.right(), dr.label.bottom()), true);
                text_at(dl, L.ui, L.ui_size, ImVec2(dr.label.x, dr.label.y + line_ty), L.text, d.spec.title);
                const std::string meta = demo_meta_line(d);
                if (!meta.empty()) {
                    dl->AddText(L.ui ? L.ui : ImGui::GetFont(), L.small_size,
                                ImVec2(std::round(dr.label.x), std::round(dr.label.y + m.line + 2.0f)), L.faint,
                                meta.c_str(), nullptr, dr.label.w);
                }
                dl->PopClipRect();
            }
            const bool is_active = active_demo_id_ == d.spec.id && !active_demo_verb_.empty();
            if (is_active) {
                tag(L, dl, dr.primary_button, active_demo_verb_, L.accent);
            } else {
                if (!dr.status.empty()) {
                    const std::string st_label = demo_status_label(d.status);
                    const ImVec2 e = extent(L.ui, L.ui_size, st_label);
                    const ImU32 col = d.status == DemoInstallStatus::UpdateAvailable ? L.accent : L.faint;
                    text_at(dl, L.ui, L.ui_size,
                            ImVec2(dr.status.x + (dr.status.w - e.x) * 0.5f,
                                   dr.status.y + (dr.status.h - e.y) * 0.5f),
                            col, st_label);
                }
                if (d.status == DemoInstallStatus::NotInstalled && !dr.primary_button.empty()) {
                    if (!can_run_demo_env) {
                        const ImVec2 e = extent(L.ui, L.ui_size, "Unavailable");
                        text_at(dl, L.ui, L.ui_size,
                                ImVec2(dr.primary_button.x + (dr.primary_button.w - e.x) * 0.5f,
                                       dr.primary_button.y + (dr.primary_button.h - e.y) * 0.5f),
                                L.faint, "Unavailable");
                    } else if (house_button(L, dl, dr.primary_button, ("##demo.install." + d.spec.id).c_str(),
                                            "Install", idle)) {
                        request_install_demo(d.spec.id);
                    }
                } else if (d.status == DemoInstallStatus::UpdateAvailable && !dr.primary_button.empty()) {
                    if (!can_run_demo_env) {
                        const ImVec2 e = extent(L.ui, L.ui_size, "Unavailable");
                        text_at(dl, L.ui, L.ui_size,
                                ImVec2(dr.primary_button.x + (dr.primary_button.w - e.x) * 0.5f,
                                       dr.primary_button.y + (dr.primary_button.h - e.y) * 0.5f),
                                L.faint, "Unavailable");
                    } else if (house_button(L, dl, dr.primary_button, ("##demo.update." + d.spec.id).c_str(),
                                            "Update", idle, idle)) {
                        update_demo(d.spec.id);
                    }
                }
                if (!dr.secondary_button.empty() &&
                    (d.status == DemoInstallStatus::Installed || d.status == DemoInstallStatus::UpdateAvailable)) {
                    if (house_button(L, dl, dr.secondary_button, ("##demo.remove." + d.spec.id).c_str(),
                                     "Remove", idle)) {
                        remove_demo(d.spec.id);
                    }
                }
                if (!dr.license_box.empty() && pending_license_demo_id_ == d.spec.id) {
                    dl->AddRectFilled(ImVec2(dr.license_box.x, dr.license_box.y),
                                      ImVec2(dr.license_box.right(), dr.license_box.bottom()), L.deep);
                    dl->AddRect(ImVec2(dr.license_box.x, dr.license_box.y),
                                ImVec2(dr.license_box.right(), dr.license_box.bottom()), L.accent, 0.0f, 0, 1.0f);
                    if (!dr.license_text.empty()) {
                        const std::string prompt = demo_license_prompt_text(d);
                        dl->PushClipRect(ImVec2(dr.license_text.x, dr.license_text.y),
                                         ImVec2(dr.license_text.right(), dr.license_text.bottom()), true);
                        const ImVec2 pe = extent(L.ui, L.small_size, prompt);
                        const float py = pe.x <= dr.license_text.w
                                             ? dr.license_text.y + (dr.license_text.h - pe.y) * 0.5f
                                             : dr.license_text.y + 2.0f;
                        dl->AddText(L.ui ? L.ui : ImGui::GetFont(), L.small_size,
                                    ImVec2(std::round(dr.license_text.x), std::round(py)), L.text,
                                    prompt.c_str(), nullptr, dr.license_text.w);
                        dl->PopClipRect();
                    }
                    if (house_button(L, dl, dr.license_accept, ("##demo.accept." + d.spec.id).c_str(),
                                     "Accept & Install", idle, true)) {
                        confirm_install_demo();
                    }
                    if (house_button(L, dl, dr.license_cancel, ("##demo.cancel." + d.spec.id).c_str(),
                                     "Cancel", true, false)) {
                        cancel_demo_license();
                    }
                }
            }
        }
    }
    }
    if (scrollable) {
        if (body_open) {
            ImGui::SetCursorScreenPos(ImVec2(W.x + m.pad, W.y + lay.content_h - scroll_y));
            ImGui::Dummy(ImVec2(0.0f, 0.0f));
        }
        ImGui::EndChild();
    }

    if (ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows) && ImGui::IsKeyPressed(ImGuiKey_Escape, false) &&
        !ImGui::GetIO().WantTextInput)
        set_open(false);
    ImGui::End();
}

namespace {

void shift_first_launch_layout(FirstLaunchLayout* L, float dy) {
    auto s = [dy](WidgetRect& r) {
        if (!r.empty()) r.y += dy;
    };
    auto sv = [dy](std::vector<WidgetRect>& v) {
        for (WidgetRect& r : v) {
            if (!r.empty()) r.y += dy;
        }
    };
    s(L->subtitle);
    s(L->cli_title);
    s(L->cli_summary);
    s(L->cli_action);
    s(L->cli_skip);
    s(L->python_title);
    s(L->python_summary);
    s(L->python_action);
    s(L->python_skip);
    s(L->features_title);
    sv(L->feature_labels);
    sv(L->feature_buttons);
    s(L->note);
}

}  // namespace

void AgentSettings::draw_first_launch(float x, float y, float w, float h, const BlueprintLook& L) {
    if (!has_first_launch_offer()) {
        first_launch_shown_ = false;
        return;
    }
    const AgentSettingsMetrics m = AgentSettingsMetrics::for_text_scale(L.text_scale);
    const WidgetMeasure measure = [&L](const std::string& t, WidgetFont f) {
        return f == WidgetFont::mono ? extent(L.mono, L.mono_size, t).x : extent(L.ui, L.ui_size, t).x;
    };
    const FirstLaunchLayoutInput in = first_launch_layout_input({x, y, w, h});
    FirstLaunchLayout lay = layout_first_launch_setup(in, m, measure);
    const WidgetRect& W = lay.window;
    ImGui::SetNextWindowPos(ImVec2(W.x, W.y));
    ImGui::SetNextWindowSize(ImVec2(W.w, W.h));
    if (!first_launch_shown_) {
        ImGui::SetNextWindowFocus();
        first_launch_shown_ = true;
    }
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::PushStyleColor(ImGuiCol_WindowBg, ImGui::ColorConvertU32ToFloat4(L.ground));
    const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize |
                                   ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoDocking |
                                   ImGuiWindowFlags_NoScrollWithMouse;
    const bool shown = ImGui::Begin("##first_launch_setup", nullptr, flags);
    ImGui::PopStyleColor();
    ImGui::PopStyleVar(2);
    if (!shown) {
        ImGui::End();
        return;
    }

    ImDrawList* outer_dl = ImGui::GetWindowDrawList();
    outer_dl->AddRect(ImVec2(W.x, W.y), ImVec2(W.right(), W.bottom()), L.rule, 0.0f, 0, 1.0f);
    const float ty = (m.row - extent(L.ui, L.ui_size, "Ag").y) * 0.5f;
    const float small_ty = (m.row - extent(L.ui, L.small_size, "Ag").y) * 0.5f;

    // Header strip.
    text_at(outer_dl, L.ui, L.ui_size, ImVec2(lay.title.x, lay.title.y + ty), L.text, "First-Launch Setup");
    const bool done_lit = in.close_label == "Done";
    if (house_button(L, outer_dl, lay.close, "##first_launch.close", in.close_label, true, done_lit)) {
        dismiss_first_launch();
    }
    sternbild::item_help("Esc");
    const float divider_y = lay.title.bottom() + m.gap;
    outer_dl->AddLine(ImVec2(W.x + m.pad, divider_y), ImVec2(W.right() - m.pad, divider_y), L.rule_faint);

    const bool scrollable = lay.content_h > W.h + 0.5f;
    float scroll_y = 0.0f;
    ImDrawList* dl = outer_dl;
    bool body_open = true;
    if (scrollable) {
        const float body_y = divider_y + 1.0f;
        const float body_h = std::max(1.0f, W.bottom() - body_y - 1.0f);
        ImGui::SetCursorScreenPos(ImVec2(W.x + 1.0f, body_y));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
        body_open = ImGui::BeginChild("##first_launch_setup.body", ImVec2(std::max(1.0f, W.w - 2.0f), body_h),
                                      ImGuiChildFlags_None, ImGuiWindowFlags_NoBackground);
        ImGui::PopStyleVar();
        if (body_open) {
            scroll_y = ImGui::GetScrollY();
            if (scroll_y != 0.0f) shift_first_launch_layout(&lay, -scroll_y);
            dl = ImGui::GetWindowDrawList();
        }
    }

    if (body_open) {
        const bool idle = !setup_or_demo_busy();
        auto draw_wrapped = [&](const WidgetRect& r, float font_size, ImU32 col, const std::string& text) {
            if (r.empty() || text.empty()) return;
            dl->PushClipRect(ImVec2(r.x, r.y), ImVec2(r.right(), r.bottom()), true);
            dl->AddText(L.ui ? L.ui : ImGui::GetFont(), font_size, ImVec2(std::round(r.x), std::round(r.y)), col,
                        text.c_str(), nullptr, r.w);
            dl->PopClipRect();
        };

        draw_wrapped(lay.subtitle, L.small_size, L.secondary, in.subtitle);

        // Step 1: caliper Command.
        text_at(dl, L.ui, L.ui_size, ImVec2(lay.cli_title.x, lay.cli_title.y + ty), L.text, in.cli_title);
        draw_wrapped(lay.cli_summary, L.small_size, L.faint, in.cli_summary);
        if (in.cli_action == "Installed" || in.cli_action == "Skipped") {
            const ImVec2 e = extent(L.ui, L.ui_size, in.cli_action);
            text_at(dl, L.ui, L.ui_size,
                    ImVec2(lay.cli_action.x + (lay.cli_action.w - e.x) * 0.5f,
                           lay.cli_action.y + (lay.cli_action.h - e.y) * 0.5f),
                    L.faint, in.cli_action);
        } else if (in.cli_action == "Installing...") {
            tag(L, dl, lay.cli_action, in.cli_action, L.accent);
        } else {
            if (house_button(L, dl, lay.cli_action, "##first_launch.cli.install", in.cli_action, idle, true)) {
                install_cli();
            }
            if (!lay.cli_skip.empty() && house_button(L, dl, lay.cli_skip, "##first_launch.cli.skip", "Skip", idle)) {
                skip_cli_setup();
            }
        }

        // Step 2: Private Python Environment.
        text_at(dl, L.ui, L.ui_size, ImVec2(lay.python_title.x, lay.python_title.y + ty), L.text, in.python_title);
        draw_wrapped(lay.python_summary, L.small_size, L.faint, in.python_summary);
        if (in.python_action == "Installed" || in.python_action == "Skipped") {
            const ImVec2 e = extent(L.ui, L.ui_size, in.python_action);
            text_at(dl, L.ui, L.ui_size,
                    ImVec2(lay.python_action.x + (lay.python_action.w - e.x) * 0.5f,
                           lay.python_action.y + (lay.python_action.h - e.y) * 0.5f),
                    L.faint, in.python_action);
        } else if (in.python_action == "Setting up...") {
            tag(L, dl, lay.python_action, in.python_action, L.accent);
        } else {
            if (house_button(L, dl, lay.python_action, "##first_launch.python.install", in.python_action, idle, true)) {
                install_runtime();
            }
            if (!lay.python_skip.empty() &&
                house_button(L, dl, lay.python_skip, "##first_launch.python.skip", "Skip", idle)) {
                skip_python_setup();
            }
        }

        // Step 3: Optional Python Features once private Python is available.
        if (!lay.features_title.empty() && setup_state_.has_python) {
            dl->AddLine(ImVec2(lay.features_title.x, lay.features_title.y - m.gap),
                        ImVec2(lay.features_title.right(), lay.features_title.y - m.gap), L.rule_faint);
            text_at(dl, L.ui, L.small_size, ImVec2(lay.features_title.x, lay.features_title.y), L.faint,
                    "Python Features");
            const auto& features = setup_state_.features;
            for (size_t i = 0; i < features.size() && i < lay.feature_labels.size() && i < lay.feature_buttons.size();
                 ++i) {
                const SetupFeatureStatus& f = features[i];
                const WidgetRect& lr = lay.feature_labels[i];
                const WidgetRect& br = lay.feature_buttons[i];
                if (!lr.empty()) {
                    dl->PushClipRect(ImVec2(lr.x, lr.y), ImVec2(lr.right(), lr.bottom()), true);
                    text_at(dl, L.ui, L.ui_size, ImVec2(lr.x, lr.y + ty), L.text, f.title);
                    if (!f.summary.empty()) {
                        const float sx = lr.x + extent(L.ui, L.ui_size, f.title).x + m.gap;
                        if (sx < lr.right()) {
                            text_at(dl, L.ui, L.small_size, ImVec2(sx, lr.y + small_ty), L.faint,
                                    "\xe2\x80\x94 " + f.summary);
                        }
                    }
                    dl->PopClipRect();
                }
                const std::string action = feature_action_text(f);
                if (action == "Installed" || action == "Unavailable") {
                    const ImVec2 e = extent(L.ui, L.ui_size, action);
                    text_at(dl, L.ui, L.ui_size,
                            ImVec2(br.x + (br.w - e.x) * 0.5f, br.y + (br.h - e.y) * 0.5f), L.faint, action);
                } else if (action == "Installing..." || action == "Removing...") {
                    tag(L, dl, br, action, L.accent);
                } else {
                    const bool can_install = idle && !setup_state_.uv_exe.empty();
                    if (house_button(L, dl, br, ("##first_launch.feature." + f.id).c_str(), action, can_install)) {
                        install_feature(f.id);
                    }
                }
            }
        }

        if (!lay.note.empty() && !feature_note_.empty()) {
            draw_wrapped(lay.note, L.ui_size, L.accent, feature_note_);
        }
    }

    if (scrollable) {
        if (body_open) {
            ImGui::SetCursorScreenPos(ImVec2(W.x + m.pad, W.y + lay.content_h - scroll_y));
            ImGui::Dummy(ImVec2(0.0f, 0.0f));
        }
        ImGui::EndChild();
    }

    if (ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows) && ImGui::IsKeyPressed(ImGuiKey_Escape, false) &&
        !ImGui::GetIO().WantTextInput) {
        dismiss_first_launch();
    }
    ImGui::End();
}

}  // namespace caliper_host
