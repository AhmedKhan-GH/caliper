// How caliper-mcp reaches the running app (app_client.h).
#include <caliper_builder/mcp/app_client.h>

#include "../../caliper_versions.gen.h"
#include "caliper_codes.gen.h"
#include "codec.h"
#include "names_gen.h"

#include <caliper_builder/commands/command_table.h>
#include <caliper_builder/commands/schema.h>
#include <caliper_builder/commands/sha256.h>

#include <algorithm>
#include <string>

namespace caliper_builder::mcp {

using nlohmann::json;

namespace {

std::string dump(const json& j) { return j.dump(-1, ' ', false, json::error_handler_t::replace); }

// The message of an API error body {"error": "..."}, or the reason phrase.
std::string server_message(const HttpResponse& r) {
    if (r.body.size() <= 64u << 10 && detail::json_depth_ok(r.body, 16)) {
        const json j = json::parse(r.body, nullptr, false);
        if (j.is_object()) {
            const auto e = j.find("error");
            if (e != j.end() && e->is_string()) return e->get<std::string>().substr(0, 1000);
        }
    }
    return r.reason.substr(0, 200);
}

std::string seconds(int ms) {
    const int s = (ms + 999) / 1000;
    return std::to_string(s) + (s == 1 ? " second" : " seconds");
}

// A transport fault, or an API file fault, as a tool error.
Error transport_error(const Error& http, int timeout_ms) {
    const std::string& c = http.code;
    const std::string api_name(caliper_names::kProductHttpApiTitle);
    if (c == caliper_codes::kHttpConnectRefused)
        return {caliper_codes::kMcpAppUnreachable,
                api_name + " does not answer on " + http.where +
                    ": the app named in the API file may have exited. Start the app with --api.",
                http.where};
    if (c == caliper_codes::kHttpConnectTimeout || c == caliper_codes::kHttpReadTimeout || c == caliper_codes::kHttpTimeout)
        return {caliper_codes::kMcpTimeout, "The app did not answer within " + seconds(timeout_ms) + ".", http.where};
    if (c == caliper_codes::kHttpCancelled) return {caliper_codes::kMcpCancelled, "The call was cancelled.", ""};
    if (c == caliper_codes::kHttpTooLarge) return {caliper_codes::kMcpResponseTooLarge, http.message, http.where};
    if (c == caliper_codes::kHttpBadResponse || c == caliper_codes::kHttpRedirect)
        return {caliper_codes::kMcpBadResponse, api_name + " gave an answer caliper-mcp does not take: " + http.message,
                http.where};
    return {caliper_codes::kMcpAppUnreachable, api_name + " could not be reached: " + http.message, http.where};
}

// The tool error of an HTTP status that is not success, common to every route.
Error status_error(const HttpResponse& r, const std::string& what) {
    const std::string msg = server_message(r);
    const std::string api_name(caliper_names::kProductHttpApiTitle);
    switch (r.status) {
        case 401:
            return {caliper_codes::kMcpUnauthorized,
                    api_name + " refused the session token from the API file; the app may have restarted. Retry the call.",
                    what};
        case 403: return {caliper_codes::kMcpForbidden, api_name + " refused the request (403): " + msg, what};
        case 503: return {caliper_codes::kMcpAppBusy, "The app is busy or closing (503): " + msg + ". Retry in a moment.", what};
        case 504:
            return {caliper_codes::kMcpAppTimeout, "The app did not take the request in time (504): " + msg + ". Retry in a moment.",
                    what};
        default:
            return {caliper_codes::kMcpHttpError, api_name + " answered " + std::to_string(r.status) + ": " + msg, what};
    }
}

bool instrument_id_ok(const std::string& id) {
    if (id.empty() || id.size() > 128) return false;
    int seg = 0;
    for (char c : id) {
        if (c == '.') {
            if (seg == 0) return false;
            seg = 0;
            continue;
        }
        const bool ok = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-';
        if (!ok) return false;
        seg++;
    }
    return seg > 0;
}

}  // namespace

AppClient::AppClient(AppClientOptions options, Log log) : options_(std::move(options)), log_(std::move(log)) {
    if (!log_) log_ = [](const std::string&) {};
    std::vector<CommandDescriptor> builtin = options_.builtin.empty() ? command_table() : options_.builtin;
    ToolTableBuild b = build_tool_table(std::move(builtin), "built-in");
    for (const auto& d : b.dropped) log_("built-in command " + d.where + " left out: " + d.message);
    if (b.table) {
        builtin_ = b.table;
    } else {
        log_("the built-in command table is unusable: " + b.error.message);
        builtin_ = build_tool_table({}, "built-in").table;
    }
}

std::vector<std::string> AppClient::known_tokens() const {
    std::lock_guard<std::mutex> g(mu_);
    return {tokens_.begin(), tokens_.end()};
}

ApiFileRead AppClient::read_endpoint() {
    ApiFileRead f = read_api_file(options_.api_file);
    if (f.error.ok()) {
        std::lock_guard<std::mutex> g(mu_);
        tokens_.insert(f.endpoint.token);
    }
    return f;
}

void AppClient::close_connection() {
    closed_.store(true);  // Interrupt a credential request before waiting for its socket.
    std::lock_guard<std::mutex> lock(connection_mu_);
    connection_.close();
    connection_token_.clear();
}

bool AppClient::authorize(const ApiEndpoint& ep, const std::atomic<bool>* cancel, std::string& token,
                          HttpResponse& failure) {
    token = ep.token;
    if (!ep.mcp_connection || options_.origin != "mcp") return true;
    std::lock_guard<std::mutex> lock(connection_mu_);
    if (closed_.load()) {
        failure.error = {caliper_codes::kHttpCancelled, "The MCP connection closed.", ""};
        return false;
    }
    if (connection_token_.empty() || !ep.same_as(connection_endpoint_)) {
        connection_.close();
        connection_token_.clear();
        HttpRequest open;
        open.target = "/" CALIPER_VERSION_HTTP_API_PREFIX "/mcp/connection";
        open.headers.push_back({"Authorization", "Bearer " + ep.token});
        HttpLimits limits;
        limits.read_timeout_ms = options_.app_timeout_ms;
        auto reply = loopback_http_request("127.0.0.1", ep.port, open, limits, cancel, &connection_, &closed_);
        if (!reply.ok() || reply.status != 200) {
            failure = std::move(reply);
            return false;
        }
        if (!connection_.open() || !valid_api_token(reply.body)) {
            connection_.close();
            failure.error = {caliper_codes::kMcpBadResponse, "Invalid MCP connection credential.", ""};
            return false;
        }
        connection_token_ = std::move(reply.body);
        connection_endpoint_ = ep;
        std::lock_guard<std::mutex> guard(mu_);
        tokens_.insert(connection_token_);
    }
    token = connection_token_;
    return true;
}

AppClient::Sent AppClient::send(HttpRequest request, const HttpLimits& limits, const std::atomic<bool>* cancel) {
    Sent out;
    ApiFileRead f = read_endpoint();
    if (f.error) {
        out.file_error = f.error;
        return out;
    }
    std::string token;
    const std::size_t plain_headers = request.headers.size();
    auto attempt = [&](const ApiEndpoint& ep) {
        request.headers.resize(plain_headers);
        out.endpoint = ep;
        if (!authorize(ep, cancel, token, out.response)) return;
        request.headers.push_back({"Authorization", "Bearer " + token});
        out.response = loopback_http_request("127.0.0.1", ep.port, request, limits, cancel);
    };
    attempt(f.endpoint);
    if (out.response.error.code == caliper_codes::kHttpConnectRefused || (out.response.ok() && out.response.status == 401)) {
        ApiFileRead again = read_endpoint();
        if (again.error.ok() && !again.endpoint.same_as(f.endpoint)) {
            log_("the API file names another port or token now; sending the request again");
            attempt(again.endpoint);
        } else if (again.error.ok() && out.response.status == 401 && token != f.endpoint.token) {
            {
                std::lock_guard<std::mutex> lock(connection_mu_);
                if (connection_token_ == token) connection_token_.clear();
            }
            attempt(again.endpoint);
        }
    }
    return out;
}

std::shared_ptr<const ToolTable> AppClient::table(bool* changed) {
    std::lock_guard<std::mutex> refresh(table_mu_);
    std::shared_ptr<const ToolTable> chosen;
    std::string note;
    const ApiFileRead f = read_endpoint();
    if (f.error) {
        chosen = builtin_;
        note = "the built-in command table, since the app is not running";
    } else {
        {
            std::lock_guard<std::mutex> g(mu_);
            if (have_cached_ && cached_endpoint_.same_as(f.endpoint)) chosen = cached_table_;
        }
        if (!chosen) {
            HttpRequest req;
            req.method = "GET";
            req.target = "/" CALIPER_VERSION_HTTP_API_PREFIX "/commands";
            HttpLimits limits;
            limits.read_timeout_ms = options_.table_timeout_ms;
            limits.total_timeout_ms = 0;
            limits.max_body_bytes = options_.max_table_bytes;
            Sent s = send(req, limits, nullptr);
            bool cache = false;
            if (s.file_error) {
                chosen = builtin_;
                note = "the built-in command table, since the app is not running";
            } else if (s.response.error) {
                chosen = builtin_;
                note = "the built-in command table, since GET /" CALIPER_VERSION_HTTP_API_PREFIX "/commands failed: " +
                       s.response.error.message;
            } else if (s.response.status == 404) {
                chosen = builtin_;
                cache = true;
                note = "the built-in command table, since this app has no command layer yet";
            } else if (s.response.status != 200) {
                chosen = builtin_;
                note = "the built-in command table, since GET /" CALIPER_VERSION_HTTP_API_PREFIX "/commands answered " +
                       std::to_string(s.response.status);
            } else {
                const std::string& body = s.response.body;
                const json j = detail::json_depth_ok(body, 128) ? json::parse(body, nullptr, false) : json();
                ToolTableBuild b = j.is_discarded() || j.is_null()
                                       ? ToolTableBuild{nullptr, {}, {caliper_codes::kMcpBadCommandTable, "it is not JSON", ""}}
                                       : parse_app_command_table(j);
                for (const auto& d : b.dropped) log_("the app's command " + d.where + " is left out: " + d.message);
                cache = true;
                if (b.table) {
                    chosen = b.table;
                    note = "the app's command table";
                } else {
                    chosen = builtin_;
                    note = "the built-in command table, since the app's is malformed: " + b.error.message;
                }
            }
            if (cache) {
                std::lock_guard<std::mutex> g(mu_);
                have_cached_ = true;
                cached_endpoint_ = s.endpoint;
                cached_table_ = chosen;
            }
        }
    }
    bool say = false;
    {
        std::lock_guard<std::mutex> g(mu_);
        if (!note.empty() && note != last_source_note_) {
            say = true;
            last_source_note_ = note;
        }
        if (changed) *changed = !last_fingerprint_.empty() && last_fingerprint_ != chosen->fingerprint;
        last_fingerprint_ = chosen->fingerprint;
    }
    // The log may ask for known_tokens(), which takes mu_.
    if (say) log_("tools come from " + note + " (" + std::to_string(chosen->commands.size()) + " commands)");
    return chosen;
}

json AppClient::call(const CommandDescriptor& d, const json& sent, const std::atomic<bool>* cancel,
                     std::string_view turn_id) {
    // As the command layer reads it: a null or blank string on an optional argument
    // whose schema excludes it is the argument left out.
    const std::string tool_name = command_tool_name(d.name);
    json args = sent;
    drop_null_optional_args(d.args, &args);
    if (Error err = validate_command_value(d.args, args, "args")) {
        return tool_error_result(enrich_invalid_args(tool_name, d.args, std::move(err)));
    }
    const std::string body = dump(args);
    if (body.size() > (1u << 20)) {
        return tool_error_result(enrich_invalid_args(
            tool_name, d.args, {caliper_codes::kCommandInvalidArgs, "The arguments exceed 1 MiB as JSON text.", "args"}));
    }

    HttpRequest req;
    HttpLimits limits;
    limits.max_body_bytes = options_.max_response_bytes;
    limits.read_timeout_ms = options_.app_timeout_ms;
    limits.total_timeout_ms = 0;
    enum class Route { info, instruments, launch, capture, command } route = Route::command;
    if (d.name == "app.info") {
        route = Route::info;
        req.target = "/" CALIPER_VERSION_HTTP_API_PREFIX "/info";
    } else if (d.name == "app.instruments") {
        route = Route::instruments;
        req.target = "/" CALIPER_VERSION_HTTP_API_PREFIX "/instruments";
    } else if (d.name == "app.launch") {
        route = Route::launch;
        const auto id = args.find("id");
        if (id == args.end() || !id->is_string() || !instrument_id_ok(id->get<std::string>()))
            return tool_error_result(enrich_invalid_args(
                tool_name, d.args,
                {caliper_codes::kCommandInvalidArgs,
                 "An instrument id is 1 to 128 characters of lowercase a-z, 0-9, and '-', in non-empty dot-separated segments.",
                 "args.id"}));
        req.method = "POST";
        req.target = "/" CALIPER_VERSION_HTTP_API_PREFIX "/instruments/" + id->get<std::string>() + "/launch";
    } else if (d.name == "capture.frame") {
        route = Route::capture;
        req.target = "/" CALIPER_VERSION_HTTP_API_PREFIX "/capture.png";
    } else {
        req.method = "POST";
        req.target = "/" CALIPER_VERSION_HTTP_API_PREFIX "/commands/" + d.name;
        req.body = body;
        req.headers.push_back({"Content-Type", "application/json"});
        req.headers.push_back({"X-Caliper-Origin", options_.origin});
        limits.read_timeout_ms = options_.command_timeout_ms;
        limits.total_timeout_ms = 0;
        if (d.name == "events.wait") {
            // A long poll (design/instruments.md, Long Poll): the app holds
            // the call up to timeout_s, 10 when absent and 60 at most, and
            // the client waits that long plus the margin of an API v0 call,
            // whatever the command timeout says.
            const auto t = args.find("timeout_s");
            const double wait_s = t != args.end() && t->is_number() ? std::clamp(t->get<double>(), 0.0, 60.0) : 10.0;
            limits.read_timeout_ms = static_cast<int>(wait_s * 1000.0) + std::max(options_.app_timeout_ms, 0);
            limits.total_timeout_ms = 0;
        }
    }

    if (!turn_id.empty() && options_.origin == "mcp" && (route == Route::command || route == Route::launch))
        req.headers.push_back({"X-Caliper-Turn", command_sha256_hex(turn_id)});
    Sent s = send(req, limits, cancel);
    if (s.file_error) return tool_error_result(s.file_error);
    if (s.response.error) return tool_error_result(transport_error(s.response.error, limits.read_timeout_ms));
    const HttpResponse& r = s.response;

    if (route == Route::capture) {
        if (r.status == 501)
            return tool_error_result({caliper_codes::kCaptureUnavailable,
                                      "The app cannot capture its frame on this renderer: it reads its window back "
                                      "only on Metal, and answers 501 on the GL and Vulkan renderers (" +
                                          server_message(r) + ").",
                                      "GET /" CALIPER_VERSION_HTTP_API_PREFIX "/capture.png"});
        if (r.status != 200)
            return tool_error_result(status_error(r, "GET /" CALIPER_VERSION_HTTP_API_PREFIX "/capture.png"));
        std::uint32_t w = 0, h = 0;
        if (!detail::png_size(r.body, &w, &h))
            return tool_error_result({caliper_codes::kMcpBadResponse, "The capture is not a PNG.",
                                      "GET /" CALIPER_VERSION_HTTP_API_PREFIX "/capture.png"});
        json result = {{"png_base64", detail::base64_encode(r.body)}, {"width", w}, {"height", h}};
        return tool_result_from_command(d, result);
    }

    if (route == Route::command && r.status == 404)
        return tool_error_result({caliper_codes::kMcpNoCommandLayer,
                                  "This version of the app has no command layer yet, so " + d.name +
                                      " cannot run. Only app_info, app_instruments, app_launch and capture_frame work "
                                      "against it.",
                                  "POST /" CALIPER_VERSION_HTTP_API_PREFIX "/commands/" + d.name});
    if (route == Route::launch && r.status != 200) {
        const std::string msg = server_message(r);
        if (r.status == 404) return tool_error_result({caliper_codes::kAppInstrumentNotFound, msg, "args.id"});
        if (r.status == 409) return tool_error_result({caliper_codes::kAppLaunchRefused, msg, "args.id"});
        if (r.status == 400)
            return tool_error_result(
                enrich_invalid_args(tool_name, d.args, {caliper_codes::kCommandInvalidArgs, msg, "args.id"}));
    }
    if (r.status != 200) return tool_error_result(status_error(r, req.method + " " + req.target));

    if (!detail::json_depth_ok(r.body, 128))
        return tool_error_result({caliper_codes::kMcpBadResponse, "The app's answer nests too deeply.", req.target});
    const json j = json::parse(r.body, nullptr, false);
    if (j.is_discarded()) return tool_error_result({caliper_codes::kMcpBadResponse, "The app's answer is not JSON.", req.target});
    if (route != Route::command) return tool_result_from_command(d, j);

    CommandResultParse env = command_result_from_json(j);
    if (env.error)
        return tool_error_result(
            {caliper_codes::kMcpBadResponse, "The app's answer is not a command result: " + env.error.message, req.target});
    if (!env.result.ok) {
        Error err = env.result.error;
        if (err.code == caliper_codes::kCommandInvalidArgs) err = enrich_invalid_args(tool_name, d.args, std::move(err));
        return tool_error_result(err, env.result.approval);
    }
    return tool_result_from_command(d, env.result.result);
}

}  // namespace caliper_builder::mcp
