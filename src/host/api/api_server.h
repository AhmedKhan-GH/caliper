#pragma once
// ============================================================================
// api_server.h: Caliper API v0, an HTTP interface to the running app on
// 127.0.0.1 (docs/agents/http-api.md). It is off unless the app starts with
// --api or CALIPER_API=1; `caliper`, `caliper dev` and `caliper shot` take it
// (api/app_api.h starts it for them).
//
//   GET  /v0/info                       the host's version, epoch, services and SDK
//   GET  /v0/instruments                the instruments the app's loader lists, as
//                                       `caliper list` shows them
//   POST /v0/instruments/{id}/launch    open that instrument's page
//   GET  /v0/capture.png                the app's current frame as a PNG
//   GET  /v3/stream                     the WebSocket of wire protocol v3
//   GET  /v0/stream                     the same WebSocket, under the API's prefix
//   GET  /v0/commands                   the command layer's descriptor table
//   POST /v0/commands/{name}            run a command; the args object is the body
//   GET  /v0/approvals/{id}             what became of a command that needed approval
//   GET  /v0/blueprint                       the browser viewer of blueprint-based instruments, a page
//   POST /v0/session                    the page exchanges its launch code for the browser session token
//   DELETE /v0/session                  the page ends its browser session as it closes
//
// THE COMMAND LAYER. The last three are served only while a CommandGateway
// (api/command_gateway.h) is set with set_command_gateway(); without one they
// answer 404, as for any path the API does not serve. POST /v0/commands/{name}
// is the one request that has a body: a JSON object of at most 1 MiB
// (kMaxCommandBody) with Content-Type application/json, read by the hub's
// thread only after the request head passed every check. It answers the
// command layer's result envelope with 200, whether `ok` is true or false;
// faults of the request itself keep their status. The origin of the
// invocation is the origin of the token that authenticated the request (see
// TOKENS), never a header: X-Caliper-Origin is ignored, so no request can
// claim an origin its token does not have. X-Caliper-Group gives its group,
// and X-Caliper-Preview the id of a stacked preview that its edits apply to.
// A command that needs approval is held for the origins mcp and agent while
// the person decides, up to Options::command_approval_wait_ms, and answers
// command.needs_approval at once for api, whose caller reads the outcome from
// GET /v0/approvals/{id}.
//
// TOKENS. Each token has a fixed origin. Options::token is the person's own
// (api): unreviewed scripting, printed on the app's start line and written to
// no file. Options::mcp_token (mcp) is the one the API file holds, for an
// outside agent's caliper-mcp: its blueprint edits and destructive commands are
// reviewed in the app. issue_token() makes a token for an agent the app
// starts (agent: the side chat's agent, the widget agent's sidecar), and
// revoke_token() ends it when that agent's session ends; an unknown or
// revoked token is 401. Options::viewer_token opens the blueprint page only (THE
// BLUEPRINT PAGE). Every comparison is constant-time. The stream (/v3/stream) takes
// the person's token, which may control a run when allow_control is on, and
// the mcp and agent tokens, which watch it and may not control
// (HubOptions::stream_access); the viewer token does not open it.
//
// THE BLUEPRINT PAGE. GET /v0/blueprint answers Options::blueprint_page_html, the page of
// the web package that draws a saved instrument in a browser
// (web/src/blueprint/), embedded in the executable; no file is read. The page
// takes the token and the instrument's id from its own address and calls
// blueprint.get, instrument.list and panel.data. Options::viewer_token is a second
// token for it: a request that carries the viewer token instead of the
// session token may only GET the page and POST those three commands
// (kViewerCommands), always from the origin viewer, so the link printed for
// the page never opens the rest of the API or the command layer's edits;
// anything else is refused with 403.
//
// THE BROWSER SESSION. Open in Browser makes the page a second window on the
// app's session, which acts as the person does in the app's own UI. Its link
// carries a launch code in the query parameter `token` (issue_launch_code()),
// which opens only two things: GET /v0/blueprint, which does not use it up, and
// POST /v0/session with the code in the Authorization header, which uses it up
// and answers {"token", "asset_token", "origin": "ui"}. A used code, an expired
// one (Options::launch_code_life_ms) and the code of an earlier link are 401;
// a second exchange of the code that opened the live session, within that
// code's life, also ends that session (RFC 6749, section 4.1.2: a code used
// twice revokes what it gave). After the code's life it is only refused, so
// that an old link in a browser's history or preload ends no session.
// The read-only link's page asks with the viewer token, which gets
// {"origin": "viewer"} and nothing else, so that it reads as before.
// The session token has the origin ui of the app's own UI. It comes only in
// the Authorization header, never in a query, so the page keeps it in memory
// and never puts it in an address. It runs the commands of kSessionCommands
// only, reads GET /v0/approvals/{id} and the page, and ends its session with
// DELETE /v0/session; every other endpoint and command is 403, and the stream
// refuses it. The asset token opens the three files of kBlueprintAssets only,
// so the page may put it in the query of their addresses. With any of the
// three, an Origin header must name this server itself (127.0.0.1 or localhost
// with its port), not another loopback page. The app holds one browser session
// at most: a new launch code, end_session() (the page comes back to the app,
// which only the hidden app's test driver asks for until the app has a
// control for it) and stop() (quit) revoke its tokens and any unused code,
// and DELETE /v0/session ends it when the page unloads for good. Its commands
// carry the client "browser" and the session's number (CommandSource::session),
// by which approval.decide decides only that session's own run starts and
// forks. A command of a session that ended while it waited for the frame
// thread is 401.
//
// THE STREAM. /v3/stream is wire protocol v3 with the app in the hub role: the
// hub of `caliper serve` (net/hub.h) runs on the API's port, so producers
// connect to the app and become sessions, and viewers list them and attach to
// one, as with `caliper serve`. It is the protocol's own path, so every client
// of the protocol (the app's NetSource, caliper-viewer --url, the browser
// element) attaches to it unchanged; /v0/stream is an alias of it. Every check
// of the upgrade is the protocol's, on either path.
//
// SECURITY. Every request gets the stream's checks (net/wire.h,
// net/http_door.h): the server listens on 127.0.0.1 only; the Host header must
// name 127.0.0.1 or localhost with the API's port (403); an Origin header, when
// present, must be one the protocol accepts (403); and the session token must
// come with it, compared in constant time. A plain request carries the token
// in an "Authorization: Bearer <token>" header, and a GET may carry it as the
// query parameter `token` instead, as the WebSocket does; a POST takes the
// header only. A missing or wrong token answers 401 (403 on the stream, as the
// protocol says). Nothing else is served: no files and no way to run code but
// the commands of the command layer, which build data. A request with a body
// is refused (413), except a command's arguments, and launch takes only an
// instrument id in its path that the app's loader lists.
//
// THREADS. The hub's thread answers every request and never waits for the
// app. A request that reads or changes the app's state is a Call that the
// frame thread takes at the start of a frame (take()) and answers with
// reply(), or with reply_capture() at the end of that frame for a capture. A
// call not answered within frame_timeout_ms gets 504, and at most max_pending
// calls wait at once (503 beyond). A capture's PNG is encoded on a worker
// thread, so neither the frame loop nor the stream waits for the encoder.
// A command request waits for the frame thread the same way: take() hands it
// to the gateway on the frame thread, and from then on it is held, without a
// thread of its own, until the command layer answers it; take() and the hub's
// thread look for its answer without waiting. At most max_commands command
// requests are held or waiting at once (503 beyond), and one the frame thread
// took that has no answer within command_timeout_ms gets 504.
// Host-internal C++17 on net/; no graphics dependency.
// ============================================================================
#include "../../caliper_versions.gen.h"
#include "api/command_gateway.h"
#include "net/hub.h"
#include "net/ws.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace caliper_api {

// The port the API listens on without --api-port.
constexpr uint16_t kDefaultPort = 7341;
// Where the stream is mounted: the protocol's path, and an alias under /v0/.
inline constexpr char kStreamPath[] = CALIPER_NET_PATH;
inline constexpr char kStreamAlias[] = "/" CALIPER_VERSION_HTTP_API_PREFIX "/stream";
// The largest body POST /v0/commands/{name} takes.
constexpr size_t kMaxCommandBody = size_t(1) << 20;

// ---- routing --------------------------------------------------------------------------

enum class Route { None, Info, Instruments, Launch, Capture, Stream, McpConnection, Commands, Command, Approval, BlueprintPage, BlueprintAsset, Session, Audio };

// The binary audio clip endpoint (gated by CALIPER_AUDIO=1).
inline constexpr char kAudioPath[] = "/" CALIPER_VERSION_HTTP_API_PREFIX "/audio";

struct AudioQuery {
    std::string source;
    int64_t step = 0;
};
// Validates raw query string for GET /v0/audio?source=<id>&step=<step>.
bool parse_audio_query(const std::string& raw_query, AudioQuery* out, std::string* err = nullptr);

struct AudioClip {
    uint32_t sample_rate = 0;   // Hz in [8000, 192000]
    int32_t channels = 0;       // 1 or 2
    int64_t frames = 0;         // >= 1
    int64_t step = 0;           // >= 0
    std::string pcm_bytes;      // raw little-endian float32 PCM (frames * channels * 4 bytes)
};

struct AudioLookupResult {
    int status = 404;           // 200 on hit, else 404 / 413 / ...
    std::string error;          // JSON error message when status != 200
    AudioClip clip;
};
using AudioLookup = std::function<AudioLookupResult(const std::string& source, int64_t step)>;

// The blueprint page's path, and the commands a request with the viewer token may run.
inline constexpr char kBlueprintPagePath[] = "/" CALIPER_VERSION_HTTP_API_PREFIX "/blueprint";
// The files of the WebAssembly views that the blueprint page loads to draw the
// programs of its scene panels, GET /v0/blueprint/<name> (Options::blueprint_assets_dir):
// these three names only, never a path that the request names.
inline constexpr char kBlueprintAssetHead[] = "/" CALIPER_VERSION_HTTP_API_PREFIX "/blueprint/";
inline constexpr const char* kBlueprintAssets[] = {"caliper-views-loader.js", "caliper-views.js", "caliper-views.wasm"};
bool blueprint_asset(const std::string& name);
// page.snapshot is the instrument page's snapshot of the session, of the open instrument only
// (caliper_builder/session/page_snapshot.h).
inline constexpr const char* kViewerCommands[] = {"blueprint.get", "instrument.list", "panel.data", "page.snapshot"};
bool viewer_command(const std::string& name);

// The browser session's route (THE BROWSER SESSION): POST exchanges the launch
// code, DELETE ends the session.
inline constexpr char kSessionPath[] = "/" CALIPER_VERSION_HTTP_API_PREFIX "/session";
// The commands the browser session token runs: those that the app's own UI
// issues, or writes the same state as, on an instrument page, in the Runs
// panel and in the project tabs, and the person's decision on a review card.
// The native UI writes most of this state directly; the command named here
// for each write is the one whose handler writes the same state. Nothing that
// edits a blueprint or a saved instrument (build mode stays in the app), no
// file, loader, data import or workspace write, and no command that only an
// agent or a piece sends, such as the interventions and the traces.
inline constexpr const char* kSessionCommands[] = {
    // Transport and cursor scrub: blueprint_transport.cpp and the pieces'
    // cursor writes (apply_ui_cursor_writes) move the cursor.
    "cursor.get", "cursor.set", "cursor.step",
    // Run controls on the page: pause and resume, a parameter's slider and a
    // run action's button (blueprint_controls.cpp), and the run state they show.
    "run.state", "run.pause", "run.set_param", "run.action",
    // Instrument state, controls and picks: a piece's state write, a
    // control's value and a pick (blueprint_runtime.cpp, blueprint_controls.cpp).
    "state.get", "state.set", "control.set", "selection.get", "selection.set",
    // The page's data and the pieces' evaluation requests: the reads the
    // viewer token runs too, and run.eval, whose effect is read.
    "blueprint.get", "panel.data", "run.eval",
    // The snapshot of the session that the browser's copy of the app's runtime draws the open
    // instrument from (page_snapshot.h): a read of the open instrument only.
    "page.snapshot",
    // The Runs panel (runs_panel.cpp): the list, a start, a fork and a stop.
    // A start and a fork still wait for a review card.
    "run.list", "run.start", "run.fork", "run.stop",
    // The project tabs: the saved instruments and the switch to one
    // (instrument.open, as blueprint_page.cpp's request_open sends it).
    "instrument.list", "instrument.open",
    // The review card's Approve and Deny (approval_cards.cpp's decide).
    "approval.decide",
};
bool session_command(const std::string& name);

struct Routed {
    Route route = Route::None;   // None: 404
    const char* allow = "";      // the method the path takes ("GET" or "POST")
    bool method_ok = false;      // false: 405 with Allow
    std::string instrument_id;   // Launch: the id in the path
    std::string name;            // Command: the command's name; Approval: the approval id
};
// The endpoint a method and path name. The path is matched exactly, without
// percent-decoding: an instrument id, a command name and an approval id hold no
// character that needs escaping. A command name or an approval id in the path
// is 1 to 128 characters without a '/'.
Routed route(const std::string& method, const std::string& path);

// The instrument ids launch accepts in its path: 1 to 128 characters of
// [A-Za-z0-9._-] (every valid manifest id is one).
bool plausible_instrument_id(const std::string& id);
// The approval ids GET /v0/approvals/{id} accepts: 1 to 128 characters of
// [A-Za-z0-9._:-] (the command layer's are "ap-<n>").
bool plausible_approval_id(const std::string& id);

// True when the request carries the session token: an "Authorization: Bearer
// <token>" header or, when query_ok, the query parameter `token`. Both are
// compared with wire::token_equal, in constant time.
bool token_ok(const caliper_net::HttpRequest& r, const std::string& token, bool query_ok);

// The tokens the server accepts, each with its origin: "api", "mcp", "agent"
// or "viewer", and for the browser session "launch" (the launch code), "ui"
// (the session token), "asset" (its asset token) and "used" (the code the
// live session came from, which only revokes it). find() compares the
// request's token with every entry in constant time and answers its origin,
// or "" for a missing or unknown token, and gives the token's client and
// current turn to the caller when requested, and whether it came in the query.
struct TokenTable {
    struct Entry {
        std::string token, origin, client, turn;
        std::shared_ptr<std::atomic<bool>> open;
    };
    std::vector<Entry> entries;
    // The server's own port, for the Origin rule of the browser session
    // (THE BROWSER SESSION); 0 refuses any Origin header with its tokens.
    uint16_t port = 0;
    // The browser session these entries hold, counted up at each launch code,
    // exchange and end, so that a command of an ended session is refused.
    uint64_t session_generation = 0;
    std::string find(const caliper_net::HttpRequest& r, bool query_ok, std::string* client = nullptr,
                     std::string* turn = nullptr, std::shared_ptr<const std::atomic<bool>>* open = nullptr,
                     bool* from_query = nullptr, std::string* presented = nullptr) const;
};

// The checks of a plain request after the door's Host check, in this order:
// Origin (403), route (404, then 405), token (401), then for a command: a
// repeated header that the checks read or the command takes (400), Transfer-Encoding (501), no
// Content-Length (411), one that is not a number (400) or over
// kMaxCommandBody (413), a Content-Type other than application/json (415),
// and with the viewer token an X-Caliper-Origin other than viewer (400); for
// every other endpoint: a body (413), the instrument id of a launch and the
// approval id of an approval (400). The command layer's three endpoints are
// 404 unless command_layer is true. The command's origin is the token's
// (TOKENS); X-Caliper-Origin is ignored for every other token. A request with
// the viewer token may GET the blueprint page and POST the kViewerCommands from the
// origin viewer only, and anything else is 403. The browser session's three
// tokens are refused outside what THE BROWSER SESSION lists (403), the session
// token also in a query (401), and with an Origin header other than the
// server's own (403); /v0/session takes them and a POST with the viewer token
// only (403). status 0 means it
// may be served; the body itself is checked once it has arrived.
struct Verdict {
    int status = 0;
    std::string message;   // for the JSON error body
    Routed routed;
    std::string origin;    // Command: "api", "mcp", "agent" or "viewer"
    std::string client;    // the token's client ("chat", "widget"), "" for none
    std::string agent_turn;
    std::shared_ptr<const std::atomic<bool>> turn_open;
    bool viewer = false;   // the request carries the viewer token
    // Session: the launch code or the session token that the request carries.
    std::string session_credential;
    // Audio: validated query parameters for GET /v0/audio.
    std::string audio_source;
    int64_t audio_step = 0;
    // Command: the request came with the token and a Content-Length within
    // kMaxCommandBody, so its body is read even when a later check (415, the
    // origin's 400) refuses it, and the refusal reaches the client before the
    // connection closes.
    bool body_ok = false;
};
Verdict check(const caliper_net::HttpRequest& r, const TokenTable& tokens, bool command_layer, bool audio_enabled);
Verdict check(const caliper_net::HttpRequest& r, const TokenTable& tokens, bool command_layer = false);
// The same with the person's token (api) and a viewer token alone.
Verdict check(const caliper_net::HttpRequest& r, const std::string& token, bool command_layer = false,
              const std::string& viewer_token = {});

// What a command's body holds, checked without building it: a JSON object,
// another JSON value, JSON nested deeper than kMaxJsonDepth, or not JSON (RFC
// 8259 in UTF-8, with paired surrogate escapes).
enum class BodyShape { Object, NotObject, TooDeep, NotJson };
constexpr int kMaxJsonDepth = 64;
BodyShape body_shape(const std::string& body);

// {"error": message}
std::string error_json(const std::string& message);

// ---- the server -----------------------------------------------------------------------

struct Options {
    uint16_t port = kDefaultPort;      // 0: any free port (see Server::port())
    std::string token;                 // the person's session token, origin api (caliper_net::valid_token)
    // The token of the API file, origin mcp (caliper_net::valid_token, not the
    // session token), or "" for none.
    std::string mcp_token;
    std::string info_json;             // the body of GET /v0/info
    std::string software_version;      // the hub's WELCOME software.version
    // The stream's hub forwards viewers' controls (wire protocol 3.1) only with
    // this (--allow-control with --api); off by default, as in caliper serve.
    bool allow_control = false;
    // Enable audio capability on the embedded hub, POST /v0/session, and GET /v0/audio.
    // When nullopt (default), reads caliper_audio::enabled() dynamically.
    std::optional<bool> audio;
    // Optional direct clip lookup for GET /v0/audio; when unset, routes through Call::Kind::Audio.
    AudioLookup lookup_audio;
    // Not empty: the app cannot read its frame back, and GET /v0/capture.png
    // answers 501 with this reason without asking the frame thread.
    std::string capture_unavailable;
    int frame_timeout_ms = 5000;       // a call waits this long for the frame thread (504)
    size_t max_pending = 8;            // calls waiting for the frame thread at once (503)
    // The command layer (set_command_gateway()).
    int command_approval_wait_ms = 120000;   // mcp, agent: a command held for approval waits this long
    int command_timeout_ms = 600000;         // a command the frame thread took answers within this (504)
    size_t max_commands = 32;                // command requests held or waiting at once (503)
    // The viewer token (caliper_net::valid_token, not the session token), or
    // "" for none; and the blueprint page that GET /v0/blueprint answers, "" for a 404.
    std::string viewer_token;
    std::string blueprint_page_html;
    // How long a launch code waits for its exchange (THE BROWSER SESSION).
    // The code only bridges the hand-off from the app to the page's first
    // script, which takes seconds, even when the browser must start first.
    // 60 s is an engineering choice that leaves room for a cold browser start
    // and stays far inside the 10 minutes that RFC 6749, section 4.1.2,
    // recommends as the most for a single-use authorization code, which also
    // travels through a browser. A link that a history or a log keeps is then
    // dead within a minute even when its page never opened.
    int launch_code_life_ms = 60000;
    // The clock of that life in milliseconds; empty for caliper_net::monotonic_ms().
    // A test sets it to move time without a wait.
    std::function<uint64_t()> now_ms;
    // The folder that holds the files of kBlueprintAssets, which GET /v0/blueprint/<name>
    // answers with either token, each at most kBlueprintAssetMaxBytes; "" or a
    // missing file is a 404, and the page then shows its programs' panels
    // without them.
    std::string blueprint_assets_dir;
    // Encodes tightly packed top-down RGBA8 as a PNG (export_encode_png).
    std::function<bool(const uint8_t*, uint32_t, uint32_t, std::string*)> encode_png;
    // One line per session that starts or ends on the stream; never the token.
    std::function<void(const std::string&)> log;
};

// What the frame thread is asked to do.
struct Call : CommandSource {
    enum class Kind { Instruments, Launch, Capture, Audio };
    uint64_t ticket = 0;
    Kind kind = Kind::Instruments;
    std::string instrument_id;   // Launch
    std::string audio_source;    // Audio
    int64_t audio_step = 0;      // Audio
};

struct Stats {
    uint64_t requests = 0;             // plain requests handed to the API
    uint64_t answered = 0;             // of which answered 2xx
    uint64_t refused = 0;              // answered 4xx
    uint64_t timeouts = 0;             // 504
    uint64_t busy = 0;                 // 503
    size_t pending = 0;                // calls waiting now, held commands included
    size_t commands_held = 0;          // of which commands the command layer holds
};

class Server {
public:
    explicit Server(Options o);
    ~Server();                         // stop()
    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;

    // Listens on 127.0.0.1 and starts the hub's thread and the encoder's.
    // False with *err (an invalid token, the port is taken).
    bool start(std::string* err);
    // Answers every waiting call with 503, stops the hub and joins the threads.
    void stop();

    uint16_t port() const;
    const std::string& token() const { return opt_.token; }
    const std::string& mcp_token() const { return opt_.mcp_token; }

    // A new token with the origin "agent" or "mcp" ("" for any other origin),
    // accepted until revoke_token(); any thread, while the server runs or not.
    // `client` names the agent the app issued it for ("chat" for the side
    // chat's agent, "widget" for the widget agent's sidecar): its commands
    // carry it (CommandRequest::client), so the command layer applies that
    // agent's mode; no request can name another (0 to 32 of a-z).
    std::string issue_token(const std::string& origin, const std::string& client = {});
    // Starts or ends an ACP turn for this chat token. Returns its current turn ID.
    std::string set_chat_turn(const std::string& token, bool open);
    // Ends an issued token: a request that carries it is then 401.
    void revoke_token(const std::string& token);

    // THE BROWSER SESSION, any thread. A new launch code for the link of Open
    // in Browser; it ends the browser session and any earlier code first.
    std::string issue_launch_code();
    // Ends the browser session and any unused launch code, saying `why` on
    // the log (the page came back to the app, the page closed, quit); its
    // tokens are then 401 on every endpoint. stop() ends it too.
    void end_session(const std::string& why);
    // True while a browser session token is valid.
    bool session_open() const;
    std::string base_url() const;      // http://127.0.0.1:<port>/v0
    std::string stream_url() const;    // ws://127.0.0.1:<port>/v3/stream (no token)
    // http://127.0.0.1:<port>/v0/blueprint?token=<viewer token>, "" without a
    // viewer token; a saved instrument opens with &instrument=<id> added.
    std::string blueprint_url() const;

    // ---- the frame thread ----
    // The calls waiting for the frame thread, oldest first. Cheap when none
    // wait: call it once per frame.
    std::vector<Call> take();
    // Answers an Instruments or Launch call with a JSON body. A call that has
    // timed out meanwhile is dropped.
    void reply(uint64_t ticket, int status, std::string json);
    // Answers a Capture call with the frame: w x h tightly packed RGBA8, which
    // the encoder thread turns into the PNG.
    void reply_capture(uint64_t ticket, uint32_t w, uint32_t h, std::vector<uint8_t> rgba);
    // Answers an Audio call with raw little-endian float32 PCM and metadata headers.
    void reply_audio(uint64_t ticket, AudioClip clip);
    // Installs or replaces a direct audio clip lookup handler (thread-safe).
    void set_audio_lookup(AudioLookup lookup);
    // take() also hands the command requests and approval lookups that wait
    // to the command gateway, and answers the commands it has answered; it
    // returns only the calls above.

    // The command layer the API serves (command_gateway.h), or none (the
    // command endpoints answer 404). Before start(), or while the server runs
    // on the thread that calls take(); clear it before the command layer
    // closes. Requests that wait for the frame thread then get 404, and
    // commands already held are answered when their PendingCommand is.
    void set_command_gateway(std::shared_ptr<CommandGateway> gateway);

    Stats stats() const;               // any thread
    caliper_net::HubStats hub_stats() const;

private:
    struct Impl;
    TokenTable tokens() const;
    // The stream's access for a token: full for the person's (api), watch
    // for mcp and agent tokens, refused for the viewer's and any other.
    caliper_net::HubOptions::StreamAccess stream_access(const std::string& presented) const;
    // The hub's thread: uses up `code` and opens the browser session; the reply
    // body, or "" when the code is used, expired or replaced meanwhile.
    std::string exchange_launch_code(const std::string& code);
    // Ends the browser session when `token` is still its token (DELETE /v0/session).
    void end_session_of(const std::string& token, const std::string& why);
    // Ends the browser session when `code` is the used code it came from.
    void end_session_at_reuse(const std::string& code);
    uint64_t session_generation() const;
    uint64_t now_ms() const;
    bool audio_active() const;
    // Under issued_mu_: a new random token that no other token equals.
    std::string fresh_token_locked() const;
    // Under issued_mu_: clears the browser session; true when anything was live.
    bool clear_session_locked();
    Options opt_;
    mutable std::mutex issued_mu_;
    std::vector<TokenTable::Entry> issued_;   // issue_token()'s
    // The browser session, under issued_mu_: the unused launch code and when
    // it was made, or the session token and its asset token.
    struct BrowserSession {
        std::string code;
        uint64_t code_made_ms = 0;
        std::string token, asset_token;
        std::string used_code;   // the code the live session came from, for the revocation at its reuse
        uint64_t used_code_made_ms = 0;   // when that code was made: the revocation holds within its life only
        uint64_t generation = 0;
    } browser_;
    std::shared_ptr<CommandGateway> gateway_;
    AudioLookup audio_lookup_;
    std::unique_ptr<Impl> impl_;
};

}  // namespace caliper_api
