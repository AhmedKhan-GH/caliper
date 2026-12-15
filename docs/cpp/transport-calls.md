---
kind: reference
figure: none
---

# Session and Transport Calls

`caliper::Session` owns local shared-memory segments, WebSocket servers, upstream hub connections, views, scenes, run controls, and GPU program state. Free functions in `namespace caliper` operate on `caliper::default_session()`.

## Session Lifecycle

```cpp
class Session {
public:
    Session();
    ~Session();
    Session(Session&&) noexcept;
    Session& operator=(Session&&) noexcept;
    void close();
};

Session& default_session();
void close();
```

`Session` is move-only and non-copyable. Its destructor calls `close()`, which joins the pump thread, wakes any paused `step()`, shuts down GPU programs, unlinks local shared-memory segments, and closes network sockets. `default_session()` returns a process-wide singleton `Session`.

## Local Shared Memory Calls

```cpp
void open_local(const LocalOptions& opts = {});
void close_local();

bool Session::local_open() const;
bool Session::local_attached() const;
std::string Session::local_session() const;
std::string Session::local_session_file() const;
```

`open_local()` opens a POSIX shared-memory live session on macOS and Linux. It throws `std::runtime_error` on other platforms. `close_local()` closes the local segments and leaves any active WebSocket transport open. Use `local_attached()` to check the local heartbeat independently of network viewers. The Linux trainer uses this check in `--mode attach`.

| Field in `LocalOptions` | Type | Default | Purpose |
|---|---|---|---|
| `session` | `std::string` | empty | Explicit session token (auto-generated `clp-<pid>-<hex>` when empty) |
| `script` | `std::string` | empty | Display name stored in the control header and session file |
| `data_dir` | `std::string` | empty | Root folder for live session records in `live/` (uses `CALIPER_DATA_DIR` or OS default when empty) |
| `write_session_file` | `bool` | `true` | Write the mode `0600` discovery file under `<data_dir>/live/` |

## Direct Server Calls

```cpp
void serve(const ServeOptions& opts = {});

bool Session::serving() const;
uint16_t Session::port() const;
std::string Session::url() const;
std::string Session::stream_url() const;
std::string Session::token() const;
std::string Session::session_id() const;
int Session::attached() const;
```

`serve()` starts a loopback HTTP and WebSocket server on `127.0.0.1` that speaks Caliper Net wire protocol 3.2 at `/v3/stream`. `url()` returns `http://127.0.0.1:<port>/?token=<token>`, and `stream_url()` returns `ws://127.0.0.1:<port>/v3/stream?token=<token>`. Both return an empty string while the server does not listen. `attached()` returns the sum of attached WebSocket viewers plus `1` if a local shared-memory viewer heartbeat is fresh.

| Field in `ServeOptions` | Type | Default | Purpose |
|---|---|---|---|
| `port` | `uint16_t` | `0` | Loopback TCP port (`0` selects an ephemeral port) |
| `token` | `std::string` | empty | Explicit session token (random 32-char hex string when empty) |
| `script` | `std::string` | empty | Script label sent in session identity (default `"caliper-cpp"`) |
| `session_id` | `std::string` | empty | Session identifier (auto-generated `clp-<pid>-<hex>` when empty) |
| `control` | `bool` | `true` | Allow connected loopback clients to issue run-control mutations |
| `programs` | `bool` | `true` | Advertise GPU derive program support in `WELCOME` |
| `audio` | `std::optional<bool>` | unset | Enable or force off Wire 3.2 `audio` negotiation (reads `CALIPER_AUDIO` when unset) |
| `max_connections` | `int` | `64` | Maximum concurrent TCP connections (`kDefaultMaxConnections`) |
| `series_retain` | `size_t` | `1048576` | Retained float history per series (`kSeriesNetworkRetain`, floor `4096`) |
| `assets_dir` | `std::string` | empty | Optional folder of static Caliper Web files served over HTTP |

## Hub Connection Calls

```cpp
void connect(const std::string& hub_url, const ConnectOptions& opts = {});
void disconnect();

bool Session::connected() const;
bool Session::wait_connected(int timeout_ms = kDefaultWaitConnectedMs) const;
```

`connect()` starts a background upstream WebSocket connection to a `caliper serve` hub and returns immediately. It normalizes `http://` to `ws://`, appends `/v3/stream` if absent, and appends `?token=` when `opts.token` is set and absent from `hub_url`. It throws `std::invalid_argument` if `hub_url` lacks a scheme.

`connected()` reports whether the upstream session handshake is active. `wait_connected()` polls every 10 ms until `connected()` becomes `true` or `timeout_ms` expires. `disconnect()` closes the upstream link while any local `serve()` listener or local shared-memory session stays open.

| Field in `ConnectOptions` | Type | Default | Purpose |
|---|---|---|---|
| `token` | `std::string` | empty | Hub token appended to `hub_url` when not already in the query string |
| `script` | `std::string` | empty | Script label announced to the hub |
| `session_id` | `std::string` | empty | Proposed session ID (hub appends `-2`, `-3` on live collision) |
| `control` | `bool` | `true` | Accept run controls forwarded by a hub started with `--allow-control` |
| `programs` | `bool` | `true` | Advertise GPU derive program support to the hub |
| `audio` | `std::optional<bool>` | unset | Enable or force off Wire 3.2 `audio` negotiation (reads `CALIPER_AUDIO` when unset) |
| `series_retain` | `size_t` | `1048576` | Retained float history per series (`kSeriesNetworkRetain`, floor `4096`) |
