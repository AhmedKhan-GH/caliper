---
kind: procedure
---

# Network Streams

A C++17 program streams views over loopback WebSocket with `serve()`. It can also link to a `caliper serve` hub with `connect()`. See [Network Streaming](network-streaming.md) for the transport design and [Session and Transport Calls](transport-calls.md) for full option tables.

```mermaid
sequenceDiagram
    participant App as C++ Program
    participant Hub as Hub (caliper serve)
    participant View as Viewer
    App->>Hub: connect(url) over WebSocket 3.2
    View->>Hub: attach with token
    App-->>Hub: views, snapshots, series, scenes
    Hub-->>View: relayed frames
    View->>Hub: controls and selection
    Hub->>App: forwarded requests
```

Both direct servers and hubs speak Caliper Net wire protocol 3.2 on `/v3/stream` and accept the same viewer flags.

## Direct Loopback Server

Start an embedded server inside your program with `caliper::serve()` or `Session::serve()`:

```cpp
#include <caliper/caliper.hpp>
#include <iostream>

caliper::ServeOptions opts;
opts.port = 0;            // ephemeral loopback port
opts.script = "trainer";
opts.control = true;

caliper::Session session;
session.serve(opts);

std::cout << "Web link:    " << session.url() << "\n";
std::cout << "Stream link: " << session.stream_url() << "\n";
```

The server binds exclusively to `127.0.0.1` and generates a random 16-byte hex token when `opts.token` is empty. Set `opts.control = false` to serve views in read-only mode. Set `opts.assets_dir` to a folder of Caliper Web files if you open `session.url()` in a browser directly.

## Viewer Attachment

Attach Caliper App or Caliper Viewer (`caliper-viewer`) to the printed `stream_url()`:

```sh
caliper --url "ws://127.0.0.1:8765/v3/stream?token=$TOKEN"
```

Run a headless verification check with Caliper Viewer (`caliper-viewer`):

```sh
caliper-viewer --headless --url "ws://127.0.0.1:8765/v3/stream?token=$TOKEN" --exit-after 5 --stats
```

In Caliper App, you can also click **Attach Session**, paste either `session.url()` or `session.stream_url()`, and click `Attach link`.

## Hub Connection

Start a persistent `caliper serve` hub when several binaries stream at once or when you inspect runs after exit:

```sh
caliper serve --port 7340
```

Pass `--allow-control` to `caliper serve` if viewers should pause sessions, change parameters, or run actions through the hub. Then connect your C++ program to the hub URL:

```cpp
caliper::ConnectOptions copts;
copts.token = hub_token;
copts.script = "sim-worker-1";
copts.session_id = "sim-run-1";

caliper::Session session;
session.connect("ws://127.0.0.1:7340/v3/stream", copts);

if (!session.wait_connected(5000)) {
    std::cerr << "hub not ready yet, background reconnect stays active\n";
}
```

`connect()` accepts either `http://` or `ws://` URLs and appends `/v3/stream` and `?token=` when absent. The call returns immediately and reconnects in the background if the hub restarts. Call `session.disconnect()` to detach from the hub while local views stay active, or call `session.close()` at program exit.

## Local Shared Memory

On macOS and Linux, a program can open a local POSIX shared-memory session alongside or instead of a WebSocket server:

```cpp
caliper::LocalOptions lopts;
lopts.script = "trainer";
session.open_local(lopts);
```

On macOS, **Sessions** in Caliper App lists that local session from its session file. On Linux, use a [headless reader](live-streaming.md#local-shared-memory) on the same machine. Call `session.close_local()` or `session.close()` to unlink all segments cleanly.

## Error Reference

| Symptom | Cause | Remedy |
|---|---|---|
| Connection refused | Port closed or program exited | Check `session.port()` and keep `Session` alive |
| HTTP 403 on WebSocket upgrade | Token mismatch | Copy the current `session.stream_url()` token |
| Control requests return `forbidden` | Control disabled on server or hub | Keep `opts.control = true` and start hub with `--allow-control` |
| `open_local()` throws `std::runtime_error` | Unsupported platform, session name in use or no space for the control segment | Check the error and the shared memory space. Use `serve()` or `connect()` on Windows |
