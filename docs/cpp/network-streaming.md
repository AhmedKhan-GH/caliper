---
kind: concept
---

# Network Streaming

Network streaming delivers live views, 3-D scenes, selections, controls, and GPU programs from a C++ process over loopback WebSocket. The transport implements the [Caliper Net](../reference/wire-protocol.md) version 3.2 directly inside `libcaliper_cpp` with no Python runtime and no GIL.

```mermaid
flowchart LR
    app["C++ Producer Thread"] -->|snapshots and series| sender["NetSender I/O Thread"]
    sender -->|WebSocket /v3/stream| viewer["Caliper Web or Caliper App"]
    sender -->|upstream WebSocket| hub["Hub (caliper serve)"]
    hub -->|WebSocket /v3/stream| viewer
    viewer -->|subscriptions and controls| pump["Session Pump Thread"]
    pump -->|state updates| app
```

Every socket read, frame encode, and coalesced write runs on background threads. As a result, the producer loop never waits on a viewer.

## Direct Server and Hub Modes

A `caliper::Session` supports two network topologies from the same view calls, and one session can run both at once:

- **Direct server (`serve()`):** Opens a loopback HTTP and WebSocket server on `127.0.0.1` inside the C++ process. Set `ServeOptions::port` to `0` for an ephemeral port, or pass a fixed port. Pass `ServeOptions::assets_dir` if the server should also serve Caliper Web static files.
- **Hub producer (`connect()`):** Opens an upstream WebSocket client to a standalone `caliper serve` hub ([Network Streams](stream-links.md)). The hub relays multiple C++ and Python producers to multiple viewers and retains ended runs for inspection.

When you call `serve()` without a custom token, the session generates a random 16-byte hex token. Call `session.url()` for the browser link and `session.stream_url()` for the `/v3/stream` WebSocket link. When you call `connect()`, `session.wait_connected()` waits up to a timeout until the upstream handshake succeeds.

## Capability Negotiation

During the handshake, the session and each viewer exchange `HELLO` and `WELCOME` flags under [Caliper Net 3.2](../reference/wire-protocol-3-2.md).

The session advertises controls when `ServeOptions::control` or `ConnectOptions::control` is `true`, and it advertises `programs` when `programs` is `true` or enabled through `enable_programs(true)`. It advertises `interventions` only when enabled through `enable_interventions(true)`. Viewers that advertise `scene_pieces` receive packed 3.2 piece resources for scene geometry, while viewers without that flag receive cameras, transforms, class tables, and clears.

## Latest-Wins Snapshots and Data Views

Each network subscription tracks its own data view JSON, such as slices, dimension reductions, mosaic tiles, or extent budgets. Subscriptions that resolve to the same data view share one group. Thus the session computes each distinct snapshot once.

The sender keeps at most one queued snapshot per subscription group. When a newer snapshot arrives before the socket drains, the newer snapshot replaces the older one in place. Producer state updates for view lists, controls, selections, and program statuses also coalesce in place. As a result, a slow viewer never fills producer memory.

If no viewer subscribes to a view, no network snapshot encodes for that view. A late subscriber receives the current view list, the latest snapshot or getter result for each subscribed view, and any retained scene state.

## Series History Buffer

Scalar curves cannot drop samples without plot gaps. Every `series()` call appends float values to a retained ring buffer inside `NetSender` even before any viewer attaches.

The default capacity is `kSeriesNetworkRetain` (`1,048,576` floats), and `ServeOptions::series_retain` or `ConnectOptions::series_retain` can adjust it down to the protocol floor of `4,096`. Each series wire message carries an absolute start index and all unsent values after the previous delta. A late viewer receives the retained history first and then continues seamlessly with live deltas.

## Remote CUDA Streams

On Linux, CMake builds `libcaliper_cpp.so` for headless network sessions with `caliper::Session::serve()` and `caliper::Session::connect()`. Tensors wrapped through `<caliper/torch.hpp>` on CUDA synchronize when `libcaliper_cpp.so` copies them into host wire buffers for subscribed viewers. Because the sender binds only to `127.0.0.1`, a remote Linux machine with CUDA or NVIDIA GB10 streams through an SSH tunnel. Run `ssh -L <port>:127.0.0.1:<port> <user>@<host>` on your local machine to forward the remote loopback port.

```sh
ssh -L <port>:127.0.0.1:<port> <user>@<host>
```

After the tunnel opens, attach Caliper App on macOS with `caliper --url <http-url>` or open the same URL in Caliper Web. The remote `libcaliper_cpp.so` binary still binds only to loopback while SSH encrypts traffic between both machines. Headless Linux sessions support views, scenes, and run control, while `Caliper::Embed` targets macOS and Windows and `libcaliper_producer.dylib` targets macOS only.

## Security and Limits

The network sender binds exclusively to `127.0.0.1` and accepts loopback connections only. HTTP requests must supply a loopback `Host` header, and WebSocket upgrades must supply both a valid session token and an allowed loopback `Origin` header.

The shared HTTP listener uses the [nginx 1.28.0 defaults](https://github.com/nginx/nginx/blob/release-1.28.0/src/http/ngx_http_core_module.c).
It allows 60 seconds for the complete request head and 60 seconds between body reads or response writes.
An incomplete head or idle body receives HTTP 408.
The listener applies the head limit before it can identify a WebSocket upgrade.

The WebSocket client allows 10 seconds for TCP connect and HTTP upgrade together.
Close allows 10 seconds for the peer after queued local output and the close frame leave the socket queue.
These values match [websockets 15.0.1](https://websockets.readthedocs.io/en/15.0.1/reference/asyncio/client.html).
Queue age has no cutoff.
A blocked socket write uses the [nginx send timeout](https://nginx.org/en/docs/http/ngx_http_core_module.html#send_timeout) of 60 seconds, and each successful write resets that interval.

| Limit | Default Value |
|---|---|
| Bind Address | `127.0.0.1` (loopback only) |
| Max Concurrent Connections | `64` (`kDefaultMaxConnections`, via `ServeOptions::max_connections`) |
| Retained Series Capacity | `1,048,576` floats (`kSeriesNetworkRetain`, floor `4,096`) |
| Scene Resource Split Size | `8` MiB per `RESOURCE` part |
| Protocol Endpoint | `/v3/stream` (Caliper Net wire protocol 3.2) |

Traffic stays unencrypted because connections never leave loopback. Treat any printed URL or token as a local secret, especially when the session enables run control.
