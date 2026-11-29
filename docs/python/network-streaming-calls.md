---
kind: reference
figure: none
---

# Network Streaming Calls

The calls `caliper.serve()`, `caliper.connect()` and `caliper.widget()` stream the live views of a script to browsers, notebooks and a hub.

## Network Streaming

`caliper.serve()` serves the live views of the script over a WebSocket on the loopback interface. `caliper.widget()` shows one of them in a notebook cell. `caliper.connect()` streams the same views to a `caliper serve` hub instead, or as well. Data views let each viewer choose which part of a tensor travels. See [Data View Calls](data-view-calls.md).

[Network Streaming](network-streaming.md) explains the design, and the [Wire Protocol](../reference/wire-protocol.md) reference defines the messages. [Viewer Attachment](script-attachment.md) covers notebook widgets, and [Network Streams](stream-links.md) covers `serve()` and hub connections. `websockets` is a dependency of the `caliper` Python package, and widgets need the `caliper[notebook]` extra ([Installation](../introduction/installation.md)).

The sender of the server is native when `caliper._netio` is present ([Native Modules](native-modules.md)). It runs a C++ thread that encodes and sends frames without holding the GIL. Without `caliper._netio`, `serve()` uses a pure-Python sender and prints a one-time notice to standard error, while `connect()` raises `RuntimeError`. Setting `CALIPER_NETIO=0` selects the pure-Python sender. Build instructions for native extensions live in [Setup and Build](../development/setup-and-build.md).

The Browser View page and widget modules ship with the `caliper` Python package. The WebAssembly build of the Caliper views is optional and ships with release wheels ([Setup and Build](../development/setup-and-build.md)). Without it, every view draws with the TypeScript Canvas 2D renderer, and `serve()` prints a one-time notice to standard error. `CALIPER_WEB_DIR` points the package at another folder of browser assets.

[](){#caliper.serve}
### `serve`

::: caliper.serve
    options:
      show_root_heading: false
      show_root_toc_entry: false

::: caliper._net.NetServer
    options:
      members: [control, session, stats, on_event, remove_event_handler, events, close]

#### Server Addresses

| Address | Serves | Token |
|---|---|---|
| `http://127.0.0.1:<port>/?token=<token>` | The viewer page: every view of the stream in a grid | Not needed. The page reads it from its own link |
| `http://127.0.0.1:<port>/<file>` | The modules of the page, the WebAssembly views and the fonts, from the package | Not needed. The files hold no data |
| `ws://127.0.0.1:<port>/v3/stream?token=<token>` | The stream, as the [Wire Protocol](../reference/wire-protocol.md) reference defines it | Required |

Every request must name the server in its `Host` header, `127.0.0.1:<port>` or `localhost:<port>`. The stream also refuses a wrong token. It refuses an `Origin` header other than a loopback page (http or https on 127.0.0.1, localhost or [::1], any port, such as a JupyterLab page), `null` or a VS Code webview. The files carry `Access-Control-Allow-Origin` for such a page, so a notebook page can load the modules of the widget. The stream carries snapshots, series, subscriptions, data view requests and viewer events, and never host commands.

#### Server Limits

The server keeps the last 1,048,576 values of each series whether or not a viewer watches it. It sends them first to a viewer that subscribes late.

The server limits queued replies and control messages per connection to 65,536 messages and 0.1 percent of physical RAM, with a 16 MiB floor. `CALIPER_CONTROL_QUEUE_BYTES` overrides the byte bound. The server keeps one PONG waiting, for the latest PING. Only a viewer that keeps sending requests while it reads nothing reaches the limit. The server then closes its connection with code 1008, as the hub does with a send queue that overflows. The training loop is not affected.

Scene messages travel in the same queue, in order with the replies, but the server counts them apart. It hands a connection at most two of them at a time, each at most a frame of 64 MiB, so they are bounded by 128 MiB and never close a connection that the protocol allows. These are limits of the server in the `caliper` Python package, not rules of the protocol.

[](){#caliper.connect}
### `connect`

::: caliper.connect
    options:
      show_root_heading: false
      show_root_toc_entry: false

::: caliper._net_native.HubConnection
    options:
      members: [state, connected, session, stats, wait_connected, close]

[](){#caliper.widget}
### `widget`

::: caliper.widget
    options:
      show_root_heading: false
      show_root_toc_entry: false

::: caliper._widget.CaliperWidget
    options:
      members: [on_select]
