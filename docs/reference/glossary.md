# Glossary

These pages use each term below with one meaning.

## Terms

| Term | Meaning |
|---|---|
| Caliper Agent | The agent executable (`caliper-agent`) that powers inline widget sessions and runs as a custom agent in the side chat of Caliper App. See [Caliper Agent](../agents/widget-agent.md). |
| Caliper App | The native desktop application and executable `caliper`, which opens instruments and displays live model runs. See [Installation](../introduction/installation.md). |
| Caliper CLI | The command-line subcommands of the `caliper` executable, such as `list`, `check`, `new`, `install`, `dev`, `serve`, and `shot`. See [Caliper CLI](cli.md). |
| Caliper Embed | The host core as a shared library behind a small C interface. Another native program uses it to run the instrument canvas inside its own view. It owns the canvas, renderer, and one LibTorch of the process. The `caliper-embed` package installs it as `libcaliper_embed.dylib` or `caliper_embed.dll`. See [Caliper Embed](../web/embedding-api.md). |
| Caliper HTTP API | The local HTTP interface (`/v0/...`) to a running Caliper App instance. A program in any language uses it to list and launch instruments, stream data, and inspect views. See [Caliper HTTP API](../agents/http-api.md). |
| Caliper MCP | The Model Context Protocol server (`caliper-mcp`) that exposes Caliper App commands to external agents. See [Caliper MCP](../agents/mcp-server.md). |
| Caliper Python | The Python package `caliper`, which scripts import to publish GPU and CPU tensors to Caliper App, Caliper Viewer, or Caliper Web. See [Caliper Python Reference](../python/caliper-lib-api.md). |
| Caliper SDK | The C++ package (`caliper-sdk`) for library instruments. It holds Instrument ABI headers, service tables, interchange types, C++ sugar, adapters, pinned UI-stack sources, the fixture host, and `caliper_add_instrument()`. See [Caliper SDK Package](../instruments/sdk-package.md) and [Instrument ABI](../instruments/instrument-contract.md). |
| Caliper Viewer | The standalone live viewer window (`caliper-viewer`) that attaches to a live session and draws what a script streams. It runs separately from the script. See [Caliper Viewer](../python/viewer.md). |
| Caliper Web | The browser package (`web/`) that provides the custom elements `<caliper-view>`, `<caliper-controls>`, and `<caliper-replay>`, plus WebAssembly views over WebGPU and Canvas 2D. See [Caliper Web Elements](../web/browser-elements.md). |
| Caliper Wire Protocol | The streaming format (`version 3.2`, `/v3/stream`) that carries views, selections, and run controls between producers, hubs, and stream consumers. See [Caliper Wire Protocol](wire-protocol.md). |
| `CaliperTensor` | The interchange type that describes a block of memory with a dtype, a shape, strides, a device, and an optional stream. A torch or NumPy tensor converts to it without a copy. See [Tensor and Arrow Headers](../instruments/tensor-and-arrow-headers.md#tensor-header). |
| `CaliperTextureId` | An opaque 64-bit texture handle that the tensor bridge returns. It converts to an `ImTextureID` and is never a raw graphics handle. |
| Core | The host runtime code, as opposed to instruments. It holds the loader, service implementations, renderer, crash guard, and frame watchdog. It builds as `libcaliper` and the `caliper` executable. |
| Descriptor | The `CaliperInstrumentDescriptor` that an instrument library exports as `caliper_instrument_descriptor`. It holds the instrument identity, required services, and five lifecycle functions. The C++ sugar generates it. |
| Fixture host | A headless fake `CaliperHost`. It lets you test the logic of a library instrument and the C++ sugar without the UI. See [Testing](../development/testing.md). |
| Frame watchdog | The host timer on the frame call of each library instrument. If three consecutive frames take more than about 250 ms, the host raises a flag on the instrument page. The flag points long work to background jobs. The watchdog does not stop the instrument. |
| Host | The runtime inside Caliper App or an embedder that opens instruments. It owns the window, renderer, and frame loop, and it implements the services. See [Architecture](../introduction/architecture.md). |
| HostRenderer | The internal rendering interface of the host, with Metal, Vulkan, and WebGPU implementations behind it. Instruments never see it. See [Rendering](../instruments/rendering.md). |
| Instrument | Anything Caliper App opens, written in C++ (`kind = "library"`) or as a blueprint (`kind = "blueprint"`, `caliper_blueprint = 4`), and optionally connected to a live run. See [Instruments](../instruments/index.md) and [Manifest](../instruments/manifest.md). |
| Instrument ABI | The frozen C contract (`sdk/include/caliper/abi.h`) inside Caliper SDK that connects library instruments to the host across compiler boundaries. See [Instrument ABI](../instruments/instrument-contract.md). |
| Instrument ABI epoch | The integer version of Instrument ABI, which combines `abi.h` with the UI-stack pin. It is 4. The host refuses a library instrument with a different epoch before it loads any instrument code. |
| Live session | A Python process that streams tensors to Caliper App or Caliper Viewer through shared memory. The training script continues at full speed while the viewer displays its data. See [Live Streaming](../python/live-streaming.md). |
| Manifest | The `<stem>.caliper.toml` file of an instrument. It states the instrument identity, kind (`library` or `blueprint`), oldest supported host, and for library instruments the Instrument ABI epoch and required services. The host checks it before it opens the instrument. See [Manifest](../instruments/manifest.md). |
| Quarantine | The state of a library instrument after a fault in one of its calls. The host does not call a quarantined instrument again, and it keeps the library loaded. See [Trust Model](../instruments/trust-model.md). |
| Revision | An additive version of a service, published as a new id with a suffix such as `.v1_1`. Its table starts as a copy of the previous table and adds entries. The older ids continue to work. See [Compatibility and Epochs](../development/compatibility-and-epochs.md). |
| Service | A named, immutable C function table that the host vends through `get_service("caliper.x.vN")`. The [Service Catalog](../instruments/services/service-catalog.md) lists all services. |
| Sugar | The header-only C++ layer in `caliper.hpp` over Instrument ABI. It turns a class and the `CALIPER_INSTRUMENT` macro into the descriptor, and it catches exceptions at the contract edge. It is optional. See [C++ Sugar](../instruments/cpp-sugar.md). |
| Tensor bridge | The service `caliper.tensor_bridge`. It turns a `CaliperTensor` into a texture that the instrument shows in the current frame, on the GPU where the backend allows it. See [`caliper.tensor_bridge.v1`](../instruments/services/caliper-tensor-bridge-v1.md). |
| UI stack | The pinned ImGui, ImPlot, ImPlot3D, and ImGuiFileDialog sources. The host and every library instrument build against them. The exact versions are part of the Instrument ABI epoch because library instruments write raw ImGui. |
