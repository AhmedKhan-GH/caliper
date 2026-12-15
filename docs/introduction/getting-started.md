---
kind: procedure
---

# Getting Started

This guide walks a developer from a fresh install through a live Python run, a first custom instrument, and the full documentation map. Caliper renders live model tensors directly from GPU memory into Caliper App on the desktop and Caliper Web in a browser. A Python or C++ training script calls lightweight view functions while the training loop stays at full speed.

## Installation

Packaged releases target Apple Silicon Macs with macOS 14 Sonoma or later. Developers and CI jobs install the latest release with one terminal command:

```sh
curl -fsSL https://github.com/AhmedKhan-GH/caliper/releases/latest/download/install.sh | sh
```

You can also install Caliper App from the disk image `Caliper-macos-arm64.dmg` on the GitHub Releases page. Open the disk image, drag `Caliper.app` to `Applications`, and launch the app once. On first launch, Caliper App offers First-Launch Setup to link the `caliper` command and create its managed Python 3.12 environment. Both installation paths share the same files and layout.

The base install stays small and adds optional Python stacks on demand through `caliper setup`. Run `caliper setup examples` to install PyTorch and `torchvision` for the shipped demos. Run `caliper setup torch` when you need PyTorch alone. Run `caliper setup --list` to list installed stacks, and run `caliper setup --python` to print the interpreter path.

```sh
caliper setup examples
caliper setup --python
```

Linux `aarch64` users install headless wheels with CUDA support (`caliper._netio`), while Windows users and contributors build from source with CMake and Rust. See [Installation](installation.md) for Linux wheel steps, C++ source builds, external demos, Gatekeeper notes, and removal commands.

## First Live Run

A PyTorch script publishes live views with `caliper.show()` for tensor heatmaps and `caliper.series()` for scalar curves. Save the short script below as `first_run.py`. It selects Apple Silicon MPS, CUDA, or CPU automatically and updates two views on every step.

```python
import time
import torch
import caliper

device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
weights = torch.randn(32, 32, device=device)

for step in range(200):
    weights = 0.98 * weights + 0.05 * torch.randn_like(weights)
    loss = weights.pow(2).mean()
    caliper.show(weights, name="weights")
    caliper.series(loss.detach(), name="loss")
    time.sleep(0.05)

caliper.spin(3.0)
```

Run the script with the managed Python interpreter to import the bundled Caliper Py package:

```sh
"$(caliper setup --python)" first_run.py
```

On Apple Silicon macOS, the first view call opens a local shared-memory session automatically. Open Caliper App, press `F4` (or select **Sessions**), highlight `first_run.py`, and press Enter to attach. Caliper App opens a live page and draws both views without a stall in the script. Press `⌘D` to detach while the script runs, and see [Caliper Viewer Attachment](../python/script-attachment.md) for `caliper-viewer` and notebook widgets.

To watch the same script in Caliper Web, call `caliper.serve()` before the training loop. That call starts a loopback server on `127.0.0.1` and prints a link with a random session token. Open the link in a browser for Caliper Web, or attach to the stream row under `F4` in Caliper App. On a remote Linux host with CUDA, forward that loopback port over SSH (`ssh -L`) to view the stream locally. See [Network Streaming](../python/network-streaming.md) for wire details and port-forward steps.

## First Instrument

An instrument is any page that Caliper App opens, and it takes one of two forms. A blueprint instrument (`kind = "blueprint"`) stores sources, panels, controls, and layout in a `blueprint.toml` file. It pairs declarative panels with sandboxed WGSL pieces and optional Luau UI pieces (`ui.luau`). Caliper App validates every blueprint and piece before launch and draws them inside the app process. Open a demo, right-click its tab, choose **Open as Copy**, and press `⌘B` to edit a copy. See [Saved Instruments](../builder/saved-instruments.md) to save, rename, and recover blueprint edits.

A C++ library instrument (`kind = "library"`) builds as a shared library against `caliper-sdk` and draws UI with ImGui and ImPlot. On macOS, Caliper App runs each library instrument in a separate `caliper-instrument-host` child process. That process boundary isolates native crashes, thus Caliper App quarantines the faulted instrument and stays responsive. Unlike a blueprint instrument, a library instrument compiles C++ code and links against the pinned UI stack in Caliper SDK.

Use `caliper new` to create a starter C++ instrument from the `examples/hello_world/` template. You can also inspect `examples/hello_world/` directly in a source checkout.

```sh
caliper new my-viewer
caliper build my_viewer
caliper check my_viewer/build/instruments
caliper dev my_viewer/build/instruments
```

`caliper new` writes a manifest, C++ source, `CMakeLists.txt`, and a fixture-host unit test into `my_viewer/`. `caliper build` compiles the shared library against Caliper SDK and runs `caliper check` on the build output. You can also run `caliper check` alone to validate a library folder or a blueprint folder without a window. `caliper dev` starts Caliper App with that build folder searched first, thus the new instrument appears under **Instruments**. See [Hello World](../instruments/hello-world.md) for the full C++ walkthrough and [Instrument Commands](../reference/instrument-commands.md) for all command options.

## Documentation Map

The documentation organizes guides by role: language SDKs, worked examples, custom instruments, visual builder tools, agent interfaces, reference manuals, and contributor internals. Start with [First Look](first-look.md) to play a recorded MNIST epoch in a browser. Read [Architecture](architecture.md) for layer boundaries and the frame loop. Choose a language guide to stream tensors from Python, C++, or JavaScript. Then use the instrument, builder, agent, reference, and development sections to extend Caliper or contribute code.

| Section | Focus |
|---|---|
| [First Look](first-look.md) | Interactive WebGPU replay of the first MNIST training epoch |
| [Architecture](architecture.md) | Layer boundaries, Instrument ABI, frame loop, and Caliper C++ view part |
| [Caliper Py](../python/index.md) | Python view calls, live sessions, run control, interpretability, and notebooks |
| [Caliper C++](../cpp/index.md) | C++17 streaming, model watch hooks, embedded views, and C API |
| [Caliper JS](../web/index.md) | Browser elements, static replays, `caliper serve` hubs, and WebGPU renderers |
| [Examples](../examples/index.md) | End-to-end workflows for MNIST, Stable Diffusion, and interpretability demos |
| [Instruments](../instruments/index.md) | C++ instrument lifecycle, manifests, host services, rendering, and trust model |
| [Builder](../builder/index.md) | Visual workspace, blueprint pane, time cursor, and saved instruments |
| [Agents](../agents/index.md) | Side chat, Caliper AI, Caliper MCP, HTTP API, GPU programs, and pieces |
| [Reference](../reference/index.md) | CLI commands, wire protocols, environment variables, piece format, and limits |
| [Development](../development/index.md) | Source builds, CMake presets, sanitizers, CI workflows, and module map |
| [Roadmap](../roadmap/index.md) | Current milestones, completed tracks, and planned candidate work |
