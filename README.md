<p align="center">
  <img src="https://ahmedkhan-gh.github.io/organization/assets/caliper-icon-minerals.svg" width="128" height="128" alt="Caliper App icon">
</p>

<h1 align="center">Caliper</h1>

<p align="center">
  Caliper is a native app for machine learning interpretability.<br>
  It shows a model in real time while the model runs, with views that it draws directly from GPU memory.
</p>

<p align="center">
  <a href="https://ahmedkhan-gh.github.io/caliper/"><b>Website</b></a> ·
  <a href="https://ahmedkhan-gh.github.io/caliper/docs/">Documentation</a> ·
  <a href="https://ahmedkhan-gh.github.io/caliper/examples/">Examples</a> ·
  <a href="docs/roadmap/milestones.md">Roadmap</a>
</p>

<p align="center">
  <img alt="License: Apache 2.0" src="https://img.shields.io/badge/License-Apache%202.0-3a3a3a?style=flat-square">
  <img alt="macOS 14 on Apple Silicon" src="https://img.shields.io/badge/macOS%2014-Apple%20Silicon-2f7bf5?style=flat-square&logo=apple">
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776ab?style=flat-square&logo=python&logoColor=white">
  <img alt="LibTorch 2.5.1" src="https://img.shields.io/badge/LibTorch-2.5.1-ee4c2c?style=flat-square&logo=pytorch">
</p>

<br>

<p align="center">
  <img src="docs/assets/readme/mnist-live-run.webp" width="100%" alt="Caliper App during a live training run of the MNIST demo script at step 400. The page shows eight live views: the layers of the model as a 3-D scene, the accuracy and loss curves, the learning rate, the conv1 filters, a histogram of the fc1 weights, the conv1 activations and a 3-D embedding of 512 test digits.">
  <br>
  <sub>Caliper App during a live training run of the MNIST demo script on Apple Silicon, captured from a build of <code>main</code>.</sub>
</p>

## Overview

Caliper connects to a PyTorch model while the model trains or generates. It shows the activations, weights, gradients and metrics of the model as live views, and the views change with every step. On Apple Silicon, the tensor data goes from the GPU memory of the model to the screen with no copy through host memory. To use Caliper with your own model, you add a few calls of Caliper Py to your training script. To see it on a known model, you open the built-in MNIST demo.

An instrument is anything that Caliper App opens. An instrument holds live views and controls, and it can connect to a live run. Caliper App ships the instruments of its MNIST demo. An agent can also build a new instrument while the model runs, from a description of what you want to see.

## Capabilities

Caliper has these capabilities on `main` today:

- **Live GPU Views:** Caliper draws tensors straight from GPU memory while the model runs. You see activations, weights and gradients as they change. See [Zero-Copy Tensors](docs/python/zero-copy-tensors.md).
- **Agent-Built Instruments:** An agent builds live views and controls on the model while it runs. You describe what you want to see, and the instrument appears beside the run. See [Agents](docs/agents/index.md).
- **GPU Programs:** Sandboxed GPU programs compute new views from live model tensors. Projections, filters and derived measures run on the GPU, next to the data. See [GPU Programs](docs/agents/gpu-programs.md).
- **Steering and Intervention:** You can clamp features, patch activations and trace attributions while the model runs. You change what the model computes, and you see the effect at once. See [Interpretation](docs/agents/interpretation.md).
- **Linked Views:** Controls and GPU views update together in the same frame. A selection or a scrub in one view moves every linked view with it. See [MNIST](docs/examples/mnist.md).

## Data Path

Caliper Py runs inside the training script, and Caliper App runs in its own process. The diagram shows the two routes that a tensor can take from the model to a view.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/data-path-dark.svg">
    <img src="docs/assets/readme/data-path-light.svg" width="100%" alt="Data path diagram. In the training script process, the PyTorch model gives its GPU tensors to Caliper Py through DLPack with no copy. On the local route, a snapshot makes one GPU copy into a shared-memory ring, and Caliper App reads the ring in place. On the network route, the network sender reduces each snapshot on the GPU and copies it to host memory. A WebSocket with the Caliper Net protocol carries it to the hub of caliper serve, and the hub sends it on /v3/stream to Caliper Web, which draws with WebAssembly views on WebGPU.">
  </picture>
</p>

Caliper Py takes each tensor from PyTorch through DLPack, with no copy. On the local route, a snapshot makes one copy on the GPU into a ring of shared-memory slots. Caliper App maps the same physical pages, and thus it reads each snapshot in place. No tensor byte goes through host memory on this route. [Live Sessions](docs/python/live-streaming.md) and [Zero-Copy Tensors](docs/python/zero-copy-tensors.md) give the details.

The network route serves Caliper Web. Caliper Py reduces each snapshot on the GPU, and then it copies the result to host memory. A WebSocket with the [Caliper Net](docs/reference/wire-protocol.md) wire protocol carries the snapshot to the hub that `caliper serve` runs. Caliper Web attaches to the hub on `/v3/stream` and draws the views with WebAssembly on WebGPU. The hub listens on `127.0.0.1` only, and thus the browser runs on the same Mac. [Hub Streams](docs/web/hub-streaming.md) and [System Architecture](docs/development/system-architecture.md) give the details.

## Platforms

Caliper runs on Apple Silicon Macs today, and Caliper Web runs in a browser with WebGPU. Support for NVIDIA GPUs is in development. AMD, Intel and more NVIDIA platforms are on the roadmap.

| Platform | Graphics and Compute | Status |
|---|---|---|
| Apple Silicon Mac, macOS 14 Sonoma or later | Metal | Supported |
| Web browser (Caliper Web) | WebGPU | Supported |
| NVIDIA DGX Spark, Linux on Arm | CUDA, unified memory | In development |
| NVIDIA RTX on Linux | CUDA | In development |
| NVIDIA RTX on Windows | CUDA | In development |

## Installation

Packaged releases run on Apple Silicon Macs with macOS 14 Sonoma or later. [Installation](docs/introduction/installation.md) covers every option.

### Install Script

Run this command in a terminal to install the latest release:

```sh
curl -fsSL https://github.com/AhmedKhan-GH/caliper/releases/latest/download/install.sh | sh
```

The script installs Caliper App and links the `caliper` command into `~/.local/bin`. It also makes a private Python 3.12 environment for Caliper Py. Run the script again to upgrade in place.

### Disk Image

Download `Caliper-macos-arm64.dmg` from the [latest release](https://github.com/AhmedKhan-GH/caliper/releases/latest). Open it and drag Caliper.app to Applications. On first open, Caliper App offers to set up the `caliper` command and its private Python environment.

Caliper is not signed yet. If macOS stops the first open, follow [First Open Without Signing](docs/introduction/installation.md#first-open-without-signing).

## Quickstart

Caliper Py streams tensors from your own script. This script trains a small network on MNIST, and it shows the first weight matrix and the loss of the network as live views:

```python
import torch
import torchvision
import caliper

data = torchvision.datasets.MNIST("data", train=True, download=True,
                                  transform=torchvision.transforms.ToTensor())
loader = torch.utils.data.DataLoader(data, batch_size=64, shuffle=True)
model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(784, 128),
                            torch.nn.ReLU(), torch.nn.Linear(128, 10)).to("mps")
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

session = caliper.session()
session.wait_attached(120)  # attach from Caliper App with F4

for epoch in range(10):
    for x, y in loader:
        x, y = x.to("mps"), y.to("mps")
        loss = torch.nn.functional.cross_entropy(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        caliper.show(model[1].weight, name="fc1.weight")
        caliper.series(loss.detach(), name="loss")

caliper.spin()
```

Save the script as `quickstart.py`. Then install PyTorch and torchvision into the private Python environment, and run the script with that environment:

```sh
caliper setup examples
"$(caliper setup --python)" quickstart.py
```

The script opens a live session and waits up to two minutes for a viewer. Open Caliper App, press `F4` (**Attach to process**) on the landing screen, select the session of the script, and press Enter. Training then starts, and the views update at each step. [Script Attachment](docs/python/script-attachment.md) gives the details, and [Network Streaming](docs/python/network-streaming.md) shows how to send the same views to Caliper Web.

## Examples

### MNIST

MNIST is the built-in demo of Caliper App. It trains the PyTorch MNIST network and shows the run live. To start it, open **MNIST** under **Projects** on Home, and then approve its run review card. Caliper App opens the demo workspace and its default instrument, and then starts the training script. When the `examples` Python feature is absent, Caliper App offers its installation.

The demo has these instruments on `main`:

- **Grand Tour:** This default instrument projects the 10-D softmax outputs of 512 test digits onto a 2-D plane across the optimizer steps.
- **Draw:** You sketch or erase a 28x28 digit, and linked views show the activations of each layer at frame rate.
- **Digit Occlusion:** It shows how a gray square on a digit changes the output of the network.
- **Spatial Invariance:** It measures how the predictions change when a digit shifts by one pixel on each axis.

The Beta will add rebuilt hallmark instruments to this demo: Class Separation, Stroke Evidence, Spatial Robustness and Morph. These instruments are not on `main` yet. [MNIST](docs/examples/mnist.md) describes the demo as it is on `main`.

### Stable Diffusion

Stable Diffusion is an external example in its own repository. Install it with this command, which also accepts the model license:

```sh
caliper demo install stable-diffusion --accept-license
```

The example opens **Model 3D**, which captures all 51 U-Net evaluations of a 50-step Stable Diffusion 1.5 run. Model 3D shows 18 layers of the U-Net as slabs, and each slab carries the channel count and the resolution of its layer. A scrub bar selects the evaluation, and the slabs show that evaluation. **Word Attribution** shows the DAAM map of each word of the prompt from the same capture.

<p align="center">
  <img src="docs/assets/examples/stable-diffusion.jpg" width="100%" alt="Model 3D in Caliper App with the Stable Diffusion 1.5 U-Net. The view shows 18 slabs and 12 skip links, and each slab is a map of the channel L2 norm of one layer. Below the view, the scrub bar is at evaluation 51 of 51, and the generated coral reef image is at the left.">
</p>

The [examples page](https://ahmedkhan-gh.github.io/caliper/examples/) lists all examples. It also shows Circuit Trace, an external example for Gemma 2 2B with attribution graphs and feature steering.

## Interfaces

Caliper has one interface for each way to use it. Each name links to its documentation.

| Interface | Purpose |
|---|---|
| [Caliper App](docs/introduction/installation.md) | The native desktop app for live model runs and instruments |
| [Caliper Web](docs/web/hub-streaming.md) | Caliper in the browser, with nothing installed |
| [Caliper Py](docs/python/index.md) | Stream from Python scripts and notebooks, and show live views in Jupyter |
| [Caliper C++](docs/cpp/index.md) | Stream from C++ programs and show Caliper's views in them. Its C interface also works from other languages. |
| [Caliper JS](docs/web/index.md) | Caliper's live views in your web page |
| [Caliper AI](docs/agents/widget-agent.md) | The agent in Caliper App's side chat that builds instruments |
| [Caliper MCP](docs/agents/mcp-server.md) | Lets external agents such as Claude Code and Codex drive Caliper App |
| [Caliper API](docs/agents/http-api.md) | Caliper App's local HTTP interface |
| [Caliper Net](docs/reference/wire-protocol.md) | The WebSocket protocol that carries live views, selections and run controls. A compute network over Caliper Net is planned. |
| [Caliper CLI](docs/reference/cli.md) | The `caliper` command-line commands |
| [Caliper SDK](docs/instruments/sdk-package.md) | Write instruments that run inside Caliper App |

## Offerings

Caliper Local is free and open source, and it runs on your own machine and GPU. All of this README describes Caliper Local. The other offerings will build on it: Caliper Cloud, Bench, Lab, Fab, Quant, Cyber, Hub and Node. They are planned and not yet available.

## Roadmap

The [roadmap](docs/roadmap/milestones.md) gives each milestone with its scope and status. Milestones M0 to M14 and M16 are done. They include agent-built instruments, GPU programs, steering and intervention, live linked views, Caliper C++, the packaged install and the Stable Diffusion demo.

The Beta is in progress. Its goal is a complete visualization app on one demo, the MNIST network. Caliper Web will become a second window on the session of Caliper App (M22 Browser Parity and M28 Browser Session Control). M29 will move UI piece scripts off the UI thread. As a result, a slow or runaway piece will not freeze the app. After the Beta, M23 Training Debugger will add checkpoints, rewind, and a fork from any recorded step.

## Source Build

A source build needs macOS 14 Sonoma or later on Apple Silicon, with Xcode Command Line Tools and the Metal compiler. It also needs Git, CMake 3.25 or later, Ninja, Python 3.12 or later and Rust. Run these commands from the repository root:

```sh
./init-submodules.sh
cmake --preset release
cmake --build --preset release
./cmake-build-release/caliper
```

Run `./init-submodules.sh` only once, on a fresh clone. The script deletes `third_party/` and the local build folders before it initializes the submodules. Caliper instruments use **LibTorch 2.5.1**. [Setup and Build](docs/development/setup-and-build.md) covers the presets, the build options, the LibTorch selection and the Caliper Py build. [Contributing](CONTRIBUTING.md) gives the rules for a pull request.

## License

Sternbild Organization, Inc. releases Caliper under the [Apache License 2.0](LICENSE). Copyright © 2026 Sternbild Organization, Inc. The `NOTICE` file holds the copyright line.

## Third-Party Licenses

Caliper uses the open-source libraries in this table. Each library in `third_party/` keeps its license text in its own folder. The font license texts are in the font folder of the Sternbild design token package, which CMake fetches. The JavaScript libraries of the roadmap page on the docs site keep their license texts in the `vendor/` folders under `theme/assets/` of the `sternbild-docs` package. The libraries that CMake fetches at configure time keep their license files in their source trees.

| Library | License | Copyright | Permits |
|---|---|---|---|
| [GLFW](https://github.com/glfw/glfw) | Zlib | 2002-2006 Marcus Geelnard, 2006-2019 Camilla Löwy | Use, modify, and distribute freely with no attribution required in binaries. |
| [GLM](https://github.com/g-truc/glm) | MIT | 2005 G-Truc Creation | Use, modify, and distribute freely provided the license notice is included. |
| [ImGui](https://github.com/ocornut/imgui) | MIT | 2014-2026 Omar Cornut | Use, modify, and distribute freely provided the license notice is included. |
| [ImPlot](https://github.com/epezent/implot) | MIT | 2020 Evan Pezent | Use, modify, and distribute freely provided the license notice is included. |
| [ImPlot3D](https://github.com/brenocq/implot3d) | MIT | 2024-2026 Breno Cunha Queiroz | Use, modify, and distribute freely provided the license notice is included. |
| [ImGuiColorTextEdit](https://github.com/BalazsJako/ImGuiColorTextEdit) | MIT | 2017 BalazsJako | Use, modify, and distribute freely provided the license notice is included. |
| [ImTerm](https://github.com/Organic-Code/ImTerm) | MIT | 2018 Lucas Lazare | Use, modify, and distribute freely provided the license notice is included. |
| [ImGuiFileDialog](https://github.com/aiekick/ImGuiFileDialog) | MIT | 2018-2025 Stephane Cuillerdier (Aiekick) | Use, modify, and distribute freely provided the license notice is included. |
| [DuckDB](https://github.com/duckdb/duckdb) | MIT | 2018-2026 Stichting DuckDB Foundation | Use, modify, and distribute freely provided the license notice is included. |
| [LibTorch](https://pytorch.org) | BSD 3-Clause | 2016 Facebook Inc. | Use, modify, and distribute freely provided the license notice is included and the project name is not used for endorsement. |
| [stb](https://github.com/nothings/stb) | MIT / public domain | Sean Barrett and contributors | Use, modify, and distribute freely. |
| [toml++](https://github.com/marzer/tomlplusplus) | MIT | Mark Gillard | Use, modify, and distribute freely provided the license notice is included. |
| [JSON for Modern C++](https://github.com/nlohmann/json) | MIT | 2013-2026 Niels Lohmann | Use, modify, and distribute freely provided the license notice is included. |
| [Luau](https://github.com/luau-lang/luau) | MIT | 2019-2026 Roblox Corporation; 1994-2019 Lua.org, PUC-Rio | Use, modify, and distribute freely provided the license notice is included. |
| [doctest](https://github.com/doctest/doctest) | MIT | Viktor Kirilov | Use, modify, and distribute freely provided the license notice is included. |
| [nanobind](https://github.com/wjakob/nanobind) | BSD 3-Clause | Wenzel Jakob | Use, modify, and distribute freely provided the license notice is included and the project name is not used for endorsement. |
| [zlib](https://github.com/madler/zlib) | Zlib | Jean-loup Gailly and Mark Adler | Use, modify, and distribute freely with no attribution required in binaries. |
| [curl](https://github.com/curl/curl) | curl license (MIT-style) | Daniel Stenberg and contributors | Use, modify, and distribute freely provided the license notice is included. |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | Apache 2.0 or MIT | The Khronos Group | Use, modify, and distribute freely provided the license notice is included. |
| [volk](https://github.com/zeux/volk) | MIT | Arseny Kapoulkine | Use, modify, and distribute freely provided the license notice is included. |
| [glslang](https://github.com/KhronosGroup/glslang) | BSD 3-Clause (with other permissive licenses for some files) | The Khronos Group and contributors | Use, modify, and distribute freely provided the license notices are included. |
| [Naga](https://github.com/gfx-rs/wgpu) | MIT or Apache 2.0 | 2025 The gfx-rs developers | Use, modify, and distribute freely provided the license notice is included. |
| [IBM Plex Sans Condensed](https://github.com/IBM/plex) | SIL OFL 1.1 | 2017 IBM Corp. | Use, embed, and redistribute freely; the font may not be sold on its own. |
| [Source Code Pro](https://github.com/adobe-fonts/source-code-pro) | SIL OFL 1.1 | 2010, 2012 Adobe Systems Incorporated | Use, embed, and redistribute freely; the font may not be sold on its own. |
| [elkjs](https://github.com/kieler/elkjs) | EPL 2.0 (dual-licensed EPL 2.0 or GPL 3.0 or later; used under EPL 2.0) | 2017-2021 Kiel University and others | Use, modify, and distribute provided the license text is included and changes to the files are published under the same license. |

Naga, the shader translator, runs only on developer machines and in the CI check of its output. It runs through the driver in `tools/shaders/naga-driver/`, which pins Naga 30.0.2. Cargo builds the driver with the license files of Naga from crates.io. The repository holds only the generated output, the MSL and SPIR-V under `src/host/gfx/shaders/generated/`. Thus a build of Caliper needs no shader tool.
