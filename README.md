<p align="center">
  <img src="https://ahmedkhan-gh.github.io/organization/assets/caliper-icon-minerals.svg" width="128" height="128" alt="Caliper App icon">
</p>

<h1 align="center">Caliper</h1>

<p align="center">
  Caliper is a native app for machine learning interpretability.<br>
  It shows live tensor views and metric plots while the model runs.
</p>

<p align="center">
  <a href="https://sternbild-org.github.io/caliper/"><b>Website</b></a> ·
  <a href="https://sternbild-org.github.io/caliper/docs/">Documentation</a> ·
  <a href="https://sternbild-org.github.io/caliper/examples/">Examples</a> ·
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
  <img src="docs/assets/readme/mnist-live-run.webp" width="100%" alt="Eight live views in Caliper App at step 400 of an MNIST run. The top row shows the model in 3-D, accuracy, and loss. The other rows show the learning rate, conv1 filters, fc1 weight histogram, conv1 activations, and a 3-D embedding of 512 test digits.">
  <br>
  <sub>Caliper App during a live training run of the MNIST demo script on Apple Silicon, captured from a build of <code>main</code>.</sub>
</p>

## Overview

Caliper connects to a PyTorch model while the model trains or generates. Its views show activations, weights, gradients, and metrics when Caliper Py publishes new snapshots. On Apple Silicon, Caliper App can draw MPS tensor views without a CPU copy. Add Caliper Py calls to your script to use Caliper with your own model.

An instrument is a set of views and controls that Caliper App can open and connect to a live run. A build of current `main` includes the [MNIST demo and its instruments](#mnist). An agent can also build an instrument from a description while the model runs.

New developers can start at [Getting Started](docs/introduction/getting-started.md) for installation, a first live run, a first instrument, and the documentation map.

## Capabilities

- **Live GPU Views** can draw activations, weights, and gradients from GPU memory while the model runs. See [Zero-Copy Tensors](docs/python/zero-copy-tensors.md).
- **Agent-Built Instruments:** An agent builds live views and controls on the model while it runs. You describe what you want to see, and the instrument appears beside the run. See [Agents](docs/agents/index.md).
- **GPU Programs:** Sandboxed GPU programs compute new views from live model tensors. Projections, filters and derived measures run on the GPU, next to the data. See [GPU Programs](docs/agents/gpu-programs.md).
- **Steering and Intervention** lets you clamp features, patch activations, and trace attributions while the model runs. The script applies interventions at step boundaries. See [Interpretation](docs/agents/interpretation.md).
- **Linked Views** update together when you select a digit or change the step in Class Separation. See [Interactive Views](docs/examples/mnist.md#interactive-views).

The side chat governs agent edits with four approval modes: **Ask**, **Accept edits**, **Read only**, and **Allow all**. Caliper App stores those modes and per-command rules in `agent-permissions.json` inside the app-data folder and reloads edits from disk automatically. When an external edit changes that file, the side chat shows a `PERMISSIONS` change notice with **Dismiss**, **End**, and **Revoke**. See [Side Chat](docs/agents/side-chat.md#modes) for mode rules and file format.

## Data Path

Caliper Py runs inside the training script, and Caliper App runs in its own process. The diagram shows the local path for a three-slot GPU view and the network path through the hub to Caliper Web.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/data-path-dark.svg">
    <img src="docs/assets/readme/data-path-light.svg" width="100%" alt="The script passes a PyTorch MPS matrix directly to caliper.show. On the local route, torch.from_dlpack exposes a slot in a three-slot shared-memory ring to PyTorch without a copy. PyTorch copies the matrix into the slot on the GPU. Caliper App reads the slot in place. On the network route, the script first calls caliper.connect() to connect to the loopback hub. The sender copies the snapshot to host memory. It can first reduce the data on the GPU. The caliper serve hub relays it to Caliper Web over the /v3/stream WebSocket. Caliper Web draws the view with WebGPU or Canvas 2D.">
  </picture>
</p>

On Apple Silicon, the script passes the PyTorch matrix directly to `caliper.show`. Caliper Py exposes a shared-memory slot to PyTorch with `torch.from_dlpack`. PyTorch copies the matrix into that slot on the GPU. Caliper App draws the view from the slot without a CPU copy. Most views use three slots, and a series uses one. Caliper App copies series values and histogram bins to CPU memory for plots. See [Live Sessions](docs/python/live-streaming.md) and [Zero-Copy Tensors](docs/python/zero-copy-tensors.md).

For the network route, start `caliper serve --assets` with the path to the installed `caliper/_web` directory. Open the viewer URL that the hub prints. Call `caliper.connect()` in the training script before you publish views. Caliper Py reduces the matrix on the GPU when the data view requires it. A full `float32` matrix within the view budget can pass through unchanged. Caliper Py copies the snapshot to host memory.

The hub relays the snapshot over WebSocket with the Caliper Net protocol. Caliper Web connects to `/v3/stream` and uses WebGPU or Canvas 2D to draw views. The hub and `caliper.serve()` listen only on `127.0.0.1`, thus local browsers connect directly while remote hosts use `ssh -L`. A local SSH forward (`ssh -L`) connects a remote Linux or NVIDIA GB10 host with CUDA to Caliper App or Caliper Web. See [Caliper Net](docs/reference/wire-protocol.md), [Hub Streams](docs/web/hub-streaming.md), and [System Architecture](docs/development/system-architecture.md).

## Platforms

Caliper App runs on Apple Silicon Macs, and Caliper Web runs in a browser. Linux `aarch64` supports headless CUDA streaming through `caliper._netio` and `libcaliper_cpp.so`, verified on NVIDIA GB10. On integrated Linux GPUs, context-free `libcuda.so.1` probes enforce shared-pool memory budgets after cgroup limits, while desktop views on Linux stay in preparation. The [platform registry](registry/offerings.toml) tracks Windows with NVIDIA CUDA and native desktop parity.

| Platform | Graphics and Compute | Status |
|---|---|---|
| Apple Silicon Mac, macOS 14 Sonoma or later | Metal | Supported |
| Web browser (Caliper Web) | WebGPU and Canvas 2D | Supported |
| Windows with an NVIDIA GPU | Vulkan and CUDA | In preparation |
| Linux on arm64 | CUDA (headless Python and C++ streams) | Supported (headless) |

## Installation

Packaged releases run on Apple Silicon Macs with macOS 14 Sonoma or later. [Installation](docs/introduction/installation.md) covers every option.

### Install Script

Run this command in a terminal to install the latest release.

```sh
curl -fsSL https://github.com/sternbild-org/caliper/releases/latest/download/install.sh | sh
```

The script installs Caliper App and creates a private Python 3.12 environment for Caliper Py. It links the `caliper` command in `~/.local/bin` and adds that directory to `PATH` in `~/.zprofile`. Open Caliper App after the script finishes. If `caliper` is unavailable in the current shell, open a new zsh login shell or run `~/.local/bin/caliper`. Run the script again to upgrade in place.

### Disk Image

Download `Caliper-macos-arm64.dmg` from the [latest release](https://github.com/sternbild-org/caliper/releases/latest). Open the disk image and drag `Caliper.app` to Applications. Open Caliper App. For a fresh install, use **Install** for **caliper Command** and **Set Up** for **Private Python Environment** in **First-Launch Setup**. If you skip a step, complete it later in **Settings** (`⌘,`).

`Caliper.app` and `Caliper-macos-arm64.dmg` carry ad-hoc code signatures. If macOS blocks the first open after a browser download, follow [First Open Without Signing](docs/introduction/installation.md#first-open-without-signing).

## Quickstart

This script uses Caliper Py to show the first weight matrix and the loss of a small MNIST model as it trains. The app labels match a build of current `main`.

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
session.wait_attached(120)  # Wait for Caliper App to attach.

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

Save the script as `quickstart.py`. If `caliper` is unavailable in this shell, run `export PATH="$HOME/.local/bin:$PATH"` first. The first command below installs PyTorch and torchvision in the private Python environment. The second runs the script in that environment.

```sh
caliper setup examples
"$(caliper setup --python)" quickstart.py
```

Open Caliper App and go to Home. Press `F4`, select `quickstart.py` from the list, and press Enter to attach.

The script allows two minutes to attach, the same wait as the [MNIST script in app mode](python/caliper/examples/mnist.py#L452). Training starts when you attach or when the wait ends. On Linux with CUDA or on a CPU-only machine, replace `"mps"` with `"cuda"` or `"cpu"` and call `caliper.serve()`. The views update when Caliper Py publishes new snapshots. See [Script Attachment](docs/python/script-attachment.md) and [Network Streaming](docs/python/network-streaming.md).

## Examples

Use Caliper App and Caliper CLI from a build of current `main` for these demos.

### MNIST

On Home, select **Demos**, then select **MNIST**. With the private Python environment, select **Install Examples** if it appears and wait for setup to finish. Select **Launch** in the Inspector. Caliper App opens Class Separation in the demo workspace and starts the unchanged bundled script. If the app reopens the demo at startup, select **Launch** on Home to start a run. After the run finishes, select **Run Again** in the instrument header to start a new run.

For a source build, use a Python environment with Caliper Py from current `main` and the `caliper[examples]` dependencies. Set `CALIPER_RUN_PYTHON` to that interpreter when you start Caliper App from the repository root. See [Caliper Py Extensions and Caliper Viewer](docs/development/setup-and-build.md#caliper-py-extensions-and-caliper-viewer).

```sh
CALIPER_RUN_PYTHON=/path/to/venv/bin/python ./cmake-build-release/caliper
```

The demo includes five instruments. Class Separation, Stroke Evidence, Spatial Robustness, Decision Boundary, and Digit Occlusion share the run. See the [MNIST instrument guide](docs/examples/mnist.md#class-separation).

#### Class Separation

Class Separation projects 512 test digits onto a 2-D orthonormal plane. The Grand Tour projection uses each digit's 10 softmax probabilities or centered logits. Drag a class axis to rotate the projection and inspect how the classes separate.

Select a digit to see its 28 by 28 pixel image and class scores. Select **Trail** to see the path of the digit across steps. Select a cell in the confusion matrix to inspect digits with those true and predicted classes. Scalar charts backfill recorded series history from step 0 and append new values as steps advance. Use the step control to inspect retained steps alongside the batch accuracy and loss curves.

<p align="center">
  <img src="docs/assets/readme/class-separation.webp" width="100%" alt="Class Separation at step 400 after a class-axis drag. The inspector shows test digit 259, a 6 that the model predicts as 0.">
</p>

#### Stroke Evidence

Draw, erase, or stamp a digit on the 28 by 28 pixel pad. One model request supplies the prediction, layer activations, and evidence map at the same model step. The map shows the probability of the selected class at each position of a gray square. The last complete result stays visible while the next result is pending.

Move the cursor to see a retained result. Each evaluation source uses `history = 64`. Live evaluation requires `eval_full_occlude` support from the model and the connection. If support is absent, Caliper App keeps the ink and shows “This model cannot show live stroke evidence. Your drawing is still here.”

<p align="center">
  <img src="docs/assets/readme/stroke-evidence.webp" width="100%" alt="Stroke Evidence at step 400. With the brush still on a partial 7, the model predicts 7 with 95.2 percent probability. The other panels show the layer activations and evidence map.">
</p>

#### Spatial Robustness

Spatial Robustness measures how shifts and rotations affect predictions on test digits. Select one of 13 vertical shifts to see cross-entropy loss across 13 horizontal shifts and 31 rotations. Shifts range from −3 to +3 pixels in half-pixel steps. Rotations range from −30 to +30 degrees in 2-degree steps. The score panel shows one-pixel shift consistency and top-1 change. The chart shows natural, random, and worst-of-10 accuracy across steps.

When the run pauses or finishes, the instrument evaluates 512 test digits on the 775-point grid of Engstrom and others. The grid uses five shifts on each axis and 31 rotations. A digit counts as correct only if the model predicts its class at every grid point. The chart marks the completed result at its model step.

<p align="center">
  <img src="docs/assets/readme/spatial-robustness.webp" width="100%" alt="Spatial Robustness at step 400. The rotation handle turns a shifted 7 by 22 degrees. The model still predicts 7. The loss landscape shows the tested transforms. The accuracy curves show results across training steps.">
</p>

#### Decision Boundary

Decision Boundary shows how the model prediction changes when you blend two digits from an 80-digit probe bank. Select a start digit, a target digit, and a blend mode (**Linear**, **Aligned**, or **Sharp**). The instrument uses the live model to estimate where the predicted class changes. The stage shows the inputs, the blend, the difference between the inputs, and the image at the class change. Below them are nine blend samples and the class probability curves.

<p align="center">
  <img src="docs/assets/readme/decision-boundary.webp" width="100%" alt="Decision Boundary at step 400. The slider blends a 4 into a 9. The two probability curves cross near 0.5385. At the selected blend of 0.5487, the model predicts 9.">
</p>

#### Digit Occlusion

Digit Occlusion scans a gray cover across a test digit to show which regions affect the prediction. The cover uses the MNIST training mean (`0.1307`). Select the 3-, 5-, or 6-pixel preset, or set the width and height from 1 to 27 pixels. Drag the cover to move it, or drag its corner to change its size. Pause the run or wait for it to finish to see a complete map at one model step. **True-Class P** shows the probability of the true class at each position. **Top Class** uses a separate color for each predicted class.

<p align="center">
  <img src="docs/assets/readme/digit-occlusion.webp" width="100%" alt="Digit Occlusion at step 400. A 12 by 6 pixel cover lies over a 3. The Top Class map shows predictions of 3 and 5.">
</p>

### Stable Diffusion

The installer in **Settings** needs the private Python environment and `uv`. After you set those up, open **Demos** in **Settings**. Select **Install** beside **Stable Diffusion**, review the model license, and select **Accept & Install**.

For a source build, put `uv` on `PATH`. From the repository root, run this command to accept the license and install the demo in `<app_data>/demos/stable-diffusion/`.

```sh
./cmake-build-release/caliper demo install stable-diffusion --accept-license
```

On Home, select **Demos**, then select **Stable Diffusion**. If **Update** appears, select it when you use the private Python environment. If a source build needs the update, run `./cmake-build-release/caliper demo update stable-diffusion --accept-license` from the repository root.

Select **Launch** to open **Model 3D** in the demo workspace. Caliper App starts only the shipped MNIST demo, thus it opens the workspace and shows the script path. Start the capture from the demo repository folder with its virtual environment:

```sh
. "$HOME/Library/Application Support/Caliper/demos/stable-diffusion/env.sh"
cd "$HOME/Library/Application Support/Caliper/demos/stable-diffusion/repo"
python scripts/capture.py --live --with-daam --no-export
```

Attach to the live stream in **Sessions** (`F4`) without a demo relaunch. Open **Word Attribution** from **Instruments** during or after capture, because both instruments share one workspace capture.

The 50-step Stable Diffusion 1.5 capture includes 51 U-Net evaluations. Model 3D shows 18 slabs for the input and U-Net activations, with a clean-image `x0` preview. Each slab shows its channel count and resolution. Use the scrub bar to select an evaluation. Word Attribution shows DAAM maps for the prompt words from the same capture.

For a PNG capture, use the [pinned screenshot launcher](https://github.com/AhmedKhan-GH/caliper-stable-diffusion/blob/5d9c1b976618e7c845c1b0a914e14e62df01f8c1/README.md#live-inference-stream) with the current `main` executable as `--caliper-bin`.

<p align="center">
  <img src="docs/assets/examples/stable-diffusion.jpg" width="100%" alt="Model 3D in Caliper App with the Stable Diffusion 1.5 U-Net. The view shows channel L2 norms on 18 slabs and shows 12 skip links. The scrub bar is at evaluation 51 of 51. The coral reef preview is at the lower left.">
</p>

### Circuit Trace

Circuit Trace shows attribution graphs and feature steering for Gemma 2 2B. Home shows its installation status under **Demos**. Use the CLI in the pinned Circuit Trace repository to start the view. See the [examples page](https://sternbild-org.github.io/caliper/examples/).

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

The Beta is in progress. The start screen in current `main` has sections for projects, demos, instruments, and sessions. The Beta covers Class Separation, Stroke Evidence, and Spatial Robustness, with staged loading, a clean install, and documentation. M22 and M28 cover Caliper Web as a second window on the app session. M29 will move UI piece scripts off the app's UI thread and add controls to stop and restart a piece. After the Beta, M23 Training Debugger will add checkpoint policies, rewind, and forks from recorded steps.

## Source Build

To build on Apple Silicon, use macOS 14 Sonoma or later. Install Xcode, its command-line tools, and the Metal compiler. Install Git, CMake 3.25 or later, Ninja, Python 3, and Rust. Use a fresh clone for the first command because it deletes `third_party/`, `cmake-build-debug/`, `cmake-build-release/`, and `build/`. Run the commands from the repository root.

```sh
./init-submodules.sh
cmake --preset release
cmake --build --preset release
./cmake-build-release/caliper
```

Some Caliper instruments use **LibTorch 2.5.1**. The `release` preset resolves this library for C++ instruments and tests that use it. For Windows builds, build options, or a Caliper Py build with Python 3.12 or later, see [Setup and Build](docs/development/setup-and-build.md). See [Contributing](CONTRIBUTING.md) for pull request instructions.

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

The shader generator (`naga-driver`) and the runtime WGSL compiler (`caliper-wgsl`) both use Naga 30.0.2. Cargo fetches the Naga license files from crates.io. The shader generator produces the MSL and SPIR-V files that ship with the source. The `release` preset builds the runtime compiler with Cargo. To build without Rust, set `-DCALIPER_WGSL_FROM_SOURCE=OFF`. To include the runtime compiler, set `CALIPER_WGSL_LIBRARY` to the full path of a prebuilt static library. See [CMake Presets and Options](docs/development/setup-and-build.md#cmake-presets-and-options).
