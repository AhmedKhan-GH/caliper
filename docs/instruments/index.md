# Instruments

An instrument is anything that Caliper App opens. An instrument is written in C++ (`kind = "library"`) or as a blueprint (`kind = "blueprint"`), and it can connect to a live run. This section explains how to build, load, and debug an instrument and how the app draws and contains it.

## Implementation Forms

How an instrument is built is an implementation detail. An instrument written in C++ (`kind = "library"`, the default) is a shared library that Caliper App opens at runtime. Instrument ABI is the small C contract between the app and the library. It draws its pages with ImGui, ImPlot, and ImPlot3D and requests host resources through services. An instrument written as a blueprint (`kind = "blueprint"`) has no library. It contains a manifest and a blueprint file of sources, panels, controls, and a layout. The app draws a blueprint directly and never executes code from it, as [Builder](../builder/index.md) describes.

Every instrument ships a manifest that the app reads before it loads any code. The manifest declares the instrument identity, the Instrument ABI epoch of its build, and the services it needs. If the app cannot meet the manifest, it refuses the instrument and shows the reason on the landing screen. [Manifest](manifest.md) gives the full schema.

## Host Services

A library instrument does not reach into Caliper App. It asks for each service by id, such as `caliper.log.v1` for log lines or `caliper.jobs.v1` for background work. A service revision introduces a new id that adds calls and never changes older calls. Thus an instrument built against an older id continues to work. The [Service Catalog](services/service-catalog.md) lists every id that the app serves.

Caliper App draws tensors on the GPU and hides the graphics backend from the instrument. The instrument hands a tensor to the tensor bridge and receives a texture id. [Rendering](rendering.md) explains this path on each platform. [Graphics and Pieces](../development/graphics-and-pieces.md#build-time-shader-generation) describes how contributors change host shaders, generate MSL and SPIR-V, and test them.

```mermaid
flowchart LR
    manifest[Manifest] -->|declares needs| host[Host]
    lib[Instrument library] -->|descriptor| host
    host -->|service tables| lib
    lib -->|tensors| bridge[Tensor bridge]
    bridge -->|textures| renderer[Renderer]
    renderer -->|frames| window[Window]
```

## Examples and Workflow

Install Caliper App and Caliper SDK first, as [Installation](../introduction/installation.md) shows. A C++ instrument builds in its own folder against the installed `caliper-sdk` CMake package with `caliper_add_instrument()`. Then Caliper CLI validates the manifest and library against Caliper App with `caliper check`, and `caliper dev` opens the build folder directly.

Two worked examples show the full workflow:

- [Hello World](hello-world.md): The smallest torch-free instrument in C++, with one class, one macro, and an interactive plot.
- [MNIST Example](mnist-example.md): The canonical ML instrument in C++ with LibTorch, background training, GPU textures, and live views.

On macOS, Caliper App runs each library instrument in a separate `caliper-instrument-host` process, while `caliper shot`, Windows, and embed hosts load libraries in process. The child process runs with user privileges, thus Caliper App still treats every library instrument as trusted code. The instrument host guards every call into the library, and a fault quarantines that instrument while Caliper App stays responsive. [Trust Model](trust-model.md) describes the process boundary and fault rules. When an instrument fails, attach a debugger to `caliper-instrument-host` on macOS or to `caliper` on Windows ([Instrument Debugging](instrument-debugging.md)).
