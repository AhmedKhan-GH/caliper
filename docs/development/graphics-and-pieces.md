# Graphics and Pieces Architecture

Caliper separates native and Caliper JS graphics into four internal layers that external C++ instruments never call. The graphics layer (`caliper_gfx`) wraps platform graphics backends behind a WebGPU-shaped interface. Build-time shader tools and a runtime WGSL sandbox translate shaders through Naga into Metal Shading Language (MSL) and SPIR-V. Above them, the scene core, `ScenePieces`, and `DrawRuntime` execute declarative graphics pieces from the built-in library and user specifications. External instrument authors read [Rendering](../instruments/rendering.md) for `HostRenderer` and `caliper.tensor_bridge.v1` rules. Piece authors read [Pieces](../agents/pieces.md) and [Piece Format](../reference/piece-format.md).

```mermaid
flowchart LR
    wgsl["WGSL Sources and Piece Manifests"] --> naga["Naga Translator and Sandbox"]
    naga --> runtime["DrawRuntime and ScenePieces"]
    scene["SceneTree and Cameras"] --> runtime
    runtime --> gfx["caliper_gfx Backend"]
    gfx --> metal["Metal Backend"]
    gfx --> webgpu["WebGPU Backend"]
    gfx --> rec["Recording Backend"]
    gfx --> vulkan["Linux Vulkan Compute"]
```

[](){#backends}
## Graphics Layer

The graphics layer in `src/host/gfx/` defines the internal C++17 namespace `caliper_gfx` (`src/host/gfx/gfx.h`). Its resource model and default limits match WebGPU, and none of its types cross Instrument ABI. Caliper JS draws every resource through this layer. Native scene and points views draw through it on Metal.

Every public method on `caliper_gfx::Backend` validates inputs once inside `src/host/gfx/core.cpp` before it invokes a protected backend hook. Typed 64-bit handles (`Buffer`, `Texture`, `Sampler`, `Program`, `Pipeline`, `BindGroup`, `Readback`) pack a 24-bit slot index, a 36-bit generation, and a 4-bit kind. When a caller releases a handle, the core retires that handle immediately. The backend destroys the GPU object only after the last submit (`Serial`) completes. If a slot wraps its generation counter, the core retires that slot permanently so an old identifier never matches a new resource.

Callers record render work into a plain-data `DrawList` and pack ordered passes into a `Frame`. A `Frame` holds producer waits (`WaitPass`), compute dispatches (`DispatchPass`), buffer-to-texture copies (`CopyPass`), and render passes (`RenderPass`). Each `DrawRecord` names one cached pipeline, up to four bind groups (`kMaxBindGroups`), and up to four dynamic offsets (`kMaxDynamicOffsets`). It also binds up to eight vertex buffers (`kMaxVertexBuffers`) and an optional 32-bit index buffer. A vertex layout reads per vertex, per instance, or as a constant stream when its stride equals zero.

Uniform data passes through the pseudo-buffer `kArena`. `DrawList::uniform()` and `Frame::uniform()` copy parameter blocks up to 64 KiB into 256-byte-aligned CPU slices and return dynamic offsets. At submit time, the backend uploads each arena once and rebases every dynamic offset so bind groups stay stable across frames. A `RenderTarget` binds an `RGBA8Unorm` or `BGRA8Unorm` color texture, an optional `RG32Uint` pick ID texture, and an optional `Depth32Float` depth texture. Render pipelines choose `Opaque`, `Alpha`, or `Additive` blending and configure less-or-equal depth tests and depth writes.

Whole-frame validation runs before command encode. If a frame contains one invalid draw or binds its own render target, `submit()` returns serial `0` and leaves targets intact. The core then stores the refusal reason in `last_error()`. Callers check completion asynchronously through `completed()`, `submit_gpu_ms()`, and `poll()`, while `wait()` blocks only when `Caps` sets `kCapBlockingWait`. `read_texture()` and `take_readback()` read tightly packed `RGBA8`, `RG32Uint`, or `Depth32Float` regions asynchronously.

External memory enters the layer through `import_buffer()` and `import_texture()` with explicit `transient` and `read_only` flags. Each import returns an `ImportResult` with its transfer `Route` (`InPlace`, `CopiedOnGpu`, `CopiedFromHost`, or `Refused`) and byte count. When `Caps` sets `kCapPersistentMap`, `mapped()` returns a read-only CPU pointer for host-visible buffers or CPU-readable imports. `take_stats()` resets and reports submit counts, import routes, copied bytes, encode time, and completed GPU time.

Four concrete backends implement `caliper_gfx::Backend`. On macOS, `src/host/gfx/metal_backend.mm` shares `HostRenderer::native_device()` and `HostRenderer::native_queue()`, thus commit order serializes its work with ImGui passes. It imports device `MTLBuffer` objects and non-transient page-aligned host memory in place, and it copies other host memory. It resolves each bind group once into Metal objects and updates dynamic offsets with `setVertexBufferOffset`. It skips duplicate state binds and omits command-buffer resource retention because the core defers destruction. Direct CPU writes update idle buffers and shared textures immediately, while writes to busy resources queue as blits to keep commit order.

In the browser, `src/host/renderer/webgpu_backend.cpp` runs on WebGPU (`webgpu.h`) behind the WebAssembly renderer ([WebGPU Backend](../instruments/rendering.md#webgpu-backend)). It copies every host import into power-of-two buffers from a spare pool capped at 64 MiB and 16 buffers. It honors compatibility-mode WebGPU limits and collects asynchronous shader, pipeline, and submit errors inside `device_errors()`. For headless unit tests, `src/host/gfx/recording_backend.cpp` needs no GPU, keeps buffer and texture bytes in host memory, and logs every frame operation. On Windows, `src/host/renderer/vulkan_renderer.cpp` supplies the Caliper App UI and tensor textures today without a `caliper_gfx::Backend` scene path.

The following tests validate the graphics layer. `caliper_tests --test-case="gfx layer*"` verifies handles, limits, uniform arenas, deferred release, readbacks, imports, and frame refusals on `recording_backend.cpp`. `caliper_gfx_tests --test-case="gfx/Metal layer*"` checks indexed draws, depth, additive blending, `RG32Uint` targets, in-place `MTLBuffer` imports, and generated compute pipelines on Metal. Optional variables `CALIPER_GFX_CAPTURE_DIR` and `CALIPER_GFX_LAYER_BENCH=1` write PNG captures and measure CPU draw-encode speed. `web/test/wasm.spec.ts` runs the WebGPU backend in headless Chromium on default and compatibility-mode devices ([Testing](testing.md)).

### Headless Vulkan Compute on Linux

The Linux backend selects the Vulkan device with the same UUID as the CUDA device. It needs Vulkan 1.1 and `VK_EXT_external_memory_host`. The backend loads the driver at run time. It has no window or presentation queue.

For a CUDA memory pool, Vulkan allocates device memory and exports it to CUDA. The model thread limits the pool to the tensors that programs need. External semaphores and queue ownership transfers order CUDA writes and Vulkan reads. The producer never maps pool storage for CPU access.

For the host memory path, the producer owns each host allocation and registers its pages with CUDA. Vulkan checks the address, size, storage usage and memory type before it imports those pages. The allocation must cover the full buffer, including alignment. A descriptor exposes only the requested range. Packed inputs include the last complete word. The producer refuses an unknown owner or an incompatible view.

The caller must complete all CUDA writes before submission. The backend orders compute passes with barriers and retains each allocation until the queue fence signals completion. Check `submit_failure()` after `wait()` before use of a result. A rejected submission has no serial.

The Linux build enables `CALIPER_WITH_VULKAN` by default. For device tests, configure the `release-notorch` preset with `-DCALIPER_TEST_VULKAN_CUDA=ON`. Build and run `caliper_gfx_vulkan_tests` and `caliper_producer_tests` with the Khronos validation layer. The device tests need the WGSL compiler, the program sandbox, and CUDA support for coherent host pages.

## Colormap by Keys

The renderer core assigns every colormap level with integer comparisons so GPU float rounding never shifts a value to an adjacent color. WGSL allows 2.5 ULP division error and does not enforce strict NaN or infinity behavior across adapters. Integer keys guarantee exact byte-for-byte parity with the CPU reference `map_f32_to_rgba8` (`src/host/tensor_bridge.cpp`, `src/host/gfx/colormap_ref.h`) across all 16 colormaps.

`scripts/shared_colors.py` generates all 16 lookup tables from `scripts/shared_colors.json` into `src/host/gfx/colormap_tables.h` (`kBuiltinColormaps = 16`) beside TypeScript and Python mirrors. IDs 0 through 3 hold `viridis`, `magma`, `rdbu`, and `greys`. IDs 4 through 15 hold `cividis`, `inferno`, `plasma`, `turbo`, `twilight`, `coolwarm`, `batlow`, `vik`, `roma`, `oslo`, `lajolla`, and `berlin`. Each table packs 256 `RGBA8` colors sampled at `i / 255` with round-half-to-even quantization.

The header-only component `src/host/gfx/colormap_keys.h` derives keys and packs uniform blocks with no GPU dependency. `key_of()` maps IEEE 754 float bits to an unsigned integer that keeps numeric order: `bits | 0x80000000` for non-negative values and `~bits` for negative values. Because `map_f32_to_rgba8` is monotone in its input, its level index is monotone in this integer key. For a range `(vmin, vmax)`, `derive_keys()` runs binary search over the key space to find the first key at each level from 1 through 255. Reversed ranges XOR every key with `0xffffffff` (`flip`), and unreachable levels take the sentinel `0xffffffff`. Degenerate, infinite, or NaN ranges map every value to level 0.

`KeyBlockCache` caches `Cmap` uniform blocks by colormap ID and exact float bit patterns of `vmin` and `vmax`. Each `Cmap` block holds `vmin`, `vmax`, `flip`, and 256 16-byte level entries. Each entry stores its start key, next start key, and packed `RGBA8` color. That block takes 4,112 bytes and pads to 4,352 bytes in the 256-byte uniform arena. One 16-byte uniform load fetches both bounds and the final color while it satisfies the 16-byte WGSL uniform array stride.

Both `cmap_color` (`src/host/gfx/shaders/common/colormap.wgsl`) and `colormap_index` (`src/host/gfx/colormap_keys.h`) execute identical decision steps. First, the shader tests raw bits for NaN and maps NaN to level 0. Next, it computes an initial float guess and accepts that guess only if the entry satisfies `key >= start && key < next`. If the guess misses, it checks neighbor levels `g - 1` and `g + 1`, then runs an eight-step integer binary search. Because the float guess only chooses which integer test runs first, `colormap_texture` sets `ProgramDesc::fast_math = true` on Metal with zero color drift. Its 16 by 8 workgroup fits the 128-invocation limit of compatibility-mode WebGPU.

Three verification levels prove exactness against `tests/shaders/colormap_cases.h`. `caliper_tests --test-case="colormap keys*"` checks 14 boundary ranges, neighbor keys, signed zeros, infinities, NaN bit patterns, subnormals, and 65,536 random patterns. `caliper_colormap_exhaustive` and `caliper_colormap_gpu_exhaustive` (CTest label `slow`, gated by `CALIPER_SLOW_TESTS=1`) test all 2^32 float inputs on CPU and Metal. `caliper_gfx_tests --test-case="gfx/Metal colormap*"`, `caliper_shader_tests`, and `web/test/shaders.spec.ts` (fed by `caliper_colormap_cases`) verify exact output on Metal and browser WebGPU.

[](){#translator}
## Build-Time Shader Generation

The graphics layer keeps core WGSL compute shaders in `src/host/gfx/shaders/` and translates them at developer time into committed headers under `src/host/gfx/shaders/generated/`. Normal C++ builds include those headers directly without a Rust toolchain. Piece shaders live in `src/builder/programs/library/pieces/` instead and compile at runtime through the piece pipeline.

| Path | Role |
|---|---|
| `src/host/gfx/shaders/common/` | Shared integer-key colormap module (`colormap.wgsl`) |
| `src/host/gfx/shaders/compute/` | Compute kernels (`colormap_texture.wgsl`, `fill_texture.wgsl`) |
| `src/host/gfx/shaders/tests/` | Test-only shader programs (`colormap_probe.wgsl`) |
| `src/host/gfx/shaders/manifest.json` | Ordered program list, source lists, target outputs, `hand_written` overrides, and `fast_math` flags |
| `src/host/gfx/shaders/generated/` | Committed WGSL, MSL, SPIR-V, uniform, and program table headers in `caliper_gfx::shaders` |

`tools/shaders/generate.py` concatenates each program's sources in manifest order and runs the Rust crate `tools/shaders/naga-driver/`. Both `tools/shaders/naga-driver/Cargo.toml` and `tools/shaders/caliper-wgsl/Cargo.toml` pin Naga `=30.0.2` with aligned lockfiles so build-time shaders and runtime programs share one translator. For each program, the script writes `<program>_wgsl.h`, `<program>_msl.h`, and `<program>_spv.h`. Across all programs, it writes `uniforms.h` (with `static_assert` layout checks), `programs.h` (`ProgramId`, `EntryDesc`, `BindingDesc`), per-backend tables (`programs_metal.h`, `programs_vulkan.h`, `programs_webgpu.h`), and `programs.json`.

The custom Naga driver enforces strict backend binding rules. On Metal (MSL 2.4), it numbers buffer, texture, and sampler indices separately from 0 in `(group, binding)` order. Buffer indices stay below `kMetalSizesIndex` (15), index 15 holds the runtime storage-size array, and vertex buffer slot `i` maps to `16 + i` (`kMetalVertexBufferBase`). On Vulkan (SPIR-V 1.3), it keeps WGSL groups and bindings as descriptor sets and keeps WebGPU `+y` clip space. The Vulkan backend then flips clip space with a negative viewport height. Every uniform binding uses dynamic offsets, override constants fail translation, and unused declarations compact out.

Metal compiles every generated shader with fast math off unless `manifest.json` sets `"fast_math": true`. Portable WGSL rules also forbid vertex-stage storage reads and require `@interpolate(flat, either)` on flat varyings so one source serves compatibility-mode WebGPU. A program can omit one target from `outputs` and name a custom header under `hand_written` in `manifest.json` to keep a platform-specific shader.

Run `python3 tools/shaders/generate.py` from the repository root after WGSL edits. Run `python3 tools/shaders/generate.py --check` before commit to detect drift. Continuous integration runs `generate.py --check`, `tools/shaders/test_generate.py`, `tools/shaders/validate_spirv.py` (with `spirv-val`), `caliper_shader_tests`, and `web/test/shaders.spec.ts`.

## Runtime WGSL Sandbox and Piece Composition

Runtime programmable graphics shares one compiler and validator stack across the blueprint editor, Caliper Py, Caliper App, and Caliper JS. The Rust static library `tools/shaders/caliper-wgsl/` wraps Naga `=30.0.2` behind the C header `tools/shaders/caliper-wgsl/include/caliper/wgsl.h` (`CALIPER_WGSL_ABI_VERSION` = 4). It parses, validates, compacts, reflects, and translates WGSL into MSL or SPIR-V, and it catches Rust panics at the C boundary (`CALIPER_WGSL_ERROR_INTERNAL`).

Because Metal lacks hardware robust buffer access, runtime translation enables bounds checks by default (`CALIPER_WGSL_BOUNDS_CHECKED`). Out-of-range reads from uniform buffers, storage buffers, or `textureLoad` return zero, and out-of-range buffer stores do nothing (`ReadZeroSkipWrite`). Fixed-size arrays, vectors, and matrices clamp out-of-range indices to the last element (`Restrict`), while Metal and Vulkan discard out-of-range texture stores. Runtime-sized storage arrays check bounds against the Metal sizes buffer at index 15 (`OpArrayLength` in SPIR-V). The Metal backend binds one byte size there for each storage binding in `(group, binding)` order.

The exception-free library `caliper_builder_programs` (`src/builder/programs/`) separates single-pass program checks from multi-pass piece checks and composition. In `src/builder/programs/sandbox.cpp`, single-pass checks run in fixed order inside both the editor and the producer runtime. First, `check_declaration()` validates IDs, array shapes, and limits, and `check_provenance()` checks foreign-blueprint SHA-256 approvals. Next, `check_source()` enforces byte limits and bans `enable`, `requires`, and `diagnostic` directives, then `compile_and_reflect()` invokes `caliper-wgsl`. `check_program()` rejects `main`, caps workgroups at 256 invocations, and enforces read-only input bindings. The GPU runtime then checks device imports, memory limits, and `caliper_gfx` frame validity.

Pieces compose from `piece.toml` plus up to three WGSL files (`common.wgsl`, `derive.wgsl`, `draw.wgsl`) with zero `@group` or `@binding` attributes in user source. Five files in `src/builder/programs/` implement this pipeline with zero host dependencies so WebAssembly compiles the exact same C++ code. `src/builder/programs/pieces.cpp` checks names and paths and resolves `module@version` imports (`::` becomes `__` with unchanged line numbers). It also computes RFC 8785 canonical JSON and `sha256:` hashes and maps compiler error lines back to original files. `src/builder/programs/piece_checks.cpp` computes 64-bit element layouts and byte bounds, rejects `vec3` fields, validates pass graphs, and checks WebGPU default limits.

Two composers generate all bindings from the manifest without runtime reflection in the browser. `src/builder/programs/compose_derive.cpp` writes the derive header for groups 0, 1, and 2. Group 0 binds `caliper`, `params`, and `shapes`, group 1 binds read-only tensors and typed `<name>_at()` accessors, and group 2 binds resources and counters. `src/builder/programs/compose_draw.cpp` prepends `draw_prelude.wgsl` and binds the prelude, `params`, `counts`, published resources, buffer inputs, draw buffers, and offscreen targets. It also blanks inactive entry points per pass so compute writes and render reads stay valid inside one `draw.wgsl`. `src/builder/programs/piece_reflection.cpp` verifies entry stages, forbids `var<workgroup>`, checks up to 16 inter-stage variables, matches fragment outputs, and caps stage storage buffers at 8.

See [Piece Format Reference](../reference/piece-format.md) for the complete generated schema, constants, bind-group numbers, and refusal codes.

Two execution budgets protect model runs and viewer frame rates. The derive budget in the producer runtime allows up to 8 compute passes (`kDerivePasses`) and a step cadence floor (`derive.every`) from 1 to 10,000. Its GPU time wish (`derive.time_ms`) has no default and a 50 ms maximum, and most built-in library pieces declare 50 ms. Its memory budget (`derive.memory_mb`) defaults to 64 MB with a 512 MB maximum. A pass above `time_ms` never stops the program. From the third pass on, when the median of the last three passes (`PACED_SAMPLES`, the smallest odd median that one slow pass cannot move) is above `time_ms`, the library runs the program in one pass interval of `ceil(median / time_ms)`. It sets the warning `program.slow_pass` when that rate is below the one its `every` gives it. A browser does the same with a page whose frame work is long: `requestAnimationFrame` calls the page at a lower rate, and the browser does not stop the page. A program without `time_ms` follows the cadence alone. The producer waits for each pass until the GPU ends it, with no clock of its own, thus a long pass holds its training step. A hung device stalls the training's own GPU work in the same way, because PyTorch blocks on that work too. A command buffer that the driver ends with an error is a failed pass (`program.pass_failed`), and an access-revoked or removed-device error stops the runtime with `program.device_lost`, after which the library makes a new runtime. A producer that does not block the training thread is a post-beta follow-up.

During training runs, an adaptive cadence loop sets step interval `N` to keep pass overhead within 4 percent (2 percent while viewers attach). The draw budget in the viewer allows up to 16 compute or render passes (`kDrawPasses`). Its frame GPU limit (`draw.frame_ms`) has no default and a 16 ms maximum, and `draw.memory_mb` defaults to 64 MB with a 512 MB maximum. Because a host cannot preempt a GPU pass, `DrawRuntime` never blocks on frame completion. After 30 consecutive frames above `draw.frame_ms`, it measures each pass alone and sets a recoverable `program.draw_over_time` warning that names the costliest pass. A draw half without `draw.frame_ms` has no wish of its own. It warns with `program.draw_over_time` when it draws less often than its panel asks: when the median GPU time of its last three frames is longer than the median measured interval between the frames of its panel (`FrameInputs::dt_s`). The heavy-frame rule (`kHeavyMs`), the late frame (`kTimeoutMs`) and the hang guard (`kHangGuardMs`) stay as they are.

An in-flight frame older than 1 s is late and pauses new submits of its program. The late frame still draws when it completes, and the scene view keeps its last picture until then. A driver-ended late frame stops any piece with `program.draw_timeout`. A piece above `draw.memory_mb` stops with `program.draw_over_memory` while other panel pieces keep active draws.

The other time rules depend on the origin of the piece, `Instance::from`. `DrawHost` takes it from the pin of the blueprint, and `DrawRuntime::decode` takes it from the `from` of a `PROGRAM` pin. A `PROGRAM` pin without `from` counts as workspace. The scene shapes, the marks and the points view install their pieces as library pieces. Built-in library pieces get no time-based stop of their draw.

For workspace and inline pieces, frames over 250 ms of GPU time in a row that pass 1 s together set a recoverable `program.draw_over_time` warning. Three late frames in a row without timestamps set the same warning. A frame of such a piece still in flight after 30 s stops it with `program.draw_timeout`. This hang guard (`kHangGuardMs`) is the largest base value of the Chromium GPU watchdog, `kGpuWatchdogTimeout`.

[](){#scene-core}
## Scene Core and Scene View

The scene stack separates CPU scene state from GPU piece execution. Headless tests, Caliper App, and Caliper JS thus share identical geometry math, camera matrices, picking, and label layout.

The plain C++17 library `caliper_scene` (`src/host/scene/`) owns CPU scene state. `SceneTree` (`src/host/scene/scene.h`, `src/host/scene/scene_tree.cpp`) holds a 2-D or 3-D space, one up axis, a unit string, 1,024 entities, and 2,048 batches. Those 1,024 entities comprise the root plus 1,023 paths of 1 to 16 segments up to 255 bytes. The class table holds up to 4,096 entries (IDs 0 through 65,535) and uses the 16-color categorical palette by default. Each transform, pinhole camera, and primitive batch keeps separate stamped and static layers so a normal clear keeps static setup. `SceneTree::update()` composes double-precision world matrices across dirty subtrees, hides subtrees with non-finite poses, and puts camera children in camera pixel space.

Cameras in `src/host/scene/camera.cpp` support 3-D orbit (45-degree field of view across six up axes) and 2-D pan and zoom with either y direction. They also support pinhole intrinsics with aspect-locked letterbox bars. Matrices use column-major layout and WebGPU clip space (`x` right, `y` up, depth 0 to 1). Camera math disables float contraction so native builds and WebAssembly compute identical double-precision matrices before one final round to `f32`.

Picking (`src/host/scene/pick.cpp`) reads the displayed frame directly with no extra pick pass. `FramePick` schedules asynchronous readbacks of a 16 by 16 window (`radius_px = 8`) around the pointer from the `RG32Uint` ID target and `Depth32Float` depth target. `decode_frame_pick()` chooses the valid program texel nearest the pointer and breaks ties by nearer depth. The view then maps that hit back to an entity, primitive, item index, image pixel, and world position.

Label layout (`src/host/scene/label_layout.cpp`) and scale bars (`src/host/scene/scale_bar.cpp`) compute overlays with no ImGui dependency. `place_labels()` places up to 512 labels per panel (`kMaxLabels`) in priority order. It tests eight near offsets and eight farther leader-line offsets around each anchor to prevent overlaps with labels and markers. `pinned_label_slots()` divides disjoint horizontal slots for pinned labels, and `fit_with_ellipsis()` truncates UTF-8 text on character boundaries. `scale_bar()` picks the longest of 1, 2, or 5 times a power of ten within one fifth of logical image width. It appends "at target" in 3-D and hides in pinhole views, below 160 logical pixels, or before bounds exist.

[](){#scene-view}
### Scene View and Piece Runtime

`SceneView` (`src/host/live/live_scene.h`, `src/host/live/live_scene.cpp`) implements live view kind 6 in both the app and Caliper JS. It applies scene updates, transforms, clears, and class tables in message order. It reads piece-form resources through `src/host/live/scene_piece_form.cpp` and saved per-shape streams through `src/host/live/scene_legacy.cpp` ([Piece Form](../reference/wire-protocol-3-2.md#piece-form)). While paused, it coalesces queued updates per entity part and layer, and it requests a fresh subscription state above 8,192 queued messages. Orbit starts at azimuth 0.95 rad and elevation 0.42 rad with a 1.15 fit distance multiplier. `F` or double click refits bounds, `U` cycles the up axis, and right click opens the camera menu.

`ScenePieces` (`src/host/draw/scene_pieces.h`, `src/host/draw/scene_pieces.cpp`) implements `DrawFeed` to bind `SceneTree` batches to built-in library pieces. It relays received piece resources or converts CPU arrays, applies `PieceBatch` overrides (such as `surface@1` or `path@1`), and assigns stable `0x40000000` pick IDs. For selections, `marks()` dims the picture with `image@1` and draws selected rows again over color only in the `0x60000000` pick range. Invalid batch shapes, exceeded capacities, or stopped pieces surface as structured `SceneInputError` notes on the view.

`DrawRuntime` (`src/host/draw/draw_runtime.h`, `src/host/draw/draw_runtime.cpp`) executes one piece instance on a panel's `caliper_gfx::Backend`. It decodes `PROGRAM` declarations, checks piece hashes, composes each draw pass, and allocates draw buffers and offscreen targets. On Metal it translates composed WGSL to bounds-checked MSL through `caliper-wgsl`, while on WebGPU it submits WGSL directly. Each program encodes its passes into isolated `caliper_gfx::Frame` submits for per-program GPU duration measurement. `src/host/draw/draw_pick.cpp` keeps an immutable CPU snapshot (`ShownItems`) of each frame's resource version so asynchronous readbacks resolve pick fields from the exact rendered frame.

`src/host/draw/draw_text.cpp` builds label lists from `[draw.text]` and checks UTF-8 validity before `place_labels()` runs. Piece text tables (`piece_limits` in `src/builder/include/caliper_builder/blueprint/piece.h`) allow at most 4,096 literal strings (`kStrings`) and 8,224 buffer strings via `strings_from` (`kBufferStrings`). Each string holds at most 64 UTF-8 bytes (`kStringBytes`), and each panel places at most 512 labels (`kLabels`). Viewer-local `hover` and `selected` entries substitute string indices from the active ID hit or frame parameter bytes without extra derive passes.

### Points View

`PointsScene` (`src/host/live/live_points.h`, `src/host/live/live_points.cpp`) implements live view kind 3 and renders through `points@1` in native and WebAssembly builds. Each piece instance holds at most 4,194,304 points (`kMaxItems`). Larger payloads split across consecutive instances, and selection instances draw over dimmed base points.

The view imports each snapshot buffer through `caliper_gfx::Backend`. Shared Metal buffers import in place (`points-imported`), while CPU payloads use a transient copy (`points-cpu-staged`). Private GPU payloads return through asynchronous texture readback before draw preparation. The view packs positions and RGBA colors with the shared colormap keys or the 16-color categorical palette. It selects square sizes of 7, 5.5, 4, or 3 logical pixels by count.

Depth cues (`att_ref`, `fade_w0`, `fade_w1`) scale size by `clamp(att_ref / w, 0.5, 2)` and fade distant unselected colors to half strength. In 3-D, the camera orbits about `+y` with ImGui axes, ticks, and floor grids around the transparent target. Hover and lasso project CPU-visible coordinates with the exact `f32` matrix given to `points@1`.

Scene and view tests run across `caliper_scene_tests`, `caliper_gfx_tests`, `caliper_gfx_views_tests`, `web/test/scenes.spec.ts`, `web/test/draw_parity.spec.ts`, and `python/tests/test_scene_app.py` ([Testing](testing.md#pixel-exact-graphics-suite)).

## Built-In Piece Library and Interpretability Pieces

`src/builder/programs/programs_text.cmake` embeds all files under `src/builder/programs/library/` into C++ and WebAssembly builds. `src/host/draw/library_pieces.cpp` then parses every version 1 library piece with its computed SHA-256 content hash. Four immutable shared WGSL modules live in `src/builder/programs/library/lib/`:

- **`camera@1`** (`lib/camera/1.wgsl`): Provides `camera::clip`, `camera::pixel_direction`, and `camera::offset_pixels` from `caliper_view`.
- **`colormap@1`** (`lib/colormap/1.wgsl`): Provides `colormap::sample`, `colormap::viridis`, `colormap::magma`, and row constants for `caliper_colormaps`.
- **`easing@1`** (`lib/easing/1.wgsl`): Provides `easing::smooth` and `easing::out_cubic` for stateful draw-buffer transitions.
- **`pick@1`** (`lib/pick/1.wgsl`): Provides `pick::id`, `pick::selection_count`, `pick::selected`, and `pick::selected_index` over `caliper_selection`.

Fifteen built-in pieces live in `src/builder/programs/library/pieces/`.

| Piece | Derive Passes | Draw Passes | Camera Mode | Primary Purpose |
|---|---:|---:|---|---|
| `arrows@1` | 3 | 2 | `orbit` | Shafts and flat heads from origins and vectors, split across opaque and translucent depth passes |
| `attribution_graph@1` | 7 | 3 | `pan_zoom` | Signed direct-effect circuit graph with deterministic cell relaxation, PRGn curves, and node picks |
| `boxes@1` | 3 | 5 | `orbit` | Oriented wire boxes with pixel-width edges and optional translucent faces |
| `depth@1` | 2 | 2 | `orbit` | Colormapped depth image on a pose or camera plane with optional back-projected point cloud |
| `frustum@1` | 1 | 1 | `orbit` | Pinhole camera frustum edges and image-plane outline |
| `heat_grid@1` | 1 | 1 | `pan_zoom` | Blue-neutral-red 2-D grid of layer-by-token recovery values with cell picks |
| `image@1` | 2 | 1 | `orbit` | Bilinearly sampled color or gray image quad with opacity control |
| `lines@1` | 6 | 2 | `orbit` | Pixel-width segments, strips, or index-pair edges across opaque and translucent passes |
| `logit_bars@1` | 1 | 1 | `pan_zoom` | Ten token output probability bars over baseline ghost bars with centered token labels |
| `mesh@1` | 4 | 5 | `orbit` | Headlight-lit triangle meshes with vertex colors, colormaps, or bilinear textures |
| `path@1` | 1 | 2 | `orbit` | Strided line strip through tensor rows with colormap or flat color |
| `points@1` | 1 | 1 | `orbit` | Round or square points sized in pixels or scene units with depth cues |
| `segmentation@1` | 3 | 1 | `orbit` | Nearest-sampled class-ID mask colored through the scene class table |
| `surface@1` | 1 | 4 | `orbit` | Lit height field over a grid with auto-fit data box and NaN hole removal |
| `token_strip@1` | 3 | 1 | `pan_zoom` | Eight rows of 25 activation-colored token cells across two pages with row picks |

### Interpretability Pieces

Four pieces in the library (`attribution_graph@1`, `token_strip@1`, `logit_bars@1`, and `heat_grid@1`) render live interpretability tensors published by `python/caliper/interp/` under a `pan_zoom` camera. All four import `pick@1` and `camera@1` and expose structured `[draw.pick]` fields so clicks and hovers synchronize across panels.

`attribution_graph@1` separates graph layout from rendering through a 7-pass derive pipeline and a 3-pass draw pipeline. Its derive passes (`assign_cells`, `order_influence`, `relax_one`, `relax_two`, `relax_three`, `relax_four`, `edge_curves`) consume `graph_counts`, `node_i`, `node_f`, `edge_i`, `edge_f`, and optional `label_text`. The derive code accepts either legacy capacity (512 nodes, 8,192 edges) or reference capacity (8,192 nodes, 262,144 edges). `assign_cells` groups nodes into layer-by-token cells, and `order_influence` ranks each cell by influence. `order_influence` also packs up to 8,224 UTF-8 strings (`strings`) and 34 label anchors (`labels`). Four swap passes (`offset_a` and `offset_b`) relax horizontal positions and sum inbound edge magnitudes (`input_abs_sum`), then `edge_curves` builds up to 262,144 cubic Bezier curves.

Its three draw passes render edges and nodes within a 16 ms `draw.frame_ms` budget and a 64 MB memory budget. Pass 1 (`edge_bg_vs`, `edge_fs`) draws dark 0.05 px under-strokes behind links incident to `selected_node`. Pass 2 (`edge_vs`, `edge_fs`) draws depth-ordered PRGn cubic Bezier curves whose square-root width and NDC depth favor stronger normalized effects. Both edge passes write program ID `0` so nodes always win picks. Pass 3 (`node_vs`, `node_fs`) draws four distinct node silhouettes: token squares, feature discs, error diamonds, and logit triangles.

When cell screen pitch drops below one pixel or node radius drops below 2.0 pixels, `raster_position()` and `node_vs` emit single-pixel density markers. Each marker snaps to a distinct pixel center so dense feature clusters keep individual pick IDs. The text table binds 34 anchors to `strings` (`strings_from = "strings"`). Anchors 0 through 31 label token columns, anchor 32 displays the `selected_node` label (`string_offset = 32`), and anchor 33 displays the viewer-local hover label (`string_offset = 32`).

`token_strip@1` runs three derive passes (`example_rows`, `token_cells`, `token_text`) over 16 examples of 25 tokens (`tokens`, `activations`, `example_ids`, `valid_tokens`, `label_text`). The `page` parameter (`0` or `1`) selects which 8 rows publish into 200 cells, 200 centered label anchors, and 200 packed UTF-8 strings. One alpha-blended render pass (`panel_vs`, `panel_fs`) colors each token by normalized `activation_max` and writes row indices for picks (`example_id`, `example`, `visible_row`, `token_count`).

`logit_bars@1` runs one derive pass (`output_bars`) over baseline and intervention probabilities (`probs`, shape `(2, 10)`), `tokens`, and `label_text`. One pan-zoom render pass draws 10 foreground intervention bars inside wider translucent baseline ghost bars and places 10 centered token labels. Its pick table exposes `index`, `token`, `baseline`, and `probability`.

`heat_grid@1` runs one derive pass (`recovery_cells`) over a 2-D `f32` recovery matrix (`grid`, up to 16,384 cells). One pan-zoom render pass maps each cell across a blue-neutral-red scale bounded by `vmin` and `vmax`. It highlights linked selections and exposes `layer`, `token_position`, and `recovery` on pick.
