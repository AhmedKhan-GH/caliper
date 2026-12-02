# Library Piece Addition

A library piece defines a reusable unit of programmable graphics with one manifest and up to three WGSL files. Standalone library pieces require no C++ edits because the build embeds piece folders automatically. See [Graphics and Pieces](graphics-and-pieces.md) for the piece runtime and [Piece Format Reference](../reference/piece-format.md) for the complete schema.

## Standalone Piece Layout

Place a new version 1 library piece inside `src/builder/programs/library/pieces/<name>/1/`. The folder holds `piece.toml` and up to three shader files: `common.wgsl`, `derive.wgsl`, and `draw.wgsl`. Shared WGSL modules live under `src/builder/programs/library/lib/`, which provides `camera`, `colormap`, `easing`, and `pick`.

At configure time, `src/builder/programs/programs_text.cmake` runs `caliper_programs_text_source` with `CONFIGURE_DEPENDS` globs over `library/lib/` and `library/pieces/`. That function writes `caliper_programs_text.cpp`, which defines `draw_prelude()`, `lib_modules()`, `lib_module()`, and `library_files()`. Both the headless builder library and Caliper JS (`web/wasm/`) link that generated source, and every host reads one copy.

Follow these steps to add a standalone library piece:

1. Create `src/builder/programs/library/pieces/<name>/1/piece.toml` with `version = 1` and valid manifest keys.
2. Add `derive.wgsl`, `draw.wgsl`, or both, plus optional helper functions in `common.wgsl`.
3. Reconfigure and build the native target to embed the new folder through `programs_text.cmake`.
4. Run `python3 scripts/build_wasm.py` to rebuild WebAssembly views in `python/caliper/_web/`.
5. Run the manifest, native GPU runtime, and browser parity test suites.

`library_piece()` in `src/host/draw/library_pieces.cpp` loads only version 1 manifests whose path equals `pieces/<name>/1`. It skips any other version number or folder mismatch at lookup time.

## Entity Overrides and Scene Routes

Standalone pieces run through `[[program]]` bindings in a blueprint, while built-in scene entities use two deeper paths. Blueprint-entity overrides convert declarative `[[panel.entity]]` arrays inside a `scene` panel into scene batches and pick fields. To add a blueprint-entity override, add one array builder in `src/host/blueprint_runtime/blueprint_entities.cpp`.

Scene-wired pieces carry live batches from Caliper Py over the Caliper Net wire protocol (version 3.2) under capability `scene_pieces`. A new scene-wired piece requires coordinated edits across codecs, packers, inbox assembly, and draw writers:

1. Register part constants, section order, and checks in `include/caliper/live_net.h`, `src/host/net/wire_scene.cpp`, `python/caliper/_wire_scenes.py`, and `web/src/protocol/scenes.ts`.
2. Add the pin, route rule, and host array packer in `python/caliper/_scene_pieces.py` (`PINS`, `route()`, `pack()`).
3. Add resource assembly and array unpack helpers in `src/host/live/scene_piece_form.cpp` (`ScenePieceInbox`, `scene_piece_arrays()`).
4. Add the resource writer in `src/host/draw/scene_pieces.cpp` to fill piece buffers with resolved colormaps and transforms.

## WGSL Sandbox and Manifest Rules

Every piece manifest and shader module passes strict validation in `src/builder/programs/piece_checks.cpp`, `src/builder/programs/piece_reflection.cpp`, and `src/builder/programs/sandbox.cpp`. Full schema keys and refusal codes appear in [Piece Format Reference](../reference/piece-format.md).

Layout fields accept only seven aligned WGSL types: `f32`, `i32`, `u32`, `vec2<f32>`, `vec4<f32>`, `vec2<u32>`, and `vec4<u32>`. Non-draw buffer elements also accept narrow `u8` and `u16` values, which generate checked `<id>_at()` accessors. The validator refuses `vec3` in all layouts because its alignment differs from its byte size.

Reflection checks in `src/builder/programs/piece_reflection.cpp` refuse `var<workgroup>` with `program.workgroup_memory` because Metal compute passes allocate no threadgroup memory for pieces. `check_source()` in `src/builder/programs/sandbox.cpp` refuses `enable`, `requires`, and `diagnostic`, and no entry point may take the name `main`. During draw composition, `blank_other_entries()` in `src/builder/programs/compose_draw.cpp` replaces unrelated entry points with spaces and keeps line numbers intact. As a result, a compute entry that writes a `[[draw.buffers]]` binding does not break compilation of a read-only render pass.

| Limit Category | Source Constant or Check | Enforced Cap |
|---|---|---|
| Storage buffers per draw stage | `check_web_limits()` | 8 total (7 piece buffers plus `caliper_selection`) |
| Sampled textures per draw pass | `check_web_limits()` | 16 total (with `caliper_colormaps` and read targets) |
| Workgroup invocations and axes | `piece_reflection.cpp` | 256 invocations, max `(256, 256, 64)` per axis |
| Dispatch workgroups per axis | `kWorkgroupsMax` | 65,535 per dimension |
| Private resource or draw buffer | `kResourceBytesMax` | 64 MiB |
| Published buffer resource | `kPublishedResourceBytesMax` | 128 MiB |
| Published texture resource | `kPublishedTextureBytesMax` | 256 MiB (max side 8,192 pixels) |
| All published resources combined | `kPublishedBytesMax` | 512 MiB |
| Literal text table strings | `kStrings` | 4,096 strings |
| Buffer text table strings | `kBufferStrings` | 8,224 strings |
| Bytes per text string | `kStringBytes` | 64 UTF-8 bytes |
| Placed labels per frame | `kLabels` | 512 labels |

## Piece Verification Suites

Verify every new piece across manifest checks, native GPU execution, interpretability contracts, and browser WebGPU parity. Run `src/host/draw/tests/test_draw_runtime.cpp` for compile, reflection, budget, and pick checks on native hosts. Run `tests/draw_parity/test_draw_parity.cpp` and `web/test/draw_parity.spec.ts` to verify pixel parity between Metal and WebGPU. For interpretability pieces, run the contract, hover, layout, and GPU tests in `tests/interp_pieces/` with `web/test/interp_pieces.spec.ts`.
