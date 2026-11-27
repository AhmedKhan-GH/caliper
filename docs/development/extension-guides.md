# Extension Guides

This page documents contributor workflows for the six core extension points in Caliper. Each section lists exact source files, generators, language mirrors, limits, and test suites in the repository.

## Library Piece Addition

A library piece defines a reusable unit of programmable graphics with one manifest and up to three WGSL files. Standalone library pieces require no C++ edits because the build embeds piece folders automatically.

### Standalone Library Piece Layout

Place a new version 1 library piece inside `src/builder/programs/library/pieces/<name>/1/`. The folder holds `piece.toml` and up to three shader files: `common.wgsl`, `derive.wgsl`, and `draw.wgsl`. Shared WGSL modules live under `src/builder/programs/library/lib/`, which provides `camera`, `colormap`, `easing`, and `pick`.

At configure time, `src/builder/programs/programs_text.cmake` runs `caliper_programs_text_source` with `CONFIGURE_DEPENDS` globs over `library/lib/` and `library/pieces/`. The function writes `caliper_programs_text.cpp`, which defines `draw_prelude()`, `lib_modules()`, `lib_module()`, and `library_files()`. Both the native builder library and `web/wasm/` link that generated source, so every host reads one copy.

Follow these steps to add a standalone library piece:

1. Create `src/builder/programs/library/pieces/<name>/1/piece.toml` with `version = 1` and valid manifest keys.
2. Add `derive.wgsl`, `draw.wgsl`, or both, plus optional helpers in `common.wgsl`.
3. Reconfigure and build the native target so `programs_text.cmake` embeds the folder.
4. Run `python3 scripts/build_wasm.py` to rebuild WebAssembly views in `python/caliper/_web/`.
5. Run the manifest, GPU runtime, and browser parity test suites.

`library_piece()` in `src/host/draw/library_pieces.cpp` loads only version 1 manifests whose path equals `pieces/<name>/1`. It skips any other version number or folder mismatch at lookup time.

### Spec Entity Overrides and Scene Routes

Standalone pieces run through `[[program]]` bindings in a spec, while built-in scene entities use two deeper paths. Spec-entity overrides convert declarative `[[panel.entity]]` arrays inside a `scene` panel into scene batches and pick fields. To add a spec-entity override, add one array builder in `src/host/spec_runtime/spec_entities.cpp`.

Scene-wired pieces carry live batches from Python over wire protocol 3.2 under capability `scene_pieces`. A new scene-wired piece requires coordinated edits across codecs, packers, inbox assembly, and draw writers:

1. Register the part, section order, and key checks in `include/caliper/live_net.h`, `src/host/net/wire_scene.cpp`, `python/caliper/_wire_scenes.py`, and `web/src/protocol/scenes.ts`.
2. Add the pin, route rule, and host array packer in `python/caliper/_scene_pieces.py` (`PINS`, `route()`, `pack()`).
3. Add resource assembly and array unpack logic in `src/host/live/scene_piece_form.cpp` (`ScenePieceInbox`, `scene_piece_arrays()`).
4. Add the resource writer in `src/host/draw/scene_pieces.cpp` so `ScenePieces` fills piece buffers with resolved colormaps and transforms.

### WGSL Sandbox and Manifest Rules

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

### Piece Verification Suites

Verify every new piece across manifest checks, native GPU execution, interpretability contracts, and browser WebGPU parity. Run `src/host/draw/tests/test_draw_runtime.cpp` for compile, reflection, budget, and pick checks on native hosts. Run `tests/draw_parity/test_draw_parity.cpp` and `web/test/draw_parity.spec.ts` to verify pixel parity between Metal and WebGPU. For interpretability pieces, run the contract, hover, layout, and GPU tests in `tests/interp_pieces/` with `web/test/interp_pieces.spec.ts`.

## Command Addition

Caliper routes all UI actions, MCP tools, HTTP API calls, and agent edits through one canonical command table. One table addition updates schema validation, journal records, permission checks, and generated references together.

### Minimal Read or Session Command Workflow

A minimal read or session command edits five source files and regenerates two outputs. The descriptor table in `src/builder/commands/command_table.cpp` defines 97 commands across `kFragments[]`, `kRows[]`, and `kEffects[]`.

Follow these steps to add a minimal read or session command:

1. Add schema fragments in `kFragments[]`, append the row in `kRows[]`, and add `kEffects[]` in `src/builder/commands/command_table.cpp`.
2. Run `caliper_builder_command_table --write src/builder/commands/command_table.json` to regenerate the JSON table.
3. Run `python3 scripts/generate_mcp_reference.py --write` to update [MCP Command Reference](../reference/mcp-commands.md).
4. Implement the handler in the domain file under `src/builder/session/` such as `session_catalog.cpp` or `session_spec.cpp`.
5. Bind the command inside `Session::Impl::bind_all()` in `src/builder/session/session.cpp`.
6. Update `kV0[]` and flag checks in `src/builder/commands/tests/test_command_table.cpp` and `src/builder/commands/tests/test_permissions.cpp`.

### Automatic Transport and Agent Exposure

After table registration and session binding, every surface exposes the command automatically with zero transport edits. `caliper-mcp` (`src/builder/mcp/`) exposes descriptors as MCP tools, and `ApiServer` (`src/host/api/api_server.cpp`) serves them over loopback HTTP. `caliper-agent` (`src/builder/agent/caliper_agent/tools.py`) derives tool definitions from `command_table.json`, and ACP side chat (`src/host/builder/side_chat.cpp`) calls the same session queue.

### Specialized Command Categories

Specialized commands require hooks beyond the minimal workflow. This applies to spec edits, widget previews, host window calls, worker I/O, and deferred interpretability RPC.

| Command Category | Primary Files | Behavioral Rule |
|---|---|---|
| Spec edits | `src/builder/session/spec_edit.cpp`, `session.cpp` | Set `CommandEffect::edit` and bind via `Impl::spec_edit` for dry runs, previews, and undo steps |
| Widget-scoped commands | `src/builder/commands/widget_scopes.json`, `session_preview.cpp`, `session_permissions.cpp` | List under `targets`, require boolean `dry_run` for edits, and check scope in `Session::Impl::check_scope()` |
| Host-bound commands | `session.h`, `session.cpp`, `src/host/builder/app_session.cpp`, `approval_cards.cpp` | Add a `SessionHost` method, bind in `Session::set_host()`, and format card text in `approval_what()` |
| Worker commands | `src/host/builder/app_session.cpp` | Add slow I/O commands such as `loader.run` to `runs_on_worker()` to protect the 4 ms frame budget |
| Deferred interpretation RPC | `src/builder/session/intervene_commands.cpp`, `run_control.h` | Submit via `interpretation_command()` and `RunControl::interpret()`, then poll with `request_id` only |

Spec-edit commands apply pure transforms to a copy of `spec::Spec`, validate the copy, and return a unified diff. Widget-scoped edits must stay outside `never` and `never_groups` in `src/builder/commands/widget_scopes.json`. `Session::Impl::check_scope()` in `src/builder/session/session_preview.cpp` confines preview edits to the target panel or source. Commands that overwrite saved files or execute Python code register content-bound or Python approval checks in `src/builder/session/session_permissions.cpp`.

Deferred interpretation commands cover `feature.dictionary`, `feature.show`, `feature.examples`, `trace.run`, `trace.status`, `trace.read`, `patch.sweep`, and `trace.validate`. They route through `interpretation_command()` in `src/builder/session/intervene_commands.cpp`. The handler checks prompt length (4,096 UTF-8 bytes) and payload size (256 KiB), then calls `RunControl::interpret()`. A follow-up poll sends only `request_id` and sets `output.no_effect = true`, so the registry skips journal records and undo steps.

### Command Rules and Strict Tool Order

Command names must match `group.verb` within 64 characters (`check_command_name()` in `src/builder/commands/command.cpp`). The group matches `[a-z][a-z0-9]*`, and the verb matches `[a-z][a-z0-9_]*`. Four words are forbidden inside any command name: `mode`, `rule`, `permission`, and `allow`. The test `src/builder/session/tests/test_agent_modes.cpp` enforces this ban so no agent can alter permission modes or saved rules.

Schema property names in `args` and `result` must never contain secret-like words: `token`, `secret`, `password`, `api_key`, `apikey`, `authorization`, or `key`. `src/builder/commands/tests/test_command_table.cpp` fails on any match outside the allowlist (`key`, `keys`, `positive_token`, `negative_token`). Every schema also stays inside the 16 JSON Schema keywords enforced by `src/builder/commands/schema.cpp`. Those keywords are `type`, `properties`, `required`, `additionalProperties`, `items`, `minItems`, `maxItems`, `enum`, `minimum`, `maximum`, `minLength`, `maxLength`, `pattern`, `description`, `title`, and `default`. All object schemas set `additionalProperties: false` unless their result path appears in `command_table_open_paths()`.

In `src/builder/agent/caliper_agent/tools.py`, `choose_strict()` selects at most 20 strict tools (`MAX_STRICT_TOOLS = 20`, `MAX_STRICT_OPTIONAL = 24`, `MAX_STRICT_UNION = 16`). Selection places write commands (`mutates = true`) first and breaks ties by index in `command_table.json`. Always append new rows at the end of `kRows[]` in `src/builder/commands/command_table.cpp` so prior strict-tool assignments and prompt cache prefixes stay stable.

## Control Kind Addition

Caliper separates interactive controls into two independent tracks. Track 1 covers declarative `[[control]]` layout widgets in a spec document. Track 2 covers live script parameters and control operations over wire protocol 3.1 and 3.2.

### Track 1 Spec Controls

Track 1 defines `spec::ControlKind` with nine built-in kinds: `slider`, `button`, `range`, `toggle`, `picker`, `text`, `segmented`, `readout`, and `transport`. These controls appear in `[[control]]` tables and share the layout ID namespace with panels. Each control binds to `param:<name>`, `action:<name>`, `run:pause`, `value`, `intervene:<point>`, `state:<id>`, or `cursor`.

Follow these steps to add a Track 1 `spec::ControlKind`:

1. Add the enum value and option fields in `src/builder/include/caliper_builder/spec/instrument.h`.
2. Update `control_kind_name()`, `control_kind_from_name()`, `control_takes_target()`, and `ControlOptions::operator==` in `src/builder/spec/instrument.cpp`.
3. Update `src/builder/spec/schema/caliper-spec-v1.schema.json` and spec codecs and validators under `src/builder/spec/`.
4. Update `src/builder/commands/command_table.cpp`, then regenerate `command_table.json` and `docs/reference/mcp-commands.md`.
5. Update `src/builder/session/control_edit.cpp`, `src/builder/session/values.cpp`, and `src/builder/session/panel_data_viewer.cpp`.
6. Implement ImGui rendering in `src/host/spec_runtime/spec_controls.cpp` and canvas rendering in `web/src/spec/types.ts` and `web/src/spec/controls.ts`.
7. Run `python3 scripts/build_web.py` to rebuild `spec.html` and browser assets in `python/caliper/_web/`.

Check two invariants on every Track 1 change. First, update both `ControlOptions::empty()` in `instrument.h` and `ControlOptions::operator==` in `instrument.cpp` whenever you add an option field. That keeps spec diffs and undo equality exact. Second, keep default values synchronized across three places: `ValueStore::Impl::start_value()` (`src/builder/session/values.cpp`), `start_of()` (`src/host/spec_runtime/spec_controls.cpp`), and the fallback branch in `src/builder/session/panel_data_viewer.cpp`.

### Track 2 Live Wire Controls

Track 2 covers live script parameters (`number`, `integer`, `boolean`, `choice`, `text`), script actions, run state transitions, interventions, and interpretation requests. Wire protocol 3.1 and 3.2 gate every addition behind a `HELLO`/`WELCOME` capability such as `controls`, `text_params`, `interventions`, or `interpretation`.

Follow these steps to add a Track 2 parameter type or `CONTROL` operation:

1. Define wire constants, limits, and the capability name in `include/caliper/live_net.h`.
2. Update all three wire codecs: `src/host/net/wire_controls.cpp`, `python/caliper/_wire_controls.py`, and `web/src/protocol/controls.ts`.
3. Update `web/src/protocol/param-text.ts` and `web/src/protocol/messages.ts` if the change adds a value format.
4. Update Python control modules: `python/caliper/_controls.py`, `_controls_spec.py`, `_controls_selection.py`, and `_controls_interventions.py`.
5. Update native host controls in `src/host/live/live_controls.cpp`, `src/host/builder/app_session.cpp`, and `src/builder/session/run_commands.cpp`.
6. Update the browser `<caliper-controls>` element in `web/src/controls.ts` and `web/src/controls/run.ts`.

In `src/host/live/live_controls.cpp`, update both `draw_param()` and the item-width loop inside `draw_run_bar()`. If `draw_run_bar()` omits a parameter type, the bar falls back to `kFieldW` and miscalculates overflow into `+N more`.

### Control Invariants and Fixture Regeneration

After any Track 2 wire edit, rebuild the native Python sender extension and browser assets, then regenerate golden wire fixtures:

1. Run `python3 scripts/build_netio.py` to rebuild `caliper._netio` against `src/host/net/`.
2. Run `python3 scripts/build_web.py` to refresh `python/caliper/_web/`.
3. Run `python3 tests/fixtures/wire_v3/generate.py` to regenerate all golden `.bin` and `.json` frames.
4. Run `python/tests/test_wire.py`, the C++ `caliper_net` tests, and `src/host/spec_runtime/tests/test_spec_controls.cpp`.
5. Run `web/test/codec.spec.ts`, `web/test/codec32.spec.ts`, `web/test/controls.spec.ts`, and `web/test/controls-text.spec.ts`.

## Panel Primitive Addition

A spec panel primitive defines one visual family across TOML checks, session data serialization, native ImGui rendering, and browser canvas rendering. Before you add a primitive, verify whether the feature belongs to `spec::Primitive` or to one of four related taxonomies.

### Visual Taxonomies

Caliper separates five visual taxonomies across its headers and runtimes. Mixing them creates schema drift or breaks browser parity.

| Taxonomy | Definition Location | Current Scope |
|---|---|---|
| `spec::Primitive` | `src/builder/include/caliper_builder/spec/spec.h` | Eight panel kinds: `series`, `heatmap`, `points`, `histogram`, `table`, `image`, `text`, `scene` |
| `spec::DrawKind` | `src/builder/include/caliper_builder/spec/entity.h` | Three declarative geometry kinds inside a `scene` panel: `points`, `lines`, `surface` |
| `spec::ControlKind` | `src/builder/include/caliper_builder/spec/instrument.h` | Nine layout control widgets (`slider` through `transport`) |
| `CaliperLiveKind` | `include/caliper/live.h` | Five live view payloads: `HEATMAP`, `IMAGE`, `POINTS`, `SERIES`, `HISTOGRAM` |
| `PanelRenderer` | `src/host/spec_runtime/spec_offscreen.h` | Abstract offscreen callback interface that renders one panel to PNG for `panel.render` |

### Primitive Registration Across Layers

A new `spec::Primitive` updates nine lists of primitive names across C++, JSON Schema, Python, and TypeScript, plus serialization and dual renderers. Any omitted list causes schema mismatches, hidden builder palette rows, or browser fallback errors.

Update all nine primitive name lists first:

1. `src/builder/include/caliper_builder/spec/spec.h` (`enum class Primitive` and `primitive_version()`).
2. `src/builder/spec/spec.cpp` (`kPrimitives[]`).
3. `src/builder/spec/common.cpp` (`slots_of()`, `options_of()`, and versioned name lists).
4. `src/builder/spec/schema/caliper-spec-v1.schema.json`.
5. `src/builder/commands/command_table.cpp`, then regenerate `command_table.json` and `docs/reference/mcp-commands.md`.
6. `src/host/builder/builder_pane_edits.cpp` (palette entries, display labels, and default slots).
7. `src/host/builder/builder_pane_layout.cpp` (palette row budget in the builder pane).
8. `src/builder/agent/caliper_agent/prompt.py` (primitive list in the agent prompt).
9. `web/src/spec/types.ts` (`Primitive` type union and payload interface).

Next, implement validation, bounded serialization, native rendering, and browser rendering:

1. Update spec decode and validation in `src/builder/spec/json_form.cpp`, `toml_form.cpp`, `validate.cpp`, and `validate_additions.cpp`.
2. Serialize bounded JSON and base64 arrays for `/v0/spec` in `src/builder/session/panel_data.cpp`.
3. Implement native data preparation in `src/host/spec_runtime/spec_prepare.cpp` and ImGui rendering in `src/host/spec_runtime/spec_runtime.cpp`.
4. Mirror layout, preparation, and Canvas 2D rendering in `web/src/spec/layout.ts`, `web/src/spec/prepare.ts`, and `web/src/spec/draw.ts`.
5. Run `python3 scripts/build_web.py` to rebuild `spec.html` and browser assets.

### Primitive Parity Tests

Every primitive requires coverage across native and browser parity suites. Add a sample panel to `src/builder/spec/tests/fixtures/every-primitive.spec.toml` and run schema and codec tests in `src/builder/spec/tests/`. Add native preparation and draw checks in `src/host/spec_runtime/tests/test_spec_prepare.cpp` and `src/host/spec_runtime/tests/test_spec_draw.cpp`, then run `web/test/draw_parity_dashboard.spec.ts`.

## Data Source Addition

Data enters Caliper through five paths: Python loaders, native C++ readers, catalog providers, live transports with telemetry feeds, and named GPU tensors. Choose the narrowest path that fits the lifetime and format of the data.

### Workspace Python Loaders

Workspace Python loaders read custom formats, PyTorch checkpoints, Arrow IPC files, and HDF5 archives with zero C++ edits. A recipe in `loaders/<id>.loader.toml` sets `reader = "python"` and points `reader.script` to a `.py` file inside the workspace. The script path forbids `..` segments, and symlinks must resolve inside the workspace rather than granted data folders.

The user script defines `def load(path, out):` with no Caliper import. Inside `load()`, the script calls `out.tensor(name, array)`, `out.table(name, rows)`, `out.warn(text)`, or `out.torch_weights(file)`. `out.torch_weights()` calls `torch.load(file, map_location="cpu", weights_only=True)`, flattens nested dicts into tensor IDs, and converts `bf16` to `f32`. Each tensor receives the catalog `warnings` entry `"loaded weights-only from a pickle file"`.

Caliper embeds `python/caliper/loader_host.py` at build time and spawns it out of process through `acp::run_process` with `python -I`. The child inherits only a scrubbed environment (`PATH`, `HOME`, `TMPDIR`, `LANG`, plus `VIRTUAL_ENV` when detected). Each run enforces `reader.timeout_s` (default 120 s, max 3,600 s), a 2 s `SIGTERM` grace window, and a 1 MiB cap per stream. `read_python_manifest()` checks `manifest.json` (max 1 MiB, depth 64, version 0) as untrusted input and rejects symlinks and multi-link files. It caps single files at 4 GiB and total files at 16 GiB, runs `check_not_pickle()`, and ingests `.npy`, Parquet, or typed-CSV outputs into `loader-outputs/<id>/run-<n>/`. Non-UI callers require explicit `RunOptions::allow_python` user approval.

### Native C++ Readers

Native C++ readers live in `src/builder/loaders/` behind `ReaderKind` (`src/builder/include/caliper_builder/loaders/readers.h`). `ReaderKind` defines 12 values: `csv`, `parquet`, `json`, `jsonl`, `arrow`, `npy`, `npz`, `safetensors`, `hdf5`, `image`, `wav`, and `python`. Tabular readers (`tabular.cpp`) create DuckDB views or tables, while `arrow` returns `loader.arrow_not_available`. Tensor readers live in `safetensors.cpp`, `npy.cpp`, `npz.cpp`, `image.cpp`, `wav.cpp`, and `hdf5.cpp`, where `hdf5` returns `loader.hdf5_not_available` because builds never fetch `libhdf5`.

Reader inference in `src/builder/loaders/inference.cpp` reads the first 16 bytes of a file and calls `sniff_format()` (`src/builder/loaders/readers.cpp`). Before any native reader opens a file, `check_not_pickle()` (`src/builder/loaders/pickle.cpp`) rejects unsafe pickle inputs with `loader.pickle_refused`. That check blocks `.pkl`, `.pickle`, `.pt`, `.pth`, `.ckpt`, and `.joblib` extensions plus protocol 2 to 5 headers (`\x80` followed by `2..5`). It also blocks zip `data.pkl` members, object-dtype `.npy`/`.npz` arrays, and protocol 0 to 1 heuristics on unknown extensions. When extension and magic bytes disagree, inference returns `loader.reader_mismatch`.

Follow these steps to add a native C++ `ReaderKind`:

1. Add the enum value in `src/builder/include/caliper_builder/loaders/readers.h`.
2. Register its name, extensions, magic bytes, and options in `src/builder/loaders/readers.cpp`.
3. Implement the reader in `src/builder/loaders/tabular.cpp` or a tensor reader declared in `tensor_readers.h`.
4. Wire dispatch inside `src/builder/loaders/store.cpp`.
5. Add magic-byte and pickle checks in `src/builder/loaders/tests/test_pickle.cpp` plus round-trip tests.

`LoaderStore::run()` (`src/builder/loaders/store.cpp`) executes every run atomically inside one DuckDB transaction. Converted or transformed tensors write to temporary files under `tensors/` and rename into `tensors/<source-name>.npy` (64-byte aligned `.npy` v1) after commit.

### Runtime Catalog Providers

Runtime catalog entries follow a closed 14-key JSON schema in `src/builder/catalog/catalog_entry.cpp`. Each source ID uses `<kind>:<name>` up to 263 bytes. `CatalogKind` (`src/builder/include/caliper_builder/catalog/catalog_entry.h`) accepts `table`, `tensor`, `live`, `feed`, `metric`, and `run`, while `recording` stays reserved and refused. Every `origin` object uses a closed key set so strict tool schemas stay closed.

A runtime provider implements both `CatalogProvider` (`list()`, `describe()`, `sample()`, `revision()` in `src/builder/include/caliper_builder/catalog/catalog.h`) and `CatalogDataSource` (`src/builder/include/caliper_builder/session/resolve.h`). `Catalog` holds up to 32 providers with no internal cache and validates every returned entry. It resolves duplicate IDs by highest priority then registration order, and caps tabular samples at 4 MiB and 1,024-byte string cells. `sample_tensor()` computes exact tensor statistics up to `2^26` elements (strided above that) and slices up to 64 per axis and 4,096 total.

Three host providers live in `src/host/catalog_providers/` and register through `register_catalog_providers()` in `catalog_providers.cpp`:

| Provider File | Class | Source Backend and Concurrency Rule |
|---|---|---|
| `src/host/catalog_providers/live_catalog.cpp` | `LiveCatalog` | Copies newest live snapshots up to 64 MiB on the frame thread during `update()` |
| `src/host/catalog_providers/feed_catalog.cpp` | `FeedCatalog` | Reads `FeedStore` rings under short per-channel mutexes from any thread |
| `src/host/catalog_providers/metrics_catalog.cpp` | `MetricsCatalog` | Refreshes `MetricsStore` series summaries on a background thread at most every 250 ms |

A new provider for a current `CatalogKind` edits three to five files under `src/host/catalog_providers/`. A new `CatalogKind` edits `catalog_entry.h`, `catalog_entry.cpp`, `spec/common.cpp`, `command_table.cpp` (plus `command_table.json`), `session/resolve.cpp`, and catalog tests.

### Live Transport and Telemetry Feeds

To add a live streaming transport on the native host, subclass `caliper_live::Source` in `src/host/live/live_source.h`. Implementations provide metadata (`label()`, `script()`, `producer_alive()`) and view updates (`sync()`). They also implement wait-free snapshot ownership (`take()`, `release_prev()`, `unclaim()`, `drew()`, `heartbeat()`) and follow the two-claim invariant (`current` and `previous`). Interactive transports override `send_event()`, `request_data_view()`, `controls()`, `control_access()`, `send_control()`, `take_control_replies()`, and `supports_interpretation()`.

To add an OS telemetry channel, register it on `FeedStore` inside `src/host/feed_provider_mac.mm` (macOS Mach, IOKit, and AppleSMC) or `src/host/feed_provider_win.cpp` (Windows Win32 and runtime-loaded `nvml.dll`). Both providers sample at 10 Hz (`kPeriodMs = 100`) into 4,096-sample rings (`kRingCapacity = 4096`) on the host steady clock. Providers enforce privilege honesty: probe each sensor at startup and never register or fabricate values for unreadable sensors.

### Named Tensor Publication

Python scripts publish GPU-resident or CPU tensors into the `live:<name>` namespace through `caliper.interp.publish()` (`python/caliper/interp/_publish.py`). Publication detaches each tensor and updates `_TENSORS` atomically under `_programs._LOCK`.

Names must match `[A-Za-z0-9_][A-Za-z0-9_.-]*` and cannot collide with parameters, buffers, `.grad` tensors, or `.act` outputs of the watched model. `INTERPRETATION_TENSORS` lists internal groups (`trace.*`, `examples.*`, `output.*`, `patch.*`) so pieces can bind them before the first trace finishes. Every group write runs inside `_publication_scope()`, which verifies a `_WatchLease` epoch and raises `interpret.watch_changed` if the watched model changed.

## TransformerLens Interpretability Layer

The interpretability layer builds on three Python libraries: `transformer-lens` (`HookedTransformer`), `circuit-tracer` (`ReplacementModel` and `TranscoderSet`), and `sae-lens` (`SAE`). All model weights, tokenizers, dictionaries, and attribution steps stay inside Python processes. The native desktop host and browser render only published tensors and bounded JSON replies.

### Staged Backend Setup

`python/caliper/interp/_backend.py` provides `load_backend()`, `Backend`, and `DictionaryView` as the unified entry point for models and dictionaries. At import time, the module sets `os.environ.setdefault("TRANSFORMERLENS_ALLOW_MPS", "1")` so TransformerLens permits Apple Silicon MPS execution. `default_device()` selects CUDA, MPS, or CPU explicitly.

`load_backend()` supports two production paths and two offline test fixtures:

| Load Path | Model Class | Dictionary Class | Staging Rule |
|---|---|---|---|
| Transcoder circuit path | `TransformerLensReplacementModel` | `TranscoderSet` | Local HF model loads with `low_cpu_mem_usage=True` and `local_files_only=True`, and transcoders use `lazy_decoder=True` |
| Standalone SAE path | `HookedTransformer` | `sae_lens.SAE` | `SAE.load_from_disk()` or `SAE.from_pretrained()` stages on `device="cpu"` before `.to(device, dtype)` |
| Offline transcoder fixture | `make_tiny_backend()` | JumpReLU `TranscoderSet` | Deterministic 2-layer `tiny-lm` (`d_model=16`, `n_features=32`, `d_vocab=128`) on CPU |
| Offline SAE fixture | `make_tiny_sae_backend()` | `StandardSAE` | Deterministic 2-layer `tiny-sae-lm` staged on CPU before device transfer |

All TransformerLens loads pass `fold_ln=False`, `center_writing_weights=False`, and `center_unembed=False` (plus `fold_value_biases=False` for standalone `HookedTransformer`) so hook coordinates match original model semantics. `DictionaryView` exposes uniform `metadata`, `encode()`, `encoder_matrix()`, and lazy `decoder_vectors()` (`_DecoderRowProxy` over `_get_decoder_vectors`) across both `TranscoderSet` (`layers.<l>.mlp_in` to `layers.<l>.mlp_out`) and `SAE` (`blocks.<l>.hook_resid_pre` or hook metadata). After each stage, `load_backend()` calls `mps_cleanup()` and checks the active `MemoryGuard`.

### Memory Admission and Guards

`python/caliper/interp/_admission.py` bounds local checkpoint loads before weight tensors enter memory. `_admit_model_load()` reads headers from 1 to 64 local `.safetensors` shards (max 4 MiB per header and 4,096 tensor entries). It verifies byte offsets against file sizes, computes float32 and device copy budgets plus a 512 MB reserve, and checks `MemoryGuard`. `_admit_model_transfer()` runs a second headroom check before moving weights off CPU.

`python/caliper/interp/_memory.py` enforces process and host memory limits through `MemoryGuard`, `BudgetMemory`, and `StopControl`. `MemoryGuard` caps total process memory at `MAX_PROCESS_GB = 40` via macOS `proc_pid_rusage` physical footprint or `rss + driver`. It also enforces `HOST_RESERVE_BYTES = 8_000_000_000` (8 GB host reserve, capped at 20 percent of RAM under default checks). On MPS, initialization calls `torch.mps.set_per_process_memory_fraction(min(1.0, 0.85 * limit / recommended))`. Checks read macOS `memory_pressure` and raise `CleanStop` when free percentage falls below 15 or stays below 20 twice in a row.

Every MPS forward pass, sweep batch, and decoder lookup runs inside `autorelease_scope()`, which pushes and pops an Objective-C autorelease pool via `libobjc.A.dylib`. Multi-batch attribution passes also enter `mps_batch_pool_scope()`, which drains Metal pools around `circuit_tracer` batch frames and synchronizes MPS after each batch. `mps_cleanup()` in `_backend.py` pairs `gc.collect()` with `torch.mps.synchronize()` and `torch.mps.empty_cache()`.

### Probe Discovery and Interventions

`python/caliper/_ablate.py` discovers intervention points through `points(model)` and installs live hooks through `InterventionExecutor`. For `HookedTransformer` models, `_tl_semantic_map()` exposes semantic probes `layers.<l>.resid_pre`, `layers.<l>.attn_out`, `layers.<l>.attn_pattern`, `layers.<l>.mlp_out`, and `layers.<l>.mlp_in` (when `cfg.use_hook_mlp_in` is true). `points()` also lists every named submodule plus attention heads (`blocks.<l>.attn#H` via `hook_z` or linear projections `out_proj`, `o_proj`, `c_proj`, `proj`). Attention pattern hooks (`attn_pattern` and `hook_pattern`) stay strictly read-only.

`InterventionExecutor` validates and executes five operations: `ablate`, `add`, `scale`, `clamp`, and `patch`, while `steer` stays reserved with `intervene.op_reserved`. Feature operations (`clamp` and `scale`) group per layer inside `_FeatureLayerGroup` (`_backend.py`) with ordered last-edit-wins semantics at shared coordinates. For `TranscoderSet`, edits project touched feature deltas (`deltas @ dec_vecs`) onto `mlp_out` or call `ReplacementModel.feature_intervention()`. For standalone `SAE` hooks, `_run_sae()` and `Backend.intervene_logits()` compute `output + (sae.decode(acts_mod) - sae.decode(acts))`. That delta form adds exact zero when no feature changes, and keeps exact identity logits with zero SAE reconstruction error.

`Output` in `python/caliper/interp/_output.py` runs clean-vs-steered comparisons and greedy continuations. `Output.compare()` evaluates clean row zero and steered row one via `interventions.rows([1])` or `Backend.intervene_logits()`. It selects the top 10 tokens and keeps both argmax winners. Then it publishes `live:output.probs`, `live:output.tokens`, and `live:output.label_text` (63 UTF-8 bytes plus zero terminator in 16 `uint32` words) atomically. `Output.generate()` produces paired 24-token greedy continuations (`max_new_tokens = 24`) for baseline and steered rows and preserves permanent model hooks.

### Corpus and Zero-Disk Feature Indexes

`python/caliper/interp/_index.py` supports offline memory-mapped corpus indexes (`FeatureIndex`) and zero-disk live scans (`LiveFeatureIndex`). Both inherit `_PromotedLabelsMixin`, which scores `W_dec @ W_U` in `LABEL_VOCAB_CHUNK = 4096` chunks to compute top promoted token labels. The mixin bounds LRU caches at `CACHE_FEATURES = 256` example entries and `LABEL_FEATURES = 512` summaries.

`FeatureIndex` resolves a folder via `FeatureIndex.resolve()` (`path`, `path/index`, or adjacent `path.parent/index`) and memory-maps five files:

- `index.json`: version 1 manifest with `dictionary_id`, `layers`, `latents`, `tokenizer_hash`, `provenance`, SHA-256 file hashes, and `index_hash`.
- `table.npy`: structured `<f8` activation and `<i8` offset array of shape `(layers, features, 16)`.
- `counts.npy`: `<u8` positive-activation counts of shape `(layers, features)`.
- `tokens.bin`: flat `<u4` corpus token ID stream.
- `documents.bin`: fixed records with 128-byte UTF-8 document IDs, token start offsets, lengths, and truncation flags.

`tools/interp/build_index.py` builds or queries `FeatureIndex` folders up to `MAX_TOKENS = 2_000_000` tokens (`context_length <= 256`, default 24 GB cap). Input sources accept `--text-jsonl`, `--local-dataset-manifest`, or FineWeb streams (`tools/interp/text_stream.py`). Builds write into `index.tmp`, replace `index` atomically on completion, and check `StopControl` (`tools/interp/stop_records.py`).

When no on-disk index exists, `LiveFeatureIndex` backs `show()`, `examples()`, and `labels()` through `Backend.top_examples()`. If `allow_online=True`, `neuronpedia_id` is set, and `CALIPER_AGENT_OFFLINE != "1"`, `top_examples()` queries `sae_lens.analysis.neuronpedia_integration.get_neuronpedia_feature()`. Otherwise it runs a bounded min-heap scan across `recent_prompts` and `DEFAULT_CORPUS` to return up to 16 centered 33-token windows (`WINDOW_TOKENS = 33`).

### Attribution Graphs, Validation, and Patching

`Tracer` and `Graph` in `python/caliper/interp/_graph.py` wrap `Backend.attribute_and_prune()` over `circuit_tracer.attribute()`. `Backend.tokenize()` caps prompts at `TOKEN_CAP = 32` tokens. After attribution completes, the backend moves the graph to CPU, calls `mps_cleanup()`, and runs `prune_graph()`. Default thresholds are `0.7` (node) and `0.9` (edge), or `0.78` and `0.93` when `show_more=True`.

`Tracer` keeps a 16-entry LRU cache keyed by prompt, active intervention signature, limits, thresholds, and label identity. `Graph.build()` allocates fixed-capacity device tensors at two tiers: `(NODE_CAP = 512, EDGE_CAP = 8192)` or `(LARGE_NODE_CAP = 8192, LARGE_EDGE_CAP = 262144)`. `Graph.publish()` atomically publishes `live:trace.counts`, `trace.node_i`, `trace.node_f`, `trace.edge_i`, `trace.edge_f`, `trace.label_text`, `trace.probs`, `trace.logit_tokens`, and `trace.logit_label_text`. `Graph.read()` serves bounded JSON pages (up to 256 nodes and 256 edges per page) from CPU lists with no GPU readbacks.

`validate_trace()` in `python/caliper/interp/_validate.py` verifies attribution faithfulness on the traced prompt and intervention state. It selects up to 10 most influential active features and zero-clamps each individually via `Backend.intervene_logits()`. For each clamp, it measures the demeaned target logit shift and inverts `output_logits_soft_cap` via `atanh` when active. Validation checks tie-corrected `spearman()` correlation (`>= 0.6`) and sign agreement (`>= 8` of 10).

`patch_sweep()` in `python/caliper/interp/_sweep.py` calls `Backend.patch_sweep()` to sweep `hook_resid_pre` across equal-length clean and corrupted prompts. Each forward pass batches at most `batch_size = 32` `(layer, position)` cells, computes normalized logit-difference recovery for `positive_token` minus `negative_token`, and publishes `live:patch.grid`.

### Wire RPC Service and Hosted Inference

`InterpretationService` (`python/caliper/interp/_service.py`) bridges wire protocol 3.2 `CONTROL` op `interpret` messages to step-boundary model execution. `python/caliper/_interpret_protocol.py` enforces version `1`, 256 KiB payloads, 4,096-byte strings, and depth 8. It allows eight methods: `feature.dictionary`, `feature.show`, `feature.examples`, `trace.run`, `trace.status`, `trace.read`, `patch.sweep`, and `trace.validate`.

The service answers `trace.status` synchronously and queues up to 32 deferred requests (`interpret.busy` when full or while a trace runs). `submit()` returns `queued` immediately on the network thread, and `step()` runs queued work on the model thread at the next checkpoint. Publication methods execute inside `_publication_scope()` watch leases so watch replacements abort stale writes with `interpret.watch_changed`. Any `CleanStop` latches failure across every queued reply.

Hosted local inference runs span `python/caliper/interp/_hosted.py` (`HostedInference`), `_hosted_resources.py` (`load_resources()`, `fixture_resources()`, `checkpoint_metadata()`), `_hosted_service.py` (`HostedService`), and `_entry.py`. `HostedInference.start()` registers `HostedService` and enables early program capabilities before deferred weight setup so viewers receive progress via `output.status` and `output.progress`. It registers interactive parameters (`prompt`, `selected_node`, `clamp`, `retrace`, `show_more`) and actions (`run`, `generate`, `reset`, `apply_clamp`). It persists `.json` checkpoints (`CHECKPOINT_FORMAT = "caliper.inference"`, max 4 MiB) and refreshes traces, output bars, examples, and 24-token generations at each step boundary.

Run the deterministic CPU fixture test suite in `tests/interp/` (19 test files, zero network downloads) after any interpretability change:

```bash
pytest -q tests/interp -m "not local_model and not gpu" --strict-markers
```
