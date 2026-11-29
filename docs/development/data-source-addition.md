# Data Source Addition

Data enters Caliper through five paths: Python loaders, native C++ readers, catalog providers, live transports with telemetry feeds, and named GPU tensors. Choose the narrowest path that fits the lifetime and format of the data.

## Workspace Python Loaders

Workspace Python loaders read custom formats, PyTorch checkpoints, Arrow IPC files, and HDF5 archives with zero C++ edits. A recipe in `loaders/<id>.loader.toml` sets `reader = "python"` and points `reader.script` to a `.py` file inside the workspace. The script path forbids `..` segments, and symlinks must resolve inside the workspace rather than granted data folders.

The user script defines `def load(path, out):` with no Caliper import. Inside `load()`, the script calls `out.tensor(name, array)`, `out.table(name, rows)`, `out.warn(text)`, or `out.torch_weights(file)`. `out.torch_weights()` calls `torch.load(file, map_location="cpu", weights_only=True)`, flattens nested dicts into tensor IDs, and converts `bf16` to `f32`. Each tensor receives the catalog `warnings` entry `"loaded weights-only from a pickle file"`.

Caliper embeds `python/caliper/loader_host.py` at build time and spawns it out of process through `acp::run_process` with `python -I`. The child inherits only a scrubbed environment (`PATH`, `HOME`, `TMPDIR`, `LANG`, plus `VIRTUAL_ENV` when detected). Each run enforces `reader.timeout_s` (default 120 s, max 3,600 s), a 2 s `SIGTERM` grace window, and a 1 MiB cap per stream. `read_python_manifest()` checks `manifest.json` (max 1 MiB, depth 64, version 0) as untrusted input and rejects symlinks and multi-link files. It caps single files at 4 GiB and total files at 16 GiB, runs `check_not_pickle()`, and ingests `.npy`, Parquet, or typed-CSV outputs into `loader-outputs/<id>/run-<n>/`. Non-UI callers require explicit `RunOptions::allow_python` user approval.

## Native C++ Readers

Native C++ readers live in `src/builder/loaders/` behind `ReaderKind` (`src/builder/include/caliper_builder/loaders/readers.h`). `ReaderKind` defines 12 values: `csv`, `parquet`, `json`, `jsonl`, `arrow`, `npy`, `npz`, `safetensors`, `hdf5`, `image`, `wav`, and `python`. Tabular readers (`src/builder/loaders/tabular.cpp`) create DuckDB views or tables, while `arrow` returns `loader.arrow_not_available`. Tensor readers live in `src/builder/loaders/safetensors.cpp`, `npy.cpp`, `npz.cpp`, `image.cpp`, `wav.cpp`, and `hdf5.cpp`, where `hdf5` returns `loader.hdf5_not_available` because builds never fetch `libhdf5`.

Reader inference in `src/builder/loaders/inference.cpp` reads the first 16 bytes of a file and calls `sniff_format()` (`src/builder/loaders/readers.cpp`). Before any native reader opens a file, `check_not_pickle()` (`src/builder/loaders/pickle.cpp`) rejects unsafe pickle inputs with `loader.pickle_refused`. That check blocks `.pkl`, `.pickle`, `.pt`, `.pth`, `.ckpt`, and `.joblib` extensions plus protocol 2 to 5 headers (`\x80` followed by `2..5`). It also blocks zip `data.pkl` members, object-dtype `.npy` or `.npz` arrays, and protocol 0 to 1 heuristics on unknown extensions. When extension and magic bytes disagree, inference returns `loader.reader_mismatch`.

Follow these steps to add a native C++ `ReaderKind`:

1. Add the enum value in `src/builder/include/caliper_builder/loaders/readers.h`.
2. Register its name, extensions, magic bytes, and options in `src/builder/loaders/readers.cpp`.
3. Implement the reader in `src/builder/loaders/tabular.cpp` or in a tensor reader declared in `src/builder/include/caliper_builder/loaders/tensor_readers.h`.
4. Wire dispatch inside `src/builder/loaders/store.cpp`.
5. Add magic-byte and pickle checks in `src/builder/loaders/tests/test_pickle.cpp` plus round-trip tests.

`LoaderStore::run()` (`src/builder/loaders/store.cpp`) executes every run atomically inside one DuckDB transaction. Converted or transformed tensors write to temporary files under `tensors/` and rename into `tensors/<source-name>.npy` (64-byte aligned `.npy` v1) after commit.

## Runtime Catalog Providers

Runtime catalog entries follow a closed 14-key JSON schema in `src/builder/catalog/catalog_entry.cpp`. Each source ID uses `<kind>:<name>` up to 263 bytes. `CatalogKind` (`src/builder/include/caliper_builder/catalog/catalog_entry.h`) accepts `table`, `tensor`, `live`, `feed`, `metric`, and `run`, while `recording` stays reserved and refused. Every `origin` object uses a closed key set to keep strict tool schemas closed.

A runtime provider implements both `CatalogProvider` (`list()`, `describe()`, `sample()`, `revision()` in `src/builder/include/caliper_builder/catalog/catalog.h`) and `CatalogDataSource` (`src/builder/include/caliper_builder/session/resolve.h`). `Catalog` holds up to 32 providers with no internal cache and validates every returned entry. It resolves duplicate IDs by highest priority then registration order, and caps tabular samples at 4 MiB and 1,024-byte string cells. `sample_tensor()` computes exact tensor statistics up to `2^26` elements (strided above that) and slices up to 64 per axis and 4,096 total.

Three host providers live in `src/host/catalog_providers/` and register through `register_catalog_providers()` in `src/host/catalog_providers/catalog_providers.cpp`:

| Provider File | Class | Source Backend and Concurrency Rule |
|---|---|---|
| `src/host/catalog_providers/live_catalog.cpp` | `LiveCatalog` | Copies newest live snapshots up to 64 MiB on the frame thread during `update()` |
| `src/host/catalog_providers/feed_catalog.cpp` | `FeedCatalog` | Reads `FeedStore` rings under short per-channel mutexes from any thread |
| `src/host/catalog_providers/metrics_catalog.cpp` | `MetricsCatalog` | Refreshes `MetricsStore` series summaries on a background thread at most every 250 ms |

A new provider for an existing `CatalogKind` edits three to five files under `src/host/catalog_providers/`. A new `CatalogKind` edits `src/builder/include/caliper_builder/catalog/catalog_entry.h`, `src/builder/catalog/catalog_entry.cpp`, `src/builder/blueprint/common.cpp`, `src/builder/commands/command_table.cpp` (plus `src/builder/commands/command_table.json`), `src/builder/session/resolve.cpp`, and catalog tests.

## Live Transport and Telemetry Feeds

To add a live streaming transport in Caliper App, subclass `caliper_live::Source` in `src/host/live/live_source.h`. Implementations provide metadata (`label()`, `script()`, `producer_alive()`) and view updates (`sync()`). They also implement wait-free snapshot ownership (`take()`, `release_prev()`, `unclaim()`, `drew()`, `heartbeat()`) and follow the two-claim invariant (`current` and `previous`). Interactive transports override `send_event()`, `request_data_view()`, `controls()`, `control_access()`, `send_control()`, `take_control_replies()`, and `supports_interpretation()`.

To add an OS telemetry channel, register it on `FeedStore` inside `src/host/feed_provider_mac.mm` (macOS Mach, IOKit, and AppleSMC) or `src/host/feed_provider_win.cpp` (Windows Win32 and runtime-loaded `nvml.dll`). Both providers sample at 10 Hz (`kPeriodMs = 100`) into 4,096-sample rings (`kRingCapacity = 4096`) on the system steady clock. Providers enforce privilege honesty: probe each sensor at startup and never register or fabricate values for unreadable sensors.

## Named Tensor Publication

Caliper Python scripts publish GPU-resident or CPU tensors into the `live:<name>` namespace through `caliper.interp.publish()` (`python/caliper/interp/_publish.py`). Publication detaches each tensor and updates `_TENSORS` atomically under `_programs._LOCK`.

Names must match `[A-Za-z0-9_][A-Za-z0-9_.-]*` and cannot collide with parameters, buffers, `.grad` tensors, or `.act` outputs of the watched model. `INTERPRETATION_TENSORS` lists internal groups (`trace.*`, `examples.*`, `output.*`, `patch.*`) so pieces can bind them before the first trace finishes. Every group write runs inside `_publication_scope()`, which verifies a `_WatchLease` epoch and raises `interpret.watch_changed` if the watched model changed.
