# Model Family Addition

The interpretability runtime in Caliper Py (`python/caliper/interp/`) isolates model weights, tokenizers, sparse dictionaries, and attribution passes inside Python processes. Caliper App and Caliper Web render only published tensors and bounded JSON replies. New model families and sparse dictionary adapters plug into this layer through `Backend`, `DictionaryView`, memory admission, probe discovery, feature indexes, attribution graphs, and wire RPC.

## Model and Dictionary Adapters

`python/caliper/interp/_backend.py` provides `load_backend()`, `Backend`, and `DictionaryView` as the unified entry point over `transformer-lens`, `circuit-tracer`, and `sae-lens`. At import time, the module sets `os.environ.setdefault("TRANSFORMERLENS_ALLOW_MPS", "1")` so TransformerLens permits Apple Silicon MPS execution. `default_device()` selects CUDA, MPS, or CPU explicitly.

`load_backend()` currently supports two model families, two sparse dictionary adapters, and two offline CPU test fixtures:

| Load Path | Model Class | Dictionary Class | Staging Rule |
|---|---|---|---|
| Transcoder circuit path | `TransformerLensReplacementModel` | `TranscoderSet` | Local HF model loads with `low_cpu_mem_usage=True` and `local_files_only=True`, and transcoders use `lazy_decoder=True` |
| Standalone SAE path | `HookedTransformer` | `sae_lens.SAE` | `SAE.load_from_disk()` or `SAE.from_pretrained()` stages on `device="cpu"` before `.to(device, dtype)` |
| Offline transcoder fixture | `make_tiny_backend()` | JumpReLU `TranscoderSet` | Deterministic 2-layer `tiny-lm` (`d_model=16`, `n_features=32`, `d_vocab=128`) on CPU |
| Offline SAE fixture | `make_tiny_sae_backend()` | `StandardSAE` | Deterministic 2-layer `tiny-sae-lm` staged on CPU before device transfer |

All TransformerLens loads pass `fold_ln=False`, `center_writing_weights=False`, and `center_unembed=False` (plus `fold_value_biases=False` for standalone `HookedTransformer`). Those flags keep hook coordinates aligned with original model semantics. `DictionaryView` exposes uniform `metadata`, `encode()`, `encoder_matrix()`, and lazy `decoder_vectors()` (`_DecoderRowProxy` over `_get_decoder_vectors`) across both `TranscoderSet` (`layers.<l>.mlp_in` to `layers.<l>.mlp_out`) and `SAE` (`blocks.<l>.hook_resid_pre` or hook metadata). After each load stage, `load_backend()` calls `mps_cleanup()` and checks the active `MemoryGuard`.

Follow these steps to add a model family or dictionary adapter:

1. Add a load path in `load_backend()` (`python/caliper/interp/_backend.py`) with staged CPU load and `MemoryGuard` checks.
2. Wrap the new dictionary in `DictionaryView` with `metadata`, `encode()`, `encoder_matrix()`, and lazy `decoder_vectors()`.
3. Register semantic probe names and intervention delta paths in `python/caliper/_ablate.py` and `Backend.intervene_logits()`.
4. Add an offline CPU fixture beside `make_tiny_backend()` and `make_tiny_sae_backend()` in `python/caliper/interp/_backend.py`.
5. Add deterministic CPU tests under `tests/interp/` with zero network downloads.

## Memory Admission and Guards

`python/caliper/interp/_admission.py` bounds local checkpoint loads before weight tensors enter memory. `_admit_model_load()` reads headers from 1 to 64 local `.safetensors` shards (max 4 MiB per header and 4,096 tensor entries). It verifies byte offsets against file sizes, computes float32 and device copy budgets plus a 512 MB reserve, and checks `MemoryGuard`. `_admit_model_transfer()` runs a second headroom check before it moves weights off CPU.

`python/caliper/interp/_memory.py` enforces process and host memory limits through `MemoryGuard`, `BudgetMemory`, and `StopControl`. `MemoryGuard` caps total process memory at `MAX_PROCESS_GB = 40` via macOS `proc_pid_rusage` physical footprint or `rss + driver`. It also enforces `HOST_RESERVE_BYTES = 8_000_000_000` (8 GB host reserve, capped at 20 percent of RAM under default checks). On MPS, initialization calls `torch.mps.set_per_process_memory_fraction(min(1.0, 0.85 * limit / recommended))`. Checks read macOS `memory_pressure` and raise `CleanStop` when free percentage falls below 15 or stays below 20 twice in a row.

Every MPS forward pass, sweep batch, and decoder lookup runs inside `autorelease_scope()`, which pushes and pops an Objective-C autorelease pool via `libobjc.A.dylib`. Multi-batch attribution passes also enter `mps_batch_pool_scope()`, which drains Metal pools around `circuit_tracer` batch frames and synchronizes MPS after each batch. `mps_cleanup()` in `python/caliper/interp/_backend.py` pairs `gc.collect()` with `torch.mps.synchronize()` and `torch.mps.empty_cache()`.

## Probe Discovery and Interventions

`python/caliper/_ablate.py` discovers intervention points through `points(model)` and installs live hooks through `InterventionExecutor`. For `HookedTransformer` models, `_tl_semantic_map()` exposes semantic probes `layers.<l>.resid_pre`, `layers.<l>.attn_out`, `layers.<l>.attn_pattern`, `layers.<l>.mlp_out`, and `layers.<l>.mlp_in` (when `cfg.use_hook_mlp_in` is true). `points()` also lists every named submodule plus attention heads (`blocks.<l>.attn#H` via `hook_z` or linear projections `out_proj`, `o_proj`, `c_proj`, `proj`). Attention pattern hooks (`attn_pattern` and `hook_pattern`) stay strictly read-only.

`InterventionExecutor` validates and executes five operations: `ablate`, `add`, `scale`, `clamp`, and `patch`, while `steer` stays reserved with `intervene.op_reserved`. Feature operations (`clamp` and `scale`) group per layer inside `_FeatureLayerGroup` (`python/caliper/interp/_backend.py`) with ordered last-edit-wins semantics at shared coordinates. For `TranscoderSet`, edits project touched feature deltas (`deltas @ dec_vecs`) onto `mlp_out` or call `ReplacementModel.feature_intervention()`. For standalone `SAE` hooks, `_run_sae()` and `Backend.intervene_logits()` compute `output + (sae.decode(acts_mod) - sae.decode(acts))`. That delta form adds exact zero when no feature changes, and keeps exact identity logits with zero SAE reconstruction error.

`Output` in `python/caliper/interp/_output.py` runs clean-versus-steered comparisons and greedy continuations. `Output.compare()` evaluates clean row zero and steered row one via `interventions.rows([1])` or `Backend.intervene_logits()`. It selects the top 10 tokens and keeps both argmax winners. Then it publishes `live:output.probs`, `live:output.tokens`, and `live:output.label_text` (63 UTF-8 bytes plus zero terminator in 16 `uint32` words) atomically. `Output.generate()` produces paired 24-token greedy continuations (`max_new_tokens = 24`) for baseline and steered rows and preserves permanent model hooks.

## Feature Indexes

`python/caliper/interp/_index.py` supports offline memory-mapped corpus indexes (`FeatureIndex`) and zero-disk live scans (`LiveFeatureIndex`). Both inherit `_PromotedLabelsMixin`, which scores `W_dec @ W_U` in `LABEL_VOCAB_CHUNK = 4096` chunks to compute top promoted token labels. The mixin bounds LRU caches at `CACHE_FEATURES = 256` example entries and `LABEL_FEATURES = 512` summaries.

`FeatureIndex` resolves a folder via `FeatureIndex.resolve()` (`path`, `path/index`, or adjacent `path.parent/index`) and memory-maps five files:

- `index.json`: version 1 manifest with `dictionary_id`, `layers`, `latents`, `tokenizer_hash`, `provenance`, SHA-256 file hashes, and `index_hash`.
- `table.npy`: structured `<f8` activation and `<i8` offset array of shape `(layers, features, 16)`.
- `counts.npy`: `<u8` positive-activation counts of shape `(layers, features)`.
- `tokens.bin`: flat `<u4` corpus token ID stream.
- `documents.bin`: fixed records with 128-byte UTF-8 document IDs, token start offsets, lengths, and truncation flags.

`tools/interp/build_index.py` builds or queries `FeatureIndex` folders up to `MAX_TOKENS = 2_000_000` tokens (`context_length <= 256`, default 24 GB cap). Input sources accept `--text-jsonl`, `--local-dataset-manifest`, or FineWeb streams (`tools/interp/text_stream.py`). Builds write into `index.tmp`, replace `index` atomically on completion, and check `StopControl` (`tools/interp/stop_records.py`).

When no on-disk index exists, `LiveFeatureIndex` backs `show()`, `examples()`, and `labels()` through `Backend.top_examples()`. If `allow_online=True`, `neuronpedia_id` is set, and `CALIPER_AGENT_OFFLINE != "1"`, `top_examples()` queries `sae_lens.analysis.neuronpedia_integration.get_neuronpedia_feature()`. Otherwise it runs a bounded min-heap scan across `recent_prompts` and `DEFAULT_CORPUS` to return up to 16 centered 33-token windows (`WINDOW_TOKENS = 33`).

## Attribution Graphs and Patching

`Tracer` and `Graph` in `python/caliper/interp/_graph.py` wrap `Backend.attribute_and_prune()` over `circuit_tracer.attribute()`. `Backend.tokenize()` caps prompts at `TOKEN_CAP = 32` tokens. After attribution completes, the backend moves the graph to CPU, calls `mps_cleanup()`, and runs `prune_graph()`. Default thresholds are `0.7` (node) and `0.9` (edge), or `0.78` and `0.93` when `show_more=True`.

`Tracer` keeps a 16-entry LRU cache keyed by prompt, active intervention signature, limits, thresholds, and label identity. `Graph.build()` allocates fixed-capacity device tensors at two tiers: `(NODE_CAP = 512, EDGE_CAP = 8192)` or `(LARGE_NODE_CAP = 8192, LARGE_EDGE_CAP = 262144)`. `Graph.publish()` atomically publishes `live:trace.counts`, `trace.node_i`, `trace.node_f`, `trace.edge_i`, `trace.edge_f`, `trace.label_text`, `trace.probs`, `trace.logit_tokens`, and `trace.logit_label_text`. `Graph.read()` serves bounded JSON pages (up to 256 nodes and 256 edges per page) from CPU lists with no GPU readbacks.

`validate_trace()` in `python/caliper/interp/_validate.py` verifies attribution faithfulness on the traced prompt and intervention state. It selects up to 10 most influential active features and zero-clamps each individually via `Backend.intervene_logits()`. For each clamp, it measures the demeaned target logit shift and inverts `output_logits_soft_cap` via `atanh` when active. Validation checks tie-corrected `spearman()` correlation (`>= 0.6`) and sign agreement (`>= 8` of 10).

`patch_sweep()` in `python/caliper/interp/_sweep.py` calls `Backend.patch_sweep()` to sweep `hook_resid_pre` across equal-length clean and corrupted prompts. Each forward pass batches at most `batch_size = 32` `(layer, position)` cells, computes normalized logit-difference recovery for `positive_token` minus `negative_token`, and publishes `live:patch.grid`.

## Wire RPC and Hosted Inference

`InterpretationService` (`python/caliper/interp/_service.py`) bridges the Caliper Net wire protocol (version 3.2) `CONTROL` op `interpret` messages to step-boundary model execution. `python/caliper/_interpret_protocol.py` enforces version `1`, 256 KiB payloads, 4,096-byte strings, and depth 8. It allows eight methods: `feature.dictionary`, `feature.show`, `feature.examples`, `trace.run`, `trace.status`, `trace.read`, `patch.sweep`, and `trace.validate`.

The service answers `trace.status` synchronously and queues up to 32 deferred requests (`interpret.busy` when full or while a trace runs). `submit()` returns `queued` immediately on the network thread, and `step()` runs queued work on the model thread at the next checkpoint. Publication methods execute inside `_publication_scope()` watch leases so watch replacements abort stale writes with `interpret.watch_changed`. Any `CleanStop` latches failure across every queued reply.

Hosted local inference runs span `python/caliper/interp/_hosted.py` (`HostedInference`), `_hosted_resources.py` (`load_resources()`, `fixture_resources()`, `checkpoint_metadata()`), `_hosted_service.py` (`HostedService`), and `_entry.py`. `HostedInference.start()` registers `HostedService` and enables early program capabilities before deferred weight setup so viewers receive progress via `output.status` and `output.progress`. It registers interactive parameters (`prompt`, `selected_node`, `clamp`, `retrace`, `show_more`) and actions (`run`, `generate`, `reset`, `apply_clamp`). It persists `.json` checkpoints (`CHECKPOINT_FORMAT = "caliper.inference"`, max 4 MiB) and refreshes traces, output bars, examples, and 24-token generations at each step boundary.

Run the deterministic CPU fixture test suite in `tests/interp/` (19 test files, zero network downloads) after any model family or interpretability change:

```bash
pytest -q tests/interp -m "not local_model and not gpu" --strict-markers
```
