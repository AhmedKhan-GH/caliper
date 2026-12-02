---
kind: concept
---

# Interpretability Layer

The `caliper.interp` subpackage in Caliper Py connects live tensors, GPU pieces, and controls over the Caliper Net wire protocol version 3.2 to `transformer-lens`, `circuit-tracer`, and `sae-lens`. Models, transcoders, and sparse autoencoders stay inside the Python process on the compute device. Caliper App and Caliper Web render attribution graphs, feature examples, next-token bars, and activation patch grids.

```mermaid
flowchart TB
    backend["Backend (HookedTransformer / ReplacementModel)"]
    dict["DictionaryView (TranscoderSet / SAE)"]
    index["FeatureIndex / LiveFeatureIndex"]
    tracer["Tracer and Graph"]
    output["Output (Clean vs Steered)"]
    sweep["patch_sweep"]
    service["InterpretationService / HostedInference"]

    backend --> dict
    backend --> tracer
    dict --> tracer
    dict --> index
    backend --> output
    backend --> sweep
    tracer -->|live:trace.*| service
    index -->|live:examples.*| service
    output -->|live:output.*| service
    sweep -->|live:patch.grid| service
```

Every component publishes fixed-layout tensors into the live catalog so Instruments and pieces update without copying model weights across processes.

## Backends and Dictionaries

`caliper.interp.load_backend(model_ref, dictionary_ref=None, *, sae_id=None, device=None, dtype=None)` builds a staged `Backend` over `transformer-lens`, `circuit-tracer`, and `sae-lens`. On Apple Silicon, `caliper.interp` sets `TRANSFORMERLENS_ALLOW_MPS=1` and selects `mps` automatically when available. `Backend` disables weight folding and centering so forward logits match reference model outputs.

Two model paths share one uniform interface:

- **Transcoder path:** When `dictionary_ref` names a transcoder hub alias, a `TranscoderSet`, or a local transcoder directory, `load_backend` builds a staged `TransformerLensReplacementModel`.
- **Sparse autoencoder path:** When `dictionary_ref` names a `sae-lens` release with `sae_id` or a local SAE directory, `load_backend` loads a `HookedTransformer`. It then stages the `SAE` on CPU before moving it to the target device.

For offline tests without downloads, `load_backend("tiny-lm")`, `make_tiny_backend()`, and `make_tiny_sae_backend()` build deterministic two-layer models and dictionaries in memory.

`backend.dictionary` wraps either a `TranscoderSet` or an `SAE` behind `DictionaryView`. That wrapper provides uniform `metadata` (layer count, latent width, kind, dictionary ID), `encode(layer, x)` for latent activations, and lazy `decoder_vectors(layer, ids)` lookup so full decoder matrices never materialize unnecessarily.

## Feature Indexes

Caliper resolves feature summaries, promoted tokens, and ranked 33-token activation windows through two interchangeable index classes:

- **`FeatureIndex`:** Memory-maps a prebuilt disk index (`index.json`, `table.npy`, `counts.npy`, `tokens.bin`, and `documents.bin`) in read-only mode. It validates dimensions against `dictionary.metadata` and serves `show()` and `examples()` with zero model forward passes. `FeatureIndex.resolve(path)` checks an explicit index directory, a nested `<dictionary>/index` folder, and a local sibling `<dictionary>/../index` folder in that order.
- **`LiveFeatureIndex`:** Runs with zero disk index. When `allow_online=True` and `SAE.cfg.metadata` provides a `neuronpedia_id`, it fetches Neuronpedia feature summaries. Offline or on unindexed transcoders, it scans recorded prompts with a bounded min-heap, zeros BOS positions, and ranks up to 16 top 33-token windows in memory.

Both classes publish up to 16 ranked windows into the five `live:examples.*` tensors bound by `token_strip@1` ([Example Panel Bindings](../agents/interpretation.md#example-panel-bindings)).

## Attribution Graphs and Publication

`Tracer(model, tokenizer, dictionary, backend=backend)` computes pruned attribution circuits for prompts up to 32 tokens (including BOS, with longer inputs refused rather than truncated). `Tracer.trace(prompt)` runs `circuit_tracer.attribute`, moves graph data to CPU, runs `prune_graph`, and wraps the result in a `Graph`. Default thresholds keep up to 10 logit targets (`desired_logit_prob=0.95`), up to 5,000 feature targets, `node_threshold=0.7`, and `edge_threshold=0.9`. Passing `show_more=True` relaxes pruning to `0.78` and `0.93`. `Tracer` maintains a 16-entry cache keyed by prompt, active interventions, thresholds, and label index identity.

`Graph.publish()` writes fixed-capacity device tensors under `live:trace.*` via `caliper.interp.publish(name, tensor)`:

| Source | Type | Shape | Contents |
|---|---|---|---|
| `live:trace.counts` | `int32` | `(4,)` | Node count, edge count, token count, layer count |
| `live:trace.node_i` | `int32` | `(N, 4)` | Node kind (`0` token, `1` feature, `2` error, `3` logit), layer, position, feature or token ID |
| `live:trace.node_f` | `float32` | `(N, 4)` | Activation, influence, top-logit effect, reserved |
| `live:trace.edge_i` | `int32` | `(E, 2)` | Source row, target row |
| `live:trace.edge_f` | `float32` | `(E, 2)` | Edge weight, normalized weight |
| `live:trace.label_text` | `uint32` | `(32 + N, 16)` | Packed UTF-8 prompt and node labels |

Graphs up to 512 nodes and 8,192 edges use `(512, 8192)` tensor capacities, and larger graphs up to 8,192 nodes and 262,144 edges use `(8192, 262144)`. Every publication binds to the current `caliper.watch()` lease. If the watched model changes mid-request, publication refuses atomically with `interpret.watch_changed` so viewers never observe mixed tensor groups.

## Steered Outputs and Patching

`Output(backend, interventions)` evaluates clean versus steered next-token distributions and greedy continuations without mutating permanent replacement hooks. On a `ReplacementModel`, pure feature `clamp` and `scale` edits call `ReplacementModel.feature_intervention` directly. On a standalone `HookedTransformer` with an `SAE`, edits run in delta form (`x + (sae.decode(modified) - sae.decode(base))`) so zero-edit baselines match exact logits.

`Output.compare(prompt)` publishes the top 10 next tokens into `live:output.probs` `(2, 10)`, `live:output.tokens` `(10,)`, and `live:output.label_text` `(10, 16)` for `logit_bars@1`. `Output.generate(prompt)` generates 24 greedy baseline tokens alongside 24 greedy steered tokens.

`caliper.interp.patch_sweep(backend, interventions, clean_prompt=..., corrupted_prompt=..., metric=...)` runs a batched `hook_resid_pre` activation patching sweep across every `(layer, position)` cell. Clean and corrupted prompts must share equal token lengths within the 32-token cap, and `metric` names two distinct vocabulary IDs (`positive_token` and `negative_token`). Each forward pass evaluates up to 32 cells, and normalized recovery publishes as `live:patch.grid` `(layers, positions)` for `heat_grid@1`.

## Service and Hosted Inference

`InterpretationService` exposes attribution traces, feature inspection, output comparison, and patch sweeps through `interpretation` controls over the Caliper Net wire protocol version 3.2. Network threads validate requests and push them onto a bounded 32-item queue without running PyTorch code. At each `caliper.step()` boundary, the run thread executes queued requests, updates status, and replies with structured JSON or refusal codes.

`HostedInference` (`python/caliper/interp/_hosted.py`, launched by `ModelRunner` via `python/caliper/interp/_entry.py`) wraps one `Backend`, `FeatureIndex` or `LiveFeatureIndex`, `Tracer`, `Output`, `InterpretationService`, live parameters, and `.json` run checkpoints into an interactive managed inference session. `MemoryGuard` derives its budget from the active device and host RAM, shrinks caches on warning memory pressure, and stops cleanly with `CleanStop` on critical pressure before out-of-memory kills occur. Tool schemas and paging rules are in [Interpretation Tools](../agents/interpretation.md).
