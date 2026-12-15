---
kind: procedure
---

# Model Interpretability

The `caliper.interp` subpackage in Caliper Py connects live tensor publication, attribution graphs, feature inspection, logit steering, and activation patches to `transformer-lens`, `circuit-tracer`, and `sae-lens`. Install the `caliper[interp]` extra as [Installation](../introduction/installation.md) describes, and read [Interpretability Layer](interpretability-layer.md) for the underlying architecture and tensor schemas.

## Backend and Dictionary Setup

If you import `caliper.interp` without `caliper[interp]` installed, Python raises `ModuleNotFoundError` and instructs you to install `caliper[interp]`.

Call `load_backend()` with any `transformer-lens` model name such as `"gpt2-small"` and a compatible sparse autoencoder (`sae-lens` release plus `sae_id`) or transcoder directory. Pass `model_ref="tiny-lm"` for offline testing without downloads:

```python
import caliper
from caliper.interp import load_backend

backend = load_backend(
    "gpt2-small",
    "gpt2-small-res-jb",
    sae_id="blocks.8.hook_resid_pre",
)
caliper.watch(backend.model, activations=False, groups=False)
print(backend.dictionary.metadata)
```

`backend.dictionary` returns a `DictionaryView` with uniform `metadata`, `encode(layer, x)`, and lazy `decoder_vectors(layer, ids)`. By default, `caliper.interp` selects `cuda` on Linux and other machines when CUDA is available. On Apple Silicon, it sets `TRANSFORMERLENS_ALLOW_MPS=1` and selects `mps`, and falls back to `cpu` when neither GPU exists.

`MemoryGuard` enforces machine-derived memory budgets during indexing, tracing, and sweeps ([Interpretability Memory Budgets](../development/platform-and-memory.md#interpretability-memory-budgets)). On integrated CUDA GPUs such as NVIDIA GB10, Linux probes `libcuda.so.1` and applies one shared budget. That budget caps combined process RSS and CUDA allocations at 80 percent of physical RAM after cgroup `memory.max`.

## Feature Examples and Indexes

Use `LiveFeatureIndex(backend)` to inspect feature summaries and ranked 33-token activation windows in memory with zero disk setup:

```python
from caliper.interp import LiveFeatureIndex

index = LiveFeatureIndex(backend)
summary = index.show(layer=8, feature=42)
windows = index.examples(layer=8, feature=42, limit=8)
```

When a prebuilt disk index exists, resolve it from the dictionary folder with `FeatureIndex.resolve()` and open a read-only memory-mapped `FeatureIndex`:

```python
from caliper.interp import FeatureIndex

index_dir = FeatureIndex.resolve("/path/to/dictionary")
if index_dir is not None:
    index = FeatureIndex(
        index_dir,
        model=backend.model,
        tokenizer=backend.tokenizer,
        dictionary=backend.dictionary,
    )
```

Build a new disk index inside `<dictionary>/index` from a JSONL corpus with `python -m tools.interp.build_index --model <model> --dictionary <dir> --text-jsonl <corpus.jsonl>`. Both index classes publish top windows to `live:examples.*` for `token_strip@1` ([Example Panel Bindings](../agents/interpretation.md#example-panel-bindings)).

## Attribution Tracing

Create a `Tracer` over the loaded model, tokenizer, and dictionary, then call `.trace(prompt)` to prune and publish the circuit tensors under `live:trace.*`:

```python
from caliper.interp import Tracer

tracer = Tracer(
    backend.model,
    backend.tokenizer,
    backend.dictionary,
    backend=backend,
    index=index,
)
graph = tracer.trace("The capital of France is")
caliper.step()
```

Prompts accept up to 32 tokens including BOS, and `show_more=True` relaxes pruning thresholds from `(0.7, 0.9)` to `(0.78, 0.93)`. Calling `caliper.step()` once after a standalone trace lets derive programs and `attribution_graph@1` consume the published `live:trace.*` tensors.

## Clean Versus Steered Outputs

Bind the backend to the active intervention service and call `Output.compare()` to publish baseline and steered top-10 next-token probabilities into `live:output.*` for `logit_bars@1`:

```python
from caliper._controls import CONTROLS
from caliper.interp._output import Output

interventions = CONTROLS.intervention_service
interventions.configure(dictionary=backend.dictionary, tokenizer=backend.tokenizer, backend=backend)
output = Output(backend, interventions)

comparison = output.compare("The capital of France is")
continuation = output.generate("The capital of France is")
```

`Output.compare()` evaluates clean row 0 against intervened row 1 without modifying permanent model weights. `Output.generate()` produces 24 greedy baseline tokens alongside 24 greedy steered tokens.

## Activation Patch Sweeps

Run `patch_sweep()` across all `(layer, position)` `hook_resid_pre` cells for two equal-length prompts (within the 32-token cap) to publish normalized recovery into `live:patch.grid` for `heat_grid@1`:

```python
from caliper.interp import patch_sweep

pos_id = backend.tokenizer.encode(" Paris", add_special_tokens=False)[0]
neg_id = backend.tokenizer.encode(" Rome", add_special_tokens=False)[0]
result = patch_sweep(
    backend,
    interventions,
    clean_prompt="The capital of France is",
    corrupted_prompt="The capital of Italy is",
    metric={"positive_token": pos_id, "negative_token": neg_id},
)
```

The sweep batches up to 32 cells per forward pass and returns clean, corrupted, and per-cell recovery scores alongside the `live:patch.grid` binding. [Interpretability Calls](interpretability-calls.md) lists generated `caliper.interp` call signatures, and [Interpretation Tools](../agents/interpretation.md) lists Caliper MCP tool schemas and refusal codes.
