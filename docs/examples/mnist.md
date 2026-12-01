# MNIST

This example trains the published MNIST convolutional network from PyTorch and inspects live representations across desktop, browser, notebook, and agent workflows. For the C++ instrument that trains the same network with LibTorch, see [MNIST Example](../instruments/mnist-example.md).

## Question and Model

This example answers two concrete questions during a live run. First, how do first-layer edge detectors, hidden-layer digit clusters, and class boundaries emerge over 14 training epochs? Second, how does ablation of one first-layer convolutional filter shift per-digit accuracy and misclassified test digits?

The model, optimizer, schedule, and pixel normalization follow the official PyTorch MNIST example (`pytorch/examples/mnist/main.py`). `Net` stacks two `3x3` convolutions (`conv1` with 32 filters and `conv2` with 64 filters), max pooling, and dropout. Two linear layers follow: a 128-unit `fc1` layer and a 10-class `fc2` output. Training runs for 14 epochs with Adadelta (`lr=1.0`), `StepLR` (`gamma=0.7`), and normalization constants `0.1307` and `0.3081`.

To keep representations comparable across epochs, the script evaluates one fixed probe batch of 512 test digits every `--probe-every` steps (default `10`). On each probe step, `caliper._publish` exposes three script-side GPU program inputs: `live:probe.images` (`[512, 28, 28]` `f32` in `[0, 1]`), `live:probe.labels` (`[512]` `u32` class indices `0..9`), and `live:probe.logits` (`[512, 10]` `f32` `fc2` logits). Item `0` of that batch drives the `conv1.act` feature-map mosaic, and a fixed orthonormal `(128, 3)` matrix projects `fc1` activations into `embedding`. Pass `--watch-activations` when filter interventions are needed, and pass `--lr 0.1 --probe-every 2` when gradual early class separation across steps is needed.

## Recorded Run

This Caliper Web replay loads `examples/mnist/recording/recording.calrec`, the first epoch of a training run recorded at every step, and renders inside the browser with WebGPU. Play advances from random weights one step per frame, and Reset returns every view to the first step. A browser without WebGPU shows a static screenshot with a notice that gives the reason.

<div>
<script type="module" src="../../assets/caliper-replay/caliper-replay.js"></script>
<caliper-replay
  src="../../assets/caliper-replay/mnist/recording.calrec"
  views="conv1.act,embedding,loss,accuracy,conv1.filters,fc1.weight.hist"
  wasm-base="../../assets/caliper-replay/wasm/"
  fallback="../../assets/caliper-replay/mnist/fallback.png"
  height="260"
></caliper-replay>
</div>

## Execution Modes

Install Caliper App and Caliper Python with `caliper[examples]` (plus `caliper[notebook]` for JupyterLab) on [Installation](../introduction/installation.md) first. The script downloads MNIST into `~/.cache/caliper/mnist` (or `$CALIPER_MNIST_DATA_DIR`) on its first run and selects MPS, CUDA, or CPU automatically.

### Caliper App and Caliper Viewer

Run `python -m caliper.examples.mnist` in `--mode app` to wait for Caliper App to attach:

```sh
python -m caliper.examples.mnist --mode app
```

Start the `caliper` desktop executable, press `F4` (`Attach to process`), and open the script row. Use `--mode attach` when you want the script to launch Caliper Viewer (`caliper-viewer`) automatically through `caliper.session(auto_launch=True)`. Use `--mode window` (the default) for an in-process window, or `--mode none` for a headless throughput check.

```sh
python -m caliper.examples.mnist --mode attach --steps 200
python -m caliper.examples.mnist --mode window
python -m caliper.examples.mnist --mode none --steps 50
```

### Caliper Web

Start the local hub with the web assets bundled inside the repository to view runs in a browser tab:

```sh
caliper serve --assets python/caliper/_web
```

Scripts connect to the hub through `caliper.connect()` or serve one run directly through `caliper.serve()`. Both routes print a local stream link (`http://127.0.0.1:<port>/?token=<token>`) that opens in Caliper Web. `--mode app` also prints the stream link from `caliper.watch` when you prefer a browser tab over the desktop window.

### Notebook

Open `examples/mnist/train.ipynb` in JupyterLab after you install the `caliper[notebook]` extra from [Installation](../introduction/installation.md). The notebook places six live `caliper.widget` views beside `caliper.controls()`. That control bar displays the run state, the Pause, Resume, and Step buttons, and the live learning rate slider while the training cell runs.

### Agent Instrument

Run `tests/acceptance/agent_instrument.py` to build a live analysis instrument and run a filter ablation through Caliper MCP (`caliper-mcp`):

```sh
python tests/acceptance/agent_instrument.py
```

The script launches a hidden Caliper App instance and starts `python/caliper/examples/mnist.py` as a managed run. Through Caliper MCP, it creates four live components:

1. A 10x10 row-normalized GPU confusion matrix built from a one-pass WGSL compute program and a `heatmap` panel.
2. A paginated `image_grid@1` misclassified-digit grid inside a `scene` panel wired to a `page` state slider.
3. A live training batch `accuracy` chart in a `series` panel.
4. A toggle control bound to the `conv1#3` first-layer filter intervention point from `caliper.watch`.

After 80 training steps, the script pauses the run and captures the baseline instrument. It then ablates `conv1#3` (or the next active candidate filter), confirms that per-digit accuracy and misclassified tiles change, and captures the second frame. Finally, it clears the intervention and verifies that per-digit accuracy recovers toward baseline.

### UI Piece Instrument

Open `examples/mnist_ui_piece/mnist_ui_piece.blueprint.toml` or run `tests/acceptance/ui_piece_instrument.py` to launch the interactive Luau UI piece instrument ([UI Pieces](../development/ui-pieces.md)) on `python/caliper/examples/mnist.py`:

```sh
python tests/acceptance/ui_piece_instrument.py
```

Three one-pass WGSL compute programs (`probe_confusion`, `probe_digit_bank`, and `probe_digit_meta`) reduce the 512 probe digits on GPU into a `10x10` confusion matrix and an 80-sample `28x28` probe atlas. Two strict Luau UI pieces render the interface in Caliper App and Caliper Web:

1. `mnist_training_control@1` (`mnist_ctrl`): Provides a logarithmic learning-rate slider, preset buttons, and `Apply LR`, `Pause`, `Step`, and `Resume` buttons through `cmd.run`. It draws the live `loss` curve, a `10x10` `plot.heatmap` confusion matrix with a cell hover readout and direct cell selection, and a clickable per-class `plot.bars` chart.
2. `mnist_probe_digits@1` (`digit_samples`): Filters the 80-sample GPU probe bank by the selected `(true, predicted)` matrix cell or true digit bar. It renders matching `28x28` MNIST digits inline with `ui.image` beside a clickable prediction table.

### Draw and Morph

Start `python/caliper/examples/mnist.py` in `--mode app`, then open Caliper App with `--workspace examples/mnist` and attach to the run:

```sh
python -m caliper.examples.mnist --mode app
caliper --workspace examples/mnist
```

The workspace holds two interactive parts in `examples/mnist/instruments/` with versioned pieces in `examples/mnist/pieces/`:

1. **Draw** (`examples/mnist/instruments/draw/draw.blueprint.toml`): Lets a person sketch or erase a `28x28` digit on a 2-D vector surface (`digit_draw_pad@1`). During pointer drags, the pad evaluates the watched network through read-only `run.eval` with no review cards. Three linked panels (`conv_layer_maps@1`, `pool_and_channel_detail@1`, and `dense_layer_response@1`) update `conv1`, `conv2`, `pool1`, `fc1`, and `fc2` activations at frame rate.
2. **Morph** (`examples/mnist/instruments/morph/morph.blueprint.toml`): Selects start and target test digits from the 512-digit probe set through `morph_digit_selector@1` and two WGSL programs (`probe_digit_bank` and `probe_digit_meta`). Then `morph_boundary_stage@1` interpolates between those digits across linear, aligned, or sharp modes. It evaluates the sweep through read-only `run.eval` with no review cards and marks the exact `alpha` value where the predicted class flips.

## Visual Signals

Inspect the seven views from `python/caliper/examples/mnist.py` alongside the agent instrument panels as training progresses. Early steps show noisy `conv1.filters`, mixed digit clouds in `embedding`, and high `loss`. Within the first two epochs, filters sharpen into oriented edge detectors, `embedding` separates into 10 distinct digit clusters, and `accuracy` rises steeply.

During the agent intervention, watch the confusion matrix diagonal and off-diagonal cells when `conv1#3` switches off. Digits that rely on the stroke direction of that filter lose recall on the diagonal. Off-diagonal confusion cells grow, and new wrong predictions appear in the `image_grid@1` panel. After the script clears `conv1#3`, diagonal values recover and those added errors disappear.

| View or Panel | Producer Call or Source | What to Inspect |
|---|---|---|
| `loss` | `caliper.watch` | Training negative log-likelihood curve. Drops steeply in epoch 1 and levels off over later epochs. |
| `lr` | `caliper.watch` | Effective learning rate curve and slider. Decays by `0.7` after each epoch. |
| `accuracy` | `caliper.series` | Training batch accuracy curve. Rises past 90 percent early and approaches 99 percent test accuracy. |
| `conv1.filters` | `caliper.show` | Mosaic of 32 `3x3` first-layer weights (`rdbu`). Random noise turns into oriented edge detectors. |
| `conv1.act` | `caliper.show` | 32 ReLU feature maps for fixed test digit `0`. Separate channels isolate vertical, horizontal, and diagonal strokes. |
| `embedding` | `caliper.points` | 512 probe digits from `fc1` in 3-D across 10 classes. Mixed points split into distinct digit clusters. |
| `fc1.weight.hist` | `caliper.histogram` | Distribution of `fc1` weights. Tracks weight spread and stability across all 14 epochs. |
| Confusion matrix | WGSL compute + `heatmap` | Diagonal shows per-digit recall. Bright off-diagonal cells expose confused pairs such as `4` and `9`. |
| Misclassified tiles | `image_grid@1` + `scene` | Paginated grid of wrong probe predictions with true and predicted digit labels. |
| `conv1#3` toggle | `caliper.watch` intervention | Zeros filter `3` during forward passes. Shifts per-digit accuracy and recovers after clearance. |
| `mnist_ctrl` | `mnist_training_control@1` (`ui`) | Run controls over `cmd.run`, live `loss` curve, clickable `10x10` `plot.heatmap` with hover readout, and clickable class `plot.bars`. |
| `digit_samples` | `mnist_probe_digits@1` (`ui`) | Filtered `28x28` `ui.image` digit gallery and prediction breakdown linked to matrix cells and class bars. |
| Draw | `digit_draw_pad@1`, `conv_layer_maps@1`, `pool_and_channel_detail@1`, `dense_layer_response@1` (`run.eval`) | Vector pad for a `28x28` digit. Updates `conv1`, `conv2`, `pool1`, `fc1`, and `fc2` activations and class probabilities live. |
| Morph | `probe_digit_bank`, `probe_digit_meta`, `morph_digit_selector@1`, `morph_boundary_stage@1` (`run.eval`) | Sweep between two probe digits across linear, aligned, or sharp modes. Marks the exact `alpha` value where the predicted class flips. |

## Training Script Source

The complete script lives at `python/caliper/examples/mnist.py` (`python -m caliper.examples.mnist`) and embeds directly below.

```python
--8<-- "python/caliper/examples/mnist.py"
```

## Agent Instrument Source

The complete Caliper MCP agent acceptance script lives at `tests/acceptance/agent_instrument.py` and embeds directly below.

```python
--8<-- "tests/acceptance/agent_instrument.py"
```
