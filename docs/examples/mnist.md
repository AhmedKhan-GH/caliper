# MNIST

MNIST is the built-in PyTorch demo in Caliper App (`examples/mnist/`). It trains the published MNIST network from PyTorch and inspects live representations across desktop, browser, notebook, and agent workflows. For the C++ instrument that trains the same network with LibTorch (`examples/mnist/mnist.cpp`), see [MNIST Example](../instruments/mnist-example.md).

## Question and Model

This demo answers three concrete questions during a live run. First, how do first-layer edge detectors, hidden-layer digit clusters, and class boundaries emerge over 14 epochs? Second, when do confusable digit classes separate in the 10-D softmax simplex, and which test digits stay confused at step 400? Third, how does ablation of one first-layer convolutional filter shift per-digit accuracy and misclassified test digits?

The model, optimizer, schedule, and pixel normalization follow the PyTorch MNIST example (`pytorch/examples/mnist/main.py`). `Net` stacks two `3x3` convolutions (`conv1` with 32 filters and `conv2` with 64 filters), max pooling, and dropout. Two linear layers follow: a 128-unit `fc1` layer and a 10-class `fc2` output. Training runs for 14 epochs with Adadelta (`lr=1.0`), `StepLR` (`gamma=0.7`), and normalization constants `0.1307` and `0.3081`.

To keep representations comparable across epochs, the script evaluates one fixed probe batch of 512 test digits every `--probe-every` steps (default `10`). On each probe step, `caliper._publish` exposes `live:probe.images` (`[512, 28, 28]` `f32` in `[0, 1]`) and `live:probe.labels` (`[512]` `u32` class indices `0..9`). It also exposes `live:probe.logits` (`[512, 10]` `f32` `fc2` logits) for live GPU programs. Item `0` of that batch drives the `conv1.act` feature-map mosaic, and an orthonormal `(128, 3)` matrix projects `fc1` activations into `embedding`. Pass `--watch-activations` for filter interventions, and pass `--lr 0.1 --probe-every 2` for gradual class separation.

## Recorded Run

This Caliper Web replay loads `examples/mnist/recording/recording.calrec`, a full first-epoch run recorded at every step, and renders in WebGPU. Play advances from random weights one step per frame, and Reset returns every view to the first step. A browser without WebGPU shows a static screenshot with a notice that gives the reason.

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

## Built-In Demo

MNIST ships in Caliper App under `examples/mnist/`.
Open **MNIST** under **Projects** on Home, then approve its run review card.
Caliper opens the demo workspace and its default instrument, then starts the training script.
When the `examples` Python feature is absent, Caliper offers its installation through `caliper setup examples`.

The demo stores blueprint instruments under `examples/mnist/instruments/` and shared UI pieces under `examples/mnist/pieces/`. It includes Class Separation, Draw, Digit Occlusion, and Spatial Robustness.

## Class Separation

Class Separation is the first part of the built-in MNIST demo (`examples/mnist/instruments/class_separation/class_separation.blueprint.toml`). It projects 10-D softmax outputs of 512 MNIST test digits onto a 2-D orthonormal plane across optimizer steps. The instrument runs on the unchanged MNIST script in Caliper App and Caliper Web.

### Projection Method

The projection method comes from Mingwei Li, Zhenge Zhao, and Carlos Scheidegger, ["Visualizing Neural Networks with the Grand Tour"](https://distill.pub/2020/grand-tour/), Distill, 2020. A 10-by-10 orthonormal matrix `GT` projects each 10-D softmax vector `p` onto 2-D coordinates `sum_c p_c (GT_{c,1}, GT_{c,2})`. The view starts from a symmetric Fourier basis with all 10 class axes on the circle `r = sqrt(0.2)`.

You can inspect any pair of classes in real time with direct manipulation. When you drag class-axis handle `i` to `(x, y)`, the script updates row `i` of `GT` and rescales columns `3..10`. It places row `i` first, applies Modified Gram-Schmidt to all 10 rows, and restores row `i` to index `i`. As a result, all 10 class axes stay orthonormal while the 512 points and active trail rotate smoothly.

The **Grand Tour Rotation** option turns the reference motion on and off. The motion rotates the plane with the step size 0.02 of the reference code, and 0.2 times that step size while the pointer is on a class-axis handle. The reference draws the rotation angles at random. This piece draws them from a fixed sequence, so every run shows the same motion. A drag of a class-axis handle pauses the rotation while you hold the handle, and the rotation goes on when you release it. **Reset Axes** returns the plane to its start matrix and turns the rotation off.

The start of the instrument differs from the reference in three small ways. The start matrix is the symmetric Fourier basis of the first version of this instrument, not the start matrix of the reference. The **Trail** option is off at the start. The **Grand Tour Rotation** option is a check box like **Trail** and **Centroids**. When a new frame arrives in a live or playing run, the points, the error rings and the class centroids move to their new places in 0.5 second.

The view radius comes from the data. It is the largest distance from the origin of a projected point or a class-axis handle that the piece has seen in the projection space, and it never shrinks until you choose **Reset Axes**. A model with larger outputs draws points outside the unit circle, and the view radius grows to include them. The unit circle and its label `r=1.0` show only when the whole circle lies inside the plot. In the Probabilities space they appear after you drag a class-axis handle outward and the view grows.

The Logits space divides the centered logits by the fixed number 14, kept from the first version of this instrument. It is a display scale and bounds nothing. On the stock demo (seed 1, 400 steps) the longest centered logit vector of the 512 probe digits is 20.20 at step 390, and the largest single component is 15.46. After the division the longest vector is 1.44, so points can lie outside the unit circle in late steps. With the start basis, the longest projected distance on the stock demo is 0.79, at step 206. A model with larger logits draws a larger picture in the same way.

### Data Pipeline and Step History

The instrument attaches to `python/caliper/examples/mnist.py` without code edits. Four WGSL programs copy the probe tensors of 512 fixed digits from the script into blueprint sources:

- `probe_logits`: Copies `live:probe.logits` (`[512, 10]` `f32`) on every pass into a `history = 1024` buffer in `StepHistory`.
- `probe_labels`: Copies `live:probe.labels` (`[512]` `u32`) to `f32` (`history = 0`).
- `probe_img_top`: Copies pixels `0..391` of `live:probe.images` (`[512, 392]` `f32`, `history = 0`).
- `probe_img_bot`: Copies pixels `392..783` of `live:probe.images` (`[512, 392]` `f32`, `history = 0`).

Derived sources keep every UI payload below the `65,536`-float limit. The `digit_trajectory` source applies `window` (`steps = 512`) and `slice` (`axis = 1`, `index = { state = "selected_digit" }`) to `probe_logits`. That transform yields at most `5,120` floats for the selected digit across all probe steps. The `selected_img_top` and `selected_img_bot` sources slice axis `0` by `selected_digit`. As a result, the inspector stitches one `28x28` digit image on demand.

The `StepHistory` buffer holds all probe steps for `cursor.*` step controls without a second GPU history. The `class_axes_ui` piece tracks per-step metrics in a Luau table and indexes each entry by the cursor step.

### Interactive Views

Two Luau UI pieces ([UI Pieces](../development/ui-pieces.md)) in `examples/mnist/pieces/` render the instrument beside a step transport bar and a pause control. Both pieces read the shared `selected_digit` and `projection_space` states and stay synchronized when you click a digit or move the step cursor.

| Panel or Control | Implementation | Role |
|---|---|---|
| `class_projection` | `mnist_class_axes@3` (`ui`) | GPU point cloud (`points@1`), selected digit path (`lines@1`), draggable class handles, `cursor.*` scrubber, and live separation caption. |
| `digit_inspector` | `mnist_digit_inspector@3` (`ui`) | Stitched `28x28` digit (`ui.image`), 10-class output bars, clickable `10x10` confusion matrix, and loss or accuracy curves. |
| `step_transport` | `transport` (`cursor`) | Keyboard and play controls over kept steps in `StepHistory`. |
| `run_pause_btn` | `button` (`run:pause`) | Pauses or resumes the active run. |

In `class_projection`, `scene.begin` renders all 512 probe digits with `scene.points` (`points@1`) and the selected digit trail with `scene.lines` (`lines@1`). The scene sets `lock_view = true`, so the pan-zoom camera does not move the view, and a drag on a class-axis handle (`0..9`) rotates the axes. A click on any digit sets `selected_digit` from `inp.pick.index` and highlights that point, its trail, and its `28x28` image. A toolbar toggle switches between `Probabilities` (the default softmax simplex) and centered `Logits`, while the caption lists live milestones and confused digits.

In `digit_inspector`, the top section shows the stitched `28x28` image, true label, predicted label, confidence, margin, and navigation buttons. The middle charts display 10-class outputs and a `10x10` confusion matrix at the cursor step. The panel normalizes each matrix row by its class total. A click on any matrix cell cycles through probe digits in that `(true, predicted)` cell. The bottom tabs plot batch `Accuracy`, NLL `Loss`, and `Digit Trace` with a clickable cursor line. Batch Accuracy shows the recorded samples through the selected step.

### Separation Milestones

With `--lr 0.1 --probe-every 2 --steps 400 --seed 1`, `mnist.py` emits 201 probe frames across 400 optimizer steps. That slower learning rate spreads class separation across many scrub steps. As a result, you can inspect each transition cleanly.

| Step Range | Simplex State | Observed Milestones (`lr=0.1`, `probe_every=2`, `seed=1`) |
|---|---|---|
| `1..14` | Uncommitted center | `95.7%` to `100.0%` of digits stay below `max p < 0.5`, and mean centroid distance rises from `0.015` to `0.307`. Class `1` keeps `>= 80%` recall from step `10`. |
| `16..50` | Early breakouts | Digits `0` and `7` join class `1` outside the center, and both keep `>= 80%` recall by step `50`. |
| `52..194` | Confusable separation | Centroid distance `d >= 0.80` holds for `4-9` at step `86`, `5-8` at step `90`, and `3-5` at step `100`. All 10 classes keep `>= 80%` recall by step `194`. |
| `200..400` | Convergence and outliers | Probe accuracy rises from `92.4%` to `95.7%` (`88.1%` committed `> 0.85`), while `22` digits stay misclassified at step `400`. |

At step `400`, three confident misclassifications sit deep inside wrong class corners:

- Digit `#259`: True class `6`, predicted `0` (`p0 = 0.968`).
- Digit `#445`: True class `6`, predicted `0` (`p0 = 0.949`).
- Digit `#321`: True class `2`, predicted `7` (`p7 = 0.915`).

Other hard test digits stay on the decision boundary between two classes. Digit `#63` splits between `3` (`0.491`) and `2` (`0.494`), while digit `#508` splits between `6` (`0.422`) and `5` (`0.434`). Digit `#449` sits between `3` (`0.422`) and `5` (`0.569`). Drag the two relevant class handles outward to inspect how each outlier moves across the simplex.

### Class Separation Execution

Install `caliper[examples]` on [Installation](../introduction/installation.md), or run `caliper setup examples` in a packaged install.

1. Open **MNIST** from the start screen of Caliper App, or pass `--workspace examples/mnist` and open `Class Separation`:

    ```sh
    caliper --workspace examples/mnist
    ```

2. Start the MNIST script with a gradual learning rate and dense probe cadence:

    ```sh
    python -m caliper.examples.mnist --mode app --lr 0.1 --probe-every 2 --steps 400 --seed 1
    ```

3. Attach Caliper App to the script (`F4`) and wait while 201 probe frames populate `StepHistory`.

4. Pause the run and move the step cursor across steps `10`, `90`, and `400`.

5. Drag class handles `4` and `9`, then click digit `#259` to inspect its trail and `28x28` image.

6. Run the automated acceptance test to verify both UI pieces, step controls, and frame capture:

    ```sh
    python tests/acceptance/class_separation_instrument.py
    ```

## Digit Occlusion

Digit Occlusion shows how a grey square changes the network output. Drag the square across a probe digit, or select a map cell. The map shows the correct-class probability or the predicted class at each valid origin. The correct class comes from `live:probe.labels`, including when the original prediction is wrong.

The method follows Section 4.2 of [Zeiler and Fergus, ECCV 2014](https://cs.nyu.edu/~fergus/papers/zeilerECCV2014.pdf). The square uses the MNIST training mean, `0.1307`, and moves one pixel per map cell. Cover sizes are the model receptive fields: 3 pixels for `conv1`, 5 for `conv2`, 6 for pooling, and 28 for `fc1`. Input normalization uses mean `0.1307` and standard deviation `0.3081`.

Open `instruments/digit_occlusion/digit_occlusion.blueprint.toml` in the MNIST workspace. Pause training for a complete map at one model step. The progress bar counts positions until the map is complete. A new model step starts a new scan. The score panel marks prior results as retained while an evaluation is in flight.

## Spatial Robustness

Spatial Robustness has three panels: Digit Probe, Scores And Measures and the loss landscape. Digit Probe and Scores And Measures measure prediction changes across the probe set. Drag the translation handle through integer offsets of minus one, zero, and plus one pixel on each axis. The transform fills exposed pixels with zero before normalization. The map shows correct-class probability or predicted class for all nine shifts of the selected digit.

The map appears after all nine shifts of every digit have scores. The scan sends scores requests, each with whole digits, and the number of requests follows from the largest scores reply (two today). A scan that crosses two checkpoints is labeled with both steps, and one that fits in one request is labeled with one step. The shown scan, its label and its measures stay until a newer scan is complete. A new model step starts the next scan only when none is in flight, and a new scan never clears the shown one. The progress bar shows only before the first scan is complete.

The summary uses top-1 change from [Azulay and Weiss, JMLR 2019](https://jmlr.org/papers/volume20/19-519/19-519.pdf). It compares each digit at its original position with the same digit one pixel down. Classification consistency follows [Zhang, ICML 2019, Section 4.2](https://proceedings.mlr.press/v97/zhang19a/zhang19a.pdf). It counts equal predictions across all 81 ordered pairs of the nine offsets, then averages across complete digits. The panel reports how many probe digits have complete results.

Open `instruments/spatial_robustness/spatial_robustness.blueprint.toml` and read the label of the shown scan. These MNIST views use the published measures with a one-pixel neighborhood. They do not reproduce the papers' ImageNet benchmark results. Rotation and scale controls require a separate published schedule and are absent.

Both probe instruments require the watched Python model for `run.eval`. Read-only Caliper Web sessions show the input and controls, but cannot request model evaluations.

Compute bridges expose the 512 probe images and labels through the live catalog. Eight pages contain 64 digits each. Each page contains 50,176 values and has a 224 × 224 shape. This shape fits the 512-value display extent and the 65,536-value serialization limit. Evaluation snapshots set an exact display budget to preserve their input and class values.

A probe retains its pending batch and retries it if an evaluation fails or another control replaces its reply. Retry delays increase from one second to 30 seconds. These delays control transport traffic and do not change the measurement grid.

### Loss Landscape

The landscape panel answers one question: how small a rotation and shift turns a correct digit into a wrong one. It follows [Engstrom, Tran, Tsipras, Schmidt and Madry, ICML 2019](https://arxiv.org/abs/1712.02779). Section 5 of the paper gives the MNIST grid: shifts of at most 3 pixels in each direction and rotations of at most 30 degrees, with 5 equally spaced values for each shift and 31 for the rotation, end points included, and black fill. That makes 775 transformed digits, and the natural digit is a separate row and not a grid point. The paper does not give the resampling. The order follows the reference code of the authors (`MadryLab/adversarial_spatial`, commit `a1c9e36`, `resnet.py` lines 40 to 49): the digit is padded by half its size, rotated about its center, translated with a second bilinear resample, and cropped to its center. The loss is the cross-entropy of the true label (Section 6). The paper reports 99.31 percent natural accuracy and 26.02 percent grid accuracy for a standard MNIST model (Table 1).

Its piece is `spatial_robustness@1`. On the left, the test digit shows the cursor transform inside a rotation ring, above ten class bars. On the right, a heat map gives the loss over horizontal shift (5 columns) and rotation (31 rows) at the vertical shift of the cursor. The color scale runs from 0 to the largest loss of the reply. A strip of five cells counts the wrong points for each vertical shift. Wrong cells and the cursor cell have outlines, and the header gives the digit, its label, the count of wrong grid points out of 775, and the model step of the reply. The count covers the 775 transformed points, rows 1 to 775 of the reply. It leaves out row 0, the untransformed digit, thus it answers how many transformations break the digit and never reaches 776.

Drag the digit to move the shift in steps of 1.5 pixels, and drag the handle on the ring to set the rotation in steps of 2 degrees. Drag in the heat map to move the cursor, and click a cell of the strip to select a vertical shift. The bars and the cursor follow in the same frame, because one reply holds all 776 rows. The Probe Digit slider of Digit Probe picks the test digit, and the states `sr_dx`, `sr_dy` and `sr_angle` stay in a saved instrument.

The piece sends one `run.eval` request with `reply = "scores"`, a tag and the `affine` expansion of the grid ([Scores Reply](../development/ui-pieces.md#scores-reply)). A new test digit sends a request, and so does a new newest step after the last reply. The request carries the key `landscape`, and the Digit Probe scan carries the key `scan`, so that each panel has its own request and its own reply view. The piece takes a reply only when its tag names a kept request for the selected digit that no reply has answered. One request is in flight, and the newest input wins. The last frame stays at full strength until the next reply replaces it, and the header names the step of the shown reply. Another test digit removes the old landscape, header values and bars in the same frame, shows "Waiting for scores" in place of the landscape, and refuses a late reply for the old digit by its tag. Until the first reply, the panel shows "View Loading".

## Draw

Start `python/caliper/examples/mnist.py` in `--mode app`, then open Caliper App with `--workspace examples/mnist` and attach to the run:

```sh
python -m caliper.examples.mnist --mode app
caliper --workspace examples/mnist
```

One additional part in `examples/mnist/instruments/`, **Draw** (`examples/mnist/instruments/draw/draw.blueprint.toml`), evaluates custom inputs through `run.eval` with four versioned pieces in `examples/mnist/pieces/`. It lets a person sketch or erase a `28x28` digit on a 2-D vector surface (`digit_draw_pad@3`). The pad centers each stamp. It sends a centered copy of each stroke to the model and keeps the ink under the pointer. Select **Center** to move the ink to the center of the pad. Three linked panels (`conv_layer_maps@1`, `pool_and_channel_detail@1`, and `dense_layer_response@1`) update `conv1`, `conv2`, `pool1`, `fc1`, and `fc2` activations at frame rate.

## Execution Modes

Install Caliper App and Caliper Py with `caliper[examples]` (plus `caliper[notebook]` for JupyterLab) on [Installation](../introduction/installation.md) first. The script downloads MNIST into `~/.cache/caliper/mnist` (or `$CALIPER_MNIST_DATA_DIR`) on its first run and selects MPS, CUDA, or CPU automatically.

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

### Caliper C++ Training Program

The C++ training program in `examples/mnist/train.cpp` (target `mnist_train`) runs the same MNIST demo from C++ through `Caliper::Caliper` and optional `Caliper::Embed`. It shares the LibTorch CNN, dataset cache lookup, orthonormal projection, and training helpers with `examples/mnist/mnist.cpp` through `examples/mnist/mnist_common.hpp`. One `caliper::watch(*model, optimizer, watch_opts)` call publishes `loss`, `lr`, the `model` 3-D scene, module weights, and run control. The loop also publishes `accuracy`, `conv1.filters`, `conv1.act`, `embedding`, `fc1.weight.hist`, and the `probe.*` tensors for GPU programs.

Build `mnist_train` with the `release` preset, which enables `CALIPER_WITH_TORCH=ON`, then select an execution mode:

```sh
cmake --preset release
cmake --build cmake-build-release --target mnist_train

# Stream to Caliper App or Caliper Web (prints the local stream link)
./cmake-build-release/examples/mnist/mnist_train --mode app

# Connect to an active caliper serve hub for Caliper Web
./cmake-build-release/examples/mnist/mnist_train --mode connect --url ws://127.0.0.1:8765/v3/stream?token=<token>

# Render live views in a native macOS window or an offscreen PNG with Caliper::Embed
./cmake-build-release/examples/mnist/mnist_train --mode window
./cmake-build-release/examples/mnist/mnist_train --mode offscreen --steps 20 --png out/mnist-offscreen.png
```

`--mode window` opens a native macOS window through AppKit, while `--mode offscreen` renders without a window on macOS and Windows. Pass `--hidden` or set `CALIPER_TEST_NO_WINDOW=1` (or `CALIPER_HIDDEN=1`) to run `--mode window` with no visible window. When `CALIPER_RUN_DIR` and `CALIPER_RUN_LINK_FILE` are set, `mnist_train` defaults to `--mode none`, and `Session::serve()` writes the stream link file atomically.

### Notebook

Open `examples/mnist/train.ipynb` in JupyterLab after you install the `caliper[notebook]` extra from [Installation](../introduction/installation.md). The notebook places six live `caliper.widget` views beside `caliper.controls()`. That control bar displays run state, Pause, Resume, and Step buttons, and a live learning-rate slider while the notebook runs.

### Agent Instrument

Run `tests/acceptance/agent_instrument.py` to build a live analysis instrument and run a filter ablation through Caliper MCP (`caliper-mcp`):

```sh
python tests/acceptance/agent_instrument.py
```

The script launches a hidden Caliper App instance and starts `python/caliper/examples/mnist.py` as a managed run. Through Caliper MCP, it creates four live components:

1. A row-normalized `10x10` confusion matrix on the GPU built from a WGSL compute program and a `heatmap` panel.
2. A paginated `image_grid@1` misclassified-digit grid inside a `scene` panel wired to a `page` state slider.
3. A live `accuracy` chart of training batches in a `series` panel.
4. A toggle control bound to the `conv1#3` intervention point on a first-layer filter from `caliper.watch`.

After 80 training steps, the script pauses the run and captures the baseline instrument. It then ablates `conv1#3` (or the next active candidate filter), confirms that per-digit accuracy and misclassified tiles change, and captures the second frame. Finally, it clears the intervention and verifies that per-digit accuracy recovers toward baseline.

## Visual Signals

Inspect the seven views from `python/caliper/examples/mnist.py` alongside the Class Separation, Draw, and agent panels during a run. Early steps show noisy `conv1.filters`, mixed digit clouds in `embedding`, and high `loss`. Within two epochs, filters sharpen into oriented edge detectors, `embedding` separates into 10 digit clusters, and `accuracy` rises steeply.

During the agent intervention, watch the confusion matrix diagonal and off-diagonal cells when `conv1#3` switches off. Digits that rely on the stroke direction of that filter lose recall on the diagonal. Off-diagonal confusion cells grow, and new wrong predictions appear in the `image_grid@1` panel. After the script clears `conv1#3`, diagonal values recover and those added errors disappear.

| View or Panel | Producer Call or Source | What to Inspect |
|---|---|---|
| `loss` | `caliper.watch` | Negative log-likelihood curve during training. Drops steeply in epoch 1 and levels off over later epochs. |
| `lr` | `caliper.watch` | Effective learning-rate curve and slider. Decays by `0.7` after each epoch. |
| `accuracy` | `caliper.series` | Batch accuracy curve during training. Rises past 90 percent early and approaches 99 percent test accuracy. |
| `conv1.filters` | `caliper.show` | Mosaic of 32 `3x3` first-layer weights (`rdbu`). Random noise turns into oriented edge detectors. |
| `conv1.act` | `caliper.show` | 32 ReLU feature maps for fixed digit `0`. Separate channels isolate vertical, horizontal, and diagonal strokes. |
| `embedding` | `caliper.points` | 512 probe digits from `fc1` in 3-D across 10 classes. Mixed points split into distinct digit clusters. |
| `fc1.weight.hist` | `caliper.histogram` | Distribution of `fc1` weights. Tracks weight spread and stability across all 14 epochs. |
| Confusion matrix | WGSL compute + `heatmap` | Diagonal shows per-digit recall. Bright off-diagonal cells expose confused pairs such as `4` and `9`. |
| Misclassified tiles | `image_grid@1` + `scene` | Paginated grid of wrong probe predictions with true and predicted digit labels. |
| `conv1#3` toggle | `caliper.watch` intervention | Zeros filter `3` during forward passes. Shifts per-digit accuracy and recovers after clearance. |
| `class_projection` | `mnist_class_axes@3` (`ui`) | Orthonormal 10-D simplex (`points@1`), selected digit path (`lines@1`), draggable class handles, and live separation caption. |
| `digit_inspector` | `mnist_digit_inspector@3` (`ui`) | Stitched `28x28` digit (`ui.image`), class output bars, clickable `10x10` confusion matrix, and cursor-linked metric traces. |
| Draw | `digit_draw_pad@3`, `conv_layer_maps@1`, `pool_and_channel_detail@1`, `dense_layer_response@1` (`run.eval`) | Vector pad for a `28x28` digit. Updates `conv1`, `conv2`, `pool1`, `fc1`, and `fc2` activations and class probabilities live. |

## Training Script Source

The complete script lives at `python/caliper/examples/mnist.py` (`python -m caliper.examples.mnist`) and embeds directly below.

```python
--8<-- "python/caliper/examples/mnist.py"
```

## Class Separation Blueprint Source

The complete Class Separation blueprint lives at `examples/mnist/instruments/class_separation/class_separation.blueprint.toml` and appears below.

```toml
--8<-- "examples/mnist/instruments/class_separation/class_separation.blueprint.toml"
```

## Agent Instrument Source

The complete agent acceptance script for Caliper MCP lives at `tests/acceptance/agent_instrument.py` and embeds directly below.

```python
--8<-- "tests/acceptance/agent_instrument.py"
```
