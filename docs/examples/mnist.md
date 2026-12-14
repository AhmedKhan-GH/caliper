# MNIST

MNIST is the built-in PyTorch demo in Caliper App (`examples/mnist/`). It trains the published MNIST network from PyTorch and inspects live representations across desktop, browser, notebook, and agent workflows. For the C++ instrument that trains the same network with LibTorch (`examples/mnist/mnist.cpp`), see [MNIST Example](../instruments/mnist-example.md).

## Question and Model

This demo answers three concrete questions during a live run. First, how do first-layer edge detectors, hidden-layer digit clusters, and class boundaries emerge over 14 epochs? Second, when do confusable digit classes separate in the 10-D softmax simplex, and which test digits stay confused at step 400? Third, how does ablation of one first-layer convolutional filter shift per-digit accuracy and misclassified test digits?

The model, optimizer, schedule, and pixel normalization follow the PyTorch MNIST example (`pytorch/examples/mnist/main.py`). `Net` stacks two `3x3` convolutions (`conv1` with 32 filters and `conv2` with 64 filters), max pooling, and dropout. Two linear layers follow: a 128-unit `fc1` layer and a 10-class `fc2` output. Training runs for 14 epochs with Adadelta (`lr=1.0`), `StepLR` (`gamma=0.7`), and normalization constants `0.1307` and `0.3081`.

The script uses one fixed probe batch of 512 test digits. It evaluates the untrained model at step `0`, then updates the probe at step `1`, every `--probe-every` steps (default `10`), and at the final step if you set `--steps`. Class Separation uses the offered views below. The GPU programs in the other MNIST instruments use the script's published probe tensors. Probe digit `0` drives the `conv1.act` mosaic. An orthonormal `(128, 3)` matrix projects the `fc1` activations into `embedding`. Pass `--watch-activations` for filter interventions. Pass `--lr 0.1 --probe-every 2` for gradual class separation.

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
On Home, select **Demos**, select **MNIST**, and click **Launch**.
Caliper opens the demo workspace and its default instrument, then starts the training script.
When the `examples` Python feature is absent, Caliper offers its installation through `caliper setup examples`.

The demo stores blueprint instruments under `examples/mnist/instruments/` and shared UI pieces under `examples/mnist/pieces/`. It includes Class Separation, Stroke Evidence, Decision Boundary, Digit Occlusion, and Spatial Robustness.

After the run finishes, select **Run Again** in the instrument header. Caliper starts a new run and keeps the earlier run in the workspace.

![The Run Again button at the end of the MNIST run.](../assets/readme/mnist-run-again.webp)

The [next run](../assets/readme/mnist-run-again-live.webp) opens in the same instrument.

## Class Separation

Class Separation is the first part of the built-in MNIST demo (`examples/mnist/instruments/class_separation/class_separation.blueprint.toml`). It projects 10-D softmax outputs of 512 MNIST test digits onto a 2-D orthonormal plane across optimizer steps. The instrument uses the MNIST script in Caliper App and Caliper Web.

![Class Separation during a class 3 axis drag at step 400.](../assets/readme/class-separation.webp)

### Projection Method

The projection method comes from Mingwei Li, Zhenge Zhao, and Carlos Scheidegger, ["Visualizing Neural Networks with the Grand Tour"](https://distill.pub/2020/grand-tour/), Distill, 2020. A 10-by-10 orthonormal matrix `GT` projects each 10-D softmax vector `p` onto 2-D coordinates `sum_c p_c (GT_{c,1}, GT_{c,2})`. The view starts from a symmetric Fourier basis with all 10 class axes on the circle `r = sqrt(0.2)`.

You can inspect any pair of classes in real time with direct manipulation. When you drag class-axis handle `i` to `(x, y)`, the script updates row `i` of `GT` and rescales columns `3..10`. It places row `i` first, applies Modified Gram-Schmidt to all 10 rows, and restores row `i` to index `i`. As a result, all 10 class axes stay orthonormal while the 512 points and active trail rotate smoothly.

The **Grand Tour Rotation** option turns the reference motion on and off. The motion rotates the plane with the step size 0.02 of the reference code, and 0.2 times that step size while the pointer is on a class-axis handle. The reference draws the rotation angles at random. This piece draws them from a fixed sequence, so every run shows the same motion. A drag of a class-axis handle pauses the rotation while you hold the handle, and the rotation goes on when you release it. **Reset Axes** returns the plane to its start matrix and turns the rotation off.

The start of the instrument differs from the reference in three small ways. The start matrix is the symmetric Fourier basis of the first version of this instrument, not the start matrix of the reference. The **Trail** option is off at the start. The **Grand Tour Rotation** option is a check box like **Trail** and **Centroids**. When a new frame arrives in a live or playing run, the points, the error rings and the class centroids move to their new places in 0.5 second.

The view radius comes from the scene dimensions alone, with a 16-pixel margin for the handle circles. It stays constant before and after any handle drag and across projection spaces. When the window changes size, the radius updates with the scene. The plot shows both the unit circle (`r=1.0`) and the equal-weight circle (`r = sqrt(0.2)`).

The Logits space divides the centered logits by the fixed number 14, kept from the first version of this instrument. It is a display scale and bounds nothing. On the stock demo (seed 1, 400 steps) the longest centered logit vector of the 512 probe digits is 20.20 at step 390, and the largest single component is 15.46. After the division the longest vector is 1.44, so points can lie outside the unit circle in late steps. With the start basis, the longest projected distance on the stock demo is 0.79, at step 206. A model with larger logits draws a larger picture in the same way.

### Data Pipeline and Step History

The instrument binds to three views that `python/caliper/examples/mnist.py` offers:

- `probe_logits` binds to `live:probe.class_separation.logits` (`[512, 10]` `f32` log probabilities). It keeps up to 1024 probe steps in `StepHistory`.
- `probe_labels` binds to `live:probe.class_separation.labels` (`[1, 512]` class indices `0..9`). It takes the first row and uses `history = 0`.
- `probe_images` binds to `live:probe.class_separation.images` (`[512, 784]` `f32` pixels in `[0, 1]`). It uses `history = 0`.

Derived sources keep every UI payload below the `65,536`-float limit. The `digit_trajectory` source applies `window` (`steps = 512`) and `slice` (`axis = 1`, `index = { state = "selected_digit" }`) to `probe_logits`. The result has at most `5,120` floats. The `selected_img_top` and `selected_img_bot` sources select one row of `probe_images` and take 392 pixels each. The inspector joins both halves into a `28x28` digit image.

The `cursor.*` controls read `StepHistory`. When you move the cursor between two probe steps, both panels show the newest retained probe at or before the cursor. The `class_axes_ui` piece indexes the metrics by the probe step.

### Interactive Views

Two Luau UI pieces ([UI Pieces](../development/ui-pieces.md)) in `examples/mnist/pieces/` render the instrument beside a step transport bar and a pause control. Both pieces read the shared `selected_digit` and `projection_space` states and stay synchronized when you click a digit or move the step cursor.

| Panel or Control | Implementation | Role |
|---|---|---|
| `class_projection` | `mnist_class_axes@5` (`ui`) | GPU point cloud (`points@1`), selected digit path (`lines@1`), draggable class handles, `cursor.*` scrubber, and live separation caption. |
| `digit_inspector` | `mnist_digit_inspector@4` (`ui`) | Stitched `28x28` digit (`ui.image`), 10-class output bars, clickable `10x10` confusion matrix, and loss or accuracy curves. |
| `step_transport` | `transport` (`cursor`) | Keyboard and play controls over kept steps in `StepHistory`. |
| `run_pause_btn` | `button` (`run:pause`) | Pauses or resumes the active run. |

In `class_projection`, `scene.begin` renders all 512 probe digits with `scene.points` (`points@1`) and the selected digit trail with `scene.lines` (`lines@1`). The scene sets `lock_view = true`, so the pan-zoom camera does not move the view, and a drag on a class-axis handle (`0..9`) rotates the axes. A click on any digit sets `selected_digit` from `inp.pick.index` and highlights that point, its trail, and its `28x28` image. A toolbar toggle switches between `Probabilities` (the default softmax simplex) and centered `Logits`, while the caption lists live milestones and confused digits.

In `digit_inspector`, the top section shows the stitched `28x28` image, true label, predicted label, confidence, margin, and navigation buttons. The middle charts show 10-class outputs and a `10x10` confusion matrix for the same retained probe as the projection. The panel normalizes each matrix row by its class total. A click on any matrix cell cycles through probe digits in that `(true, predicted)` cell. The bottom tabs plot batch `Accuracy`, NLL `Loss`, and `Digit Trace` with a clickable cursor line. Batch Accuracy shows the recorded samples from the first step of the run through the selected step. It also does so when the instrument opens during training or after the run ([Series History](../builder/time-cursor.md#series-history)).

### Separation Milestones

With `--lr 0.1 --probe-every 2 --steps 400 --seed 1`, `mnist.py` evaluates the probe at steps `0`, `1`, and each even step through `400`. The snapshot cadence determines which probe steps enter `StepHistory`. The lower learning rate spreads changes across more optimizer steps.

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

3. Attach Caliper App to the script (`F4`) and wait for the probe frames to populate `StepHistory`.

4. Pause the run and move the step cursor across steps `10`, `90`, and `400`.

5. Drag class handles `4` and `9`, then click digit `#259` to inspect its trail and `28x28` image.

6. Run the automated acceptance test to verify both UI pieces, step controls, and frame capture:

    ```sh
    python tests/acceptance/class_separation_instrument.py
    ```

## Digit Occlusion

Digit Occlusion shows how a gray cover changes the network output. Drag the cover across a probe digit, drag its bottom-right corner to resize it, or select a map cell. The map shows the correct-class probability or the predicted class at each valid origin. The correct class comes from `live:probe.labels`. It stays the true label when the original prediction is wrong.

The method follows Section 4.2 of [Zeiler and Fergus, ECCV 2014](https://cs.nyu.edu/~fergus/papers/zeilerECCV2014.pdf) and Captum `Occlusion` (`sliding_window_shapes` and `strides`). The cover fills its pixels with the MNIST mean, `0.1307`, and steps by one pixel on each axis. Three quick picks match model receptive fields: 3 pixels for `conv1`, 5 pixels for `conv2`, and 6 pixels for `pool`. The **Width** and **Height** sliders or the corner handle set any rectangle from 1 to 27 pixels per side. When the cover size or shape changes, the right-hand map computes again for the new window. Input normalization uses mean `0.1307` and standard deviation `0.3081`.

Only the **True-Class P** map uses a continuous colormap and a color bar. Each complete probability map scales between its lowest and highest values, and the color bar labels both ends. A uniform map uses one color and shows the same value at both ends. The **Colormap** selector changes only the probability colors. Point at a cell to read its probability and predicted class.

The **Top Class** map is categorical and shows no color bar, as in Figure 7 of Zeiler and Fergus. It draws each digit from 0 to 9 with one fixed color from Class Separation. Cells that match the true class appear muted, while cells that flip to another class use full color with a crisp outline. A key of ten labeled swatches below the map lists the classes present and the flip count.

Open `instruments/digit_occlusion/digit_occlusion.blueprint.toml` in the MNIST workspace. Pause the run for a complete map at one model step. A new model step, digit, or cover size starts a new scan. While a new scan runs, the previous complete map stays on screen beside a small progress indicator. When the new scan finishes, the full map replaces the previous map in one frame without blank frames or partial maps. The score panel updates the selected cursor position immediately and marks older scores as retained before that position arrives.

![The Top Class map keeps class 7 while Digit Occlusion computes the map for probe 437.](../assets/readme/digit-occlusion-refresh.webp)

The [complete map for probe 437](../assets/readme/digit-occlusion.webp) shows classes 3 and 5.

## Spatial Robustness

Spatial Robustness shows a test digit, its loss landscape, scores and measures, and accuracy over training. Select a probe digit and drag the digit to change its shift. Drag the ring handle to change its rotation. The landscape shows loss across 13 horizontal shifts and 31 rotations for the selected vertical shift. The strip selects one of 13 vertical shifts. Shifts span minus 3 to plus 3 pixels in half-pixel steps. Rotations span minus 30 to plus 30 degrees in 2-degree steps.

The landscape follows [Engstrom, Tran, Tsipras, Schmidt and Madry, ICML 2019](https://arxiv.org/abs/1712.02779). The paper's MNIST grid has five shifts on each axis and 31 rotations. Thus it contains 775 transformed digits. The natural digit is separate. The transform uses black fill. The implementation follows `MadryLab/adversarial_spatial`, commit `a1c9e36`, `resnet.py` lines 40 to 49. It pads the digit by half its size, then rotates, translates, and crops it. Rotation and translation each use bilinear resampling. The loss is the true-label cross-entropy. The paper reports 99.31 percent natural accuracy and 26.02 percent grid accuracy for its standard MNIST model.

The landscape uses two keyed scores requests to cover its larger grid. It holds the last complete result while a new result arrives. Its label shows the range of model steps in that result. The selected digit changes the request. While a new digit scans, the previous complete map stays on screen beside a thin progress bar. When the scan finishes, the new map replaces the previous map in one frame. The count of wrong grid points uses the 775 points from the paper. The extra shifts support the cursor and the one-pixel measures.

The circles show the random draws across all vertical shifts. If the step numbers differ, the landscape gives the draw step separately. During training, the evaluation can use weights before a model update. The draws use weights after the update, even when the step numbers agree.

Scores And Measures scans the nine shifts at minus one, zero, and plus one pixel on each axis. Top-1 change follows [Azulay and Weiss, JMLR 2019](https://jmlr.org/papers/volume20/19-519/19-519.pdf). It compares the original digit with the digit shifted one pixel down. Classification consistency follows [Zhang, ICML 2019, Section 4.2](https://proceedings.mlr.press/v97/zhang19a/zhang19a.pdf). It averages equal predictions across all 81 ordered pairs of the nine shifts. The scan label shows the model steps that supplied its scores. These measures do not reproduce the papers' ImageNet benchmarks.

When the run pauses or finishes, the Grid line measures all 512 probe digits against the paper's 775-point grid. A digit counts as correct only if every grid point is correct. The panel keeps the last complete result while a pass runs. The accuracy chart shows natural, random, and worst-of-10 accuracy over training from the first step of the run. It also does so when the instrument opens during training or after the run. The chart marks the completed grid result at its model step.

Open `instruments/spatial_robustness/spatial_robustness.blueprint.toml` in the MNIST workspace. The instrument needs the watched Python model for `run.eval`. A held cursor reads the kept training and draw data. The evaluation sources still serve their newest replies. A read-only Caliper Web session requires a complete stored result to show a landscape or a scan. The newest reply from a two-part request contains only part of that result.

## Stroke Evidence

Start `python/caliper/examples/mnist.py` in `--mode app`, then open Caliper App with `--workspace examples/mnist` and attach to the run:

```sh
python -m caliper.examples.mnist --mode app
caliper --workspace examples/mnist
```

One additional part in `examples/mnist/instruments/`, **Stroke Evidence** (`examples/mnist/instruments/stroke_evidence/stroke_evidence.blueprint.toml`), evaluates custom inputs through `run.eval` with five versioned pieces in `examples/mnist/pieces/`. It lets a person sketch or erase a `28x28` digit on a 2-D vector surface (`digit_draw_pad@4`). The pad centers each stamp. It sends a centered copy of each stroke to the model and keeps the ink under the pointer. Select **Center** to move the ink to the center of the pad. Three linked panels (`conv_layer_maps@2`, `pool_and_channel_detail@2`, and `dense_layer_response@2`) show the `conv1`, `conv2`, `pool1`, `fc1`, and `fc2` activations from the latest accepted reply. A fifth panel (`stroke_evidence@1`) maps how a movable grey square changes class probabilities across the drawn digit.

## Decision Boundary

**Decision Boundary** (`examples/mnist/instruments/decision_boundary/decision_boundary.blueprint.toml`) selects two digits from the 80-digit probe bank with `morph_digit_selector@3` and the WGSL programs `probe_digit_bank` and `probe_digit_meta`. The `morph_boundary_stage@5` piece blends the digits. It estimates each class crossing by interpolating the logit difference between adjacent samples with different predictions.

The linear mode uses the input interpolation formula from mixup, `x = lambda * x_i + (1 - lambda) * x_j`, with `lambda = 1 - alpha`. [Zhang, Cisse, Dauphin, and Lopez-Paz, ICLR 2018](https://arxiv.org/abs/1710.09412)
The sharp mode multiplies the linear blend by `1 + 0.55 * 4 * alpha * (1 - alpha)`. It clips the result to the pixel range.
The aligned mode shifts both centers of mass to a common, alpha-weighted position. It then blends the shifted digits linearly.

The stage evaluates the curve through read-only `run.eval` with no review cards. The coarse request has 16 rows. A coarse reply with no crossing ends the sweep. The first and second refinement requests have 28 and 39 rows. Each refinement includes the previous sweep samples. The stage restarts the sweep if a saved bracket no longer contains a change in sampled predictions. Each reply uses one model step, and the status line shows that step.

The stage accepts a reply when every echoed input row equals the row that it sent. While a new digit pair, mode, or rescan runs, the previous complete curve, filmstrip, and bars stay on screen beside a thin progress bar. When the sweep finishes, the new result replaces the previous result in one frame. A change of alpha keeps the last scored prediction and bars until the next score replaces them. A read-only view and a held cursor send no request. They show the stored replies that match the input.

![Decision Boundary shows the blend of 4 and 9 and the class crossing at step 400.](../assets/readme/decision-boundary.webp)

## Live UMAP

**Live UMAP** (`examples/mnist/modules/live_umap/live_umap.blueprint.toml`) lays out the 512 probe digits by their class scores with UMAP, and the layout moves on every frame while the network trains. It is the exemplar of [compiled modules](../development/ui-pieces.md#compiled-modules). The `live_umap@1` piece calls the module `umap` (`examples/mnist/modules/umap`, Rust), which `scripts/build_modules.py` builds. The instrument and its piece sit outside `instruments/` and `pieces/`, so the built-in demo does not list them while compiled modules are off by default.

The module follows the reference algorithm of UMAP with the defaults of umap-learn: 15 neighbors, `min_dist` 0.1, a negative sample rate of 5 and 500 epochs ([McInnes, Healy, and Melville, 2018](https://arxiv.org/abs/1802.03426)). A new fit starts from the current positions, like umap-learn with an initial embedding, and the piece starts a fit for the newest probe step only after the current fit finishes its 500 epochs. Thus every fit runs the full schedule, and the picture continues from where it is. The piece runs 5 epochs per frame. A drag on a point pins it under the pointer in the same frame. The edges of the pinned point and of its graph neighbors then learn at a raised rate, so the neighbors follow the point and the rest of the layout moves much less. After the release, the point and its neighbors settle back into the layout, as a node of a force layout does. Escape puts the point back where the drag started.

On the probe of the demo network after 400 steps (95.8 percent test accuracy), the layout has a trustworthiness of 0.990 and a 15-neighbor class purity of 0.865. Over four seeds, umap-learn with random initialization gives 0.989 to 0.991 and 0.858 to 0.862. The same sequence of calls gives the same layout bit for bit in Caliper App and in Caliper Web (`tests/ui_piece/test_ui_live_umap.cpp`). The frames of the two hosts can differ in timing, so a live run in each host can show other intermediate layouts.

## Execution Modes

Install Caliper Py with `caliper[examples]`. For a desktop viewer, install Caliper App. See [Installation](../introduction/installation.md) for both steps. On DGX Spark, see [Linux Training Build](../development/setup-and-build.md#linux-training-build) for the subscribed CUDA examples. The Python example downloads MNIST into `~/.cache/caliper/mnist` or `$CALIPER_MNIST_DATA_DIR` on its first run. It can select MPS, CUDA, or CPU automatically.

### Caliper App and Caliper Viewer

Run `python -m caliper.examples.mnist` in `--mode app` to wait for Caliper App to attach:

```sh
python -m caliper.examples.mnist --mode app
```

Start the `caliper` desktop executable, press `F4` (`Attach Session`), and open the script row. Use `--mode attach` when you want the script to launch Caliper Viewer (`caliper-viewer`) automatically through `caliper.session(auto_launch=True)`. Use `--mode window` (the default) for an in-process window, or `--mode none` for a headless throughput check.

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

Scripts connect to the hub through `caliper.connect()` or serve one run directly through `caliper.serve()`. For a direct run, `--mode app` prints a private stream link. Open it in a browser on the same machine.

### Caliper C++ Training Program

The C++ training program in `examples/mnist/train.cpp` (target `mnist_train`) runs the same MNIST demo from C++ through `Caliper::Caliper` and optional `Caliper::Embed`. It shares the LibTorch CNN, dataset cache lookup, orthonormal projection, and training helpers with `examples/mnist/mnist.cpp` through `examples/mnist/mnist_common.hpp`. One `caliper::watch(*model, optimizer, watch_opts)` call publishes `loss`, `lr`, the `model` 3-D scene, module weights, and run control. The loop also publishes `accuracy`, `conv1.filters`, `conv1.act`, `embedding`, `fc1.weight.hist`, and the `probe.*` tensors for GPU programs.

Build `mnist_train` with the `release` preset, which enables `CALIPER_WITH_TORCH=ON`, then select an execution mode. On DGX Spark, use the Torch prefix and headless commands in [Linux Training Build](../development/setup-and-build.md#linux-training-build).

```sh
cmake --preset release
cmake --build cmake-build-release --target mnist_train

# Serve the bundled web assets and wait for a viewer to attach
./cmake-build-release/examples/mnist/mnist_train --mode app --assets python/caliper/_web

# Render live views in a native macOS window or an offscreen PNG with Caliper::Embed
./cmake-build-release/examples/mnist/mnist_train --mode window
./cmake-build-release/examples/mnist/mnist_train --mode offscreen --steps 20 --png out/mnist-offscreen.png
```

`--mode connect` requires `--url <hub_url>` to send the run to an active Caliper hub. See [Hub Connection Calls](../cpp/transport-calls.md#hub-connection-calls).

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

Inspect the seven views from `python/caliper/examples/mnist.py` alongside the Class Separation, Stroke Evidence, Decision Boundary, and agent panels during a run. Early steps show noisy `conv1.filters`, mixed digit clouds in `embedding`, and high `loss`. Within two epochs, filters sharpen into oriented edge detectors, `embedding` separates into 10 digit clusters, and `accuracy` rises steeply.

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
| `class_projection` | `mnist_class_axes@5` (`ui`) | Orthonormal 10-D simplex (`points@1`), selected digit path (`lines@1`), draggable class handles, and live separation caption. |
| `digit_inspector` | `mnist_digit_inspector@4` (`ui`) | Stitched `28x28` digit (`ui.image`), class output bars, clickable `10x10` confusion matrix, and cursor-linked metric traces. |
| Stroke Evidence | `digit_draw_pad@4`, `conv_layer_maps@2`, `pool_and_channel_detail@2`, `dense_layer_response@2`, `stroke_evidence@1` (`run.eval`) | Vector pad for a `28x28` digit. Updates `conv1`, `conv2`, `pool1`, `fc1`, `fc2`, class probabilities, and occlusion evidence live. |
| Decision Boundary | `probe_digit_bank`, `probe_digit_meta`, `morph_digit_selector@3`, `morph_boundary_stage@5` (`run.eval`) | Blend of two probe digits in linear, aligned, or sharp mode. Marks each interpolated class crossing. |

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
