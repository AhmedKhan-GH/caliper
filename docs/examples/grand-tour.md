# Grand Tour of MNIST

This example projects 10-D softmax outputs of 512 MNIST test digits onto a 2-D orthonormal plane across optimizer steps. It runs on the unchanged [MNIST](mnist.md) PyTorch script in Caliper App and Caliper Web.

## Question and Method

This instrument answers two questions about the PyTorch MNIST network. First, when do confusable digit classes separate in the 10-D softmax simplex? Second, which test digits stay confused at step 400?

The projection method comes from Mingwei Li, Zhenge Zhao, and Carlos Scheidegger, ["Visualizing Neural Networks with the Grand Tour"](https://distill.pub/2020/grand-tour/), Distill, 2020. A 10-by-10 orthonormal matrix `GT` projects each 10-D softmax vector `p` onto 2-D coordinates `sum_c p_c (GT_{c,1}, GT_{c,2})`. The view starts from a symmetric Fourier basis with all 10 class axes on the circle `r = sqrt(0.2)`.

Direct manipulation lets you inspect any pair of classes in real time. When you drag handle `i` to `(x, y)`, the script updates row `i` of `GT` and rescales columns `3..10`. It places row `i` first, applies Modified Gram-Schmidt to all 10 rows, and restores row `i` to index `i`. As a result, all 10 class axes stay orthonormal while the 512 points and active trail rotate smoothly.

## Data Pipeline and Step History

The instrument attaches to `python/caliper/examples/mnist.py` without code edits. Four WGSL programs copy the probe tensors of 512 fixed digits from the script into blueprint sources:

- `probe_logits`: Copies `live:probe.logits` (`[512, 10]` `f32`) on every pass into a `history = 1024` buffer in `StepHistory`.
- `probe_labels`: Copies `live:probe.labels` (`[512]` `u32`) to `f32` (`history = 0`).
- `probe_img_top`: Copies pixels `0..391` of `live:probe.images` (`[512, 392]` `f32`, `history = 0`).
- `probe_img_bot`: Copies pixels `392..783` of `live:probe.images` (`[512, 392]` `f32`, `history = 0`).

Derived sources keep every UI payload below the `65,536`-float limit. The `digit_trajectory` source applies `window` (`steps = 512`) and `slice` (`axis = 1`, `index = { state = "selected_digit" }`) to `probe_logits`. That transform yields at most `5,120` floats for the selected digit across all probe steps. The `selected_img_top` and `selected_img_bot` sources slice axis `0` by `selected_digit`. As a result, the inspector stitches one `28x28` digit image on demand.

The `StepHistory` buffer holds all probe steps for time scrub controls without a second history buffer on the GPU. The `class_axes_ui` piece tracks per-step metrics in a Luau table and indexes each entry by the cursor step.

## Interactive Views

Two Luau UI pieces ([UI Pieces](../development/ui-pieces.md)) render the instrument beside a step transport bar and a pause control. Both pieces read the shared `selected_digit` and `projection_space` states and stay synchronized when you click a digit or scrub time.

| Panel or Control | Implementation | Role |
|---|---|---|
| `class_projection` | `mnist_class_axes@1` (`ui`) | GPU point cloud (`points@1`), selected digit path (`lines@1`), draggable class handles, step scrubber, and live separation caption. |
| `digit_inspector` | `mnist_digit_inspector@1` (`ui`) | Stitched `28x28` digit image (`ui.image`), 10-class output bars, clickable `10x10` confusion matrix, and loss or accuracy curves. |
| `step_transport` | `transport` (`cursor`) | Keyboard and play controls over kept steps in `StepHistory`. |
| `run_pause_btn` | `button` (`run:pause`) | Pauses or resumes the active run. |

In `class_projection`, `scene.begin` renders all 512 probe digits with `scene.points` and the selected digit trail with `scene.lines`. When you hover or drag a class handle (`0..9`), the script sets `interactive = false` on `scene.begin`. Thus, the pan-zoom camera stays locked during axis rotation. A click on any digit sets `selected_digit` from `inp.pick.index` and highlights that point, its trail, and its `28x28` image. A toolbar toggle switches between `Probabilities` (the default softmax simplex) and centered `Logits`, while the caption lists live milestones and confused digits.

In `digit_inspector`, the top section shows the `28x28` image, true label, predicted label, confidence, margin, and navigation buttons. The middle charts display 10-class outputs and a `10x10` confusion matrix at the cursor step. The panel normalizes each matrix row by its class total. A click on any matrix cell cycles through probe digits in that `(true, predicted)` cell. The bottom tabs plot batch `Accuracy`, NLL `Loss`, and `Digit Trace` with a clickable cursor line.

## Separation Milestones

With `--lr 0.1 --probe-every 2 --steps 400 --seed 1`, `mnist.py` emits 201 probe frames across 400 optimizer steps. That slower learning rate spreads class separation across dozens of scrub steps. As a result, you can inspect each transition cleanly.

| Step Range | Simplex State | Observed Milestones (`lr=0.1`, `probe_every=2`, `seed=1`) |
|---|---|---|
| `1..14` | Uncommitted center | `95.7%` to `100.0%` of digits stay below `max p < 0.5`, and mean centroid distance rises from `0.015` to `0.307`. Class `1` sustains `>= 80%` recall from step `10`. |
| `16..50` | Early breakouts | Digits `0` and `7` join class `1` outside the center, and both sustain `>= 80%` recall by step `50`. |
| `52..194` | Confusable separation | Centroid distance `d >= 0.80` holds for `4-9` at step `86`, `5-8` at step `90`, and `3-5` at step `100`. All 10 classes sustain `>= 80%` recall by step `194`. |
| `200..400` | Convergence and outliers | Probe accuracy climbs from `92.4%` to `95.7%` (`88.1%` committed `> 0.85`), while `22` digits stay misclassified at step `400`. |

At step `400`, three confident misclassifications sit deep inside wrong class corners:

- Digit `#259`: True class `6`, predicted `0` (`p0 = 0.968`).
- Digit `#445`: True class `6`, predicted `0` (`p0 = 0.949`).
- Digit `#321`: True class `2`, predicted `7` (`p7 = 0.915`).

Other hard test digits stay on the decision boundary between two classes. Digit `#63` splits between `3` (`0.491`) and `2` (`0.494`), while digit `#508` splits between `6` (`0.422`) and `5` (`0.434`). Digit `#449` sits between `3` (`0.422`) and `5` (`0.569`). Drag the two relevant class handles outward to inspect how each outlier moves across the simplex.

## Instrument Execution

Install Caliper App and Caliper Python with `caliper[examples]` on [Installation](../introduction/installation.md) before you run the example.

1. Launch Caliper App with the example folder and select `Grand Tour of MNIST`, or open `examples/grand_tour/grand_tour.blueprint.toml`:

    ```sh
    caliper --instruments examples/grand_tour
    ```

2. Start the canonical MNIST script with a gradual learning rate and dense probe cadence:

    ```sh
    python -m caliper.examples.mnist --mode app --lr 0.1 --probe-every 2 --steps 400 --seed 1
    ```

3. Attach Caliper App to the script (`F4`) and wait while all 201 probe frames populate `StepHistory`.

4. Pause the run and scrub the timeline across steps `10`, `90`, and `400`.

5. Drag class handles `4` and `9`, then click digit `#259` to inspect its trail and `28x28` image.

6. Run the automated acceptance test to verify both UI pieces, step scrub controls, and frame capture:

    ```sh
    python tests/acceptance/grand_tour_instrument.py
    ```

## Blueprint Source

The complete blueprint is at `examples/grand_tour/grand_tour.blueprint.toml` and appears below.

```toml
--8<-- "examples/grand_tour/grand_tour.blueprint.toml"
```
