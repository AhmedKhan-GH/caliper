---
kind: procedure
---

# Program Control

A C++17 program on `serve()` or `connect()` accepts live parameters, named actions, pauses, and linked selections. Read [Run Control](run-control.md) for the state machine and [Run Control Calls](run-control-calls.md) for complete handle signatures.

## Live Parameters

Register typed parameters before the main loop starts. `Session::param()` returns a `ParamHandle<T>` for `double`, `int64_t`, `bool`, or `std::string`:

```cpp
#include <caliper/caliper.hpp>

caliper::Session session;
session.serve();

caliper::ParamOptions lr_opts;
lr_opts.min = 1e-5;
lr_opts.max = 1.0;
lr_opts.log = true;
lr_opts.help = "Optimizer step size";
auto lr = session.param("lr", 1e-3, lr_opts);

caliper::ParamOptions mode_opts;
mode_opts.choices = {"sgd", "adam", "adamw"};
auto mode = session.param("optimizer", "adam", mode_opts);

auto clip = session.param("clip_grads", false);
```

Read `.value()` after each `session.step()` checkpoint. The whole iteration then uses one consistent parameter set:

```cpp
session.step(iter);
double current_lr = lr.value();
bool do_clip = clip.value();
```

Call `lr.set(5e-4)` to update a parameter from C++ immediately and broadcast the new value to every attached viewer. Inspect `lr.pending()` to check whether a viewer edit waits for the next checkpoint.

## Named Actions

Register zero-argument callables with `session.action()`. A callable may return `void` or any string-convertible status message:

```cpp
bool stop_requested = false;

auto save_act = session.action("save checkpoint", [&]() -> std::string {
    write_checkpoint("weights.bin");
    return "saved weights.bin";
}, {"Write model weights to disk"});

auto stop_act = session.action("stop run", [&]() {
    stop_requested = true;
});
```

Actions run on the worker thread inside `session.step()` right after queued parameters apply. Check `stop_requested` after `session.step()` to exit your loop cleanly. Call `save_act()` from C++ to run the action directly, or call `save_act.remove()` to unregister it.

## Checkpoints and Pause Control

Call `session.step()` once per iteration on the worker thread. When a viewer clicks **Pause** or **Step**, `session.step()` waits. The wait ends on resume, step, loss of the last route, or close. An explicit controller absence grace can also end the wait.

A program can also pause itself at the next checkpoint when it detects an anomaly:

```cpp
if (!std::isfinite(loss)) {
    session.pause();
}
session.step(iter);
```

A route holds a pause without an elapsed limit by default. An explicit `session.set_release_grace_ms(ms)` call sets the grace in milliseconds for controller absence. Negative values become zero. Do not call `session.step()` manually if you also passed an optimizer to `caliper::watch(model, optimizer)`, because the watch callback calls `step()` automatically.

## Linked Item Spaces

Create an `ItemSpace` with `session.items()` to link selections across views. Pass the space name in `ShowOptions::items`, `PointsOptions::items`, or `SeriesOptions::items`:

```cpp
caliper::ItemSpaceOptions sp_opts;
sp_opts.on_select = [](const std::vector<int64_t>& ids) {
    // Runs on the pump thread; do not mutate model tensors in place.
};
sp_opts.details_json = [](const std::vector<int64_t>& ids) -> std::string {
    return R"({"fields":["id"],"items":[0],"values":[[0]]})";
};

auto eval_space = session.items("eval", sp_opts);

caliper::PointsOptions popts;
popts.items = "eval";
session.points(coords, labels, "embedding", popts);

caliper::ShowOptions sopts;
sopts.items = "eval";
session.show(probs, "predictions", sopts);
```

Read `eval_space.selection()` from your loop, select items from C++ with `eval_space.select({0, 4, 7})`, or clear selection with `eval_space.clear()`. Keep `on_select` and `details_json` thread-safe because both run off the worker thread.
