# Control Kind Addition

Caliper separates interactive controls into two independent tracks. Track 1 covers declarative `[[control]]` layout widgets in a blueprint document. Track 2 covers live script parameters and control operations over the Caliper Net wire protocol (versions 3.1 and 3.2).

## Track 1 Blueprint Controls

Track 1 defines `blueprint::ControlKind` with nine built-in kinds: `slider`, `button`, `range`, `toggle`, `picker`, `text`, `segmented`, `readout`, and `transport`. These controls appear in `[[control]]` tables and share the layout ID namespace with panels. Each control binds to `param:<name>`, `action:<name>`, `run:pause`, `value`, `intervene:<point>`, `state:<id>`, or `cursor`.

Follow these steps to add a Track 1 `blueprint::ControlKind`:

1. Add the enum value and option fields in `src/builder/include/caliper_builder/blueprint/control.h`.
2. Update `control_kind_name()`, `control_kind_from_name()`, `control_takes_target()`, and `ControlOptions::operator==` in `src/builder/blueprint/control.cpp`.
3. Update `src/builder/blueprint/schema/caliper-blueprint-v4.schema.json` and blueprint codecs and validators under `src/builder/blueprint/`.
4. Update `src/builder/commands/command_table.cpp`, then regenerate `src/builder/commands/command_table.json` and `docs/reference/mcp-commands.md`.
5. Update `src/builder/session/control_edit.cpp`, `src/builder/session/values.cpp`, and `src/builder/session/panel_data_viewer.cpp`.
6. Implement native ImGui controls in `src/host/blueprint_runtime/blueprint_controls.cpp` and canvas controls in `web/src/blueprint/types.ts` and `web/src/blueprint/controls.ts`.
7. Run `python3 scripts/build_web.py` to rebuild `blueprint.html` and Caliper JS assets in `python/caliper/_web/`.

Check two invariants on every Track 1 change. First, update both `ControlOptions::empty()` in `src/builder/include/caliper_builder/blueprint/control.h` and `ControlOptions::operator==` in `src/builder/blueprint/control.cpp` when you add an option field. That keeps blueprint diffs and undo equality exact. Second, keep default values synchronized across three places: `ValueStore::Impl::start_value()` (`src/builder/session/values.cpp`), `start_of()` (`src/host/blueprint_runtime/blueprint_controls.cpp`), and the fallback branch in `src/builder/session/panel_data_viewer.cpp`.

## Track 2 Live Wire Controls

Track 2 covers live script parameters (`number`, `integer`, `boolean`, `choice`, `text`), script actions, run state transitions, interventions, and interpretation requests. The wire protocol (versions 3.1 and 3.2) gates every addition behind a `HELLO`/`WELCOME` capability such as `controls`, `text_params`, `interventions`, or `interpretation`.

Follow these steps to add a Track 2 parameter type or `CONTROL` operation:

1. Define wire constants, limits, and the capability name in `include/caliper/live_net.h`.
2. Update all three wire codecs: `src/host/net/wire_controls.cpp`, `python/caliper/_wire_controls.py`, and `web/src/protocol/controls.ts`.
3. Update `web/src/protocol/param-text.ts` and `web/src/protocol/messages.ts` if the change adds a value format.
4. Update Caliper Py control modules: `python/caliper/_controls.py`, `_controls_blueprint.py`, `_controls_selection.py`, and `_controls_interventions.py`.
5. Update Caliper App controls in `src/host/live/live_controls.cpp`, `src/host/builder/app_session.cpp`, and `src/builder/session/run_commands.cpp`.
6. Update the Caliper JS `<caliper-controls>` element in `web/src/controls.ts` and `web/src/controls/run.ts`.

In `src/host/live/live_controls.cpp`, update both `draw_param()` and the item-width loop inside `draw_run_bar()`. If `draw_run_bar()` omits a parameter type, the bar falls back to `kFieldW` and miscalculates overflow into `+N more`.

## Control Invariants and Fixtures

After any Track 2 wire edit, rebuild the native Python sender extension and browser assets, then regenerate golden wire fixtures:

1. Run `python3 scripts/build_netio.py` to rebuild `caliper._netio` against `src/host/net/`.
2. Run `python3 scripts/build_web.py` to refresh `python/caliper/_web/`.
3. Run `python3 tests/fixtures/wire_v3/generate.py` to regenerate all golden `.bin` and `.json` frames.
4. Run `python/tests/test_wire.py`, the C++ `caliper_net` tests, and `src/host/blueprint_runtime/tests/test_blueprint_controls.cpp`.
5. Run `web/test/codec.spec.ts`, `web/test/codec32.spec.ts`, `web/test/controls.spec.ts`, and `web/test/controls-text.spec.ts`.
