# Panel Primitive Addition

A blueprint panel primitive defines one visual family across TOML checks, session data serialization, Caliper App ImGui display, and Caliper Web canvas display. Before you add a primitive, verify whether the feature belongs to `blueprint::Primitive` or to one of four related taxonomies.

## Visual Taxonomies

Caliper separates five visual taxonomies across its headers and runtimes. Mixed taxonomies create schema drift or break browser parity.

| Taxonomy | Definition Location | Current Scope |
|---|---|---|
| `blueprint::Primitive` | `src/builder/include/caliper_builder/blueprint/blueprint.h` | Eight panel kinds: `series`, `heatmap`, `points`, `histogram`, `table`, `image`, `text`, `scene` |
| `blueprint::DrawKind` | `src/builder/include/caliper_builder/blueprint/entity.h` | Three declarative geometry kinds inside a `scene` panel: `points`, `lines`, `surface` |
| `blueprint::ControlKind` | `src/builder/include/caliper_builder/blueprint/control.h` | Nine layout control widgets (`slider` through `transport`) |
| `CaliperLiveKind` | `include/caliper/live.h` | Five live view payloads: `HEATMAP`, `IMAGE`, `POINTS`, `SERIES`, `HISTOGRAM` |
| `PanelRenderer` | `src/host/blueprint_runtime/blueprint_offscreen.h` | Abstract offscreen callback interface that renders one panel to PNG for `panel.render` |

## Primitive Registration

A new `blueprint::Primitive` updates nine lists of primitive names across C++, JSON Schema, Python, and TypeScript, plus serialization and dual renderers. Any omitted list causes schema mismatches, hidden builder palette rows, or browser fallback errors.

Update all nine primitive name lists first:

1. `src/builder/include/caliper_builder/blueprint/blueprint.h` (`enum class Primitive` and `primitive_version()`).
2. `src/builder/blueprint/blueprint.cpp` (`kPrimitives[]`).
3. `src/builder/blueprint/common.cpp` (`slots_of()`, `options_of()`, and versioned name lists).
4. `src/builder/blueprint/schema/caliper-blueprint-v3.schema.json`.
5. `src/builder/commands/command_table.cpp`, then regenerate `src/builder/commands/command_table.json` and `docs/reference/mcp-commands.md`.
6. `src/host/builder/builder_pane_edits.cpp` (palette entries, display labels, and default slots).
7. `src/host/builder/builder_pane_layout.cpp` (palette row budget in the builder pane).
8. `src/builder/agent/caliper_agent/prompt.py` (primitive list in the Caliper Agent prompt).
9. `web/src/blueprint/types.ts` (`Primitive` type union and payload interface).

Next, implement validation, bounded serialization, native display, and browser display:

1. Update blueprint decode and validation in `src/builder/blueprint/json_form.cpp`, `src/builder/blueprint/toml_form.cpp`, `src/builder/blueprint/validate.cpp`, and `src/builder/blueprint/validate_additions.cpp`.
2. Serialize bounded JSON and base64 arrays for `/v0/blueprint` in `src/builder/session/panel_data.cpp`.
3. Implement native data preparation in `src/host/blueprint_runtime/blueprint_prepare.cpp` and ImGui draw code in `src/host/blueprint_runtime/blueprint_runtime.cpp`.
4. Mirror layout, preparation, and Canvas 2D draw code in `web/src/blueprint/layout.ts`, `web/src/blueprint/prepare.ts`, and `web/src/blueprint/draw.ts`.
5. Run `python3 scripts/build_web.py` to rebuild `blueprint.html` and Caliper Web assets.

## Primitive Parity Tests

Every primitive requires coverage across native and browser parity suites. Add a sample panel to `src/builder/blueprint/tests/fixtures/every-primitive.blueprint.toml` and run schema and codec tests in `src/builder/blueprint/tests/`. Add native preparation and draw checks in `src/host/blueprint_runtime/tests/test_blueprint_prepare.cpp` and `src/host/blueprint_runtime/tests/test_blueprint_draw.cpp`, then run `web/test/draw_parity_dashboard.spec.ts`.
