# Caliper Agent

Caliper Agent (`caliper-agent`), its context bundle, stacked previews, provider presets, capability probe, and conformance suite are built. Data Flow and Threads (`docs/development/data-flow-and-threads.md`) and Caliper Agent (`docs/agents/widget-agent.md`) document the shipped architecture. This page records the unbuilt items for Caliper Agent.

## Bundled Python Runtime

Today Caliper App locates `caliper-agent` through `CALIPER_AGENT_PYTHON` and the source package under `python/caliper/agent/`. When `CALIPER_AGENT_PYTHON` is unset, `⌘K` offers only Ask in chat.

For standalone distribution (`AGT-10`), `caliper-agent` and `caliper-mcp` ship inside the app bundle alongside a locked standalone Python runtime:

- Build the standalone Python archive from `src/builder/agent/uv.lock` with pinned wheel hashes and no runtime network fetches.
- Place the runtime and entry points inside the signed app bundle (`Caliper.app/Contents/Resources/python/` on macOS and the install directory on Windows). Notarization and Authenticode then cover every native extension.
- Resolve the bundled interpreter by default in `widget_app.h`, while keeping `CALIPER_AGENT_PYTHON` as a developer override.

The Windows Credential Manager store (`PLT-13`), with one entry per provider matching the macOS Keychain layout, belongs to [Windows Parity](windows-parity.md).

## Open Items

Four interface fixes remain for Caliper Agent:

- **Source preview redraw (`AGT-29`).** Whole-blueprint preview currently redraws a panel only when the panel fragment itself changes. When a prompt edits a source property (`catalog`, `from`, `sql`, or `transform`), the compact diff appears under the source row, while panels bound to that source keep their previous data until Accept. Preview resolution should mark dependent panels dirty when a previewed source changes.
- **Settings key capture.** While the Caliper Agent settings popup is open over the blueprint page, raw `Escape` and `⌘K` presses still reach the underlying prompt or page. The popup should consume both keys while open.
- **Property prompt anchor.** A property prompt anchors to `prop:<path>` without naming the owning panel or source. Moving focus to another panel or source with the same property path then moves the prompt row under the new owner. Anchor IDs should include the panel or source identifier.
- **Selection lifetime across blueprint replacement.** `BlueprintRuntime::set_blueprint()` retains an active `BlueprintSelection` even when the blueprint changes or its panel disappears. Replacing the blueprint or removing the selected panel should clear both the selection and any active drag state.
