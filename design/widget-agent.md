# Caliper Agent

Caliper Agent (`caliper-agent`), its packaged private runtime, context bundle, stacked previews, provider presets, capability probe, and conformance suite are built. Data Flow and Threads (`docs/development/data-flow-and-threads.md`), Caliper Agent (`docs/agents/widget-agent.md`), and Caliper Agent Setup (`docs/agents/widget-agent-setup.md`) document the shipped architecture and setup. This page records the unbuilt items for Caliper Agent.

## Agent Runtime

The Windows Credential Manager store (`PLT-13`), with one entry per provider matching the macOS Keychain layout, belongs to [Windows Parity](windows-parity.md).

## Open Items

Four interface fixes remain for Caliper Agent:

- **Source preview redraw (`AGT-29`).** Whole-blueprint preview currently redraws a panel only when the panel fragment itself changes. When a prompt edits a source property (`catalog`, `from`, `sql`, or `transform`), the compact diff appears under the source row, while panels bound to that source keep their previous data until Accept. Preview resolution should mark dependent panels dirty when a previewed source changes.
- **Settings key capture.** While the Caliper Agent settings popup is open over the blueprint page, raw `Escape` and `⌘K` presses still reach the underlying prompt or page. The popup should consume both keys while open.
- **Property prompt anchor.** A property prompt anchors to `prop:<path>` without naming the owning panel or source. Moving focus to another panel or source with the same property path then moves the prompt row under the new owner. Anchor IDs should include the panel or source identifier.
- **Selection lifetime across blueprint replacement.** `BlueprintRuntime::set_blueprint()` retains an active `BlueprintSelection` even when the blueprint changes or its panel disappears. Replacing the blueprint or removing the selected panel should clear both the selection and any active drag state.
