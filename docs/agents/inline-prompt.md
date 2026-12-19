---
kind: reference
---

# Inline Prompt

This page describes the ⌘K prompt on the blueprint page in Caliper App and the settings popup that configures Caliper AI.

## Inline Surface

The inline surface is the app side of a widget session on a panel. On the blueprint page, a click on a panel focuses it, and its frame turns bronze. Click **Command** in the page bar or press ⌘K (Ctrl+K outside macOS). The prompt opens under the title of the focused panel. The panel draws its content below the prompt, thus the prompt covers nothing.

With no panel focused, ⌘K opens the page command input in the page bar instead. When you type a panel title, it focuses that panel, and Enter opens its prompt. Escape leaves the prompt's innermost state first. It also closes the command input or clears panel focus. Click **Home** to return to the landing screen.

**Other targets.**

- **Selection:** A shift-drag across a series panel plot selects a range of x, such as steps. Across a 2-D points panel, it selects a rectangle of points. The selection appears in bronze, and a shift-click or Escape clears it. ⌘K on that panel opens the prompt for the selection. Its context bundle carries the selected rows (at most 1,000 drawn steps or points) and the range. A change that adds a panel, such as a table of the selection, renders as a preview of the whole blueprint. The new panel stands in the layout inside a dashed bronze frame with PREVIEW in its strip.
- **Dropped file:** After you drop files on the blueprint page, each imported source shows **Command** at the end of its row in Sources. ⌘K with that row selected and no panel focused opens the same prompt. The prompt opens under the row for the file loader and its catalog ids. A card shows a text-only reply over up to four lines, with Text for a longer reply. A proposed panel previews as above. With no blueprint open, the preview first runs `blueprint.new` from the `ui` origin. A discard, or closure of the surface, undoes that step while it stays at the top of the undo stack, tracked by its id from `history.list`. If another step commits after it, the new blueprint stays. Accept leaves two undo steps: the new blueprint and the change.
- **Panel property:** In build mode, **Command** appears beside the panel title or an option in Properties when the pointer is over that row. It opens the prompt under that row for that single property, such as `options.colormap`, and the panel previews the edit.
- **Source property:** With a source of the open blueprint selected in the Sources palette, **Command** appears in Properties beside what the source reads (its catalog id, the source it derives `from`, or its SQL). It also shows beside its transforms, which count as one property, `transform`. The prompt opens under that row. The context bundle carries the source with its chain and catalog entry, the property value, and its part of the `source.patch` schema. The session reads with `blueprint.get` and `catalog.describe` and edits with `source.patch` only. The change shows as a compact diff under the row, such as the changed transform. Panels that read the source show the edit after you accept.

The prompt row shows the model and effort that the session reports. A click on them lists the models that the session offers. The choice goes to the session with `session/set_config_option` and applies to later sessions. While the agent works, the row shows its latest step: the command it calls or the last line of its thought summary.

**Session lifecycle.** The surface opens one widget session for each prompt:

1. When you submit the first request, the app sends `preview.begin` from the `ui` origin, scoped to the panel, with an id that starts with `widget-`.
2. The app builds the [Context Bundle](widget-session-protocol.md#context-bundle) on that preview.
3. The app opens the session with `session/new`, whose `_meta.caliper.widget` holds the target, preview, and bundle scope.
4. The app sends the request as `session/prompt`. On the first prompt only, the bundle blocks precede the request.
5. When the turn ends, the app reads `preview.diff` and draws the panel from the preview.
6. Accept sends `preview.commit` from the `ui` origin, which records one undo step.
7. Reject, Escape, a cancel, a handoff, or a failure sends `preview.discard`.
8. A follow-up (Refine) sends another `session/prompt` on the same preview.
9. When you close the prompt, the app ends the session with `session/close`.

One `caliper-agent` process serves every ⌘K prompt. It starts at the first ⌘K with the provider key placed only in its environment, and it stays active until settings change. A settings change stops the process at once, revokes its token for Caliper API, and removes its connection file. The next ⌘K starts a new process from the new settings.

**States and actions.** Each state shows a tag and its actions:

| State | Display | Actions |
|---|---|---|
| Prompt | The input, plus the model and effort that the session reports | Enter, Ask in chat, Escape |
| Running | The request and the latest agent step | Cancel (Esc discards the preview and keeps the request) |
| Preview | The panel drawn from the preview, PREVIEW in its title strip, a one-line reply, and changed keys with old and new values | Accept (Enter), Reject (Esc), Refine, Diff (the full diff and full reply), Ask in chat |
| DECLINED | The model that declined | Rephrase, Retry, Model, Ask in chat |
| Handoff | The handoff kind as a tag (LOADER, PROJECT CODE, EXPLANATION, NEW INSTRUMENT, ANOTHER TARGET, OUTSIDE SCOPE) and the agent reason | Ask in chat, Rephrase, Close (Esc) |
| CONFLICT | The open blueprint changed and the edit no longer applies | Refine (a new preview from the current blueprint), Reject (Esc), Diff |
| STOPPED, FAILED | The error code | Retry, Close (Esc) |
| NO PROVIDER | The input. No agent starts | Use Ollama (when local Ollama answers), Setup, Ask in chat (Enter) |

Ask in chat hands the request, target, conversation so far, and preview diff to the side chat, and it closes the prompt. The diff carries a not-applied mark.

**Layout.** The prompt row, diff, and action row sit inside the panel. As the panel gets smaller, the reply line goes first. Then the diff folds lines after the first into "+N" and the model label goes. Below the minimum height, the surface fills the panel.

## App Settings

Click **Agent** on the landing screen to open the Caliper AI settings. On any page, press **⌘,** on macOS or **Ctrl+,** on other platforms. In the inline prompt, click **Setup** when there is no provider or **Model** after a refusal. Click **Close** or press Esc to close the popup.

| Row | Content |
|---|---|
| Provider | The presets, one chosen. Shows Ollama detected and Use Ollama when local Ollama answers with no provider set up |
| Base URL | Fixed text for Claude, OpenAI, Gemini, and OpenRouter. An editable field for Ollama, LM Studio, and Custom, with the tags Remote address, Unencrypted, and Invalid address |
| Model | A text field, plus choices for the four Claude models or the server list after **List** (`caliper-agent probe --list-models`) |
| Effort | Claude only: low, medium, high, xhigh, and max, supported by each of the four models |
| Key | Set or Not set. A password field with Save, or Replace and Remove. Absent for Ollama and LM Studio, and for Custom before its address is valid |
| Capabilities | Tool support, vision, and context length, each with its source (probe, server, known, preset, override, assumed). Yes, No, and Auto for user overrides (`caliper-agent probe --set`), and **Probe** (`--refresh`). Shows Context cache about N GB when a local server would allocate 4 GB or more |
| Note | Shared GPU, while a live run attaches and the base URL is a loopback address |

The settings never display a key or read one back. They save and remove keys through the key store, and they clear the field text when you save or cancel. A hidden app uses an in-memory key store, thus it never touches the Keychain.

A key leaves the store at one point only: the start of a probe. **Probe**, **List**, and overrides run `caliper-agent probe` as a child process. The app copies the chosen provider key into that child environment, as it does for the sidecar, in `ANTHROPIC_API_KEY` or `CALIPER_MODEL_API_KEY`. It also removes every other key variable and every variable that could redirect the child, such as `ANTHROPIC_BASE_URL` and `OPENAI_BASE_URL`. As a result, no key or endpoint from the app environment reaches the provider. The app forwards `CALIPER_AGENT_OFFLINE` when set. A provider that needs no key runs its probe with no key variable at all.

If the store cannot supply the key, or the provider requires a key without a store, the probe does not run. Its tag says why: No key, Malformed key, or Unreadable key. When the app quits or settings close during a probe, the app ends the probe child at once, and the frame never waits for it. Settings discard any answer that arrives after the model or address changed.

**`widget-agent.json`**, in the app-data folder beside `side-chat.json`, holds the chosen settings and never a key:

```json
{"version": 1, "preset": "ollama",
 "providers": {"ollama": {"base_url": "http://localhost:11434/v1", "model": "qwen3.8:27b"},
               "anthropic": {"model": "claude-haiku-5-5", "effort": "low"}}}
```

A file that fails to parse counts as no choice, and the app drops an unknown preset. Probe answers and user overrides live in `model-capabilities.json` in the same folder, which the agent reads through `--cache-dir`.

**Agent start.** The app starts Caliper AI for the inline surface from these settings at the first ⌘K after a change. A change takes effect at once on any page. These changes count: a preset, address, model, effort, key save or removal, or a probe answer for the current model. An open prompt closes as Close closes it, thus an active turn cancels and its preview discards. The sidecar process stops, and the app revokes its Caliper API token and removes its connection file. A removed key thus leaves the sidecar environment at once.

The app starts `caliper-agent` with `--preset`, `--base-url` (Ollama, LM Studio, and Custom), `--model`, `--effort` (Claude), and `--cache-dir`. It places the provider key in the agent environment: in `ANTHROPIC_API_KEY` for Claude, in `CALIPER_MODEL_API_KEY` for the others, and none for a local server.

⌘K shows no provider, and offers Setup and Ask in chat, in these cases:

- No preset is chosen.
- The address is invalid.
- An OpenAI-compatible preset has no model.
- A required key is absent.
- The model lacks tool support (from a user override or a probe answer younger than 30 days).

On first run with no provider set up, the app probes Ollama on localhost over loopback only. When Ollama answers, the NO PROVIDER row and settings offer **Use Ollama**. That action selects the Ollama preset and an installed model without a settings-file edit.

Settings name that state in a tag: No provider, Invalid address, No model, No key, or `No tool calling`. While the GPU note applies, the prompt row shows it after the model that the session reports.
