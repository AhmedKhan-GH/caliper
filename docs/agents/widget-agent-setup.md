# Caliper AI Setup

Caliper AI works inline on one panel in Caliper App and shows each change in place for you to accept or reject. It needs a model provider: Claude, OpenAI, Gemini, or OpenRouter with a provider key, a local model server such as Ollama or LM Studio without a key, or any server with an OpenAI-compatible endpoint. [Agent Roles](agent-roles.md) explains how Caliper AI differs from the side chat.

```mermaid
flowchart LR
    S["Settings"] -->|provider, key, and model| A["Caliper AI"]
    P["Panel"] -->|"⌘K request"| A
    A -->|preview| P
    P -->|Accept or Reject| W["Blueprint"]
```

Settings choose the provider, and a ⌘K request on a panel returns a preview that you accept or reject.

In a packaged install, Caliper App locates Caliper AI automatically in its private Python environment without `CALIPER_AGENT_PYTHON`. If you skip [First-Launch Setup](../introduction/installation.md#first-launch-setup) after a disk-image install, open **Settings** (**⌘,**) to finish setup. Settings offer **Install** for the `caliper` command and **Set Up** for the private Python environment. For source builds, `CALIPER_AGENT_PYTHON` remains an override that points to a Python interpreter with Caliper Py (`caliper[agent]`) installed (see [Installation](../introduction/installation.md)). The agent reaches your workspace through Caliper API, thus start the app with `--api`.

## Settings Access

On builds with Builder, Settings open over the current page from any of three places:

- The **Agent** button at the right of the command bar on the landing screen
- The shortcut **⌘,** (Ctrl+, on Windows) on any page
- **Setup** in the ⌘K prompt when no provider is set up, and **Model** after the model declined a request

Click **Close** or press Esc to close the popup. The app stores your provider settings in `widget-agent.json` in its app-data folder, beside the side chat settings. The file holds the provider, address, model, and effort, but never a key.

In Settings, click the percentage next to **Interface Size** and select 83%, 91%, 100%, 110%, or 120%. The app saves the size in `settings.json` in the [App-Data Folder](../reference/folders-and-environment.md#app-data-folder).

![Settings with the Interface Size menu open](../assets/desktop/settings-size.png)

On macOS, use **Zoom In**, **Zoom Out**, and **Actual Size** in the **View** menu. Press **⌘+** or **⌘=** to increase the size. Press **⌘−** to decrease it. Select **Reset** or press **⌘0** to return to 100%. On Windows and Linux, use **Ctrl++**, **Ctrl+=**, **Ctrl+-**, and **Ctrl+0**.

You can edit `settings.json` by hand or from a script. To set the size to 110%, save this JSON object.

```json
{"interface_size": 110}
```

Use an integer from the five percentages above. Omit `interface_size` or use `{}` for the default size of 100%. The app reloads the file while it runs. If it cannot read or use the file, it applies the default size and shows an error in Settings. Correct the file or its permissions to apply your choice.

Builds without Builder, including the default Windows build, show file errors in the Home status bar and Event Log. Use the zoom shortcuts or edit `settings.json` to change the size on these builds.

If the new file is absent at startup, the app can copy a valid size from `desktop-zoom.json` once. It keeps the old file as a backup.

## Provider Choice

Choose one of the presets under **Provider**. Each preset fills in the provider endpoint address.

| Preset | Base URL | Key |
|---|---|---|
| Claude | `https://api.anthropic.com`, fixed | A Claude key |
| OpenAI | `https://api.openai.com/v1`, fixed | An OpenAI key |
| Gemini | `https://generativelanguage.googleapis.com/v1beta/openai/`, fixed | A Gemini key |
| OpenRouter | `https://openrouter.ai/api/v1`, fixed | An OpenRouter key |
| Ollama | `http://localhost:11434/v1`, editable | None |
| LM Studio | `http://localhost:1234/v1`, editable | None |
| Custom | The address you type | Optional |

Claude always runs on the Anthropic endpoint, thus its native features, such as prompt cache support, stay available. The hosted presets lock their addresses, thus a key goes only to its own service. For any other server, use Custom.

Under the address, a tag warns you where your data goes:

- **Remote address:** An Ollama, LM Studio, or Custom address on another computer. Your prompts and workspace data, such as samples, blueprint text, and panel images, leave this machine.
- **Unencrypted:** A remote address that starts with `http://`. The data also travels unencrypted.
- **Invalid address:** An address that the app rejects. It must start with `http://` or `https://` and must contain no user name, password, query, or fragment.

## Key Acquisition

For Claude, follow these steps:

1. Sign in to the Claude Console with the billing account, or create an account. If your organization supplies a key, skip to the next section.
2. Confirm that the account has billing or credits, because the agent bills every request by token usage.
3. Open the keys page and create a key. Give it a name that identifies this machine, such as "Caliper on my laptop".
4. Copy the key. The Console shows it only once.

For OpenAI, Gemini, and OpenRouter, create a key on the keys page of that service. Keep every key private, because anyone with the key can make requests billed to your account.

## Key Entry

1. In settings, choose the preset.
2. Paste the key into the **Key** field, which shows **Not set**. Then choose **Save** or press Return.
3. The row now shows **Set**, with **Replace** and **Remove**. Settings never display the key again, not even in part.

Each provider keeps its own key, thus an OpenAI key leaves your Claude key unchanged. Ollama and LM Studio have no key row. A Custom server has an optional key stored per address.

The app stores each key in the macOS Keychain under the service `caliper.agent-keys`. Your Mac must stay unlocked to read it, and the app never synchronizes it to other devices. Each item uses the preset name (`anthropic`, `openai`, `gemini`, or `openrouter`), or the address for a Custom server. The app never writes a key to a file, log, workspace, or journal. When the app starts Caliper AI, it passes the key in the process environment, and the agent sends it only to the provider endpoint.

On Linux, Caliper needs libsecret 0.19 or later and a desktop Secret Service to save a key. The item has the same service, account and label as on the Mac. If the keyring is locked, the desktop can ask you to unlock it.

The macOS Keychain controls access for each app. On Linux, the Secret Service provider decides which apps can read a key. With GNOME Keyring, other apps with your user privileges can read the key while the keyring is unlocked. By default, KeePassXC asks for your permission before it gives an app access to a key.

## Model Choice

Type the model id under **Model**, or choose one from the list under the field.

- **Claude** offers four models. The default is Claude Haiku 5.5 at low effort. It answers fastest and costs least, and a widget request is a small change with full context.

  | Model | Use |
  |---|---|
  | Claude Haiku 5.5 | The default: quick changes, fastest and lowest cost |
  | Claude Sonnet 5.5 | Changes that require more judgment, still fast |
  | Claude Opus 5.5 | Harder requests, slower and higher cost |
  | Claude Fable 5.2 | The hardest requests, at the highest cost |

  **Effort** sets how much the model thinks before it acts: low (the default), medium, high, xhigh, or max. Higher effort runs slower and costs more.
- **Other presets** have no default model. **List** asks the server for its models and shows them as choices when the server supports a list. A hosted service requires its key for this step.

Caliper AI has no review setting, because every change in its widget role appears as a preview for you to accept or reject.

## Model Capabilities

Beside the model, **Capabilities** shows three entries, each with its source:

| Capability | Meaning |
|---|---|
| `Tool calling` | Whether the model supports tool calls. A model without tool support cannot drive Caliper App |
| Vision | Whether the model reads images. Without vision, Caliper AI works without a panel image |
| Context length | How many tokens the model accepts. The app budgets its context bundle to a quarter of this limit |

**Probe** tests the model with two short requests. One asks the model to call a tool, and one asks it to name the color of a small image. For Claude, Probe queries the Anthropic models endpoint and spends no tokens. Context length comes from the server when it reports one. Otherwise, the app assumes 8,192 tokens. For Ollama, the preset sets 32,768 tokens (see [Local Models](#local-models)). The app caches probe results for 30 days.

Each row offers **Yes**, **No**, and **Auto**, and context length provides a text field. A manual override takes precedence over the probe until you choose Auto again. A short tag reports probe errors, such as **Server unreachable**, **Timeout**, or **Key rejected**. Each probe request uses a 30-second silence watchdog (`CALIPER_PROBE_SILENCE_S` or `CALIPER_PROBE_SILENCE_MS`) instead of a fixed total cap. The watchdog resets when tokens arrive, thus slow local models complete while they produce output.

When the model lacks tool support, settings show **`No tool calling`**, and ⌘K offers only Ask in chat. Other tags report missing items: **No provider**, **No key**, **No model**, or **Invalid address**. For a local server, **Context cache about N GB** warns that the context cache allocates that much memory on top of the model.

## Caliper AI Usage

1. Focus a panel and press ⌘K (Ctrl+K on Windows).
2. Type your request, for example "Use a linear y axis", and press Return. The prompt row shows the model.
3. Inspect the preview on the panel and the blueprint diff beside it.
4. Choose **Accept** (Return) to apply the change as one undo step. Choose **Reject** (Escape) to discard it cleanly. Choose **Refine** to add follow-up instructions.
5. If the request spans more than one panel, choose **Ask in chat**. That action sends the request and context to the side chat.

To undo an accepted change, press ⌘Z. In build mode, you can also click **Undo** in the page bar.

A settings change takes effect at once. An open ⌘K prompt closes, its preview discards, and an active request cancels. The next ⌘K uses the new settings. When an error occurs, the prompt shows a short tag, such as DECLINED or NO PROVIDER, with recovery actions:

- **No provider is set up**, or the model lacks tool support. ⌘K offers Setup and Ask in chat. Setup opens settings.
- **The provider rejected the key.** The key is revoked or mistyped. Create a new key and enter it with Replace.
- **The provider applied a rate limit.** The agent waits, retries automatically, and shows the wait time. If it gives up, try again later or raise your account limits.
- **The model is unavailable to this key.** Pick another model, or request access from the account owner.
- **The model declined the request.** The request ends and nothing changes. The prompt shows DECLINED with the model name. This can happen with ordinary work, such as chemistry or biology data. Choose Rephrase, Retry, or Model to switch models or providers, such as a local model. The app does not fall back to another model automatically.
- **The agent reached its limit.** A request makes at most six model requests. If the agent reaches the limit early, the card shows LIMIT with the edit count and notes that the change is incomplete. **Accept** applies the current edits. **Refine** lets the agent finish on the same preview. The card also shows LIMIT when a conversation exceeds the model context length.
- **The preview is out of date.** The blueprint changed while the preview stayed open, for example through the side chat. The change no longer applies, and the prompt shows CONFLICT. Choose Refine to start again from the current blueprint.

## Local Models

A local model costs nothing per request and keeps your data on your machine. It uses local GPU and memory resources, and small models perform less reliably than large ones. Local models also run slower, and the first request takes extra time while Ollama loads the model.

When no provider is set up and Ollama answers on `http://localhost:11434`, Caliper detects it at startup with a short loopback probe. No network request leaves this machine. ⌘K, settings, and the side chat then offer **Use Ollama**. That action selects the Ollama preset and an installed model with no settings-file edit. To configure a local server manually:

1. Install a model server, such as Ollama or LM Studio, and download a model with tool support.
2. In settings, choose the Ollama or LM Studio preset. Edit the address if your server listens elsewhere.
3. Choose **List**, then select the model.
4. Choose **Probe**. If the model lacks tool support, choose another model.
5. For LM Studio, type the loaded context length into the Context length field. Requests may fail to fit below 8,192 tokens.

Ollama loads a model with room for its full context length unless you ask for less. That context cache takes memory on top of the model. The app thus asks Ollama for 32,768 tokens for ⌘K and 81,920 tokens for Caliper AI (`caliper-agent`) in the side chat. Ollama unloads the model one minute after its last request.

To change the length, type another value into the Context length field (for ⌘K) or pass `--context-length` to `caliper-agent` (for the side chat). The tag **Context cache about N GB** shows the memory cost of a large context. If a conversation does not fit, the agent refuses to send it and explains why.

If you reach Ollama through the Custom preset, the app cannot set the length, thus you set it yourself. Use one of these methods:

- Start Ollama with `OLLAMA_CONTEXT_LENGTH=32768 ollama serve`. This setting applies to every model.
- Create a copy of the model with a Modelfile that holds `FROM <model>` and `PARAMETER num_ctx 32768`. Then run `ollama create <name> -f Modelfile`.

[Caliper AI Conformance](widget-agent-conformance.md) lists model results on the widget test tasks and explains how to test your own model. A server on another computer works through the Ollama, LM Studio, or Custom address. Your data then leaves your machine, and settings show Remote address.

## GPU Sharing

On a Mac, a local model shares the GPU and memory with a training run that streams into Caliper App. Both slow down. If the model and the run exceed memory together, the whole machine slows as it swaps. While a live run attaches and the provider runs on this machine, the app shows **Shared GPU**. It appears under the presets in settings and after the model name in the ⌘K prompt row. The tag indicates that the model and the run share the same GPU and memory. To reduce load:

- Use a smaller or quantized model while a run trains.
- Keep context length modest, because context cache consumes memory too.
- Unload the model after use. With Ollama, `ollama stop <model>` unloads it at once. Otherwise a model stays loaded for five minutes after its last request.
- Check where the model runs. With Ollama, `ollama ps` shows whether a model runs on GPU or CPU, and its active context length.
- Watch memory pressure in Activity Monitor. If pressure stays high, switch to a hosted preset during a long run.

On a computer with a separate graphics card, model weights consume video memory that the run may need. The same advice applies.

## Side Chat Local Models

The side chat runs your own chat agent, thus it uses any model that your agent supports, local models included. Caliper AI (`caliper-agent`) can serve as that agent. When local Ollama answers on first run, or when settings select the Ollama preset with a model, the side chat offers **Use Ollama** directly. You can also enter the custom command in [Side Chat](side-chat.md#agents) manually. The chat then runs on the local model with no account.

The app cannot detect where an external chat agent runs its model. When your chat agent uses a local model, choose **Local model** in the chat agent picker. While a training run attaches, the chat header then shows **Shared GPU**, and the advice above applies ([Side Chat](side-chat.md#local-models)).

## Key Removal

In settings, choose the preset and then **Remove**. The Key row changes to Not set, the agent started with that key stops at once, and ⌘K offers only Setup and Ask in chat until you enter a key again.

The key also appears in the Keychain Access app as an item under the service `caliper.agent-keys`. Deleting it there has the same effect. If you think someone else saw the key, also revoke it on the keys page of the service. Then it stops working everywhere.

## Python Features

In a packaged install, Settings (**⌘,**) show a **Python Features** section backed by the same private environment as [`caliper setup`](../reference/cli.md#caliper-setup). The list covers **PyTorch**, **Examples**, **Interpretability**, and **Notebook Widgets**. Each row shows **Installed** with a **Remove** button when the stack is present, or an **Install** button to add it on demand. Removal keeps packages that other installed features still need, and removal of **PyTorch** also removes **Examples** and **Interpretability**.

If you skip [First-Launch Setup](../introduction/installation.md#first-launch-setup) on a disk-image install, **Settings** (**⌘,**) also offer base setup actions. Choose **Install** for the `caliper` command and **Set Up** for the private Python environment. Run **Set Up** before you add optional Python features.

## Demos

Settings (**⌘,**) also show a **Demos** section for the built-in and external demos that [`caliper demo`](../reference/cli.md#caliper-demo) manages. Each row shows the demo title, kind (**Built in** or **External**), download size, license list, and current status. Built-in demos such as **MNIST** are bundled inside Caliper App and show **Built in** with no installation action.

External demos such as **Circuit Trace** install into isolated folders under the app-data folder. When you choose **Install** on a **Not installed** demo, Settings show an inline license notice with **Accept & Install** and **Cancel**. Installation starts only after you choose **Accept & Install**, and Settings show progress until the task completes.

| Status | Actions |
|---|---|
| **Built in** | None. Caliper App includes this demo. |
| **Not installed** | **Install** opens the inline license notice. **Unavailable** appears when Python or `uv` is absent. |
| **Installed** | **Remove** deletes the demo folder and frees disk space. **Unavailable** appears when Python or `uv` is absent. |
| **Update available** | **Update** moves the demo to the pinned commit. **Remove** deletes the demo folder. **Unavailable** appears when Python or `uv` is absent. |

Only one setup, feature, or demo task runs at a time, and other action buttons stay disabled until it finishes. If an error occurs, Settings show the error message under the **Demos** title.
