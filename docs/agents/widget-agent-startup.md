---
kind: reference
---

# Caliper Agent Startup

This page lists the options, presets, checks, and context limits that Caliper App uses when it starts Caliper Agent (`caliper-agent`).

## Agent Startup

The app starts `caliper-agent` as a child process and speaks ACP version 1 on its standard input and output. The app locates the Python runtime through `CALIPER_AGENT_PYTHON` ([Folders and Environment](../reference/folders-and-environment.md)).

```sh
<python> -I -m caliper.agent [--api-file <path>] [--command-table <path>] [--widget-scopes <path>] [options]
```

| Option | Meaning |
|---|---|
| `--api-file <path>` | Connection file for Caliper HTTP API, which gives the loopback address and a token. The app gives its sidecar a dedicated file with origin `agent`. A session whose `session/new` passes Caliper MCP uses that server's file instead ([Side Chat Use](widget-agent.md#side-chat-use)) |
| `--command-table <path>` | The command table as JSON |
| `--widget-scopes <path>` | The scope rule (see [Tool Scope](widget-agent.md#tool-scope)). By default, `widget_scopes.json` beside the command table. Without it, the agent refuses widget sessions |
| `--preset <id>` | A provider preset, which sets the provider and base URL ([Presets](#presets)) |
| `--provider claude\|openai-compatible`, `--base-url <url>`, `--model <id>`, `--effort <level>` | Model endpoint and defaults for a session in the general role |
| `--cache-dir <path>` | Folder for the capability cache that `caliper-agent probe` writes. The agent reads the cached answer for the model at startup |
| `--model-tools yes\|no`, `--model-vision yes\|no`, `--context-length <tokens>` | Explicit model capabilities when the app knows them. Each option overrides the cache |
| `--widget-requests <n>` | Maximum model requests per widget prompt, from 1 to 20. The default is 6 (see Limits in [Answers](widget-session-protocol.md#answers)) |

The Claude key reaches the agent in `ANTHROPIC_API_KEY`. The key for an OpenAI-compatible server reaches it in `CALIPER_MODEL_API_KEY`. A key never appears in command-line arguments. The `-I` flag keeps the workspace folder off the Python import path.

### Presets

Caliper Agent and the key store share one preset table:

| Id | Preset | Base URL | Key |
|---|---|---|---|
| `anthropic` | Claude | `https://api.anthropic.com`, fixed | Required, in `ANTHROPIC_API_KEY` |
| `openai` | OpenAI | `https://api.openai.com/v1` | Required, in `CALIPER_MODEL_API_KEY` |
| `gemini` | Gemini | `https://generativelanguage.googleapis.com/v1beta/openai/` | Required, in `CALIPER_MODEL_API_KEY` |
| `openrouter` | OpenRouter | `https://openrouter.ai/api/v1` | Required, in `CALIPER_MODEL_API_KEY` |
| `ollama` | Ollama | `http://localhost:11434/v1`, or another host with `--base-url` | None |
| `lmstudio` | LM Studio | `http://localhost:1234/v1`, or another host with `--base-url` | None |
| `custom` | Custom | `--base-url`, required | Optional, in `CALIPER_MODEL_API_KEY` |

Every base URL came from the documentation of its service or project on 15 November 2026. The second group lists services and servers reached through the Custom preset. None of them ran live tests for this page.

| Service or Server | Base URL | Preset | Source |
|---|---|---|---|
| OpenAI | `https://api.openai.com/v1` | OpenAI | [openai-python README](https://github.com/openai/openai-python/blob/main/README.md) |
| Gemini | `https://generativelanguage.googleapis.com/v1beta/openai/` | Gemini | [OpenAI compatibility](https://aistudio.google.com/docs/openai) for Gemini |
| OpenRouter | `https://openrouter.ai/api/v1` | OpenRouter | [Quickstart](https://openrouter.ai/docs/quickstart) |
| Ollama | `http://localhost:11434/v1` | Ollama | [OpenAI compatibility](https://docs.ollama.com/api/openai-compatibility) |
| LM Studio | `http://localhost:1234/v1` | LM Studio | [OpenAI compatibility endpoints](https://lmstudio.ai/docs/developer/openai-compat) |
| Mistral | `https://api.mistral.ai/v1` | Custom | [Migration guides](https://docs.mistral.ai/resources/migration-guides) |
| DeepSeek | `https://api.deepseek.com` | Custom | [DeepSeek documentation](https://api-docs.deepseek.com/) |
| Groq | `https://api.groq.com/openai/v1` | Custom | [OpenAI compatibility](https://console.groq.com/docs/openai) |
| llama.cpp server | `http://127.0.0.1:9931/v1`, default host and port | Custom | [Server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) |
| vLLM | `http://localhost:8000/v1` | Custom | [Quickstart](https://docs.vllm.ai/en/latest/getting_started/quickstart/) |
| `mlx_lm.server` | `http://localhost:8080/v1` | Custom | [HTTP model server](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/SERVER.md) |

You always choose the model. The Claude, OpenAI, Gemini, and OpenRouter presets accept no other base URL, thus each preset key goes only to its own host. A base URL must be an `http` or `https` address without a user name, password, query, or fragment. Any other address causes the agent to exit with 2. The answer to `initialize` reports the choice and any warnings for the pane:

```json
{"_meta": {"caliper": {"provider": {"preset": "lmstudio", "api": "openai-compatible",
  "base_url": "http://192.0.2.10:1234/v1", "host": "192.0.2.10", "loopback": false,
  "warnings": [{"code": "remote_host", "message": "..."}, {"code": "unencrypted", "message": "..."}]}}}}
```

The agent emits `remote_host` for a local preset or Custom entry on a non-loopback host, because prompts and workspace data leave the machine. It emits `unencrypted` for plain `http` to a remote host.

The agent scrubs the configured key from everything it writes. It also scrubs text shaped like a Claude key (`sk-ant-`), an OpenRouter key (`sk-or-v1-` and 64 hexadecimal digits), or a Google key (`AIza` and 35 characters).

When `CALIPER_AGENT_OFFLINE=1` is set, the agent connects to no model server off loopback. It answers `session/new` and `session/prompt` with an error whose `data.code` is `agent.offline`. Exceptions are a scripted model, a stubbed transport, and a loopback server.

## Model Checks

`caliper-agent probe` checks model capabilities and prints one JSON object on standard output. App settings run it when you pick a model:

```sh
<python> -I -m caliper.agent probe --preset ollama --model <id> --cache-dir <settings folder>
```

For an OpenAI-compatible server, the probe lists server models and sends two streaming requests. One asks the model to call a tool with fixed arguments, and one asks it to name the color of a small PNG. Each request allows at most 1,024 output tokens and uses a 30-second silence watchdog instead of a fixed total cap. The watchdog resets when tokens arrive, and `CALIPER_PROBE_SILENCE_S` or `CALIPER_PROBE_SILENCE_MS` overrides the silence limit. The probe records the context length when the server reports one.

For a server on this machine, the probe also queries Ollama `POST /api/show` for model metadata, which loads nothing. It stores the bytes of context cache per token as the quirk `kv_bytes_per_token`. A non-Ollama server answers 404, and the probe stores nothing. Metadata context length is the model maximum rather than the active server setting, thus the probe ignores it. After the test requests load the model, the probe reads Ollama `GET /api/ps` for the active context length. If that call fails, the context length stays unknown.

For the Ollama preset, both test requests go to the Ollama chat endpoint with the preset context length, as agent requests do (see [Ollama Chat Endpoint](#ollama-chat-endpoint)). That context length becomes the answer with source `preset`. For Claude, the probe reads the Anthropic models endpoint and spends no tokens. The key comes from the environment, as for the agent.

| Option | Meaning |
|---|---|
| `--preset <id>`, `--provider`, `--base-url` | The provider configuration, as for the agent |
| `--cache-dir <path>` | Cache answers in `model-capabilities.json` in this folder, and reuse fresh answers (30 days) |
| `--refresh` | Probe again even when a fresh cache entry exists |
| `--list-models` | List server models only, with no test requests |
| `--no-vision-probe` | Skip the image request |
| `--set tools=yes\|no\|auto`, `--set vision=yes\|no\|auto`, `--set context_length=<tokens>\|auto` | User override stored in the cache until set to `auto`. Sends no network request |

| Field | Meaning |
|---|---|
| `models` | Server model list, or `null` when unavailable or served from cache |
| `capabilities` | `tools`, `vision`, and `context_length`, each `{"value", "source", "detail"}`, with `source` in `probe`, `server`, `known`, `preset`, `override`, `default`, or `unknown` |
| `can_drive_caliper` | `false` when the model lacks tool support |
| `probe`, `overrides`, `quirks` | Cached probe answers, user overrides, and server quirks (`strict`, `max_tokens_field`, `reasoning_field`, `streamed_arguments`, and `kv_bytes_per_token`) |
| `probed_at`, `from_cache`, `stale` | Probe timestamp and cache status |
| `errors`, `warnings` | Reasons an answer is unknown (`probe.unreachable`, `probe.key_rejected`, `probe.timeout`, or `probe.cut_off`) and warnings such as a context length below 8,192 tokens |

The command exits with 0 when it prints its answer and with 2 for bad usage. The base URL rules match those of the agent.

## Model Assumptions

For each capability, the agent uses the first available source at startup: a command-line option, a user override in the cache, a fresh probe answer, or the default. The default assumes tool support and vision until the server refuses them. For an OpenAI-compatible model, the default assumes a context length of 8,192 tokens. For Claude, the default context length stays unknown.

A model without tool support cannot drive Caliper App. For such a model, `session/new` fails with error -32602 and `data.code` `agent.no_tools`. The error names the model and answer source, with a message that the pane can display. Every other `session/new` answer reports model capabilities, and the app passes them to `build_context_bundle()` for context sizing and render inclusion:

```json
{"_meta": {"caliper": {"model": {"id": "qwen3.8:27b", "tools": true, "vision": false, "context_length": 32768,
                                  "sources": {"tools": "probe", "vision": "probe", "context_length": "override"}}}}}
```

A model without vision receives no image and no `panel.render`. When context length is known, a request asks for at most half of it as output.

## Ollama Chat Endpoint

The OpenAI-compatible endpoint of Ollama accepts no context length. It ignores `options.num_ctx`, thus Ollama loads the model at its own default length. For a model with a large context window, the context cache alone can consume significant memory. The Ollama preset thus sends chat requests to the native Ollama `/api/chat` endpoint. Each request sets `options.num_ctx` and a `keep_alive` of 60 seconds. As a result, the model loads with that context length and unloads a minute after its last request. Model discovery still uses `/v1/models`. Every other preset, LM Studio and Custom included, stays on the OpenAI-compatible endpoint.

| Role | Context Length (`num_ctx`) | Setting |
|---|---|---|
| Caliper Agent in its widget role (⌘K) | 32,768 tokens | Context length in Caliper Agent settings (a cache override), or `--context-length` |
| Caliper Agent in its general role (side chat) | 81,920 tokens | `--context-length` on its command line |

These defaults fit the first request of each role. The general role needs more room because it exposes every command of the table as a tool, and context grows with each tool result.

When the agent chooses context length, it prevents silent server truncation. Each request instructs Ollama to refuse an oversized prompt (`truncate: false`) and to keep the front of the context during a reply (`shift: false`). Before each model request, the agent estimates prompt tokens from the previous server count plus subsequent deltas, thus the estimate stays at or above the actual count. If the request would leave less than an eighth of the context (at most 4,096 tokens) for output, the agent sends nothing. Otherwise, it caps output tokens to the space left.

A request that exceeds context, by estimate or by server refusal, ends the turn with stop reason `max_tokens`, which the app displays as LIMIT. The turn also sends a message with status `context_full`. The message explains that the conversation no longer fits the model context and suggests a fresh start or a larger context length. A reply that hits the context limit also ends with `max_tokens`, and none of its tool calls run. For servers whose context length the agent did not choose, the agent skips this pre-check.
