# Side Chat

The side chat is a pane in Caliper App where your own agent works with you over the Agent Client Protocol (ACP). It supports Claude Code and Codex through their adapters, Antigravity, opencode, and any other ACP agent that you add by command. [Agent Roles](agent-roles.md) explains when to use the side chat and when to use Caliper AI. When you ask the chat agent for a custom model view, [Instrument Design](instrument-design.md) explains the design method and lint rules.

## Side Chat Access

⌘L Chat in the page bar (Ctrl+L Chat elsewhere) opens and closes the side chat on the blueprint page and on the live page. The button shows a bronze outline while the chat stays open. The chat occupies the right column of the window. It takes 28 % of the window width and at least 300 points, and the minimum grows with the text scale. The page bar, run bar, status bar, jobs tray, and approval cards keep their places, and the page fills the space beside the column.

The chat stays open when the page changes. For each un-staged `blueprint.new`, `blueprint.open`, and `instrument.open` from the chat agent, the app shows the blueprint page. When the agent stages a draft with `staged: true`, the app holds it offscreen until `blueprint.check` passes and reveals the verified instrument. Thus you see the verified blueprint beside the same conversation. A library instrument page is the exception, because an agent never closes it. There the blueprint opens in the session, the page stays, and Activity says how to switch to it ([Caliper CLI](../reference/cli.md)).

The app stores chat settings in `side-chat.json` in the app-data folder ([Folders and Environment](../reference/folders-and-environment.md)). The file holds the chosen agent, the custom agent name and command line, and whether the app offers the "always allow" options of an agent. It also holds the agent ids marked as local (`local_model_agents`) and whether the chat is open. It never stores a key.

## Agents

The app detects four agents by checks for their commands on `PATH`. It runs no program during detection.

| Agent | Launch Command | Required on `PATH` |
|---|---|---|
| Claude Code | `npx -y @agentclientprotocol/claude-agent-acp` | `npx` and `claude` |
| Codex | `npx -y @agentclientprotocol/codex-acp` | `npx` and `codex` |
| Antigravity | `agy acp` | `agy` |
| opencode | `opencode acp` | `opencode` |

A custom agent has a name and one command line. The app splits the line into words as a POSIX shell does, with single quotes, double quotes, and backslashes only. It supports no variables, globbing, or redirection, and it executes the program without a shell. The chosen agent and the custom command belong to app settings, never to a workspace.

Caliper AI (`caliper-agent`), which powers ⌘K ([Caliper AI](widget-agent.md#side-chat-use)), can also run in the side chat. When no provider is set up and local Ollama answers on its default loopback address, the side chat offers **Use Ollama** in the NO AGENT view and in the agent picker. That action runs Caliper AI on the Ollama preset and an installed model with no settings-file edit. The same offer appears when settings already select the Ollama preset with a model.

You can also configure Caliper AI manually as a custom agent. It needs a Python interpreter with its dependencies and an Ollama model that supports tool calls. The command line is:

```text
/usr/bin/env PYTHONPATH=/path/to/caliper/python /path/to/python -P -m caliper.agent --preset ollama --base-url http://127.0.0.1:11434/v1 --model <model>
```

You can wrap this line in a small shell script and enter its absolute path as the custom command. On macOS, when Caliper App opens from Finder or the Dock (`SHLVL` and `TERM` unset), it reads the login-shell `PATH` and environment once at startup. This step uses `CALIPER_LOGIN_SHELL` with a two-second hang guard, thus coding agents and custom commands on that `PATH` start normally. Caliper AI connects to Caliper API through the connection file of its session. Thus its edits wait on approval cards like those of any other chat agent.

The chat agent uses its own login. When it reports that it needs a login, the pane shows LOGIN with the login methods that the agent names. The app never asks for a key and runs no login flow. Sign in from your own terminal and choose Restart.

## Agent Startup

The chat agent starts when you send your first message. The app starts its command with the workspace folder as the working folder and sends three items:

- `initialize` with protocol version 1. The app declines file-system and terminal capabilities, thus the agent uses its own file and shell tools under its own permission settings.
- `session/new` with the workspace as `cwd` and one Model Context Protocol server entry named `caliper`. That entry launches Caliper MCP (`caliper-mcp`) from this build with the arguments `--origin agent --api-file <session connection file>`.
- Before the first message, a block for the assistant (`annotations.audience: ["assistant"]`). The block instructs the agent to edit blueprints through `caliper` tools and not to ask before it calls one, because the app asks the person. For question-only requests, it directs the agent to `docs/agents/instrument-design.md` to choose one primary geometric visual and continuous control without a widget list. It also directs the agent to stage drafts with `staged: true` and pass `blueprint_check` offscreen before first display.

`caliper-mcp` requires Caliper API. If the app started without `--api`, the side chat starts the HTTP interface on `127.0.0.1` at a free port and reports it in the conversation, the Event Log, and the status bar. It stops the HTTP interface when the chat agent exits, unless Open in browser issued a link from it ([Caliper API](http-api.md#app-startup)).

The connection file belongs to the session and is never `api.json`. Its token belongs to the chat agent and carries the origin `agent`. The app revokes the token and removes the file when the session ends. The origin comes from the token and not from `--origin`. The app validates, journals, and reviews commands that the agent sends through the HTTP interface. The agent never receives your session token.

## Pane

The pane sits in the lower part of the right column, under Selection and Properties. In build mode on the blueprint page, it sits under Properties ([Builder Pane](../builder/builder-pane.md)). The header shows CHAT, the app mode for the chat agent (see [Modes](#modes)), the agent name, and Shared GPU when it applies (see [Local Models](#local-models)). It also shows the agent version, the agent mode, and a state tag. A FAULTS chip marks dropped agent messages, and Restart appears when the agent must start again.

| Tag | State | Action |
|---|---|---|
| STARTING | The agent starts and opens its session | |
| RUNNING | A turn runs | Cancel in the input row |
| STALLED | The agent sent no output for 30 seconds in a turn (`CALIPER_ACP_SILENCE_MS` overrides the limit) | Cancel, Restart |
| STOPPING | A cancel waits for the agent to end the turn | Restart |
| LOGIN | The agent needs a login | Restart |
| EXITED | The agent process ended. The tag shows the exit status and the last line of standard error | Restart |
| FAILED | The agent failed to start, for example because it speaks another protocol version | Restart |
| NO AGENT | No agent was found and no custom command is set | Use Ollama (when local Ollama answers), Custom command |

The conversation holds your messages, the agent text, its thoughts as one line, and its plan. Each tool call appears as a row with its command name or title and its status (`pending`, `running`, `done`, `failed`, or `stopped`). Each turn ends with one word: DONE, STOPPED, DECLINED, LIMIT, or FAILED.

**Agent text** renders a small subset of Markdown: **bold**, `inline code`, fenced code blocks, bulleted and numbered lists, and paragraphs. Everything else appears as plain text with its marks removed: headings, emphasis, link and image text, HTML tags, quotes, and table rows. Nothing in the text is clickable or loads remote data. The app parses only the first 64 KiB of a message as Markdown, and any line over 2,000 bytes or paragraph over 8,000 bytes appears as plain text. The conversation keeps the exact text that the agent sent.

**Agent permission requests** appear as cards with the file, the change, and one button for each option that the agent offers. For a `*.blueprint.toml` file, the change appears as the compact diff of the approval cards, and Diff shows the full diff. For any other file, the change appears as a unified diff. The "always allow" option of an agent appears only when settings allow it.

**Command approvals.** A command that needs your approval, such as an edit of the open blueprint while review is on, waits on an approval card at the bottom of the window. The conversation shows one row for it, APPROVAL with the command and "waiting". After you decide, the row folds into the group of its call. If the content that a card showed changes while it waits, your approval no longer holds. Then a new card replaces the old one, and the row keeps waiting.

**Turn Undo.** When you send a prompt, the app opens an undo group for the token of that chat. The group ends when ACP reports that the turn ended. Undo appears below the prompt while its step is the newest step. Click Undo to reverse all edits in that step, including edits you approved on separate cards. If you edit the instrument during a turn, subsequent agent edits form a new step. An explicit command group takes precedence over the turn group.

An edit you approve after the turn ends gets its own step. An automatic turn can take more than one step when another edit would exceed the history byte limit. One Undo reverses an accepted preview. The history discards older steps when it needs space.

**Groups.** Consecutive calls of the same command fold into one row with the count, the approval outcome, and the status, such as "source.add ×9 · approved · done". A click opens the row. A group with a failed call, or with an approval that was denied, timed out, or failed, uses bronze text and starts open. A single call without an approval stays a plain row.

**Input.** The input is one line that grows to six lines with Shift+Enter or Command+Enter. Enter sends the message, and Shift+Tab changes the app mode. The agent picker beside it lists the agents by name, with NOT FOUND for those absent from `PATH`, plus Custom command and Local model.

## Modes

The app decides which agent commands wait for your approval card, regardless of what the agent itself asks. The mode appears as the framed word after CHAT in the header, and a click opens its menu. Shift+Tab steps through the first three modes while the input has keyboard focus.

| Mode | Behavior |
|---|---|
| Ask | Edits of the open blueprint and commands that delete or overwrite saved data or run a Python loader wait for your card. This is the default. |
| Accept edits | Edits of the open blueprint apply at once. Every other command that required a card still asks. |
| Read only | The agent can read and propose (dry runs and preview edits). The app refuses every other change and tells the agent why. |
| Allow all | Commands run without a card, except an overwrite of a saved instrument or the replacement of a blueprint with unsaved changes. Run commands, managed runs, and Python loaders run without a card. You choose it from the last menu item or in settings. The app saves it, and it stays on after a restart until you choose another mode. While it is on, a banner, ALLOW ALL with End, stays under the header, and the status bar shows `allow all for side chat`. End sets Ask. If the app cannot save the change, the banner stays with "Still saved" and settings explain why. |

A command that runs without a card because of a mode or rule appears as an APPLIED row that names what allowed it. An approval card for the chat agent offers Allow once, Allow always for this session, Always allow `<command>`, and Deny. The app saves Always allow rules for this agent.

Settings (⌘,) configure the saved mode of the side chat and of Caliper MCP clients, Allow all included. They list saved rules under Permissions, each with Revoke. The modes and rules live in `agent-permissions.json` in the app-data folder, readable and writable only by you. The app reads Allow all only from a file without errors. No command, endpoint, Model Context Protocol tool, environment variable, command-line flag, or blueprint sets a mode.

An agent with its own file access can edit `agent-permissions.json`, thus the file gives no protection against such an agent. A Python loader or a managed run is your own code, and it can also edit this file. Under Allow all, such code runs without a card. Modes do not affect Caliper AI in its widget role (⌘K), because its changes always wait in a preview until you choose Accept.

## Local Models

Your chat agent may run its model on your own machine, such as opencode with a model from Ollama. The app cannot detect where an external chat agent runs its model, thus you mark it yourself. Choose Local model in the agent picker to set or clear the mark for the chosen agent. The mark attaches to the agent id, thus it returns when you choose the same agent again. When you choose **Use Ollama** on a loopback address, the app sets the local mark automatically.

While a training run streams into the app (the app attaches to a live session) and the chosen agent carries the mark, the chat header shows **Shared GPU** after the agent name, framed in bronze. The model and the run then share the same GPU and memory. [GPU Sharing](widget-agent-setup.md#gpu-sharing) gives advice for that case.

## Ask in Chat Action

Ask in chat in the Caliper AI prompt on the blueprint page opens the side chat with a draft. The draft holds your request in the input and, above it, one chip for each context block. The blocks hold the blueprint fragment of the target, its sources, the panel render, the widget conversation, the preview diff marked as not applied, and the target ids. The app sends nothing until you submit the draft, and Clear drops the context. The app sends the blocks as embedded resources if the chat agent accepts them and as text if not. A handoff in the app omits the panel render.

## Conversation Commands

Four commands read the side chat conversation and act on it as the pane does. Only your own UI in the desktop application sends them, with the origin `ui`. The app refuses them for every other origin. Caliper MCP and Caliper AI do not offer them as tools. Thus an agent cannot write to its own conversation or answer its own permission request.

| Command | Action |
|---|---|
| `chat.get` | Returns the header and the items that changed after a stamp |
| `chat.send` | Sends a message, as Enter in the input does |
| `chat.cancel` | Stops the turn that runs, as Cancel does |
| `chat.answer` | Answers a permission request of the agent with one of its options |

Each change of an item takes the next value of one counter, the change stamp, and the item keeps the stamp of its last change. A reader keeps the `stamp` of its last result and sends it as `since` in the next call. The result then holds only the items that changed, in the order of their changes. The `serial` of an item gives its place in the conversation. When `more` is true, the next call starts after the stamp of the last item. A page holds at most the JSON of a `data.query` page (8 MiB), and at least one item.

The conversation keeps 4,000 items and drops the oldest items when it is full. A reader with a stamp from before the drop gets the full conversation again with `reset` true, and replaces the items that it holds. The `trim_stamp` of each result is the stamp of the last drop, or 0, and a window that sees it change forgets the view state of the items that went. The header of each result holds the state of the chat, the agent name, its version, its mode and its state tag. It also holds the stalled flag, the GPU note and the app mode for the agent. The state is `none` before the app makes the chat.

`chat.send` follows the rule of one turn at a time. During a turn, or while a message waits for the agent to start, the app refuses it with `acp.turn_active`. Without an agent the app refuses it with `chat.no_agent`. A message makes the chat when it does not exist, but it does not open the pane. The text and the draft in the input of the pane stay as they are. If the agent cannot start, the conversation shows a FAILED row, and the result has the state `failed`.

`chat.answer` names the permission request by the `serial` of its item and the option by its `id`. A request that you answered or that the agent withdrew is closed. The app refuses an answer to a closed request with `acp.unknown_permission`, and the message names the outcome. These commands do not choose the agent, restart it, clear the draft, undo a turn or change a mode. Those actions stay in the pane.

The event `chat` of `events.wait` marks a change of the conversation ([Events](run-control-and-events.md#events)). It holds the state and the stamp, never the text, because every origin that reads events can read it. The app adds at most one `chat` event in a frame: when an item appears, when the status of an item changes, or when the header changes. A change of the header, such as the state, the stalled flag or a mode, also takes a stamp. A text that only grows adds no event, thus a long reply does not push other events out of the ring. A reader that shows the text while it grows calls `chat.get` with its stamp.
