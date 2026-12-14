# Caliper AI

Caliper AI (`caliper-agent`) is Caliper's built-in Agent Client Protocol (ACP) agent, used inline for single-target ⌘K widget sessions and optionally in the side chat. This page defines the interface between Caliper App and Caliper AI in its widget role. It covers tool scope, preview behavior, and side chat use. [Agent Roles](agent-roles.md) explains both roles, [Caliper AI Setup](widget-agent-setup.md) covers setup, and [Caliper AI Conformance](widget-agent-conformance.md) tests a provider and model against widget tasks.

Three companion pages hold the rest of the reference. [Caliper AI Startup](widget-agent-startup.md) covers startup options, presets, model checks, and context limits. [Caliper AI Session Protocol](widget-session-protocol.md) covers session startup, the context bundle, prompts, and answers. [Inline Prompt](inline-prompt.md) covers the ⌘K surface and settings.

## Tool Scope

The commands that a widget session may use come from one rule. Both Caliper AI and Caliper App read it from `widget_scopes.json`, beside the command table:

| Target | Reads | Edits |
|---|---|---|
| A panel | `blueprint.get`, `blueprint.validate`, `catalog.describe`, `catalog.sample`, `panel.render` | `panel.patch`, `panel.remove`, `layout.place`, `source.add`, `source.patch` |
| A selection | The panel reads and `data.query` | `source.add`, `panel.create`, `layout.place` |
| A dropped file | `blueprint.get`, `catalog.list`, `catalog.describe`, `catalog.sample`, `loader.describe`, `data.query` | `source.add`, `panel.create`, `layout.place` |
| A property of a panel | `blueprint.get`, `catalog.describe` | `panel.patch` |
| A property of a source | `blueprint.get`, `catalog.describe` | `source.patch` |

The agent applies this rule to the command table, not to a fixed list. A read must change nothing. An edit must accept a boolean `dry_run` and must not delete or overwrite saved data. The commands `blueprint.set_text`, `blueprint.new`, `blueprint.open`, `instrument.open`, `layout.set`, `layout.lock`, `data.import`, and all `history`, `instrument`, and `preview` commands never enter a scope. The command `panel.render` leaves the scope when the model lacks vision. The agent answers a call to any other command as an unknown tool, and the call never reaches the app.

A command whose descriptor in the command table sets `"agents": false` belongs to the user. These seven commands are `history.undo`, `history.redo`, `approval.decide`, `chat.get`, `chat.send`, `chat.cancel`, and `chat.answer`. The agent offers none of these commands as a tool in any session, general or widget. If the model calls one anyway, the agent answers as for an unknown tool.

The agent client for Caliper API also refuses the call with `command.not_allowed` before it sends anything. That code matches the refusal code of the command layer. A table without the `agents` field opens every command to agents. To revert a change, the agent makes an ordinary edit for you to review.

Every call of a widget session carries `X-Caliper-Preview` with the session preview id. The agent sends every edit without `dry_run`, thus it applies to the preview and never to the open blueprint. The agent sends no permission request in a widget session, and it never begins, commits, or discards a preview. Only you commit it, with Accept.

## Side Chat Use

Caliper AI (`caliper-agent`) can run in the [Side Chat](side-chat.md) in its general role, either through the **Use Ollama** offer or as a custom agent. One example is a local model through the Ollama preset without an account or key. The side chat sends `session/new` with one Model Context Protocol server entry named `caliper`. That entry specifies Caliper MCP (`caliper-mcp`) with `--api-file <session connection file>`, and its token carries the origin `agent`.

The agent starts no external server process. It calls Caliper API directly through that file, thus its commands run with the origin `agent`. Its edits of the open blueprint wait on approval cards, which the side chat mirrors as rows. Caliper AI recognizes any Model Context Protocol entry named `caliper`, or any entry whose program is `caliper-mcp`. Without such an entry, a session uses `--api-file`.

A session whose entry names no usable `--api-file` (an absolute path) fails with -32602 and `data.code` `agent.no_session_api_file`. An HTTP server entry, which has no arguments, is one example. The agent does not fall back to `api.json`, because that token carries the origin `mcp`.

Each call of a Caliper command carries the command in `_meta.caliper.command` of its `tool_call` update, such as `{"caliper": {"command": "panel.create"}}`. As a result, the side chat shows the call under that command name and folds its approval into its row.
