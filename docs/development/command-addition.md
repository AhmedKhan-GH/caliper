# Command Addition

Caliper routes all UI actions, Caliper MCP tools, Caliper HTTP API calls, and agent edits through one canonical command table. One table addition updates schema validation, journal records, permission checks, and generated references together.

## Minimal Command Workflow

A minimal read or session command edits five source files and regenerates two outputs. The descriptor table in `src/builder/commands/command_table.cpp` defines 97 commands across `kFragments[]`, `kRows[]`, and `kEffects[]`.

Follow these steps to add a minimal read or session command:

1. Add schema fragments in `kFragments[]`, append the row in `kRows[]`, and add `kEffects[]` in `src/builder/commands/command_table.cpp`.
2. Run `caliper_builder_command_table --write src/builder/commands/command_table.json` to regenerate the JSON table.
3. Run `python3 scripts/generate_mcp_reference.py --write` to update [Caliper MCP Commands](../reference/mcp-commands.md).
4. Implement the handler in a domain file under `src/builder/session/` such as `session_catalog.cpp` or `session_blueprint.cpp`.
5. Bind the command inside `Session::Impl::bind_all()` in `src/builder/session/session.cpp`.
6. Update `kV0[]` and flag checks in `src/builder/commands/tests/test_command_table.cpp` and `src/builder/commands/tests/test_permissions.cpp`.

## Transport and Agent Exposure

After table registration and session binding, every surface exposes the command automatically with zero transport edits. Caliper MCP (`caliper-mcp`, `src/builder/mcp/`) exposes descriptors as Model Context Protocol tools, and `ApiServer` (`src/host/api/api_server.cpp`) serves them over Caliper HTTP API. Caliper Agent (`caliper-agent`, `src/builder/agent/caliper_agent/tools.py`) derives tool definitions from `src/builder/commands/command_table.json`, and ACP side chat (`src/host/builder/side_chat.cpp`) calls the same session queue.

## Specialized Command Categories

Specialized commands require hooks beyond the minimal workflow. This applies to blueprint edits, widget previews, host window calls, worker I/O, and deferred interpretability RPC.

| Command Category | Primary Files | Behavioral Rule |
|---|---|---|
| Blueprint edits | `src/builder/session/blueprint_edit.cpp`, `src/builder/session/session.cpp` | Set `CommandEffect::edit` and bind via `Impl::blueprint_edit` for dry runs, previews, and undo steps |
| Widget-scoped commands | `src/builder/commands/widget_scopes.json`, `src/builder/session/session_preview.cpp`, `src/builder/session/session_permissions.cpp` | List under `targets`, require boolean `dry_run` for edits, and check scope in `Session::Impl::check_scope()` |
| Host-bound commands | `src/builder/include/caliper_builder/session/session.h`, `src/builder/session/session.cpp`, `src/host/builder/app_session.cpp`, `src/host/builder/approval_cards.cpp` | Add a `SessionHost` method, bind in `Session::set_host()`, and format card text in `approval_what()` |
| Worker commands | `src/host/builder/app_session.cpp` | Add slow I/O commands such as `loader.run` to `runs_on_worker()` to protect the 4 ms frame budget |
| Deferred interpretation RPC | `src/builder/session/intervene_commands.cpp`, `src/builder/include/caliper_builder/session/run_control.h` | Submit via `interpretation_command()` and `RunControl::interpret()`, then poll with `request_id` only |

Blueprint-edit commands apply pure transforms to a copy of `blueprint::Blueprint`, validate the copy, and return a unified diff. Widget-scoped edits must stay outside `never` and `never_groups` in `src/builder/commands/widget_scopes.json`. `Session::Impl::check_scope()` in `src/builder/session/session_preview.cpp` confines preview edits to the target panel or source. Commands that overwrite saved files or execute Python code register content-bound or Python approval checks in `src/builder/session/session_permissions.cpp`.

Deferred interpretation commands cover `feature.dictionary`, `feature.show`, `feature.examples`, `trace.run`, `trace.status`, `trace.read`, `patch.sweep`, and `trace.validate`. They route through `interpretation_command()` in `src/builder/session/intervene_commands.cpp`. The handler checks prompt length (4,096 UTF-8 bytes) and payload size (256 KiB), then calls `RunControl::interpret()`. A follow-up poll sends only `request_id` and sets `output.no_effect = true`, and the registry skips journal records and undo steps.

## Command Rules and Tool Order

Command names must match `group.verb` within 64 characters (`check_command_name()` in `src/builder/commands/command.cpp`). The group matches `[a-z][a-z0-9]*`, and the verb matches `[a-z][a-z0-9_]*`. Four words are forbidden inside any command name: `mode`, `rule`, `permission`, and `allow`. The test `src/builder/session/tests/test_agent_modes.cpp` enforces this ban, and no agent can alter permission modes or saved rules.

Schema property names in `args` and `result` must never contain secret words: `token`, `secret`, `password`, `api_key`, `apikey`, `authorization`, or `key`. `src/builder/commands/tests/test_command_table.cpp` fails on any match outside the allowlist (`key`, `keys`, `positive_token`, `negative_token`). Every schema also stays inside the 16 JSON Schema keywords enforced by `src/builder/commands/schema.cpp`. Those keywords are `type`, `properties`, `required`, `additionalProperties`, `items`, `minItems`, `maxItems`, `enum`, `minimum`, `maximum`, `minLength`, `maxLength`, `pattern`, `description`, `title`, and `default`. All object schemas set `additionalProperties: false` unless their result path appears in `command_table_open_paths()`.

In `src/builder/agent/caliper_agent/tools.py`, `choose_strict()` selects at most 20 strict tools (`MAX_STRICT_TOOLS = 20`, `MAX_STRICT_OPTIONAL = 24`, `MAX_STRICT_UNION = 16`). Selection places write commands (`mutates = true`) first and breaks ties by index in `src/builder/commands/command_table.json`. Always append new rows at the end of `kRows[]` in `src/builder/commands/command_table.cpp` to keep prior strict-tool assignments and prompt cache prefixes stable.
