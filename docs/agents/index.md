# Agents

Caliper works with AI agents in three ways. This section covers interactive instrument work with an agent and external agent integration. Every agent acts on Caliper App through the same command layer. Thus the app validates each change, records it in the journal, and lets you undo it.

## Agent Roles

The side chat is a pane where your own agent works with you. It supports Claude Code, Codex, Antigravity, opencode, and any other agent that speaks the Agent Client Protocol (ACP). Caliper AI is Caliper's built-in ACP agent. In its widget role, it works on one target at a time, such as a panel or a selection. It shows each change in place for you to accept or reject. [Agent Roles](agent-roles.md) explains when to use each role.

The third way is an agent outside the app. It drives the app through Caliper MCP or Caliper API. An outside agent uses its own token, and the app identifies the sender of each command from that token. When an agent builds a custom view for a live model, [Instrument Design](instrument-design.md) defines the five-step method and verification checks. The generated [Custom Interface Call Card](../reference/ui-call-card.md) lists every public UI call.

## Command Layer

The command layer is the single path for every change. A command that edits the open blueprint waits on an approval card until you approve it. This rule holds for the side chat, Caliper AI, and outside agents. Only your own session token runs commands without review, and the app writes that token to no file. [Caliper API](http-api.md) describes the tokens and the command origins.

```mermaid
flowchart TB
    chat["Side chat"] -->|ACP| layer["Command layer"]
    widget["Caliper AI"] -->|preview| layer
    mcp["Caliper MCP"] -->|HTTP| api["Caliper API"]
    outside["Outside agent"] -->|stdio| mcp
    api -->|token and origin| layer
    layer -->|approval card| you["You"]
    layer -->|journal| blueprint["Blueprint and workspace"]
```

## Agent Setup

The side chat needs no setup beyond an agent on your `PATH`. The app finds the four built-in agents by their commands, and you can add a custom agent by its command line. [Side Chat](side-chat.md) lists the agents and settings.

Caliper AI needs a model provider. You choose Claude, OpenAI, Gemini, OpenRouter, a local server, or any server with an OpenAI-compatible endpoint. [Caliper AI Setup](widget-agent-setup.md) shows the steps. After setup, ⌘K on a panel opens the inline prompt.

An outside agent starts `caliper-mcp` as a stdio server and requires the app to start with `--api`. [Caliper MCP](mcp-server.md) describes the tools and options.
