# Reference

Reference holds the technical facts that every area of Caliper shares. Use these pages to look up an exact command, message, format, folder, or term. Each page defines its subject once, and other sections link to it.

```mermaid
flowchart TB
    cli["Caliper CLI"] -->|starts| hub["Hub"]
    cli -->|reads| env["Folders and Environment"]
    hub -->|speaks| wire["Wire Protocol v3"]
    wire -->|carries| msgs["Message Pages"]
    cli -->|reports| refusal["Refusal Messages"]
```

## Command Line

The `caliper` executable starts the Caliper app and runs CLI subcommands. Every subcommand except `dev` runs without a window, and thus scripts and CI jobs can invoke them safely. [CLI](cli.md) gives the usage, startup rules, and search order for instruments. [Instrument Commands](instrument-commands.md) covers subcommands that list, check, install, create, and build instruments. [Shot and Serve Commands](shot-and-serve-commands.md) covers `caliper shot` for PNG capture and `caliper serve` for the session hub.

## Agent Interface

Agents inspect and control a live Caliper session through the Model Context Protocol. [MCP Commands](mcp-commands.md) lists every generated MCP tool name, parameter schema, and reply structure.

## Graphics

Custom visualizations declare compute and draw stages as portable pieces. [Piece Format](piece-format.md) specifies the manifest keys, WGSL entry points, and resource bindings for pieces.

## Python

Scripts import the `caliper` Python package to publish live tensors, scenes, and run controls. [Python API](../python/caliper-lib-api.md) documents every public function, class, and call signature in the package.

## Packages and Dependencies

Caliper ships a desktop application, a Python package, a browser module, `caliper-embed`, and `caliper-sdk`. [Packages and Dependencies](packages-and-dependencies.md) lists each shipped deliverable, every Python extra, and every pinned external dependency.

## Wire Protocol

Protocol v3 carries live data from a script to viewers over one WebSocket. [Wire Protocol](wire-protocol.md) defines the producer, viewer, and hub roles, message types, and versioning. [Wire Frames](wire-frames.md) defines the binary frame layout. Separate pages specify [Session Messages](session-messages.md), [Data Messages](data-messages.md), [Data View Messages](data-view-messages.md), [Run Control Messages](run-control-messages.md), and [Linked Selection Messages](linked-selection-messages.md). [Version 3.2 Changes](wire-protocol-3-2.md) specifies scenes, GPU programs, piece resources, and the draft 3.2 extensions.

## Files and Settings

Caliper stores its files in one app-data folder, and `CALIPER_DATA_DIR` moves that folder. [Folders and Environment](folders-and-environment.md) lists each platform path, every environment variable, and startup log lines. When the host checks an instrument manifest, a failed check produces one refusal message. [Refusal Messages](refusal-messages.md) lists each message, its cause, and the fix.

## Glossary

The documentation uses each technical term with one meaning across all sections. [Glossary](glossary.md) defines terms such as ABI epoch, Caliper app, Instrument, Caliper Embed, and the `caliper` Python package.
