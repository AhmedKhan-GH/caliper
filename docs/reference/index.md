# Reference

Reference holds the technical facts that every area of Caliper shares. Use these pages to look up an exact command, message, format, folder, or term. Each page defines its subject once, and other sections link to it.

```mermaid
flowchart TB
    cli["Caliper CLI"] -->|starts| hub["Hub"]
    cli -->|reads| env["Folders and Environment"]
    hub -->|speaks| wire["Caliper Wire Protocol"]
    wire -->|carries| msgs["Message Pages"]
    cli -->|reports| refusal["Refusal Messages"]
```

## Command Line

The `caliper` executable starts Caliper App and runs Caliper CLI subcommands. Every subcommand except `dev` runs without a window, and thus scripts and CI jobs can invoke them safely. [Caliper CLI](cli.md) gives the usage, startup rules, and search order for instruments. [Instrument Commands](instrument-commands.md) covers subcommands that list, check, install, create, and build instruments. [Shot and Serve Commands](shot-and-serve-commands.md) covers `caliper shot` for PNG capture and `caliper serve` for the session hub.

## Agent Interface

Agents inspect and control a live Caliper session through Caliper MCP over the Model Context Protocol. [Caliper MCP Commands](mcp-commands.md) lists every generated tool name, parameter schema, and reply structure.

## Graphics

Custom visualizations declare compute and draw stages as portable pieces. [Piece Format](piece-format.md) specifies the manifest keys, WGSL entry points, and resource bindings for pieces.

## Python

Scripts import Caliper Python to publish live tensors, scenes, and run controls. [Caliper Python Reference](../python/caliper-lib-api.md) documents every public function, class, and call signature in the package.

## Packages and Dependencies

Caliper ships Caliper App, Caliper Python, Caliper Web, Caliper Embed, and Caliper Instrument SDK. [Packages and Dependencies](packages-and-dependencies.md) lists each shipped deliverable, every Python extra, and every pinned external dependency.

## Registries

Caliper records shared versions, epochs, command tables, piece limits, and dependency pins in canonical registry files. [Registries](registries.md) lists each source file, its generated code or documentation targets, and the command that updates them.

## Caliper Wire Protocol

Caliper Wire Protocol carries live data from a script to viewers over one WebSocket. [Caliper Wire Protocol](wire-protocol.md) defines the producer, viewer, and hub roles, message types, and versioning. [Wire Frames](wire-frames.md) defines the binary frame layout. Separate pages specify [Session Messages](session-messages.md), [Data Messages](data-messages.md), [Data View Messages](data-view-messages.md), [Run Control Messages](run-control-messages.md), and [Linked Selection Messages](linked-selection-messages.md). [Caliper Wire Protocol 3.2](wire-protocol-3-2.md) specifies scenes, GPU programs, piece resources, and the draft 3.2 extensions.

## Files and Settings

Caliper stores its files in one app-data folder, and `CALIPER_DATA_DIR` moves that folder. [Folders and Environment](folders-and-environment.md) lists each platform path, every environment variable, and startup log lines. [Product Limits](limits.md) lists every runtime budget, watchdog interval, streaming rule, input bound, and tuning constant. When Caliper App checks an instrument manifest, a failed check produces one refusal message. [Refusal Messages](refusal-messages.md) lists each message, its cause, and the fix. [Refusal Codes](refusal-codes.md) lists every two-part `domain.reason` code that Caliper returns for refusals, errors, and warnings.

## Glossary

The documentation uses each technical term with one meaning across all sections. [Naming](naming.md) lists canonical product names, identifier separator rules, shared constants, and retired terms. [Glossary](glossary.md) defines terms such as Instrument ABI, Caliper App, Instrument, Caliper Embed, and Caliper Python.
