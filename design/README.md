# Design

The pages in this folder hold technical proposals for unbuilt work. They do not belong to the published documentation site. The documentation site under `docs/` describes shipped architecture, developer guides, and user references.

Feature status, dependencies, and milestone order live in `docs/roadmap/milestones.md` and the YAML registry under `roadmap/`. When a proposal ships, its durable architecture moves into `docs/` and the proposal page leaves `design/`. Git history retains the original design notes.

Pages in `design/` name documentation files by path under `docs/` rather than Markdown links, because the two MkDocs sites build separately.

## Site Build

Run the design build or preview server from the repository root with a relative configuration path. Both commands fail if you pass an absolute configuration path or run them inside `design/`.

```sh
mkdocs build --strict -f design/mkdocs.yml
mkdocs serve -f design/mkdocs.yml -a 127.0.0.1:8001
```

## Open Proposals

| Page | Proposal |
|---|---|
| [Instruments Outside the Core](instruments-outside-the-core.md) | External instrument repository extraction, bundle storage, hot reload, URL install, and macOS code signatures |
| [Data and Cloud](data-and-cloud.md) | Local run history, run comparison, session recordings, and the boundary with Caliper Cloud and Caliper Web |
| [Platform Candidates](platform-candidates.md) | Candidate Caliper App and Caliper Instrument SDK capabilities identified during external instrument development |
| [Instrument Registry](registry.md) | Public instrument index at `caliperapp.ai`, Browse tab, SHA-256 verification, and pull-request publication |
| [Renderer Core](renderer-core.md) | Remaining `caliper_gfx` texture migration, single-version graphics services, `HostRenderer` reduction, and Vulkan parity |
| [Scenes](scenes.md) | Additive scene primitives, `text` and `bars` views, shared-memory scene arenas, data views, and `caliper.scene.v1` |
| [Web Geometry](web-geometry.md) | Asynchronous WebGPU pipeline creation, browser frame decoding, byte budgets, parity rows, and Canvas 2D scene fallback |
| [Caliper Agent](widget-agent.md) | Standalone Python runtime packaging for `caliper-agent` and `caliper-mcp`, source preview redraws, and open prompt fixes |
| [Windows Parity](windows-parity.md) | Windows instrument platform, Caliper Python wheels, Winsock streaming and Caliper HTTP API, MSVC builder agents, and `caliper_gfx` Vulkan backend |
| [Caliper Wire Protocol 3.2 Draft](wire-protocol-3-2.md) | Unbuilt timeline stamps, `TEXT` and `BARS` messages, recording cursors, and hub playback |
