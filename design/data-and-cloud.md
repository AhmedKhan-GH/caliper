# Data and Cloud

This page plans the data that Caliper App keeps on the local machine: run history, run comparison, and replayable session recordings. It also defines the boundary between Caliper App and the planned online products Caliper Cloud, Caliper Compute, and Caliper Web. The roadmap (`roadmap/runs.yml` and `docs/roadmap/milestones.md`) gives the order and status.

## Product Boundary

Caliper App is a desktop app with a local database. Run history, run comparison, and session recording and replay belong to the app, and it stores them on the local machine. The app never requires an account or a server, and it stays local-first.

What moves work to Caliper Cloud, Caliper Compute, and Caliper Web is online collaboration: history sync and sharing, teams and permissions, hosted storage, and hosted compute. They are separate products that come later:

- **Caliper Cloud** stores your own instruments, blueprints, workflows, history, and recordings in the cloud and keeps them in sync across machines. It runs no compute.
- **Caliper Compute** runs hosted compute sessions on Sternbild's GPUs for models larger than local hardware holds.
- **Caliper Web** is the browser workspace.

Caliper Hub, the registry and exchange of instruments and widgets, is a third product. Phase 4 of the roadmap plans it as [Instrument Registry](registry.md). The app can install from it but never needs it, because sideloading keeps working.

## Local History and Recording

These features are planned for Caliper App after Phase 1 and after the streaming work. They build on what the app keeps under its app-data folder (see `docs/reference/folders-and-environment.md`): the DuckDB-backed data service and the metrics and artifacts stores.

- **Run history.** The app keeps the runs that the metrics and artifacts stores record and shows them as a history that outlives each session.
- **Run comparison.** The app shows two or more runs from that history side by side.
- **Recording and replay.** The app records a session to a file and replays it later with no server, and thus a user can reopen or share a session file. The recording format shares its snapshots with the Caliper Net wire protocol (`docs/reference/wire-protocol.md`), which explains why this work follows the streaming work.

## Caliper Cloud, Caliper Compute, and Caliper Web

Caliper Cloud, Caliper Compute, and Caliper Web offer those online capabilities, and they are planned in outline only:

- Synced and shared app history
- Teams and permissions
- Hosted storage
- Hosted compute sessions that reach a browser through network streaming (`docs/python/network-streaming.md`), drawn by Caliper Web

Both are separate, later products, and they live outside this repository. They use the same database schema, the same recording format, and the Caliper Net wire protocol as the app. As a result, app data moves to them unchanged and the app needs no changes for them.

## Security

The network and compute security of Caliper Compute and Caliper Web get a dedicated review before any service hosts user workloads. The streaming roadmap (`roadmap/streaming.yml`) tracks the matching security review before any session leaves the machine.
