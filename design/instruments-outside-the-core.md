# Instruments Outside the Core

Caliper App should ship with no instruments and name none. Instruments are built, stored, and installed outside the core repository, and adding one never requires editing the host. This page holds the unbuilt parts of that plan. The registry is a separate plan, [Instrument Registry](registry.md).

The built parts are described in the documentation pages: Caliper Instrument SDK and `caliper_add_instrument()` in Caliper Instrument SDK Package (`docs/instruments/sdk-package.md`), search order and copy selection in Compatibility and Epochs (`docs/development/compatibility-and-epochs.md`), dock hints in `caliper.ui.v1_1` (`docs/instruments/services/caliper-ui-v1-1.md`), and folders and variables in Folders and Environment Variables (`docs/reference/folders-and-environment.md`). Caliper CLI subcommands, including `caliper dev` and `caliper install <folder>`, appear in Caliper CLI (`docs/reference/cli.md`). The roadmap (`roadmap/core.yml`) tracks the `.caliperapp` bundle format and the entry points for hot reload.

## Planned Changes

### Moving the Instruments Out

- First-party instruments move to one `caliper-instruments` repository with their history, rather than one repository each. The history is extracted with `git filter-repo` rather than copied as a fresh start, because it records how each instrument was built.
- `CALIPER_BUILD_INSTRUMENTS` goes away with them.
- `examples/hello_world` and `examples/mnist` stay, because the tutorials embed them and the tests load them.

### Caliper Instrument SDK Distribution

Caliper Instrument SDK ships as a release asset beside Caliper App. A separate Caliper Instrument SDK repository can wait until outside contributors exist.

### Hot Reload

`caliper dev <folder>` starts the app with that folder searched first, but it does not reload an instrument whose library is rebuilt. Reloading is proposed for later as hot reload.

### URL Installation

- `caliper install <url>` is proposed for later. It downloads a `.caliperapp` bundle, checks its SHA-256 digest, places it, and handles the quarantine flag under the [signing policy](#signing-on-macos).
- A Browse tab that reads the registry comes later ([Instrument Registry](registry.md)).

## Where Instruments Are Stored

| What | Where |
|---|---|
| Source | The instrument's own repository. First-party instruments in `caliper-instruments`, private instruments in private repositories |
| Releases | The instrument repository's releases, as `<id>-<version>-<platform>.caliperapp.zip`, linked from the registry |
| Shipped with the app | `Caliper.app/Contents/PlugIns/`, signed with the app |
| Installed by the user | macOS `~/Library/Application Support/Caliper/instruments/<id>.caliperapp/`, Windows `%APPDATA%\Caliper\instruments\` |
| Instrument data | `~/Library/Application Support/Caliper/data/<id>/` |
| Rebuildable caches | `~/Library/Caches/Caliper/<id>/` |
| Shared runtimes | `~/Library/Application Support/Caliper/runtimes/`, if runtime packs (`roadmap/core.yml`) are adopted |
| During development | The instrument's build folder, found through `--instruments`, `CALIPER_INSTRUMENT_PATH`, or `caliper dev` |

The host scans `<exe>/instruments/` today, which inside a macOS app is `Contents/MacOS/instruments/`. Apple expects loadable code in `Contents/PlugIns/`, and any write into the app bundle breaks its signature. Shipped instruments thus move to `Contents/PlugIns/`, and the app bundle is never written after release.

## Signing on macOS

A notarized host with the hardened runtime refuses to load libraries signed by a different team. Two options exist:

- The host carries the `com.apple.security.cs.disable-library-validation` entitlement and accepts third-party instruments, relying on manifest checks, SHA-256 digests, and the trust model.
- Only instruments signed by the same team load, and others must be re-signed locally.

Downloaded bundles also carry Gatekeeper's quarantine flag, which `caliper install <url>` must handle. The policy must be decided before the first third-party instrument ships.

## Empty-State Check

CI builds the host, starts it headless with an empty instruments folder, and checks that the launcher shows its empty state.
