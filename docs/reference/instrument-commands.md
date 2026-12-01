---
kind: reference
---

# Instrument Commands

This page describes the Caliper CLI subcommands that list, check, install, create, and build instruments, and that print Caliper App host information.

## `caliper list`

Lists every instrument in the search folders, without opening any library. Instruments are ordered by the position of their folder in the [search order](cli.md#search-order), then by id, then from the highest version down. Each instrument takes one line, with its status, id, version, kind and folder in columns. The kind is `library` for an instrument with a library and `blueprint` for an [instrument written as a blueprint](../instruments/manifest.md#blueprint-based-instruments), whose folder is the instrument's own folder. A refused, failed or shadowed instrument has its reason on the next line, indented under the id:

```text
READY     ai.caliperapp.mnist        0.1.0  library    <development folder>
SHADOWED  ai.caliperapp.mnist        0.1.0  library    <user instruments folder>
          Version 0.1.0 in <development folder> is used instead.
READY     local.loss-view            0.1.0  blueprint  <user instruments folder>/loss_view
READY     ai.caliperapp.hello-world  0.1.0  library    <instruments folder beside the executable>
```

`--workspace <dir>` names the workspace whose blueprint-based instruments `list` shows. Without it, `list` shows those of `CALIPER_WORKSPACE` or of the default workspace, as the app does.

The status is `READY`, `REFUSED`, `FAILED` or `SHADOWED`, and the reasons are those in [Refusal Messages](refusal-messages.md). Folders print as absolute paths. `list` makes only the checks of the listing. It reads a blueprint-based instrument's manifest and the first lines of its blueprint, and it does not validate the blueprint. When no folder holds an instrument, `list` prints `no instruments found`. It always exits with 0.

## `caliper check`

Runs the checks that Caliper App makes on every instrument in one folder before it opens a library. It checks only that folder. It uses the capabilities of Caliper App (see `caliper info`) and opens no library. The data-schema check reads the stamps in the app-data folder. The output is the same lines as `list`, then a summary:

```text
READY  ai.caliperapp.mnist  0.1.0  library  <folder>
1 of 1 instruments pass the checks
```

When `<folder>` is a build folder whose instruments are in its `instruments/` subfolder (see [Build Folders](cli.md#build-folders)), `check` uses that subfolder and says so first:

```text
using the instruments in <folder>/instruments
READY  ai.caliperapp.mnist  0.1.0  library  <folder>/instruments
1 of 1 instruments pass the checks
```

`check` validates each [instrument written as a blueprint](../instruments/manifest.md#blueprint-based-instruments) that passes the listing checks in full, with the builder's blueprint library, as a launch does. Under each instrument it prints every error and warning of the validator, with the blueprint's file name, its line and column, its severity and its stable code. A blueprint with an error fails, and its first error is its reason. Warnings do not fail it. `<folder>` may be the folder of one blueprint-based instrument, or a folder that holds blueprint-based instruments one folder down, such as a workspace's `instruments/` folder:

```text
FAILED  local.broken     0.1.0  blueprint  <folder>/broken
        broken.blueprint.toml:9:14: error blueprint.unknown_source: The binding "nope.loss" names "nope", which is not a source of this blueprint.
READY   local.loss-view  0.1.0  blueprint  <folder>/loss_view
        loss_view.blueprint.toml:6:1: warning blueprint.unused_source: No panel binds the source "metrics", directly or through from.
1 of 2 instruments pass the checks
```

A host built without the builder lists every blueprint-based instrument as `REFUSED`, so none passes there.

An instrument passes when it is `READY` or `SHADOWED`. `check` exits with 0 when every instrument passes. It exits with 1 in these cases:

- Any instrument does not pass.
- `<folder>` is not a folder (`caliper: not a folder: <folder>`).
- Neither `<folder>` nor its `instruments/` subfolder holds an instrument (`caliper: no instruments in <folder>`).

## `caliper install`

Runs the same checks on a local folder and installs both `kind = "library"` and `kind = "blueprint"` instruments into the user instruments folder. For a library instrument, `install` copies its library, its optional `assets/<stem>/` folder beside the library, and its manifest directly into the user instruments folder. For a blueprint instrument, `install` copies `<stem>.caliper.toml`, its blueprint file, and any optional `assets/<stem>/` folder into `<user instruments folder>/<stem>/`. An instrument that reads files from beside its library or blueprint keeps them in `assets/<stem>/`. An installed asset folder replaces the old one as a whole. Other files beside the instrument are not copied. A build folder resolves as for `check`, with the same `using the instruments in` line.

The install is all or nothing for the whole folder. Every file and asset folder is first copied to a hidden temporary name beside its destination. Then `install` renames each item into place, with each manifest after its library or blueprint file and assets. Thus Caliper App never sees a partial install. If a step fails, `install` removes what it placed, puts back what it replaced, and leaves the user instruments folder as it was. The output is the lines of `check`, then one line per instrument:

```text
installed ai.caliperapp.mnist 0.1.0 in <user instruments folder>
```

If any instrument fails a check, `install` copies nothing, prints `caliper: nothing installed; N of M instruments do not pass the checks`, and exits with 1.

`install` also exits with 1 when the user instruments folder is unknown (`caliper: the user instruments folder is unknown`), when `<folder>` is the user instruments folder itself (`caliper: <folder> is the user instruments folder already`), when that folder cannot be created, or when a copy fails. It reports copy failures as `caliper: nothing installed; <reason>`. A URL in place of a folder is a usage error (`caliper: install takes a local folder, not <url>`), with exit code 2.

## `caliper new`

Creates an instrument project from the `examples/hello_world/` template embedded at build time. `<name>` is either a short name or a full instrument id:

- A short name is lowercase letters, digits and `-`. It starts with a letter, does not end with `-`, and has at most 64 characters. The instrument's id is `dev.example.<name>`. Invalid names fail with `caliper: not a valid instrument name: <name> ...`.
- The stem names the CMake targets `<stem>` and `<stem>_tests`. Thus the stem may not be a name that CMake or one of its generators reserves (`all`, `all_build`, `clean`, `depend`, `edit_cache`, `help`, `install`, `list_install_components`, `package`, `package_source`, `preinstall`, `rebuild_cache`, `run_tests`, `test` and `zero_check`). It may not start with `caliper_`, which Caliper Instrument SDK uses. `new` refuses such a name with `caliper: not a usable instrument name: <name> (the CMake target "<target>" is reserved; choose another name)`.
- A full id, such as `com.example.my-viewer`, is used as given, and its last part is the short name.

From the short name, `new` derives the stem (hyphens become underscores: `my_viewer`), the display name (`My Viewer`) and the class name (`MyViewerInstrument`). `new` writes the project into `<dir>`, or into a default folder named after the stem (`my_viewer`) in the current folder. `new` writes nothing and exits with 1 when the folder already exists. It exits with 2 for a name that breaks the rules above.

| File | Contents |
|---|---|
| `CMakeLists.txt` | Finds `caliper-sdk` with this host's Caliper Instrument SDK version as the minimum, builds the instrument with `caliper_add_instrument()`, and builds and registers the test |
| `<stem>.caliper.toml` | The manifest: id, display name, version `0.1.0`, `tag = "Instrument"`, host Instrument ABI epoch, `min_host`, and required services `caliper.ui.v1` and `caliper.log.v1` |
| `<stem>.cpp` | One window, docked in the center through a dock hint, with a Play and Pause button and a sine plot, and the `CALIPER_INSTRUMENT` descriptor |
| `tests/test_<stem>.cpp` | A doctest case on the Caliper Instrument SDK fixture host that checks the descriptor against the manifest and runs the lifecycle without a window |

```text
created <dir> for instrument dev.example.my-viewer
  CMakeLists.txt
  my_viewer.caliper.toml
  my_viewer.cpp
  tests/test_my_viewer.cpp
```

The comment at the top of the generated `CMakeLists.txt` gives the next steps: configure with `-DCMAKE_PREFIX_PATH=<sdk prefix>`, build, run `ctest --test-dir build`, and run `caliper dev build/instruments`. [`caliper build`](#caliper-build) does the first two and the checks in one step.

## `caliper build`

Configures and builds an instrument folder against the installed Caliper Instrument SDK with CMake, then runs [`caliper check`](#caliper-check) on the result. The folder must hold a `CMakeLists.txt` that finds `caliper-sdk`, such as one that `caliper new` writes. The build goes into `<folder>/build`, in the Release configuration. The library and its manifest land in `<folder>/build/instruments`, where `caliper dev` and `caliper install` take them. It runs these steps and prints what CMake prints as it comes:

```sh
cmake -S <folder> -B <folder>/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=<sdk prefix>
cmake --build <folder>/build --config Release --parallel <cores>
caliper check <folder>/build
```

```text
caliper build my_viewer
using the Caliper Instrument SDK in /home/me/caliper-sdk
configuring /home/me/my_viewer/build with /usr/local/bin/cmake
...
using the instruments in /home/me/my_viewer/build/instruments
READY  dev.example.my-viewer  0.1.0  /home/me/my_viewer/build/instruments
1 of 1 instruments pass the checks
```

`build` finds the Caliper Instrument SDK prefix automatically. It takes the first of these folders that holds `lib/cmake/caliper-sdk/caliper-sdk-config.cmake`:

1. `CALIPER_SDK_DIR`, when it is set and not empty. A folder without Caliper Instrument SDK is an error.
2. The prefix the executable is installed in: the folder above the executable's folder, then the executable's folder.
3. `caliper-sdk` in the home folder, where the [tutorials](../instruments/hello-world.md#development-loop) install Caliper Instrument SDK.

When none of them holds Caliper Instrument SDK, `build` prints where it looked and lets CMake search `CMAKE_PREFIX_PATH` and the system prefixes.

`build` runs `CALIPER_CMAKE` when it is set and not empty. Otherwise it runs `cmake` from `PATH`, and on macOS, as a last choice, the command of CMake.app in `/Applications`. CMake chooses the generator and the compiler as usual, so `CMAKE_GENERATOR` and `CXX` in the environment apply. A folder that was built before is configured and built again incrementally.

`build` exits with 0 when the build passes the checks, and with 2 for a wrong command line. It exits with 1 in these cases:

- `<folder>` is not a folder or holds no `CMakeLists.txt`.
- No cmake is found (`caliper: cmake was not found: install CMake 3.18 or later and put it on PATH, or set CALIPER_CMAKE to its path`), or `CALIPER_CMAKE` names something that is not a program.
- `CALIPER_SDK_DIR` names a folder without Caliper Instrument SDK.
- Configure fails. When CMake finds no C++ compiler, build tool, or Caliper Instrument SDK, the last line states the cause and install steps. An example is `caliper: no Caliper Instrument SDK was found. Install it from a Caliper build with cmake --install <build folder> --prefix <prefix> --component sdk, then set CALIPER_SDK_DIR=<prefix> or use the prefix ~/caliper-sdk`.
- The build fails, or an instrument in the build folder fails the checks.

`build` is built and tested on macOS. The Windows build refuses it (see [Windows Limits](cli.md#windows-limits)). On Windows, configure and build with CMake as [Caliper Instrument SDK Package](../instruments/sdk-package.md#package-usage) describes.

## `caliper info`

Prints the Caliper App version, Instrument ABI epoch, Caliper Instrument SDK version, libtorch version, and UI-stack hash. It then prints one line for each service in sorted order. An undefined build value prints as `unknown` for Caliper Instrument SDK and `none` for libtorch and the UI-stack hash. This output comes from a release build:

```text
host 0.6.0
abi_epoch 4
sdk 0.3.0
libtorch 2.5.1
ui_stack 03c557182adc5cd9
service caliper.artifacts.v1
service caliper.data.v1
...
service caliper.ui.v1_1
```
