# Contributing to Caliper

## Build and Test

[Source Build](README.md#source-build) in `README.md` and [Setup and Build](docs/development/setup-and-build.md) describe a local build. Run these commands from the repository root:

```sh
./init-submodules.sh
cmake --preset release
cmake --build --preset release
ctest --test-dir cmake-build-release --output-on-failure
```

The GPU suites skip when the machine has no usable device, and ctest reports them as skipped. Set `CALIPER_REQUIRE_GPU=1` to turn those skips into failures. [Testing](docs/development/testing.md) describes the test layers, and [Platform and Memory](docs/development/platform-and-memory.md) describes the checks for the Vulkan and CUDA paths.

Every pull request builds and tests on macOS and Windows. [CI](docs/development/ci.md) describes what runs, what is cached, and how to handle a failed run.

### Python and Builder Tests

The suites in `python/tests/`, `tests/interp/`, and the builder suites (`builder_session` and `builder_agent_py`) require a Python 3.12 virtual environment. Install the core dependencies, `nanobind`, and the `[test]` and `[agent]` extras from `pyproject.toml` (`[project.optional-dependencies]`) into `.venv`, then build `caliper._netio`:

```sh
uv venv --python 3.12 .venv
python3 -c 'import subprocess, tomllib; p = tomllib.load(open("pyproject.toml", "rb"))["project"]; deps = [*p["dependencies"], *p["optional-dependencies"]["test"], *p["optional-dependencies"]["agent"], "nanobind"]; subprocess.check_call(["uv", "pip", "install", "--python", ".venv/bin/python", "--compile-bytecode", *deps])'
.venv/bin/python scripts/build_netio.py
```

The `--compile-bytecode` option makes `uv` compile `.pyc` files at install, as `pip` does by default, so the first import of each package does not compile it.

The `[test]` extra includes the pinned agent and interpretability dependencies from `pyproject.toml`. Install those package lists directly instead of an editable package install so `scikit-build-core` does not compile the C++ wheel during test setup.

CMake uses `CALIPER_BUILDER_TEST_PYTHON` for the Python loader, session scope, and Caliper AI (`caliper-agent`) tests. When `CALIPER_BUILDER_TEST_PYTHON` is empty, CMake selects `src/builder/agent/.venv`, `.venv`, or `CALIPER_ACCEPTANCE_PYTHON` if that interpreter imports the required agent packages. When you pass `-DCALIPER_BUILDER_TEST_PYTHON` explicitly, CMake stops at configure time if that interpreter lacks `numpy`, `pydantic_ai`, `anthropic`, `openai`, `pytest`, or `acp.schema`. Pass both variables to match the macOS CI lane:

```sh
cmake --preset release \
  -DCALIPER_ACCEPTANCE_PYTHON="$PWD/.venv/bin/python" \
  -DCALIPER_BUILDER_TEST_PYTHON="$PWD/.venv/bin/python"
cmake --build --preset release
ctest --test-dir cmake-build-release -R "^(builder_session|builder_agent_py)$" --output-on-failure
```

Run the Caliper Py tests with `PYTHONPATH=python`. Use the marker filter below to run the CPU subset from `.github/workflows/build.yml`. Omit `-m` to include the local Metal GPU tests:

```sh
PYTHONPATH=python CALIPER_TEST_CALIPER_EXE="$PWD/cmake-build-release/caliper" \
  CALIPER_VIEWER="$PWD/cmake-build-release/caliper-viewer" \
  .venv/bin/python -m pytest -q python/tests \
  -m "not gpu and not window and not notebook and not timing" --strict-markers
```

CI separates the merge lane from the nightly lane. Use `ctest -LE '^(nightly|manual)$'` for merge checks and `ctest -L '^nightly$'` for nightly checks. Keep wire golden suites, crash and data-loss tests, hang guards, and SDK install checks in the merge lane. The packaged install check runs nightly. Before each merge, record all eight [local real-model gate](docs/development/testing.md#local-real-model-gate) results on a Mac with Metal and `CALIPER_REQUIRE_GPU=1`. A skip fails that gate.

The shaders of the graphics layer are written once in WGSL under `src/host/gfx/shaders/`, and their MSL and SPIR-V are generated and committed. After changing one, run `python3 tools/shaders/generate.py` (it needs a Rust toolchain) and commit the generated files with it. [Graphics and Pieces](docs/development/graphics-and-pieces.md) describes the generator and its checks.

To check the documentation, create `.docs-venv` from the pinned `[docs]` extra in `pyproject.toml` (`[project.optional-dependencies].docs`). Install those packages directly into the virtual environment so `scikit-build-core` does not compile the C++ extension. The first `mkdocs` command builds the docs site, whose Python reference, C reference, and packages catalog come from repository sources. The `mkdocstrings` plugin renders Python calls from Caliper Py docstrings, and `docs-theme/hooks/c_reference.py` renders C tables from header `/** */` comments. The `mkdocs-gen-files` plugin renders [Packages and Dependencies](docs/reference/packages-and-dependencies.md) from repository manifests through `docs-theme/gen_packages_reference.py`. `python3 scripts/check_api_reference.py` is an optional local check for public API documentation. CI does not run it. The second `mkdocs` command checks the design pages, which build apart from the docs site and remain unpublished.

```sh
uv venv --python 3.12 .docs-venv
python3 -c 'import subprocess, tomllib; deps = tomllib.load(open("pyproject.toml", "rb"))["project"]["optional-dependencies"]["docs"]; subprocess.check_call(["uv", "pip", "install", "--python", ".docs-venv/bin/python", *deps])'
.docs-venv/bin/mkdocs build --strict
.docs-venv/bin/mkdocs build --strict -f design/mkdocs.yml
```

## Submodules

Caliper keeps third-party code as git submodules in `third_party/`. Run `./init-submodules.sh`, not `git submodule update`, because some submodule pins need the script fallbacks. On Windows without Git Bash, run `init-submodules.bat` in Command Prompt. Both scripts delete `third_party/` and local build folders (`cmake-build-*`, `build/`) before they initialize submodules. Do not commit changed submodule pointers unless that update is the purpose of the commit.

## Commits and Pull Requests

- One logical change per commit. Code, its tests and its documentation go in the same commit.
- Every pull request updates the documentation that its change affects, or states in the pull request description why no documentation page changes.
- When a change updates `src/builder/commands/command_table.json`, `src/builder/include/caliper_builder/blueprint/piece.h`, `src/builder/include/caliper_builder/programs/pieces.h`, `src/builder/programs/piece_checks.cpp`, or `src/builder/blueprint/schema/caliper-blueprint-v4.schema.json`, regenerate the matching reference page (`scripts/generate_mcp_reference.py --write` or `scripts/generate_piece_reference.py --write`) in the same pull request.
- The subject line says what changed, in plain words. Start it with the area when that helps, as in `Site: ...`, `CI: ...` or `Docs: ...`.
- The body says why, and anything a reviewer cannot see in the diff.

Pull requests merge into `sternbild-org/caliper` through the GitHub merge queue rather than direct branch merges. Queue a ready pull request with `gh pr merge <n> -R sternbild-org/caliper --merge --auto`. The queue triggers `merge_group` workflows (`Build`, `Sanitizers`, and `Browser views`) to run required checks on the combined tree before merge.

## Repository Layout

| Path | Contents |
|---|---|
| `src/`, `include/` | Caliper App, Caliper C++, and their C interfaces |
| `sdk/` | Caliper SDK: Instrument ABI, service headers, C++ sugar, adapters, test fixture host, and the `caliper-sdk` CMake package |
| `examples/` | Tutorial, Caliper C++ view part, and MNIST examples. Each example instrument builds against the installed Caliper SDK, and the core build compiles none. |
| `python/` | Caliper Py (`caliper`) |
| `tests/` | Test suites, including the pixel-exact `tests/gfx` suite |
| `docs/` | Documentation, published as the docs site (`mkdocs.yml`) |
| `design/` | Proposals for unbuilt work, built separately (`design/mkdocs.yml`) and not published |
| `docs-theme/` | C reference hook, build-time packages page script, Python reference templates, and docstring extension. The theme and roadmap come from `sternbild-docs` (pinned under `docs` in `pyproject.toml`). |
| `site/` | Landing page, published with the docs |
| `.github/workflows/` | Eleven GitHub Actions workflows: `Build`, `Sanitizers`, `Browser views`, `Nightly Tests`, `Shaders`, `WGSL Library`, `Interpretability`, `Release`, `Docs`, `Site`, and `Deploy Pages` |

## Documentation Rules

- **One home per kind of document.** The docs site lives under `docs/`, in one folder per area: `introduction/`, `python/`, `examples/`, `instruments/`, `builder/`, `agents/`, `web/`, `reference/`, `development/`, and `roadmap/`, whose feature pages are generated from the roadmap registry. A page covers one topic, has a lowercase hyphenated file name, and sits in its area's folder; only `instruments/services/` goes deeper. Each folder's `index.md` introduces the section and lists its pages. The site navigation follows the folders; a `.nav.yml` file in a folder sets its order. A design decision is not a document of its own: the rule goes, with its reason, in the page it shapes, and an open question goes in the design pages.
- **Nothing new at the root.** The repository root holds only `README.md`, `CONTRIBUTING.md` and `LICENSE` among documents. Proposals go in `design/`, and every other document in `docs/`.
- **Code and docs change together.** A change to a header, a service or a behavior updates its doc comment or docstring, and its page, in the same commit. Reference pages render headers and docstrings and embed examples with snippets, so a moved or renamed file fails `mkdocs build --strict`.
- **Living pages say what is true now.** Tutorials, guides, references and explanations describe the current code. They hold no status tables, schedules or history.
- **Proposals are pages in `design/`, apart from the docs site.** The docs site is the reference for the people who build on Caliper and the people who use it, and it holds no plans. `design/` is built on its own and is not published, so no page under `docs/` links into it. A reference page that must mention planned work says so in a sentence, and a design page mentions a docs page by its path. The [roadmap](docs/roadmap/milestones.md) and `roadmap/` registry are the only places for order and status. When a proposal is built, its content moves into the living pages and the proposal page is deleted.
- **Old material is deleted, not archived.** When a document goes stale, move what is still true into the right page and delete the rest. Git history is the archive, also of how each decision changed, and the deleting commit says where the content went.
- **The documentation is technical.** Business plans, personal paths and process notes do not belong in this repository.
