"""Demo catalog registry validation, cross-checking, and generated output renderers."""

from __future__ import annotations

import json
import pathlib
import re
import sys
import tomllib
from collections.abc import Mapping
from typing import Any

REGISTRY_DIR_REL = "registry"
DEMOS_TOML_REL = f"{REGISTRY_DIR_REL}/demos.toml"
EXAMPLES_TOML_REL = f"{REGISTRY_DIR_REL}/examples.toml"
DEMOS_HEADER_REL = "src/host/demos_gen.h"
DEMOS_JSON_REL = "src/host/demos.gen.json"
DEMOS_PYTHON_REL = "python/caliper/_demos_gen.py"

DEMOS_TOP_LEVEL_KEYS: frozenset[str] = frozenset({"schema_version", "entries"})
DEMOS_COMMON_ENTRY_KEYS: frozenset[str] = frozenset(
    {
        "id",
        "title",
        "kind",
        "summary",
        "menu_summary",
        "source",
        "status",
        "replaced_by",
        "copies",
        "license",
        "python_features",
        "downloads",
    }
)
# site_poster is the screenshot that the site's Examples page shows for a built-in demo.
DEMOS_BUILTIN_ONLY_KEYS: frozenset[str] = frozenset({"bundled_path", "site_poster"})
DEMOS_EXTERNAL_ONLY_KEYS: frozenset[str] = frozenset(
    {
        "example_id",
        "repository",
        "commit",
        "caliper_min",
        "python_version",
        "install_args",
        "default_instrument",
        "launch_unavailable",
        "runs",
    }
)
DEMOS_ENTRY_KEYS: frozenset[str] = (
    DEMOS_COMMON_ENTRY_KEYS | DEMOS_BUILTIN_ONLY_KEYS | DEMOS_EXTERNAL_ONLY_KEYS
)
DEMOS_KINDS: frozenset[str] = frozenset({"built in", "external"})
# The site's Examples menu shows menu_summary under each demo title.
DEMOS_MENU_SUMMARY_MAX = 60
DEMOS_PYTHON_FEATURES: frozenset[str] = frozenset({"torch", "examples", "interp", "notebook"})
DEMOS_DOWNLOAD_KEYS: frozenset[str] = frozenset(
    {
        "id",
        "title",
        "kind",
        "source_repo",
        "approximate_bytes",
        "estimate",
        "size_source",
        "license",
        "gated",
    }
)
DEMOS_DOWNLOAD_KINDS: frozenset[str] = frozenset({"torchvision", "huggingface", "diffusers", "file"})

DEMO_ENTRY_KEY_RE = re.compile(r"^[a-z][a-z0-9_]*\Z")
DEMO_ID_RE = re.compile(r"^[a-z][a-z0-9_-]*\Z")
DEMO_EXAMPLE_ID_RE = re.compile(r"^[a-z][a-z0-9_-]*(?:\.[a-z0-9][a-z0-9_-]*)+\Z")
DEMO_COMMIT_RE = re.compile(r"^[0-9a-f]{40}\Z")
DEMO_SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+(?:[.-][A-Za-z0-9]+)*\Z")
DEMO_SHA_MIN_RE = re.compile(r"^[0-9a-f]{7,40}\Z")
DEMO_PYTHON_VERSION_RE = re.compile(r"^\d+\.\d+\Z")

_MAX_UINT64 = (1 << 64) - 1


def _reg() -> Any:
    """Return the loaded scripts/registry.py module without circular import."""
    if __package__:
        from . import registry as reg

        return reg
    existing = sys.modules.get("registry")
    if existing is not None:
        return existing
    main_mod = sys.modules.get("__main__")
    if (
        main_mod is not None
        and hasattr(main_mod, "validate_common_entry")
        and hasattr(main_mod, "check_entry_copies")
    ):
        return main_mod
    import registry as reg

    return reg


def _validate_non_empty_stripped(ctx: str, value: Any, *, single_line: bool = False) -> str:
    if type(value) is not str or not value.strip() or value != value.strip():
        raise ValueError(f"{ctx} must be a non-empty stripped string")
    if single_line and ("\n" in value or "\r" in value):
        raise ValueError(f"{ctx} must be a single line")
    return value


def _validate_rel_posix_path(ctx: str, value: Any) -> str:
    if type(value) is not str or not value.strip() or value != value.strip():
        raise ValueError(f"{ctx} must be a non-empty relative POSIX path string")
    if "\x00" in value:
        raise ValueError(f"{ctx} must not contain NUL bytes")
    if value.startswith("/") or value.endswith("/"):
        raise ValueError(f"{ctx} must be a relative POSIX path, got {value!r}")
    if "\\" in value:
        raise ValueError(f"{ctx} must use POSIX '/' separators without backslashes, got {value!r}")
    win = pathlib.PureWindowsPath(value)
    if win.is_absolute() or bool(win.drive):
        raise ValueError(f"{ctx} must be a relative POSIX path, got {value!r}")
    segments = value.split("/")
    if any(seg in ("", ".", "..") for seg in segments):
        raise ValueError(
            f"{ctx} must not contain empty, '.', or '..' path segments, got {value!r}"
        )
    return value


def _validate_https_url(ctx: str, value: Any) -> str:
    if (
        type(value) is not str
        or not value.startswith("https://")
        or value.endswith("/")
        or any(ch.isspace() for ch in value)
        or len(value) <= len("https://")
        or value[len("https://")] == "/"
    ):
        raise ValueError(
            f"{ctx} must be an https:// URL with no whitespace and no trailing '/', got {value!r}"
        )
    return value


def _validate_download(ctx: str, download: Any, seen_download_ids: set[str]) -> None:
    if not isinstance(download, dict):
        raise ValueError(f"{ctx} must be a table")  # noqa: TRY004

    unknown = sorted(set(download.keys()) - DEMOS_DOWNLOAD_KEYS)
    if unknown:
        raise ValueError(f"{ctx} has unknown key(s): {', '.join(unknown)}")
    missing = sorted(DEMOS_DOWNLOAD_KEYS - set(download.keys()))
    if missing:
        raise ValueError(f"{ctx} is missing required key(s): {', '.join(missing)}")

    dl_id = download["id"]
    if type(dl_id) is not str or not DEMO_ID_RE.fullmatch(dl_id):
        raise ValueError(f"{ctx}.id must match ^[a-z][a-z0-9_-]*$, got {dl_id!r}")
    if dl_id in seen_download_ids:
        raise ValueError(f"{ctx}.id {dl_id!r} duplicates an earlier download id")
    seen_download_ids.add(dl_id)

    _validate_non_empty_stripped(f"{ctx}.title", download["title"], single_line=True)

    dl_kind = download["kind"]
    if type(dl_kind) is not str or dl_kind not in DEMOS_DOWNLOAD_KINDS:
        allowed = ", ".join(sorted(DEMOS_DOWNLOAD_KINDS))
        raise ValueError(f"{ctx}.kind must be one of {allowed}, got {dl_kind!r}")

    _validate_non_empty_stripped(f"{ctx}.source_repo", download["source_repo"], single_line=True)

    approx_bytes = download["approximate_bytes"]
    if type(approx_bytes) is not int or approx_bytes < 0 or approx_bytes > _MAX_UINT64:
        raise ValueError(
            f"{ctx}.approximate_bytes must be a non-negative 64-bit integer, got {approx_bytes!r}"
        )

    estimate = download["estimate"]
    if type(estimate) is not bool:
        raise ValueError(f"{ctx}.estimate must be a boolean, got {estimate!r}")

    _validate_non_empty_stripped(f"{ctx}.size_source", download["size_source"])
    _validate_non_empty_stripped(f"{ctx}.license", download["license"], single_line=True)

    gated = download["gated"]
    if type(gated) is not bool:
        raise ValueError(f"{ctx}.gated must be a boolean, got {gated!r}")


def validate_demos_paths(root: pathlib.Path, data: dict[str, Any]) -> None:
    """Verify built-in demo paths exist and cross-check external entries against examples.toml."""
    root_path = pathlib.Path(root)
    for entry_key, entry in data["entries"].items():
        if entry["kind"] == "built in":
            bundled_path = entry["bundled_path"]
            if not (root_path / bundled_path).is_dir():
                raise ValueError(
                    f"{DEMOS_TOML_REL}: [entries.{entry_key}].bundled_path directory "
                    f"does not exist: {bundled_path}"
                )
            poster = entry.get("site_poster")
            if poster and not (root_path / poster).is_file():
                raise ValueError(
                    f"{DEMOS_TOML_REL}: [entries.{entry_key}].site_poster file does not exist: {poster}"
                )

    examples_path = root_path / EXAMPLES_TOML_REL
    if not examples_path.is_file():
        return

    try:
        examples_data = tomllib.loads(examples_path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        exc.add_note(EXAMPLES_TOML_REL)
        raise

    ex_entries = examples_data.get("entries")
    if not isinstance(ex_entries, dict):
        return

    active_external_by_example_id: dict[str, tuple[str, dict[str, Any]]] = {}
    for entry_key, entry in data["entries"].items():
        if (
            entry.get("status") == "active"
            and entry.get("kind") == "external"
            and "example_id" in entry
        ):
            active_external_by_example_id[entry["example_id"]] = (entry_key, entry)

    for ex_key, ex_entry in ex_entries.items():
        if not isinstance(ex_entry, dict):
            continue
        if ex_entry.get("status", "active") != "active":
            continue
        ex_id = ex_entry.get("id")
        match = active_external_by_example_id.get(ex_id)
        if match is None:
            raise ValueError(
                f"{DEMOS_TOML_REL}: active example {ex_id!r} "
                f"({EXAMPLES_TOML_REL}: [entries.{ex_key}]) has no matching active "
                f"'external' entry with example_id = {ex_id!r}"
            )
        demo_key, demo_entry = match
        for field in ("title", "repository", "commit", "caliper_min"):
            if demo_entry.get(field) != ex_entry.get(field):
                raise ValueError(
                    f"{DEMOS_TOML_REL}: [entries.{demo_key}].{field} is "
                    f"{demo_entry.get(field)!r}, expected {ex_entry.get(field)!r} "
                    f"from {EXAMPLES_TOML_REL}: [entries.{ex_key}]"
                )


def validate_demos(data: dict[str, Any], root: pathlib.Path | None = None) -> None:
    """Validate registry/demos.toml schema and optional repository paths and cross-checks."""
    reg = _reg()
    if not isinstance(data, dict):
        raise ValueError(f"{DEMOS_TOML_REL}: top-level document must be a table")  # noqa: TRY004

    reg.validate_schema_version("demos", data)

    unknown_top = sorted(set(data.keys()) - DEMOS_TOP_LEVEL_KEYS)
    if unknown_top:
        raise ValueError(f"{DEMOS_TOML_REL}: unknown top-level key(s): {', '.join(unknown_top)}")

    entries = data.get("entries")
    if not isinstance(entries, dict) or not entries:
        raise ValueError(f"{DEMOS_TOML_REL}: [entries] must be a non-empty table")

    seen_ids: dict[str, str] = {}
    seen_example_ids: dict[str, str] = {}
    for entry_key, entry in entries.items():
        if type(entry_key) is not str or not DEMO_ENTRY_KEY_RE.fullmatch(entry_key):
            raise ValueError(
                f"{DEMOS_TOML_REL}: entry key {entry_key!r} must match ^[a-z][a-z0-9_]*$"
            )
        ctx = f"{DEMOS_TOML_REL}: [entries.{entry_key}]"
        if not isinstance(entry, dict):
            raise ValueError(f"{ctx} must be a table")  # noqa: TRY004

        unknown = sorted(set(entry.keys()) - DEMOS_ENTRY_KEYS)
        if unknown:
            raise ValueError(f"{ctx} has unknown key(s): {', '.join(unknown)}")

        common_entry = entry if "copies" in entry else {**entry, "copies": []}
        reg.validate_common_entry("demos", entry_key, common_entry)

        demo_id = entry.get("id")
        if type(demo_id) is not str or not DEMO_ID_RE.fullmatch(demo_id):
            raise ValueError(f"{ctx}.id must match ^[a-z][a-z0-9_-]*$, got {demo_id!r}")
        if demo_id in seen_ids:
            raise ValueError(
                f"{ctx}.id {demo_id!r} duplicates [entries.{seen_ids[demo_id]}].id"
            )
        seen_ids[demo_id] = entry_key

        if common_entry["copies"]:
            reg.validate_copy_value_parts(
                "demos", entry_key, common_entry["copies"], expected_value=demo_id
            )

        _validate_non_empty_stripped(f"{ctx}.title", entry.get("title"), single_line=True)

        if "menu_summary" in entry:
            menu_summary = _validate_non_empty_stripped(
                f"{ctx}.menu_summary", entry.get("menu_summary"), single_line=True
            )
            if len(menu_summary) > DEMOS_MENU_SUMMARY_MAX:
                raise ValueError(
                    f"{ctx}.menu_summary must be at most {DEMOS_MENU_SUMMARY_MAX} characters, "
                    f"got {len(menu_summary)}"
                )

        kind = entry.get("kind")
        if type(kind) is not str or kind not in DEMOS_KINDS:
            allowed_kinds = ", ".join(sorted(DEMOS_KINDS))
            raise ValueError(f"{ctx}.kind must be one of {allowed_kinds}, got {kind!r}")

        _validate_non_empty_stripped(f"{ctx}.license", entry.get("license"), single_line=True)

        python_features = entry.get("python_features")
        if not isinstance(python_features, list):
            raise ValueError(f"{ctx}.python_features must be a list of feature strings")
        seen_features: set[str] = set()
        for idx, feat in enumerate(python_features):
            if type(feat) is not str or feat not in DEMOS_PYTHON_FEATURES:
                allowed_feats = ", ".join(sorted(DEMOS_PYTHON_FEATURES))
                raise ValueError(
                    f"{ctx}.python_features[{idx}] must be one of {allowed_feats}, got {feat!r}"
                )
            if feat in seen_features:
                raise ValueError(f"{ctx}.python_features contains duplicate feature {feat!r}")
            seen_features.add(feat)

        downloads = entry.get("downloads")
        if not isinstance(downloads, list):
            raise ValueError(f"{ctx}.downloads must be a list of download tables")
        seen_download_ids: set[str] = set()
        for idx, dl in enumerate(downloads):
            _validate_download(f"{ctx}.downloads[{idx}]", dl, seen_download_ids)

        if kind == "built in":
            forbidden = sorted(DEMOS_EXTERNAL_ONLY_KEYS & set(entry.keys()))
            if forbidden:
                raise ValueError(
                    f"{ctx}: 'built in' demo must not specify {', '.join(forbidden)}"
                )
            _validate_rel_posix_path(f"{ctx}.bundled_path", entry.get("bundled_path"))
            if "site_poster" in entry:
                poster = _validate_rel_posix_path(f"{ctx}.site_poster", entry["site_poster"])
                if not poster.startswith("site/assets/"):
                    raise ValueError(f"{ctx}.site_poster must be a file under site/assets/, got {poster!r}")
        else:
            for key in sorted(DEMOS_BUILTIN_ONLY_KEYS & set(entry.keys())):
                raise ValueError(f"{ctx}: 'external' demo must not specify {key}")
            _validate_https_url(f"{ctx}.repository", entry.get("repository"))
            runs = entry.get("runs", [])
            if not isinstance(runs, list):
                raise ValueError(f"{ctx}.runs must be a list")
            instruments: set[str] = set()
            run_ids: set[str] = set()
            for run in runs:
                if not isinstance(run, dict) or set(run) - {
                    "id", "instruments", "script", "args", "params", "fork_id", "fork_step", "fork_params"
                }:
                    raise ValueError(f"{ctx}.runs contains an invalid run")
                rid = run.get("id", "")
                if not isinstance(rid, str) or not re.fullmatch(r"[a-z0-9-]{1,40}", rid) or rid in run_ids:
                    raise ValueError(f"{ctx}.runs has an invalid or duplicate id")
                run_ids.add(rid)
                _validate_rel_posix_path(f"{ctx}.runs.script", run.get("script"))
                bound = run.get("instruments")
                if not isinstance(bound, list) or not bound:
                    raise ValueError(f"{ctx}.runs.instruments must be a non-empty list")
                for instrument in bound:
                    if not isinstance(instrument, str) or not DEMO_ID_RE.fullmatch(instrument) or instrument in instruments:
                        raise ValueError(f"{ctx}.runs has an invalid or duplicate instrument")
                    instruments.add(instrument)
                args = run.get("args", [])
                if not isinstance(args, list) or len(args) > 64 or any(not isinstance(a, str) or len(a.encode()) > 256 for a in args):
                    raise ValueError(f"{ctx}.runs.args exceeds the run argument limits")
                if sum(len(a.encode()) for a in args) > 1024:
                    raise ValueError(f"{ctx}.runs.args exceeds the run argument limits")
                for key in ("params", "fork_params"):
                    params = run.get(key, {})
                    if not isinstance(params, dict) or len(params) > 64 or any(
                        not isinstance(k, str) or not k or len(k.encode()) > 63
                        or type(v) not in (str, int, float, bool) for k, v in params.items()
                    ):
                        raise ValueError(f"{ctx}.runs.{key} must contain scalar run parameters")
                if any(key in run for key in ("fork_id", "fork_step", "fork_params")):
                    fid = run.get("fork_id", "")
                    if not isinstance(fid, str) or not re.fullmatch(r"[a-z0-9-]{1,40}", fid) or fid in run_ids:
                        raise ValueError(f"{ctx}.runs has an invalid or duplicate fork id")
                    run_ids.add(fid)
                    if type(run.get("fork_step")) is not int or run["fork_step"] <= 0:
                        raise ValueError(f"{ctx}.runs.fork_step must be positive")
            if runs and entry.get("default_instrument") not in instruments:
                raise ValueError(f"{ctx}.default_instrument must name a run instrument")
            if "launch_unavailable" in entry:
                _validate_non_empty_stripped(f"{ctx}.launch_unavailable", entry["launch_unavailable"])
                if runs:
                    raise ValueError(f"{ctx} cannot declare runs and launch_unavailable")

            commit = entry.get("commit")
            if type(commit) is not str or not DEMO_COMMIT_RE.fullmatch(commit):
                raise ValueError(
                    f"{ctx}.commit must be a 40-character lowercase hex SHA, got {commit!r}"
                )

            caliper_min = entry.get("caliper_min")
            if type(caliper_min) is not str or not (
                DEMO_SEMVER_RE.fullmatch(caliper_min) or DEMO_SHA_MIN_RE.fullmatch(caliper_min)
            ):
                raise ValueError(
                    f"{ctx}.caliper_min must be a semantic version or 7-40 char lowercase hex SHA, "
                    f"got {caliper_min!r}"
                )

            python_version = entry.get("python_version")
            if type(python_version) is not str or not DEMO_PYTHON_VERSION_RE.fullmatch(
                python_version
            ):
                raise ValueError(
                    f"{ctx}.python_version must match ^\\d+\\.\\d+$, got {python_version!r}"
                )

            install_args = entry.get("install_args")
            if not isinstance(install_args, list) or not install_args:
                raise ValueError(f"{ctx}.install_args must be a non-empty list of strings")
            for idx, arg in enumerate(install_args):
                _validate_non_empty_stripped(f"{ctx}.install_args[{idx}]", arg, single_line=True)

            if "example_id" in entry:
                example_id = entry["example_id"]
                if type(example_id) is not str or not DEMO_EXAMPLE_ID_RE.fullmatch(example_id):
                    raise ValueError(
                        f"{ctx}.example_id must match "
                        f"^[a-z][a-z0-9_-]*(?:\\.[a-z0-9][a-z0-9_-]*)+$, got {example_id!r}"
                    )
                if example_id in seen_example_ids:
                    raise ValueError(
                        f"{ctx}.example_id {example_id!r} duplicates "
                        f"[entries.{seen_example_ids[example_id]}].example_id"
                    )
                seen_example_ids[example_id] = entry_key

    if root is not None:
        validate_demos_paths(root, data)


def check_demos_copies(root: pathlib.Path, data: dict[str, Any]) -> list[str]:
    """Check any literal copies declared in registry/demos.toml."""
    reg = _reg()
    issues: list[str] = []
    for entry_key, entry in data["entries"].items():
        if not entry.get("copies"):
            continue
        issues.extend(
            reg.check_entry_copies(root, "demos", entry_key, entry, expected_value=entry["id"])
        )
    return issues


def _active_demo_records(data: Mapping[str, Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for entry in data["entries"].values():
        if entry["status"] != "active":
            continue
        records.append(
            {
                "id": entry["id"],
                "example_id": entry.get("example_id", ""),
                "title": entry["title"],
                "kind": entry["kind"],
                "summary": entry["summary"],
                "bundled_path": entry.get("bundled_path", ""),
                "repository": entry.get("repository", ""),
                "commit": entry.get("commit", ""),
                "caliper_min": entry.get("caliper_min", ""),
                "python_version": entry.get("python_version", ""),
                "install_args": list(entry.get("install_args", [])),
                "default_instrument": entry.get("default_instrument", ""),
                "launch_unavailable": entry.get("launch_unavailable", ""),
                "runs": list(entry.get("runs", [])),
                "license": entry["license"],
                "python_features": list(entry["python_features"]),
                "downloads": [
                    {
                        "id": dl["id"],
                        "title": dl["title"],
                        "kind": dl["kind"],
                        "source_repo": dl["source_repo"],
                        "approximate_bytes": dl["approximate_bytes"],
                        "estimate": dl["estimate"],
                        "size_source": dl["size_source"],
                        "license": dl["license"],
                        "gated": dl["gated"],
                    }
                    for dl in entry["downloads"]
                ],
            }
        )
    return records


def _cpp_string_literal(text: str) -> str:
    """Encode text as a C++17 double-quoted string literal."""
    out: list[str] = ['"']
    for ch in text:
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append(f"\\{ord(ch):03o}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _cpp_bool_literal(value: bool) -> str:
    return "true" if value else "false"


def _py_string_literal(text: str) -> str:
    return (
        json.dumps(text, ensure_ascii=False)
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def render_demos_header(data: Mapping[str, Any]) -> str:
    """Render src/host/demos_gen.h from registry/demos.toml."""
    records = _active_demo_records(data)
    lines: list[str] = [
        "#pragma once",
        f"// Generated by scripts/registry.py from {DEMOS_TOML_REL}. Do not edit by hand.",
        "#include <cstddef>",
        "#include <cstdint>",
        "",
        "namespace caliper_demos {",
        "",
        "struct DemoDownloadDef {",
        "    const char* id;",
        "    const char* title;",
        "    const char* kind;",
        "    const char* source_repo;",
        "    std::uint64_t approximate_bytes;",
        "    bool estimate;",
        "    const char* size_source;",
        "    const char* license;",
        "    bool gated;",
        "};",
        "",
        "struct DemoDef {",
        "    const char* id;",
        "    const char* example_id;",
        "    const char* title;",
        "    const char* kind;",
        "    const char* summary;",
        "    const char* bundled_path;",
        "    const char* repository;",
        "    const char* commit;",
        "    const char* caliper_min;",
        "    const char* python_version;",
        "    const char* license;",
        "    const char* const* install_args;",
        "    std::size_t install_args_count;",
        "    const char* const* python_features;",
        "    std::size_t python_features_count;",
        "    const DemoDownloadDef* downloads;",
        "    std::size_t downloads_count;",
        "    const char* default_instrument;",
        "    const char* launch_unavailable;",
        "    const char* runs_json;",
        "};",
    ]

    detail_lines: list[str] = []
    for idx, rec in enumerate(records):
        install_args = rec["install_args"]
        if install_args:
            if detail_lines:
                detail_lines.append("")
            detail_lines.append(f"inline constexpr const char* kDemo{idx}InstallArgs[] = {{")
            for arg in install_args:
                detail_lines.append(f"    {_cpp_string_literal(arg)},")
            detail_lines.append("};")

        python_features = rec["python_features"]
        if python_features:
            if detail_lines:
                detail_lines.append("")
            detail_lines.append(f"inline constexpr const char* kDemo{idx}PythonFeatures[] = {{")
            for feat in python_features:
                detail_lines.append(f"    {_cpp_string_literal(feat)},")
            detail_lines.append("};")

        downloads = rec["downloads"]
        if downloads:
            if detail_lines:
                detail_lines.append("")
            detail_lines.append(f"inline constexpr DemoDownloadDef kDemo{idx}Downloads[] = {{")
            for dl in downloads:
                detail_lines.extend(
                    [
                        "    {",
                        f"        {_cpp_string_literal(dl['id'])},",
                        f"        {_cpp_string_literal(dl['title'])},",
                        f"        {_cpp_string_literal(dl['kind'])},",
                        f"        {_cpp_string_literal(dl['source_repo'])},",
                        f"        {dl['approximate_bytes']}ULL,",
                        f"        {_cpp_bool_literal(dl['estimate'])},",
                        f"        {_cpp_string_literal(dl['size_source'])},",
                        f"        {_cpp_string_literal(dl['license'])},",
                        f"        {_cpp_bool_literal(dl['gated'])},",
                        "    },",
                    ]
                )
            detail_lines.append("};")

    if detail_lines:
        lines.extend(["", "namespace detail {", "", *detail_lines, "", "}  // namespace detail"])

    lines.append("")
    if records:
        lines.append("inline constexpr DemoDef kDemos[] = {")
        for idx, rec in enumerate(records):
            install_ptr = f"detail::kDemo{idx}InstallArgs" if rec["install_args"] else "nullptr"
            features_ptr = (
                f"detail::kDemo{idx}PythonFeatures" if rec["python_features"] else "nullptr"
            )
            downloads_ptr = f"detail::kDemo{idx}Downloads" if rec["downloads"] else "nullptr"
            lines.extend(
                [
                    "    {",
                    f"        {_cpp_string_literal(rec['id'])},",
                    f"        {_cpp_string_literal(rec['example_id'])},",
                    f"        {_cpp_string_literal(rec['title'])},",
                    f"        {_cpp_string_literal(rec['kind'])},",
                    f"        {_cpp_string_literal(rec['summary'])},",
                    f"        {_cpp_string_literal(rec['bundled_path'])},",
                    f"        {_cpp_string_literal(rec['repository'])},",
                    f"        {_cpp_string_literal(rec['commit'])},",
                    f"        {_cpp_string_literal(rec['caliper_min'])},",
                    f"        {_cpp_string_literal(rec['python_version'])},",
                    f"        {_cpp_string_literal(rec['license'])},",
                    f"        {install_ptr},",
                    f"        {len(rec['install_args'])},",
                    f"        {features_ptr},",
                    f"        {len(rec['python_features'])},",
                    f"        {downloads_ptr},",
                    f"        {len(rec['downloads'])},",
                    f"        {_cpp_string_literal(rec['default_instrument'])},",
                    f"        {_cpp_string_literal(rec['launch_unavailable'])},",
                    f"        {_cpp_string_literal(json.dumps(rec['runs'], separators=(',', ':')))},",
                    "    },",
                ]
            )
        lines.append("};")
    else:
        lines.append("inline constexpr const DemoDef* kDemos = nullptr;")

    lines.extend(
        [
            "",
            f"inline constexpr std::size_t kDemosCount = {len(records)};",
            "",
            "}  // namespace caliper_demos",
        ]
    )
    return "\n".join(lines) + "\n"


def render_demos_json(data: Mapping[str, Any]) -> str:
    """Render src/host/demos.gen.json from registry/demos.toml."""
    payload = {
        "schema_version": 1,
        "demos": _active_demo_records(data),
    }
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def render_demos_python(data: Mapping[str, Any]) -> str:
    """Render python/caliper/_demos_gen.py from registry/demos.toml."""
    records = _active_demo_records(data)
    banner = f"Generated by scripts/registry.py from {DEMOS_TOML_REL}; do not edit by hand."
    lines: list[str] = [
        f'"""Canonical demo catalog definitions. {banner}"""',
        "",
        "from __future__ import annotations",
        "",
    ]
    if not records:
        lines.append("DEMOS: tuple[dict[str, object], ...] = ()")
        return "\n".join(lines) + "\n"

    lines.append("DEMOS: tuple[dict[str, object], ...] = (")
    for rec in records:
        install_args_lit = "[" + ", ".join(_py_string_literal(a) for a in rec["install_args"]) + "]"
        features_lit = (
            "[" + ", ".join(_py_string_literal(f) for f in rec["python_features"]) + "]"
        )
        lines.extend(
            [
                "    {",
                f'        "id": {_py_string_literal(rec["id"])},',
                f'        "example_id": {_py_string_literal(rec["example_id"])},',
                f'        "title": {_py_string_literal(rec["title"])},',
                f'        "kind": {_py_string_literal(rec["kind"])},',
                f'        "summary": {_py_string_literal(rec["summary"])},',
                f'        "bundled_path": {_py_string_literal(rec["bundled_path"])},',
                f'        "repository": {_py_string_literal(rec["repository"])},',
                f'        "commit": {_py_string_literal(rec["commit"])},',
                f'        "caliper_min": {_py_string_literal(rec["caliper_min"])},',
                f'        "python_version": {_py_string_literal(rec["python_version"])},',
                f'        "install_args": {install_args_lit},',
                f'        "license": {_py_string_literal(rec["license"])},',
                f'        "python_features": {features_lit},',
                f'        "default_instrument": {_py_string_literal(rec["default_instrument"])},',
                f'        "launch_unavailable": {_py_string_literal(rec["launch_unavailable"])},',
                f'        "runs": {rec["runs"]!r},',
            ]
        )
        if not rec["downloads"]:
            lines.append('        "downloads": [],')
        else:
            lines.append('        "downloads": [')
            for dl in rec["downloads"]:
                lines.extend(
                    [
                        "            {",
                        f'                "id": {_py_string_literal(dl["id"])},',
                        f'                "title": {_py_string_literal(dl["title"])},',
                        f'                "kind": {_py_string_literal(dl["kind"])},',
                        f'                "source_repo": {_py_string_literal(dl["source_repo"])},',
                        f'                "approximate_bytes": {dl["approximate_bytes"]},',
                        f'                "estimate": {dl["estimate"]!r},',
                        f'                "size_source": {_py_string_literal(dl["size_source"])},',
                        f'                "license": {_py_string_literal(dl["license"])},',
                        f'                "gated": {dl["gated"]!r},',
                        "            },",
                    ]
                )
            lines.append("        ],")
        lines.append("    },")
    lines.append(")")
    return "\n".join(lines) + "\n"
