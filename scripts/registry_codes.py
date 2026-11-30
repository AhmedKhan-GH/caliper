"""Refusal and error codes registry validation, binding generation, doc generation, and scanning."""

from __future__ import annotations

import json
import os
import pathlib
import re
import sys
from collections.abc import Mapping
from typing import Any

try:
    from registry_binding import REGISTRY_DIR_REL, cpp_const_name, upper_const_name
except ModuleNotFoundError:  # pragma: no cover - package import fallback
    from scripts.registry_binding import REGISTRY_DIR_REL, cpp_const_name, upper_const_name

CODES_HEADER_REL = "src/caliper_codes.gen.h"
CODES_PYTHON_REL = "python/caliper/_codes_gen.py"
CODES_TS_REL = "web/src/codes.gen.ts"
CODES_DOC_REL = "docs/reference/refusal-codes.md"
CODES_RESERVED_UPPER_NAMES: frozenset[str] = frozenset({"CODES"})
CODES_TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {"schema_version", "prefixes", "false_positives", "entries"}
)
CODES_PREFIX_KEYS: frozenset[str] = frozenset(
    {"title", "summary", "source", "status", "replaced_by", "copies"}
)
CODES_ENTRY_KEYS: frozenset[str] = frozenset(
    {"summary", "source", "status", "replaced_by", "copies"}
)
CODE_PREFIX_RE = re.compile(r"^[a-z][a-z0-9_]*\Z")
CODE_ID_RE = re.compile(r"^([a-z][a-z0-9_]*)\.([a-z][a-z0-9_]*)\Z")
CODE_FALSE_POSITIVE_KEY_RE = re.compile(r"^[a-z][a-z0-9_]*\.[a-z0-9_]*\Z")
CODES_SCAN_DIRS: tuple[str, ...] = (
    "src",
    "python/caliper",
    "python/src",
    "web/src",
    "web/wasm/src",
)
CODES_NON_CODE_EXTENSIONS: frozenset[str] = frozenset(
    {
        "h",
        "hpp",
        "cpp",
        "cc",
        "c",
        "mm",
        "py",
        "ts",
        "mts",
        "js",
        "mjs",
        "json",
        "toml",
        "yaml",
        "yml",
        "md",
        "wgsl",
        "png",
        "svg",
        "dll",
        "so",
        "dylib",
        "txt",
        "html",
        "css",
        "wasm",
        "db",
        "parquet",
        "csv",
        "npy",
        "npz",
        "safetensors",
        "pt",
        "pth",
        "bin",
        "lock",
        "log",
        "pid",
        "in",
        "cmake",
        "luau",
    }
)
_DISALLOWED_TITLE_LEADING_WORDS: frozenset[str] = frozenset({"a", "an", "the", "your"})
_COMMAND_TABLE_REL = "src/builder/commands/command_table.json"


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


def _validate_prefix_title(ctx: str, title: Any) -> str:
    if not isinstance(title, str) or not title.strip():
        raise ValueError(f"{ctx}.title must be a non-empty string")
    if "\n" in title or "\r" in title:
        raise ValueError(f"{ctx}.title must be a single line")
    cleaned = title.strip()
    if ":" in cleaned or "?" in cleaned:
        raise ValueError(f"{ctx}.title must not contain ':' or '?', got {title!r}")
    first_word = cleaned.split(None, 1)[0].casefold()
    if first_word in _DISALLOWED_TITLE_LEADING_WORDS:
        raise ValueError(
            f"{ctx}.title must not start with 'A', 'An', 'The', or 'Your', got {title!r}"
        )
    return cleaned


def validate_codes(data: dict[str, Any]) -> None:
    """Validate registry/codes.toml."""
    reg = _reg()
    reg.validate_schema_version("codes", data)
    reg_rel = f"{REGISTRY_DIR_REL}/codes.toml"

    unknown_top = sorted(set(data.keys()) - CODES_TOP_LEVEL_KEYS)
    if unknown_top:
        raise ValueError(f"{reg_rel}: unknown top-level key(s): {', '.join(unknown_top)}")

    prefixes = data.get("prefixes")
    if not isinstance(prefixes, dict) or not prefixes:
        raise ValueError(f"{reg_rel}: [prefixes] must be a non-empty table")

    false_positives: dict[str, str] = {}
    if "false_positives" in data:
        raw_fp = data["false_positives"]
        if not isinstance(raw_fp, dict):
            raise ValueError(f"{reg_rel}: [false_positives] must be a table")
        for fp_key, reason in raw_fp.items():
            if not isinstance(fp_key, str) or not CODE_FALSE_POSITIVE_KEY_RE.fullmatch(fp_key):
                raise ValueError(
                    f"{reg_rel}: [false_positives] key {fp_key!r} must match "
                    "^[a-z][a-z0-9_]*\\.[a-z0-9_]*$"
                )
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError(
                    f"{reg_rel}: [false_positives.{fp_key}] reason must be a non-empty string"
                )
            false_positives[fp_key] = reason

    entries = data.get("entries")
    if not isinstance(entries, dict) or not entries:
        raise ValueError(f"{reg_rel}: [entries] must be a non-empty table")

    seen_cpp_names: dict[str, str] = {}
    seen_upper_names: dict[str, str] = {}
    active_prefixes_with_entries: set[str] = set()

    for prefix, pentry in prefixes.items():
        if not isinstance(prefix, str) or not CODE_PREFIX_RE.fullmatch(prefix):
            raise ValueError(
                f"{reg_rel}: [prefixes] key {prefix!r} must match ^[a-z][a-z0-9_]*$"
            )
        ctx = f"{reg_rel}: [prefixes.{prefix}]"
        if not isinstance(pentry, dict):
            raise ValueError(f"{ctx} must be a table")  # noqa: TRY004

        unknown = sorted(set(pentry.keys()) - CODES_PREFIX_KEYS)
        if unknown:
            raise ValueError(f"{ctx} has unknown key(s): {', '.join(unknown)}")

        _validate_prefix_title(ctx, pentry.get("title"))
        reg._validate_relative_path(f"{ctx}.source", pentry.get("source"))
        reg.validate_common_entry("codes", prefix, pentry, section="prefixes")
        reg.validate_copy_value_parts(
            "codes", prefix, pentry["copies"], expected_value=prefix, section="prefixes"
        )

        if pentry["status"] == "active":
            prefix_cpp_name = cpp_const_name(f"prefix_{prefix}")
            if prefix_cpp_name in seen_cpp_names:
                raise ValueError(
                    f"{ctx}: C++ constant name {prefix_cpp_name!r} collides with "
                    f"{seen_cpp_names[prefix_cpp_name]!r}"
                )
            seen_cpp_names[prefix_cpp_name] = f"prefixes.{prefix}"

            prefix_upper_name = upper_const_name(f"prefix_{prefix}")
            if prefix_upper_name in CODES_RESERVED_UPPER_NAMES:
                raise ValueError(
                    f"{ctx}: constant name {prefix_upper_name!r} collides with reserved name"
                )
            if prefix_upper_name in seen_upper_names:
                raise ValueError(
                    f"{ctx}: constant name {prefix_upper_name!r} collides with "
                    f"{seen_upper_names[prefix_upper_name]!r}"
                )
            seen_upper_names[prefix_upper_name] = f"prefixes.{prefix}"

    for code_id, entry in entries.items():
        match = CODE_ID_RE.fullmatch(code_id) if isinstance(code_id, str) else None
        if match is None:
            raise ValueError(
                f"{reg_rel}: [entries] key {code_id!r} must match "
                "^[a-z][a-z0-9_]*\\.[a-z][a-z0-9_]*$"
            )
        prefix = match.group(1)
        if code_id in false_positives:
            raise ValueError(
                f"{reg_rel}: {code_id!r} cannot appear in both [entries] and [false_positives]"
            )

        ctx = f"{reg_rel}: [entries.{code_id}]"
        if not isinstance(entry, dict):
            raise ValueError(f"{ctx} must be a table")  # noqa: TRY004

        unknown = sorted(set(entry.keys()) - CODES_ENTRY_KEYS)
        if unknown:
            raise ValueError(f"{ctx} has unknown key(s): {', '.join(unknown)}")

        if prefix not in prefixes:
            raise ValueError(f"{ctx}: prefix {prefix!r} is not declared under [prefixes]")

        reg._validate_relative_path(f"{ctx}.source", entry.get("source"))
        reg.validate_common_entry("codes", code_id, entry, section="entries")

        if entry["status"] == "active":
            if prefixes[prefix]["status"] != "active":
                raise ValueError(
                    f"{ctx}: active code cannot belong to retired prefix {prefix!r}"
                )
            if not entry["copies"]:
                raise ValueError(f"{ctx}.copies must be non-empty when status is 'active'")

            cpp_name = cpp_const_name(code_id)
            if cpp_name in seen_cpp_names:
                raise ValueError(
                    f"{ctx}: C++ constant name {cpp_name!r} collides with "
                    f"{seen_cpp_names[cpp_name]!r}"
                )
            seen_cpp_names[cpp_name] = code_id

            upper_name = upper_const_name(code_id)
            if upper_name in CODES_RESERVED_UPPER_NAMES:
                raise ValueError(
                    f"{ctx}: constant name {upper_name!r} collides with reserved name"
                )
            if upper_name in seen_upper_names:
                raise ValueError(
                    f"{ctx}: constant name {upper_name!r} collides with "
                    f"{seen_upper_names[upper_name]!r}"
                )
            seen_upper_names[upper_name] = code_id
            active_prefixes_with_entries.add(prefix)

        reg.validate_copy_value_parts(
            "codes", code_id, entry["copies"], expected_value=code_id, section="entries"
        )

    for prefix, pentry in prefixes.items():
        if pentry["status"] == "active" and prefix not in active_prefixes_with_entries:
            raise ValueError(
                f"{reg_rel}: [prefixes.{prefix}] has status 'active' "
                "but no active entries in [entries]"
            )


def _gen_banner(name: str) -> str:
    return f"Generated by scripts/registry.py from {REGISTRY_DIR_REL}/{name}.toml; do not edit by hand."


def _active_prefixes(data: Mapping[str, Any]) -> list[str]:
    prefixes: Mapping[str, Mapping[str, Any]] = data["prefixes"]
    return [
        prefix
        for prefix, pentry in prefixes.items()
        if pentry["status"] == "active"
    ]


def _active_entries(data: Mapping[str, Any]) -> list[str]:
    entries: Mapping[str, Mapping[str, Any]] = data["entries"]
    return [
        code_id
        for code_id, entry in entries.items()
        if entry["status"] == "active"
    ]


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


def _py_ts_string_literal(text: str) -> str:
    """Encode text as a double-quoted Python and TypeScript string literal."""
    return (
        json.dumps(text, ensure_ascii=False)
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def render_codes_header(data: Mapping[str, Any]) -> str:
    """Render src/caliper_codes.gen.h from registry/codes.toml."""
    active_prefixes = _active_prefixes(data)
    active_entries = _active_entries(data)
    lines = [
        "// caliper_codes.gen.h: canonical refusal, error, and diagnostic code constants.",
        f"// {_gen_banner('codes')}",
        "#pragma once",
        "",
        "namespace caliper_codes {",
    ]
    if active_prefixes:
        lines.append("")
        for prefix in active_prefixes:
            cpp_name = cpp_const_name(f"prefix_{prefix}")
            lit = _cpp_string_literal(f"{prefix}.")
            lines.append(f"inline constexpr char {cpp_name}[] = {lit};")
    if active_entries:
        lines.append("")
        for code_id in active_entries:
            cpp_name = cpp_const_name(code_id)
            lit = _cpp_string_literal(code_id)
            lines.append(f"inline constexpr char {cpp_name}[] = {lit};")
    lines.extend(["", "}  // namespace caliper_codes"])
    return "\n".join(lines) + "\n"


def render_codes_python(data: Mapping[str, Any]) -> str:
    """Render python/caliper/_codes_gen.py from registry/codes.toml."""
    active_prefixes = _active_prefixes(data)
    active_entries = _active_entries(data)
    lines = [
        f'"""Canonical refusal, error, and diagnostic codes. {_gen_banner("codes")}"""',
        "",
        "from __future__ import annotations",
        "",
    ]
    if active_entries:
        lines.append("CODES: dict[str, str] = {")
        for code_id in active_entries:
            lit = _py_ts_string_literal(code_id)
            lines.append(f"    {lit}: {lit},")
        lines.append("}")
    else:
        lines.append("CODES: dict[str, str] = {}")
    if active_prefixes:
        lines.append("")
        for prefix in active_prefixes:
            upper_name = upper_const_name(f"prefix_{prefix}")
            lit = _py_ts_string_literal(f"{prefix}.")
            lines.append(f"{upper_name} = {lit}")
    if active_entries:
        lines.append("")
        for code_id in active_entries:
            upper_name = upper_const_name(code_id)
            lit = _py_ts_string_literal(code_id)
            lines.append(f"{upper_name} = {lit}")
    return "\n".join(lines) + "\n"


def render_codes_ts(data: Mapping[str, Any]) -> str:
    """Render web/src/codes.gen.ts from registry/codes.toml."""
    active_prefixes = _active_prefixes(data)
    active_entries = _active_entries(data)
    lines = [
        f"// {_gen_banner('codes')}",
        "",
    ]
    if active_entries:
        lines.append("export const CODES = {")
        for code_id in active_entries:
            lit = _py_ts_string_literal(code_id)
            lines.append(f"  {lit}: {lit},")
        lines.append("} as const satisfies Readonly<Record<string, string>>;")
    else:
        lines.append("export const CODES = {} as const satisfies Readonly<Record<string, string>>;")
    if active_prefixes:
        lines.append("")
        for prefix in active_prefixes:
            upper_name = upper_const_name(f"prefix_{prefix}")
            lit = _py_ts_string_literal(f"{prefix}.")
            lines.append(f"export const {upper_name} = {lit};")
    if active_entries:
        lines.append("")
        for code_id in active_entries:
            upper_name = upper_const_name(code_id)
            lit = _py_ts_string_literal(code_id)
            lines.append(f"export const {upper_name} = {lit};")
    return "\n".join(lines) + "\n"


def render_codes_doc(data: dict[str, Any]) -> str:
    """Render docs/reference/refusal-codes.md from registry/codes.toml."""
    reg = _reg()
    prefixes: dict[str, Any] = data["prefixes"]
    entries: dict[str, Any] = data["entries"]

    active_prefixes = [
        (prefix, pentry)
        for prefix, pentry in prefixes.items()
        if pentry["status"] == "active"
    ]

    lines: list[str] = [
        f"<!-- {reg.gen_banner('codes')} -->",
        "# Refusal Codes",
        "",
        (
            "Caliper App, Caliper CLI, Caliper MCP, Caliper HTTP API, Caliper Python, "
            "and Caliper Web return two-part `domain.reason` codes for refusals, errors, "
            "and warnings. "
            "Every code uses lowercase ASCII letters, digits, and underscores in both parts. "
            "For human-readable templates from manifest and loader checks, "
            "see [Refusal Messages](refusal-messages.md)."
        ),
        "",
        (
            "The file `registry/codes.toml` stores every domain prefix and refusal code. "
            "The script `scripts/registry.py` validates that registry, checks code copies, "
            "and generates this page. "
            "See [Registries](registries.md) for the full list of canonical registries "
            "and their update commands."
        ),
        "",
        "## Domain Prefixes",
        "",
        "Each active prefix below groups related codes by subsystem and names its primary source file.",
        "",
        "| Prefix | Domain | Source | Summary |",
        "|---|---|---|---|",
    ]

    for prefix, pentry in active_prefixes:
        prefix_col = reg.md_code(f"{prefix}.*")
        domain_col = reg.md_cell(pentry["title"])
        source_col = reg.md_code(pentry["source"])
        summary_col = reg.md_cell(pentry["summary"])
        lines.append(f"| {prefix_col} | {domain_col} | {source_col} | {summary_col} |")

    lines.extend(
        [
            "",
            "## Code Catalog",
            "",
            "Each subsection below lists every active code under one domain prefix.",
        ]
    )

    active_by_prefix: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for code_id, entry in entries.items():
        if entry["status"] != "active":
            continue
        prefix = code_id.split(".", 1)[0]
        active_by_prefix.setdefault(prefix, []).append((code_id, entry))

    for prefix, pentry in active_prefixes:
        rows = active_by_prefix.get(prefix, [])
        if not rows:
            continue
        heading = " ".join(pentry["title"].split())
        lines.extend(
            [
                "",
                f"### {heading}",
                "",
                f"Codes under {reg.md_code(f'{prefix}.*')} originate from {reg.md_code(pentry['source'])}.",
                "",
                "| Code | Source | Summary |",
                "|---|---|---|",
            ]
        )
        for code_id, entry in rows:
            code_col = reg.md_code(code_id)
            source_col = reg.md_code(entry["source"])
            summary_col = reg.md_cell(entry["summary"])
            lines.append(f"| {code_col} | {source_col} | {summary_col} |")

    retired_rows = [
        (code_id, entry)
        for code_id, entry in entries.items()
        if entry["status"] == "retired"
    ]
    if retired_rows:
        lines.extend(
            [
                "",
                "## Retired Codes",
                "",
                "Retired codes stay in the registry with a replacement reference instead of silent removal.",
                "",
                "| Code | Replaced By | Source | Summary |",
                "|---|---|---|---|",
            ]
        )
        for code_id, entry in retired_rows:
            code_col = reg.md_code(code_id)
            repl_col = reg.md_code(entry["replaced_by"])
            source_col = reg.md_code(entry["source"])
            summary_col = reg.md_cell(entry["summary"])
            lines.append(f"| {code_col} | {repl_col} | {source_col} | {summary_col} |")

    return "\n".join(lines) + "\n"


def _load_command_names(root: pathlib.Path) -> set[str]:
    cmd_table_path = root / _COMMAND_TABLE_REL
    if not cmd_table_path.is_file():
        return set()
    try:
        payload = json.loads(cmd_table_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return set()
    if not isinstance(payload, dict) or not isinstance(payload.get("commands"), list):
        return set()
    return {
        cmd["name"]
        for cmd in payload["commands"]
        if isinstance(cmd, dict) and isinstance(cmd.get("name"), str)
    }


def _iter_codes_scan_files(root: pathlib.Path) -> list[tuple[pathlib.Path, str]]:
    """Yield sorted (path, rel_posix) pairs for non-test files under CODES_SCAN_DIRS."""
    reg = _reg()
    scanned: list[tuple[pathlib.Path, str]] = []
    for scan_dir_rel in CODES_SCAN_DIRS:
        scan_dir = root / scan_dir_rel
        if not scan_dir.is_dir():
            continue
        for dirpath, dirs, files in os.walk(scan_dir):
            dir_path = pathlib.Path(dirpath)
            rel_dir = dir_path.relative_to(root)
            dirs[:] = sorted(
                d
                for d in dirs
                if d not in reg.ENV_SKIP_DIR_PARTS
                and d != "tests"
                and (rel_dir / d).parts[:3] != ("python", "caliper", "_web")
            )
            for fname in sorted(files):
                if fname.endswith(".inc"):
                    continue
                path = dir_path / fname
                if path.suffix not in reg.ENV_SCAN_SUFFIXES or not path.is_file():
                    continue
                rel_path = path.relative_to(root)
                if any(
                    part in reg.ENV_SKIP_DIR_PARTS or part == "tests"
                    for part in rel_path.parts
                ):
                    continue
                if rel_path.parts[:3] == ("python", "caliper", "_web"):
                    continue
                rel_file = rel_path.as_posix()
                if rel_file in reg.ENV_SKIP_REL_FILES:
                    continue
                scanned.append((path, rel_file))
    return scanned


def _scan_code_literals(root: pathlib.Path) -> list[tuple[str, list[str]]]:
    """Scan CODES_SCAN_DIRS and return (rel_file, sorted dotted code literals) pairs."""
    reg = _reg()
    results: list[tuple[str, list[str]]] = []
    for path, rel_file in _iter_codes_scan_files(root):
        if path.suffix == ".py":
            literals = reg._extract_python_strings(path.read_bytes(), rel_file)
        else:
            is_js_ts = path.suffix in reg.ENV_JS_TS_SUFFIXES
            text = path.read_text(encoding="utf-8", errors="replace")
            literals, _ = reg._extract_clike_strings_and_code(text, is_js_ts=is_js_ts)

        tokens = {lit for lit in literals if CODE_ID_RE.fullmatch(lit)}
        if tokens:
            results.append((rel_file, sorted(tokens)))
    return results


def _copy_captures_value(pattern: str) -> bool:
    """Return True when a copy pattern captures the full registered code value."""
    rx = re.compile(pattern, re.MULTILINE)
    if rx.groupindex:
        return "value" in rx.groupindex or (
            "major" in rx.groupindex and "minor" in rx.groupindex
        )
    return rx.groups == 1


def check_codes(root: pathlib.Path, data: dict[str, Any]) -> list[str]:
    """Check source files, declared copies, and raw or unregistered code literals."""
    reg = _reg()
    reg_rel = f"{REGISTRY_DIR_REL}/codes.toml"
    issues: list[str] = []
    prefixes = data["prefixes"]
    entries = data["entries"]
    false_positives = data.get("false_positives", {})

    for prefix, pentry in prefixes.items():
        src_rel = pentry["source"]
        if not (root / src_rel).is_file():
            issues.append(
                f"{src_rel}: source file is missing (declared by [prefixes.{prefix}] in {reg_rel})"
            )
        issues.extend(
            reg.check_entry_copies(
                root, "codes", prefix, pentry, expected_value=prefix, section="prefixes"
            )
        )

    value_captured_copies: set[tuple[str, str]] = set()
    for code_id, entry in entries.items():
        src_rel = entry["source"]
        if not (root / src_rel).is_file():
            issues.append(
                f"{src_rel}: source file is missing (declared by [entries.{code_id}] in {reg_rel})"
            )
        issues.extend(
            reg.check_entry_copies(
                root, "codes", code_id, entry, expected_value=code_id, section="entries"
            )
        )
        for copy_spec in entry["copies"]:
            if _copy_captures_value(copy_spec["pattern"]):
                copy_file = pathlib.PurePosixPath(copy_spec["file"].replace("\\", "/")).as_posix()
                value_captured_copies.add((copy_file, code_id))

    command_names = _load_command_names(root)
    reported_false_positives: list[tuple[str, str]] = []

    for rel_file, literals in _scan_code_literals(root):
        for literal in literals:
            prefix, suffix = literal.split(".", 1)
            if prefix not in prefixes:
                continue
            if suffix in CODES_NON_CODE_EXTENSIONS:
                continue
            if literal in command_names:
                continue
            if literal in entries:
                if (rel_file, literal) not in value_captured_copies:
                    issues.append(
                        f"{rel_file}: raw code literal {literal!r} should use generated "
                        f"constant from {CODES_HEADER_REL}, {CODES_PYTHON_REL}, or {CODES_TS_REL}"
                    )
                continue
            if literal in false_positives:
                reported_false_positives.append((literal, rel_file))
            else:
                issues.append(
                    f"{rel_file}: unregistered code literal {literal!r} under prefix '{prefix}.*' "
                    f"(add an entry or false_positives reason in {reg_rel})"
                )

    if reported_false_positives:
        unique_fp = {tok for tok, _ in reported_false_positives}
        print(
            f"codes: reported {len(unique_fp)} allow-listed non-code literal(s): "
            f"{', '.join(sorted(unique_fp))}",
            file=sys.stdout,
        )

    return issues
