"""Schema validation and loader helpers for registry/examples.toml."""

from __future__ import annotations

import pathlib
import re
import tomllib
from typing import Any

REGISTRY_DIR_REL = "registry"
EXAMPLES_TOML_REL = f"{REGISTRY_DIR_REL}/examples.toml"
EXAMPLES_DOC_REL = "docs/examples/index.md"

EXAMPLES_TOP_LEVEL_KEYS: frozenset[str] = frozenset({"schema_version", "entries"})
EXAMPLES_REQUIRED_ENTRY_KEYS: frozenset[str] = frozenset(
    {
        "id",
        "title",
        "question",
        "summary",
        "repository",
        "commit",
        "caliper_min",
        "requirements",
        "run_steps",
        "media",
    }
)
EXAMPLES_OPTIONAL_ENTRY_KEYS: frozenset[str] = frozenset({"playback", "status", "replaced_by"})
EXAMPLES_ENTRY_KEYS: frozenset[str] = EXAMPLES_REQUIRED_ENTRY_KEYS | EXAMPLES_OPTIONAL_ENTRY_KEYS
EXAMPLES_MEDIA_KEYS: frozenset[str] = frozenset({"poster", "video"})
EXAMPLES_RUN_STEP_KEYS: frozenset[str] = frozenset({"summary", "command"})
EXAMPLES_RESERVED_SLUGS: frozenset[str] = frozenset({"index", "mnist"})
VALID_STATUSES: frozenset[str] = frozenset({"active", "retired"})

EXAMPLE_KEY_RE = re.compile(r"^[a-z][a-z0-9_]*\Z")
EXAMPLE_ID_RE = re.compile(r"^[a-z][a-z0-9_-]*(?:\.[a-z0-9][a-z0-9_-]*)+\Z")
EXAMPLE_COMMIT_RE = re.compile(r"^[0-9a-f]{40}\Z")
EXAMPLE_SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+(?:[.-][A-Za-z0-9]+)*\Z")
EXAMPLE_SHA_MIN_RE = re.compile(r"^[0-9a-f]{7,40}\Z")


def example_slug(entry_key: str) -> str:
    """Convert a snake_case entry key into its hyphenated page slug."""
    return entry_key.replace("_", "-")


def _validate_non_empty_stripped(ctx: str, value: Any) -> str:
    if type(value) is not str or not value.strip() or value != value.strip():
        raise ValueError(f"{ctx} must be a non-empty stripped string")
    return value


def _validate_rel_posix_path(ctx: str, value: Any) -> str:
    if type(value) is not str or not value.strip() or value != value.strip():
        raise ValueError(f"{ctx} must be a non-empty relative POSIX path string")
    if "\x00" in value:
        raise ValueError(f"{ctx} must not contain NUL bytes")
    if value.startswith("/") or value.endswith("/"):
        raise ValueError(f"{ctx} must be a relative POSIX file path, got {value!r}")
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


def validate_examples_paths(root: pathlib.Path, data: dict[str, Any]) -> None:
    """Verify that media and playback files listed in registry/examples.toml exist."""
    root_path = pathlib.Path(root)
    for entry_key, entry in data["entries"].items():
        ctx = f"{EXAMPLES_TOML_REL}: [entries.{entry_key}]"
        media = entry["media"]
        poster = media["poster"]
        if not (root_path / poster).is_file():
            raise ValueError(f"{ctx}.media.poster file does not exist: {poster}")
        video = media.get("video", "")
        if video and not (root_path / video).is_file():
            raise ValueError(f"{ctx}.media.video file does not exist: {video}")
        playback = entry.get("playback", "")
        if playback and not (root_path / playback).is_file():
            raise ValueError(f"{ctx}.playback file does not exist: {playback}")


def validate_examples(data: dict[str, Any], root: pathlib.Path | None = None) -> None:
    """Validate registry/examples.toml schema and optional repository file paths."""
    if not isinstance(data, dict):
        raise ValueError(f"{EXAMPLES_TOML_REL}: top-level document must be a table")  # noqa: TRY004

    sv = data.get("schema_version")
    if type(sv) is not int or sv != 1:
        raise ValueError(f"{EXAMPLES_TOML_REL}: schema_version must be integer 1, got {sv!r}")

    unknown_top = sorted(set(data.keys()) - EXAMPLES_TOP_LEVEL_KEYS)
    if unknown_top:
        raise ValueError(f"{EXAMPLES_TOML_REL}: unknown top-level key(s): {', '.join(unknown_top)}")

    entries = data.get("entries")
    if not isinstance(entries, dict) or not entries:
        raise ValueError(f"{EXAMPLES_TOML_REL}: [entries] must be a non-empty table")

    seen_ids: dict[str, str] = {}
    for entry_key, entry in entries.items():
        if type(entry_key) is not str or not EXAMPLE_KEY_RE.fullmatch(entry_key):
            raise ValueError(
                f"{EXAMPLES_TOML_REL}: entry key {entry_key!r} must match ^[a-z][a-z0-9_]*$"
            )
        slug = example_slug(entry_key)
        if slug in EXAMPLES_RESERVED_SLUGS:
            raise ValueError(f"{EXAMPLES_TOML_REL}: [entries.{entry_key}] slug {slug!r} is reserved")

        ctx = f"{EXAMPLES_TOML_REL}: [entries.{entry_key}]"
        if not isinstance(entry, dict):
            raise ValueError(f"{ctx} must be a table")  # noqa: TRY004

        unknown_keys = sorted(set(entry.keys()) - EXAMPLES_ENTRY_KEYS)
        if unknown_keys:
            raise ValueError(f"{ctx} has unknown key(s): {', '.join(unknown_keys)}")

        if "status" in entry:
            status = entry["status"]
            if type(status) is not str or status not in VALID_STATUSES:
                raise ValueError(f"{ctx}.status must be 'active' or 'retired', got {status!r}")
        else:
            status = "active"

        if status == "retired":
            _validate_non_empty_stripped(f"{ctx}.replaced_by", entry.get("replaced_by"))
        elif "replaced_by" in entry:
            raise ValueError(f"{ctx}.replaced_by must not be present when status is 'active'")

        example_id = entry.get("id")
        if (
            type(example_id) is not str
            or not example_id.strip()
            or example_id != example_id.strip()
            or not EXAMPLE_ID_RE.fullmatch(example_id)
        ):
            raise ValueError(
                f"{ctx}.id must match ^[a-z][a-z0-9_-]*(?:\\.[a-z0-9][a-z0-9_-]*)+$, "
                f"got {example_id!r}"
            )
        if example_id in seen_ids:
            raise ValueError(
                f"{ctx}.id {example_id!r} duplicates [entries.{seen_ids[example_id]}].id"
            )
        seen_ids[example_id] = entry_key

        for field in ("title", "question", "summary"):
            _validate_non_empty_stripped(f"{ctx}.{field}", entry.get(field))

        repository = entry.get("repository")
        if (
            type(repository) is not str
            or not repository.startswith("https://")
            or repository.endswith("/")
            or any(ch.isspace() for ch in repository)
            or len(repository) <= len("https://")
            or repository[len("https://")] == "/"
        ):
            raise ValueError(
                f"{ctx}.repository must be an https:// URL with no whitespace and no trailing '/', "
                f"got {repository!r}"
            )

        commit = entry.get("commit")
        if type(commit) is not str or not EXAMPLE_COMMIT_RE.fullmatch(commit):
            raise ValueError(
                f"{ctx}.commit must be a 40-character lowercase hex SHA, got {commit!r}"
            )

        caliper_min = entry.get("caliper_min")
        if type(caliper_min) is not str or not (
            EXAMPLE_SEMVER_RE.fullmatch(caliper_min) or EXAMPLE_SHA_MIN_RE.fullmatch(caliper_min)
        ):
            raise ValueError(
                f"{ctx}.caliper_min must be a semantic version or 7-40 char lowercase hex SHA, "
                f"got {caliper_min!r}"
            )

        requirements = entry.get("requirements")
        if not isinstance(requirements, list) or not requirements:
            raise ValueError(f"{ctx}.requirements must be a non-empty list of strings")
        for idx, req in enumerate(requirements):
            _validate_non_empty_stripped(f"{ctx}.requirements[{idx}]", req)

        run_steps = entry.get("run_steps")
        if not isinstance(run_steps, list) or not run_steps:
            raise ValueError(
                f"{ctx}.run_steps must be a non-empty list of {{summary, command}} tables"
            )
        for idx, step in enumerate(run_steps):
            step_ctx = f"{ctx}.run_steps[{idx}]"
            if not isinstance(step, dict):
                raise ValueError(f"{step_ctx} must be a table")  # noqa: TRY004
            if set(step.keys()) != EXAMPLES_RUN_STEP_KEYS:
                raise ValueError(
                    f"{step_ctx} must have exact keys 'summary' and 'command', "
                    f"got {sorted(step.keys())!r}"
                )
            _validate_non_empty_stripped(f"{step_ctx}.summary", step["summary"])
            _validate_non_empty_stripped(f"{step_ctx}.command", step["command"])

        media = entry.get("media")
        if not isinstance(media, dict):
            raise ValueError(f"{ctx}.media must be a table")  # noqa: TRY004
        unknown_media = sorted(set(media.keys()) - EXAMPLES_MEDIA_KEYS)
        if unknown_media:
            raise ValueError(f"{ctx}.media has unknown key(s): {', '.join(unknown_media)}")
        _validate_rel_posix_path(f"{ctx}.media.poster", media.get("poster"))
        if "video" in media:
            video = media["video"]
            if type(video) is not str:
                raise ValueError(f"{ctx}.media.video must be a string, got {video!r}")  # noqa: TRY004
            if video != "":
                _validate_rel_posix_path(f"{ctx}.media.video", video)

        if "playback" in entry:
            playback = entry["playback"]
            if type(playback) is not str:
                raise ValueError(f"{ctx}.playback must be a string, got {playback!r}")  # noqa: TRY004
            if playback != "":
                _validate_rel_posix_path(f"{ctx}.playback", playback)

    if root is not None:
        validate_examples_paths(root, data)


def load_examples(root: pathlib.Path) -> list[dict[str, Any]]:
    """Load, validate, and return ordered active example records from registry/examples.toml."""
    root_path = pathlib.Path(root)
    path = root_path / EXAMPLES_TOML_REL
    if not path.is_file():
        raise FileNotFoundError(f"missing registry file: {EXAMPLES_TOML_REL}")
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        exc.add_note(EXAMPLES_TOML_REL)
        raise
    validate_examples(data, root=root_path)

    records: list[dict[str, Any]] = []
    for entry_key, entry in data["entries"].items():
        status = entry.get("status", "active")
        if status != "active":
            continue
        media = entry["media"]
        records.append(
            {
                "key": entry_key,
                "slug": example_slug(entry_key),
                "id": entry["id"],
                "title": entry["title"],
                "question": entry["question"],
                "summary": entry["summary"],
                "repository": entry["repository"],
                "commit": entry["commit"],
                "caliper_min": entry["caliper_min"],
                "requirements": list(entry["requirements"]),
                "run_steps": [
                    {"summary": step["summary"], "command": step["command"]}
                    for step in entry["run_steps"]
                ],
                "media": {
                    "poster": media["poster"],
                    "video": media.get("video", ""),
                },
                "playback": entry.get("playback", ""),
                "status": status,
            }
        )
    return records
