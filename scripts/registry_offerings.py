"""Schema validation and loader helpers for registry/offerings.toml and site interfaces in registry/names.toml."""

from __future__ import annotations

import pathlib
import re
import tomllib
from typing import Any

REGISTRY_DIR_REL = "registry"
OFFERINGS_TOML_REL = f"{REGISTRY_DIR_REL}/offerings.toml"
NAMES_TOML_REL = f"{REGISTRY_DIR_REL}/names.toml"

OFFERINGS_TOP_LEVEL_KEYS: frozenset[str] = frozenset({"schema_version", "intro", "entries"})
OFFERINGS_REQUIRED_ENTRY_KEYS: frozenset[str] = frozenset(
    {"id", "title", "summary", "menu_summary", "status"}
)
OFFERINGS_OPTIONAL_ENTRY_KEYS: frozenset[str] = frozenset(
    {"order", "doc", "replaced_by", "install_command", "facts"}
)
OFFERINGS_ENTRY_KEYS: frozenset[str] = OFFERINGS_REQUIRED_ENTRY_KEYS | OFFERINGS_OPTIONAL_ENTRY_KEYS
OFFERINGS_VALID_STATUSES: frozenset[str] = frozenset({"available", "planned", "retired"})
OFFERINGS_KEY_RE = re.compile(r"^[a-z][a-z0-9_]*\Z")

SITE_ANCHOR_ID_RE = re.compile(r"^caliper-[a-z0-9]+(?:-[a-z0-9]+)*\Z")
MAX_MENU_SUMMARY_LEN = 60

INTERFACES_SECTION_KEYS: frozenset[str] = frozenset({"intro", "groups"})
INTERFACE_GROUP_KEYS: frozenset[str] = frozenset({"title", "products"})
INTERFACE_SITE_REQUIRED_KEYS: frozenset[str] = frozenset(
    {"site_order", "site_summary", "menu_summary", "site_doc"}
)
INTERFACE_SITE_OPTIONAL_KEYS: frozenset[str] = frozenset({"site_id", "site_status"})
INTERFACE_SITE_KEYS: frozenset[str] = INTERFACE_SITE_REQUIRED_KEYS | INTERFACE_SITE_OPTIONAL_KEYS
INTERFACE_VALID_STATUSES: frozenset[str] = frozenset({"In progress", "Planned"})


def _validate_non_empty_stripped(ctx: str, value: Any) -> str:
    if type(value) is not str or not value.strip() or value != value.strip():
        raise ValueError(f"{ctx} must be a non-empty stripped string")
    return value


def _validate_menu_summary(ctx: str, value: Any) -> str:
    summary = _validate_non_empty_stripped(ctx, value)
    if len(summary) > MAX_MENU_SUMMARY_LEN:
        raise ValueError(
            f"{ctx} must be at most {MAX_MENU_SUMMARY_LEN} characters, got {len(summary)}"
        )
    return summary


def _validate_positive_int(ctx: str, value: Any) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{ctx} must be a positive integer, got {value!r}")
    return value


def _validate_doc_path(ctx: str, value: Any) -> str:
    if type(value) is not str or not value.strip() or value != value.strip():
        raise ValueError(f"{ctx} must be a non-empty relative POSIX path under docs/")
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
    if len(segments) < 2 or segments[0] != "docs" or not segments[-1].endswith(".md") or segments[-1] == ".md":
        raise ValueError(f"{ctx} must be a relative docs/.../*.md path, got {value!r}")
    return value


def _validate_anchor_id(ctx: str, value: Any) -> str:
    if (
        type(value) is not str
        or not value.strip()
        or value != value.strip()
        or not SITE_ANCHOR_ID_RE.fullmatch(value)
    ):
        raise ValueError(
            f"{ctx} must match ^caliper-[a-z0-9]+(?:-[a-z0-9]+)*$, got {value!r}"
        )
    return value


def derive_site_id(title: str) -> str:
    """Derive a deterministic hyphenated anchor slug from a product title.

    Replaces '++' with 'pp' (so 'Caliper C++' becomes 'caliper-cpp'), lowercases,
    and collapses non-alphanumeric runs into single hyphens.
    """
    normalized = title.replace("++", "pp").lower()
    return re.sub(r"[^a-z0-9]+", "-", normalized).strip("-")


def interface_site_id(entry: dict[str, Any]) -> str:
    """Return the explicit site_id on a product entry or derive one from title."""
    if "site_id" in entry:
        return str(entry["site_id"])
    return derive_site_id(str(entry["title"]))


def validate_names_interface_paths(root: pathlib.Path, data: dict[str, Any]) -> None:
    """Verify that every site_doc path declared on [products.*] in registry/names.toml exists."""
    root_path = pathlib.Path(root)
    products = data.get("products", {})
    if not isinstance(products, dict):
        return
    for entry_id, entry in products.items():
        if not isinstance(entry, dict) or "site_doc" not in entry:
            continue
        doc = entry["site_doc"]
        if not (root_path / doc).is_file():
            raise ValueError(
                f"{NAMES_TOML_REL}: [products.{entry_id}].site_doc file does not exist: {doc}"
            )


def validate_names_interfaces(
    data: dict[str, Any],
    root: pathlib.Path | None = None,
    *,
    require_interfaces: bool = False,
) -> None:
    """Validate [interfaces] and [products.*] site_* / menu_summary metadata in registry/names.toml."""
    products = data.get("products")
    if not isinstance(products, dict):
        raise ValueError(f"{NAMES_TOML_REL}: [products] must be a table")  # noqa: TRY004

    has_interfaces_table = "interfaces" in data
    interface_products: list[tuple[str, dict[str, Any]]] = [
        (entry_id, entry)
        for entry_id, entry in products.items()
        if isinstance(entry, dict) and (set(entry.keys()) & INTERFACE_SITE_KEYS)
    ]

    if not has_interfaces_table and not interface_products:
        if require_interfaces:
            raise ValueError(f"{NAMES_TOML_REL}: missing required [interfaces] table")
        return

    if not has_interfaces_table:
        raise ValueError(
            f"{NAMES_TOML_REL}: [interfaces] table with intro is required when products define site_* fields"
        )

    interfaces_tbl = data["interfaces"]
    if not isinstance(interfaces_tbl, dict):
        raise ValueError(f"{NAMES_TOML_REL}: [interfaces] must be a table")  # noqa: TRY004
    unknown_iface_keys = sorted(set(interfaces_tbl.keys()) - INTERFACES_SECTION_KEYS)
    if unknown_iface_keys:
        raise ValueError(
            f"{NAMES_TOML_REL}: [interfaces] has unknown key(s): {', '.join(unknown_iface_keys)}"
        )
    _validate_non_empty_stripped(f"{NAMES_TOML_REL}: [interfaces].intro", interfaces_tbl.get("intro"))

    if not interface_products:
        raise ValueError(
            f"{NAMES_TOML_REL}: [interfaces] is present but no [products.*] entry defines site_* fields"
        )

    seen_orders: dict[int, str] = {}
    seen_site_ids: dict[str, str] = {}
    for entry_id, entry in interface_products:
        ctx = f"{NAMES_TOML_REL}: [products.{entry_id}]"
        missing_keys = sorted(INTERFACE_SITE_REQUIRED_KEYS - set(entry.keys()))
        if missing_keys:
            raise ValueError(
                f"{ctx} defines site metadata and is missing required key(s): {', '.join(missing_keys)}"
            )

        order = _validate_positive_int(f"{ctx}.site_order", entry["site_order"])
        if order in seen_orders:
            raise ValueError(
                f"{ctx}.site_order {order} duplicates [products.{seen_orders[order]}].site_order"
            )
        seen_orders[order] = entry_id

        title = _validate_non_empty_stripped(f"{ctx}.title", entry.get("title"))
        _validate_non_empty_stripped(f"{ctx}.site_summary", entry["site_summary"])
        _validate_menu_summary(f"{ctx}.menu_summary", entry["menu_summary"])
        _validate_doc_path(f"{ctx}.site_doc", entry["site_doc"])

        if "site_id" in entry:
            anchor_id = _validate_anchor_id(f"{ctx}.site_id", entry["site_id"])
        else:
            anchor_id = _validate_anchor_id(f"{ctx} derived site_id", derive_site_id(title))
        if anchor_id in seen_site_ids:
            raise ValueError(
                f"{ctx} anchor id {anchor_id!r} duplicates [products.{seen_site_ids[anchor_id]}]"
            )
        seen_site_ids[anchor_id] = entry_id

        if "site_status" in entry:
            site_status = entry["site_status"]
            if type(site_status) is not str or site_status not in INTERFACE_VALID_STATUSES:
                allowed = ", ".join(sorted(INTERFACE_VALID_STATUSES))
                raise ValueError(
                    f"{ctx}.site_status must be one of {allowed}, got {site_status!r}"
                )

    expected_orders = list(range(1, len(seen_orders) + 1))
    actual_orders = sorted(seen_orders)
    if actual_orders != expected_orders:
        raise ValueError(
            f"{NAMES_TOML_REL}: product site_order values must be contiguous 1..{len(seen_orders)}, "
            f"got {actual_orders}"
        )

    if "groups" in interfaces_tbl:
        _validate_interface_groups(interfaces_tbl["groups"], seen_orders)

    if root is not None:
        validate_names_interface_paths(root, data)


def _validate_interface_groups(groups: Any, seen_orders: dict[int, str]) -> None:
    """Check that [interfaces].groups lists every site interface once, in site_order order."""
    ctx = f"{NAMES_TOML_REL}: [interfaces].groups"
    if not isinstance(groups, list) or not groups:
        raise ValueError(f"{ctx} must be a non-empty array of tables")
    listed: list[str] = []
    for index, group in enumerate(groups):
        gctx = f"{ctx}[{index}]"
        if not isinstance(group, dict):
            raise ValueError(f"{gctx} must be a table")  # noqa: TRY004
        unknown = sorted(set(group.keys()) - INTERFACE_GROUP_KEYS)
        missing = sorted(INTERFACE_GROUP_KEYS - set(group.keys()))
        if unknown or missing:
            raise ValueError(f"{gctx} needs exactly the keys title and products")
        _validate_non_empty_stripped(f"{gctx}.title", group["title"])
        products = group["products"]
        if not isinstance(products, list) or not products or not all(type(p) is str for p in products):
            raise ValueError(f"{gctx}.products must be a non-empty array of product keys")
        listed.extend(products)
    expected = [seen_orders[order] for order in sorted(seen_orders)]
    if listed != expected:
        raise ValueError(
            f"{ctx} must list every product with a site_order once, in site_order order: "
            f"expected {expected}, got {listed}"
        )


def validate_offerings_paths(root: pathlib.Path, data: dict[str, Any]) -> None:
    """Verify that non-empty doc paths declared in registry/offerings.toml exist."""
    root_path = pathlib.Path(root)
    for entry_key, entry in data["entries"].items():
        doc = entry.get("doc", "")
        if doc and not (root_path / doc).is_file():
            raise ValueError(
                f"{OFFERINGS_TOML_REL}: [entries.{entry_key}].doc file does not exist: {doc}"
            )


def validate_offerings(data: dict[str, Any], root: pathlib.Path | None = None) -> None:
    """Validate registry/offerings.toml schema and optional repository documentation paths."""
    if not isinstance(data, dict):
        raise ValueError(f"{OFFERINGS_TOML_REL}: top-level document must be a table")  # noqa: TRY004

    sv = data.get("schema_version")
    if type(sv) is not int or sv != 1:
        raise ValueError(f"{OFFERINGS_TOML_REL}: schema_version must be integer 1, got {sv!r}")

    unknown_top = sorted(set(data.keys()) - OFFERINGS_TOP_LEVEL_KEYS)
    if unknown_top:
        raise ValueError(f"{OFFERINGS_TOML_REL}: unknown top-level key(s): {', '.join(unknown_top)}")

    _validate_non_empty_stripped(f"{OFFERINGS_TOML_REL}: intro", data.get("intro"))

    entries = data.get("entries")
    if not isinstance(entries, dict) or not entries:
        raise ValueError(f"{OFFERINGS_TOML_REL}: [entries] must be a non-empty table")

    seen_ids: dict[str, str] = {}
    seen_orders: dict[int, str] = {}
    for entry_key, entry in entries.items():
        if type(entry_key) is not str or not OFFERINGS_KEY_RE.fullmatch(entry_key):
            raise ValueError(
                f"{OFFERINGS_TOML_REL}: entry key {entry_key!r} must match ^[a-z][a-z0-9_]*$"
            )
        ctx = f"{OFFERINGS_TOML_REL}: [entries.{entry_key}]"
        if not isinstance(entry, dict):
            raise ValueError(f"{ctx} must be a table")  # noqa: TRY004

        unknown_keys = sorted(set(entry.keys()) - OFFERINGS_ENTRY_KEYS)
        if unknown_keys:
            raise ValueError(f"{ctx} has unknown key(s): {', '.join(unknown_keys)}")

        status = entry.get("status")
        if type(status) is not str or status not in OFFERINGS_VALID_STATUSES:
            allowed = ", ".join(sorted(OFFERINGS_VALID_STATUSES))
            raise ValueError(f"{ctx}.status must be one of {allowed}, got {status!r}")

        if status == "retired":
            _validate_non_empty_stripped(f"{ctx}.replaced_by", entry.get("replaced_by"))
            if "order" in entry:
                _validate_positive_int(f"{ctx}.order", entry["order"])
        else:
            if "replaced_by" in entry:
                raise ValueError(
                    f"{ctx}.replaced_by must not be present when status is {status!r}"
                )
            order = _validate_positive_int(f"{ctx}.order", entry.get("order"))
            if order in seen_orders:
                raise ValueError(
                    f"{ctx}.order {order} duplicates [entries.{seen_orders[order]}].order"
                )
            seen_orders[order] = entry_key

        offering_id = _validate_anchor_id(f"{ctx}.id", entry.get("id"))
        if offering_id in seen_ids:
            raise ValueError(
                f"{ctx}.id {offering_id!r} duplicates [entries.{seen_ids[offering_id]}].id"
            )
        seen_ids[offering_id] = entry_key

        _validate_non_empty_stripped(f"{ctx}.title", entry.get("title"))
        _validate_non_empty_stripped(f"{ctx}.summary", entry.get("summary"))
        _validate_menu_summary(f"{ctx}.menu_summary", entry.get("menu_summary"))

        if "doc" in entry:
            doc = entry["doc"]
            if type(doc) is not str:
                raise ValueError(f"{ctx}.doc must be a string, got {doc!r}")
            if doc != "":
                _validate_doc_path(f"{ctx}.doc", doc)

        if "install_command" in entry:
            if status != "available":
                raise ValueError(
                    f"{ctx}.install_command must only be set when status is 'available'"
                )
            _validate_non_empty_stripped(f"{ctx}.install_command", entry["install_command"])

        if "facts" in entry:
            if status != "available":
                raise ValueError(
                    f"{ctx}.facts must only be set when status is 'available'"
                )
            facts = entry["facts"]
            if not isinstance(facts, list) or not facts:
                raise ValueError(f"{ctx}.facts must be a non-empty list of strings")
            for idx, fact in enumerate(facts):
                _validate_non_empty_stripped(f"{ctx}.facts[{idx}]", fact)

    expected_orders = list(range(1, len(seen_orders) + 1))
    actual_orders = sorted(seen_orders)
    if actual_orders != expected_orders:
        raise ValueError(
            f"{OFFERINGS_TOML_REL}: non-retired order values must be contiguous "
            f"1..{len(seen_orders)}, got {actual_orders}"
        )

    if root is not None:
        validate_offerings_paths(root, data)


def load_offerings(root: pathlib.Path) -> dict[str, Any]:
    """Load, validate, and return intro and ordered non-retired offerings from registry/offerings.toml."""
    root_path = pathlib.Path(root)
    path = root_path / OFFERINGS_TOML_REL
    if not path.is_file():
        raise FileNotFoundError(f"missing registry file: {OFFERINGS_TOML_REL}")
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        exc.add_note(OFFERINGS_TOML_REL)
        raise
    validate_offerings(data, root=root_path)

    records: list[dict[str, Any]] = []
    for entry_key, entry in data["entries"].items():
        status = entry["status"]
        if status == "retired":
            continue
        record: dict[str, Any] = {
            "key": entry_key,
            "id": entry["id"],
            "order": entry["order"],
            "title": entry["title"],
            "summary": entry["summary"],
            "menu_summary": entry["menu_summary"],
            "status": status,
            "status_label": "Planned" if status == "planned" else "",
            "doc": entry.get("doc", ""),
        }
        if "install_command" in entry:
            record["install_command"] = entry["install_command"]
        if "facts" in entry:
            record["facts"] = list(entry["facts"])
        records.append(record)
    records.sort(key=lambda rec: rec["order"])
    return {"intro": data["intro"], "entries": records}


def load_interfaces(root: pathlib.Path) -> dict[str, Any]:
    """Load, validate, and return intro and ordered site interfaces from registry/names.toml."""
    root_path = pathlib.Path(root)
    path = root_path / NAMES_TOML_REL
    if not path.is_file():
        raise FileNotFoundError(f"missing registry file: {NAMES_TOML_REL}")
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        exc.add_note(NAMES_TOML_REL)
        raise
    sv = data.get("schema_version")
    if type(sv) is not int or sv != 1:
        raise ValueError(f"{NAMES_TOML_REL}: schema_version must be integer 1, got {sv!r}")
    validate_names_interfaces(data, root=root_path, require_interfaces=True)

    records: list[dict[str, Any]] = []
    for entry_id, entry in data["products"].items():
        if "site_order" not in entry:
            continue
        status_label = entry.get("site_status", "")
        records.append(
            {
                "key": entry_id,
                "id": interface_site_id(entry),
                "order": entry["site_order"],
                "title": entry["title"],
                "summary": entry["site_summary"],
                "menu_summary": entry["menu_summary"],
                "status": status_label,
                "status_label": status_label,
                "doc": entry["site_doc"],
                "code": entry["code_names"][0] if entry.get("code_names") else "",
            }
        )
    records.sort(key=lambda rec: rec["order"])
    groups = [
        {"title": group["title"], "keys": list(group["products"])}
        for group in data["interfaces"].get("groups", [])
    ]
    return {"intro": data["interfaces"]["intro"], "entries": records, "groups": groups}
