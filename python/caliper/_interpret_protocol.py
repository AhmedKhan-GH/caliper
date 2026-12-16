"""Bounded structured metadata for interpretation CONTROL requests."""
import base64
import binascii
import json
import math
import re
import struct

CAPABILITY = "interpretation"
OP = "interpret"
VERSION = 1
MAX_BYTES = 262144
MAX_STRING = 4096
MAX_LIST = 512
MAX_FIELDS = 64
MAX_DEPTH = 8
MAX_VALUES = 16384
EVAL_METHOD = "run.eval"
EVAL_INPUT_ELEMENTS_MAX = 4194304
EVAL_B64_ELEMENTS_MAX = 16384
EVAL_INPUT_RANK_MAX = 8
EVAL_B64_CHUNKS_MAX = 22
EVAL_REPLY_TAG_MAX = 16777215
EVAL_REPLY_ROWS_MAX = 4096
EVAL_REPLY_FULL = "full"
EVAL_REPLY_SCORES = "scores"
# The view of a scores reply. A request with a key replies in the view eval.reply.<key> (reply_view).
EVAL_REPLY_VIEW = "eval.reply"
EVAL_OWNED_VIEW = "eval.owned"
EVAL_OWNED_SINGLE_VIEW = "eval.own1"
# The byte limit of a view name (limit wire_name_max), which eval.reply.<key> must fit.
VIEW_NAME_MAX = 63
EVAL_KEY_MAX = VIEW_NAME_MAX - len(EVAL_REPLY_VIEW) - 1
# The key takes the grammar of a view name, as caliper.show names it (_publish._NAME).
_EVAL_KEY = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\Z")
# The keys of each expansion object of a scores request (docs/development/ui-pieces.md, Scores Reply).
EVAL_EXPANSIONS = {
    "occlude": frozenset(("size", "stride", "fill")),
    "affine": frozenset(("dx", "dy", "angles", "fill")),
}
_EVAL_PAYLOAD_KEYS = frozenset(("shape", "data_b64", "section"))
_EVAL_OPTION_KEYS = frozenset(("reply", "tag", "expand", "key", "eval_id", "parent_eval_id"))
_DTYPE_F32 = 0
_ENCODING_RAW = 0
READ_METHODS = frozenset((
    "feature.dictionary", "feature.show", "feature.examples",
    "trace.status", "trace.read", EVAL_METHOD,
))
METHODS = READ_METHODS | {"trace.run", "patch.sweep", "trace.validate"}


def text(value, limit=MAX_STRING, empty=True):
    if not isinstance(value, str) or (not empty and not value):
        return False
    try:
        return len(value.encode("utf-8")) <= limit and "\x00" not in value
    except UnicodeError:
        return False


def integer(value, low, high):
    return type(value) is int and low <= value <= high


def bounded(value):
    """Check object bytes, depth, fields, arrays, strings, and finite numbers."""
    count = 0

    def visit(v, depth):
        nonlocal count
        count += 1
        if depth > MAX_DEPTH or count > MAX_VALUES:
            return False
        if v is None or type(v) is bool:
            return True
        if type(v) is int:
            return abs(v) <= 2**53 - 1
        if type(v) is float:
            return math.isfinite(v)
        if isinstance(v, str):
            return text(v)
        if type(v) is list:
            return len(v) <= MAX_LIST and all(visit(x, depth + 1) for x in v)
        if type(v) is dict:
            return len(v) <= MAX_FIELDS and all(text(k, 63, False) and visit(x, depth + 1) for k, x in v.items())
        return False

    return (type(value) is dict and visit(value, 0)
            and len(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")) <= MAX_BYTES)


def _all_finite_f32(raw, numel):
    try:
        import numpy as np
    except ImportError:
        np = None
    if np is not None:
        arr = np.frombuffer(raw, dtype="<f4", count=numel)
        return bool(np.isfinite(arr).all())
    return all(math.isfinite(x) for x in struct.unpack(f"<{numel}f", raw))


def decode_eval_payload(params, section=None):
    """Validate and decode a run.eval params object into ``(shape, raw_bytes)``, or ``None``."""
    if type(params) is not dict:
        return None
    keys = set(params) - _EVAL_OPTION_KEYS
    has_b64 = keys == {"shape", "data_b64"}
    has_sec = keys == {"shape", "section"}
    if not (has_b64 or has_sec):
        return None
    shape = params["shape"]
    if type(shape) is not list or not 1 <= len(shape) <= EVAL_INPUT_RANK_MAX:
        return None
    max_elems = EVAL_INPUT_ELEMENTS_MAX if has_sec else EVAL_B64_ELEMENTS_MAX
    numel = 1
    for dim in shape:
        if not integer(dim, 1, max_elems):
            return None
        numel *= dim
        if numel > max_elems:
            return None
    expected = numel * 4
    if has_sec:
        if params["section"] != "input" or section is None:
            return None
        sec_name = getattr(section, "name", None)
        if sec_name not in ("", "input"):
            return None
        if int(getattr(section, "dtype", -1)) != _DTYPE_F32 or int(getattr(section, "encoding", -1)) != _ENCODING_RAW:
            return None
        if list(getattr(section, "shape", ())) != shape:
            return None
        raw = bytes(section.data)
        if len(raw) != expected or not _all_finite_f32(raw, numel):
            return None
        return list(shape), raw
    if section is not None:
        return None
    chunks = params["data_b64"]
    if type(chunks) is not list or not 1 <= len(chunks) <= EVAL_B64_CHUNKS_MAX:
        return None
    parts = []
    total = 0
    for chunk in chunks:
        if not text(chunk, limit=MAX_STRING, empty=False):
            return None
        try:
            decoded = base64.b64decode(chunk, validate=True)
        except (binascii.Error, ValueError):
            return None
        total += len(decoded)
        if total > expected:
            return None
        parts.append(decoded)
    if total != expected:
        return None
    raw = b"".join(parts)
    if not _all_finite_f32(raw, numel):
        return None
    return list(shape), raw


def _finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def eval_key(value):
    """True for the key of a scores request: a view name of at most ``EVAL_KEY_MAX`` bytes, so that the
    reply view ``eval.reply.<key>`` fits the view name limit."""
    return type(value) is str and len(value) <= EVAL_KEY_MAX and _EVAL_KEY.fullmatch(value) is not None


def reply_view(key, owned=False):
    """Return a keyed evaluation view in its own publication namespace."""
    prefix = EVAL_OWNED_VIEW if owned else EVAL_REPLY_VIEW
    return f"{prefix}.{key}" if key else prefix


def requested_reply_views(params):
    """Return the keyed views that this request can publish."""
    key = params.get("key")
    if not key:
        return ()
    owned = "eval_id" in params
    primary = reply_view(key, owned)
    if (owned and params.get("reply", EVAL_REPLY_FULL) == EVAL_REPLY_FULL
            and len(params["shape"]) >= 2 and params["shape"][0] == 1):
        return primary, f"{EVAL_OWNED_SINGLE_VIEW}.{key}"
    return (primary,)


def is_full_occlusion_request(value):
    """Recognize the negotiated form of a run.eval request before option validation."""
    if not isinstance(value, dict) or value.get("method") != EVAL_METHOD:
        return False
    params = value.get("params")
    if not isinstance(params, dict) or params.get("reply") != EVAL_REPLY_FULL:
        return False
    expand = params.get("expand")
    return isinstance(expand, dict) and "occlude" in expand


def eval_options(params):
    """Validate the optional ``reply``, ``tag``, ``expand`` and ``key`` keys of a run.eval params object.

    Returns ``{"reply", "tag", "expand", "rows", "key"}`` or ``None``. ``expand`` is ``None`` or a pair of
    the expansion name and its object, ``rows`` is the batch size of the evaluation, and ``key`` names the
    requester, ``""`` without a key. A scores reply holds at most ``EVAL_REPLY_ROWS_MAX`` rows, the largest
    heatmap extent of the wire, so that its view keeps every row. The payload keys are checked by
    :func:`decode_eval_payload`.
    """
    if type(params) is not dict:
        return None
    reply = params.get("reply", EVAL_REPLY_FULL)
    if reply not in (EVAL_REPLY_FULL, EVAL_REPLY_SCORES) or type(reply) is not str:
        return None
    eval_id = params.get("eval_id")
    owned = "eval_id" in params
    if owned and (type(eval_id) is not str or re.fullmatch(r"[0-9a-f]{32}", eval_id) is None
                  or "key" not in params):
        return None
    parent = params.get("parent_eval_id")
    if "parent_eval_id" in params and (not owned or reply != EVAL_REPLY_SCORES
                                       or type(parent) is not str or re.fullmatch(r"[0-9a-f]{32}", parent) is None):
        return None
    expand = params.get("expand")
    full_occlusion = (params.get("reply") == EVAL_REPLY_FULL and owned
                      and type(expand) is dict and "occlude" in expand)
    if reply != EVAL_REPLY_SCORES and not full_occlusion and (
            "tag" in params or "expand" in params or ("key" in params and not owned)):
        return None
    tag = params.get("tag", 0)
    if not integer(tag, 0, EVAL_REPLY_TAG_MAX):
        return None
    requester = params.get("key", "")
    if "key" in params and not eval_key(requester):
        return None
    shape = params.get("shape")
    if type(shape) is not list or not shape or not all(integer(d, 1, EVAL_INPUT_ELEMENTS_MAX) for d in shape):
        return None
    rows = shape[0]
    if "expand" in params:
        if type(expand) is not dict or len(expand) != 1:
            return None
        ((kind, spec),) = expand.items()
        if kind not in EVAL_EXPANSIONS or type(spec) is not dict or set(spec) != EVAL_EXPANSIONS[kind]:
            return None
        if len(shape) != 4 or shape[0] != 1 or not _finite_number(spec["fill"]):
            return None
        _, channels, height, width = shape
        if kind == "occlude":
            size, stride = spec["size"], spec["stride"]
            if not integer(size, 1, min(height, width)) or not integer(stride, 1, max(height, width)):
                return None
            rows = 1 + ((height - size) // stride + 1) * ((width - size) // stride + 1)
        else:
            counts = []
            for key in ("dx", "dy", "angles"):
                values = spec[key]
                if (type(values) is not list or not 1 <= len(values) <= MAX_LIST
                        or not all(_finite_number(v) for v in values)):
                    return None
                counts.append(len(values))
            rows = 1 + counts[0] * counts[1] * counts[2]
        if rows * channels * height * width > EVAL_INPUT_ELEMENTS_MAX:
            return None
        expand = (kind, spec)
    if (reply == EVAL_REPLY_SCORES or full_occlusion) and rows > EVAL_REPLY_ROWS_MAX:
        return None
    options = {"reply": reply, "tag": tag, "expand": expand, "rows": rows, "key": requester}
    if owned:
        options["eval_id"] = eval_id
    if parent is not None:
        options["parent_eval_id"] = parent
    return options


def request(value, section=None):
    if not bounded(value) or set(value) != {"version", "method", "params"}:
        return False
    if type(value["version"]) is not int or value["version"] != VERSION:
        return False
    method, p = value["method"], value["params"]
    if not isinstance(method, str) or method not in METHODS or type(p) is not dict:
        return False
    if method != EVAL_METHOD and section is not None:
        return False
    allowed = {
        "feature.dictionary": set(), "trace.status": set(), "trace.validate": set(),
        "patch.sweep": {"clean_prompt", "corrupted_prompt", "metric"},
        "feature.show": {"layer", "feature", "node"},
        "feature.examples": {"layer", "feature", "node", "limit"},
        "trace.run": {"prompt", "max_targets", "max_nodes", "max_edges",
                      "max_n_logits", "desired_logit_prob", "node_threshold", "edge_threshold",
                      "batch_size", "update_interval"},
        "trace.read": {"node_offset", "node_limit", "edge_offset", "edge_limit"},
        EVAL_METHOD: _EVAL_PAYLOAD_KEYS | _EVAL_OPTION_KEYS,
    }[method]
    if set(p) - allowed:
        return False
    if method == EVAL_METHOD:
        return decode_eval_payload(p, section=section) is not None and eval_options(p) is not None
    bounds = {"layer": (0, 4095), "feature": (0, 2**31 - 1), "node": (0, 8191),
              "limit": (0, 16), "max_targets": (0, 5000),
              "max_nodes": (1, 8192), "max_edges": (0, 262144),
              "max_n_logits": (1, 10), "update_interval": (1, 128),
              "node_offset": (0, 8192), "edge_offset": (0, 262144),
              "node_limit": (0, 256), "edge_limit": (0, 256)}
    if any(k in p and not integer(p[k], *b) for k, b in bounds.items()):
        return False
    if method in ("feature.show", "feature.examples"):
        return (("node" in p and "layer" not in p and "feature" not in p)
                or ("node" not in p and "layer" in p and "feature" in p))
    if method == "patch.sweep":
        metric = p.get("metric")
        return (text(p.get("clean_prompt"), empty=False) and text(p.get("corrupted_prompt"), empty=False)
                and type(metric) is dict and set(metric) == {"positive_token", "negative_token"}
                and all(integer(v, 0, 2**31 - 1) for v in metric.values())
                and metric["positive_token"] != metric["negative_token"])
    if method == "trace.run":
        if p.get("batch_size") is not None and not integer(p["batch_size"], 1, 512):
            return False
        for key in ("desired_logit_prob", "node_threshold", "edge_threshold"):
            if key in p and (type(p[key]) not in (int, float) or not 0 <= p[key] <= 1):
                return False
        return text(p.get("prompt"), empty=False)
    return True
