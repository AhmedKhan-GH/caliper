"""Bounded structured metadata for interpretation CONTROL requests."""
import base64
import binascii
import json
import math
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
EVAL_INPUT_ELEMENTS_MAX = 16384
EVAL_INPUT_RANK_MAX = 8
EVAL_B64_CHUNKS_MAX = 22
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


def decode_eval_payload(params):
    """Validate and decode a run.eval params object into ``(shape, raw_bytes)``, or ``None``."""
    if type(params) is not dict or set(params) != {"shape", "data_b64"}:
        return None
    shape = params["shape"]
    if type(shape) is not list or not 1 <= len(shape) <= EVAL_INPUT_RANK_MAX:
        return None
    numel = 1
    for dim in shape:
        if not integer(dim, 1, EVAL_INPUT_ELEMENTS_MAX):
            return None
        numel *= dim
        if numel > EVAL_INPUT_ELEMENTS_MAX:
            return None
    chunks = params["data_b64"]
    if type(chunks) is not list or not 1 <= len(chunks) <= EVAL_B64_CHUNKS_MAX:
        return None
    parts = []
    total = 0
    expected = numel * 4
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
    if not all(math.isfinite(x) for x in struct.unpack(f"<{numel}f", raw)):
        return None
    return list(shape), raw


def request(value):
    if not bounded(value) or set(value) != {"version", "method", "params"}:
        return False
    if type(value["version"]) is not int or value["version"] != VERSION:
        return False
    method, p = value["method"], value["params"]
    if not isinstance(method, str) or method not in METHODS or type(p) is not dict:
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
        EVAL_METHOD: {"shape", "data_b64"},
    }[method]
    if set(p) - allowed:
        return False
    if method == EVAL_METHOD:
        return decode_eval_payload(p) is not None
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
