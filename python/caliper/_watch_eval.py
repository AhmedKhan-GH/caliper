"""Read-only model evaluation service (``run.eval``) for ``caliper.watch``."""
from __future__ import annotations

from contextlib import ExitStack
from copy import deepcopy
import itertools
import struct
import sys
import threading
from typing import Any

from . import _interpret_protocol as protocol
from ._codes_gen import (
    INTERPRET_BAD_REQUEST,
    INTERPRET_BUSY,
    INTERPRET_CLOSED,
    INTERPRET_RESULT_LIMIT,
)
from ._controls_spec import NAME_MAX, TEXT_MAX

__all__ = ["WatchEvalService", "Refused", "EVAL_MODULES_MAX", "EVAL_WAITERS_MAX"]

EVAL_MODULES_MAX = 60
EVAL_WAITERS_MAX = 256
EVAL_RESULT_FORMAT_VERSION = 1


class Refused(ValueError):
    """A refused model evaluation request carrying a canonical wire code."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _refresh_native_capability(controls) -> None:
    from . import _controls
    if controls is not _controls.CONTROLS:
        return
    native = sys.modules.get("caliper._net_native")
    if native is not None:
        native.refresh_interpretation()


def _bytes_to_tensor(shape: list[int], raw: bytes):
    import torch
    if sys.byteorder == "little":
        return torch.frombuffer(bytearray(raw), dtype=torch.float32).clone().reshape(tuple(shape))
    numel = len(raw) // 4
    return torch.tensor(struct.unpack(f"<{numel}f", raw), dtype=torch.float32).reshape(tuple(shape))


def _model_device_dtype(model):
    import torch
    device = None
    dtype = None
    for tensor in itertools.chain(model.parameters(), model.buffers()):
        if device is None:
            device = tensor.device
        if dtype is None and tensor.is_floating_point():
            dtype = tensor.dtype
        if device is not None and dtype is not None:
            break
    return (device or torch.device("cpu")), (dtype or torch.float32)


def _first_float_tensor(obj):
    import torch
    if isinstance(obj, torch.Tensor):
        return obj if obj.is_floating_point() else None
    if hasattr(obj, "logits"):
        logits = obj.logits
        if isinstance(logits, torch.Tensor) and logits.is_floating_point():
            return logits
    if isinstance(obj, dict):
        if "logits" in obj:
            found = _first_float_tensor(obj["logits"])
            if found is not None:
                return found
        for value in obj.values():
            found = _first_float_tensor(value)
            if found is not None:
                return found
        return None
    if isinstance(obj, (tuple, list)):
        for item in obj:
            found = _first_float_tensor(item)
            if found is not None:
                return found
    return None


def _compute_probs_and_prediction(out_f32):
    import torch
    if out_f32.ndim >= 1 and out_f32.shape[-1] > 1:
        is_prob = bool((out_f32 >= 0).all() and (out_f32.sum(dim=-1) - 1.0).abs().max() < 1e-3)
        probs = (out_f32.clamp(0.0, 1.0) if is_prob else torch.softmax(out_f32, dim=-1)).contiguous()
        if not bool(torch.isfinite(probs).all()):
            return probs, None
        if probs.ndim == 1:
            return probs, int(probs.argmax().item())
        if probs.ndim == 2 and probs.shape[0] >= 1:
            return probs, int(probs[0].argmax().item())
        return probs, None
    if out_f32.numel() == 1 or (out_f32.ndim >= 1 and out_f32.shape[-1] == 1):
        probs = torch.sigmoid(out_f32).contiguous()
        if not bool(torch.isfinite(probs).all()):
            return probs, None
        pred = int(probs.reshape(-1)[0].item() >= 0.5) if probs.ndim <= 2 else None
        return probs, pred
    return None, None


def _format_input_for_show(x_f32) -> tuple[Any, dict]:
    if x_f32.ndim == 4:
        if x_f32.shape[1] == 1:
            if x_f32.shape[0] > 1:
                return x_f32[:, 0], {"dims": ("sample", "height", "width"), "data_view": {"tile": "sample"}}
            return x_f32[0, 0], {}
        return x_f32[0], {"dims": ("channel", "height", "width"), "data_view": {"tile": "channel"}}
    if x_f32.ndim == 3:
        if x_f32.shape[0] == 1:
            return x_f32[0], {}
        return x_f32, {"dims": ("channel", "height", "width"), "data_view": {"tile": "channel"}}
    return x_f32, {}


def _classification_snapshot(x_f32, probs_f32, step):
    """One source atomically pairs each input with its class scores and model step."""
    import torch

    if probs_f32 is None or probs_f32.ndim != 2 or x_f32.ndim < 2:
        return None
    if x_f32.shape[0] != probs_f32.shape[0]:
        return None
    rows = x_f32.shape[0]
    steps = x_f32.new_full((rows, 1), step if step is not None else -1)
    return torch.cat((steps, x_f32.reshape(rows, -1), probs_f32.to(x_f32.device)), dim=1)


def _result_snapshot(x_f32, probs_f32, activations: list[tuple[str, Any]], step, request_id):
    """Pack one request, its input and scores, and every activation into one versioned record."""
    import torch

    parts = [torch.tensor([
        EVAL_RESULT_FORMAT_VERSION,
        request_id,
        step if step is not None else -1,
    ], dtype=torch.float64, device="cpu")]
    for name, tensor in [("input", x_f32), ("probabilities", probs_f32), *activations]:
        encoded = name.encode("utf-8")
        shape = [int(dim) for dim in tensor.shape]
        metadata = [len(encoded), *encoded, tensor.ndim, *shape, tensor.numel()]
        parts.append(torch.tensor(metadata, dtype=torch.float64, device="cpu"))
        parts.append(tensor.detach().to(device="cpu").to(dtype=torch.float64).contiguous().reshape(-1))
    return torch.cat(parts)


def _result_rows(record):
    """Lay one result record out in rows that a data view serves whole, or None when it cannot.

    A data view keeps each dimension up to ``LIMIT_MAX_EXTENT`` values without pooling
    (caliper._dataview), so the record fills rows of that width. Zeros pad the last row, and a zero
    name length ends the record for its readers. The served values are float32, which holds every
    integer field exactly below 2**24.
    """
    import torch
    from ._dataview import LIMIT_MAX_EXTENT

    count = int(record.numel())
    columns = min(count, LIMIT_MAX_EXTENT)
    rows = -(-count // columns)
    if rows > LIMIT_MAX_EXTENT:
        return None
    out = torch.zeros(rows * columns, dtype=record.dtype, device=record.device)
    out[:count] = record
    return out.reshape(rows, columns)


def _format_act_for_show(act_f32) -> tuple[Any, dict]:
    if act_f32.ndim == 4:
        if act_f32.shape[1] == 1:
            return act_f32[0, 0], {}
        return act_f32[0], {"dims": ("channel", "height", "width"), "data_view": {"tile": "channel"}}
    if act_f32.ndim == 3:
        return act_f32[0], {}
    return act_f32, {}


def _filter_modules(picked_modules) -> list[tuple[str, Any, str]]:
    from . import _publish
    selected: list[tuple[str, Any, str]] = []
    seen: set[str] = set()
    for label, mod in picked_modules:
        if len(selected) >= EVAL_MODULES_MAX:
            break
        if not isinstance(label, str) or not label or label in seen:
            continue
        act_name = f"eval.{label}.act"
        if "##" in act_name or len(act_name.encode("utf-8")) > NAME_MAX:
            continue
        if _publish._NAME.fullmatch(act_name) is None:
            continue
        seen.add(label)
        selected.append((label, mod, act_name))
    return selected


class WatchEvalService:
    """Coalesced, state-isolated read-only evaluation on a watched PyTorch model."""

    def __init__(self, pkg, model, picked_modules):
        self._pkg = pkg
        self._model = model
        self._modules = _filter_modules(picked_modules)
        self._lock = threading.Lock()
        self._closed = False
        self._latest_params = None
        self._latest_section = None
        self._waiters: list = []
        self._republish_views: set[str] = set()
        self._last_views: list[tuple[str, Any, dict]] = []
        self._last_view_names: tuple[str, ...] = ()
        self._seen_subs: set = set()
        self._has_pending = False
        self.controls = None

    @property
    def pending(self) -> bool:
        return self._has_pending

    def attach(self, controls=None) -> "WatchEvalService":
        if controls is None:
            from . import _controls
            controls = _controls.CONTROLS
        with controls.interpretation_registration_lock:
            with controls.lock:
                old = controls.eval_service
            if old is not None and old is not self:
                old.close()
            with self._lock:
                if self._closed:
                    raise Refused(INTERPRET_CLOSED, "The model evaluation service is closed.")
                self.controls = controls
            with controls.lock:
                controls.eval_service = self
                controls._update_busy()
                if self.pending:
                    controls.cond.notify_all()
            _refresh_native_capability(controls)
        return self

    def detach(self) -> None:
        controls = self.controls
        if controls is None:
            self.close()
            return
        with controls.interpretation_registration_lock:
            self.close()
            with controls.lock:
                if controls.eval_service is self:
                    controls.eval_service = None
                    controls._update_busy()
            _refresh_native_capability(controls)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._latest_params = None
            self._latest_section = None
            waiters, self._waiters = self._waiters, []
            self._republish_views.clear()
            self._last_views.clear()
            self._last_view_names = ()
            self._seen_subs.clear()
            self._has_pending = False
        error = {"code": INTERPRET_CLOSED, "message": "The model evaluation service closed."}
        for reply in waiters:
            try:
                reply("error", None, error)
            except Exception:
                pass

    def submit(self, metadata, reply, *, acknowledge=None, section=None):
        """Accept one ``run.eval`` request, coalescing to the newest input payload."""
        if not protocol.request(metadata, section=section) or metadata["method"] != protocol.EVAL_METHOD:
            raise Refused(INTERPRET_BAD_REQUEST, "Invalid model evaluation request.")
        params = deepcopy(metadata["params"])
        owned_section = None
        if section is not None:
            from . import _wire_frame
            owned_section = _wire_frame.Section(
                section.name,
                section.dtype,
                tuple(section.shape),
                bytes(section.data),
                section.encoding,
            )
        with self._lock:
            if self._closed:
                raise Refused(INTERPRET_CLOSED, "The model evaluation service is closed.")
            if len(self._waiters) >= EVAL_WAITERS_MAX:
                raise Refused(
                    INTERPRET_BUSY,
                    f"At most {EVAL_WAITERS_MAX} model evaluation requests can wait for a step.",
                )
            if acknowledge is not None:
                acknowledge()
            self._latest_params = params
            self._latest_section = owned_section
            self._waiters.append(reply)
            self._has_pending = True
        return "queued", None

    def on_subscriptions_changed(self, ring) -> None:
        """Schedule an immediate snapshot republish when a viewer subscribes to ``eval.*``."""
        with self._lock:
            if self._closed or not self._last_view_names:
                return
            names = self._last_view_names
        current = ring.snapshot_subscriptions(names)
        rid = id(ring)
        notify = False
        with self._lock:
            if self._closed or self._last_view_names != names:
                return
            prev_for_ring = {entry for entry in self._seen_subs if entry[0] == rid}
            added = current - prev_for_ring
            self._seen_subs.difference_update(prev_for_ring)
            self._seen_subs.update(current)
            if added:
                self._republish_views.update(entry[1] for entry in added)
                self._has_pending = True
                notify = True
        if notify and self.controls is not None:
            ctl = self.controls
            with ctl.lock:
                ctl._update_busy()
                ctl.cond.notify_all()

    def _show_views(self, items: list[tuple[str, Any, dict]]) -> None:
        if not items:
            return
        pkg = self._pkg
        routes = pkg._routes
        if not routes:
            return
        with ExitStack() as stack:
            for route in routes:
                imm = getattr(route.ring, "immediate_publish", None)
                if imm is not None:
                    stack.enter_context(imm())
            for name, tensor, kwargs in items:
                if kwargs:
                    try:
                        pkg.show(tensor, name, rate=0, **kwargs)
                    except Exception:
                        pkg.show(tensor, name, rate=0)
                else:
                    pkg.show(tensor, name, rate=0)

    def step(self, step_num=None) -> int:
        """Execute at most one coalesced evaluation on the run thread."""
        with self._lock:
            if self._closed:
                return 0
            params = self._latest_params
            section = self._latest_section
            waiters = self._waiters
            republish = set(self._republish_views) if params is None else set()
            if params is None and not republish:
                self._has_pending = False
                return 0
            self._latest_params = None
            self._latest_section = None
            self._waiters = []
            self._republish_views.clear()
            self._has_pending = False
            cached_views = list(self._last_views) if params is None else None

        if params is None:
            selected = [item for item in cached_views if item[0] in republish]
            self._show_views(selected)
            return 0

        try:
            result = self._evaluate(params, step_num, section=section)
            if not protocol.bounded(result):
                raise Refused(
                    INTERPRET_RESULT_LIMIT,
                    "The model evaluation result exceeds the structured metadata limits.",
                )
            status, payload, err = "ok", result, None
        except BaseException as exc:
            if not isinstance(exc, Exception):
                raise
            code = getattr(exc, "code", INTERPRET_BAD_REQUEST)
            if not protocol.text(code, NAME_MAX, False):
                code = INTERPRET_BAD_REQUEST
            message = (
                str(exc)
                .replace("\0", "")
                .encode("utf-8", errors="replace")[:TEXT_MAX]
                .decode("utf-8", errors="ignore")
            )
            status, payload, err = "error", None, {"code": code, "message": message}

        for reply in waiters:
            try:
                reply(status, payload, err)
            except Exception:
                pass
        return 1

    def _evaluate(self, params: dict, step_num, section=None) -> dict:
        import torch
        from . import _ablate, _controls, _programs, _publish
        from ._intervention_protocol import internal_forward

        decoded = protocol.decode_eval_payload(params, section=section)
        if decoded is None:
            raise Refused(INTERPRET_BAD_REQUEST, "Invalid model evaluation input.")
        shape, raw = decoded
        x_cpu = _bytes_to_tensor(shape, raw)

        model = self._model
        device, dtype = _model_device_dtype(model)
        x = x_cpu.to(device=device, dtype=dtype)

        training_modes = [(m, m.training) for m in model.modules()]
        cpu_rng = torch.random.get_rng_state()
        cuda_rng = None
        if (
            torch.cuda.is_available()
            and any(t.device.type == "cuda" for t in itertools.chain(model.parameters(), model.buffers()))
        ):
            cuda_rng = torch.cuda.get_rng_state_all()
        mps_rng = None
        if device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "get_rng_state"):
            try:
                mps_rng = torch.mps.get_rng_state()
            except Exception:
                mps_rng = None

        had_shapes = model in _ablate._shapes
        saved_shapes = dict(_ablate._shapes[model]) if had_shapes else None
        captured: dict[str, Any] = {}
        temp_handles = []

        def _make_hook(label: str):
            def _hook(_mod, _inp, out):
                tensor = _first_float_tensor(out)
                if tensor is not None and tensor.numel():
                    captured[label] = tensor.detach()
            return _hook

        try:
            model.eval()
            for label, mod, _ in self._modules:
                temp_handles.append(mod.register_forward_hook(_make_hook(label)))
            with _ablate.suspend(model), internal_forward(), torch.no_grad():
                raw_out = model(x)
        finally:
            for handle in temp_handles:
                handle.remove()
            if had_shapes:
                store = _ablate._shapes.get(model)
                if store is not None:
                    store.clear()
                    store.update(saved_shapes)
            else:
                _ablate._shapes.pop(model, None)
            for mod, was_train in training_modes:
                if mod.training != was_train:
                    mod.training = was_train
            torch.random.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)
            if mps_rng is not None:
                try:
                    torch.mps.set_rng_state(mps_rng)
                except Exception:
                    pass

        out = _first_float_tensor(raw_out)
        if out is None or out.numel() == 0:
            raise Refused(
                INTERPRET_BAD_REQUEST,
                "The model forward pass did not produce a non-empty floating-point tensor.",
            )

        x_f32 = x.detach().float().contiguous()
        out_f32 = out.detach().float().contiguous()
        probs_f32, prediction = _compute_probs_and_prediction(out_f32)
        step_val = (
            int(step_num)
            if (isinstance(step_num, int) and not isinstance(step_num, bool)
                and step_num >= 0
                and (self.controls is None or self.controls.state != _controls.RUN_NONE))
            else None
        )

        show_items: list[tuple[str, Any, dict]] = []
        pub_tensors: dict[str, Any] = {}
        sources: list[str] = []

        in_tensor, in_kw = _format_input_for_show(x_f32)
        show_items.append(("eval.input", in_tensor, in_kw))
        pub_tensors["eval.input"] = x_f32
        sources.append("eval.input")

        show_items.append(("eval.output", out_f32, {}))
        pub_tensors["eval.output"] = out_f32
        sources.append("eval.output")

        if probs_f32 is not None:
            show_items.append(("eval.probs", probs_f32, {}))
            pub_tensors["eval.probs"] = probs_f32
            sources.append("eval.probs")

        classification = _classification_snapshot(x_f32, probs_f32, step_val)
        if classification is not None:
            # Match the display budget to the snapshot to preserve each input value and score.
            show_items.append(("eval.classification", classification,
                               {"data_view": {"budget": {"max_extent": max(classification.shape)}}}))
            pub_tensors["eval.classification"] = classification
            sources.append("eval.classification")

        for label, _mod, act_name in self._modules:
            act = captured.get(label)
            if act is None:
                continue
            act_f32 = act.detach().float().contiguous()
            act_tensor, act_kw = _format_act_for_show(act_f32)
            show_items.append((act_name, act_tensor, act_kw))
            pub_tensors[act_name] = act_f32
            sources.append(act_name)

        if x_f32.ndim >= 2 and x_f32.shape[0] == 1:
            single_items = []
            for name, tensor, kwargs in show_items:
                single_name = name.replace("eval.", "eval.single.", 1)
                if (len(single_name.encode("utf-8")) <= NAME_MAX
                        and _publish._NAME.fullmatch(single_name) is not None):
                    single_items.append((single_name, tensor, kwargs))
                    pub_tensors[single_name] = pub_tensors[name]
            show_items.extend(single_items)
            if probs_f32 is not None:
                activations = [
                    (label, pub_tensors[act_name])
                    for label, _mod, act_name in self._modules
                    if act_name in pub_tensors
                ]
                bundle = _result_rows(_result_snapshot(
                    x_f32, probs_f32, activations, step_val, params.get("request_tag", 0)
                ))
                if bundle is not None:
                    # Match the display budget to the rows so that no value is pooled.
                    options = {"data_view": {"budget": {"max_extent": max(bundle.shape)}}}
                    show_items.append(("eval.single.result", bundle, options))
                    pub_tensors["eval.single.result"] = bundle

        attached_model = _programs._STATE.get("model")
        safe_pub = {
            name: tensor
            for name, tensor in pub_tensors.items()
            if (not _publish._model_name(model, name))
            and (attached_model is None or not _publish._model_name(attached_model, name))
        }
        if safe_pub:
            _publish._publish_many(safe_pub)

        view_names = tuple(name for name, _, _ in show_items)
        current_subs = set()
        for route in self._pkg._routes:
            ring = getattr(route, "ring", None)
            if ring is not None and hasattr(ring, "immediate_publish"):
                current_subs.update(ring.snapshot_subscriptions(view_names))
        with self._lock:
            if not self._closed:
                self._last_views = list(show_items)
                self._last_view_names = view_names
                self._seen_subs = current_subs

        self._show_views(show_items)

        return {
            "step": step_val,
            "request_id": params.get("request_tag", 0),
            "input_shape": [int(d) for d in x_f32.shape],
            "output_shape": [int(d) for d in out_f32.shape],
            "prediction": prediction,
            "sources": sources,
        }
