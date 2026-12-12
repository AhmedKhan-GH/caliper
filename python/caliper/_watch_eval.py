"""Read-only model evaluation service (``run.eval``) for ``caliper.watch``."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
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
    INTERPRET_REFUSED,
    INTERPRET_RESULT_LIMIT,
)
from ._controls_spec import NAME_MAX, TEXT_MAX
from ._wire_frame import MAX_VIEWS

__all__ = ["WatchEvalService", "Refused", "EVAL_MODULES_MAX", "EVAL_WAITERS_MAX", "EVAL_KEYS_MAX"]

EVAL_MODULES_MAX = 60
EVAL_WAITERS_MAX = 256
# The most keys, the key without a name included, that wait at one time: the requests that RunControls keeps
# in flight with their replies (limit live_interpretations_max), so that the app and the run agree.
EVAL_KEYS_MAX = 64
REPLY_VIEW = protocol.EVAL_REPLY_VIEW
_OWNED_REPLY_PREFIXES = (f"{protocol.EVAL_OWNED_VIEW}.", f"{protocol.EVAL_OWNED_SINGLE_VIEW}.")
FLOAT32_MIN_NORMAL = 1.17549435e-38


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
        is_prob = _is_probability(out_f32)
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


def _is_probability(out_f32) -> bool:
    """The probability test of ``_compute_probs_and_prediction``: non-negative rows that sum to 1."""
    return bool((out_f32 >= 0).all() and (out_f32.sum(dim=-1) - 1.0).abs().max() < 1e-3)


def _log_probabilities(out_f32):
    """Log-probabilities of a ``[rows, classes]`` output: ``log_softmax`` of scores, or the log of
    probabilities floored at the smallest normal float32."""
    import torch
    if out_f32.shape[-1] > 1 and _is_probability(out_f32):
        return torch.log(out_f32.clamp_min(FLOAT32_MIN_NORMAL))
    return torch.log_softmax(out_f32, dim=-1)


def _display_budget(tensor) -> dict:
    """A display budget that keeps every value of a snapshot whose longest axis is its row count."""
    return {"data_view": {"budget": {"max_extent": max(tensor.shape)}}}


def _reply_budget() -> dict:
    """The display budget of ``eval.reply``: every row up to the wire's largest heatmap extent.

    A viewer's subscription keeps the default data view of the first offer it sees, so a budget
    sized to one reply would pool the rows of a later, longer reply. One budget for every reply
    keeps each reply whole: ``EVAL_REPLY_ROWS_MAX`` of the request checks equals ``LIMIT_MAX_EXTENT``.
    """
    from ._wire_frame import LIMIT_MAX_EXTENT
    return {"data_view": {"budget": {"max_extent": LIMIT_MAX_EXTENT}}}


@contextmanager
def _isolated(model, device):
    """Run a read-only forward pass of ``model``: evaluation mode, no gradients, interventions and
    ablation shapes suspended, and every training flag and device RNG state put back afterwards."""
    import torch
    from . import _ablate
    from ._intervention_protocol import internal_forward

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
    try:
        model.eval()
        with _ablate.suspend(model), internal_forward(), torch.no_grad():
            yield
    finally:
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


def _error_of(exc) -> dict:
    """The error of a refused or failed evaluation: its wire code (``interpret.bad_request`` when it has none)
    and its message, bounded as a CONTROL_REPLY carries them."""
    code = getattr(exc, "code", INTERPRET_BAD_REQUEST)
    if not protocol.text(code, NAME_MAX, False):
        code = INTERPRET_BAD_REQUEST
    message = (
        str(exc)
        .replace("\0", "")
        .encode("utf-8", errors="replace")[:TEXT_MAX]
        .decode("utf-8", errors="ignore")
    )
    return {"code": code, "message": message}


class _Waiting:
    """The newest request of one key and every caller that waits for its reply."""

    __slots__ = ("params", "section", "waiters", "on_wire")

    def __init__(self, params, section, waiters, on_wire=False):
        self.params = params
        self.section = section
        self.waiters = waiters
        self.on_wire = on_wire


class WatchEvalService:
    """Coalesced, state-isolated read-only evaluation on a watched PyTorch model.

    Each key of a request is one requester; a request without a key has the key ``""``. A newer request
    replaces the waiting request of its own key only, and every caller of that key receives the reply of
    the newest. A checkpoint serves every waiting key, one evaluation each, in the order in which the keys
    began to wait, so that all of them answer the same model state and step.
    """

    def __init__(self, pkg, model, picked_modules):
        self._pkg = pkg
        self._model = model
        self._modules = _filter_modules(picked_modules)
        self._lock = threading.Lock()
        self._closed = False
        self._waiting: dict[tuple[bool, str], _Waiting] = {}  # by namespace and key, in arrival order
        self._waiter_count = 0
        self._republish_views: set[str] = set()
        self._last_views: list[tuple[str, Any, dict]] = []
        self._last_views_step: int | None = None
        self._last_replies: dict[str, tuple[str, Any, dict]] = {}   # by reply view
        self._last_reply_steps: dict[str, int | None] = {}          # by reply view
        self._awaiting_delivery: dict[str, tuple[Any, dict, list]] = {}
        self._owned_publications: dict[str, int] = {}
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
            waiters = [reply for waiting in self._waiting.values() for reply in waiting.waiters]
            waiters.extend(reply for _, _, callbacks in self._awaiting_delivery.values() for reply in callbacks)
            self._waiting = {}
            self._awaiting_delivery.clear()
            self._waiter_count = 0
            self._republish_views.clear()
            self._last_views.clear()
            self._last_views_step = None
            self._last_replies.clear()
            self._last_reply_steps.clear()
            if self._owned_publications:
                from . import _publish

                _publish._remove_versions(self._owned_publications)
                self._owned_publications.clear()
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
        """Accept one ``run.eval`` request, coalescing to the newest input payload of its key."""
        if not protocol.request(metadata, section=section) or metadata["method"] != protocol.EVAL_METHOD:
            raise Refused(INTERPRET_BAD_REQUEST, "Invalid model evaluation request.")
        params = deepcopy(metadata["params"])
        key = params.get("key", "")
        scoped = "eval_id" in params
        lane = (scoped, key)
        superseded = ()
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
            waiting_on_delivery = sum(len(callbacks) for _, _, callbacks in self._awaiting_delivery.values())
            if self._waiter_count + waiting_on_delivery >= EVAL_WAITERS_MAX:
                raise Refused(
                    INTERPRET_BUSY,
                    f"At most {EVAL_WAITERS_MAX} model evaluation requests can wait for a step.",
                )
            if lane not in self._waiting and len(self._waiting) >= EVAL_KEYS_MAX:
                raise Refused(
                    INTERPRET_BUSY,
                    f"At most {EVAL_KEYS_MAX} keys of model evaluation can wait for a step "
                    "(live_interpretations_max).",
                )
            if key and (scoped or lane not in self._waiting):
                views = protocol.requested_reply_views(params)
                coming = [name for other, request in self._waiting.items() if other != lane
                          for name in protocol.requested_reply_views(request.params)]
                for view in views:
                    self._check_view_name(view)
                self._check_view_room(views[0], coming + list(views[1:]))
            if acknowledge is not None:
                acknowledge()
            previous = self._awaiting_delivery.pop(f"{protocol.EVAL_OWNED_SINGLE_VIEW}.{key}", None) if scoped else None
            if previous is not None:
                superseded = previous[2]
            waiting = self._waiting.get(lane)
            if waiting is None:
                self._waiting[lane] = _Waiting(params, owned_section, [reply], acknowledge is not None)
            elif scoped:
                superseded = [*superseded, *waiting.waiters]
                self._waiter_count -= len(waiting.waiters)
                self._waiting[lane] = _Waiting(params, owned_section, [reply], acknowledge is not None)
            else:
                waiting.params, waiting.section = params, owned_section
                waiting.waiters.append(reply)
            self._waiter_count += 1
            self._has_pending = True

        for finish in superseded:
            try:
                finish("error", None, {"code": INTERPRET_REFUSED, "message": "A newer evaluation replaced this request."})
            except Exception:
                pass
        return "queued", None

    def _wire_rings(self):
        """The rings of the wire routes with their views (``caliper._net_ring.NetRing``), which a session
        advertises at most ``MAX_VIEWS`` of. A session or window route keeps a snapshot ring without them."""
        for route in self._pkg._routes:
            ring = getattr(route, "ring", None)
            views = getattr(ring, "views", None)
            if views is not None and hasattr(ring, "lock") and hasattr(ring, "immediate_publish"):
                yield ring, views

    def _check_view_name(self, view: str) -> None:
        """Refuse a key whose reply view is already another view of the run: the activation of a module of the
        model, or a view that something else shows under that name (under ``_lock``). A reply view that an
        evaluation service showed carries the mark ``eval_reply`` on the ring, which outlives this service, so
        that a key keeps its view across watches until the ring forgets the view. This service's own replies
        count before the mark is set, as their views appear while they are shown."""
        owner = next((f"the activation of the module {label}" for label, _mod, act_name in self._modules
                      if act_name == view), None)
        if owner is None and view not in self._last_replies:
            for ring, views in self._wire_rings():
                with ring.lock:
                    shown = views.get(view)
                    if shown is not None and not getattr(shown, "eval_reply", False):
                        owner = "a view that the run shows"
                        break
        if owner is not None:
            raise Refused(
                INTERPRET_REFUSED,
                f"The reply view {view} of this key is already {owner}. Choose another key.",
            )

    def _check_view_room(self, view: str, coming=()) -> None:
        """Refuse a key whose reply view would pass the views of a session (``wire_max_views``). The view of a
        key stays for the run, and a session advertises at most ``MAX_VIEWS`` views, so a later view would never
        reach a viewer. The views in ``coming``, which other keys add first, count too."""
        new = set(coming) | {view}
        for ring, views in self._wire_rings():
            with ring.lock:
                count = len(views) + len(new - set(views))
            if count > MAX_VIEWS:
                raise Refused(
                    INTERPRET_REFUSED,
                    f"The reply view {view} would pass the {MAX_VIEWS} views of a session (wire_max_views). "
                    "A key names a requester, such as a panel, and its view stays for the run: reuse the keys "
                    "of the instrument.",
                )

    def _cached_view_entry(self, name: str) -> tuple[tuple[str, Any, dict], int | None] | None:
        """Return ``((name, tensor, kwargs), step_val)`` for ``name`` (under ``_lock``)."""
        item = self._last_replies.get(name)
        if item is not None:
            return item, self._last_reply_steps.get(name)
        for view_item in self._last_views:
            if view_item[0] == name:
                return view_item, self._last_views_step
        return None

    def _finish_delivery(self, name, tensor, error=None) -> None:
        """Settle a paired reply when its subscribed route stages it or reports a refusal."""
        with self._lock:
            delivery = self._awaiting_delivery.get(name)
            if delivery is None or delivery[0] is not tensor:
                return
            _, result, waiters = self._awaiting_delivery.pop(name)
        for reply in waiters:
            try:
                if error is None:
                    reply("ok", result, None)
                else:
                    reply("error", None, _error_of(error))
            except Exception:
                pass

    def _build_show_plan(self, name: str, tensor, kwargs: dict):
        """Build ``(plan, args)`` for ``caliper.show(tensor, name, rate=0, **kwargs)`` under ``pkg.LOCK``."""
        pkg = self._pkg
        if kwargs:
            try:
                cm = pkg._cmap(kwargs.get("cmap", "viridis"))
                vmin = kwargs.get("vmin", None)
                vmax = kwargs.get("vmax", None)
                if vmin is not None or vmax is not None:
                    pkg.check_range(vmin, vmax)
                raw = bool(kwargs.get("_raw", False))
                dims = kwargs.get("dims", None)
                data_view = kwargs.get("data_view", None)
                if dims is not None or data_view is not None:
                    args = (tensor, cm, vmin, vmax, (raw, name, dims, data_view))
                    plan = pkg._dv_show_plan(*args)
                else:
                    args = (tensor, cm, vmin, vmax, raw)
                    plan = pkg.plan_show(*args)
                return plan, args
            except Exception:
                pass
        cm = pkg._cmap("viridis")
        args = (tensor, cm, None, None, False)
        return pkg.plan_show(*args), args

    def on_subscriptions_changed(self, ring) -> None:
        """Schedule an immediate snapshot republish when a viewer subscribes to ``eval.*``."""
        with self._lock:
            if self._closed or not self._last_view_names:
                return
            names = self._last_view_names
        current = ring.snapshot_subscriptions(names)
        rid = id(ring)
        added_groups: dict[str, list] = {}
        with self._lock:
            if self._closed or self._last_view_names != names:
                return
            prev_for_ring = {entry for entry in self._seen_subs if entry[0] == rid}
            added = current - prev_for_ring
            self._seen_subs.difference_update(prev_for_ring)
            self._seen_subs.update(current)
            if not added:
                return
            for _, view_name, group, _ in added:
                groups = added_groups.setdefault(view_name, [])
                if group not in groups:
                    groups.append(group)

        remaining: list[str] = []
        republish_cpu = getattr(ring, "republish_cpu_groups", None)
        for view_name, groups in added_groups.items():
            if republish_cpu is None or not view_name.startswith(_OWNED_REPLY_PREFIXES):
                remaining.append(view_name)
                continue
            with self._pkg.LOCK:
                with self._lock:
                    if self._closed:
                        return
                    cached = self._cached_view_entry(view_name)
                if cached is None:
                    continue
                (_name, tensor, kwargs), cached_step = cached
                if getattr(getattr(tensor, "device", None), "type", None) != "cpu":
                    remaining.append(view_name)
                    continue
                try:
                    plan, args = self._build_show_plan(view_name, tensor, kwargs)
                    staged = plan is not None and republish_cpu(
                        view_name, plan, args, groups, step=cached_step
                    )
                except Exception:
                    staged = False
            if staged:
                self._finish_delivery(view_name, tensor)
            else:
                    remaining.append(view_name)

        if not remaining:
            return
        notify = False
        with self._lock:
            if not self._closed:
                self._republish_views.update(remaining)
                self._has_pending = True
                notify = True
        if notify and self.controls is not None:
            ctl = self.controls
            with ctl.lock:
                ctl._update_busy()
                ctl.cond.notify_all()

    def _show_views(self, items: list[tuple[str, Any, dict]]) -> dict:
        """Show ``items`` as one immediate batch; returns the error of each view that could not be shown."""
        failed: dict = {}
        if not items:
            return failed
        pkg = self._pkg
        routes = pkg._routes
        if not routes:
            return failed
        with ExitStack() as stack:
            for route in routes:
                imm = getattr(route.ring, "immediate_publish", None)
                if imm is not None:
                    stack.enter_context(imm())
            for name, tensor, kwargs in items:
                try:
                    subscribed = name.startswith(_OWNED_REPLY_PREFIXES) and any(
                        route.ring.snapshot_subscriptions((name,)) for route in routes
                        if hasattr(route.ring, "snapshot_subscriptions")
                    )
                    if kwargs:
                        try:
                            taken = pkg.show(tensor, name, rate=0, **kwargs)
                        except Exception:
                            taken = pkg.show(tensor, name, rate=0)
                    else:
                        taken = pkg.show(tensor, name, rate=0)
                    if subscribed and not taken:
                        failed[name] = Refused(INTERPRET_BUSY, "The subscribed evaluation reply could not be staged.")
                    if subscribed:
                        self._finish_delivery(name, tensor, failed.get(name))
                except Exception as exc:
                    failed.setdefault(name, exc)
                    self._finish_delivery(name, tensor, exc)
        return failed

    def step(self, step_num=None) -> int:
        """Execute the waiting evaluations on the run thread, one for each key, and return their number."""
        from . import _programs

        with self._lock:
            if self._closed:
                return 0
            waiting = list(self._waiting.values())
            republish = set(self._republish_views)
            if not waiting and not republish:
                self._has_pending = False
                return 0
            self._waiting = {}
            self._waiter_count = 0
            self._republish_views.clear()
            self._has_pending = False
            cached_views = self._cached_views()

        publications = []
        outcomes = []
        paired_deliveries = []
        coming: list[str] = []
        owned = {name: tensor for name, tensor, _ in cached_views if name.startswith(_OWNED_REPLY_PREFIXES)}
        for item in waiting:
            publication = None
            try:
                # Views that came while the key waited can take the room of its reply view.
                views = protocol.requested_reply_views(item.params)
                if views:
                    self._check_view_room(views[0], coming + list(views[1:]))
                    coming.extend(views)
                result, publication = self._evaluate(item.params, step_num, section=item.section)
                if not protocol.bounded(result):
                    raise Refused(
                        INTERPRET_RESULT_LIMIT,
                        "The model evaluation result exceeds the structured metadata limits.",
                    )
                if "eval_id" in item.params:
                    proposed = owned | publication[1]
                    unique = {id(tensor): tensor for tensor in proposed.values()}
                    used = sum(tensor.numel() * tensor.element_size() for tensor in unique.values())
                    if used > _programs.PUBLISHED_BYTES_MAX:
                        raise Refused(INTERPRET_RESULT_LIMIT, "The retained evaluation replies exceed the publication budget.")
                    owned = proposed
                publications.append(publication)
                status, payload, err = "ok", result, None
                if item.on_wire and "occlude" in (item.params.get("expand") or {}) and result.get("eval_id"):
                    view = result["sources"][-1]
                    if view.startswith(f"{protocol.EVAL_OWNED_SINGLE_VIEW}.") and any(self._wire_rings()):
                        paired_deliveries.append((view, publication[1][view], result, item.waiters, publication))
                        item.waiters = []
            except BaseException as exc:
                if not isinstance(exc, Exception):
                    raise
                status, payload, err = "error", None, _error_of(exc)
            outcomes.append([item.waiters, status, payload, err, publication])

        # One publication after every forward pass: the views of these evaluations, and the cached snapshot
        # of each view that a viewer subscribed to while these requests waited and that no evaluation showed.
        # A publication that fails is the error reply of its own request, as when each request published alone,
        # and a failure of the publication step itself is the error reply of every request that has none.
        superseded = []
        with self._lock:
            for view, tensor, result, waiters, _ in paired_deliveries:
                previous = self._awaiting_delivery.get(view)
                if previous is not None:
                    superseded.extend(previous[2])
                self._awaiting_delivery[view] = tensor, result, waiters
        for reply in superseded:
            try:
                reply("error", None, {"code": INTERPRET_REFUSED, "message": "A newer evaluation replaced this request."})
            except Exception:
                pass
        try:
            failed = self._publish_and_show(publications, [item for item in cached_views if item[0] in republish])
        except Exception as exc:
            failed = {id(outcome[4]): exc for outcome in outcomes if outcome[1] == "ok"}
        for outcome in outcomes:
            exc = failed.get(id(outcome[4])) if outcome[4] is not None else None
            if exc is not None:
                outcome[1:4] = "error", None, _error_of(exc)
        for view, tensor, _, _, publication in paired_deliveries:
            exc = failed.get(id(publication))
            if exc is not None:
                self._finish_delivery(view, tensor, exc)

        for waiters, status, payload, err, _publication in outcomes:
            for reply in waiters:
                try:
                    reply(status, payload, err)
                except Exception:
                    pass
        return len(waiting)

    def _cached_views(self) -> list[tuple[str, Any, dict]]:
        """The last snapshot of each view, for a viewer that subscribes later (under ``_lock``)."""
        return list(self._last_views) + list(self._last_replies.values())

    def _step_value(self, step_num):
        from . import _controls
        return (
            int(step_num)
            if (isinstance(step_num, int) and not isinstance(step_num, bool)
                and step_num >= 0
                and (self.controls is None or self.controls.state != _controls.RUN_NONE))
            else None
        )

    def _publish_and_show(self, publications, cached=()) -> dict:
        """Publish the tensors of the evaluations of one checkpoint, remember their views for later
        subscribers, and show them as one immediate batch with each ``cached`` snapshot that no evaluation shows.

        ``publications`` holds one ``(show_items, pub_tensors, reply, step_val)`` for each evaluation. Returns the
        error of each publication that failed, by its ``id``; a publication whose tensors fail is not shown."""
        from . import _programs, _publish
        model = self._model
        attached_model = _programs._STATE.get("model")
        failed: dict = {}
        published = []
        for publication in publications:
            items, pub_tensors, _reply, _step_val = publication
            safe_pub = {
                name: tensor
                for name, tensor in pub_tensors.items()
                if (not _publish._model_name(model, name))
                and (attached_model is None or not _publish._model_name(attached_model, name))
            }
            try:
                if any(name.startswith(_OWNED_REPLY_PREFIXES) for name in safe_pub):
                    with self._lock:
                        if self._closed:
                            raise Refused(INTERPRET_CLOSED, "The model evaluation service closed.")
                        _publish._publish_many(safe_pub, versions=self._owned_publications)
                elif safe_pub:
                    _publish._publish_many(safe_pub)
            except Exception as exc:
                failed[id(publication)] = exc
                continue
            published.append(publication)
        publications = published
        show_items: list[tuple[str, Any, dict]] = [item for items, _, _, _ in publications for item in items]
        shown = {name for name, _, _ in show_items}
        cached = [item for item in cached if item[0] not in shown]

        if publications:
            view_names = tuple(name for name, _, _ in show_items)
            current_subs = set()
            for route in self._pkg._routes:
                ring = getattr(route, "ring", None)
                if ring is not None and hasattr(ring, "immediate_publish"):
                    current_subs.update(ring.snapshot_subscriptions(view_names))
            with self._lock:
                if not self._closed:
                    for items, _pub_tensors, reply, step_val in publications:
                        if reply:
                            for item in items:
                                self._last_replies[item[0]] = item
                                self._last_reply_steps[item[0]] = step_val
                        else:
                            self._last_views = list(items)
                            self._last_views_step = step_val
                    self._last_view_names = tuple(name for name, _, _ in self._cached_views())
                    kept = set(self._last_view_names) - set(view_names)
                    self._seen_subs = {entry for entry in self._seen_subs if entry[1] in kept} | current_subs

        not_shown = self._show_views(show_items + list(cached))
        self._mark_reply_views([name for items, _, reply, _ in publications if reply for name, _, _ in items
                                if name not in not_shown])
        for publication in publications:
            for name, _, _ in publication[0]:
                if name in not_shown:
                    failed.setdefault(id(publication), not_shown[name])
        return failed

    def _mark_reply_views(self, names) -> None:
        """Mark the reply views on each ring as views of run.eval, which a later key of that name may use."""
        for ring, views in self._wire_rings():
            with ring.lock:
                for name in names:
                    shown = views.get(name)
                    if shown is not None and hasattr(shown, "eval_reply"):
                        shown.eval_reply = True

    def _evaluate(self, params: dict, step_num, section=None) -> tuple[dict, tuple]:
        """Evaluate one request; returns its result and its publication ``(show_items, pub_tensors, reply)``,
        which the caller publishes after every evaluation of the checkpoint."""
        decoded = protocol.decode_eval_payload(params, section=section)
        options = protocol.eval_options(params) if decoded is not None else None
        if decoded is None or options is None:
            raise Refused(INTERPRET_BAD_REQUEST, "Invalid model evaluation input.")
        shape, raw = decoded
        x_cpu = _bytes_to_tensor(shape, raw)

        model = self._model
        device, dtype = _model_device_dtype(model)
        x = x_cpu.to(device=device, dtype=dtype)
        if options["reply"] == protocol.EVAL_REPLY_SCORES:
            return self._evaluate_scores(x, options, step_num)
        return self._evaluate_full(x, options, step_num)

    def _score_batch(self, x, options: dict, step_val):
        """Return the input and output shapes and rows of tag, step and log-probabilities."""
        import torch
        from . import _eval_expand

        with _isolated(self._model, x.device):
            batch = _eval_expand.expand(x, options["expand"])
            raw_out = self._model(batch)
            out = _first_float_tensor(raw_out)
            rows = int(batch.shape[0])
            if out is None or out.ndim != 2 or out.shape[0] != rows or out.shape[1] < 1:
                raise Refused(
                    INTERPRET_BAD_REQUEST,
                    "A scores reply needs a model output of shape [rows, classes].",
                )
            scores = _log_probabilities(out.detach().float())

        reply = torch.cat((
            scores.new_full((rows, 1), float(options["tag"])),
            scores.new_full((rows, 1), float(-1 if step_val is None else step_val)),
            scores,
        ), dim=1).contiguous()
        return batch.shape, out.shape, reply

    def _evaluate_scores(self, x, options: dict, step_num) -> tuple[dict, tuple]:
        """Publish a scores-only reply with no activation views."""
        import torch

        step_val = self._step_value(step_num)
        input_shape, output_shape, reply = self._score_batch(x, options, step_val)
        first = reply[0, 2:]
        prediction = int(first.argmax().item()) if bool(torch.isfinite(first).all()) else None
        view = protocol.reply_view(options["key"])
        result = {
            "step": step_val,
            "input_shape": list(input_shape),
            "output_shape": list(output_shape),
            "prediction": prediction,
            "sources": [view],
            "tag": options["tag"],
        }
        if "eval_id" in options:
            return self._owned_result(result, options, [("reply", reply)])
        return result, ([(view, reply, _reply_budget())], {view: reply}, True, step_val)

    def _owned_result(self, result, options, tensors, *, single=False):
        from ._eval_frame import pack_evaluation

        eval_id = options["eval_id"]
        view = protocol.reply_view(options["key"], owned=True)
        try:
            frame = pack_evaluation(eval_id, result["step"], tensors, single=single,
                                    parent=options.get("parent_eval_id"))
        except ValueError as error:
            raise Refused(INTERPRET_RESULT_LIMIT, str(error)) from error
        views = [view]
        if single:
            views.append(f"{protocol.EVAL_OWNED_SINGLE_VIEW}.{options['key']}")
        result.update(eval_id=eval_id, sources=views)
        return result, (
            [(name, frame, _reply_budget()) for name in views],
            dict.fromkeys(views, frame),
            True,
            result["step"],
        )

    def _evaluate_full(self, x, options, step_num) -> tuple[dict, tuple]:
        """The full reply: the input, output, scores and every picked module's activation."""
        from . import _publish

        captured: dict[str, Any] = {}
        temp_handles = []

        def _make_hook(label: str):
            def _hook(_mod, _inp, out):
                tensor = _first_float_tensor(out)
                if tensor is not None and tensor.numel():
                    captured[label] = tensor.detach()
            return _hook

        try:
            with _isolated(self._model, x.device):
                for label, mod, _ in self._modules:
                    temp_handles.append(mod.register_forward_hook(_make_hook(label)))
                raw_out = self._model(x)
        finally:
            for handle in temp_handles:
                handle.remove()

        out = _first_float_tensor(raw_out)
        if out is None or out.numel() == 0:
            raise Refused(
                INTERPRET_BAD_REQUEST,
                "The model forward pass did not produce a non-empty floating-point tensor.",
            )

        x_f32 = x.detach().float().contiguous()
        out_f32 = out.detach().float().contiguous()
        probs_f32, prediction = _compute_probs_and_prediction(out_f32)
        step_val = self._step_value(step_num)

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
            show_items.append(("eval.classification", classification, _display_budget(classification)))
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

        result = {
            "step": step_val,
            "input_shape": list(x_f32.shape),
            "output_shape": list(out_f32.shape),
            "prediction": prediction,
            "sources": sources,
        }
        if "eval_id" in options:
            roles = [(name[5:], tensor) for name, tensor, _ in show_items]
            if options["expand"] is not None:
                if classification is None or prediction is None:
                    raise Refused(INTERPRET_BAD_REQUEST, "Stroke evidence needs finite classification scores.")
                _, _, occlusion = self._score_batch(x, options, step_val)
                occlusion = occlusion.cpu()
                if not bool(occlusion.isfinite().all()):
                    raise Refused(INTERPRET_BAD_REQUEST, "Stroke evidence needs finite occlusion scores.")
                roles.append(("occlusion", occlusion))
            return self._owned_result(result, options, roles, single=x_f32.ndim >= 2 and x_f32.shape[0] == 1)

        if x_f32.ndim >= 2 and x_f32.shape[0] == 1:
            single_items = []
            for name, tensor, kwargs in show_items:
                single_name = name.replace("eval.", "eval.single.", 1)
                if (len(single_name.encode("utf-8")) <= NAME_MAX
                        and _publish._NAME.fullmatch(single_name) is not None):
                    single_items.append((single_name, tensor, kwargs))
                    pub_tensors[single_name] = pub_tensors[name]
            show_items.extend(single_items)

        return result, (show_items, pub_tensors, False, step_val)
