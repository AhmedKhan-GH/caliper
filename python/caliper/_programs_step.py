"""Per-step execution, inference readiness, and storage rebinding for GPU programs."""
from __future__ import annotations

from contextlib import ExitStack
from time import perf_counter

from . import _controls
from ._codes_gen import (PROGRAM_DEVICE_LOST, PROGRAM_IMPORT_REFUSED, PROGRAM_PASS_FAILED,
                         PROGRAM_UNAVAILABLE)
from ._programs_types import _STOP_TEXT, _Import, _Program, _Refused, _Waiting


def _clamp_text(text: str) -> str:
    """Cut text at the wire's UTF-8 byte limit on a character boundary."""
    from . import _wire

    most = _wire.TEXT_MAX
    raw = text.encode("utf-8")
    return text if len(raw) <= most else raw[:most].decode("utf-8", "ignore")


def _is_interpretability_run() -> bool:
    """Whether the current run is an interpretability run rather than a training loop."""
    from . import _programs as _mod

    svc = _controls.CONTROLS.interpretation_service
    return svc is not None and (getattr(svc, "owner", None) is not None or _mod._STATE["optimizer"] is None)


def _is_builtin_library_piece(p: _Program) -> bool:
    """Whether ``p`` is an instance of a built-in library piece."""
    return p.kind == "piece" and isinstance(p.piece, dict) and p.piece.get("from") == "library"


def at_step(step: int, *, control_work: bool = False, capture: bool = False) -> None:
    """Publish program outputs at ``step``. Capture bypasses cadence for each new step."""
    from . import _programs as _mod

    if not _mod.ACTIVE:
        return
    try:
        _at_step(int(step), control_work=control_work, capture=capture)
    except Exception as e:  # a program never stops the training loop
        _mod._warn_once(("step",), f"caliper: the GPU programs failed at step {step}: {e!r}")


def inference_pending() -> bool:
    """Keep hosted boundaries active until changed inputs reach a scheduled pass."""
    from . import _programs as _mod

    with _mod._LOCK:
        links = [(ctl, ln) for ctl in _mod._controls_ports() for ln in _mod._resource_links(ctl)]
        if any(_inference_work(p, links) for p in _mod._PROGS.values()):
            return True
    with _mod._OUTBOX_LOCK:
        return bool(_mod._OUTBOX)


def _inference_work(p: _Program, links, *, ready=False) -> bool:
    from . import _programs as _mod
    from . import _publish

    if p.state not in ("waiting", "compiled", "running"):
        return False
    changed = p.output_retry or p.params_dirty or p.act_dirty or any(
        _publish._VERSIONS.get(src[len("live:"):], -1) > p.input_version
        for _, src in p.inputs)
    delivery = [(ctl, ln) for ctl, ln in links
                if p.kind == "piece" and (ln not in p.relayed or ln in p.behind)]
    if not changed and not delivery:
        return False
    try:
        inputs = [(var, src) for var, src in p.inputs if src] if p.kind == "piece" else p.inputs
        _mod._resolve_inputs(inputs)
    except _Waiting:
        return False
    except _Refused:
        return True
    if ready and p.kind == "piece":
        candidates = links if changed else delivery
        if candidates and (any(r["publish"] for r in p.resources) or delivery):
            with _mod._OUTBOX_LOCK:
                return any(id(ln) not in _mod._OUTBOX and _mod._backlog(ctl, ln) <= 0
                           for ctl, ln in candidates)
    return True


def inference_blocked() -> bool:
    """Whether all known publication work must wait for transport capacity."""
    from . import _programs as _mod

    pending = False
    ready = False
    with _mod._LOCK:
        links = [(ctl, ln) for ctl in _mod._controls_ports() for ln in _mod._resource_links(ctl)]
        for p in _mod._PROGS.values():
            if _inference_work(p, links):
                pending = True
                if _inference_work(p, links, ready=True):
                    ready = True
        with _mod._OUTBOX_LOCK:
            for ln, ctl, p, chunks in _mod._OUTBOX.values():
                pending = True
                if getattr(ln, "closed", True) or not getattr(ln, "attached", False) or \
                        _mod._PROGS.get(p.id) is not p or p.handle is None or not chunks or \
                        _mod._backlog(ctl, ln) + chunks[0][0] <= _mod.RESOURCE_BACKLOG_BYTES:
                    ready = True
    return pending and not ready


def _at_step(step: int, *, control_work: bool = False, capture: bool = False) -> None:
    from . import _programs as _mod

    _mod._pump()
    if _mod._OUTPUT_EVENTS:
        _mod._drain_outputs()
    changed = []
    published = []
    with _mod._LOCK:
        cad = _mod._CAD
        state = _mod._STATE
        interp = capture or _is_interpretability_run()
        inference = getattr(_controls.CONTROLS.interpretation_service, "owner", None) is not None
        if state["interp"] != interp:
            state["interp"] = interp
            cad.reset_mode()
            if state["marks"]:
                state["marks"].clear()
            if interp:
                changed.extend(_mod._clear_over_budget_warnings())
        # Under a library pace, the pace is the base step time and each pass is timed by itself.
        paced = cad.pace > 0 and not interp
        now = _mod._clock()
        marks = None if interp else _mod._marks()
        ring = _mod._VIEWS["ring"]
        last = state["step"]
        state["step"] = step
        if last is not None and step <= last:        # the script numbered its steps again
            cad.restart()
            if marks is not None:
                marks.clear()
            if state["pass"] is not None and state["pass"] != step:
                state["pass"] = None
        elif state["pass"] is not None and step > state["pass"]:
            cad.repass(state["pass"], step)
            state["pass"] = step
        is_pass = capture or state["pass"] == step   # capture retains every evaluation
        if is_pass:
            cad.seen(step)                           # a source whose placed pass saw no update stops
        if control_work and not interp:
            # Pauses, actions and interpretation requests inside c.step() are not program work:
            # drop the open cadence cycle so their wall time is not attributed to pass cost D.
            cad.restart()
            if marks is not None:
                marks.clear()
        cad.target = _mod.VIEWS_SHARE if ring is not None else _mod.SHARE
        budget = capture or state.get("pass_budget", True)
        live = [p for p in _mod._PROGS.values() if p.state in ("waiting", "compiled", "running")]
        due = ([p for p in live if p.last_attempt != step] if capture else
               [p for p in live if (is_pass and budget and _mod._every_ok(p, step)) or
                (p.last_attempt is None and (p.state == "compiled" or _inference_work(p, ())))])
        links = [(ctl, ln) for ctl in _mod._controls_ports() for ln in _mod._resource_links(ctl)] if inference else []
        if inference:
            due = [p for p in due if p.kind != "piece" or _inference_work(p, links, ready=True)]
        if due and not capture and not (is_pass and budget):
            cad.passed(step)
            is_pass = budget = True
            if ring is not None and not ring.gate_open:
                ring.open_pass(step)
        work = ring.gate_cost if ring is not None and is_pass and ring.gate_open else 0.0
        done = [] if interp else _mod._mark(marks, step, now, is_pass)
        if work > 0.0 and done:
            done = [(k, lo, max(lo, hi - work)) for k, lo, hi in done]
        if ring is not None:
            ring.step_tick(step, now)
        ran = []
        prog_t0 = None
        if due:
            if marks is not None:                    # sync point 1: torch's work is complete
                done += marks.wait(step, _mod._clock)
                empty = _mod._clock() - now < _mod.WAIT_EMPTY
                state["short"] = state["short"] + 1 if empty else 0
                state["long"] = 0 if empty else state["long"] + 1
            else:
                _mod._torch_adapter().framework_done()
            if interp or paced:
                prog_t0 = _mod._clock()
            ran, published = _run_programs(due, step, now, capture, changed)
    _mod._publish_pass(published)
    with _mod._LOCK:
        cad = _mod._CAD
        state = _mod._STATE
        taken = 0
        if ring is not None and ring is _mod._VIEWS["ring"] and (is_pass or ring.gate_open):
            taken = ring.close_pass(step, _mod._clock())
            if taken and not interp:
                pub = ring.publish_s
                last = state.get("pub_pass")
                if last is not None and last[0] in cad.view_cost:
                    cad.view_cost[last[0]] += max(0.0, pub - last[1])
                state["pub_pass"] = (step, pub)
                state["view_s"].append(ring.gate_cost)
                if is_pass:
                    cad.view_cost[step] = ring.gate_cost
        # A floor pass (views alone, outside the budget) is not a pass of the cadence: no D.
        if (interp or (paced and budget)) and (ran or taken):
            prog_s = (max(0.0, _mod._clock() - prog_t0) if prog_t0 is not None else 0.0) + work + cad.extra
            cad.extra = 0.0
            if paced:
                cad.paced_pass(step, prog_s)
            else:
                cad.record_pass_cost(prog_s)
        if is_pass and budget and not ran and not taken:        # nothing was due after all
            cad.unpass(step)
        ring = _mod._VIEWS["ring"]
        state["pass"] = None
        nxt = step + 1
        # Under a library pace, the next step's view calls come after the hold of this checkpoint,
        # thus a view's rate is judged at that time.
        calls_t = now + cad.pace if paced else now
        # Under a pace with N above 1, a due pass runs at the step that the window rule places.
        if cad.due(nxt) and cad.place(nxt):          # the decision for the next step
            if any(_mod._every_ok(p, nxt) and
                   (not inference or p.kind != "piece" or _inference_work(p, links, ready=True))
                   for p in live) or \
                    (ring is not None and ring.wants_pass(calls_t)):
                cad.passed(nxt)
                state["pass"] = nxt
                state["pass_budget"] = True
                if ring is not None:
                    ring.cadence = _mod._views_status(ring, False)
                    ring.open_pass(nxt)
        elif ring is not None and (_mod._floor_due(ring, now) or _mod._last_single_step()) and \
                ring.wants_pass(calls_t):
            # The floor: a pass of the views alone, which the cadence does not count, because
            # their own work is cheap, or because the run pauses after the next step; the
            # programs keep to N.
            state["pass"] = nxt
            state["pass_budget"] = False
            state["floor"] += 1
            ring.cadence = _mod._views_status(ring, True)
            ring.open_pass(nxt)
        if not interp:
            if not state["dense"]:                   # the loop waits by itself: the clock times it
                done = [(step, now, now)]
            if not paced:                            # a paced run times its passes, not cycles
                for k, _lo, hi in done:
                    cad.completed(k, hi)
        for p in _mod._PROGS.values():
            if p.state == "running" and _mod._update_program_rate(p, capture=capture):
                changed.append(p)
        if interp:
            changed.extend(_mod._clear_over_budget_warnings())
        else:
            changed.extend(_mod._update_over_budget())
        _mod._set_active()
        if _mod._load_log.enabled:
            _mod._load_log.checkpoint(_mod._PROGS, step)
            _mod._load_log.cadence(step, cad.n or cad.n_min(), cad.cost_s(), is_pass, taken,
                                   state["pass"] == nxt)
        items = [p.item() for p in dict.fromkeys(changed)]
    _mod._notify(items)


def _run_programs(due, step, now, immediate, changed, *, can_run=None):
    """Run the selected programs under the program lock and collect their output for publication."""
    from . import _programs as _mod

    # The output queue can still hold tensors that alias the producer's buffers.
    if _mod._OUTPUT_DRAINING or _mod._OUTPUT_EVENTS:
        return [], []
    ran = []
    published = []
    try:
        for p in due:
            before = p.state
            try:
                tensors = _refresh(p)
            except _Waiting:
                continue
            except _Refused as r:
                p.state, p.error, p.warning = "refused", r.error, None
                changed.append(p)
                continue
            if before != p.state:
                changed.append(p)
            if p.last_step is None and _mod._load_log.enabled:
                _mod._load_log.record("run.warmup", p.id, p.trace_warm_ns, step)
            every = 1 if immediate else _mod._CAD.period(_mod._program_every(p))
            try:
                guard = _synchronize_cuda_inputs(tensors)
                if can_run is not None and not can_run():
                    break
                p.last_attempt = int(step)
                p.output_valid = False
                res = _mod._STATE["rt"].run([p.handle], int(step), _mod._clock() - p.t0, every)
                _check_cuda_inputs(guard)
            except _Refused as r:
                p.output_valid = False
                p.state, p.error, p.warning = "refused", r.error, None
                changed.append(p)
                continue
            if res.get("ran"):
                p.output_valid = True
                p.runs += 1                  # a compile again starts a new native count
                p.pass_times.append(now)
                ran.append(p)
            elif res.get("failed"):
                # The driver ended the pass's command buffer with an error: a failed pass, not a
                # run. The program keeps running and runs again at its next pass.
                text = _mod._STATE["rt"].status(p.handle).get("last_failure") or (
                    f"The GPU ended a pass of {p.id} with an error. The program runs again at its next pass.")
                p.failed_passes += 1
                p.gpu_failure({"code": PROGRAM_PASS_FAILED, "message": _clamp_text(text), "line": None, "column": None})
                p.state = "running"
                changed.append(p)
    except RuntimeError as e:                # a lost device
        r = _mod._refusal(e)
        if r.error["code"] == PROGRAM_DEVICE_LOST:
            p.failed_passes += 1
            changed.extend(_mod._recover_lost(_clamp_text(r.error["message"])))
        else:
            changed.extend(_mod._stop_all(r.error["code"], r.error["message"]))
        ran = []
    rt = _mod._STATE["rt"]
    for p in ran:
        st = rt.status(p.handle)
        p.last_step = int(step)
        p.last_pass_ms = st.get("last_pass_ms")
        _mod._note_pass_time(p)
        if st.get("state") == "stopped":
            code = st.get("stop_code") or PROGRAM_UNAVAILABLE
            p.state = "stopped"
            p.error = {"code": code, "message": _STOP_TEXT.get(code, code), "line": None,
                       "column": None}
            p.warning = None
            changed.append(p)
        else:
            skipped = p.skipped
            try:
                outs = _mod._outputs(rt, p)
            except _Refused as r:            # versions that no viewer's queue takes
                p.state, p.error, p.warning = "stopped", r.error, None
                rt.remove(p.handle)
                p.handle = None
                p.bound = {}
                _mod._release_unused()
                changed.append(p)
                continue
            if p.state != "running":
                p.state = "running"
                changed.append(p)
            if p.error is not None and p.error.get("code") == PROGRAM_PASS_FAILED:
                p.error = None               # a good pass after a failed one
                changed.append(p)
            published.append((p, outs))
            from . import _publish
            if p.skipped == skipped:
                p.input_version = _publish._VERSION
                p.params_dirty = False
                p.act_dirty = False
    return ran, published


class PausedPrograms:
    """Program runs and deliveries for one entry into a held checkpoint."""

    def __init__(self, step, *, preserve_published=False):
        self.step = step
        self.preserve_published = preserve_published
        self.ran = set()
        self.tried = set()           # due programs tried with the fence and the output drain free
        self.subscriptions = set()
        self.delivered = {}

    def _due(self, p) -> bool:
        """Whether program ``p`` still has to run at the held step (under the programs lock)."""
        return (p not in self.ran and (not self.preserve_published or not p.output_valid or p.last_step != self.step)
                and (p.state != "waiting" or _inference_work(p, ())))

    def complete(self) -> bool:
        """Whether every live program due at the held step ran or was tried. A program tried with
        the fence and the output drain free that did not run cannot run at the held step: its input
        waits, it raised, or the native pass did not run it. The held state does not wait for it,
        and the wait loop tries it again."""
        from . import _programs as _mod

        with _mod._LOCK:
            return not any(self._due(p) and p not in self.tried for p in _mod._PROGS.values()
                           if p.state in ("waiting", "compiled", "running"))

    def service(self, controls):
        from . import _programs as _mod

        try:
            self._service(controls)
        except Exception as e:
            _mod._warn_once(("paused",), f"caliper: GPU programs failed at paused step {self.step}: {e!r}")
            with _mod._LOCK:                         # a try that raises does not hold the held state
                self.tried.update(p for p in _mod._PROGS.values()
                                  if p.state in ("waiting", "compiled", "running") and self._due(p))

    def _service(self, controls):
        from . import _programs as _mod, _routes

        _mod._pump()
        rings = [r.ring for r in _routes if hasattr(r.ring, "immediate_publish")]
        with _mod._LOCK:
            if _mod._OUTPUT_DRAINING or _mod._OUTPUT_EVENTS:
                return
            live = [p for p in _mod._PROGS.values() if p.state in ("waiting", "compiled", "running")]
            self.ran.intersection_update(p for p in live if p.output_valid)
            if self.preserve_published:
                for p in live:
                    if p.output_valid and p.last_step == self.step:
                        self.ran.add(p)
                        self.delivered.setdefault(p, set())
            due = {p for p in live if self._due(p)}
        self.delivered = {p: links for p, links in self.delivered.items() if p in self.ran}
        if due and not controls.wait_paused_fence(_mod._torch_adapter().framework_fence()):
            return

        views = {f"program.{p.id}": p for p in live if p.kind in ("pixels", "tensor")}
        current = set()
        for ring in rings:
            current.update(ring.snapshot_subscriptions(views))
        self.subscriptions.intersection_update(current)
        joined = current - self.subscriptions
        replay = {views[name] for _, name, _, _ in joined}
        for p in live:
            if not controls.can_run_paused():
                break
            changed = []
            with _mod._LOCK:
                # Reserve the ordered output drain before dispatch. When another thread owns
                # it, keep the result in the runtime buffer and try again on the next poll.
                if (_mod._OUTPUT_DRAINING or _mod._OUTPUT_EVENTS or _mod._PROGS.get(p.id) is not p
                        or p.state in ("stopped", "refused")):
                    continue
                if p in due:
                    self.tried.add(p)
                    ran, outputs = _run_programs([p], self.step, _mod._clock(), True, changed,
                                                 can_run=controls.can_run_paused)
                    self.ran.update(ran)
                    for q in ran:
                        if _mod._update_program_rate(q):
                            changed.append(q)
                elif p in self.ran and p.output_valid and (p in replay or self._piece_needs_output(p)):
                    outputs = [(p, _mod._outputs(_mod._STATE["rt"], p))]
                else:
                    continue
                items = [program.item() for program in dict.fromkeys(changed)]
                if outputs:
                    _mod._OUTPUT_DRAINING = True
            if outputs:
                offered_at = perf_counter()
                _mod._drain_outputs((self._stage, (p, outputs[0][1], rings)))
                self.subscriptions.update(sub for sub in joined if views[sub[1]] is p and sub[2].last >= offered_at)
            _mod._notify(items)

    def _piece_needs_output(self, p):
        from . import _programs as _mod

        if p.kind != "piece":
            return False
        delivered = self.delivered[p]
        links = [(ctl, ln) for ctl in _mod._controls_ports() for ln in _mod._resource_links(ctl)]
        delivered.intersection_update(ln for _, ln in links)
        with _mod._OUTBOX_LOCK:
            return any(ln not in delivered and id(ln) not in _mod._OUTBOX
                       and _mod._backlog(ctl, ln) < _mod.RESOURCE_BACKLOG_BYTES for ctl, ln in links)

    def _stage(self, p, outs, rings):
        from . import _programs as _mod

        if p.kind == "piece":
            # Unsent resources stay in the program's bounded runtime buffers. Only the
            # existing resource outbox retains encoded chunks after an offer succeeds.
            _mod._send_resources(p, outs, self.delivered.setdefault(p, set()))
        else:
            with ExitStack() as stack:
                for ring in rings:
                    stack.enter_context(ring.immediate_publish(step=self.step))
                _mod._publish_output(p, outs)



def _tensor_version(tensor):
    try:
        return tensor._version
    except RuntimeError:  # PyTorch inference tensors do not keep a version counter.
        return None


def _check_cuda_inputs(guard):
    """Refuse a CUDA writer that changes an input during the excluded read interval."""
    from . import _programs as _mod

    for tensor, key, version in guard:
        if _mod._storage_key(tensor) != key or (version is not None and _tensor_version(tensor) != version):
            raise _Refused(PROGRAM_IMPORT_REFUSED,
                           "A CUDA input changed during the producer read. Its writer must wait for the checkpoint.")


def _synchronize_cuda_inputs(tensors):
    """Complete every writer stream after resolution and retain those exact input views."""
    from . import _programs as _mod

    device = _mod._input_device(tensors)
    if device is None:
        return ()
    import torch

    guard = [(tensor, _mod._storage_key(tensor), _tensor_version(tensor)) for tensor in tensors.values()]
    torch.cuda.synchronize(device)
    _check_cuda_inputs(guard)
    return guard


def _refresh(p: _Program):
    """Validate every current view and retain it through the next native run."""
    from . import _programs as _mod

    inputs = [(var, src) for var, src in p.inputs if src] if p.kind == "piece" else p.inputs
    tensors = _mod._resolve_inputs(inputs)
    _mod._input_device(tensors)
    if p.kind == "piece" and tensors:
        _mod._check_tensor_inputs(p, tensors)
    keys = {var: _mod._storage_key(tensor) for var, tensor in tensors.items()}
    if p.handle is None:
        _mod._compile(p, tensors=tensors)
        return tensors
    moved = False
    for var, tensor in tensors.items():
        im = p.bound.get(var)
        if im is None:
            continue
        if keys[var] != im.key:
            moved = True
            if not _rebind(p, var, tensor, im):
                _mod._compile(p, tensors=tensors)
                break
    if moved:
        _mod._release_unused()
    return tensors


def _rebind(p: _Program, var: str, t, im: _Import) -> bool:
    """Bind the new storage of input ``var`` in the program without a compile; False when the
    layout changed or the runtime refuses, and the program must compile again."""
    from . import _programs as _mod

    key = _mod._storage_key(t)
    if key[2:4] != im.key[2:4]:                      # another element count or type
        return False
    new = _mod._import(im.name, t)
    try:
        _mod._STATE["rt"].rebind(p.handle, im.handle, new.handle)
    except (RuntimeError, AttributeError):
        return False
    p.bound[var] = new
    return True
