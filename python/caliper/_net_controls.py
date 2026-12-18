"""The controls of a running script on the network route (wire protocol 3.1).

caliper._controls holds the run state, the parameters, the actions and the
selections, and knows no transport. :class:`ControlsPort` is the transport it
attaches for one stream server (``caliper.serve()``, ``caliper.connect()``),
on either sender: the pure-Python one (caliper/_net.py), whose connections
are :class:`caliper._net.Link` objects on the asyncio thread, and the native
one (caliper/_net_native.py), whose connections are ``_NativeLink`` objects
that the pump thread answers for ``caliper._netio``.

What it does for the server:

* announces the capabilities ``controls`` and ``selection`` and tells a viewer
  that announced ``controls`` whether it may control (``serve(control=...)``;
  for the hub connection, the hub's WELCOME says);
* hands every CONTROL to ``route.on_control`` and sends its CONTROL_REPLY, and
  answers a CONTROL from a peer that did not announce ``controls`` with ERROR
  ``bad_request``;
* hands every select EVENT to ``route.on_select``, with the payload axes of
  the subscription it names, as well as to Python's event handlers as before;
* sends a late viewer CONTROLS and the current SELECTIONs right after the
  VIEWS of its attachment, and gives a peer with ``selection`` the VIEWS with
  item spaces;
* counts the bytes of the frames posted for each connection until the
  server's thread queues them (``unsent``), which the programs add to the
  connection's backlog before they post more;
* sends CONTROLS, SELECTION and the later replies of actions from the
  server's own thread, coalesced: of the CONTROLS (and of each item space's
  SELECTION) made between two sends, only the newest goes out;
* at a pause, closes the network ring's open tick and moves its gathered
  series values on the training thread, waiting for their copies, and holds
  the CONTROLS that announces the pause until no connection has a snapshot or
  series values left to send: on every connection the
  run state then follows the data of the step at which the run paused. A
  newer CONTROLS while one is held replaces it, and the hold ends when it is
  sent, so the run state never overtakes that data and later changes are not
  held back.

Nothing here runs on the training thread per snapshot or per step: a change
of the controls stores a message and wakes the server's thread.
"""
from __future__ import annotations

import sys
import threading
import weakref
from dataclasses import dataclass

from . import _controls, _interpret_protocol, _net_programs, _wire
from ._codes_gen import INTERPRET_UNSUPPORTED
from ._net import _eval_view_error

__all__ = ["ControlsPort", "capabilities"]

_CAPS = frozenset((_wire.CAP_CONTROLS, _wire.CAP_SELECTION, _wire.CAP_PROGRAMS,
                   _wire.CAP_INTERVENTIONS, _wire.CAP_INTERPRETATION, _wire.CAP_TEXT_PARAMS,
                   _wire.CAP_FINISHED_RUNS))
RECHECK_S = 0.002                            # how often a held run state looks again


def capabilities(controls: bool) -> list:
    """The capabilities a producer announces: with controls, also ``programs`` and
    ``interventions`` while a ``caliper.watch(model, optimizer)`` is on."""
    if not controls:
        return [_wire.CAP_EVENTS]
    has_interpretation = (_controls.CONTROLS.interpretation_service is not None
                          or _controls.CONTROLS.eval_service is not None)
    return sorted([_wire.CAP_CONTROLS, _wire.CAP_EVENTS, _wire.CAP_SELECTION, _wire.CAP_TEXT_PARAMS,
                   _wire.CAP_FINISHED_RUNS]
                  + _net_programs.capabilities()
                  + ([_wire.CAP_INTERPRETATION] if has_interpretation else []))


def peer_caps(announced) -> frozenset:
    """The 3.1 capabilities, ``programs`` and ``interventions`` among those a peer announced."""
    return _CAPS & frozenset(announced or ())


def eval_full_occlude_enabled() -> bool:
    service = _controls.CONTROLS.eval_service
    return bool(getattr(service, "supports_full_occlusion", False))


def _for_peer(meta: dict, link, include_points: bool = True) -> dict:
    """A CONTROLS meta limited to the capabilities that ``link`` announced."""
    out = meta
    if "interventions" in meta:
        if _wire.CAP_INTERVENTIONS not in link.caps:
            out = {k: v for k, v in out.items() if k != "interventions"}
        elif not include_points and "points" in meta["interventions"]:
            iv = {k: v for k, v in meta["interventions"].items() if k != "points"}
            out = {**out, "interventions": iv}
    if "params" in out and _wire.CAP_TEXT_PARAMS not in link.caps:
        out = {**out, "params": [p for p in out["params"] if p["type"] != _wire.PARAM_TEXT]}
    if (out.get("run", {}).get("state") == _wire.RUN_FINISHED and
            _wire.CAP_FINISHED_RUNS not in link.caps):
        out = {**out, "run": {**out["run"], "state": _wire.RUN_PAUSED}}
    return out


@dataclass(frozen=True)
class _EvaluationCommand:
    link: object
    attachment: int
    view: str
    eval_id: str
    subscribers: tuple


class ControlsPort:
    """The transport of caliper._controls for one server (see the module
    docstring). ``allow``: whether viewers may control. ``native``: the
    server is caliper._net_native.NativeServer."""

    def __init__(self, server, allow: bool, native: bool):
        self.server = server
        self.allow = bool(allow)
        self.native = native
        self._lock = threading.Lock()
        self._controls = None                     # the newest CONTROLS not sent yet
        self._controls_rev = 0                    # publications, independent of run steps
        self._selections: dict = {}               # space -> the newest SELECTION not sent yet
        self._replies: list = []                  # (requester, meta, publication) of later replies
        self._scheduled = False                   # the Python sender: a flush is on its way
        self._held = None                         # the CONTROLS that waits for data to go out
        self._data_fence = None
        self._series_cutoff = None                # series append ends at the start of the checkpoint wait
        self._held_series = None
        self._held_notice = False
        self._recheck = False                     # the Python sender: a look again is on its way
        self._posts: list = []                    # (link or None, frame, capability) to send
        self._unsent: dict = {}                   # link -> the bytes of its posts not queued yet
        self._unsent_all: dict = {}               # capability -> the same, of posts to every peer
        self.route = _controls.attach(self)
        self.programs = _net_programs.ProgramsPort(self)
        _controls.CONTROLS.wait_hooks.append(self._before_wait)

    # -- what caliper._controls calls (any thread) ---------------------------------------
    def broadcast_controls(self, meta, after_data: bool = False, points_rev=None) -> None:
        with self._lock:
            self._controls_rev += 1
            publication = (meta, points_rev, self._controls_rev)
            state = meta.get("run", {}).get("state")
            # Resume cancels the pending pause announcement, including its data hold.
            if state not in (_wire.RUN_PAUSED, _wire.RUN_FINISHED):
                self._controls = publication
                if self._held is not None and self.native:
                    self.server.nio.reset_data_wait()
                self._held = None
                self._data_fence = None
                self._held_series = None
            elif after_data or self._held is not None:
                if self._held is None:
                    self._held_notice = False
                    self._held_series, self._series_cutoff = self._series_cutoff, None
                # A pending transition must reach the sender while the held state waits.
                if self._controls is not None and self._controls[0]["run"]["state"] != _wire.RUN_PAUSING:
                    self._controls = None
                self._held = publication
            else:
                self._controls = publication
        self._kick()

    def broadcast(self, type_, meta, after_data: bool = False) -> None:
        if int(type_) == _wire.MsgType.CONTROLS:
            self.broadcast_controls(meta, after_data=after_data, points_rev=None)
            return
        with self._lock:
            self._selections[meta["space"]] = meta
        self._kick()

    def reply(self, conn, meta) -> None:
        publication = self._evaluation_publication(conn, meta) if isinstance(conn, _EvaluationCommand) else None
        with self._lock:
            self._replies.append((conn, meta, publication))
        self._kick()

    def post(self, link, frame: bytes, cap: str) -> None:
        """Send ``frame`` to ``link``, or to every attached peer that announced ``cap`` when
        ``link`` is None, on the server's thread (from any thread)."""
        with self._lock:
            self._posts.append((link, frame, cap))
            self._count(link, cap, len(frame))
        self._kick()

    def unsent(self, link) -> int:
        """The bytes of the frames posted for ``link`` that the server's thread has not queued
        on it yet: a sender that bounds the queue of a peer adds them to its backlog, so that
        several posts before one flush are bounded together (from any thread)."""
        with self._lock:
            n = self._unsent.get(link, 0)
            for cap, b in self._unsent_all.items():
                if cap in getattr(link, "caps", ()):
                    n += b
            return n

    def may_control(self, conn) -> bool:
        if isinstance(conn, _EvaluationCommand):
            conn = conn.link
        return bool(getattr(conn, "may_control", False)) and not getattr(conn, "closed", True)

    def controllers(self) -> int:
        return sum(1 for ln in list(self.server.producer.links)
                   if getattr(ln, "may_control", False) and not ln.closed)

    def _route_available(self) -> bool:
        if self.server.closed:
            return False
        if not self.native or self.server.listening:
            return True
        return self.server.nio.upstream()["state"] in ("connecting", "connected", "waiting")

    def views_changed(self) -> None:
        self.server.producer.views_version = -1
        self.server._wake()

    # -- what the server calls (its own thread) ---------------------------------------------
    def on_control(self, link, msg: _wire.Control) -> None:
        """A CONTROL from ``link``."""
        scoped = _interpret_protocol.is_full_occlusion_request(msg.interpretation)
        if _wire.CAP_CONTROLS not in link.caps:
            link.queue(_wire.Error(_wire.ERR_BAD_REQUEST,
                                   "a CONTROL needs the capability controls in HELLO",
                                   in_reply_to=int(_wire.MsgType.CONTROL),
                                   request_id=msg.request_id))
            return
        if msg.op == _wire.OP_INTERPRET and _wire.CAP_INTERPRETATION not in link.caps:
            link.queue(_wire.ControlReply(msg.request_id, msg.op, _wire.STATUS_ERROR,
                                          error={"code": INTERPRET_UNSUPPORTED,
                                                 "message": "The peer did not announce interpretation."}))
            return
        if (scoped
                and (_wire.CAP_EVAL_FULL_OCCLUDE not in link.caps
                     or not eval_full_occlude_enabled())):
            queue = link.queue_required if _wire.CAP_EVAL_FULL_OCCLUDE in link.caps else link.queue
            queue(_wire.ControlReply(msg.request_id, msg.op, _wire.STATUS_ERROR,
                                     error={"code": INTERPRET_UNSUPPORTED,
                                            "message": "Full occlusion is unavailable on this connection."}))
            return
        if msg.op == _wire.OP_SET and _wire.CAP_TEXT_PARAMS not in link.caps:
            with self.route.ctl.lock:
                parameter = self.route.ctl.params.get(msg.name)
                text_parameter = parameter is not None and parameter.type == _wire.PARAM_TEXT
            if text_parameter or (isinstance(msg.value, str) and not _wire._name(msg.value)):
                link.queue(_wire.ControlReply(msg.request_id, msg.op, _wire.STATUS_ERROR,
                                              error={"code": _wire.ERR_UNSUPPORTED,
                                                     "message": "The peer did not announce text_params."}))
                return
        requester = link
        if scoped:
            params = msg.interpretation["params"]
            _, view = _interpret_protocol.requested_reply_views(params)
            subscribers = tuple(weakref.ref(s) for s in link.subs.values() if s.view == view)
            requester = _EvaluationCommand(link, link.attachment, view, params["eval_id"], subscribers)
        try:
            reply = self.route.on_control(
                requester,
                msg.to_meta(),
                acknowledge=lambda meta: self._send(link, _wire.encode_frame(_wire.MsgType.CONTROL_REPLY, meta)),
                sections=msg.to_sections(),
            )
        except _wire.MessageError as e:
            queue = link.queue_required if scoped else link.queue
            queue(_wire.Error(e.code, e.message, in_reply_to=int(_wire.MsgType.CONTROL),
                              request_id=msg.request_id))
            return
        if reply is not None:
            if scoped:
                self._send_evaluation(requester, reply, self._evaluation_publication(requester, reply))
            else:
                self._send(link, _wire.encode_frame(_wire.MsgType.CONTROL_REPLY, reply))

    def _evaluation_publication(self, command, meta):
        if (meta["status"] != _wire.STATUS_OK
                or meta.get("result", {}).get("eval_id") != command.eval_id):
            return None
        ring = self.server.ring
        with ring.lock:
            receipt = ring.evaluations.get(command.view)
            if receipt is not None and receipt.eval_id == command.eval_id:
                return receipt
        return None

    def _send_evaluation(self, command, meta, publication) -> None:
        link = command.link
        if link.closed:
            return
        request_id = meta["request_id"]
        offer = None
        if meta["status"] == _wire.STATUS_OK:
            missing = not link.attached or command.attachment != link.attachment or publication is None
            if not missing:
                ring = self.server.ring
                with ring.lock:
                    view = ring.views.get(command.view)
                    missing = view is None or view.id != publication.view_id
                if not missing:
                    for ref in command.subscribers:
                        sub = ref()
                        if sub is None or sub.group is None or link.subs.get(sub.sub) is not sub:
                            missing = True
                            break
            if missing:
                link.queue_required(_eval_view_error(request_id))
                return
            if any(weakref.ref(sub) in publication.missed for sub in link.subs.values()):
                link.queue_required(_wire.Error(_wire.ERR_INTERNAL, "The evaluation snapshot could not be staged.",
                                                in_reply_to=int(_wire.MsgType.CONTROL), request_id=request_id))
                return
            if self.native:
                try:
                    producer = self.server.producer
                    producer.publish_views()
                    if producer.installed_views_version < publication.revision:
                        raise ValueError("The evaluation view list was not installed.")
                except (_wire.WireError, ValueError, RuntimeError):
                    link.close_required()
                    return
            offer = command.view, publication.view_id
        try:
            frame = _wire.encode_frame(_wire.MsgType.CONTROL_REPLY, meta)
        except _wire.WireError:
            link.close_required()
            return
        link.send_required(frame, offer, request_id)

    def on_select(self, link, msg: _wire.Event) -> None:
        """A select EVENT from ``link`` (it also goes to Python's handlers)."""
        axes = None
        d = msg.detail
        if msg.sub is not None and "space" not in d and ("indices" in d or "rows" in d
                                                          or "cols" in d):
            axes = self._axes(link, msg.sub)
        self.route.on_select(link, {"view": msg.view, "type": msg.type, "detail": d}, axes)

    def on_attach(self, link) -> None:
        """``link`` was attached: its state follows the VIEWS of the attachment."""
        link._iv_points_rev = None
        link._iv_points_frame = None
        # Serialize with Controls._publish from its state read through the broadcast.
        # The snapshot includes every publication through this revision, even if
        # the port still holds one for a viewer that attached earlier.
        with self.route.ctl._send:
            with self._lock:
                link._controls_snapshot_rev = self._controls_rev
            items, points_rev = self.route.snapshot_state_with_rev()
        for type_, meta in items:
            cap = _wire.CAP_CONTROLS if type_ == _wire.MsgType.CONTROLS else _wire.CAP_SELECTION
            if cap in link.caps:
                if type_ == _wire.MsgType.CONTROLS:
                    frame = _wire.encode_frame(type_, _for_peer(meta, link, include_points=True))
                else:
                    frame = _wire.encode_frame(type_, meta)
                if self.native:
                    self.server.nio.send_after_views(link.conn, frame)
                else:
                    self._send(link, frame)           # the VIEWS marker is already queued
                if (type_ == _wire.MsgType.CONTROLS
                        and _wire.CAP_INTERVENTIONS in link.caps
                        and "interventions" in meta
                        and points_rev is not None):
                    link._iv_points_rev = points_rev
                    if not self.native:
                        link._iv_points_frame = frame
        self.programs.on_attach(link)

    def annotate(self, entries: list) -> list:
        """VIEWS entries with their item spaces, for a peer with ``selection``."""
        return [self.route.annotate_view(e) for e in entries]

    def holding(self) -> bool:
        """A pause's run state waits for data to go out (the server's thread
        then looks again soon)."""
        return self._held is not None

    def pending(self) -> bool:
        """Something that the controls stored is not handed to the connections yet."""
        with self._lock:
            return (self._controls is not None or self._held is not None or bool(self._replies)
                    or bool(self._selections) or bool(self._posts))

    def flush(self, final: bool = False) -> None:
        """Send what the controls stored: CONTROLS and SELECTION to the
        attached peers that announced the capability, then the later replies.
        A CONTROLS that announces a pause, and any newer one, waits until no
        connection has data left to send (see the module docstring). A final
        flush preserves this order too."""
        with self._lock:
            self._scheduled = False
            controls, self._controls = self._controls, None
            selections, self._selections = self._selections, {}
            replies, self._replies = self._replies, []
            posts, self._posts = self._posts, []
            holding = self._held is not None
        if holding:
            if controls is None:
                controls = self._release(final)
            else:
                self._kick()
        if controls is None and not selections and not replies and not posts:
            return
        links = [ln for ln in list(self.server.producer.links) if ln.attached and not ln.closed]
        if controls is not None:
            controls_meta, points_rev, revision = controls
            has_iv = "interventions" in controls_meta
            frames = {}                               # by peer capabilities and whether points go out
            controls_key = (int(_wire.MsgType.CONTROLS),)
            for ln in links:
                if _wire.CAP_CONTROLS not in ln.caps:
                    continue
                if revision <= getattr(ln, "_controls_snapshot_rev", 0):
                    continue
                has_iv_cap = _wire.CAP_INTERVENTIONS in ln.caps
                if has_iv and has_iv_cap:
                    queued_points = (
                        not self.native
                        and getattr(ln, "_iv_points_frame", None) is not None
                        and ln._coalesced.get(controls_key) is ln._iv_points_frame
                    )
                    need_points = (
                        points_rev is None
                        or getattr(ln, "_iv_points_rev", None) != points_rev
                        or queued_points
                    )
                else:
                    need_points = False
                key = (has_iv_cap, need_points, _wire.CAP_TEXT_PARAMS in ln.caps,
                       _wire.CAP_FINISHED_RUNS in ln.caps)
                if key not in frames:
                    frames[key] = _wire.encode_frame(
                        _wire.MsgType.CONTROLS,
                        _for_peer(controls_meta, ln, include_points=need_points),
                    )
                frame = frames[key]
                self._send(ln, frame)
                if has_iv_cap:
                    if has_iv and points_rev is not None:
                        ln._iv_points_rev = points_rev
                        if not self.native:
                            ln._iv_points_frame = frame if need_points else None
                    elif not has_iv:
                        ln._iv_points_rev = None
                        ln._iv_points_frame = None
                    else:
                        ln._iv_points_rev = None
                        ln._iv_points_frame = frame if not self.native else None
        for meta in selections.values():
            frame = _wire.encode_frame(_wire.MsgType.SELECTION, meta)
            for ln in links:
                if _wire.CAP_SELECTION in ln.caps:
                    self._send(ln, frame)
        for requester, meta, publication in replies:
            if isinstance(requester, _EvaluationCommand):
                self._send_evaluation(requester, meta, publication)
            elif not requester.closed:
                self._send(requester, _wire.encode_frame(_wire.MsgType.CONTROL_REPLY, meta))
        try:
            for ln, frame, cap in posts:
                for target in ([ln] if ln is not None else links):
                    if not target.closed and cap in target.caps:
                        self._send(target, frame)
        finally:
            if posts:                                 # now in the links' queues, or dropped
                with self._lock:
                    for ln, frame, cap in posts:
                        self._count(ln, cap, -len(frame))

    def _release(self, final: bool = False):
        """The held CONTROLS once the data sent before it has gone out (or the
        pause is cancelled), else None and a look again soon.
        The server's thread."""
        self.server.producer.pump_once()          # the paused step's data, published first
        with self._lock:
            if self._held is None:
                return None
            if not self._data_pending():
                held, self._held = self._held, None
                self._data_fence = None
                self._held_series = None
                if self.native:
                    self.server.nio.reset_data_wait()
                return held
            notice = not self._held_notice
            self._held_notice = True
        if notice:
            print("Waiting for data before pause. Press CTRL+C to quit.", file=sys.stderr)
        if not self.native and not self._recheck:
            self._recheck = True
            self.server._loop.call_later(RECHECK_S, self._look_again)
        return None

    def _look_again(self) -> None:
        self._recheck = False
        self.flush()

    def _data_pending(self) -> bool:
        """Earlier snapshots or series values remain on a connection, under _lock."""
        if self.native:
            return self.server.nio.data_pending(ordered=True)
        p = self.server.producer
        if self._data_fence is None:
            self._data_fence = []
            for ln in list(p.links):
                if ln.closed:
                    continue
                for n, sub in list(ln.subs.items()):
                    series = sub.series
                    end = 0
                    if series is not None:
                        end = (p.history(series).total if self._held_series is None
                               else self._held_series.get(series, 0))
                    self._data_fence.append((ln, n, sub, sub.snapshots_sent + (sub.snap is not None), series, end))
        for ln, n, sub, snapshot_end, series, end in self._data_fence:
            if ln.closed or ln.subs.get(n) is not sub:
                continue
            if sub.snap is not None and sub.snapshots_sent < snapshot_end:
                return True
            if series is not None and sub.series is series and sub.next < end:
                return True
        return False

    def detach(self) -> None:
        self.programs.close()
        self.route.detach()
        try:
            _controls.CONTROLS.wait_hooks.remove(self._before_wait)
        except ValueError:
            pass

    # -- inside ---------------------------------------------------------------------------
    def _count(self, link, cap: str, n: int) -> None:
        """Adds ``n`` to the bytes not queued yet for ``link``, or for every peer with ``cap``
        when ``link`` is None (under the lock)."""
        table, key = (self._unsent_all, cap) if link is None else (self._unsent, link)
        left = table.get(key, 0) + n
        if left > 0:
            table[key] = left
        else:
            table.pop(key, None)

    def _send(self, link, frame: bytes) -> None:
        if self.native:
            self.server.nio.send(link.conn, frame)
        else:
            link.push(frame)

    def _kick(self) -> None:
        """Make the server's thread flush soon (from any thread)."""
        if self.native:
            self.server.nio.wake()
            return
        with self._lock:
            if self._scheduled:
                return
            self._scheduled = True
        try:
            self.server._loop.call_soon_threadsafe(self.flush)
        except RuntimeError:                       # the loop has closed
            pass

    def _axes(self, link, sub: int):
        """The payload axes of subscription ``sub`` of ``link``, or None."""
        s = link.subs.get(sub)
        if s is None:
            return None
        ring = self.server.ring
        with ring.lock:
            v = ring.views.get(s.view)
            entry = v.entry() if v is not None else None
        if entry is None:
            return None
        try:
            return _wire.payload_layout(entry, s.resolved)["axes"]
        except Exception:
            return None

    def _begin_data_wait(self) -> None:
        if self.server.closed:
            return
        ring = self.server.ring
        thread = threading.get_ident()
        with self._lock:
            with ring.lock:
                # Gathered refs on another thread can only be moved by their owner.
                cutoff = {st: st.accepted - (st.nref if st.thread != thread else 0)
                          for st in ring.series.values()}
                if self.native:
                    self.server.nio.begin_data_wait({st.name: end for st, end in cutoff.items()})
                self._series_cutoff = cutoff
        # Close the old tick and queue this thread's gathered refs before held work
        # can append to the same series. The later wait checks the earlier copies.
        ring.flush(timeout=0)

    def _before_wait(self) -> None:
        """On the training thread, before a pause waits and is announced: the
        open tick and the gathered series values go out, and their copies
        complete, so that the server's thread can send them first."""
        if self.server.closed:
            return
        ctl = self.route.ctl
        notice = False
        # Close the tick and move gathered series values on their owner thread. Capture only copies
        # already present. Later view calls do not extend the pause wait.
        self.server.ring.flush(timeout=0)
        ring = self.server.ring
        with self._lock:
            cutoff = self._series_cutoff
        with ring.lock:
            copies = list(ring.pending)
            copies += [c for st in list(ring.series.values()) for c in list(st.q)
                       if hasattr(c, "ready") and (cutoff is None or c.first < cutoff.get(st, 0))]
        while not self.server.closed and any(not copy.ready() for copy in copies):
            ctl._service()
            with ctl.lock:
                if (ctl.state not in (_controls.RUN_PAUSED, _controls.RUN_FINISHED)
                        or not self.route._viable()):
                    return
                from . import _managed
                managed = _managed.current()
                if managed is not None and managed.stopping:
                    return
                if not notice:
                    print("Waiting for device copies. Press CTRL+C to quit.", file=sys.stderr)
                    notice = True
                ctl.cond.wait(_controls.WAIT_POLL_S)
