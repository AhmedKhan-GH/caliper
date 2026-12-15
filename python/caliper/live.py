"""caliper.live: the live-session transport ("attach to app").

A training script's first show opens a LOCAL LIVE SESSION: shared GPU snapshot
memory (POSIX shm, one segment per view) plus a session file
``<data_root>/live/<pid>.json`` (pid, script, start time, views, session token,
segment names, protocol version; data_root = ``$CALIPER_DATA_DIR`` or Caliper's
app-data folder). A viewer process (``caliper-viewer``, Caliper App's
"Attach to process") lists the session files, attaches, and draws the newest
completed snapshot of each view at up to 60 fps; it can detach again. Training
never waits for it. Same user, local only, no network (caliper/live.h).

:class:`SessionTransport` implements the ``Transport`` protocol of
``caliper/_ring.py`` (attached / alloc / reading_slot / publish / remove). The
snapshot ring itself (slot choice, rate limit, GPU event polling) is
``caliper._ring.SnapshotRing``, and the public ``caliper.show`` routing lives in
``caliper/__init__.py``; this module only knows where slots live and where a
completed snapshot goes:

* ``alloc`` hands out torch tensors ALIASING a view's segment (payload, aux and
  stats regions of each slot): for MPS a kDLMetal DLPack capsule over the
  segment's MTLBuffer at the region's offset, so ``copy_`` / ``aminmax(out=)``
  run on torch's own stream straight into the shared pages (no host copy); for
  CUDA on supported Linux a kDLCUDA capsule over the mapping; for CPU a
  kDLCPU capsule over the mapping. The segment is created lazily on the
  first ``alloc`` of a view, sized from its ``ViewSpec``.
* ``publish`` writes the slot metadata (colormap, range, flags, series_total,
  points_dims, label_count, stats_count, stamp) and the publish seq.
* ``attached()`` is near-free (one atomic load and a clock read in C): True
  while a viewer's heartbeat is younger than ~1 s. With no viewer the ring takes
  no snapshot at all.
* If the viewer dies nothing blocks: ``attached()`` turns False and snapshots
  stop. If the script dies the viewer shows "session ended" and keeps what it
  received; ``close()`` (also at interpreter exit) removes the session file and
  unlinks the shm; a SIGKILLed script's leftovers are reclaimed by the next
  listing (``list_sessions``).

Not imported by ``import caliper``; ``from caliper import live`` loads it.

Naming: this glue is ``caliper.live`` (live.py), not ``caliper._live``, on
purpose. The C++ extension built from python/src/_live.cpp is
``caliper/_live.cpython-*.so``, and Python's FileFinder tries extension suffixes
before ``.py``, so a ``_live.py`` next to it would be shadowed by the .so.
"""
from __future__ import annotations

import atexit
import os
import subprocess
import sys
import threading
import time
import weakref
from dataclasses import dataclass
from pathlib import Path

from . import _env_gen
from . import _ring
from ._names_gen import PRODUCT_TITLES, PROGRAM_VIEWER

__all__ = ["SessionTransport", "list_sessions", "data_root", "viewer_executable"]


def _ext():
    from . import _live
    return _live


def _wait_for_cuda_stream(stream) -> None:
    # The only wait for CUDA work. Publisher.stop() calls it at process exit,
    # after it releases the module lock, to retire CUDA writes that are still
    # pending. Snapshot code (_ring.py, _convert.py) never calls it.
    stream.synchronize()


def data_root() -> str:
    """Return the default data root.

    Returns:
        str: `$CALIPER_DATA_DIR`, else the app-data folder of Caliper.
    """
    return _ext().data_root()


def list_sessions(data_root: str | None = None) -> list[dict]:
    """List the live sessions under `<data_root>/live`, newest first.

    Stale sessions are reclaimed, not listed. A session is stale when its process is gone.
    The call unlinks its shared memory and removes its file.

    Args:
        data_root (str | None): The data root. `None` takes [`data_root()`][caliper.live.data_root].

    Returns:
        list[dict]: One dict per session with `pid`, `alive`, `view_count`, `protocol`,
            `compatible`, `start_unix_ms`, `viewer_pid`, `session`, `script` and `path`.
    """
    return _ext().list_sessions(data_root)


def viewer_executable(path: str | None = None) -> str:
    """Return the path of the viewer executable.

    Args:
        path (str | None): The path to use. `None` takes `$CALIPER_VIEWER`, else the viewer in the
            package.

    Returns:
        str: The path of the viewer.

    Raises:
        FileNotFoundError: When the viewer does not exist at that path.
    """
    exe = path or os.environ.get(_env_gen.CALIPER_VIEWER) or \
        str(Path(__file__).parent / "bin" / "caliper-viewer")   # not resolve(): staged symlinks
    if not os.path.exists(exe):
        raise FileNotFoundError(
            f"{PRODUCT_TITLES['viewer']} ({PROGRAM_VIEWER}) not found at {exe} (set {_env_gen.CALIPER_VIEWER})")
    return exe


def _script_name() -> str:
    a = sys.argv[0] if sys.argv and sys.argv[0] else ""
    if not a or a == "-c":
        return "python -c" if a == "-c" else "python"
    return os.path.basename(a)


def _device_type(device) -> str:
    t = getattr(device, "type", None) or str(device).split(":")[0]
    if t == "cuda" and sys.platform == "linux":
        import torch
        dev = torch.device(device)
        ordinal = dev.index if dev.index is not None else torch.cuda.current_device()
        return f"cuda:{ordinal}"
    if t not in ("mps", "cpu"):
        raise ValueError(f"unsupported live slot device {device!r}")
    return t


def _dtype_name(dtype) -> str:
    import torch
    if dtype in (torch.float32, "float32"):
        return "float32"
    if dtype in (torch.uint8, "uint8"):
        return "uint8"
    raise TypeError(f"live slots are float32 or uint8, not {dtype!r}")


def _snap_flags(flags: int) -> int:
    """caliper/_ring.py FLAG_* (== CALIPER_LIVE_APPLY_*) -> CALIPER_LIVE_SNAP_*."""
    ext = _ext()
    f = 0
    if flags & _ring.FLAG_AUTO_VMIN:
        f |= ext.SNAP_AUTO_VMIN
    if flags & _ring.FLAG_AUTO_VMAX:
        f |= ext.SNAP_AUTO_VMAX
    if flags & _ring.FLAG_RAW:
        f |= ext.SNAP_RAW
    return f


@dataclass
class _View:
    name: str
    key: tuple
    segment: object
    published: int = 0


_OPEN: "weakref.WeakSet[SessionTransport]" = weakref.WeakSet()


@atexit.register
def _close_all() -> None:
    for t in list(_OPEN):
        try:
            t.close()
        except Exception:
            pass


class _ClosedClient:
    """Stand-in for the native client after close(): the transport object may
    outlive the session (the package keeps it until interpreter exit), and a
    live reference to the nanobind instance there is reported as a leak at
    shutdown. Every accessor keeps the closed semantics."""
    closed = True
    session_file = ""
    session = ""

    def attached(self) -> bool:
        return False

    def viewer(self):
        return (0, None)

    def close(self) -> None:
        pass

    def remove_view(self, segment) -> None:
        pass

    def add_view(self, *args, **kwargs):
        raise RuntimeError("caliper live session is closed")


class SessionTransport:
    """One live session of this process.

    [`caliper.session()`][caliper.session] returns it. The session is the transport of the
    snapshot ring. The caller serializes the calls, because the ring runs on the training
    thread. Only `attached()` is safe from any thread. The class also works as a context
    manager, and leaving the `with` block closes the session.

    Attributes:
        attached (Callable[[], bool]): Returns `True` while a viewer heartbeat is younger than 1 s.
            Safe from any thread.
        script (str): The script name that viewers show.
    """

    def __init__(self, client, script: str, viewer_path: str | None, data_dir: str | None):
        self._client = client
        self._token = client.session
        # The hot path: bind the C method itself (no Python frame in between).
        self.attached = client.attached
        self.script = script
        self._viewer_path = viewer_path
        self._data_dir = data_dir
        self._views: dict[str, _View] = {}
        self._ring_ref = None
        self._viewer: subprocess.Popen | None = None
        self._viewer_log = None
        self._lock = threading.Lock()
        self.opened_ns = time.monotonic_ns()
        _OPEN.add(self)

    # -- lifecycle -------------------------------------------------------------
    @classmethod
    def open(cls, auto_launch: bool = False, viewer_path: str | None = None,
             script_name: str | None = None, session: str | None = None,
             data_dir: str | None = None, viewer_args=(), viewer_log: str | None = None,
             session_file: bool = True) -> "SessionTransport":
        """Open the session: control segment + session file; with
        ``auto_launch`` also spawn ``caliper-viewer --session <token>``.

        ``session``: the token (default ``clp-<pid>-<6 hex>``). ``data_dir``: the
        session-file root (default $CALIPER_DATA_DIR or Caliper's app data).
        ``viewer_log``: None discards the viewer's stderr, "-" inherits it, a
        path writes it there."""
        try:
            ext = _ext()
        except ImportError as e:
            from . import _SessionUnavailable
            raise _SessionUnavailable("the live session extension is unavailable in this build") from e
        ptr = 0
        try:
            import torch
            if torch.backends.mps.is_available():
                # Create the segment MTLBuffers on torch's own device.
                metal_probe = torch.empty(1, device="mps")
                ptr = metal_probe.untyped_storage().data_ptr()
        except ImportError:
            pass
        script = script_name or _script_name()
        client = ext.Client(session, ptr, script, data_dir, session_file)
        t = cls(client, script, viewer_path, data_dir)
        if auto_launch:
            try:
                t.launch_viewer(args=viewer_args, log=viewer_log)
            except BaseException:
                t.close()
                raise
        return t

    @property
    def session(self) -> str:
        """The token of the session, `clp-<pid>-<6 hex>`, which `caliper-viewer --session` takes."""
        return self._token

    @property
    def session_file(self) -> str:
        """The path of the session file, or `""` when the session has no file or is closed."""
        return "" if self._client.closed else self._client.session_file

    @property
    def closed(self) -> bool:
        """`True` after `close()`."""
        return self._client.closed

    def close(self) -> None:
        """Remove the session file and unlink the shared memory.

        The call never waits for the viewer. The viewer keeps what it received and shows
        "session ended". Tensors that the session handed out keep their pages until they are
        freed.
        """
        with _ring.LOCK:
            with self._lock:
                self._views.clear()
                if not self._client.closed:
                    self._client.close()
                # Drop the native instance (and the bound C method) now.
                self._client = _ClosedClient()
                self.attached = self._client.attached
                if self._viewer_log is not None:
                    self._viewer_log.close()
                    self._viewer_log = None
            # The native close marks the session closed before it clears the
            # rows, so a reader keeps its last frame. The ring forgets its CUDA
            # views only after that. A removal before the close clears a row of
            # an open session, and a fork child cannot remove a view at all.
            ring = self._ring_ref() if self._ring_ref is not None else None
            if ring is not None:
                ring._retire_cuda_views()
            _OPEN.discard(self)

    def _bind_ring(self, ring) -> None:
        self._ring_ref = weakref.ref(ring)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- Transport (caliper/_ring.py) -------------------------------------------
    # attached() is bound per instance in __init__ (Client.attached).

    def alloc(self, name: str, spec, slot: int, role: str, shape: tuple, dtype):
        """A torch tensor aliasing one region of slot ``slot`` of view ``name``
        (role "payload" | "aux" | "stats"), on ``spec.device``. Creates the
        view's segment on first use (and recreates it if the spec changed)."""
        import torch
        dev = _device_type(spec.device)
        key = (int(spec.kind), tuple(int(d) for d in spec.shape), _dtype_name(spec.dtype), dev,
               tuple(spec.aux_shape) if spec.aux_shape else None, int(spec.slots))
        ordinal = int(dev.partition(":")[2]) if dev.startswith("cuda:") else None
        with _ring.LOCK, self._lock:
            v = self._views.get(name)
            if v is not None and v.key != key:
                self._remove_locked(name)
                v = None
            created = v is None
            if created:
                aux = int(spec.aux_shape[0]) if spec.aux_shape else 0
                seg = self._client.add_view(name, key[0], key[2], list(key[1]), key[5], aux,
                                            _cuda_ordinal=ordinal)
                v = self._views[name] = _View(name, key, seg)
            try:
                cap = v.segment.region(role, int(slot), dev, [int(d) for d in shape], _dtype_name(dtype))
                return torch.from_dlpack(cap)
            except BaseException:
                if created:
                    self._remove_locked(name)
                raise

    def _slot_generation(self, name: str):
        return self._views.get(name)

    @staticmethod
    def _cuda_source_device(value):
        if sys.platform != "linux":
            return None
        import torch
        if isinstance(value, torch.Tensor) and value.device.type == "cuda":
            return value.device
        return None

    @staticmethod
    def _supports_cuda(device) -> bool:
        # The live client queries the driver itself. The network module is not necessary.
        if sys.platform != "linux" or getattr(device, "type", None) != "cuda":
            return False
        return bool(_ext().cuda_slots_supported(int(_device_type(device).partition(":")[2])))

    def reading_slot(self, name: str) -> int:
        """The slot the viewer may still be reading, or -1. A points view can
        hold two claims for about a frame (the current snapshot and the one it
        superseded, until its last frame retired); while the client has not
        published past the current one, the superseded one is returned (the
        ring avoids the published slot anyway). :meth:`claimed_slots` gives
        both."""
        v = self._views.get(name)
        if v is None:
            return -1
        r, prev = v.segment.claims()
        if prev < 0 or prev == r:
            return r
        if r < 0:
            return prev
        p, _ = v.segment.published()
        return prev if r == p else r

    def claimed_slots(self, name: str) -> tuple:
        """Every slot of ``name`` the viewer holds (0, 1 or 2 of them)."""
        v = self._views.get(name)
        if v is None:
            return ()
        r, prev = v.segment.claims()
        return tuple(s for s in dict.fromkeys((r, prev)) if s >= 0)

    def publish(self, name: str, slot, meta) -> None:
        """Hand over a completed snapshot (its GPU writes completed). Never
        blocks. ``slot`` is a caliper._ring.Slot (or a slot index)."""
        with _ring.LOCK, self._lock:
            v = self._views.get(name)
            generation = getattr(slot, "generation", None)
            if v is None or (generation is not None and v is not generation):
                return
            idx = slot.index if hasattr(slot, "index") else int(slot)
            v.segment.publish_slot(idx, int(meta.stamp_ns), int(meta.colormap), _snap_flags(int(meta.flags)),
                                   float(meta.vmin), float(meta.vmax), int(meta.series_total),
                                   int(meta.points_dims), int(meta.label_count), int(meta.stats_count))
            v.published += 1

    def remove(self, name: str) -> None:
        """Drop the view: its table row and shm name go now; the pages live on
        while the viewer's mapping or a tensor from alloc() holds them."""
        with _ring.LOCK, self._lock:
            self._remove_locked(name)

    def _remove_locked(self, name: str) -> None:
        v = self._views.pop(name, None)
        if v is not None and not self._client.closed:
            self._client.remove_view(v.segment)

    def count_drop(self, name: str) -> None:
        """Count a snapshot the ring dropped for want of a free slot (shown by
        the viewer as dropped@client)."""
        v = self._views.get(name)
        if v is not None:
            v.segment.count_drop()

    # -- the viewer process ----------------------------------------------------------
    def launch_viewer(self, exit_after: float | None = None, args=(), log: str | None = None
                      ) -> subprocess.Popen:
        """Spawn `caliper-viewer --session <token>` in its own process session.

        A Ctrl-C in the terminal of the script does not close the viewer. It attaches at once
        and outlives the script.

        Args:
            exit_after (float | None): Seconds after which the viewer exits. `None` or 0 leaves it
                open.
            args (Sequence[str]): Extra command-line arguments for the viewer.
            log (str | None): `None` discards the stderr of the viewer, `"-"` inherits it, and a
                path writes it there.

        Returns:
            subprocess.Popen: The process of the viewer.

        Raises:
            FileNotFoundError: When the viewer executable does not exist.
        """
        exe = viewer_executable(self._viewer_path)
        cmd = [exe, "--session", self.session]
        if self._data_dir:
            cmd += ["--data-dir", self._data_dir]
        if exit_after:
            cmd += ["--exit-after", str(exit_after)]
        cmd += [str(a) for a in args]
        stderr = subprocess.DEVNULL
        if log == "-":
            stderr = None
        elif log:
            if self._viewer_log is not None:
                self._viewer_log.close()
            self._viewer_log = open(log, "w")
            stderr = self._viewer_log
        self._viewer = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                        stderr=stderr, start_new_session=True)
        return self._viewer

    @property
    def viewer(self) -> subprocess.Popen | None:
        """The `Popen` of the spawned viewer, or `None` when none was spawned."""
        return self._viewer

    def viewer_alive(self) -> bool:
        """Tell whether the viewer runs.

        Returns:
            bool: `True` if the spawned viewer runs. Without a spawned viewer, whether a viewer is
                attached.
        """
        if self._viewer is not None:
            return self._viewer.poll() is None
        return bool(self.attached())

    def wait_viewer(self, timeout: float | None = None) -> bool:
        """Wait until the viewer is gone.

        The viewer is gone when the spawned process has exited. With none spawned, it is gone
        when the heartbeat has stopped.

        Args:
            timeout (float | None): Seconds to wait at most. `None` waits without a limit.

        Returns:
            bool: `True` if the viewer is gone.
        """
        if self._viewer is not None:
            try:
                self._viewer.wait(timeout)
                return True
            except subprocess.TimeoutExpired:
                return False
        end = None if timeout is None else time.monotonic() + timeout
        while self.attached():
            if end is not None and time.monotonic() >= end:
                return False
            time.sleep(0.05)
        return True

    def wait_attached(self, timeout: float = 10.0) -> bool:
        """Wait for a viewer heartbeat.

        The wait ends early when the spawned viewer has exited.

        Args:
            timeout (float): Seconds to wait at most.

        Returns:
            bool: `True` if a viewer is attached.
        """
        end = time.monotonic() + timeout
        while not self.attached():
            if time.monotonic() >= end or (self._viewer is not None and self._viewer.poll() is not None):
                return False
            time.sleep(0.01)
        return True

    # -- telemetry -------------------------------------------------------------------
    def stats(self) -> dict:
        """Return the state of the session.

        The result has the session token, the session file, the script, whether a viewer is
        attached, the viewer pid and the heartbeat age. Under `views`, each view has its publish
        and claim counters.

        Returns:
            dict: The state of the session.
        """
        closed = self._client.closed
        pid, age = (0, None) if closed else self._client.viewer()
        out = {"session": self.session, "session_file": self.session_file, "script": self.script,
               "closed": closed, "attached": bool(self.attached()),
               "viewer_pid": pid, "viewer_heartbeat_age_s": age,
               "spawned_viewer_pid": self._viewer.pid if self._viewer is not None else None,
               "spawned_viewer_running": self._viewer is not None and self._viewer.poll() is None,
               "views": {}}
        for name, v in list(self._views.items()):
            info = v.segment.info()
            out["views"][name] = {
                "kind": info["kind"], "published": v.published, "seq": info["seq"],
                "published_slot": info["published_slot"],
                "viewer_reading_slot": info["viewer_reading_slot"],
                "viewer_prev_slot": info["viewer_prev_slot"],
                "dropped_client": info["dropped_client"], "viewer_seq": info["viewer_seq"],
                "viewer_skipped": info["skipped_viewer"], "segment": info["segment"],
                "segment_bytes": info["segment_bytes"]}
        return out

    def segment(self, name: str):
        """The _live.Segment of a view (diagnostics, tests), or None."""
        v = self._views.get(name)
        return v.segment if v is not None else None
