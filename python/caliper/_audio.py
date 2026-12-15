"""Audio live view producer (``caliper.audio``) for wire protocol 3.2 (draft).

Audio stays off by default unless ``CALIPER_AUDIO == "1"``. Validation inspects
only host metadata (name, sample rate, rate limit, floating-point dtype, rank,
frames-first layout, and byte budget) before checking the gate. When audio is
off, ``caliper.audio()`` returns ``False`` with zero GPU synchronization, zero
host copies, zero ``torch`` imports, and zero route creation.
"""
from __future__ import annotations

import array
from dataclasses import dataclass, field
import math
import os
import sys
import time
from typing import Any

import numpy as np

from . import _env_gen, _wire
from ._net_ring import NetRing, ViewState, _run_step
from ._ring import LOCK, rate_interval

__all__ = ["audio", "audio_enabled", "AudioLatest", "AudioViewState"]


def audio_enabled() -> bool:
    """Return True when the CALIPER_AUDIO environment variable is set to '1'."""
    env_key = getattr(_env_gen, "CALIPER_AUDIO", "CALIPER_AUDIO")
    return os.environ.get(env_key) == "1"


@dataclass(eq=False)
class AudioLatest:
    """Retained latest audio clip for late subscribers on a network route."""
    seq: int
    stamp_ns: int
    data: np.ndarray              # contiguous <f4, shape (frames, channels)
    stats: np.ndarray             # contiguous <f4, shape (3,): [min, max, rms]
    stats_list: list[float]
    sample_rate: int
    stamp_steps: tuple[int | None, int]


class AudioViewState(ViewState):
    """An audio view in NetRing's registry (kind 9, sample_rate, f32 [frame, channel])."""

    def __init__(self, name: str, view_id: int, sample_rate: int, frames: int, channels: int):
        super().__init__(name, view_id, int(_wire.Kind.AUDIO))
        self.sample_rate = int(sample_rate)
        self.frames = int(frames)
        self.channels = int(channels)
        self.latest: AudioLatest | None = None

    def entry(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "kind": int(_wire.Kind.AUDIO),
            "sample_rate": self.sample_rate,
            "sources": [
                {
                    "name": "samples",
                    "dtype": "f32",
                    "dims": [
                        {"name": "frame", "size": self.frames},
                        {"name": "channel", "size": self.channels},
                    ],
                }
            ],
            "default": {},
        }


@dataclass(eq=False)
class _AudioStage:
    """Host float32 PCM and stats buffer matching NetRing's Stage attributes."""
    data: np.ndarray
    stats: np.ndarray
    aux: Any = None
    busy: bool = False


@dataclass(eq=False)
class _AudioReduced:
    """Snapshot metadata attributes consumed by _Producer and _NativeProducer."""
    stats: np.ndarray
    stats_count: int = 3
    colormap: int = 0
    flags: int = 0
    vmin: float = 0.0
    vmax: float = 1.0
    axes: list = field(default_factory=list)
    tile: dict | None = None
    points_dims: int | None = None
    label_count: int | None = None
    sample_rate: int = 0


@dataclass(eq=False)
class _AudioPending:
    """Completed CPU audio snapshot queued for network delivery."""
    group: Any
    view: str
    view_id: int
    seq: int
    stamp_ns: int
    stage: _AudioStage
    red: _AudioReduced
    kind: int
    sample_rate: int
    stamp_steps: tuple[int | None, int] | None = None
    cadence: dict | None = None
    event: Any = None
    mps: bool = False

    def ready(self) -> bool:
        return True


def _validate_name(name: Any) -> None:
    import caliper
    caliper._name_ok(name)
    if len(name.encode("utf-8")) > _wire.NAME_MAX:
        raise ValueError(
            f"invalid view name {name!r} (at most {_wire.NAME_MAX} UTF-8 bytes)"
        )


def _validate_sample_rate(sample_rate: Any) -> int:
    if not isinstance(sample_rate, int) or isinstance(sample_rate, bool):
        raise TypeError(
            f"sample_rate must be an int, got {type(sample_rate).__name__}"
        )
    if not (_wire.AUDIO_MIN_RATE_HZ <= sample_rate <= _wire.AUDIO_MAX_RATE_HZ):
        raise ValueError(
            f"sample_rate must be in {_wire.AUDIO_MIN_RATE_HZ}..{_wire.AUDIO_MAX_RATE_HZ} Hz, "
            f"got {sample_rate}"
        )
    return sample_rate


def _validate_rate(rate: Any) -> float | None:
    if rate is None:
        return None
    if isinstance(rate, bool):
        raise TypeError(f"rate must be a finite number, got {type(rate).__name__}")
    val = float(rate)
    if not math.isfinite(val):
        raise ValueError(f"rate must be finite, got {rate!r}")
    return rate_interval(val)


def _inspect_samples(samples: Any) -> tuple[bool, Any, tuple[int, ...]]:
    """Inspect samples type, floating-point dtype, and shape without device work or torch import."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and isinstance(samples, torch_mod.Tensor):
        if not samples.is_floating_point():
            raise TypeError(
                f"caliper.audio expects floating-point samples, got dtype {samples.dtype}"
            )
        _ = samples.ndim
        shape = tuple(int(d) for d in samples.shape)
        return True, samples, shape

    if isinstance(samples, np.ndarray):
        if samples.dtype.kind != "f":
            raise TypeError(
                f"caliper.audio expects floating-point samples, got dtype {samples.dtype}"
            )
        return False, samples, tuple(int(d) for d in samples.shape)

    if hasattr(samples, "__array_interface__"):
        iface = samples.__array_interface__
        dt = np.dtype(iface["typestr"])
        if dt.kind != "f":
            raise TypeError(
                f"caliper.audio expects floating-point samples, got dtype {dt}"
            )
        shape = tuple(int(d) for d in iface["shape"])
        return False, samples, shape

    if hasattr(samples, "__cuda_array_interface__") or hasattr(samples, "__dlpack__"):
        raise TypeError(
            f"caliper.audio does not support {type(samples).__name__}; pass a NumPy array or torch.Tensor"
        )

    if isinstance(samples, (list, tuple, memoryview, array.array)):
        arr = np.asarray(samples)
        if arr.dtype.kind != "f":
            raise TypeError(
                f"caliper.audio expects floating-point samples, got dtype {arr.dtype}"
            )
        return False, arr, tuple(int(d) for d in arr.shape)

    raise TypeError(
        f"caliper.audio expects a NumPy array or torch.Tensor, got {type(samples).__name__}"
    )


def _validate_shape(shape: tuple[int, ...]) -> tuple[int, int]:
    ndim = len(shape)
    if ndim not in (1, 2):
        raise ValueError(
            f"caliper.audio expects 1-D [frames] or 2-D [frames, channels] samples, got shape {shape}"
        )
    frames = shape[0]
    if frames < 1:
        raise ValueError(f"caliper.audio requires at least 1 frame, got shape {shape}")
    if ndim == 1:
        channels = 1
    else:
        channels = shape[1]
        if channels not in (1, 2):
            if frames in (1, 2) and channels > 2:
                raise ValueError(
                    f"caliper.audio expects frames-first [frames, channels] layout, "
                    f"got shape {shape}; transpose with samples.T"
                )
            raise ValueError(
                f"caliper.audio supports 1 (mono) or 2 (stereo) channels, got {channels} in shape {shape}"
            )
    nbytes = frames * channels * 4
    if nbytes > _wire.RESOURCE_MAX_BYTES:
        raise ValueError(
            f"audio payload of {nbytes} bytes ({frames} frames x {channels} ch) exceeds "
            f"the {_wire.RESOURCE_MAX_BYTES}-byte frame limit"
        )
    return frames, channels


def _stage_pcm(is_torch: bool, src: Any, frames: int, channels: int) -> tuple[np.ndarray, list[float], np.ndarray]:
    """Normalize samples to owned contiguous little-endian float32 (F, C) and check finiteness."""
    if is_torch:
        torch_mod = sys.modules["torch"]
        cpu = src.detach().to(device="cpu", dtype=torch_mod.float32).contiguous().reshape(frames, channels)
        if not bool(torch_mod.isfinite(cpu).all()):
            raise ValueError("caliper.audio samples must be finite (no NaN or Inf)")
        vmin = float(cpu.min().item())
        vmax = float(cpu.max().item())
        rms = float(torch_mod.sqrt(torch_mod.mean(cpu.to(dtype=torch_mod.float64) ** 2)).item())
        pcm = np.array(cpu.numpy(), dtype="<f4", copy=True, order="C").reshape(frames, channels)
    else:
        arr = src if isinstance(src, np.ndarray) else np.asarray(src)
        with np.errstate(over="ignore"):
            pcm = np.array(arr, dtype="<f4", copy=True, order="C").reshape(frames, channels)
        if not bool(np.isfinite(pcm).all()):
            raise ValueError("caliper.audio samples must be finite (no NaN or Inf)")
        vmin = float(pcm.min())
        vmax = float(pcm.max())
        rms = float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2)))
    stats_list = [vmin, vmax, rms]
    stats_arr = np.array(stats_list, dtype="<f4", order="C")
    return pcm, stats_list, stats_arr


def audio(name: str, samples, sample_rate: int, *, rate: float | None = None) -> bool:
    """Publish a floating-point PCM audio clip to live view `name`.

    Audio stays off by default. Set `CALIPER_AUDIO=1` in the environment to
    enable audio publication. When audio is off, this call validates host
    metadata and returns `False` with no GPU synchronization or host copy.

    Args:
        name: View name (1 to 63 UTF-8 bytes, no `##`).
        samples: 1-D `[frames]` mono or 2-D `[frames, channels]` (1 or 2 channels)
            floating-point NumPy array or `torch.Tensor`.
        sample_rate: Sample rate in Hz, an integer in `8000..192000`.
        rate: Optional publication rate limit in Hz (`0` means every call).

    Returns:
        `True` if an active network route accepted the clip, else `False`.
    """
    _validate_name(name)
    sr = _validate_sample_rate(sample_rate)
    interval = _validate_rate(rate)
    is_torch, src, shape = _inspect_samples(samples)
    frames, channels = _validate_shape(shape)

    # Condition 3: gate off before any GPU synchronization, host copy, or route creation.
    if not audio_enabled():
        return False

    pcm, stats_list, stats_arr = _stage_pcm(is_torch, src, frames, channels)

    import caliper
    routes = tuple(caliper._routes)
    net_routes = [r for r in routes if not r.closed and isinstance(getattr(r, "ring", None), NetRing)]
    if not net_routes:
        return False

    now = time.perf_counter()
    stamp_ns = time.monotonic_ns()
    step = _run_step()
    wall_ns = time.time_ns()
    steps = (step, wall_ns)
    taken = False

    with LOCK:
        for r in net_routes:
            if r.closed:
                continue
            ring: NetRing = r.ring
            iv = 0.0 if interval is None else interval
            with ring.lock:
                v = ring.views.get(name)
                if isinstance(v, AudioViewState) and iv > 0.0 and now - v.last < iv:
                    continue
                if not isinstance(v, AudioViewState):
                    ring.series.pop(name, None)
                    v = AudioViewState(name, ring._next_id, sr, frames, channels)
                    ring._next_id += 1
                    ring.views[name] = v
                    ring.views_version += 1
                elif (v.sample_rate, v.frames, v.channels) != (sr, frames, channels):
                    v.sample_rate = sr
                    v.frames = frames
                    v.channels = channels
                    ring.views_version += 1
                v.seq += 1
                v.last = now
                v.seen = now
                v.iv = iv
                v.latest = AudioLatest(
                    seq=v.seq,
                    stamp_ns=stamp_ns,
                    data=pcm,
                    stats=stats_arr,
                    stats_list=stats_list,
                    sample_rate=sr,
                    stamp_steps=steps,
                )
                groups = list(v.groups.values())
                if groups:
                    # Latest-wins per (view, group) so bursts cannot grow ring.pending unboundedly.
                    group_set = set(groups)
                    ring.pending = [
                        p for p in ring.pending
                        if not (isinstance(p, _AudioPending) and p.view == name and p.group in group_set)
                    ]
                    for g in groups:
                        stage = _AudioStage(pcm, stats_arr)
                        red = _AudioReduced(stats_arr, sample_rate=sr)
                        ring.pending.append(_AudioPending(
                            group=g,
                            view=v.name,
                            view_id=v.id,
                            seq=v.seq,
                            stamp_ns=stamp_ns,
                            stage=stage,
                            red=red,
                            kind=int(_wire.Kind.AUDIO),
                            sample_rate=sr,
                            stamp_steps=steps,
                        ))
                ring.next_due = 0.0
                ring.counters["taken"] += 1
            ring._wake()
            taken = True
    return taken
