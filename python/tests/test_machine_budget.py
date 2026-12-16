"""Unit tests for machine-derived memory budgets and OS memory pressure."""
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import caliper._dataview as dataview
import caliper._machine_budget as budget
import caliper._memory_pressure as pressure
from caliper import _ring
from caliper._convert import plan_show


def test_cuda_capabilities_use_selected_ordinal_and_keep_decisions_separate(monkeypatch):
    calls = []

    def query(ordinal):
        calls.append(ordinal)
        return {0: (True, False), 1: (False, True)}.get(ordinal, (False, False))

    monkeypatch.setattr(budget.sys, "platform", "linux")
    monkeypatch.setitem(sys.modules, "caliper._netio", SimpleNamespace(_cuda_device_capabilities=query))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    assert budget._cuda_device_capabilities("cuda") == (False, True)
    assert budget._cuda_device_capabilities(torch.device("cuda:0")) == (True, False)
    assert budget._cuda_device_capabilities("cuda:2") == (False, False)
    assert budget._cuda_device_capabilities("cuda:-1") == (False, False)
    assert budget._cuda_device_capabilities("cpu") == (False, False)
    assert calls == [1, 0, 2]

    monkeypatch.delenv("CALIPER_INTERP_MEMORY_BUDGET", raising=False)
    monkeypatch.setenv("CALIPER_GPU_MEMORY_BYTES", "24GiB")
    assert budget.detect_machine_info(device="cuda:1").cuda_shared_physical_memory
    assert budget.detect_machine_info(device="cuda:1").cuda_total_bytes == 24 << 30
    assert budget.interp_memory_budget_bytes("cuda:1", ram_bytes=8 << 30) == int(0.8 * (8 << 30))
    assert budget.interp_memory_budget_bytes("cuda:0", ram_bytes=8 << 30) == 24 << 30

    monkeypatch.setitem(sys.modules, "caliper._netio", None)
    assert budget._cuda_device_capabilities("cuda:1") == (False, False)


def test_first_bare_cuda_budget_uses_current_device(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("CALIPER_MACHINE_RAM_BYTES", "8GiB")
    monkeypatch.delenv("CALIPER_INTERP_MEMORY_BUDGET", raising=False)
    monkeypatch.delenv("CALIPER_GPU_MEMORY_BYTES", raising=False)
    monkeypatch.setitem(sys.modules, "caliper._netio", SimpleNamespace(
        _cuda_device_capabilities=lambda ordinal: (False, ordinal == 1),
    ))
    # Make Torch importable without loading a second copy of the real extension.
    (tmp_path / "torch.py").write_text(
        "from types import SimpleNamespace\n"
        "cuda = SimpleNamespace(current_device=lambda: 1, is_available=lambda: True,\n"
        "    get_device_properties=lambda device: SimpleNamespace(total_memory=24 << 30))\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "torch")
    assert not budget.detect_machine_info().cuda_shared_physical_memory
    assert "torch" not in sys.modules
    for _ in range(2):
        assert budget.interp_memory_budget_bytes("cuda") == int(0.8 * (8 << 30))
    assert budget.detect_machine_info(device="cuda").cuda_total_bytes == 24 << 30


def test_linux_available_memory_uses_memavailable_and_ancestor_room(monkeypatch):
    data = {
        "/proc/meminfo": "MemFree: 1 kB\nMemAvailable: 20 kB\nSwapFree: 999 kB\n",
        "/proc/self/cgroup": "0::/test/child\n",
        "/sys/fs/cgroup/test/child/memory.max": "max\n",
        "/sys/fs/cgroup/test/memory.max": "12000\n",
        "/sys/fs/cgroup/test/memory.current": "10000\n",
        "/sys/fs/cgroup/memory.max": "13000\n",
        "/sys/fs/cgroup/memory.current": "12500\n",
    }

    def read(path, **_kwargs):
        try:
            return data[str(path)]
        except KeyError:
            raise FileNotFoundError(path) from None

    monkeypatch.setattr(Path, "read_text", read)
    assert budget._linux_cgroup_memory_max() == 12000
    assert budget._linux_available_memory_bytes() == 500
    data["/sys/fs/cgroup/memory.current"] = "bad"
    assert budget._linux_available_memory_bytes() == 2000
    data["/sys/fs/cgroup/test/memory.current"] = "12001"
    assert budget._linux_available_memory_bytes() == 0
    data["/sys/fs/cgroup/test/memory.current"] = "bad"
    assert budget._linux_available_memory_bytes() == 20 * 1024
    data["/proc/meminfo"] = "MemAvailable: 0 kB"
    assert budget._linux_available_memory_bytes() == 0
    for text in ("MemFree: 30 kB", "MemAvailable: -1 kB", "MemAvailable: 1 MB", "MemAvailable:"):
        data["/proc/meminfo"] = text
        assert budget._linux_available_memory_bytes() is None
    del data["/proc/meminfo"]
    assert budget._linux_available_memory_bytes() is None
    data["/sys/fs/cgroup/test/memory.current"] = "11999"
    assert budget._linux_available_memory_bytes() == 1
    data["/proc/meminfo"] = "MemAvailable: 20 kB"
    data["/sys/fs/cgroup/test/child/memory.max"] = "0"
    assert budget._linux_cgroup_memory_max() == 0
    assert budget._linux_available_memory_bytes() == 0
    data["/sys/fs/cgroup/test/child/memory.current"] = "0"
    assert budget._linux_available_memory_bytes() == 0


def test_zero_leaf_cgroup_cap_leaves_no_shared_room(monkeypatch):
    data = {
        "/proc/meminfo": "MemAvailable: 20 kB\n",
        "/proc/self/cgroup": "0::/test/child\n",
        "/sys/fs/cgroup/test/child/memory.max": "0\n",
        "/sys/fs/cgroup/test/child/memory.current": "0\n",
        "/sys/fs/cgroup/test/memory.max": "max\n",
    }

    def read(path, **_kwargs):
        try:
            return data[str(path)]
        except KeyError:
            raise FileNotFoundError(path) from None

    monkeypatch.setattr(Path, "read_text", read)
    assert budget._linux_available_memory_bytes() == 0


def test_parse_byte_size_valid_and_invalid():
    assert budget.parse_byte_size("1") == 1
    assert budget.parse_byte_size("1024") == 1024
    assert budget.parse_byte_size("1024 B") == 1024
    assert budget.parse_byte_size("10kb") == 10_000
    assert budget.parse_byte_size("2.5 MB") == 2_500_000
    assert budget.parse_byte_size("1.5 gb") == 1_500_000_000
    assert budget.parse_byte_size("2 TB") == 2_000_000_000_000
    assert budget.parse_byte_size("4 KiB") == 4 << 10
    assert budget.parse_byte_size("512mib") == 512 << 20
    assert budget.parse_byte_size("1.5 GiB") == (3 << 29)
    assert budget.parse_byte_size("2 TiB") == 2 << 40
    assert budget.parse_byte_size("  64 MiB  ") == 64 << 20

    for bad in (
        "",
        "   ",
        "0",
        "0 B",
        "0 MiB",
        "-1",
        "-10 GiB",
        "nan",
        "inf",
        "-inf",
        "10 XB",
        "10 K",
        "abc",
        "1.2.3 GB",
        True,
        False,
        float("nan"),
        float("inf"),
        0,
        -5,
    ):
        with pytest.raises(ValueError):
            budget.parse_byte_size(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("rule", "fn"),
    [
        (budget.HISTORY_BUDGET_RULE, budget.history_budget_bytes),
        (budget.WS_QUEUE_BUDGET_RULE, budget.ws_queue_budget_bytes),
        (budget.HUB_QUEUE_BUDGET_RULE, budget.hub_queue_budget_bytes),
        (budget.HUB_RETAINED_BUDGET_RULE, budget.hub_retained_budget_bytes),
        (budget.CONTROL_QUEUE_BUDGET_RULE, budget.control_queue_bytes),
        (budget.KEEP_BUDGET_RULE, budget.keep_bytes),
        (budget.PROGRAM_OUTPUT_BUDGET_RULE, budget.program_output_bytes),
    ],
)
def test_ram_share_rules_scale_without_upper_ceiling(monkeypatch, rule, fn):
    monkeypatch.delenv(rule.env_var, raising=False)
    for ram_gib in (0, 8, 64, 512):
        ram = ram_gib << 30
        expected = max(rule.floor_bytes, int(ram * rule.share))
        assert budget.derive_ram_share(rule, ram) == expected
        assert budget.resolve_ram_budget(rule, ram_bytes=ram) == expected
        assert fn(ram_bytes=ram) == expected

    # Floor applies at 0 and 8 GiB; 64 GiB and 512 GiB scale linearly with no cap.
    assert budget.derive_ram_share(rule, 0) == rule.floor_bytes
    assert budget.derive_ram_share(rule, 8 << 30) == rule.floor_bytes
    assert budget.derive_ram_share(rule, 512 << 30) == int((512 << 30) * rule.share)
    assert budget.derive_ram_share(rule, 512 << 30) > budget.derive_ram_share(rule, 64 << 30)


def test_resolve_ram_budget_env_override_and_invalid_fallback(monkeypatch, capsys):
    rule = budget.CONTROL_QUEUE_BUDGET_RULE
    monkeypatch.setenv(rule.env_var, "128 MiB")
    assert budget.resolve_ram_budget(rule, ram_bytes=64 << 30) == 128 << 20

    monkeypatch.setenv(rule.env_var, "not-a-size")
    resolved = budget.resolve_ram_budget(rule, ram_bytes=64 << 30)
    assert resolved == int((64 << 30) * rule.share)
    err_lines = capsys.readouterr().err.strip().splitlines()
    assert len(err_lines) == 1
    assert "[budget] ignoring" in err_lines[0]
    assert rule.env_var in err_lines[0]


def test_parse_cgroup_memory_max_and_linux_ram_cap(monkeypatch):
    monkeypatch.delenv("CALIPER_MACHINE_RAM_BYTES", raising=False)
    assert budget.parse_cgroup_memory_max("max\n") is None
    assert budget.parse_cgroup_memory_max("MAX") is None
    assert budget.parse_cgroup_memory_max("4294967296\n") == 4294967296
    assert budget.parse_cgroup_memory_max("0\n") == 0
    assert budget.parse_cgroup_memory_max("-1\n") is None
    assert budget.parse_cgroup_memory_max("garbage") is None

    monkeypatch.setattr(
        budget.os,
        "sysconf",
        lambda name: 16_777_216 if name == "SC_PHYS_PAGES" else 4096,
        raising=False,
    )
    host_64g = 16_777_216 * 4096
    assert budget.physical_ram_bytes(platform="linux", cgroup_max_text="max\n") == host_64g
    assert budget.physical_ram_bytes(platform="linux", cgroup_max_text="0\n") == 0
    assert budget.physical_ram_bytes(platform="linux", cgroup_max_text=f"{4 << 30}\n") == 4 << 30
    assert budget.physical_ram_bytes(platform="linux", cgroup_max_text=f"{128 << 30}\n") == host_64g

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("CALIPER_INTERP_MEMORY_BUDGET", raising=False)
    monkeypatch.setattr(budget.os, "sysconf", lambda name: -1)
    monkeypatch.setattr(budget, "_psutil_physical_ram_bytes", lambda: 0)
    monkeypatch.setattr(budget, "_linux_cgroup_dirs", lambda: ())
    assert budget.interp_host_budget_bytes() == 1 << 30
    assert budget.interp_host_budget_bytes(0) == 0


def test_machine_ram_and_gpu_env_overrides(monkeypatch, capsys):
    monkeypatch.setenv("CALIPER_MACHINE_RAM_BYTES", "256 GiB")
    assert budget.physical_ram_bytes() == 256 << 30

    monkeypatch.setenv("CALIPER_MACHINE_RAM_BYTES", "bad")
    live_ram = budget.physical_ram_bytes()
    assert live_ram > 0
    assert "[budget] ignoring" in capsys.readouterr().err

    monkeypatch.setenv("CALIPER_GPU_MEMORY_BYTES", "48 GiB")
    assert budget.gpu_memory_bytes("mps") == 48 << 30
    assert budget.gpu_memory_bytes("cuda") == 48 << 30


def test_linux_cgroup_counters_and_some_stall_keep_independent_baselines():
    normal, warning, critical = pressure.PressureLevel
    tracker = pressure.LinuxPressureTracker(clock=lambda: 0.0)
    assert tracker.sample("some total=100", "high 10\nmax 40") is normal
    assert tracker.sample("some total=101\nfull total=90", "high 10\nmax 40") is warning
    assert tracker.sample("some total=101\nfull total=91", "high 10\nmax 40") is normal
    assert tracker.sample("", "high 11\nmax 40") is warning
    assert tracker.sample("", "high 11\nmax 40\noom 4") is normal
    assert tracker.sample("", "max 41\noom 4") is critical
    assert tracker.sample("", "max 41\noom 5\noom_kill 2") is critical
    assert tracker.sample("", "high 12\noom_kill 3") is critical
    assert tracker.sample("", "high -1\nmax bad") is normal
    assert tracker.sample("", "high 12\nmax 41") is normal
    assert tracker.sample("", "max 2") is normal
    assert tracker.sample("", "max 3") is critical

    event = [("first", "max 50")]
    tracker = pressure.LinuxPressureTracker(psi_reader=lambda: None, events_reader=lambda: event[0])
    assert tracker.sample() is normal
    event[0] = ("second", "max 100")
    assert tracker.sample() is normal
    event[0] = ("second", "max 101")
    assert tracker.sample() is critical


def test_linux_psi_read_and_sample_require_continuous_monotonic_pressure(monkeypatch):
    normal, warning, critical = pressure.PressureLevel
    now = [0.0]
    high = "some avg10=61.0\nfull avg10=60.01 total=1000000000"
    psi = ["some avg10=5.0\nfull avg10=2.11 total=1000000000"]
    tracker = pressure.LinuxPressureTracker(
        psi_reader=lambda: psi[0], events_reader=lambda: None, clock=lambda: now[0],
    )
    monkeypatch.setattr(pressure.sys, "platform", "linux")
    monkeypatch.setattr(pressure, "_DEFAULT_LINUX_TRACKER", tracker)
    monkeypatch.setattr(pressure, "_LAST_OS_TIME", -float("inf"))
    monkeypatch.setattr(pressure, "_LAST_OS_LEVEL", normal)
    monkeypatch.setattr(pressure, "_LAST_SHRINK_TIME", -float("inf"))
    monkeypatch.setattr(pressure, "shrink_caches_for_pressure", lambda: None)
    monkeypatch.delenv("CALIPER_MEMORY_PRESSURE_OVERRIDE", raising=False)

    assert pressure.parse_linux_psi_memory(psi[0]) is warning
    assert pressure.parse_linux_psi_memory(high) is warning
    assert pressure.read_pressure() is warning
    psi[0] = high
    for tick in range(60):
        now[0] = tick / 2
        assert pressure.read_pressure() is warning
    now[0] = 30.0
    assert pressure.sample_pressure() is critical
    assert pressure.current_pressure(max_age=float("inf")) is critical
    with monkeypatch.context() as patch:
        patch.setenv("CALIPER_MEMORY_PRESSURE_OVERRIDE", "normal")
        assert pressure.read_pressure() is normal
        assert pressure.current_pressure() is normal

    psi[0] = "some avg10=60.0\nfull avg10=60.0"
    assert pressure.sample_pressure() is warning
    psi[0] = high
    now[0] = 60.0
    assert pressure.read_pressure() is warning
    for tick in range(62, 90):
        now[0] = float(tick)
        assert pressure.read_pressure() is warning
    now[0] = 90.0
    assert pressure.read_pressure() is critical

    for invalid in (None, "", "full total=1000000000", "full avg10=nan",
                    "full avg10=inf", "full avg10=101", "full avg10=-1"):
        psi[0] = invalid
        assert pressure.read_pressure() is normal
        psi[0] = high
        start = now[0]
        for tick in range(30):
            now[0] = start + tick
            assert pressure.read_pressure() is warning
        now[0] = start + 30
        assert pressure.read_pressure() is critical

    for bad_time in (now[0] - 1.0, float("nan"), -1.0):
        now[0] = bad_time
        assert pressure.read_pressure() is warning
    now[0] = 20000.0
    assert pressure.read_pressure() is warning


@pytest.mark.parametrize(("first_total", "last_total", "expected"), [
    (100_000_000, 117_200_000, pressure.PressureLevel.WARNING),
    (100_000_000, 118_000_000, pressure.PressureLevel.WARNING),
    (100_000_000, 99_000_000, pressure.PressureLevel.WARNING),
    (100_000_000, None, pressure.PressureLevel.WARNING),
    (None, 118_300_000, pressure.PressureLevel.WARNING),
    (0, 18_300_000, pressure.PressureLevel.CRITICAL),
])
def test_linux_psi_sparse_samples_require_stall_time(first_total, last_total, expected):
    now = [0.0]
    tracker = pressure.LinuxPressureTracker(clock=lambda: now[0])
    high = "some avg10=70.00\nfull avg10=61.00"
    first = high if first_total is None else f"{high} total={first_total}"
    last = high if last_total is None else f"{high} total={last_total}"

    assert tracker.sample(first, "") is pressure.PressureLevel.WARNING
    now[0] = 30.0
    assert tracker.sample(last, "") is expected


@pytest.mark.parametrize(("first_poll", "expected"), [
    (2.0, pressure.PressureLevel.CRITICAL),
    (15.0, pressure.PressureLevel.WARNING),
])
def test_linux_psi_background_samples_bridge_sparse_foreground_checks(monkeypatch, first_poll, expected):
    normal, warning, critical = pressure.PressureLevel
    now = [0.0]
    tracks = []
    high = "some avg10=61.0\nfull avg10=60.01"
    events = ["max 3"]

    def read_psi():
        return high if now[0] <= 30.0 else "full avg10=60.0"

    tracker = pressure.LinuxPressureTracker(
        psi_reader=read_psi, events_reader=lambda: events[0],
        clock=lambda: now[0], _poll_live=True,
    )
    monkeypatch.setattr(
        pressure.threading, "Thread",
        lambda *, target, daemon: SimpleNamespace(start=lambda: tracks.append(target)),
    )

    def advance(interval):
        # Resume normal polling after a delay. A gap beyond avg10 needs total.
        now[0] += first_poll if now[0] == 0.0 else interval
        if now[0] == 30.0:
            assert tracker.sample(high, "max 3") is expected

    monkeypatch.setattr(pressure.time, "sleep", advance)
    assert tracker.sample(high) is warning
    assert len(tracks) == 1
    tracks[0]()
    assert now[0] == 30.5
    events[0] = "max 4"
    assert tracker.sample("full avg10=0.0") is critical
    assert tracker.sample("full avg10=0.0") is normal
    assert not tracker._polling


def test_windows_pressure_tracker_sequence():
    seq = iter([False, True, True, True, False, True])
    tracker = pressure.WindowsPressureTracker(query_fn=lambda: next(seq))
    levels = [tracker.sample() for _ in range(6)]
    assert levels == [
        pressure.PressureLevel.NORMAL,
        pressure.PressureLevel.WARNING,
        pressure.PressureLevel.CRITICAL,
        pressure.PressureLevel.CRITICAL,
        pressure.PressureLevel.NORMAL,
        pressure.PressureLevel.WARNING,
    ]


def test_macos_vm_pressure_level_and_override(monkeypatch, capsys):
    assert pressure.parse_macos_vm_pressure_level(1) is pressure.PressureLevel.NORMAL
    assert pressure.parse_macos_vm_pressure_level(2) is pressure.PressureLevel.WARNING
    assert pressure.parse_macos_vm_pressure_level(4) is pressure.PressureLevel.CRITICAL

    live = pressure.macos_vm_pressure_level()
    assert isinstance(live, pressure.PressureLevel)
    assert live.label in ("normal", "warning", "critical")

    for name, expected in (
        ("normal", pressure.PressureLevel.NORMAL),
        ("warning", pressure.PressureLevel.WARNING),
        ("CRITICAL", pressure.PressureLevel.CRITICAL),
    ):
        monkeypatch.setenv("CALIPER_MEMORY_PRESSURE_OVERRIDE", name)
        assert pressure.sample_pressure() is expected

    monkeypatch.setenv("CALIPER_MEMORY_PRESSURE_OVERRIDE", "not-valid")
    assert isinstance(pressure.read_pressure(), pressure.PressureLevel)
    assert "[pressure] ignoring invalid" in capsys.readouterr().err


def test_warning_handler_clears_dataview_cache_and_isolates_errors(monkeypatch):
    with dataview._INDEX_LOCK:
        dataview._INDEX_CACHE[("test", 1, 2, "cpu")] = torch.arange(4)
        assert dataview._INDEX_CACHE

    called = []

    def bad_handler():
        raise RuntimeError("boom")

    unreg_bad = pressure.register_warning_handler(bad_handler)
    unreg_ok = pressure.register_warning_handler(lambda: called.append("ok"))
    try:
        monkeypatch.setenv("CALIPER_MEMORY_PRESSURE_OVERRIDE", "warning")
        assert pressure.sample_pressure() is pressure.PressureLevel.WARNING
        with dataview._INDEX_LOCK:
            assert len(dataview._INDEX_CACHE) == 0
        assert called == ["ok"]
    finally:
        unreg_bad()
        unreg_ok()


def test_snapshot_ring_sheds_warning_frames_and_keeps_measured_linux_transient(monkeypatch):
    class FakeTransport:
        def __init__(self):
            self.published = []
            self.drops = []

        def attached(self):
            return True

        def alloc(self, name, spec, slot, role, shape, dtype):
            return torch.zeros(shape, dtype=dtype, device=spec.device)

        def reading_slot(self, name):
            return -1

        def publish(self, name, slot, meta):
            self.published.append((name, meta.seq))

        def remove(self, name):
            pass

        def count_drop(self, name):
            self.drops.append(name)

    tr = FakeTransport()
    ring = _ring.SnapshotRing(tr, rate=0)
    plan = plan_show(torch.ones(4, 4), 0, 0.0, 1.0)
    try:
        monkeypatch.setenv("CALIPER_MEMORY_PRESSURE_OVERRIDE", "normal")
        assert ring.take("hm", plan, 1.0) is True
        assert len(tr.published) == 1

        monkeypatch.setenv("CALIPER_MEMORY_PRESSURE_OVERRIDE", "warning")
        assert ring.take("hm", plan, 2.0) is False
        assert len(tr.published) == 1
        assert ring.counters["pressure_dropped"] >= 1
        assert tr.drops == ["hm"]
        # Under sustained warning pressure, alternating frames still publish
        # rather than starving the viewer completely.
        assert ring.take("hm", plan, 2.5) is True
        assert len(tr.published) == 2

        # Under critical pressure, all frames are dropped.
        monkeypatch.setenv("CALIPER_MEMORY_PRESSURE_OVERRIDE", "critical")
        assert ring.take("hm", plan, 2.7) is False
        assert ring.take("hm", plan, 2.8) is False
        assert len(tr.published) == 2

        monkeypatch.setenv("CALIPER_MEMORY_PRESSURE_OVERRIDE", "normal")
        assert ring.take("hm", plan, 3.0) is True
        assert len(tr.published) == 3

        # The recorded 2.11% full sample must allow snapshot delivery.
        monkeypatch.delenv("CALIPER_MEMORY_PRESSURE_OVERRIDE")
        tracker = pressure.LinuxPressureTracker(
            psi_reader=lambda: "some avg10=5.0\nfull avg10=2.11 total=421000",
            events_reader=lambda: None,
        )
        monkeypatch.setattr(_ring, "current_pressure", lambda: pressure.read_pressure(tracker=tracker))
        ring.take("hm", plan, 3.5)
        ring.take("hm", plan, 4.0)
        assert len(tr.published) == 4
    finally:
        ring.close()


def test_net_and_managed_use_machine_derived_budgets():
    import caliper._managed as managed
    import caliper._net as net

    assert net.MAX_CONTROL_BYTES >= budget.CONTROL_QUEUE_BUDGET_RULE.floor_bytes
    assert net.MAX_CONTROL_BYTES == budget.control_queue_bytes()
    assert managed.KEEP_BYTES >= budget.KEEP_BUDGET_RULE.floor_bytes
    assert managed.KEEP_BYTES == budget.keep_bytes()


def test_budget_and_pressure_imports_stay_torch_free():
    code = (
        "import sys, caliper, caliper._machine_budget as b, caliper._memory_pressure as p; "
        "assert b.physical_ram_bytes() > 0; "
        "assert b.gpu_memory_bytes() >= 0; "
        "assert 'caliper._netio' not in sys.modules; "
        "assert len(b._cuda_device_capabilities('cuda:0')) == 2; "
        "assert isinstance(p.macos_vm_pressure_level(), p.PressureLevel); "
        "print('torch' in sys.modules, 'caliper._native' in sys.modules)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "False False"
