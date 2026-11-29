"""Unit tests for machine-derived memory budgets and OS memory pressure."""
import subprocess
import sys

import pytest
import torch

import caliper._dataview as dataview
import caliper._machine_budget as budget
import caliper._memory_pressure as pressure
from caliper import _ring
from caliper._convert import plan_show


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
    assert budget.parse_cgroup_memory_max("0\n") is None
    assert budget.parse_cgroup_memory_max("-1\n") is None
    assert budget.parse_cgroup_memory_max("garbage") is None

    monkeypatch.setattr(
        budget.os,
        "sysconf",
        lambda name: 16_777_216 if name == "SC_PHYS_PAGES" else 4096,
    )
    host_64g = 16_777_216 * 4096
    assert budget.physical_ram_bytes(platform="linux", cgroup_max_text="max\n") == host_64g
    assert budget.physical_ram_bytes(platform="linux", cgroup_max_text=f"{4 << 30}\n") == 4 << 30
    assert budget.physical_ram_bytes(platform="linux", cgroup_max_text=f"{128 << 30}\n") == host_64g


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


def test_parse_linux_psi_memory_and_tracker():
    normal_psi = (
        "some avg10=0.00 avg60=0.00 avg300=0.00 total=100\n"
        "full avg10=0.00 avg60=0.00 avg300=0.00 total=50\n"
    )
    warn_psi_avg = (
        "some avg10=1.25 avg60=0.50 avg300=0.10 total=100\n"
        "full avg10=0.00 avg60=0.00 avg300=0.00 total=50\n"
    )
    crit_psi_avg = (
        "some avg10=4.00 avg60=1.00 avg300=0.20 total=100\n"
        "full avg10=0.50 avg60=0.10 avg300=0.05 total=50\n"
    )
    assert pressure.parse_linux_psi_memory(normal_psi) is pressure.PressureLevel.NORMAL
    assert pressure.parse_linux_psi_memory(warn_psi_avg) is pressure.PressureLevel.WARNING
    assert pressure.parse_linux_psi_memory(crit_psi_avg) is pressure.PressureLevel.CRITICAL

    psi_seq = iter([
        normal_psi,
        "some avg10=0.00 avg60=0.00 avg300=0.00 total=250\n"
        "full avg10=0.00 avg60=0.00 avg300=0.00 total=50\n",
        "some avg10=0.00 avg60=0.00 avg300=0.00 total=250\n"
        "full avg10=0.00 avg60=0.00 avg300=0.00 total=50\n",
        "some avg10=0.00 avg60=0.00 avg300=0.00 total=300\n"
        "full avg10=0.00 avg60=0.00 avg300=0.00 total=80\n",
        "some avg10=0.00 avg60=0.00 avg300=0.00 total=300\n"
        "full avg10=0.00 avg60=0.00 avg300=0.00 total=80\n",
        "some avg10=0.00 avg60=0.00 avg300=0.00 total=300\n"
        "full avg10=0.00 avg60=0.00 avg300=0.00 total=80\n",
    ])
    ev_seq = iter([
        "low 0\nhigh 0\nmax 0\noom 0\noom_kill 0\n",
        "low 0\nhigh 0\nmax 0\noom 0\noom_kill 0\n",
        "low 0\nhigh 1\nmax 0\noom 0\noom_kill 0\n",
        "low 0\nhigh 1\nmax 0\noom 0\noom_kill 0\n",
        "low 0\nhigh 1\nmax 0\noom 0\noom_kill 1\n",
        "low 0\nhigh 1\nmax 0\noom 0\noom_kill 1\n",
    ])
    tracker = pressure.LinuxPressureTracker(
        psi_reader=lambda: next(psi_seq),
        events_reader=lambda: next(ev_seq),
    )
    levels = [tracker.sample() for _ in range(6)]
    assert levels == [
        pressure.PressureLevel.NORMAL,    # initial baseline
        pressure.PressureLevel.WARNING,   # some total grew
        pressure.PressureLevel.WARNING,   # cgroup high grew
        pressure.PressureLevel.CRITICAL,  # full total grew
        pressure.PressureLevel.CRITICAL,  # cgroup oom_kill grew
        pressure.PressureLevel.NORMAL,    # steady counters
    ]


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


def test_snapshot_ring_drops_frames_under_warning_pressure(monkeypatch):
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
