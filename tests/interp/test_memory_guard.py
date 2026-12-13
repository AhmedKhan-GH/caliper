"""Unit tests for machine-derived MemoryGuard budgets and OS pressure handling."""
import json
from types import SimpleNamespace

import pytest
import torch

from caliper import _machine_budget
from caliper.interp import _memory
from caliper._memory_pressure import PressureLevel, register_warning_handler
from caliper.interp._backend import make_tiny_backend
from caliper.interp._index import FeatureIndex, build_index
from caliper.interp._memory import BudgetMemory, CleanStop, MemoryGuard


def test_forced_checks_cache_normal_pressure_but_refresh_allocation():
    now = [0]
    calls = []
    reads = []
    footprint = [0]

    def pressure():
        calls.append(now[0])
        return PressureLevel.NORMAL

    def process():
        reads.append(now[0])
        return footprint[0]

    guard = MemoryGuard(
        1, "cpu", clock=lambda: now[0], pressure=pressure,
        resident=lambda: 0, footprint=process, peak=lambda: 0, driver=lambda: 0,
    )
    for tick in (0, 1, 2, 14):
        now[0] = tick
        guard.check("batch")
    assert calls == [0]
    assert reads == [0, 1, 2, 14]
    now[0] = 15
    guard.check("next sample")
    assert calls == [0, 15]
    footprint[0] = 1_000_000_001
    now[0] = 16
    with pytest.raises(CleanStop, match="memory limit"):
        guard.check("allocation")
    assert calls == [0, 15]
    assert reads[-1] == 16


def test_warning_shrinks_caches_without_stopping_and_resamples():
    samples = iter([
        PressureLevel.WARNING,
        PressureLevel.WARNING,
        PressureLevel.WARNING,
        PressureLevel.NORMAL,
        PressureLevel.NORMAL,
    ])
    now = [0]
    calls = []
    shrinks = []
    unregister = register_warning_handler(lambda: shrinks.append(now[0]))
    try:
        def pressure():
            calls.append(now[0])
            return next(samples)

        guard = MemoryGuard(
            1, "cpu", clock=lambda: now[0], pressure=pressure,
            resident=lambda: 0, footprint=lambda: 0, peak=lambda: 0, driver=lambda: 0,
        )
        for tick in (0, 1, 2):
            now[0] = tick
            guard.check(f"warn-{tick}")
        assert guard.warnings == 3
        assert guard.pressure_level is PressureLevel.WARNING
        assert shrinks == [0, 1, 2]
        assert calls == [0, 1, 2]

        # Recovery back to NORMAL re-enables caching for interval seconds.
        now[0] = 3
        guard.check("recovered")
        assert guard.pressure_level is PressureLevel.NORMAL
        now[0] = 4
        guard.check("cached-normal")
        assert calls == [0, 1, 2, 3]
        assert shrinks == [0, 1, 2]
    finally:
        unregister()


@pytest.mark.parametrize("critical_value", [PressureLevel.CRITICAL, "critical"])
def test_critical_pressure_stops_immediately_with_clear_refusal(critical_value):
    values = iter([PressureLevel.NORMAL, critical_value])
    now = [0]
    shrinks = []
    unregister = register_warning_handler(lambda: shrinks.append(now[0]))
    try:
        guard = MemoryGuard(
            1, "cpu", clock=lambda: now[0], pressure=lambda: next(values),
            resident=lambda: 0, footprint=lambda: 0, peak=lambda: 0, driver=lambda: 0,
        )
        guard.check("start")
        now[0] = 15
        with pytest.raises(CleanStop, match="critical system memory pressure"):
            guard.check("critical")
        assert guard.pressure_level is PressureLevel.CRITICAL
        assert shrinks == [15]
    finally:
        unregister()


def test_memory_diagnostics_preserve_stdout_and_emit_json_to_stderr(capsys):
    footprint = [100]
    guard = MemoryGuard(
        1, "cpu", clock=lambda: 0, pressure=lambda: "normal",
        resident=lambda: 100, footprint=lambda: footprint[0], peak=lambda: 100, driver=lambda: 0,
    )
    guard.check("ready")
    print(json.dumps({"result": "ready"}))
    footprint[0] = 1_000_000_001
    with pytest.raises(CleanStop, match="memory limit"):
        guard.check("over limit")
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {"result": "ready"}
    records = [json.loads(line) for line in captured.err.splitlines()]
    assert [record["stage"] for record in records] == ["ready", "over limit"]
    assert records[-1]["peak_memory_bytes"] == 1_000_000_001
    assert records[-1]["memory_limit_bytes"] == 1_000_000_000
    assert records[-1]["pressure_level"] == "normal"
    assert records[-1]["measurement"] == "physical_footprint"


def test_limit_validation_has_no_forty_gb_cap():
    for bad in (0, -1, -0.5, True, False, float("nan"), float("inf"), "12"):
        with pytest.raises(ValueError, match="positive and finite"):
            MemoryGuard(bad, "cpu")

    guard = MemoryGuard(
        96, "cpu", clock=lambda: 0, pressure=lambda: PressureLevel.NORMAL,
        resident=lambda: 0, footprint=lambda: 0, peak=lambda: 0, driver=lambda: 0,
    )
    assert guard.limit == 96_000_000_000
    scoped = BudgetMemory(guard, 64)
    assert scoped.limit == 64_000_000_000
    for bad in (0, -1, True, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="positive and finite"):
            BudgetMemory(guard, bad)


def test_cpu_machine_derived_default_budget_scales_above_forty_gb(monkeypatch):
    monkeypatch.delenv("CALIPER_INTERP_MEMORY_BUDGET", raising=False)
    for ram_gib in (64, 128, 512):
        ram = ram_gib << 30
        guard = MemoryGuard(
            None, "cpu", ram_bytes=ram, clock=lambda: 0,
            pressure=lambda: PressureLevel.NORMAL,
            resident=lambda: 0, footprint=lambda: 0, peak=lambda: 0, driver=lambda: 0,
        )
        assert guard.limit == int(0.80 * ram)
        assert guard.limit > 40_000_000_000


def test_mps_machine_derived_budget_uses_working_set_directly_without_085(monkeypatch):
    monkeypatch.delenv("CALIPER_INTERP_MEMORY_BUDGET", raising=False)
    monkeypatch.delenv("CALIPER_GPU_MEMORY_BYTES", raising=False)
    fractions = []
    working_set = 55_662_788_608  # > 40 GB Apple Silicon recommendedMaxWorkingSetSize
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.mps, "recommended_max_memory", lambda: working_set)
    monkeypatch.setattr(torch.mps, "set_per_process_memory_fraction", lambda frac: fractions.append(frac))

    guard = MemoryGuard(
        None, "mps", gpu_bytes=working_set, clock=lambda: 0,
        pressure=lambda: PressureLevel.NORMAL,
        resident=lambda: 0, footprint=lambda: 0, peak=lambda: 0, driver=lambda: 0,
    )
    assert guard.limit == working_set
    assert guard.mps_memory_fraction == pytest.approx(1.0)
    assert fractions == [pytest.approx(1.0)]

    explicit = MemoryGuard(
        20, "mps", gpu_bytes=50_000_000_000, clock=lambda: 0,
        pressure=lambda: PressureLevel.NORMAL,
        resident=lambda: 0, footprint=lambda: 0, peak=lambda: 0, driver=lambda: 0,
    )
    assert explicit.mps_memory_fraction == pytest.approx(0.4)
    assert fractions[-1] == pytest.approx(0.4)


def test_cuda_guard_bounds_device_and_host_and_empties_cache_on_warning(monkeypatch, capsys):
    def discrete(_device):
        return True, False

    monkeypatch.setattr(_memory, "_cuda_device_capabilities", discrete)
    monkeypatch.delenv("CALIPER_INTERP_MEMORY_BUDGET", raising=False)
    monkeypatch.delenv("CALIPER_GPU_MEMORY_BYTES", raising=False)
    cuda_total = 24 << 30
    host_ram = 128 << 30
    state = {"reserved": 12 << 30, "free": 12 << 30, "rss": 30 << 30}
    pressure_state = [PressureLevel.NORMAL]

    emptied = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(1))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev=None: SimpleNamespace(total_memory=cuda_total),
    )

    guard = MemoryGuard(
        None,
        "cuda:0",
        ram_bytes=host_ram,
        gpu_bytes=cuda_total,
        cuda_memory=lambda: (state["reserved"], state["free"], cuda_total),
        resident=lambda: state["rss"],
        footprint=lambda: None,
        peak=lambda: state["rss"],
        pressure=lambda: pressure_state[0],
        clock=lambda: 0,
    )
    assert guard.limit == cuda_total
    assert guard.device_limit == cuda_total
    assert guard.host_limit == int(0.80 * host_ram)

    # Host RSS of 30 GiB exceeds 24 GiB GPU VRAM, yet stays within 80% of 128 GiB host RAM.
    guard.check("cuda ok")
    records = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    assert records[-1]["cuda_reserved_bytes"] == 12 << 30
    assert records[-1]["cuda_free_bytes"] == 12 << 30
    assert records[-1]["pressure_level"] == "normal"

    # Warning empties CUDA cache without stopping.
    pressure_state[0] = PressureLevel.WARNING
    guard.interval = 0
    guard.check("cuda warn")
    assert emptied == [1]
    assert guard.warnings == 1

    # Exceeding CUDA device budget raises CleanStop.
    pressure_state[0] = PressureLevel.NORMAL
    state["reserved"] = cuda_total + 1
    with pytest.raises(CleanStop, match="CUDA allocation exceeds the device memory budget"):
        guard.check("cuda oom")

    # Exceeding host RSS budget raises CleanStop.
    state["reserved"] = 8 << 30
    state["rss"] = int(0.80 * host_ram) + 1
    with pytest.raises(CleanStop, match="process allocation exceeds host memory budget"):
        guard.check("host oom")


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_unshared_bare_cuda_guard_follows_current_device(monkeypatch, platform):
    monkeypatch.setattr(_memory.sys, "platform", platform)
    monkeypatch.delenv("CALIPER_INTERP_MEMORY_BUDGET", raising=False)
    current = [0]
    monkeypatch.setattr(_memory, "_cuda_device_capabilities", lambda device: (False, False))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current[0])
    monkeypatch.setattr(torch.cuda, "memory_reserved",
                        lambda device: (current[0] if device.index is None else device.index) << 30)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (0, 8 << 30))
    guard = MemoryGuard(None, "cuda", gpu_bytes=8 << 30, ram_bytes=16 << 30,
                        resident=lambda: 0, footprint=lambda: None, pressure=lambda: "normal")
    current[0] = 1
    assert guard.check("after device change") == 1 << 30


def test_integrated_cuda_guard_combines_rss_reservation_and_incremental_room(monkeypatch, capsys):
    monkeypatch.setattr(_memory.sys, "platform", "linux")
    monkeypatch.delenv("CALIPER_INTERP_MEMORY_BUDGET", raising=False)
    monkeypatch.setenv("CALIPER_GPU_MEMORY_BYTES", "1GiB")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    seen = []
    state = {"rss": 3 << 30, "reserved": 2 << 30, "available": None}

    def capabilities(device):
        return False, device.index == 2

    def reserved(device):
        seen.append(device.index)
        return state["reserved"]

    def unexpected(*_args):
        pytest.fail("integrated CUDA must use host capacity and incremental room")

    monkeypatch.setattr(_memory, "_cuda_device_capabilities", capabilities)
    monkeypatch.setattr(_memory, "_linux_available_memory_bytes", lambda: state["available"])
    monkeypatch.setenv("CALIPER_MACHINE_RAM_BYTES", "8GiB")
    monkeypatch.setattr(torch.cuda, "get_device_properties", unexpected)
    monkeypatch.setattr(torch.cuda, "mem_get_info", unexpected)
    monkeypatch.setattr(torch.cuda, "memory_reserved", reserved)
    monkeypatch.setattr(torch.cuda, "memory_allocated", unexpected)
    monkeypatch.setattr(_machine_budget, "_cuda_device_capabilities", unexpected)
    seam = dict(resident=lambda: state["rss"], footprint=lambda: 1,
                pressure=lambda: PressureLevel.NORMAL, clock=lambda: 0)

    guard = MemoryGuard(None, "cuda", **seam)
    assert guard.device == torch.device("cuda:2")
    assert guard.limit == int(0.80 * (8 << 30))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    assert guard.check("shared pool") == 5 << 30
    assert seen == [2]
    record = json.loads(capsys.readouterr().err)
    assert record["process_bytes"] == 5 << 30
    assert record["cuda_reserved_bytes"] == 2 << 30
    assert "device_memory_limit_bytes" not in record

    guard.reserve("unknown room", 1 << 30)
    with pytest.raises(CleanStop, match="process memory limit"):
        guard.reserve("over combined limit", 2 << 30)
    state["available"] = 1024
    guard.reserve("fits incremental room", 1024)
    with pytest.raises(CleanStop, match="available shared memory"):
        guard.reserve("too much incremental room", 1025)
    state["available"] = 0
    guard.reserve("no allocation", 0)
    with pytest.raises(CleanStop, match="available shared memory"):
        BudgetMemory(guard, 6).reserve("no room", 1)
    state["rss"] = 5 << 30
    with pytest.raises(CleanStop, match="shared memory budget"):
        guard.check("combined usage")

    monkeypatch.setenv("CALIPER_INTERP_MEMORY_BUDGET", "7 GiB")
    assert MemoryGuard(None, "cuda:2", **seam).limit == 7 << 30
    assert MemoryGuard(6, "cuda:2", **seam).limit == 6_000_000_000


def test_integrated_cuda_zero_cgroup_cap_blocks_reservations(monkeypatch, tmp_path):
    monkeypatch.setattr(_memory.sys, "platform", "linux")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.delenv("CALIPER_MACHINE_RAM_BYTES", raising=False)
    monkeypatch.delenv("CALIPER_INTERP_MEMORY_BUDGET", raising=False)
    monkeypatch.setattr(_memory, "_cuda_device_capabilities", lambda device: (False, True))
    monkeypatch.setattr(_machine_budget, "_linux_cgroup_dirs", lambda: (tmp_path,))
    (tmp_path / "memory.max").write_text("0\n")
    (tmp_path / "memory.current").write_text("0\n")
    inputs = dict(cuda_memory=lambda: (0, None, None), resident=lambda: 0,
                  footprint=lambda: None, pressure=lambda: "normal")
    guard = MemoryGuard(None, "cuda:0", **inputs)
    assert guard.limit == 0
    guard.reserve("no increase", 0)
    with pytest.raises(CleanStop, match="process memory limit"):
        guard.reserve("zero cap", 1)
    with pytest.raises(CleanStop, match="available shared memory"):
        MemoryGuard(1, "cuda:0", **inputs).reserve("explicit limit", 1)


def test_interp_memory_budget_env_override(monkeypatch, capsys):
    monkeypatch.setenv("CALIPER_INTERP_MEMORY_BUDGET", "48 GiB")
    guard = MemoryGuard(
        None, "cpu", ram_bytes=16 << 30, clock=lambda: 0,
        pressure=lambda: PressureLevel.NORMAL,
        resident=lambda: 0, footprint=lambda: 0, peak=lambda: 0, driver=lambda: 0,
    )
    assert guard.limit == 48 << 30

    monkeypatch.setenv("CALIPER_INTERP_MEMORY_BUDGET", "bogus-value")
    fallback = MemoryGuard(
        None, "cpu", ram_bytes=64 << 30, clock=lambda: 0,
        pressure=lambda: PressureLevel.NORMAL,
        resident=lambda: 0, footprint=lambda: 0, peak=lambda: 0, driver=lambda: 0,
    )
    assert fallback.limit == int(0.80 * (64 << 30))
    assert "[budget] ignoring" in capsys.readouterr().err


def test_feature_index_clears_cache_on_pressure_warning(tmp_path):
    backend = make_tiny_backend()
    docs = [("doc-0", [2, 37, 38, 39, 40] * 4)]
    build_index(
        tmp_path, docs, model=backend.model, tokenizer=backend.tokenizer,
        dictionary=backend.dictionary, provenance={"partition": "fixture"}, context_length=16,
    )
    pressure_state = [PressureLevel.NORMAL]
    memory = MemoryGuard(
        12, "cpu", resident=lambda: 0, footprint=lambda: 0, peak=lambda: 0,
        driver=lambda: 0, pressure=lambda: pressure_state[0], clock=lambda: 0, interval=0,
    )
    with FeatureIndex(
        tmp_path, model=backend.model, tokenizer=backend.tokenizer,
        dictionary=backend.dictionary, memory=memory,
    ) as index:
        feat = int(index.counts[0].argmax())
        index.examples(0, feat)
        index.labels([(0, feat)])
        assert index._cache and index._summaries

        pressure_state[0] = PressureLevel.WARNING
        memory.check("under pressure")
        assert index._cache == {}
        assert index._summaries == {}
