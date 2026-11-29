"""Unit tests for the shared Python progress watchdog."""
from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys
import threading

import pytest

import caliper._watchdog as watchdog_mod
from caliper._watchdog import (
    DEFAULT_SILENCE_S,
    PROTOCOL_HEARTBEAT_S,
    ProgressWatchdog,
    parse_duration_s,
    resolve_silence_s,
)


def test_watchdog_constants_match_wire_protocol_v3():
    assert PROTOCOL_HEARTBEAT_S == 10.0
    assert DEFAULT_SILENCE_S == 3.0 * PROTOCOL_HEARTBEAT_S
    assert DEFAULT_SILENCE_S == 30.0


def test_parse_duration_s_valid_and_invalid():
    assert parse_duration_s("30") == pytest.approx(30.0)
    assert parse_duration_s("30s") == pytest.approx(30.0)
    assert parse_duration_s("500ms") == pytest.approx(0.5)
    assert parse_duration_s("2m") == pytest.approx(120.0)
    assert parse_duration_s("1.5s") == pytest.approx(1.5)
    assert parse_duration_s("0.1") == pytest.approx(0.1)
    assert parse_duration_s(".25s") == pytest.approx(0.25)
    assert parse_duration_s("  750 MS ") == pytest.approx(0.75)
    assert parse_duration_s("+2.5S") == pytest.approx(2.5)
    assert parse_duration_s("1h") == pytest.approx(3600.0)

    for bad in (
        "",
        "   ",
        "0",
        "0s",
        "0ms",
        "-1",
        "-5s",
        "nan",
        "inf",
        "-inf",
        "NaN",
        "Infinity",
        "1e309",
        "9" * 400,
        "0." + "0" * 400 + "1",
        "10x",
        "10us",
        "ms",
        "abc",
        "1.2.3s",
        True,
        False,
        None,
        30,
        float("nan"),
        float("inf"),
    ):
        with pytest.raises(ValueError):
            parse_duration_s(bad)  # type: ignore[arg-type]


def test_resolve_silence_s_env_precedence_and_units(monkeypatch, capsys):
    monkeypatch.delenv("CALIPER_PROBE_SILENCE_S", raising=False)
    monkeypatch.delenv("CALIPER_PROBE_SILENCE_MS", raising=False)
    monkeypatch.delenv("CALIPER_WATCHDOG_SILENCE_MS", raising=False)

    assert resolve_silence_s() == pytest.approx(DEFAULT_SILENCE_S)
    assert resolve_silence_s("CALIPER_PROBE_SILENCE_S", default_s=12.0) == pytest.approx(12.0)

    # Bare numbers in *_MS variables are milliseconds.
    monkeypatch.setenv("CALIPER_WATCHDOG_SILENCE_MS", "45000")
    assert resolve_silence_s() == pytest.approx(45.0)
    assert resolve_silence_s("CALIPER_PROBE_SILENCE_S") == pytest.approx(45.0)

    # Explicit unit suffixes always mean their unit, even inside *_MS variables.
    monkeypatch.setenv("CALIPER_WATCHDOG_SILENCE_MS", "2m")
    assert resolve_silence_s() == pytest.approx(120.0)
    monkeypatch.setenv("CALIPER_WATCHDOG_SILENCE_MS", "15s")
    assert resolve_silence_s() == pytest.approx(15.0)
    monkeypatch.setenv("CALIPER_WATCHDOG_SILENCE_MS", "500ms")
    assert resolve_silence_s() == pytest.approx(0.5)

    # Specific *_S variable overrides CALIPER_WATCHDOG_SILENCE_MS; bare numbers are seconds.
    monkeypatch.setenv("CALIPER_PROBE_SILENCE_S", "0.25")
    assert resolve_silence_s("CALIPER_PROBE_SILENCE_S") == pytest.approx(0.25)
    monkeypatch.setenv("CALIPER_PROBE_SILENCE_S", "750ms")
    assert resolve_silence_s("CALIPER_PROBE_SILENCE_S") == pytest.approx(0.75)

    # Specific *_MS variable interprets bare numbers as milliseconds.
    monkeypatch.setenv("CALIPER_PROBE_SILENCE_MS", "250")
    assert resolve_silence_s("CALIPER_PROBE_SILENCE_MS") == pytest.approx(0.25)

    # Whitespace-only values are ignored silently.
    monkeypatch.setenv("CALIPER_PROBE_SILENCE_S", "   ")
    assert resolve_silence_s("CALIPER_PROBE_SILENCE_S") == pytest.approx(0.5)
    assert capsys.readouterr().err == ""

    # Invalid values log a warning to stderr and fall back to default_s.
    monkeypatch.delenv("CALIPER_WATCHDOG_SILENCE_MS", raising=False)
    monkeypatch.setenv("CALIPER_PROBE_SILENCE_S", "not-a-duration")
    assert resolve_silence_s("CALIPER_PROBE_SILENCE_S", default_s=18.0) == pytest.approx(18.0)
    err = capsys.readouterr().err
    assert "CALIPER_PROBE_SILENCE_S" in err
    assert "ignoring invalid" in err

    monkeypatch.delenv("CALIPER_PROBE_SILENCE_S", raising=False)
    monkeypatch.setenv("CALIPER_WATCHDOG_SILENCE_MS", "-10")
    assert resolve_silence_s(default_s=22.0) == pytest.approx(22.0)
    err = capsys.readouterr().err
    assert "CALIPER_WATCHDOG_SILENCE_MS" in err


def test_progress_watchdog_progress_resets_silence_and_expiry():
    now = [100.0]
    wd = ProgressWatchdog(10.0, clock=lambda: now[0])

    assert wd.enabled is True
    assert wd.silence_s == pytest.approx(10.0)
    assert wd.elapsed_s() == pytest.approx(0.0)
    assert wd.remaining_s() == pytest.approx(10.0)
    assert wd.expired() is False
    assert wd.progress_events == 0
    assert wd.total_units == 0

    # Sustained progress well past the 10 s silence threshold never expires.
    for step in range(5):
        now[0] += 6.0
        assert wd.elapsed_s() == pytest.approx(6.0)
        assert wd.remaining_s() == pytest.approx(4.0)
        assert wd.expired() is False
        wd.touch(units=3)
        assert wd.elapsed_s() == pytest.approx(0.0)
        assert wd.remaining_s() == pytest.approx(10.0)
        assert wd.progress_events == step + 1
        assert wd.total_units == 3 * (step + 1)

    # Total elapsed wall time is 30 s (> 10 s silence), still healthy.
    assert now[0] == pytest.approx(130.0)
    assert wd.expired() is False

    # Silence of exactly 10 s expires the watchdog.
    now[0] += 10.0
    assert wd.elapsed_s() == pytest.approx(10.0)
    assert wd.remaining_s() == pytest.approx(0.0)
    assert wd.expired() is True

    # reset() with no argument preserves silence_s and clears expiry.
    wd.reset()
    assert wd.enabled is True
    assert wd.silence_s == pytest.approx(10.0)
    assert wd.elapsed_s() == pytest.approx(0.0)
    assert wd.remaining_s() == pytest.approx(10.0)
    assert wd.expired() is False

    # reset(new_silence) updates the threshold.
    now[0] += 3.0
    wd.reset(25.0)
    assert wd.silence_s == pytest.approx(25.0)
    assert wd.remaining_s() == pytest.approx(25.0)
    now[0] += 20.0
    assert wd.remaining_s() == pytest.approx(5.0)
    assert wd.expired() is False

    # reset(0) disables expiry.
    wd.reset(0.0)
    assert wd.enabled is False
    assert wd.silence_s == pytest.approx(0.0)
    assert wd.remaining_s() is None
    now[0] += 1_000_000.0
    assert wd.expired() is False


@pytest.mark.parametrize("silence", [None, 0, 0.0, -1, -30.5])
def test_progress_watchdog_disabled_values(silence):
    now = [0.0]
    wd = ProgressWatchdog(silence, clock=lambda: now[0])
    assert wd.enabled is False
    assert wd.silence_s == 0.0
    assert wd.remaining_s() is None
    assert wd.expired() is False
    now[0] += 1e9
    assert wd.remaining_s() is None
    assert wd.expired() is False


@pytest.mark.parametrize("bad_silence", [True, False, math.nan, math.inf, -math.inf])
def test_progress_watchdog_rejects_non_finite_or_bool(bad_silence):
    with pytest.raises(ValueError):
        ProgressWatchdog(bad_silence)  # type: ignore[arg-type]


def test_progress_watchdog_thread_safety():
    wd = ProgressWatchdog(30.0)
    threads = []
    per_thread = 200
    worker_count = 8

    def worker() -> None:
        for _ in range(per_thread):
            wd.touch(2)
            _ = wd.elapsed_s()
            _ = wd.remaining_s()
            _ = wd.expired()

    for _ in range(worker_count):
        t = threading.Thread(target=worker)
        threads.append(t)
        t.start()
    for t in threads:
        t.join()

    assert wd.progress_events == worker_count * per_thread
    assert wd.total_units == worker_count * per_thread * 2
    assert wd.expired() is False


def test_watchdog_import_is_stdlib_only_and_torch_free():
    python_dir = Path(watchdog_mod.__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(python_dir)
    code = (
        "import sys, caliper._watchdog as w; "
        "assert w.DEFAULT_SILENCE_S == 30.0; "
        "wd = w.ProgressWatchdog(5.0); wd.touch(); "
        "assert not wd.expired(); "
        "print('torch' in sys.modules, 'caliper._native' in sys.modules)"
    )
    out = subprocess.run(
        [sys.executable, "-P", "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert out.stdout.strip() == "False False"


def test_agent_watchdog_works_standalone_without_caliper_on_sys_path():
    repo_root = Path(__file__).resolve().parents[2]
    agent_dir = repo_root / "src" / "builder" / "agent"
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("CALIPER_WATCHDOG", "CALIPER_PROBE"))
    }
    env["PYTHONPATH"] = str(agent_dir)
    # Run with -S -P (no site-packages, no cwd) and only PYTHONPATH=<source>/agent
    # so caliper is absent from sys.path and the standalone stdlib fallback runs.
    code = """
import sys
import caliper_agent._watchdog as w

assert "caliper" not in sys.modules
assert "torch" not in sys.modules
assert w.PROTOCOL_HEARTBEAT_S == 10.0
assert w.DEFAULT_SILENCE_S == 30.0
assert w.parse_duration_s("500ms") == 0.5
assert w.parse_duration_s("2m") == 120.0
assert w.resolve_silence_s() == 30.0

now = [0.0]
wd = w.ProgressWatchdog(1.0, clock=lambda: now[0])
now[0] = 0.6
wd.touch(4)
now[0] = 1.2
assert not wd.expired()
assert wd.progress_events == 1
assert wd.total_units == 4
now[0] = 1.6
assert wd.expired()
assert wd.remaining_s() == 0.0
print("ok")
"""
    out = subprocess.run(
        [sys.executable, "-S", "-P", "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert out.stdout.strip() == "ok"
