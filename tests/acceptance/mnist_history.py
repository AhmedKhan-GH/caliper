"""Real MNIST data and retained steps through the public command interface."""
from __future__ import annotations

# Fixture capacity, set through source.add or source.patch in each driver.
# Each run fills this history before it pauses. The expected kept count is
# this configured capacity, independent of the adaptive publication cadence.
HISTORY_STEPS = 8


def kept_source(session, source_id: str) -> dict:
    sources = session.call("cursor_get", {}).get("sources", [])
    return next((s for s in sources if s.get("id") == source_id), {})


def history_ready(session, source_id: str) -> bool:
    return kept_source(session, source_id).get("steps", 0) >= HISTORY_STEPS


def check_kept_steps(session, source_id: str, fail) -> dict:
    """Check real data receipt and the source's configured retention depth."""
    source = kept_source(session, source_id)
    if source.get("bytes", 0) <= 0:
        raise fail(f"instrument received no MNIST data for {source_id}: {source}")
    # source.add/source.patch sets history to HISTORY_STEPS, and history_ready
    # requires that many received steps before the driver pauses the real run.
    if source.get("steps") != HISTORY_STEPS:
        raise fail(f"{source_id} kept {source.get('steps')} MNIST steps, expected {HISTORY_STEPS}: {source}")
    result = {"source": source_id, "received_bytes": source["bytes"],
              "kept_steps": source["steps"], "expected_steps": HISTORY_STEPS}
    print(f"MNIST data and kept steps: {result}", flush=True)
    return result


def check_ui_data(session, panels: dict[str, tuple[str, ...]], fail) -> None:
    """Check the live tensor values that each UI panel receives."""
    for panel_id, slots in panels.items():
        data = session.call("panel_data", {"panel": panel_id}).get("data") or {}
        tensors = data.get("tensors") or {}
        for slot in slots:
            if not (tensors.get(slot) or {}).get("values"):
                raise fail(f"instrument panel {panel_id} received no MNIST values for {slot}")
