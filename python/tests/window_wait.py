"""Draw barriers for the real Window tests."""
import math

import caliper


def wait_drawn(window, name=None):
    """Publish completed snapshots, draw them, and retire their prior claims."""
    assert caliper.flush(timeout=math.inf) == 0
    names = [name] if name is not None else list(window.ring._views)

    def check_render():
        stats = window.core.render_stats()
        assert stats["running"], f"the render thread stopped: {stats}"
        assert stats["errors"] == 0, stats["last_error"]
        return stats

    while check_render()["queued"]:
        window.core.frame()

    # Queue removal precedes apply. This dispatch runs after any apply already in progress,
    # and its return proves that a real frame with those snapshots finished.
    window.core.frame()
    while any(len(window.transport.claimed_slots(n)) > 1 for n in names):
        check_render()
        window.core.frame()
    check_render()
