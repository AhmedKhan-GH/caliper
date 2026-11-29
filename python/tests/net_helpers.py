"""What the viewer helpers of the test_net*.py files share: the end of a connection, and the wait
for the entry of a view in VIEWS.

A viewer learns that it is attached only from VIEWS (docs/reference/wire-protocol.md, Session
Choice): the server sends WELCOME, then attaches the viewer and sends the VIEWS that confirms the
attachment. caliper drops a producer call while no viewer is attached, so a call made between
WELCOME and that VIEWS can be lost. Thus a viewer helper's connection ends at that VIEWS, not at
WELCOME.

The first VIEWS is not the whole list of views either. The producer sends the list again whenever
it changes (docs/reference/data-messages.md), and the ring lists a new view before its sources. A
test that reads an entry waits for a VIEWS that lists the view in the form it needs, and finds the
entry by the name of the view."""
from __future__ import annotations

from caliper import _wire as w


async def confirm_attachment(viewer) -> w.Views:
    """Wait for the VIEWS that confirms the attachment of ``viewer`` after its WELCOME: the first
    VIEWS with a session. The message stays in ``viewer.inbox``, in its place, for a test that
    reads the handshake. ``viewer.expect(cls, pred=...)`` removes and returns the first match, and
    receives no more messages once it has one."""
    kept = list(viewer.inbox)
    m = await viewer.expect(w.Views, pred=lambda m: m.session is not None)
    viewer.inbox.insert(next((i for i, x in enumerate(kept) if x is m), len(viewer.inbox)), m)
    return m


def complete(entry: dict) -> bool:
    """Whether a VIEWS entry describes its view in full. A scene or a series does so once it is
    listed, because its sources are always empty. Any other view does so once it lists its
    sources."""
    return entry["kind"] in (w.Kind.SCENE, w.Kind.SERIES) or bool(entry["sources"])


async def views_entry(viewer, name: str, pred=complete, pump=None) -> dict:
    """The entry of view ``name`` in the first VIEWS that lists it with ``pred`` true. ``pump``
    runs while the viewer waits, for a helper whose expect() takes one."""
    kw = {} if pump is None else {"pump": pump}
    m = await viewer.expect(w.Views, pred=lambda m: any(v["name"] == name and pred(v) for v in m.views),
                            **kw)
    return next(v for v in m.views if v["name"] == name)
