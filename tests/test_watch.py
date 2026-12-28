"""What the log says about the sound itself."""
import logging
import queue
from types import SimpleNamespace

import numpy as np
import pytest

from segue import SR
from segue.devices import BLOCK, AudioIO, Watch
from test_ui import Media, app  # noqa: F401 (app is a fixture)


@pytest.fixture
def said(caplog):
    caplog.set_level(logging.INFO)

    def new():
        out = [r.getMessage() for r in caplog.records]
        caplog.clear()
        return out
    return new


def test_dropouts_are_reported_together(said):
    w = Watch(0)
    w.check(1, 60)
    assert not said()
    w.missing = 3
    w.check(1.5, 60)
    w.missing = 5
    w.check(2, 60), w.check(2.9, 60)
    assert not said()                                           # it may not be over yet
    w.check(3.1, 59)
    assert said() == ["the sound dropped out for 0.10 s, with 59 s of music ready"]
    w.check(9, 50)
    assert not said()
    for t in range(10, 90):                                     # one that goes on is not kept quiet
        w.missing += 1
        w.check(t, 0)
    assert len(said()) == 1


def test_device_that_goes_silent_is_reported_once(said):
    w = Watch(0)
    w.check(50)                                                 # nothing has started yet
    w.calls["speakers"] = 50
    w.check(52)
    assert not said()
    w.check(54), w.check(60)
    assert said() == ["nothing from the speakers for 4 s"]
    w.calls["speakers"] = 61.0
    w.check(61.2), w.check(62)
    assert said() == ["the speakers work again after 11 s"]


def test_every_hour_and_the_end_are_noted(said):
    w = Watch(0)
    for t in range(0, 3 * 3600 + 10, 5):
        w.check(t, 240)
    lines = said()
    assert len(lines) == 3 and lines[1].startswith("so far 2.0 h of sound: dropouts 0.00 s")
    w.lost = 1
    w.check(3 * 3600 + 60, 12, end=True)
    lost, end = said()
    assert "lost on its way in" in lost and end.startswith("stopped after 3.0 h of sound") and "12 s of music" in end


def test_only_what_is_missing_after_the_start_counts():
    io = AudioIO.__new__(AudioIO)
    io.e, io.ready, io.captured = SimpleNamespace(paused=False), queue.Queue(), queue.SimpleQueue()
    io.gain, io.begun, io.watch = 0.0, False, Watch(0)
    out = np.ones((BLOCK, 2), np.float32)
    io._on_output(out, BLOCK, None, None)
    assert io.dropouts == 0 and not out.any()                   # the first music is still on its way
    io.ready.put(np.ones((BLOCK, 2), np.float32))
    io._on_output(out, BLOCK, None, None)
    io._on_output(out, BLOCK, None, None)
    assert io.dropouts == 1 and io.watch.calls["speakers"] and not io.watch.calls["cable"]
    io._on_input(out, BLOCK, None, SimpleNamespace(input_overflow=True))
    assert io.watch.lost == 1 and io.watch.calls["cable"]
    io.e.paused = True                                          # silence that the listener wants is none
    io.ready.put(np.ones((BLOCK, 2), np.float32))
    for _ in range(9):
        io._on_output(out, BLOCK, None, None)
    assert io.dropouts == 1 and not out.any()


def test_the_log_says_why_a_recording_or_a_mix_ended(app, said, monkeypatch):  # noqa: F811
    monkeypatch.setattr(Media, "play", lambda self: None, raising=False)
    app.start()
    app.listen_first()
    app.engine.feed(np.full((SR, 2), 0.1, np.float32))
    app.cancel_recording()
    assert any("recording cancelled after 1 s" in t for t in said())
    app.engine.whole, app.engine.state = True, "playing"
    app.listen_first()
    assert any(t.startswith("mix ended by the listener") for t in said()) and not app.engine.whole
    app.root, app.full, app.mini = SimpleNamespace(destroy=lambda: None), SimpleNamespace(close=lambda: None), None
    app.close()
    assert "Segue closed by the listener" in said()


def test_the_window_lets_the_engine_go_on_after_a_mix(app):  # noqa: F811
    did = []
    app.start()
    app.media.listen = lambda: did.append("listen")
    app.engine.on_live()
    assert did == ["listen"]
