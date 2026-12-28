"""Changing settings while the music plays. Seen live: every Save threw away the head start, even for one ticked box."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from sim import Sim, song
from segue import SR, devices, ui
from segue.analysis import Listener
from segue.engine import Engine
from segue.mixer import EFFECTS
from segue.settings import Settings
from segue.timeline import Timeline
from segue.whole import Record
from test_ui import IO, Media

L = Listener(use_ai=False)
ALL = tuple(EFFECTS)
SONGS = [song(b, 44, seed=i, root=45 + i) for i, b in enumerate((120, 124, 122))]


def noise(seconds, seed=0):
    return np.random.default_rng(seed).normal(0, 0.1, (int(seconds * SR), 2)).astype(np.float32)


@pytest.mark.parametrize("stored", [2, 5, 13])
def test_a_larger_store_holds_the_same_music(stored):
    t, x = Timeline(5), noise(stored + 7)
    for i in range(0, stored * SR, 7000):
        t.append(x[i:min(i + 7000, stored * SR)])
    big = t.larger(12)
    assert big is not t and big.cap == 12 * SR and (big.head, big.tail) == (t.head, t.tail)
    assert np.array_equal(big.get(0, big.head), t.get(0, t.head))
    big.append(x[stored * SR:])                                 # it goes on, and loses the oldest only when it is full
    assert big.tail == max(t.tail, big.head - big.cap)
    assert np.array_equal(big.get(big.tail, big.head), x[big.tail:])
    assert t.head == stored * SR                                # a mix that reads the old one is not disturbed
    assert t.larger(4) is t and t.larger(5) is t                # never smaller: what is stored might not fit


def test_a_recording_stays_what_it_is():
    r = Record()
    r.append(noise(3))
    before, cap = r.get(0, r.head), r.cap
    assert r.larger(1) is r and r.cap == cap and np.array_equal(r.get(0, r.head), before)


def started(seconds, lead=60, **kw):
    s = Sim(L, SONGS, lead=lead, max_blend=24, **kw)
    s.run(seconds)
    return s


@pytest.mark.parametrize("new", [
    dict(lead=250), dict(lead=45), dict(max_blend=40), dict(random_length=True), dict(effects=("echo", "wash")),
    dict(vary=False), {}], ids=["longer", "shorter", "length", "chance", "effects", "vary", "nothing"])
def test_the_head_start_is_kept_and_the_music_plays_on(new):
    a, b = started(75), started(75)                             # the first song is heard, the second is far away
    assert a.e.state == "playing"
    lead, p, e = a.e.lead, a.e.p, a.e
    e.adjust(**{**dict(lead=60, max_blend=24, random_length=False, effects=ALL, vary=True), **new})
    assert e.lead == lead > 55 * SR and e.p == p and e.state == "playing" and not e.paused
    assert e.target == new.get("lead", 60) * SR
    for s in (a, b):
        s.out.clear()
        s.run(12)
    assert np.array_equal(np.concatenate(a.out), np.concatenate(b.out))         # not one sample differs
    assert a.e.lead == b.e.lead


def test_a_longer_head_start_fills_up_during_a_pause():
    s = started(75)
    s.e.adjust(100, 24, False, ALL, True)
    s.e.hold()
    s.run(60)
    assert 99 * SR < s.e.lead                                   # more than the 60 s from before
    heard = s.e.p
    s.e.resume()
    s.out.clear()
    s.run(5)
    assert np.array_equal(np.concatenate(s.out), s.src[heard:heard + 5 * SR])


def another(kind):
    """The settings when only one style is left, and not the one that the first mix has."""
    return ("filter" if kind != "filter" else "swap"),


def test_mixes_that_are_far_enough_away_are_planned_again():
    s = Sim(L, SONGS, lead=90, max_blend=24)
    while not s.e.pending:
        s.step()
    e = s.e
    only = another(e.pending[0].kind)
    assert e._in_time(e.pending[0].src_out)
    e.adjust(90, 24, False, only, True)
    assert not e.pending and e.tracks[1].state == "located" and not e.tracks[1].how
    s.run(3)
    assert (e.pending[0].kind,) == (e.tracks[1].kind,) == only
    same = e.pending[0]
    e.adjust(90, 24, False, only, True)                         # nothing about the mixes has changed
    assert e.pending[0] is same
    e.adjust(120, 24, False, only, True)                        # and a head start alone changes none
    assert e.pending[0] is same


def test_a_mix_that_is_due_stays():
    s = Sim(L, SONGS, lead=90, max_blend=24)
    while not s.e.pending or s.e._in_time(s.e.pending[0].src_out):
        s.step()
    mix, only = s.e.pending[0], another(s.e.pending[0].kind)
    s.e.adjust(90, 24, False, only, True)
    assert s.e.pending == [mix]
    while s.e.tracks[-1].title != "Song 2" or not s.e.tracks[-1].how:
        s.step()
    assert (s.e.tracks[-1].kind,) == only                       # the one after it follows the new settings


def test_a_drop_to_drop_mix_stays():
    s = Sim(L, SONGS, lead=90, max_blend=24)
    while not s.e.pending:
        s.step()
    mix = s.e.pending[0]
    mix.kind = "drop"
    s.e.adjust(90, 24, False, ("wash",), True)
    assert s.e.pending == [mix]


def test_settings_that_change_while_a_mix_is_worked_out(monkeypatch):
    from segue import engine
    real, asked, first = engine.make_transition, [], []
    s = Sim(L, SONGS, lead=90, max_blend=24)

    def slow(*a, **kw):
        asked.append(kw["effects"])
        made = real(*a, **kw)
        if len(asked) == 1:
            s.e.adjust(120, 24, False, another(made.kind), True)      # the listener presses Save right now
            first.append(made.kind)
        return made
    monkeypatch.setattr(engine, "make_transition", slow)
    while not s.e.pending:
        s.step()
    assert asked == [ALL, another(first[0])] and (s.e.pending[0].kind,) == another(first[0])


# -- sound devices ------------------------------------------------------------------------------
class Stream:
    broken = ()

    def __init__(self, rate, block, index, channels, kind, latency, extra, callback):
        if index in self.broken and self.broken[index] == "open":
            raise RuntimeError("no such device")
        self.index, self.callback, self.did, self.latency = index, callback, [], 0.1

    def start(self):
        if self.index in self.broken:
            raise RuntimeError("device is in use")
        self.did.append("start")

    def stop(self):
        self.did.append("stop")

    def close(self):
        self.did.append("close")


@pytest.fixture
def io(monkeypatch):
    monkeypatch.setattr(Stream, "broken", {})
    monkeypatch.setattr(devices, "_sd", lambda: NS(
        InputStream=Stream, OutputStream=Stream, WasapiSettings=lambda **k: None,
        query_hostapis=lambda i: dict(name="Windows WASAPI"),
        query_devices=lambda i: dict(hostapi=0, max_input_channels=2)))
    a = devices.AudioIO(Engine(L, lead=60), 1, 2)
    a.threads = []
    a.start()
    return a


@pytest.mark.parametrize("which, call", [(0, "_on_input"), (1, "_on_output")])
def test_another_device_takes_over(io, which, call):
    old, other, engine = io.streams[which], io.streams[1 - which], io.e
    io.gain = 1.0
    io.move(which, 7)
    assert io.streams[which].index == 7 and io.streams[which].did == ["start"] and old.did == ["start", "stop", "close"]
    assert io.streams[which].callback == getattr(io, call) and io.streams[1 - which] is other and other.did == ["start"]
    assert io.e is engine and io.running and io.gain == (0.0 if which else 1.0)


@pytest.mark.parametrize("which", [0, 1])
@pytest.mark.parametrize("how, did", [("open", ["start"]), ("start", ["start", "stop", "start"])])
def test_a_device_that_fails_leaves_the_old_one(io, which, how, did):
    Stream.broken[7] = how
    old = io.streams[which]
    with pytest.raises(RuntimeError):
        io.move(which, 7)
    assert io.streams[which] is old and old.did == did


# -- the Save button ----------------------------------------------------------------------------
CABLE, SECOND = "CABLE Output (VB-Audio Virtual Cable)", "CABLE Output 2 (VB-Audio Virtual Cable)"


class Moves(IO):
    fails = False

    def __init__(self, *a):
        super().__init__(*a)
        self.moved = []

    def move(self, which, index):
        if self.fails:
            raise RuntimeError("device is in use")
        self.moved.append((which, index))


@pytest.fixture
def app(monkeypatch):
    ins, outs = {CABLE: 1, SECOND: 4}, {"Speakers": 2, "Headphones": 3}
    monkeypatch.setattr(devices, "list_devices", lambda: (ins, outs))
    monkeypatch.setattr(devices, "default_output", lambda: "Speakers")
    monkeypatch.setattr(Media, "made", [])
    a = ui.App.__new__(ui.App)
    a.cfg, a.listener = Settings(), NS(stem_model=None)
    a.media_factory, a.io_factory = Media, Moves
    a.engine = a.io = a.media = None
    a.problem, a.ins, a.outs = "", ins, outs
    a.start()
    a.media.f = NS(keep=True)
    return a


def test_save_keeps_everything_that_runs(app):
    running = app.engine, app.io, app.media
    app.engine.feed(noise(20))
    app.cfg.lead, app.cfg.max_blend, app.cfg.off, app.cfg.vary, app.cfg.keep = 200, 32, ["wash", "echo"], False, False
    app._apply(app.ins, app.outs)
    e = app.engine
    assert (app.engine, app.io, app.media) == running and len(Media.made) == 1 and e.lead == 20 * SR
    assert e.target == 200 * SR and e.max_blend == 32 and not e.vary and not app.media.f.keep and not app.io.moved
    assert set(e.effects) == set(EFFECTS) - {"wash", "echo"} and e.tl.cap == 380 * SR


def test_save_changes_only_the_device_that_was_picked(app):
    app.cfg.speakers = "Headphones"
    app._apply(app.ins, app.outs)
    assert app.io.moved == [(1, 3)]
    app.cfg.source = SECOND
    app._apply(app.ins, app.outs)
    assert app.io.moved == [(1, 3), (0, 4)]
    app._apply(app.ins, app.outs)
    assert len(app.io.moved) == 2


def test_a_device_that_cannot_be_used_is_reported(app, monkeypatch):
    monkeypatch.setattr(Moves, "fails", True)
    app.cfg.speakers = "Headphones"
    app._apply(app.ins, app.outs)
    assert app.cfg.speakers == "Speakers" and app.using[1] == "Speakers"
    assert app.engine.last_note == "Headphones could not be used. Segue is still playing to Speakers."
