"""Music that stops while the head start is still filling: it may come back, so nothing is played yet."""
import logging
from types import SimpleNamespace

import numpy as np
import pytest

from sim import song
from segue import SR, engine, ui
from segue.decks import Decks
from segue.engine import Engine
from segue.media import PAUSED, PLAYING, Follower
from test_drops import Drums

BLOCK = SR // 10


class Player:
    """A music app that does what it is told, the real Follower and an Engine, in virtual time."""

    def __init__(self, monkeypatch, lead=60, **kw):
        self.now, self.out, self.leads = 1000.0, [], []
        self.did = []
        monkeypatch.setattr(engine.time, "monotonic", lambda: self.now)
        self.e = Engine(Drums(), lead=lead, max_blend=40, on_filled=lambda: self.did.append("pause"), **kw)
        self.f = Follower(self.e)
        self.at = {}

    def run(self, seconds, x=None, name="", there=True):
        """Plays x on from where it was. Without x the app is silent, or not there at all."""
        for _ in range(int(seconds * 10)):
            part = np.zeros((BLOCK, 2), np.float32)
            if x is not None:
                i = self.at.get(name, 0)
                self.at[name] = i + BLOCK
                part[:len(x[i:i + BLOCK])] = x[i:i + BLOCK]
                self.f.update(self.now, name, "Artist", name, PLAYING, i / SR, len(x) / SR)
            elif there:
                i = self.at.get(name, 0)
                self.f.update(self.now, name, "Artist", name, PAUSED, i / SR, 200)
            else:
                self.f.gone()
            self.e.feed(part)
            self.now += 0.1
            self.out.append(self.e.read(BLOCK))
            self.leads.append(self.e.lead / SR)
            self.e.tick()
        return self

    def heard(self):
        """Loudness of each second that has left Segue, and forgets it."""
        y = np.abs(np.concatenate(self.out)).max(1)
        self.out.clear()
        return y[:len(y) // SR * SR].reshape(-1, SR).max(1) > 0.01


A, B = song(140, bars=60, seed=1)[0], song(142, bars=60, seed=2)[0]


@pytest.mark.parametrize("wait", [1, 25])
def test_listener_starts_the_music_early(monkeypatch, caplog, wait):
    caplog.set_level(logging.INFO)
    p = Player(monkeypatch).run(wait, A, "A")
    assert not p.heard().any()
    p.e.start_now()
    p.run(8, A, "A")
    assert p.heard()[3:].all() and p.e.state == "playing" and "started early" in caplog.text
    assert abs(p.leads[-1] - max(wait, engine.EARLY)) < 0.5      # and the player goes on as before
    p.e.start_now()                                             # nothing to start any more
    p.e.hold()
    p.run(60, A, "A")
    assert p.leads[-1] > 59 and p.did and not p.e.early         # a pause fills up the rest
    p.e.resume(keep_ended=True)
    p.heard()
    assert p.run(5, A, "A").heard().all()


def test_early_start_after_a_pause_and_not_without_music(monkeypatch):
    p = Player(monkeypatch)
    p.e.start_now()
    assert p.e.state == "waiting" and not p.e.early
    p.run(10, A, "A")
    p.e.hold()
    p.run(5, A, "A")
    p.e.start_now()
    p.heard()
    assert p.run(5, A, "A").heard().all() and p.e.status().state == "playing"


def test_waiting_for_the_whole_head_start_is_as_before(monkeypatch):
    p = Player(monkeypatch).run(58, A, "A")
    assert not p.heard().any()
    monkeypatch.setattr(p.e, "_afford", lambda: pytest.fail("nothing has to be planned again"))
    p.run(6, A, "A")
    assert p.heard()[-3:].all()


def test_mix_planned_for_the_whole_head_start_is_planned_again(monkeypatch):
    """The end of A and most of the opening of B are stored when the listener starts the music."""
    p = Player(monkeypatch, lead=200).run(103, A, "A").run(50, B, "B")
    e = p.e
    assert e.pending and e.state == "buffering"
    planned = e.pending[0]
    costs = planned.drain / SR
    monkeypatch.setattr(engine, "LOW", int(e.lead / SR - costs) + 5)     # so that it would leave too little
    e.start_now()
    p.run(1, B, "B")
    assert costs > 10 and not any(s is planned for s in e.pending)
    p.run(15, B, "B")
    assert len(e.pending) == 1 and e.tracks[1].state == "done" and "straight" not in e.tracks[1].how
    p.heard()
    assert p.run(75, B, "B").heard()[:-20].all()                # through the mix without a gap


def test_what_is_stored_plays_at_once_when_the_music_has_stopped(monkeypatch):
    p = Player(monkeypatch).run(12, A, "A").run(6, there=False)
    assert p.e.status().rest > 5
    p.heard()
    p.e.start_now()
    assert p.run(5, there=False).heard().all()


def test_another_song_picked_while_filling(monkeypatch, caplog):
    """As it happened: 12 s of a song, then the player was gone for 11 s, then another song."""
    caplog.set_level(logging.INFO)
    p = Player(monkeypatch).run(12, A, "A").run(11, there=False)
    assert p.e.state == "buffering" and p.e.status().rest > 5
    p.run(45, B, "B")
    assert not p.heard().any()                      # it goes on filling, and nothing is heard meanwhile
    assert p.e.status().rest == 0
    p.run(20, B, "B")
    assert p.heard()[-8:].all() and p.e.state == "playing"
    assert p.leads[-1] > 45 and "straight" not in p.e.tracks[-1].how
    assert "the music stopped after 12 s" in caplog.text and "it is back after" in caplog.text


@pytest.mark.parametrize("there", [True, False])
def test_what_is_stored_is_played_when_nothing_comes_back(monkeypatch, caplog, there):
    """The app has reached the end of its only song, or it is gone."""
    caplog.set_level(logging.INFO)
    x = A[:30 * SR]
    p = Player(monkeypatch).run(30, x, "A").run(engine.WAITS - 1, name="A", there=there)
    assert not p.heard().any()
    p.run(45, name="A", there=there)
    y = p.heard()
    assert 28 <= y.sum() <= 31 and y[:12].any()     # all of it, once
    assert p.e.state == "waiting" and "nothing came back" in caplog.text
    p.run(65, B, "B")                               # and the next song fills the head start as ever
    assert p.leads[-1] > 55


def test_a_playlist_that_ends_is_played_out_at_once(monkeypatch):
    x = A[:90 * SR]
    p = Player(monkeypatch).run(90, x, "A")
    assert p.e.state == "playing"
    p.heard()
    p.run(50, name="A")
    assert p.heard()[:-1].all()


def test_a_change_is_not_planned_before_the_music_is_back(monkeypatch):
    """With only a few seconds of the next song it would be played straight through."""
    p = Player(monkeypatch, lead=120).run(80, A, "A").run(6, B, "B").run(12, there=False)
    assert p.e.tracks[1].state != "done"
    p.run(32, B, "B")
    assert not p.heard().any()
    p.run(20, B, "B")
    assert "140 to 142 BPM" in p.e.tracks[1].how and p.heard()[-15:].all()


def test_pause_during_the_wait(monkeypatch):
    p = Player(monkeypatch).run(30, A, "A").run(10, there=False)
    p.e.hold()
    p.run(60, there=False)
    assert not p.heard().any()
    p.e.resume(keep_ended=True)
    p.run(40, there=False)
    assert 28 <= p.heard().sum() <= 31


class Widget(dict):
    """Stands in for a label or a button."""

    def __getattr__(self, name):
        return lambda *a, **kw: None


def test_the_window_says_what_it_waits_for(monkeypatch):
    p = Player(monkeypatch).run(30, A, "A")
    a = ui.App.__new__(ui.App)
    for name in ("left", "hardware", "help", "play", "skip", "drop", "bar", "next", "how", "lead", "artist", "state",
                 "title", "note", "first", "cancel", "about", "edm", "setup", "canvas"):
        setattr(a, name, Widget())
    shown = []
    a.stage = SimpleNamespace(decks=Decks(), show=lambda now=None, *rest: shown.append(now))
    a.hint, a.bar_at, a.shrink_at, a.mini, a._arrange = "", 0, 0, None, lambda *buttons: None
    a.engine, a.io, a.media = p.e, SimpleNamespace(level=1), SimpleNamespace(error="", f=p.f, elsewhere="")
    a.listener, a.loading, a.problem = SimpleNamespace(hardware="", notes=[]), "", ""
    a._show()
    assert a.title["text"].startswith("Music Starts in 30") and a.artist["text"].startswith("Listening ahead. Play Now")
    assert a.play["text"] == "Play Now"
    assert shown[-1].title == "A"                               # it lies on a deck already
    p.run(10, there=False)
    a._show()
    assert a.title["text"] == "The Music Has Stopped"
    assert a.artist["text"] == "Waiting for it to go on. What is stored plays in 13 s"
    p.run(5, B, "B")
    a._show()
    assert a.title["text"].startswith("Music Starts in 2")
