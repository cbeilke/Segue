"""Music services pause when they have seen nobody for some hours. Segue presses play again then, but only
when nobody at the PC can have made that pause."""
import json
import logging

import numpy as np
import pytest

from sim import song
from segue import SR, engine, media, settings
from segue.engine import Engine
from segue.media import AWAY, PAUSED, PLAYING, PRESSES, SETTLED, Follower
from test_drops import Drums

BLOCK = SR // 10
HOURS = 3 * 3600.0
A, B = song(140, bars=60, seed=1)[0], song(142, bars=60, seed=2)[0]


class Service:
    """A music app that pauses by itself, the real Follower and an Engine, in virtual time."""

    def __init__(self, monkeypatch, songs, stops=(), keep=True, away=HOURS, obeys=True, slow=1.0, **kw):
        self.now, self.out, self.asked = 1000.0, [], []
        monkeypatch.setattr(engine.time, "monotonic", lambda: self.now)
        self.e = Engine(Drums(), lead=kw.pop("lead", 60), max_blend=40, on_filled=self.pause, **kw)
        self.f = Follower(self.e, keep)
        self.away, self.obeys, self.slow = away, obeys, slow
        self.f.nobody, self.f.go_on = lambda: self.away, self.go_on
        self.songs, self.stops = list(songs), list(stops)   # stops: seconds of music after which it pauses
        self.i, self.at, self.played = 0, 0, 0
        self.playing, self.starts = True, None

    def pause(self):
        self.playing = False

    def go_on(self):
        self.asked.append(self.now)
        if self.obeys and self.starts is None:
            self.starts = self.now + self.slow

    def run(self, seconds):
        for _ in range(int(seconds * 10)):
            if self.starts is not None and self.now >= self.starts:
                self.playing, self.starts = True, None
            if self.stops and self.played >= self.stops[0] * SR:
                self.playing = False
                self.stops.pop(0)
            name, x = self.songs[self.i]
            part = np.zeros((BLOCK, 2), np.float32)
            if self.playing:
                part[:len(x[self.at:self.at + BLOCK])] = x[self.at:self.at + BLOCK]
                self.at += BLOCK
                self.played += BLOCK
            self.f.update(self.now, name, "Artist", name, PLAYING if self.playing else PAUSED,
                          min(self.at, len(x)) / SR, len(x) / SR)
            self.e.feed(part)
            if self.at >= len(x):
                if self.i + 1 < len(self.songs):
                    self.i, self.at = self.i + 1, 0
                else:
                    self.playing = False
            self.now += 0.1
            self.out.append(self.e.read(BLOCK))
            self.e.tick()
        return self

    def heard(self):
        """Loudness of each second that has left Segue, and forgets it."""
        y = np.abs(np.concatenate(self.out)).max(1)
        self.out.clear()
        return y[:len(y) // SR * SR].reshape(-1, SR).max(1) > 0.01


def same(tl, x, seconds):
    """Whether what was captured is the song without a gap, apart from silence of a few samples at the stop."""
    y = tl.get(tl.tail, tl.tail + int(seconds * SR))
    x = x[np.flatnonzero(np.abs(x).max(1) > 1e-3)[0]:]
    y = y[np.flatnonzero(np.abs(y).max(1) > 1e-3)[0]:]
    n = min(len(x), len(y))
    return n > (seconds - 2) * SR and np.abs(x[:n] - y[:n]).max() < 1e-3


def test_a_recording_goes_on_by_itself(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    p = Service(monkeypatch, [("A", A), ("B", B)], stops=[40], whole=True).run(80)
    assert len(p.asked) == 1 and p.playing and not p.e.paused and p.e.state == "recording"
    assert p.e.tl.head > 75 * SR
    assert "paused by itself, 40 s into a song of" in caplog.text and "nobody at the PC for 180 min" in caplog.text
    assert "the music goes on after 1 s" in caplog.text
    p.run(60)
    assert [t.title for t in p.e.tracks] == ["A", "B"]


def test_nothing_is_missing_from_the_recording(monkeypatch):
    p = Service(monkeypatch, [("A", A)], stops=[40], whole=True).run(70)
    assert same(p.e.tl, A, 65)


def test_the_listener_does_not_hear_the_stop(monkeypatch):
    """Live, the head start covers it, however slowly the player follows."""
    p = Service(monkeypatch, [("A", A), ("B", B)], stops=[80], slow=8.0).run(62)
    p.heard()
    p.run(60)
    assert p.heard().all() and p.playing and p.asked and p.e.state == "playing"


@pytest.mark.parametrize("how", [dict(away=0.5), dict(away=AWAY - 1), dict(keep=False)])
def test_a_pause_by_a_person_stays_a_pause(monkeypatch, how):
    p = Service(monkeypatch, [("A", A)], stops=[80], **how).run(90)
    assert not p.asked and p.e.paused and not p.playing


def test_a_player_that_does_not_follow(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    p = Service(monkeypatch, [("A", A)], stops=[40], whole=True, obeys=False).run(200)
    assert len(p.asked) == PRESSES and p.e.paused and p.e.state == "recording"
    assert abs(p.e.tl.head / SR - 40) < 1 and "the music stays paused" in caplog.text
    p.playing = True                                 # the listener is back and presses play
    p.run(20)
    assert not p.e.paused and p.e.tl.head > 58 * SR


def test_a_second_pause_soon_after_is_respected(monkeypatch):
    """Such as one made on the headphones, which Windows does not count as use of the PC."""
    p = Service(monkeypatch, [("A", A)], stops=[40, 50], whole=True).run(80)
    assert len(p.asked) == 1 and p.e.paused


def test_it_helps_every_time(monkeypatch):
    p = Service(monkeypatch, [("A", A), ("B", B)], stops=[20, 25 + SETTLED], whole=True).run(130)
    assert len(p.asked) == 2 and p.playing and not p.e.paused


def test_somebody_comes_back_meanwhile(monkeypatch):
    p = Service(monkeypatch, [("A", A)], stops=[40], whole=True, obeys=False).run(43)
    assert len(p.asked) == 1 and not p.e.paused
    p.away = 0.0
    p.run(20)
    assert len(p.asked) == 1 and p.e.paused


def test_what_segue_stops_is_not_started_again(monkeypatch):
    p = Service(monkeypatch, [("A", A), ("B", B)], lead=45).run(50)
    p.e.hold()
    p.run(60)
    assert not p.playing and not p.asked and p.e.paused        # it was full
    p = Service(monkeypatch, [("A", A), ("B", B)], whole=True).run(120)
    p.e.play_mix()
    p.run(20)
    assert not p.playing and not p.asked


def test_the_end_of_a_playlist_is_not_a_pause(monkeypatch):
    p = Service(monkeypatch, [("A", A), ("B", B)], whole=True).run((len(A) + len(B)) / SR + 60)
    assert not p.asked and p.e.state in ("planning", "playing")


def test_a_pause_in_a_quiet_passage(monkeypatch):
    x = A.copy()
    x[38 * SR:40 * SR] = 0
    p = Service(monkeypatch, [("A", x)], stops=[40], whole=True).run(70)
    assert len(p.asked) == 1 and p.playing and p.e.state == "recording"


def test_player_that_vanishes_while_it_is_asked(monkeypatch):
    p = Service(monkeypatch, [("A", A), ("B", B)], stops=[80], obeys=False).run(83)
    assert p.asked and not p.e.paused
    p.f.gone()
    p.run(5)
    assert p.f.asking is None and len(p.asked) == 1
    p.playing = True
    p.run(20)
    assert not p.e.paused and not p.e.ended and p.e.state == "playing"


def test_seconds_since_the_pc_was_used(monkeypatch):
    assert 0 <= media.untouched() < 50 * 86400
    monkeypatch.setattr(media.ctypes, "windll", None, raising=False)
    assert media.untouched() == 0


def test_settings_from_before(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "HOME", tmp_path)
    (tmp_path / "settings.json").write_text(json.dumps(dict(lead=120, edm=True)), "utf-8")
    s = settings.Settings.load()
    assert s.keep and s.edm and s.lead == 120
    s.keep = False
    s.save()
    assert not settings.Settings.load().keep
