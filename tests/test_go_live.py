"""From a recorded mix (listen first) on into live music, without a gap and without a song starting again."""
import logging

import numpy as np
import pytest

from sim import edm, song
from segue import SR, engine
from segue.engine import Engine
from segue.media import PAUSED, PLAYING, Follower
from test_drops import Drums, L

BLOCK = SR // 10


class Player:
    """A music app with a playlist, the real Follower and an Engine, in virtual time."""

    def __init__(self, songs, monkeypatch, lead=60, listener=None, starts=True, delay=3, gap=0, **kw):
        self.songs = [x for x, _ in songs]
        self.i, self.at, self.on, self.now = 0, 0, True, 1000.0
        self.starts, self.wake, self.sleep, self.delay, self.gap = starts, None, None, delay, gap
        self.did, self.out, self.state = [], [], []
        monkeypatch.setattr(engine.time, "monotonic", lambda: self.now)
        self.e = Engine(listener or Drums(), lead=lead, max_blend=40, whole=True, on_filled=self.pause,
                        on_live=self.listen, on_need_next=self.next, **kw)
        self.f = Follower(self.e)

    def pause(self):
        self.did.append("pause")
        self.sleep = 3                                          # it stops a moment later

    def listen(self):
        self.did.append("listen")
        self.f.join()
        self.f.expect(True, self.now)
        if self.starts:
            self.wake = self.delay

    def next(self):
        self.did.append("next")
        self.i, self.at = (self.i + 1) % len(self.songs), 0

    def step(self, read=True):
        for name, on in (("wake", True), ("sleep", False)):
            left = getattr(self, name)
            if left is not None:
                setattr(self, name, left - 1 if left else None)
                if not left:
                    self.on = on
        x = np.zeros((BLOCK, 2), np.float32)
        if self.i < len(self.songs):
            whole = self.songs[self.i]
            if self.on:
                part = whole[self.at:self.at + BLOCK]
                x[:len(part)] = part
                self.at += BLOCK
                if self.at >= len(whole) + self.gap * SR and self.i + 1 < len(self.songs):
                    self.i, self.at = self.i + 1, 0
                elif self.at >= len(whole):
                    self.on = self.i + 1 < len(self.songs)
            whole = self.songs[self.i]
            self.f.update(self.now, f"Song {self.i}", "Artist", f"Album {self.i}", PLAYING if self.on else PAUSED,
                          min(self.at, len(whole)) / SR, len(whole) / SR)
        self.e.feed(x)
        self.now += 0.1
        if read:
            self.out.append(self.e.read(BLOCK))
            self.state.append(self.e.state)
        self.e.tick()

    def run(self, seconds, until=lambda: False):
        for _ in range(int(seconds * 10)):
            self.step()
            if until():
                break
        return self

    def mix(self):
        """Ends the recording and waits until the mix is over, and a minute more."""
        self.e.play_mix()
        self.run(20, lambda: self.e.state == "playing")
        self.out.clear(), self.state.clear()
        self.run(600, lambda: self.e.joint is not None)
        assert self.e.joint is not None and not self.e.whole
        return self

    def heard(self):
        y = np.abs(np.concatenate(self.out)).max(1)
        return y[:len(y) // SR * SR].reshape(-1, SR).max(1)


def songs(n, bars=40):
    return [song(120 + 2 * (i % 3), bars=bars, seed=i) for i in range(n)]


def test_stopped_song_goes_on_where_it_was(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    p = Player(songs(5), monkeypatch).run(220)                  # 60 s into the third song
    assert p.i == 2 and p.did == []
    p.mix()
    assert p.did == ["pause", "listen"]
    left = p.e.lead - sum(s.drain for s in p.e.pending)         # overlaps that are still to come use some up
    assert 55 < left / SR < 66                                  # a head start before the end of the mix
    third, joint = p.e.tracks[-1], p.e.joint
    p.run(110)
    assert [t.title for t in p.e.tracks if t.title == "Song 2"] == ["Song 2"] and p.e.tracks[-1] is not third
    assert (p.heard() > 0.01).all() and set(p.state) == {"playing"} and not p.e.over
    # the recording and what came after are one song, to within the moment it takes to stop and start
    at = joint - third.start
    x, y = p.songs[2].mean(1), p.e.tl.get(joint - 2 * SR, joint + 2 * SR).mean(1)
    fits = [np.corrcoef(x[k:k + len(y)], y)[0, 1] for k in range(at - 3 * SR, at - SR, 480)]
    assert max(fits) > 0.8
    follows = next(t for t in p.e.tracks if t.title == "Song 3")
    assert follows.state == "done" and "bars" in follows.how
    text = caplog.text
    assert "the listener wants to hear the mix" in text and "listening to the music app again" in text
    assert "live music follows the mix" in text


def test_everything_is_heard_once(monkeypatch):
    """No splice or jump at the place where the recording and the live music meet."""
    p = Player(songs(4), monkeypatch, listener=L).run(210).mix()
    joint = p.e.joint
    p.run(20)
    y = p.e.tl.get(joint - SR // 2, joint + SR // 2)
    jumps = np.abs(np.diff(y.mean(1)))
    assert jumps[SR // 2 - 100:SR // 2 + 100].max() <= 1.2 * np.abs(np.diff(p.songs[2].mean(1))).max()
    level = np.sqrt((y.mean(1).reshape(-1, SR // 20) ** 2).mean(1))
    assert level.min() > 0                                      # no hole from the player's pause


def test_song_that_had_hardly_begun_is_not_lost(monkeypatch):
    p = Player(songs(4), monkeypatch).run(175)                  # 15 s of the third song
    p.mix()
    assert [t.title for t in p.e.tracks][-1] == "Song 2" and p.e.tracks[-1].state != "done"
    p.run(120)
    third = next(t for t in p.e.tracks if t.title == "Song 2")
    assert third.state == "done" and "bars" in third.how        # mixed in as soon as enough of it was heard
    assert (p.heard() > 0.01).all()


def test_another_song_is_mixed_in_where_the_recording_stopped(monkeypatch):
    p = Player(songs(5), monkeypatch).run(220)
    p.e.play_mix()
    p.run(20, lambda: p.e.state == "playing")
    p.i, p.at = 4, 0                                            # the listener chooses something else meanwhile
    p.out.clear()
    p.run(600, lambda: p.e.joint is not None)
    joint = p.e.joint
    p.run(55)
    new = p.e.tracks[-1]
    assert new.title == "Song 4" and new.start == joint and new.skipped and not p.e.skip
    assert new.state == "done" and "straight" not in new.how
    assert (p.heard() > 0.005).all()


def test_playlist_that_is_over_does_not_play_its_last_song_again(monkeypatch):
    p = Player(songs(3), monkeypatch)
    p.run(400, lambda: p.e.state == "playing")                  # it noticed the end by itself
    assert p.e.state == "playing" and not p.on
    p.at = 0                                                    # what apps do when asked to play again
    p.run(600, lambda: "next" in p.did)
    assert "next" in p.did
    p.run(40)
    assert p.e.tracks[-1].title == "Song 0" and not p.e.skip
    assert "Song 2" not in [t.title for t in p.e.tracks if t.start >= p.e.joint]


def test_mix_plays_to_its_end_when_nothing_follows(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    p = Player(songs(4), monkeypatch, starts=False).run(220).mix()
    p.run(110)
    assert p.did == ["pause", "listen", "listen", "listen"]     # asked three times, then left alone
    assert p.e.state == "waiting" and not p.e.paused and not p.e.lead
    loud = p.heard()
    end = int(np.flatnonzero(loud > 0.01)[-1])
    assert (loud[:end] > 0.01).all() and loud[end - 1] < 0.5 * loud[end - 12:end - 8].mean()  # fades out
    assert "no music has followed" in caplog.text
    p.i, p.at, p.on = 3, 0, True                                # music later on starts like any other
    p.run(75)
    assert p.e.state == "playing" and p.e.status().now.title == "Song 3" and p.heard()[-5:].min() > 0.01


def test_song_that_had_hardly_begun_is_left_out_when_nothing_follows(monkeypatch):
    p = Player(songs(4), monkeypatch, starts=False).run(175).mix()
    p.run(110)
    assert p.e.tracks[-1].title == "Song 1" and p.e.state == "waiting"


def test_player_that_does_not_start_cannot_pause_the_mix(monkeypatch):
    p = Player(songs(4), monkeypatch, starts=False).run(220).mix()
    p.run(5)
    assert not p.e.paused and not p.e.ended and p.f.playing is False
    p.e.hold()                                                  # the listener's own button still does
    assert p.e.paused and not p.e.read(BLOCK).any()
    p.e.resume(keep_ended=True)
    assert p.e.read(BLOCK).any()


def test_mix_shorter_than_the_head_start_goes_live_at_once(monkeypatch):
    p = Player(songs(3, 30), monkeypatch, lead=240).run(100)
    p.mix()
    assert p.did == ["pause", "listen"] and len(p.out) < 30
    p.run(60)
    assert (p.heard() > 0.005).all() and p.e.lead / SR > 30


def test_changes_of_the_mix_stay_as_planned(monkeypatch):
    p = Player([edm(b, times=2, seed=b)[:2] for b in (128, 127, 126, 128)], monkeypatch, edm=True, lead=120)
    p.run(300)
    p.mix()
    planned = {id(s) for s in p.e.pending}
    how = [t.how for t in p.e.tracks]
    p.run(20)
    assert planned >= {id(s) for s in p.e.pending} and [t.how for t in p.e.tracks][:len(how)][-2:] == how[-2:]


def test_old_audio_is_given_back(monkeypatch):
    p = Player(songs(9), monkeypatch, listener=L).run(300).mix()
    p.run(330)
    tl = p.e.tl
    assert tl.tail > 0 and (tl.head - tl.tail) / SR < 60 + 180 + 30
    assert p.e.joint is None and tl.cap == 240 * SR


def test_program_without_titles_is_followed(monkeypatch):
    p = Player(songs(4), monkeypatch, listener=L)
    f, e = p.f, p.e

    def by_ear(now, *a):
        f.by_ear(now, "Radio", p.on)
    monkeypatch.setattr(f, "update", by_ear)
    p.run(220).mix()
    p.run(3)
    assert e.tracks[-1].title.startswith("Song ") and e.tracks[-1].start == e.joint
    p.run(60)
    assert (p.heard() > 0.005).all()


@pytest.mark.parametrize("left, same", [(30, True), (33, True), (75, False), (None, True)])
def test_the_same_song_from_its_start_is_another_one(left, same):
    e = Engine(L, lead=60, whole=True, on_live=lambda: None)
    x = songs(1)[0][0]
    e.track("A", "X")
    e.feed(x[:50 * SR])
    e.ends_in(30)
    e.play_mix()
    e.pause()
    for _ in range(3):
        e.tick()
    assert e.joint == e.tl.head
    e.track("A", "X", left=left)
    assert (len(e.tracks) == 1) == same
