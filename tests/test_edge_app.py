"""YouTube Music as an app that was installed from Edge or Chrome. Windows calls the first one after its website, so
nothing in its name says that its sound comes from Edge. Seen live: "Song 1" as the next song, and a player that
Segue could neither pause nor start again."""
import numpy as np
import pytest

from sim import song
from segue import SR, cable, engine
from segue.analysis import Listener
from segue.engine import Engine
from segue.media import PAUSED, PLAYING, Follower, MediaSession

BLOCK = SR // 10
EDGE, CHROME = "music.youtube.com-5929C7FA_a7c0dqx4dpjha!App", "Chrome._crx_cinhimbnkkghhklpknlkffjgod"
SONGS = [song(b, 40, seed=i)[0] for i, b in enumerate((120, 124, 122, 126))]


class App:
    """The player, the real Follower, MediaSession._follow and Engine, in virtual time. `rests`: seconds for which the
    player says "paused" while it loads the next song. The meter of Windows falls a moment after the sound."""

    def __init__(self, monkeypatch, name, program, rests=1.0, meter=0.4, lead=40):
        self.now, self.name, self.program, self.rests, self.meter = 1000.0, name, program, rests, meter
        monkeypatch.setattr(engine.time, "monotonic", lambda: self.now)
        monkeypatch.setattr(cable, "programs", lambda: {program: self.now - self.heard < meter})
        self.e = Engine(Listener(use_ai=False), lead=lead, on_filled=lambda: self.ask(PAUSED))
        self.m = MediaSession(Follower(self.e))
        self.m.f.nobody = lambda: 0.0
        self.i, self.at, self.rest, self.status, self.heard = 0, 0, 0.0, PLAYING, 0.0
        self.reached, self.missed, self.apps, self.steps, self.play = 0, 0, [], 0, True

    def ask(self, status):
        """What try_pause and try_play do. They need a player to talk to."""
        if self.m.app == self.name:
            self.reached, self.status = self.reached + 1, status
        else:
            self.missed += 1

    def pause_button(self):
        self.e.hold()

    def play_button(self):
        over = self.e.ended
        self.e.resume(keep_ended=True)
        if not over:
            self.m.f.expect(True, self.now)
            self.ask(PLAYING)

    def run(self, seconds):
        for _ in range(int(seconds * 10)):
            self.now += 0.1
            self.steps += 1
            x, song_ = np.zeros((BLOCK, 2), np.float32), SONGS[self.i]
            if self.rest > 0:
                self.rest -= 0.1
            elif self.status == PLAYING:
                x[:] = song_[self.at:self.at + BLOCK]
                self.at += BLOCK
                self.heard = self.now
                if self.at + BLOCK > len(song_):
                    self.i, self.at, self.rest = self.i + 1, 0, self.rests
            self.e.feed(x)
            if self.steps % 2 == 0:
                self.poll()
            self.e.read(BLOCK)
            self.e.tick()

    def poll(self):
        status = PAUSED if self.rest > 0 else self.status
        app = self.m._follow(self.now, {self.name: status})
        self.apps.append(app)
        if app == self.name:
            self.m.f.update(self.now, f"Title {self.i}", "Artist", "", status, self.at / SR, len(SONGS[self.i]) / SR)
        elif app in (self.m.programs or {}):
            self.m.f.by_ear(self.now, app, self.m.programs[app])
        elif app:
            self.m.f.gone()

    def titles(self):
        return [t.title for t in self.e.tracks]


@pytest.mark.parametrize("name, program", [(EDGE, "msedge"), (CHROME, "chrome"), ("Some.Player", "odd")],
                         ids=["edge", "chrome", "unknown"])
class TestInstalledApp:
    def test_songs_keep_their_names(self, monkeypatch, name, program):
        a = App(monkeypatch, name, program)
        a.run(170)
        assert set(a.apps) == {name} and a.titles()[-2:] == ["Title 1", "Title 2"], (a.titles(), set(a.apps))

    def test_pause_and_play_reach_it(self, monkeypatch, name, program):
        a = App(monkeypatch, name, program)
        a.run(60)
        a.pause_button()
        a.run(45)                                       # the head start fills up, then the player is asked to stop
        assert a.status == PAUSED and a.e.paused and not a.e.ended and a.reached == 1 and not a.missed
        assert not any(t.startswith("Song ") for t in a.titles()), a.titles()
        a.play_button()
        a.run(5)
        assert a.status == PLAYING and not a.e.paused and a.reached == 2 and not a.missed, a.titles()

    def test_paused_in_the_player_itself(self, monkeypatch, name, program):
        a = App(monkeypatch, name, program)
        a.run(60)
        a.status = PAUSED
        a.run(20)
        assert a.e.paused and not a.e.ended and set(a.apps) == {name}, (a.titles(), set(a.apps))
        a.status = PLAYING
        a.run(5)
        assert not a.e.paused and not any(t.startswith("Song ") for t in a.titles()), a.titles()
