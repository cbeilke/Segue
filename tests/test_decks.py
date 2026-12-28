"""The window of a1.00: which record lies where, covers, the glow on the beat, and what a click does."""
import asyncio
import json
import pathlib
import subprocess
import sys
import time
import tkinter as tk
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from sim import Sim, attacks, song
from segue import SR, covers, decks, media, mixer, stage, ui
from segue import settings as st
from segue.engine import Status, Track
from segue.media import Follower, MediaSession
from segue.mixer import Splice
from test_drops import pair
from test_engine import L, Split, transition
from test_media import Rec
from test_variety import mix

A, B, C = Track("Aaa", "one"), Track("Bbb", "two"), Track("Ccc", "three")


# --- which record lies where -----------------------------------------------------------------------

def test_the_next_song_takes_the_place_of_the_one_that_is_over():
    d = decks.Decks()
    assert d.show(A) == [0] and d.role(0) == "PLAYING" and d.role(1) == ""
    assert d.show(A, B) == [1] and d.role(1) == "UP NEXT"
    assert d.turns(0) and not d.turns(1)                        # the next one waits
    assert d.show(A, B, mixing=True) == [] and d.role(1) == "MIXING IN"
    assert d.turns(0) and d.turns(1)                            # and starts to turn with the mix
    assert d.show(B, C, mixing=True) == [] and d.live == 1      # the mix has handed over, both still sound
    assert d.songs == [A, B] and d.role(0) == "FADING OUT" and d.turns(0)
    assert d.show(B, C) == [0] and d.songs == [C, B]            # only then the next record is put on
    assert not d.turns(0) and d.turns(1) and d.role(0) == "UP NEXT"
    assert not d.turns(1, going=False)


def test_songs_that_are_not_mixed_change_decks_as_well():
    d = decks.Decks()
    d.show(A, B)
    assert d.show(B, C) == [0] and d.live == 1 and d.songs == [C, B]
    d.show(A)                                                   # another song than the one that was up next
    assert d.live == 0 and d.songs == [A, None]
    assert d.show(None) == [0] and d.songs == [None, None] and not d.turns(0)


def test_glow_takes_on_a_new_color_with_each_beat():
    h = np.array([decks.hue(b) for b in np.arange(-1, 13, 0.05)]) * decks.COLORS
    assert (np.diff(h) > 0).all() and np.allclose([decks.hue(k) * decks.COLORS for k in range(12)], range(12))
    assert np.diff(h).max() < 0.1                               # it fades all the way, without a step
    assert decks.hue(3.25) * decks.COLORS > 3.4                 # and moves off on the beat


# --- pictures --------------------------------------------------------------------------------------

def test_a_cover_is_cut_to_its_middle_and_keeps_its_colors():
    x = np.zeros((40, 100, 4), np.uint8)
    x[..., 3] = 255
    x[:, :30], x[:, 30:50], x[:, 50:70], x[:, 70:] = ((9, 9, 9, 255), (250, 20, 10, 255), (10, 30, 240, 255),
                                                      (9, 9, 9, 255))
    y = covers.decode(decks.png(x), 64)
    assert y.shape == (64, 64, 3)
    assert np.abs(y[32, 10].astype(int) - (250, 20, 10)).max() < 4
    assert np.abs(y[32, 54].astype(int) - (10, 30, 240)).max() < 4
    assert covers.decode(b"no picture") is None and covers.decode(b"") is None


def test_colors_of_the_glow_are_all_about_as_bright():
    c = decks.rainbow(np.arange(0, 1, 1 / 48))
    bright = c @ (0.3, 0.59, 0.11)
    assert bright.max() < 1.3 * bright.min() and c.min() >= 0 and (c * decks.GLOW).max() < 200
    assert np.allclose(decks.rainbow(0), decks.rainbow(1)) and np.abs(np.diff(c, axis=0)).max() < 40
    each = decks.rainbow(np.arange(decks.COLORS) / decks.COLORS)
    assert min(np.abs(each[i] - each[i - 1]).max() for i in range(decks.COLORS)) > 100      # clearly another color


def test_label_turns_and_the_needle_moves_inwards():
    art = np.zeros((64, 64, 3), np.uint8)
    art[:32] = 255                                              # white on top
    n = 2 * decks.LABEL + 4
    up, turned = decks.label(art, 0), decks.label(art, 180)
    assert up.shape == (n, n, 4) and up[0, 0, 3] == 0 and up[n // 2 - 30, n // 2, 3] == 255
    assert up[n // 2 - 30, n // 2, 0] > 240 > 20 > turned[n // 2 - 30, n // 2, 0]
    right = decks.label(art, 90)                                # clockwise, like a record
    assert right[n // 2, n // 2 + 30, 0] > 240 and right[n // 2, n // 2 - 30, 0] < 20
    way = [decks.needle(t) for t in (None, 0, 0.3, 1)]
    assert way == sorted(way, reverse=True) and way[-1] > decks.LABEL and way[0] > decks.R > way[1]
    for reach in way:
        a = decks.arm_angle(reach)
        x, y = decks.PIVOT[0] + decks.ARM * np.cos(a), decks.PIVOT[1] + decks.ARM * np.sin(a)
        assert abs(np.hypot(x, y) - reach) < 0.01


def test_glow_leaves_the_records_dark():
    (x, y), _ = decks.AT
    g, plain = decks.Glow(), decks.backdrop(decks.table()).astype(int)
    assert np.array_equal(g.picture(0.3, 0), plain)             # it starts from the ordinary window
    more = g.picture(0, 1) - plain
    assert more[y, x + 90].max() < 40 and more[y - decks.PLATTER - 4, x].max() > 100
    at = decks.H // 2
    assert more[at, 2].argmax() == 0 and more[at, -3].argmin() == 1            # red on the left, magenta on the right
    later = g.picture(1 / decks.COLORS, 1) - plain
    assert later[at, 2].argmin() == 2 and later[at, -3].argmax() == 0          # a beat later yellow, and red there


def test_glow_of_the_mini_player_is_the_same_at_half_the_size():
    (x, y), _ = (decks.small(*at) for at in decks.AT)
    x, y, far = int(x), int(y), decks.PLATTER // 2
    g, plain = decks.Glow(True), decks.backdrop(decks.small_table()).astype(int)
    assert plain.shape == (decks.MINI[1], decks.MINI[0], 3) and np.array_equal(g.picture(0.3, 0), plain)
    more = g.picture(0, 1) - plain
    assert more[y, x + 45].max() < 40 and more[y + far + 4, x].max() > 100
    assert more[-3, 40].max() > 60 and more[2, 190].max() > 60                 # its own edges, not those of the window
    assert np.abs(plain - decks.backdrop(decks.table())[decks.TOP::2, ::2][:decks.MINI[1]].astype(int)).mean() < 4


def test_half_a_picture_keeps_its_colors_and_its_place():
    x = np.zeros((8, 8, 4), np.uint8)
    x[:, :3] = (200, 100, 40, 255)                              # an edge in the middle of a pixel of the small one
    y = decks.half(x)
    assert y.shape == (4, 4, 4) and y.dtype == np.uint8
    assert y[0].tolist() == [[200, 100, 40, 255], [200, 100, 40, 128], [0, 0, 0, 0], [0, 0, 0, 0]]
    for picture in (decks.label(decks.plain_label(1, (9, 9, 9)), 0), decks.mark(30)[0], decks.arm(1.7)):
        assert picture.shape[0] % 2 == picture.shape[1] % 2 == 0               # or it would sit half a pixel off


def test_sign_shows_bars_or_a_triangle():
    bars, triangle = decks.sign(True).astype(int), decks.sign(False).astype(int)
    assert bars[22, 22, 0] > 200 > 60 > triangle[22, 22, 0]     # between the bars there is a gap
    assert bars[22, 16, 0] < 60 and triangle[14, 30, 0] > 200 and bars[0, 0, 3] == triangle[0, 0, 3] == 0
    assert (decks.sign(True, True)[4, 22] > decks.sign(True)[4, 22])[1]        # lighter under the mouse


# --- beats of a mix --------------------------------------------------------------------------------

def off(s, lo=0.0, hi=None):
    """How far the hi-hats are from the beats of a mix, in ms."""
    t = s.beats[(s.beats > lo + SR) & (s.beats < (hi or len(s.audio)) - SR)]
    assert len(t) > 6
    return np.abs(attacks(s.audio.sum(1), t))


def right(s, bpm_a, bpm_b):
    assert (np.diff(s.beats) > 0).all() and s.beats[0] >= 0 and s.beats[-1] < len(s.audio) + SR
    step = np.median(np.diff(s.beats)) / SR
    assert 60 / max(bpm_a, bpm_b) - 0.02 < step < 60 / min(bpm_a, bpm_b) + 0.02


@pytest.mark.parametrize("style", ["parts", "filter", "swap", "chop", "echo", "build", "riser", "spin", "dive", "jet",
                                   "gate", "half", "breakdown", "phone", "scratch"])
def test_glow_knows_the_beats_of_an_overlap(style):
    _, s = mix(style)
    assert s.kind == style
    right(s, 120, 124)
    assert np.median(off(s)) < 12 and np.median(np.diff(s.beats)[-4:]) == pytest.approx(60 / 124 * SR, rel=0.01)


@pytest.mark.parametrize("style", ["echo", "build", "riser", "spin", "brake", "reverse", "wind", "wash", "freeze"])
def test_glow_knows_the_beats_of_a_change_of_tempo(style):
    _, s = transition(song(120, 40), song(90, 45, seed=5), budget=5, listener=L, effects=(style,))
    assert s.kind == style
    right(s, 120, 90)
    before = s.beats[(s.beats > 0.2 * SR) & (s.beats < s.b_at - 4 * SR)]
    if len(before):
        assert np.median(np.abs(attacks(s.audio.sum(1), before))) < 12
    after = s.beats[(s.beats > s.b_at + 0.2 * SR) & (s.beats < len(s.audio) - 0.1 * SR)]
    if len(after) and style not in ("wash", "freeze"):          # there the old song still rings
        assert np.median(np.abs(attacks(s.audio.sum(1), after))) < 12


def test_glow_knows_the_beats_from_drop_to_drop():
    from segue.drops import mix_drops
    tl, at = pair(128, 126)
    s = mix_drops(tl, Split(), *at, 10 * SR)
    right(s, 126, 128)
    assert np.abs(s.beats - s.b_at).min() < 0.03 * SR           # the drop itself


def test_ticks_need_a_grid():
    assert len(mixer.ticks(None, 0, 0, SR)) == 0


# --- what the engine tells -------------------------------------------------------------------------

def test_status_follows_the_mix():
    s = Sim(L, [(song(120, 40)[0], None), (song(124, 40, seed=5)[0], None)], lead=60, max_blend=40)
    seen = []
    old = s.step

    def step(feed=True):
        old(feed)
        seen.append(s.e.status())
    s.step = step
    s.run()
    heard = [x for x in seen if x.mixing]
    assert heard and all(0 <= x.into <= len(x.mixing.audio) for x in heard)
    assert (np.diff([x.into for x in heard]) >= 0).all()
    first, last = heard[0], heard[-1]
    assert first.now is not last.now and first.next is last.now
    assert all((x.now is first.now) == (x.into < x.mixing.b_at) for x in heard)
    for now in (first.now, last.now):
        t = np.array([x.through for x in seen if x.now is now and x.through is not None])
        assert len(t) and (0 <= t).all() and (t <= 1).all() and t[-1] > 0.5 and (np.diff(t) > -0.1).all()


# --- covers from the player ------------------------------------------------------------------------

def test_cover_is_not_that_of_the_song_before(monkeypatch):
    m = MediaSession(Follower(Rec()))
    red, blue = (np.full((8, 8, 4), 255, np.uint8) for _ in range(2))
    red[..., 1:3], blue[..., :2] = 0, 0
    red, blue = decks.png(red), decks.png(blue)

    async def read(thumbnail):
        if thumbnail is KeyError:
            raise OSError("gone")
        return thumbnail
    monkeypatch.setattr(m, "_read", read)

    def look(song, thumbnail, now):
        m.loop.run_until_complete(m._look(song, SimpleNamespace(thumbnail=thumbnail), now))
    one, two = ("1", "a"), ("2", "a")
    look(one, red, 0)
    assert m.cover(one) is None                                 # too early to believe
    look(one, red, 1.1)
    assert m.cover(one)[90, 90].tolist() == [255, 0, 0]
    look(two, red, 100)
    look(two, red, 101.1)
    assert m.cover(two) is None                                 # still the one before
    look(two, KeyError, 104.5)
    look(two, blue, 113)
    assert m.cover(two)[90, 90].tolist() == [0, 0, 255] and m.cover(one) is not None
    m.loop.close()
    assert media.LOOKS[0] >= 1 and asyncio.iscoroutinefunction(MediaSession._read)


# --- the window ------------------------------------------------------------------------------------

class Quiet:
    """Stands in for the painter: works everything out at once."""
    def __init__(self):
        self.done, self.closed = stage.queue.SimpleQueue(), False

    def ask(self, name, work, first=5):
        for part in work():
            self.done.put((name, part))

    def is_alive(self):
        return True

    def stop(self):
        self.closed = True


@pytest.fixture(scope="module")
def root():
    """The only main window of the test process: Windows sometimes fails to load Tk a second time."""
    for attempt in range(5):
        try:
            r = tk.Tk()
            break
        except tk.TclError:
            if attempt == 4:
                raise
            time.sleep(0.3)
    r.withdraw()
    yield r
    r.destroy()


@pytest.fixture
def show(root):
    """A stage without songs, and a list of what its clicks did."""
    c, did = tk.Canvas(root, width=decks.W, height=decks.H), []
    s = stage.Stage(c, lambda key: None, lambda: did.append("play"), lambda: did.append("next"), did.append,
                    painter=Quiet())
    s.did, s.clock, s.at, s.looked = did, 100.0, 100.0, 0.0
    yield s
    s.close()
    c.destroy()


def move(s, monkeypatch, seconds, dt=0.05):
    for _ in range(int(round(seconds / dt))):
        s.clock += dt
        monkeypatch.setattr(stage.time, "monotonic", lambda: s.clock)
        wait = s.tick()
    return wait


def splice(bpm=120, seconds=20):
    return Splice(0, np.zeros((seconds * SR, 2), np.float32), 0, "swap", b_at=seconds * SR // 2,
                  beats=np.arange(0, seconds, 60 / bpm) * SR)


def test_records_turn_and_the_window_glows_during_a_mix(show, monkeypatch):
    s, m = show, splice()
    monkeypatch.setattr(stage, "full_screen", lambda: False)
    s.show(A, B, going=True, through=0.5)
    move(s, monkeypatch, 6)
    assert s.speed == [decks.SPEED, 0] and s.titles[0]["text"] == "Aaa" and s.roles[1]["text"] == "UP NEXT"
    assert not s.lit and s.fader < 0.01 and s.reach[0] < decks.needle(0.4) and s.reach[1] == decks.needle(None)
    hues, shown = [], []
    monkeypatch.setattr(decks.Glow, "picture", lambda self, hue, level: (shown.append(level), pic)[1])
    pic = np.zeros((decks.H, decks.W, 3), np.uint8)
    for k in range(120):                                        # 6 s of it
        s.show(A, B, m, int(k * 0.05 * SR), True, 0.9)
        assert move(s, monkeypatch, 0.05) == stage.FAST
        hues.append(s.hue * decks.COLORS)
    assert s.speed == [decks.SPEED] * 2 and s.lit == 1 and 0.2 < s.fader < 0.35
    assert shown[-1] == decks.GLOW and np.ptp(shown[-20:]) == 0 and (np.diff(shown) >= 0).all()   # it does not pulse
    late = np.array(hues[80:])
    assert late[-1] - late[0] == pytest.approx(39 * 0.05 * 2, abs=0.35)         # two colors a second at 120 BPM
    s.show(B, C, m, 15 * SR, True, 0.1)
    assert s.titles[0]["text"] == "Aaa" and s.roles[0]["text"] == "FADING OUT"
    s.show(B, C, None, 0, True, 0.1)
    move(s, monkeypatch, 3)
    assert s.titles[0]["text"] == "Ccc" and s.speed == [0, decks.SPEED] and not s.lit and s.fader > 0.99
    s.show(B, C, None, 0, False, 0.1, "PAUSED")
    assert move(s, monkeypatch, 5) == stage.STILL and s.roles[1]["text"] == "PAUSED"  # nothing to draw


def test_glow_can_be_switched_off_and_makes_way_for_a_game(show, monkeypatch):
    monkeypatch.setattr(stage, "full_screen", lambda: True)
    show.glow = False
    show.show(A, B, splice(), SR, True)
    assert move(show, monkeypatch, 3) == stage.SLOW and not show.lit


@pytest.mark.parametrize("bpm", [70, 128, 174, 240])
def test_one_color_per_beat_at_any_tempo(show, bpm):
    m = splice(bpm)
    show.going = False
    for k in (0, 1, 7, len(m.beats) - 1):
        for part in (0, 0.5, 0.9):
            show.mix = m.beats, m.beats[k] + part * 60 / bpm * SR, 0.0, len(m.audio)
            assert show.beat(0.0) == pytest.approx(k + part, abs=1e-3)


def test_colors_follow_a_mix_that_changes_its_tempo(show):
    beats = np.cumsum(np.linspace(0.5, 0.4, 40)) * SR           # from 120 to 150 BPM
    show.going = True
    show.mix = beats, 0, 10.0, 20 * SR
    assert [round(show.beat(10.0 + b / SR), 3) for b in beats[::6]] == list(range(0, 40, 6))


@pytest.mark.parametrize("beats", [(), (0, 0.5, 1.0), (0, 0.5, 1.0, 1.04, 1.6, 2.2, 9.0, 9.5)])
def test_colors_go_on_where_there_is_no_beat(show, beats):
    show.going, way = False, []
    for t in np.arange(0, 12, 0.05):
        show.mix = np.array(beats) * SR, t * SR, 0.0, 12 * SR
        way.append(show.beat(0.0))
    assert np.isfinite(way).all() and (np.diff(way) > 0).all() and way[-1] > 7


def click(s, x, y, to=None):
    s._pressed(SimpleNamespace(x=x, y=y))
    if to:
        s._dragged(SimpleNamespace(x=to, y=y))
    s._released(SimpleNamespace(x=to or x, y=y))


def test_clicks_on_the_records_and_the_crossfader(show):
    (x, y), (x2, _) = decks.AT
    fx, fy, far = stage.FADER
    click(show, x, y)
    click(show, fx - far, fy, fx + far)
    assert show.did == []                                       # nothing lies there yet
    show.show(A, B, going=True)
    click(show, x, y)
    click(show, x2, y)
    click(show, fx - far, fy, fx + far)
    assert show.did == ["play", "next", "next"]
    click(show, fx - far, fy, fx - far + 20)                    # let go too early: it goes back
    click(show, 380, 560)
    assert len(show.did) == 3
    show._moved(SimpleNamespace(x=x2, y=y))
    show._moved(SimpleNamespace(x=x2 + 1, y=y))
    show._moved(SimpleNamespace(x=5, y=5))
    assert show.did[3:] == [show._can(1), ""] and "crossfader" in show.did[3]
    show.show(A, B, splice(), SR, True)
    click(show, x2, y)
    click(show, fx - far, fy, fx + far)
    assert len(show.did) == 5                                   # it is being mixed in already


def test_while_paused_any_record_plays_and_nothing_moves_on(show):
    """Neither record turns then, so it is not seen which of them is the one that plays."""
    (x, y), (x2, _) = decks.AT
    fx, fy, far = stage.FADER
    show.show(A, B, going=False, role="PAUSED")
    click(show, x, y)
    click(show, x2, y)
    click(show, fx - far, fy, fx + far)
    assert show.did == ["play", "play"] and show._can(1) == show._can(0) == "Click the record to play"
    show.show(A, B, going=True)
    click(show, x2, y)
    assert show.did == ["play", "play", "next"]


def test_crossfader_has_to_be_pushed_and_not_just_clicked(show, monkeypatch):
    fx, fy, far = stage.FADER
    show.show(A, B, going=True)
    click(show, fx + far, fy)
    click(show, fx + far, fy, fx + far + 3)                     # a hand that shakes a little
    assert show.did == []
    now = [50.0]
    monkeypatch.setattr(stage.time, "monotonic", lambda: now[0])
    show._woke()                                                # this click brings the window to the front
    click(show, fx - far, fy, fx + far)
    assert show.did == []
    now[0] += 5
    click(show, fx - far, fy, fx + far)
    assert show.did == ["next"]


def test_click_that_brings_the_window_to_the_front_does_nothing_else(show, monkeypatch):
    (x, y), (x2, _) = decks.AT
    show.show(A, B, going=True)
    now = [50.0]
    monkeypatch.setattr(stage.time, "monotonic", lambda: now[0])
    for first, second in ((show._woke, show._pressed), (show._pressed, show._woke)):    # Windows may do either
        for step in (first, second):
            step(*[SimpleNamespace(x=x2, y=y)] * (step == show._pressed))
        show._released(SimpleNamespace(x=x2, y=y))
        now[0] += 5
    assert show.did == []
    click(show, x2, y)
    assert show.did == ["next"]
    show._pressed(SimpleNamespace(x=x2, y=y))
    show._released(SimpleNamespace(x=x, y=y))                   # let go somewhere else
    assert show.did == ["next"]


def test_pictures_of_songs_that_are_gone_are_forgotten(show, monkeypatch):
    songs = [Track(f"song {i}", "x") for i in range(12)]
    for a, b in zip(songs, songs[1:]):
        show.show(a, b, going=True)
        move(show, monkeypatch, 4, 0.1)
    kept = [n for n in show.pictures if n[0] == "label"]
    assert len(kept) == 2 and len(show.pictures[show._name(0)]) == decks.FRAMES


def test_long_titles_stay_clear_of_the_crossfader(show):
    show.show(Track("A title that is much too long for the space under a record", "B" * 90), going=True)
    left, _, right_, _ = show.c.bbox(show.titles[0].item)
    assert left >= 0 and right_ < stage.FADER[0] - stage.FADER[2] - 9 and show.c.itemcget(show.titles[0].item, "text").endswith("…")


def test_painter_goes_on_after_a_failure_and_ends():
    p = stage.Painter()
    p.start()
    p.ask("bad", lambda: 1 / 0)
    p.ask("good", lambda: [b"x"])
    assert p.done.get(timeout=5) == ("good", b"x")
    p.stop()
    p.join(5)
    assert not p.is_alive()


class Player:
    def __init__(self, follower):
        self.f, self.app, self.error, self.elsewhere = SimpleNamespace(playing=True, keep=True), "", "", ""

    def cover(self, song):
        return None


@pytest.fixture
def window(root, monkeypatch):
    """The whole window, never shown, with a simulated engine."""
    def hidden():
        w = tk.Toplevel(root)
        w.withdraw()
        return w
    monkeypatch.setattr(ui.tk, "Tk", hidden)
    monkeypatch.setattr(ui.App, "_load_models", lambda self: None)
    monkeypatch.setattr(ui.App, "start", lambda self, whole=False: None)
    monkeypatch.setattr(st.Settings, "save", lambda self: None, raising=False)
    a = ui.App(Player, SimpleNamespace(hardware="a card", notes=[], stem_model=None, stem_speed=0), None)
    a.loading, a.media, a.io = "", Player(None), SimpleNamespace(behind=0.1, level=1.0, stop=lambda: None)
    now = SimpleNamespace(status=None)
    a.engine = SimpleNamespace(status=lambda: now.status, hunt=None, skip=False, whole=False, state="playing",
                               tracks=[A, B], ended=False, paused=False, last_note="", noted=0, edm=False)
    a.engine.adjust = lambda lead, max_blend, dynamic, effects, vary: a.engine.__dict__.update(
        lead=lead, max_blend=max_blend, dynamic=dynamic, effects=effects, vary=vary)
    a.using = ["CABLE Output", "Speakers"]
    a.now, wrong = now, []
    monkeypatch.setattr(root, "report_callback_exception", lambda *e: wrong.append(e))
    yield a
    assert not wrong                                # Tk only prints what goes wrong behind a button
    for s in (a.full, a.mini):
        if s:
            s.close()
    a.root.destroy()


def buttons(a):
    return [b["text"] for b in a.row]


def test_play_button_during_the_wait_starts_the_music(window):
    a, did = window, []
    a.media.play = lambda: did.append("player")
    a.engine.start_now, a.engine.hold = lambda: did.append("start"), lambda: did.append("hold")
    a.engine.resume = lambda **k: did.append("resume")
    a.engine.state, a.now.status = "buffering", Status("buffering", 30, 240, A, None)
    a._show()
    assert a.play["text"] == "Play Now" and sum(b.winfo_reqwidth() + 8 for b in a.row) < decks.W - 16
    a.play.invoke()
    assert did == ["start"]
    a.engine.paused = True                                      # the music app stands still as well then
    a.play.invoke()
    assert did == ["start", "start", "player"]
    a.engine.state, a.engine.paused, a.now.status = "playing", False, Status("playing", 30, 240, A, None)
    a._show()
    a.play.invoke()
    assert a.play["text"] == "Pause" and did[3:] == ["hold"]


def test_window_shows_the_songs_the_countdown_and_the_progress(window):
    a, m = window, splice()
    a.now.status = Status("playing", 60, 120, A, B, left=74, sure=True, mix=52)
    a._show()
    assert a.stage.decks.songs == [A, B] and a.left["text"] == "1:14 Left, Mix Starts in 0:52"
    assert a.bar["value"] == 0.5 and a.lead["text"] == "60 s Ahead of You"
    assert buttons(a)[:3] == ["Pause", "Mix to Next", "Drop to Drop"] and buttons(a)[-1] == "Settings"
    B.how = "Bass Swap, 16 bars"
    a._show()
    assert a.how["text"] == "Next Mix: Bass Swap, 16 Bars"
    a.now.status = Status("playing", 60, 120, A, B, left=8, sure=True, mix=0, mixing=m, into=SR)
    a._show()
    assert a.how["text"] == "Mixing Now: Bass Swap, 16 Bars" and a.stage.decks.mixing
    assert abs(a.stage.mix[1] - 0.9 * SR) < 2                   # what is heard is 0.1 s behind the engine
    a.now.status = Status("playing", 60, 120, B, C, left=90, mixing=m, into=11 * SR)
    a._show()
    assert a.stage.decks.songs == [A, B] and a.how["text"] == "Mixing Now: Bass Swap, 16 Bars"
    B.how = ""


def test_window_while_it_listens_first_and_when_something_is_missing(window):
    a = window
    a.engine.whole, a.engine.state = True, "recording"
    a.now.status = Status("recording", 0, 120, songs=2, seconds=400, whole=True)
    a._show()
    assert a.title["text"] == "2 Songs, 6:40 Recorded" and "Cancel" in buttons(a) and "Play the Mix" in buttons(a)
    assert a.lead["text"] == ""
    for seconds, text in ((41000, "About 11.5 More Hours"), (5500, "About 1.5 More Hours"),
                          (3000, "About 50 More Minutes"), (200, "a Few More Minutes")):
        a.now.status.room = seconds
        a._show()
        assert f"Room for {text}" in a.lead["text"]
    assert a.stage.decks.songs[a.stage.decks.live] is B and "RECORDING" in [r["text"] for r in a.stage.roles]
    wide = sum(b.winfo_reqwidth() for b in a.row) + 8 * (len(a.row) - 1)
    assert wide <= decks.W - 30                                 # all seven fit side by side
    a.engine.state = "playing"
    a.now.status = Status("paused", 400, 120, B, C, songs=2, seconds=400, whole=True, ready=True)
    a._show()
    assert a.state["text"] == "The Mix Is Ready" and "Press Play" in a.how["text"] and a.play["text"] == "Play"
    a.io, a.problem = None, "cable"
    a._show()
    assert buttons(a) == ["Get VB-CABLE", "Try Again", "Settings"] and a.title["text"] == "Setup Needed"
    assert a.canvas.itemcget(a.bar_at, "state") == "hidden" and a.stage.decks.songs == [None, None]


def test_mini_player_goes_on_with_the_same_songs(window, monkeypatch):
    a, did = window, []
    a.engine.hold, a.engine.resume = lambda: did.append("hold"), lambda **k: did.append("resume")
    a.engine.next = lambda: did.append("next")
    a.media.play = lambda: did.append("player")
    a.now.status = Status("playing", 60, 120, A, B, left=74, sure=True, mix=52, through=0.5)
    a._show()
    a.stage.angle, a.stage.speed, a.stage.fader = [77.0, 0.0], [150.0, 0.0], 0.0
    a.shrink.invoke()
    m = a.stage
    assert m is a.mini and m.decks is a.full.decks and m.decks.songs == [A, B]
    assert m.angle == [77.0, 0.0] and m.speed == [150.0, 0.0]                  # the record turns on, and does not jump
    assert a.root.attributes("-topmost") == 1 and a.little.winfo_manager() == "pack" and not a.canvas.winfo_manager()
    assert [t["text"] for t in m.titles] == ["Aaa", "Bbb"]
    assert m.line["text"] == "1:14 Left, Mix Starts in 0:52"
    assert m.pauses and a.little.itemcget(m.button, "state") == "normal"
    m.on_play()
    a.engine.paused, a.now.status.state = True, "paused"
    a._show()
    assert not m.pauses and m.line["text"] == "1:14 Left, Mix Starts in 0:52"
    m.on_play()
    assert did == ["hold", "resume", "player"]
    a.engine.paused = False
    a.now.status = Status("playing", 60, 120, B, C, left=90, mixing=splice(), into=11 * SR)    # a song later
    a._show()
    a.grow.invoke()
    assert a.stage is a.full and a.full.decks.live == 1 and a.full.titles[1]["text"] == "Bbb"
    assert not a.root.attributes("-topmost") and a.canvas.winfo_manager() == "pack" and not a.little.winfo_manager()


def test_mini_player_and_window_remember_where_they_were(window, monkeypatch):
    a, r = window, window.root
    a.now.status = Status("waiting", 0, 120)
    r.geometry("+120+90")
    r.update_idletasks()
    a.switch()
    r.update_idletasks()
    assert r.geometry().endswith("+120+90")                     # the first time it comes up where the window was
    r.geometry("+700+500")
    r.update_idletasks()
    for place in ("+120+90", "+700+500"):
        a.switch()
        r.update_idletasks()
        assert r.geometry().endswith(place)


def test_mini_player_says_in_one_line_what_goes_on(window):
    a = window
    a.now.status = Status("waiting", 0, 120)
    a._show()
    a.switch()
    line, m = (lambda: (a._show(), a.mini.line["text"])[1]), a.mini
    assert line() == "Press Play in Your Music App"
    a.media.f.playing, a.io.level = True, 0.0
    assert "No sound yet" in line() and m.line["fill"] == ui.WARN
    a.media.f.playing, a.media.elsewhere = False, "Spotify"
    assert "Not playing through Segue" in line()
    a.media.elsewhere = ""
    a.engine.state, a.now.status = "buffering", Status("buffering", 47, 120, A, None)
    assert line() == "Music Starts in 73 s" and not m.pauses and m.line["fill"] == ui.TEXT
    a.engine.state, a.now.status = "playing", Status("playing", 90, 120, A, None)
    assert line() == "Now Playing" and m.pauses                 # how long the song is, is not known yet
    a.now.status = Status("playing", 90, 120, A, B, left=8, sure=True, mix=0, mixing=splice(), into=SR)
    assert line() == "0:08 Left, Mixing Now"
    a.engine.whole, a.now.status = True, Status("paused", 400, 120, B, C, left=60, whole=True, ready=True)
    assert line() == "The Mix Is Ready" and not m.pauses
    a.engine.state, a.now.status = "recording", Status("recording", 0, 120, songs=2, seconds=400, whole=True)
    assert line() == "2 Songs, 6:40 Recorded" and m.titles[m.decks.live]["text"] == "Bbb"
    a.engine.state = "planning"
    a.now.status = Status("planning", 0, 120, songs=2, seconds=400, whole=True)
    assert line() == "Planning the Mix"
    a.engine.whole, a.io, a.problem = False, None, "cable"
    assert line() == "Setup Needed" and m.line["fill"] == ui.WARN
    assert a.little.itemcget(m.button, "state") == "hidden"     # there is nothing to play
    a.switch()
    assert a.canvas.itemcget(a.shrink_at, "state") == "hidden"  # the help is needed now


def test_mini_player_says_which_mix_comes_next(window):
    a, planned = window, replace(B, how="Low-pass dive, 16 bars, 175 to 132 BPM, old beat plays on for 6 bars")
    a.now.status = Status("playing", 90, 120, A, B, left=80, sure=True)
    a._show()
    a.switch()
    kind, m = (lambda: (a._show(), a.mini.kind["text"])[1]), a.mini
    assert kind() == ""                                         # it is not worked out yet
    a.now.status = Status("playing", 90, 120, A, planned, left=74, sure=True, mix=52)
    assert kind() == "Next Mix: Low-Pass Dive" and m.kind["fill"] == ui.DIM
    assert m.line["text"] == "1:14 Left, Mix Starts in 0:52"
    a.now.status = Status("playing", 90, 120, A, planned, left=8, sure=True, mix=0, mixing=splice(), into=SR)
    assert kind() == "Low-Pass Dive" and m.kind["fill"] == ui.TEXT and m.line["text"] == "0:08 Left, Mixing Now"
    a.now.status = Status("playing", 90, 120, planned, C, left=150, sure=True)
    assert kind() == ""                                         # the one after it is not known either
    a.now.status = Status("playing", 90, 120, planned, replace(C, how="left as recorded, same album"), left=150, sure=True)
    assert kind() == "Next Mix: Left as Recorded"
    a.now.status = Status("waiting", 0, 120)
    assert kind() == ""
    low = a.little.bbox(m.kind.item)[3]
    assert a.little.bbox(m.line.item)[3] <= a.little.bbox(m.kind.item)[1] + 4 and low <= int(a.little["height"])


def test_mini_player_can_be_opened_during_a_mix(show, monkeypatch):
    """Its pictures are not there yet then, and the glow has long begun."""
    class Slow(Quiet):
        late = []

        def ask(self, name, work, first=5):
            self.late.append((name, work))
    monkeypatch.setattr(stage, "full_screen", lambda: False)
    m = splice()
    show.show(A, B, going=True)
    move(show, monkeypatch, 6)                                  # until all pictures of the window are there
    for k in range(60):
        show.show(A, B, m, int(k * 0.05 * SR), True, 0.9)
        move(show, monkeypatch, 0.05)
    assert show.lit == 1
    c = tk.Canvas(show.c.master, width=decks.MINI[0], height=decks.MINI[1])
    s = stage.Mini(c, painter=Slow())
    s.clock = show.clock
    s.follow(show)
    for k in range(60, 80):
        s.show(A, B, m, int(k * 0.05 * SR), True, 0.9)
        move(s, monkeypatch, 0.05)
    assert s.lamp is None and s.shown[s.back] is s.pictures["back", (False, False)][0]
    for name, work in Slow.late:
        Quiet.ask(s.painter, name, work)
    for k in range(80, 180):
        s.show(A, B, m, int(k * 0.05 * SR), True, 0.9)
        move(s, monkeypatch, 0.05)
    assert s.lit == 1 and s.shown[s.back] is s.lamp and s.titles[0]["text"] == "Aaa"
    assert abs(s.fader - show.fader) < 0.5 and s.speed == [decks.SPEED] * 2
    s.close()
    c.destroy()


def test_records_of_the_mini_player_cannot_be_clicked(root, monkeypatch):
    c, did = tk.Canvas(root, width=decks.MINI[0], height=decks.MINI[1]), []
    s = stage.Mini(c, lambda key: None, lambda: did.append("play"), lambda: did.append("next"), did.append, painter=Quiet())
    s.clock, s.at, s.looked = 100.0, 100.0, 0.0
    monkeypatch.setattr(stage, "full_screen", lambda: False)
    s.show(A, B, going=True, through=0.5)
    move(s, monkeypatch, 6)
    assert s.speed == [decks.SPEED, 0] and s.reach[0] < decks.needle(0.4)
    assert s.shown[s.labels[0]].width() == decks.LABEL + 2 and s.shown[s.back].height() == decks.MINI[1]
    for i, (x, y) in enumerate(s.middles):                      # everything lies on its deck
        assert c.coords(s.labels[i]) == [x, y] and np.hypot(*np.subtract(c.coords(s.marks[i]), (x, y))) < decks.R / 2
        for name in ("<Motion>", "<Button-1>", "<ButtonRelease-1>"):
            c.event_generate(name, x=int(x), y=int(y))
    assert not did
    m = splice()
    for k in range(60):
        s.show(A, B, m, int(k * 0.05 * SR), True, 0.9)
        move(s, monkeypatch, 0.05)
    assert s.lit == 1 and s.shown[s.back] is s.lamp and (s.lamp.width(), s.lamp.height()) == decks.MINI
    s.press(True)
    s._touch(True)
    assert s.shown[s.button] is s.signs[True, True] and c["cursor"] == "hand2"
    s.close()
    c.destroy()


def test_hints_say_what_a_button_does(window):
    a = window
    a.now.status = Status("waiting", 0, 120)
    a._show()
    assert a.about["text"] == "AI runs on a card"
    for b in (a.play, a.skip, a.drop, a.edm, a.first, a.cancel, a.setup, a.shrink):
        b.event_generate("<Enter>")
        a._show()
        assert a.about["text"] == a.hint != ""
    b.event_generate("<Leave>")
    a._show()
    assert a.about["text"] == "AI runs on a card"


def test_length_of_the_mixes_can_be_left_to_the_songs(window, monkeypatch):
    monkeypatch.setattr(ui.devices, "list_devices", lambda: ({"CABLE Output": 1}, {"Speakers": 2}))
    monkeypatch.setattr(ui.devices, "default_output", lambda: "Speakers")
    monkeypatch.setattr(type(window.cfg), "save", lambda self: None)
    window.io.level, window.engine.whole = 1.0, True                # a recording runs, which must go on
    window.cfg.dynamic_length, window.cfg.max_blend = False, 30

    def parts(w):
        return [w] + [x for c in w.winfo_children() for x in parts(c)]
    for on in (True, False):
        w = window.settings()
        w.withdraw()
        said = {str(x["text"]): x for x in parts(w) if x.winfo_class() == "TButton"}
        label = next(x for x in parts(w) if " Length" in str(x.cget("text") if x.winfo_class() == "TLabel" else ""))
        slider = next(x for x in parts(w) if x.winfo_class() == "Scale" and int(x["to"]) == 40)
        assert str(label["text"]).startswith("Transition Length" if on else "Dynamic Length")
        said["Dynamic: Off" if on else "Dynamic: On"].invoke()
        assert str(label["text"]).startswith("Dynamic Length" if on else "Transition Length")
        assert slider["state"] == "normal"                          # it is the longest that a mix may last
        said["Save"].invoke()
        assert window.cfg.dynamic_length == window.engine.dynamic == on
        assert window.engine.max_blend == 30                        # the slider is remembered


def test_every_effect_is_explained_while_the_mouse_is_on_it(window, monkeypatch):
    monkeypatch.setattr(ui.devices, "list_devices", lambda: ({"CABLE Output": 1}, {"Speakers": 2}))
    monkeypatch.setattr(ui.devices, "default_output", lambda: "Speakers")
    monkeypatch.setattr(ui.Tip, "WAIT", 1)
    assert set(ui.SOUNDS) == set(ui.EFFECTS)

    def parts(w):
        return [w] + [x for c in w.winfo_children() for x in parts(c)]

    def wait():
        end = time.time() + 0.1
        while time.time() < end:
            window.root.update()
    monkeypatch.setattr(window, "engine", None)                     # nothing plays here
    monkeypatch.setattr(window, "io", None)
    w = window.settings()
    w.attributes("-alpha", 0.0)
    w.transient("")                                                 # the main window is hidden in tests
    w.deiconify()
    window.root.update()
    boxes = {str(x["text"]): x for x in parts(w) if x.winfo_class() == "TCheckbutton"}
    for k in ("chop", "breakdown", "ride"):                         # left, right, and the last row
        box = boxes[ui.EFFECTS[k]]
        box.event_generate("<Enter>")
        wait()
        tip = box.tip.window
        assert tip.winfo_children()[0]["text"] == ui.SOUNDS[k]
        assert tip.winfo_rooty() >= box.winfo_rooty() + box.winfo_height()   # the name can still be read and clicked
        assert w.winfo_rootx() <= tip.winfo_rootx() and \
            tip.winfo_rootx() + tip.winfo_width() <= w.winfo_rootx() + w.winfo_width()
        box.event_generate("<Leave>")
        assert box.tip.window is None and not tip.winfo_exists()
    boxes["Riser"].event_generate("<Enter>")                        # closed before the text comes up
    w.destroy()
    wait()
    assert boxes["Riser"].tip.window is None


def test_repeats_can_be_allowed_in_settings(window, monkeypatch):
    monkeypatch.setattr(ui.devices, "list_devices", lambda: ({"CABLE Output": 1}, {"Speakers": 2}))
    monkeypatch.setattr(ui.devices, "default_output", lambda: "Speakers")
    monkeypatch.setattr(type(window.cfg), "save", lambda self: None)
    window.io.level, window.engine.whole = 1.0, True
    assert window.cfg.vary                                          # on unless the listener wants it off

    def parts(w):
        return [w] + [x for c in w.winfo_children() for x in parts(c)]
    for on in (False, True):
        w = window.settings()
        w.withdraw()
        w.update_idletasks()
        # has to fit a laptop with 768 lines, between the title bar and the taskbar
        assert w.winfo_reqheight() <= 688 * w.winfo_fpixels("1i") / 96
        said = {str(x["text"]): x for x in parts(w) if x.winfo_class() in ("TButton", "TCheckbutton")}
        said["Mix Variety"].invoke()
        said["Save"].invoke()
        assert window.cfg.vary == window.engine.vary == on


@pytest.fixture
def head_start(window, monkeypatch):
    """Opens Settings with a head start: the slider, the field beside it, and Save."""
    monkeypatch.setattr(ui.devices, "list_devices", lambda: ({"CABLE Output": 1}, {"Speakers": 2}))
    monkeypatch.setattr(ui.devices, "default_output", lambda: "Speakers")
    monkeypatch.setattr(type(window.cfg), "save", lambda self: None)

    def parts(w):
        return [w] + [x for c in w.winfo_children() for x in parts(c)]

    def open_(lead):
        window.cfg.lead = lead
        w = window.settings()
        w.withdraw()
        slider = next(x for x in parts(w) if x.winfo_class() == "Scale" and int(x["from"]) == 45)
        field, = (x for x in parts(w) if x.winfo_class() == "TEntry")
        return slider, field, next(x for x in parts(w) if x.winfo_class() == "TButton" and str(x["text"]) == "Save")
    return open_


def write(field, text):
    """As from the keyboard: one character after the other, each of which can be refused."""
    field.delete(0, "end")
    for c in text:
        field.insert("end", c)


def test_head_start_can_be_typed(window, head_start):
    slider, field, save = head_start(60)
    assert (field.get(), slider.get(), int(slider["to"])) == ("60", 60, 250)
    seen = []
    field.delete(0, "end")
    for c in "137":
        field.insert("end", c)
        seen.append((slider.get(), field["style"]))
    # 1 and 13 are on the way to a number, so the slider waits for them
    assert seen == [(60, "Wrong.TEntry"), (60, "Wrong.TEntry"), (137, "TEntry")]
    slider.set(201)
    window.root.update_idletasks()
    assert field.get() == "201" and field["style"] == "TEntry"
    write(field, "250")
    save.invoke()
    assert window.cfg.lead == 250


@pytest.mark.parametrize("text, lead", [("45", 45), ("250", 250), ("44", 45), ("251", 250), ("0", 45), ("999", 250),
                                        ("090", 90), ("", 60), ("9x0", 90), ("-90", 90), ("90.5", 250), ("1200", 120)])
def test_what_is_typed_as_head_start_becomes_a_number_in_the_range(window, head_start, text, lead):
    slider, field, save = head_start(60)
    write(field, text)
    save.invoke()                                                   # without leaving the field first
    assert window.cfg.lead == lead and type(window.cfg.lead) is int


def test_leaving_the_field_shows_the_number_that_counts(head_start):
    slider, field, _ = head_start(60)
    for text, lead in (("300", 250), ("7", 45), ("90", 90), ("", 90)):
        write(field, text)
        field.event_generate("<FocusOut>")
        assert field.get() == str(lead) == str(slider.get()) and field["style"] == "TEntry"


def test_head_start_from_the_settings_file_stays_in_the_range(monkeypatch, tmp_path):
    monkeypatch.setattr(st, "HOME", tmp_path)
    for lead, kept in ((250, 250), (240, 240), (45, 45), (600, 250), (3, 45)):
        (tmp_path / "settings.json").write_text(json.dumps(dict(lead=lead)), "utf-8")
        assert st.Settings.load().lead == kept


def test_a_picture_that_fails_does_not_stop_the_window(window, monkeypatch):
    monkeypatch.setattr(window.stage, "tick", lambda: 1 / 0)
    window._animate()
    assert time.monotonic() > 0 and window.root.winfo_exists()


STALL = """
import ctypes, os, sys, threading, time, tkinter as tk
from ctypes import wintypes
from segue import stage
r = tk.Tk()
r.withdraw()
ticks, worst, last = [0], [0.0], [time.monotonic()]
def tick():
    now = time.monotonic()
    worst[0], last[0], ticks[0] = max(worst[0], now - last[0]), now, ticks[0] + 1
    if ticks[0] % 50 == 0:       # what Tk does when a message has gone before it fetched it
        ctypes.windll.user32.GetMessageW(ctypes.byref(wintypes.MSG()), None, 0, 0)
    r.after(10, tick)
def report():
    time.sleep(5)
    print(ticks[0], round(max(worst[0], time.monotonic() - last[0]), 2), flush=True)
    os._exit(0)
if sys.argv[1] == "awake":
    stage.keep_awake()
tick()
threading.Thread(target=report, daemon=True).start()
r.mainloop()
"""


@pytest.mark.skipif(sys.platform != "win32", reason="a flaw of Tk on Windows")
def test_window_does_not_stand_still_when_nobody_moves_the_mouse():
    root = pathlib.Path(decks.__file__).parents[1]
    p = subprocess.run([sys.executable, "-c", STALL, "awake"], cwd=root, capture_output=True, text=True, timeout=60)
    ticks, worst = map(float, p.stdout.split())
    assert ticks > 100 and worst < 1.5, p.stderr                # it would stand still for good otherwise


def test_glow_is_a_setting():
    assert st.Settings().glow is True
