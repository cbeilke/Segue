import re

import numpy as np
import pytest

from sim import Sim, ambient, attacks, song
from segue import SR
from segue.analysis import Listener, dsp_beats, find_boundary, harmony, make_grid
from segue import engine, mixer
from segue.mixer import make_transition
from segue.timeline import Timeline

L = Listener(use_ai=False)


SHARED = tuple(mixer.SUITS)              # styles for songs on one beat
STYLES = SHARED + ("wash", "brake", "reverse", "wind", "freeze")
APART = ("echo", "build", "riser", "spin", "wash", "brake", "reverse", "wind", "freeze")  # need no shared beat


@pytest.fixture(autouse=True)
def desk(monkeypatch):
    """The mixing desk of the latest overlap, for tests that look inside."""
    last = []
    init = mixer.Desk.__init__

    def spy(self, *a):
        init(self, *a)
        last[:] = [self]
    monkeypatch.setattr(mixer.Desk, "__init__", spy)
    return last


def transition(a, b, gap=1.0, budget=40.0, played=40.0, listener=L, **kw):
    tl = Timeline(300)
    tl.append(a[0])
    end = tl.head
    tl.append(np.zeros((int(gap * SR), 2), np.float32))
    start = tl.head
    tl.append(b[0][:40 * SR])
    s = make_transition(tl, listener, end, start, int(end - played * SR), int(budget * SR), **kw)
    return tl, s


def test_random_length_is_drawn_once_for_each_mix(monkeypatch):
    drawn, made, real = [], [], engine.make_transition

    def spy(*a, **kw):
        drawn.append(kw["max_blend"])
        made.append(real(*a, **kw))
        return made[-1]
    monkeypatch.setattr(engine, "make_transition", spy)
    picks = iter([10.0, 47.0, 20.0])
    monkeypatch.setattr(engine.random, "uniform", lambda lo, hi: next(picks))
    Sim(Drums(), [song(120, 40), song(122, 40, seed=2), song(124, 40, seed=3)], lead=90, max_blend=24,
        random_length=True).run()
    assert drawn == [10.0, 40.0]                                    # not beyond the end of the slider
    bars = [int(re.search(r"(\d+) bars", s.detail)[1]) for s in made]
    assert 2 * bars[0] <= 10.5 and 2 * bars[1] > 24, bars
    e, t = engine.Engine(L, max_blend=24, random_length=True), engine.Track("")
    assert e._length(t) == e._length(t) == 20.0                     # the same when it is planned again
    e.random_length = False
    assert e._length(t) == 24 and not t.length


def test_random_lengths_cover_the_slider():
    e = engine.Engine(L, random_length=True)
    x = np.array([e._length(engine.Track("")) for _ in range(4000)])
    assert x.min() >= 8 and x.max() == 40 and 0.12 < (x == 40).mean() < 0.28
    assert np.histogram(x[x < 40], 8, (8, 40))[0].min() > 300       # none is preferred


def singer(bpm, bars, until):
    """A song with a voice, in the range that Split takes for one, up to this many beats before its end."""
    x, beats = song(bpm, bars)
    x, t = x.copy(), np.arange(len(x)) / SR
    voice = 0.08 * np.sin(2 * np.pi * 3300 * t) * (t < beats[-1] / SR - (until - 1) * 60 / bpm)
    return x + voice[:, None].astype(np.float32), beats


def misalignment_ms(s, desk):
    """Offset between the two songs' hi-hats (one song per channel) where both are audible."""
    d = desk[0]
    near = d.at(np.arange(0.25 * d.n * d.m, 0.75 * d.n * d.m, 0.5) / d.m)
    return attacks(s.audio[:, 1], near) - attacks(s.audio[:, 0], near)


@pytest.mark.parametrize("bpm", [85, 104, 128, 140])
def test_beat_tracking_without_ai(bpm):
    x, b = song(bpm, 24, lead_in=0.13)
    g = dsp_beats(x[:26 * SR])
    assert abs(g.bpm - bpm) < 0.1 and g.confidence > 0.8
    k = np.array([g.index(t / SR) for t in b[:32]])
    assert np.abs(k - np.round(k)).max() * g.period < 0.010
    assert (round(k[0]) - g.down) % 4 == 0


def test_grid_follows_a_live_drummer_to_the_very_end():
    rng = np.random.default_rng(0)
    true = np.cumsum(60 / np.linspace(118, 125, 90))
    grid = make_grid(np.round(true * 50) / 50 + rng.normal(0, 0.003, 90), true[::4])
    assert np.abs(grid.times - true)[-32:].max() < 0.013
    assert np.abs(grid.times - true)[:32].max() < 0.013


@pytest.mark.parametrize("a_bpm,b_bpm", [(120, 124), (124, 118), (100, 93), (87, 174), (128, 128),
                                         (120, 104), (96, 110)])
@pytest.mark.parametrize("budget", [40, 3])
def test_beats_line_up(a_bpm, b_bpm, budget, desk):
    _, s = transition(song(a_bpm, 30, chan=0), song(b_bpm, 40, chan=1, seed=5), budget=budget,
                      max_blend=16, effects=("ride",))
    assert s.kind == "blend" and ("intro" in s.detail) == (budget == 3)
    assert s.drain <= budget * SR
    d = misalignment_ms(s, desk)
    assert np.abs(np.median(d)) < 10 and np.abs(d).max() < 25, d.round(1)


@pytest.mark.parametrize("bpm", [126, 88])
@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("budget", [40, 2])
def test_seams_are_clean(budget, style, bpm):
    """Around both joins the output matches the untouched songs, so nothing can click."""
    tl, s = transition(song(120, 30), song(bpm, 40, seed=5), budget=budget, effects=(style,))
    if s.kind == "join":  # too little head start for anything but closing the gap
        assert budget == 2 and len(s.audio) == 0
        return
    n = int(0.002 * SR)
    ref = np.abs(np.diff(tl.get(s.src_out - SR, s.src_out + SR), axis=0)).max()
    before = np.concatenate([tl.get(s.src_out - n, s.src_out), s.audio[:n]])
    after = np.concatenate([s.audio[-n:], tl.get(s.src_in, s.src_in + n)])
    assert np.abs(np.diff(before, axis=0)).max() <= ref
    assert np.abs(np.diff(after, axis=0)).max() <= ref
    assert np.abs(s.audio).max() <= 1
    tail = s.audio[-int(0.02 * SR):, 0]
    src = tl.get(s.src_in - len(tail), s.src_in)[:, 0]
    assert np.corrcoef(tail[len(tail) // 2:], src[len(tail) // 2:])[0, 1] > 0.95


def test_overlaps_spend_head_start_first_and_loop_only_when_it_is_short(desk):
    a, b = song(120, 40, chan=0), song(124, 40, chan=1, seed=5)
    for budget, loops, least in ((40, False, 23), (12, False, 7), (3, True, 23)):
        _, s = transition(a, b, budget=budget, effects=())
        assert ("intro" in s.detail) == loops and 2 * s.b_at > least * SR, s.detail
        assert s.drain <= budget * SR
        d = misalignment_ms(s, desk)
        assert np.abs(np.median(d)) < 10 and np.abs(d).max() < 25, d.round(1)
    # repeating the end of the old song wins head start back
    _, s = transition(a, song(88, 40), budget=4, floor_gap=10 * SR, effects=("echo",))
    assert s.drain < 0


class Drums:
    """Like Split below, but counts the kick as drums, as the real model does."""
    stem_model, stem_speed = True, 50.0

    def beats(self, x):
        return dsp_beats(x)

    def stems(self, x):
        y = Split().stems(x)
        from segue.effects import band
        kick = band(x, 30, 90)
        return dict(y, drums=y["drums"] + kick, bass=y["bass"] - kick)


@pytest.fixture
def layout(monkeypatch):
    seen, init = [], mixer.Desk.__init__

    def spy(self, p, gb, lay, *more):
        init(self, p, gb, lay, *more)
        seen[:] = [(self, lay)]
    monkeypatch.setattr(mixer.Desk, "__init__", spy)
    return seen


@pytest.mark.parametrize("a_bpm,b_bpm", [(120, 124), (96, 110), (77, 63), (87, 73), (140, 171)])
def test_the_new_song_is_not_heard_starting_twice(a_bpm, b_bpm, layout, monkeypatch):
    """Loops of its opening end with the old song, carry no melody and are never silent."""
    monkeypatch.setattr(mixer, "_bed", lambda p: None)
    a, b = song(a_bpm, 30), song(b_bpm, 40, seed=5)
    _, s = transition(a, b, budget=3, listener=Drums(), effects=("parts", "ride"))
    d, lay = layout[0]
    if lay.seed:  # its beat alone; the song itself starts once, after a pickup at most
        start = int(d.beats[lay.enter * d.m])
        pickup = int(max(0, d.p.gb.at(lay.k0)) * SR)
        assert pickup < 2 * SR and np.abs(d.b["other"][:start - pickup]).max() < 1e-3
        rhythm = d.seed[:start]
    else:
        assert lay.loop and lay.lead_in <= d.n * d.m, s.detail
        start = int(d.beats[lay.lead_in])
        assert not np.any(d.b["other"][:start])
        if lay.lead_in < d.n * d.m:
            assert np.any(d.b["other"][start:d.body])
        rhythm = d.b["drums"][:start] + d.b["bass"][:start]
    n = SR // 2
    assert min(np.abs(rhythm[i:i + n]).max() for i in range(0, start - n, n)) > 0.01


@pytest.mark.parametrize("style", SHARED)
@pytest.mark.parametrize("a_bpm,b_bpm,ending", [(120, 124, "cold"), (96, 110, "cold"), (120, 88, "cold"),
                                                (124, 160, "cold"), (128, 126, "fade")])
def test_long_overlap_for_little_head_start(a_bpm, b_bpm, ending, style, layout):
    """The old beat plays on in time under the new song, which plays once from its start."""
    a, b = song(a_bpm, 40, chan=0, ending=ending), song(b_bpm, 60, chan=1, seed=5)
    tl, s = transition(a, b, budget=5, max_blend=30, listener=Drums(), effects=(style, "ride"))
    d, lay = layout[0]
    assert s.kind == style and lay.bed and not lay.loop and "plays on" in s.detail, s.detail
    assert d.body > 18 * SR and s.drain <= 5 * SR
    n = SR // 2
    old, new = sum(d.a.values()), sum(d.b.values())
    assert min(np.abs(old[i:i + n]).max() for i in range(0, d.body - n, n)) > 0.01
    # nothing of the new song is played before its entrance, and it is there from then on
    assert np.any(new[:SR]) and len(s.audio) == d.pre + d.total
    near = d.at(np.arange(d.n * d.m // 5, 0.7 * d.n * d.m, 0.5) / d.m)
    off = attacks(new[:, 1], near) - attacks(old[:, 0], near)
    assert np.abs(np.median(off)) < 10 and np.percentile(np.abs(off), 90) < 25, off.round(1)
    # both ends match the recordings
    k = int(0.002 * SR)
    ref = np.abs(np.diff(tl.get(s.src_out - SR, s.src_out + SR), axis=0)).max()
    seam = np.concatenate([tl.get(s.src_out - k, s.src_out), s.audio[:k]])
    assert np.abs(np.diff(seam, axis=0)).max() <= ref and np.abs(s.audio).max() <= 1
    assert np.abs(s.audio[-2000:] - tl.get(s.src_in - 2000, s.src_in)).max() < 1e-6


def test_far_apart_tempos_change_with_an_effect_not_a_crossfade():
    a, b = song(120, 30), song(88, 40)
    slower, faster = transition(a, b)[1], transition(b, a)[1]
    assert slower.kind == "brake" and faster.kind in ("build", "riser", "spin", "wind")  # it follows from the songs
    assert slower.note.startswith("not on one beat: tempos too far apart; brake 1.")
    soft = b[0] * np.interp(np.arange(len(b[0])), (0, 12 * SR), (0.05, 1))[:, None].astype(np.float32)
    assert transition(a, (soft, b[1]))[1].kind in ("wash", "freeze")  # a sudden stop would leave a hole
    assert transition(a, (soft, b[1]), effects=tuple(k for k in mixer.EFFECTS if k != "freeze"))[1].kind == "wash"
    assert transition(a, b, effects=())[1].kind == "fade"


@pytest.mark.parametrize("step", [3, 0])
def test_only_the_two_songs_decide_where_repeats_are_allowed(step):
    """Pairs of one kind get one style, however often it was used before. test_vary.py has the rule without that."""
    songs = [song(b, 40, 45 + step * (i % 2), seed=i) for i, b in enumerate((120, 124, 118, 122, 126))]
    s = Sim(Drums(), songs, lead=90, max_blend=40, vary=False)
    how = {}
    while s.t < len(s.src):
        s.step()
        how.update((t.title, t.how) for t in s.e.tracks if t.how)
    assert len(how) == 4 and len({h.split(",")[0] for h in how.values()}) == 1, how


def test_song_without_a_beat():
    _, s = transition(ambient(40), song(118, 40))
    assert s.kind in ("wash", "echo", "build", "riser", "freeze", "reverse", "wind")


def voice_after(s, bpm):
    """Decibels of the voice in each beat of the last three bars before the new song."""
    from segue.effects import band
    k = int(60 / bpm * SR)
    x = band(s.audio, 3200, 3400)
    return [10 * np.log10((x[s.b_at - i * k:s.b_at - (i - 1) * k] ** 2).mean() + 1e-12) for i in range(12, 0, -1)]


@pytest.mark.parametrize("gap", [2, 100])
@pytest.mark.parametrize("style", ["echo", "spin", "reverse", "wind"])
def test_voice_is_not_cut_off_for_what_edm_mode_wants(style, gap):
    kw = dict(budget=8, effects=(style,), floor_gap=gap * SR)
    _, s = transition(singer(92, 24, 0), song(140, 40, seed=5), listener=Split(), **kw)
    assert s.kind == style and "played" not in s.detail             # it sings up to the end
    _, s = transition(singer(92, 24, 6), song(140, 40, seed=5), listener=Split(), **kw)
    assert "played" in s.detail, s.detail                        # it has ended before that
    _, s = transition(singer(92, 24, 0), song(140, 40, seed=5), **kw)
    assert "played" in s.detail, s.detail                        # without parts nothing is left out


def test_loop_build_repeats_bars_under_a_voice_as_before():
    kw = dict(budget=8, effects=("build",), floor_gap=100 * SR)
    _, s = transition(singer(92, 24, 0), song(140, 40, seed=5), listener=Split(), **kw)
    assert s.kind == "build" and "played" in s.detail, s.detail
    lv = voice_after(s, 92)
    assert max(lv) - min(lv) > 60, np.round(lv)                     # the voice is left out, with nothing after it


def test_last_words_ring_out_where_bars_are_repeated():
    _, s = transition(singer(92, 24, 0), song(140, 40, seed=5), listener=Split(), floor_gap=16 * SR, short=True,
                      budget=8, effects=("reverse",))
    assert "played" in s.detail, s.detail
    lv = voice_after(s, 92)
    first = next(i for i, v in enumerate(lv) if v < max(lv) - 1.5)   # the voice is over, and does not just stop
    assert lv[first] > max(lv) - 12 and lv[first + 2] > max(lv) - 24, np.round(lv)
    assert lv[-1] < max(lv) - 12, np.round(lv)


class Split:
    """A stand-in for the AI: each part of the test songs lives in its own frequency range."""
    stem_model, stem_speed = True, 50.0

    def beats(self, x):
        return dsp_beats(x)

    def stems(self, x):
        from segue.effects import band
        drums, bass = band(x, 5000, 20000), band(x, 30, 120)
        vocals = band(x, 2500, 4500)
        return {"drums": drums, "bass": bass, "vocals": vocals, "other": x - drums - bass - vocals}


@pytest.mark.parametrize("bpm", [124, 104, 88])
@pytest.mark.parametrize("style", STYLES)
def test_styles_with_separate_parts(style, bpm):
    tl, s = transition(song(120, 30), song(bpm, 40, seed=5), effects=(style, "key", "ride"),
                       listener=Split())
    # 88 is too far for the songs to meet halfway, but the old beat can go all the way
    assert s.kind == (style if bpm == 88 or style in SHARED else "blend")
    assert np.abs(s.audio).max() <= 1 and np.isfinite(s.audio).all()
    if s.kind != "fade":
        assert np.array_equal(s.audio[-2000:], tl.get(s.src_in - 2000, s.src_in))


@pytest.mark.parametrize("semis", [1, -2])
def test_keys_are_matched(semis, desk):
    a, b = song(120, 30, root=45), song(124, 40, root=45 + semis)
    _, s = transition(a, b, effects=("parts", "key"), listener=Split())
    assert desk[0].shift == semis and f"key shifted {semis:+d}" in s.detail
    _, s = transition(a, song(124, 40, root=45), effects=("parts", "key"), listener=Split())
    assert desk[0].shift == 0


def test_boundary_with_and_without_a_gap():
    a, b = song(120, 20)[0], song(95, 20, root=50)[0]
    a = a[:-int(0.5 * SR)]
    for gap in (0, 0.08, 1.5, 6):
        tl = Timeline(200)
        tl.append(a)
        tl.append(np.zeros((int(gap * SR), 2), np.float32))
        tl.append(b)
        for late in (0.1, 0.5, 1.0) if gap < 0.05 else (0.1, 1.0, 1.8):
            end, start = find_boundary(tl, len(a) + int((gap + late) * SR))
            assert abs(start - (len(a) + gap * SR)) < 0.06 * SR, (gap, late)
            assert start - end >= (gap - 1) * SR


def test_the_end_is_not_repeated_without_its_only_part():
    """Repeats leave the voice out, so an ending that is all voice must not be repeated."""
    class Voice(Split):
        def stems(self, x):
            return {k: x * v for k, v in dict(drums=0, bass=0, vocals=0.97, other=0.03).items()}
    for style in ("echo", "brake", "build"):
        _, s = transition(song(120, 30), song(88, 40), budget=8, floor_gap=10 * SR, effects=(style,),
                          listener=Voice())
        assert "last 2 bars" not in s.detail and (style != "build" or s.kind != "build"), s.detail


def test_harmony():
    a = song(120, 10, root=48)[0]
    assert harmony(a, song(120, 10, root=55)[0])[0] > 0.3     # C and G share most notes
    assert harmony(a, song(120, 10, root=54)[0])[0] < 0       # C and F sharp do not
    assert not harmony(a, np.zeros_like(a))


def test_silent_start_then_playback():
    s = Sim(L, [song(120, 60)], lead=30)
    y = s.run(50)
    first = np.flatnonzero(np.abs(y).max(1) > 1e-3)[0] / SR
    assert 29 < first < 31
    assert s.e.status().state == "playing"


def test_single_song_is_untouched():
    x, _ = song(120, 40, lead_in=0.3)
    y = Sim(L, [(x, None)], lead=20).run()
    i = np.flatnonzero(np.abs(y).max(1) > 1e-3)[0]
    j = np.flatnonzero(np.abs(x).max(1) > 2e-4)[0]
    y = y[i - 100:]
    k = np.flatnonzero(np.abs(x).max(1) > 1e-3)[0] - 100
    m = min(len(y), len(x) - k) - SR
    assert j <= k + 200 and np.array_equal(y[:m], x[k:k + m])


def test_long_session_never_runs_dry():
    rng = np.random.default_rng(3)
    songs = [song(float(rng.uniform(88, 132)), 36, root=int(rng.integers(40, 52)), seed=i,
                  ending=["cold", "fade"][i % 2], lead_in=float(rng.uniform(0, .4)))
             for i in range(10)]
    s = Sim(L, songs, gap=2.0)
    s.run()
    playing = s.leads[620:-650]
    assert min(playing) > 30
    assert sum(t.how != "played straight through" for t in s.e.tracks[1:]) >= len(s.e.tracks) - 2


def test_pause_is_seamless():
    x, _ = song(120, 60)
    s = Sim(L, [(x, None)], lead=20)
    s.run(30)
    n = len(s.out)
    s.e.feed(np.zeros((SR // 5, 2), np.float32))  # silence captured before the pause is noticed
    s.e.pause()
    for _ in range(20):
        s.e.feed(np.zeros((s.block, 2), np.float32))
        assert not s.e.read(s.block).any()
    s.e.resume()
    s.e.feed(np.zeros((s.block, 2), np.float32))
    y = s.run()
    i = np.flatnonzero(np.abs(y).max(1) > 1e-3)[0]
    k = np.flatnonzero(np.abs(x).max(1) > 1e-3)[0]
    m = 40 * SR
    d = np.abs(y[i:i + m] - x[k:k + m]).max(1)
    assert n and (d > 0.02).mean() < 1e-3


def test_pausing_rebuilds_the_head_start_and_loses_nothing():
    x, _ = song(120, 90)
    s = Sim(L, [(x, None)], lead=20)
    asked = []
    s.e.on_filled = lambda: asked.append(s.t)
    s.run(40)
    s.e.target = 30 * SR              # as if 10 s had been used up
    s.e.hold()
    for _ in range(70):
        s.step()
        assert not s.out[-1].any() and not asked
    while not asked:
        s.step()
    assert 30 <= s.e.lead / SR < 30.5
    for _ in range(4):                # the player needs a moment to stop
        s.step()
    s.e.feed(np.zeros((SR // 2, 2), np.float32))
    s.e.pause()
    held = s.e.lead
    s.e.feed(np.zeros((SR, 2), np.float32))
    assert s.e.lead == held
    s.e.resume()
    y = s.run()
    y = np.concatenate(s.out)
    y = y[np.abs(y).max(1) > 0]
    ref = x[np.abs(x).max(1) > 0]
    k = np.flatnonzero(np.abs(ref - y[0]).max(1) == 0)[0]
    m = 80 * SR
    assert (np.abs(y[:m] - ref[k:k + m]).max(1) > 0.02).mean() < 1e-3


def test_play_while_still_catching_up():
    s = Sim(L, [song(120, 60)], lead=20)
    s.run(30)
    s.e.hold()
    s.step()
    s.e.resume()
    for _ in range(3):
        s.step()
    assert s.out[-1].any() and s.e.lead > 19 * SR


def test_skip_button_moves_on_within_half_a_minute():
    a, b = song(120, 90), song(124, 60, seed=4)
    s = Sim(L, [a, b])
    asked = []
    s.e.on_need_next = lambda: asked.append(1)
    s.run(80)
    s.e.next()
    assert asked
    # what the app does on "next": the player jumps to the following song
    s.src = np.concatenate([s.src[:s.t], b[0]])
    s.e.track("Song B", "Artist", "B", skipped=True)
    t0 = len(s.out)
    while s.e.status().now.title != "Song B":
        s.step()
        assert len(s.out) - t0 < 450
    assert s.e.lead > 15 * SR
    assert "straight" not in s.e.status().now.how


def test_skipping_through_several_songs():
    a = song(120, 60)
    s = Sim(L, [a])
    s.run(75)
    t = song(100, 60, seed=2)[0]
    s.src = np.concatenate([s.src[:s.t], t[:5 * SR], t[20 * SR:24 * SR], song(118, 60, seed=9)[0]])
    base = s.t
    s.events = [(base, "X", "x"), (base + 5 * SR, "Y", "y"), (base + 9 * SR, "Z", "z")]
    s.run(110)
    assert s.e.status().now.title == "Z"
    assert [t.title for t in s.e.tracks][-1] == "Z" and len(s.e.tracks) <= 2


def test_skip_button_pressed_for_every_new_song():
    """It must not use up the head start, or nothing is mixed any more."""
    songs = [song(b, 60, seed=i)[0] for i, b in enumerate((104, 126, 88, 140, 97, 118, 80, 132, 110, 92))]
    s = Sim(Drums(), [(songs[0], None)], lead=90, max_blend=40)
    k, how, low = 0, [], 99

    def jump():
        nonlocal k
        k += 1
        s.src = np.concatenate([s.src[:s.t], np.zeros((SR // 2, 2), np.float32), songs[k]])
        s.e.track(f"Song {k}", "Artist", f"{k}", skipped=True)
    s.e.on_need_next = jump
    while s.e.state != "playing":
        s.step()
    while k < len(songs) - 1:
        s.e.next()
        before = len(s.out)
        while s.e.status().now.title != f"Song {k}":
            s.step()
            assert len(s.out) - before < 500, "stuck"
        low = min(low, s.e.lead / SR)
        how.append(s.e.status().now.how)
        s.run(1)
    assert low > 20 and not [h for h in how if "straight" in h or "gap" in h or "crossfade" in h], (low, how)


def test_skip_button_during_a_transition():
    a, b, c = song(120, 60), song(124, 90, seed=4), song(118, 60, seed=9)
    s = Sim(L, [a, b, c])
    asked = []
    s.e.on_need_next = lambda: asked.append(1)
    while s.e.splice is None:
        s.step()
    s.e.next()                        # the first song is still the main one: already moving on
    assert not asked and not s.e.skip
    while s.e.splice_pos < s.e.splice.b_at:
        s.step()
    s.e.next()                        # now it means the song after the one coming in
    assert s.e.splice is not None and len(asked) == 1
    s.src = np.concatenate([s.src[:s.t], c[0]])
    s.events = []
    s.e.track("Song C", "Artist", "C", skipped=True)
    t0 = len(s.out)
    while s.e.status().now.title != "Song C":
        s.step()
        assert len(s.out) - t0 < 450
    assert not s.e.skip


@pytest.mark.parametrize("bpm", [70, 96, 128, 174])
def test_loops_of_the_old_song_are_short(bpm, layout):
    """More than about 8 s of it, heard again, sounds as if the old song had started again."""
    _, s = transition(song(bpm, 40), song(bpm * 1.02, 60, seed=5), budget=5, max_blend=40,
                      listener=Drums(), effects=("parts", "ride"))
    d, lay = layout[0]
    assert lay.bed and lay.bed * d.m * d.p.ga.period <= 8.3, s.detail


@pytest.mark.parametrize("bpm,times,short", [(72, 2, False), (170, 2, False), (72, 2, True), (170, 3, True)])
def test_the_last_bars_are_not_repeated_for_long(bpm, times, short):
    _, s = transition(song(bpm, 40), song(bpm * 1.55, 60, seed=5), budget=0, floor_gap=25 * SR,
                      max_blend=40, effects=("echo",), short=short)
    assert f"last 2 bars played {times}x" in s.detail, s.detail


@pytest.mark.parametrize("b_bpm", [124, 88])
@pytest.mark.parametrize("style", STYLES)
def test_moving_on_starts_at_once_and_repeats_nothing(b_bpm, style, layout):
    tl, s = transition(song(120, 90), song(b_bpm, 60, seed=5), played=60, budget=18, floor_gap=20 * SR,
                       max_blend=40, listener=Drums(), effects=(style,), leaving=True)
    apart = b_bpm == 88 and style not in APART
    assert s.kind in (style, "fade" if apart else "blend") and "play" not in s.detail, s.detail
    earliest = tl.head - 40 * SR - 1 * SR - 60 * SR
    assert 0 <= s.src_out - earliest < 4.5 * SR
    if layout:
        assert not layout[0][1].bed


@pytest.mark.parametrize("planned", [False, True])
def test_skip_button_does_not_jump_inside_the_old_song(planned):
    """Also when a change at the end of the song had been planned already."""
    a, b, c = song(120, 60), song(95, 80, seed=4), song(118, 60, seed=9)
    s = Sim(L, [a, b, c])
    while not (s.e.pending if planned else [t for t in s.e.tracks if t.state == "located"]):
        s.step()
    assert s.e.splice is None
    e, at, kinds = s.e, s.e.p, set()
    e.next()
    while e.status().now.title != "Song 1":
        before = e.p
        s.step()
        if e.splice is None:
            assert 0 <= e.p - before <= s.block + 1
        else:
            kinds.add(e.splice.kind)
        assert e.p - at < 45 * SR
    assert "skip" not in kinds and not e.skip


def test_a_last_hit_that_rings_out_is_not_looped(layout):
    a, b = song(120, 40), song(126, 60, seed=5)
    x, bar = a[0].copy(), 2 * SR
    for i in range(24, 40, 2):        # one hit every two bars, dying away
        x[i * bar:(i + 2) * bar] *= np.exp(-np.arange(2 * bar) / SR * 2.5)[:, None].astype(np.float32)
    _, s = transition((x, a[1]), b, budget=5, max_blend=30, listener=Drums())
    assert "plays on" not in s.detail


@pytest.mark.parametrize("bpm", [66, 124])
def test_a_build_up_does_not_thin_out_for_long(bpm, layout):
    kw = dict(budget=5, max_blend=40, listener=Drums())
    a, b = song(bpm, 40), song(bpm * 1.02, 60, seed=5)
    _, s = transition(a, b, effects=("build", "ride"), **kw)
    d = layout[0][0]
    assert s.kind == "build"
    end = d.pre + int(d.at(d.until))
    k = int(2 * d.beat(1))
    level = np.array([np.sqrt((s.audio[i:i + k] ** 2).mean()) for i in range(end - 6 * k, end, k)])
    assert (level[:4] > 0.5 * np.median(level[:3])).all()  # still full a bar before the drop
    # the new song is there meanwhile, and does not wait for its beat until the very end
    assert d.until < d.n and np.abs(d.held(d.until)[SR:2 * SR]).max() > 0.01


def test_a_song_without_a_beat_to_loop_may_use_all_that_is_spare(layout, monkeypatch):
    monkeypatch.setattr(mixer, "_bed", lambda p: None)
    kw = dict(budget=8, max_blend=40, listener=Drums(), effects=("parts", "ride"))
    a, b = song(120, 40), song(124, 60, seed=5)
    short, long = transition(a, b, **kw)[1], transition(a, b, spare=20 * SR, **kw)[1]
    assert short.drain <= 8 * SR < 14 * SR < long.drain <= 20 * SR


def test_low_head_start_is_won_back(layout):
    """When it is short, the old beat plays alone for some bars before the new song enters."""
    _, s = transition(song(120, 40), song(126, 60, seed=5), budget=3, floor_gap=10 * SR,
                      max_blend=30, listener=Drums(), effects=("parts", "ride"))
    assert layout[0][1].own < 0 and s.drain < -5 * SR and layout[0][0].body > 18 * SR, s.detail


@pytest.mark.parametrize("listener", [L, Drums()], ids=["whole", "parts"])
@pytest.mark.parametrize("start", [36, 31, 29, 23])
def test_little_head_start_is_won_back_song_by_song(start, listener):
    """After a skip. Every song is mixed meanwhile."""
    s = Sim(listener, [song(b, 60, seed=i) for i, b in enumerate((100, 80, 112, 88, 79, 128, 96, 120))],
            lead=start, max_blend=40)
    while s.e.state != "playing":
        s.step()
    s.e.target = 90 * SR
    how = {}
    while s.t < len(s.src):
        s.step()
        how.update((t.title, t.how) for t in s.e.tracks if t.how)
    assert len(how) >= 6 and not [h for h in how.values() if "straight" in h], how
    assert s.e.lead > (start + 8) * SR or s.e.lead > 45 * SR, (s.e.lead / SR, how)


@pytest.mark.parametrize("listener", [L, Drums()], ids=["whole", "parts"])
@pytest.mark.parametrize("ending, gap", [("fade", 1.5), ("fade", 3.5), ("cold", 5.0)])
def test_a_long_silence_is_closed_with_little_head_start(ending, gap, listener):
    songs = [song(b, 40, seed=i, ending="cold" if i % 2 else ending)
             for i, b in enumerate((100, 88, 112, 96, 120))]
    for i in (0, 2):  # every other change
        songs[i] = np.pad(songs[i][0], ((0, int(gap * SR)), (0, 0))), songs[i][1]
    s = Sim(listener, songs, gap=0.5, lead=31, max_blend=40)
    while s.e.state != "playing":
        s.step()
    s.e.target = 90 * SR
    how, low = {}, 99
    while s.t < len(s.src):
        s.step()
        low = min(low, s.e.lead / SR)
        how.update((t.title, t.how) for t in s.e.tracks if t.how)
    assert len(how) >= 4 and not [h for h in how.values() if "straight" in h], how
    assert low > 15, (low, how)


def test_skip_does_not_get_stuck_when_the_next_song_begins_by_itself():
    """After several skips so little head start is left that the song starts during the planning."""
    a, b, c = song(120, 60), song(95, 60, seed=4), song(118, 60, seed=9)
    s = Sim(L, [a, b, c])
    s.run(100)
    e, prepare = s.e, s.e._prepare

    def slow(i, t):
        e.p = max(e.p, t.start - int(0.3 * SR))
        prepare(i, t)
        for _ in range(6):            # planning takes 0.6 s, and the music plays on meanwhile
            s.out.append(e.read(s.block))
    e._prepare = slow
    e.next()
    assert e.skip
    while e.status().now.title != "Song 1":
        s.step()
    for _ in range(100):
        s.step()
    assert not e.skip and e.status().now.title == "Song 1"


def test_interlude_is_heard_as_recorded():
    """A short track that plays to its end is kept; one that was skipped away from is dropped."""
    a, x, b = song(120, 50), song(95, 6, seed=3), song(118, 50, seed=9)
    for finished in (True, False):
        s = Sim(L, [a, x, b])
        track = s.e.track
        s.e.track = lambda *k: track(*k, finished=finished)
        y = s.run()
        n, at = 10 * SR, len(a[0]) + int(1.2 * SR) + SR
        piece = s.src[at:at + n, 0]
        probe = piece[:SR // 10]
        near = np.flatnonzero(y[:-n, 0] == probe[100])
        heard = any(np.array_equal(y[i - 100:i - 100 + n, 0], piece) for i in near if i >= 100)
        assert heard == finished
        assert s.e.status().now.title == "Song 2"


def test_gapless_album_is_left_alone():
    x, _ = song(120, 80)
    cut = 90 * SR
    s = Sim(L, [(x[:cut], None), (x[cut:], None)], gap=0, albums=["Same", "Same"], lead=40)
    y = s.run()
    i = np.flatnonzero(np.abs(y).max(1) > 1e-3)[0]
    k = np.flatnonzero(np.abs(x).max(1) > 1e-3)[0]
    m = 120 * SR
    assert np.array_equal(y[i:i + m], x[k:k + m])


def test_a_song_with_nothing_before_it():
    """Splitting the end of the previous song early must cope when there is no previous audio."""
    lengths = []

    def stems(x, model=None):
        lengths.append(len(x) / SR)
        assert len(x), "the stem model fails on empty input"
        return {k: x / 4 for k in ("drums", "bass", "vocals", "other")}
    ears = Listener(use_ai=False)
    ears.stem_model, ears.stem_speed, ears.stems = "model", 60.0, stems
    faint = np.full((SR // 2, 2), 5e-4, np.float32)  # audible, so kept, but below any music
    s = Sim(ears, [(np.concatenate([faint, song(120, 40)[0]]), []), song(118, 40, seed=9)])
    s.e.track("Placeholder")
    s.run()
    assert lengths and min(lengths) >= 1
    assert s.e.status().now.title == "Song 1"


def test_player_that_was_only_shown_is_not_a_song():
    """Apple Music shows its last song when Segue starts, but the music comes from another app."""
    from segue.engine import Engine
    e = Engine(None, lead=45)
    e.track("Shown", "A")
    e.feed(np.full((SR, 2), 0.1, np.float32))
    e.track("Heard", "B")
    assert [(t.title, t.state, t.start) for t in e.tracks] == [("Heard", "done", 0)]
    for _ in range(5):
        e.feed(np.full((SR, 2), 0.1, np.float32))
    e.track("Next", "C")
    assert [t.title for t in e.tracks] == ["Heard", "Next"]


@pytest.mark.parametrize("gap", [5, 9, 11.5])
@pytest.mark.parametrize("lead", [45, 60])
def test_a_long_silence_after_a_song_without_a_beat_is_closed(gap, lead):
    """Changing the station: the old song breaks off, and nothing plays while the next one loads."""
    class Deaf(Listener):
        def beats(self, x):
            return None
    songs = [ambient(70), song(126, 80)[0]]
    songs = [(x[0] if isinstance(x, tuple) else x, None) for x in songs]
    s = Sim(Deaf(use_ai=False), songs, gap=gap, lead=lead)
    y = np.abs(s.run()).max(1)
    first = np.flatnonzero(y > 1e-3)[[0, -1]]
    blocks = y[first[0]:first[1]][:(first[1] - first[0]) // 4800 * 4800].reshape(-1, 4800).max(1) < 1e-3
    longest = max((len(r) for r in "".join("x" if q else " " for q in blocks).split()), default=0) / 10
    assert longest < 2.5, s.e.tracks[1].how
    assert min(s.leads[int(10 * (lead + 5)):int(10 * (lead + 60))]) > 15


def test_nothing_jumps_back_to_a_stretch_that_was_left_out():
    """Seen live: a second was taken for a song of its own. A drop to drop mix left it out, and the
    change that had been planned for it would have played the next song from its start again."""
    from segue.engine import Engine
    from segue.mixer import Splice
    e = Engine(None, lead=45)
    e.track("A")
    ramp = np.linspace(0.1, 0.9, 100 * SR, dtype=np.float32)
    e.feed(np.stack([ramp, ramp], 1))
    e.state = "playing"
    quiet = np.zeros((SR, 2), np.float32)
    e.pending = [Splice(10 * SR, quiet, 60 * SR, "drop"), Splice(40 * SR, quiet, 42 * SR, "fade")]
    y = np.concatenate([e.read(SR // 10) for _ in range(300)])[:, 0]
    after = y[int(11.1 * SR):]
    assert after.min() > ramp[59 * SR] and not e.pending
    e.pending = [Splice(e.p + SR, quiet, e.p + 20 * SR, "drop")]
    t = type(e.tracks[0])("B", "", "", hint=e.p + 9 * SR)
    t.start = t.prev_end = e.p + 9 * SR
    t.state = "located"
    e.tracks.append(t)
    e._prepare(1, t)                             # begins inside the planned mix
    assert t.state == "done" and len(e.pending) == 1
