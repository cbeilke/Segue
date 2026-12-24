import numpy as np
import pytest

from sim import Sim, ambient, attacks, song
from segue import SR
from segue.analysis import Listener, dsp_beats, find_boundary, harmony, make_grid
from segue import mixer
from segue.mixer import make_transition
from segue.timeline import Timeline

L = Listener(use_ai=False)


STYLES = ("parts", "filter", "echo", "build", "wash", "brake")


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


def test_long_blend_pays_with_loops_and_can_win_time_back(desk):
    a, b = song(120, 40, chan=0), song(124, 40, chan=1, seed=5)
    drains = []
    for budget, gap in ((12, 0), (4, 0), (4, 10)):
        _, s = transition(a, b, budget=budget, floor_gap=gap * SR, effects=())
        assert 2 * s.b_at > 23 * SR, s.detail
        assert s.drain <= budget * SR
        d = misalignment_ms(s, desk)
        assert np.abs(np.median(d)) < 10 and np.abs(d).max() < 25, d.round(1)
        drains.append(s.drain / SR)
    assert drains[0] > 4 >= drains[1] and drains[2] < 0


@pytest.mark.parametrize("bpm", [124, 88])
@pytest.mark.parametrize("style", STYLES)
def test_no_level_hole(style, bpm):
    """Transitions neither dip nor jump by more than a few dB."""
    _, s = transition(song(120, 30, ending="fade"), song(bpm, 40, seed=5), effects=(style,))
    x = s.audio.mean(1)
    n = 2 * SR
    lv = [10 * np.log10((x[i:i + n] ** 2).mean()) for i in range(0, len(x) - n, SR // 2)]
    assert max(lv) - min(lv) < 7, np.round(lv)


def test_far_apart_tempos_change_with_an_effect_not_a_crossfade():
    a, b = song(120, 30), song(88, 40)
    kinds, recent = [], ()
    for _ in range(4):
        _, s = transition(a, b, recent=recent)
        kinds.append(s.kind)
        recent = (s.kind,) + recent[:2]
    assert set(kinds) <= {"echo", "build", "wash", "brake"} and len(set(kinds)) >= 3, kinds
    assert transition(a, b, effects=())[1].kind == "fade"


def test_shared_beat_styles_vary():
    a, b = song(120, 30), song(124, 40)
    kinds, recent = [], ()
    for _ in range(3):
        _, s = transition(a, b, recent=recent)
        kinds.append(s.kind)
        recent = (s.kind,) + recent[:2]
    assert len(set(kinds)) == 3 and set(kinds) <= {"filter", "echo", "build"}


def test_song_without_a_beat():
    _, s = transition(ambient(40), song(118, 40))
    assert s.kind in ("wash", "echo", "build")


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
    shared = bpm != 88
    assert s.kind == (style if shared == (style in ("parts", "filter", "echo", "build")) or
                      style in ("echo", "build") else "blend" if shared else "fade")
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
