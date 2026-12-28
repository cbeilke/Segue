"""Which style is chosen for which songs, and what the bass swap, chop, riser and backspin do."""
import numpy as np
import pytest

from sim import song
from segue import SR, mixer
from segue import effects as fx
from segue.effects import band
from test_engine import Split, desk, layout, transition  # noqa: F401 (desk and layout are fixtures)


def db(x):
    return 10 * np.log10((np.asarray(x, float) ** 2).mean() + 1e-12)


def mix(style, a_bpm=120, b_bpm=124, enter=4, **kw):
    a = song(a_bpm, 40, chan=0, snare=0.3)
    b = song(b_bpm, 60, chan=1, seed=5, drums=(enter, 999), snare=0.3)
    return transition(a, b, budget=5, max_blend=40, listener=Split(), effects=(style, "ride"), **kw)


def bars(d, x, lo, hi, per=1):
    """Level of x in each piece of a bar between two bars of the overlap."""
    edges = d.pre + d.at(np.arange(lo * per, hi * per + 1) / per).astype(int)
    return np.array([db(x[p:q]) for p, q in zip(edges[:-1], edges[1:])])


# --- the choice ----------------------------------------------------------------------------------

def suits(**traits):
    t = dict(dict(fit=0.5, clash=0, far=0.3, grow=0.4, hit=1, soft=0.3, alike=0.3, lift=0.3, busy=0.5,
                  tune=0.5, sings=0.6, entry=0, choppy=0), **traits)
    scores = {k: at + sum(w * t[name] for name, w in adds.items()) for k, (at, adds) in mixer.SUITS.items()}
    return max(scores, key=scores.get)


@pytest.mark.parametrize("style, traits", [
    ("parts", dict(tune=1, sings=1, busy=0)),                         # melody and voice, no beat yet
    ("filter", dict(fit=1, lift=0, sings=0)),                         # the chords go together
    ("swap", dict(alike=1, busy=1, far=0)),                           # two beats of the same kind
    ("chop", dict(alike=0, busy=1, sings=0, soft=0, tune=0)),         # two different ones
    ("chop", dict(choppy=1, busy=0.6)),                               # an old song that is choppy itself
    ("echo", dict(soft=1, fit=0, lift=0, busy=0.2, far=0)),           # the new song is much quieter
    ("echo", dict(clash=1, fit=0, soft=0.6, far=0)),                  # the chords do not go together
    ("build", dict(grow=1, lift=0.8, tune=0, sings=0)),               # it gets bigger
    ("riser", dict(lift=1, entry=1, sings=0.3, tune=0.3, busy=0.4)),  # its beat comes in with force
    ("spin", dict(far=1, fit=0, soft=0, sings=0, tune=0, busy=0.2, lift=0)),   # little in common
    ("dive", dict(tune=1, fit=0.8, busy=0, soft=0.6, hit=0, sings=0.2, alike=0)),   # a melody, and no beat to wait for
    ("jet", dict(hit=0, alike=1, tune=1, busy=0.6, sings=0.3)),       # a melody over like beats, and no moment to use
    ("gate", dict(lift=1, entry=1, sings=0, alike=0, busy=0.3, tune=0.2, grow=0)),  # the new beat arrives with force
    ("half", dict(far=1, grow=1, soft=0, fit=0.6, alike=0.5, lift=0.2, sings=0.3)),  # far apart in tempo
    ("breakdown", dict(tune=1, lift=0.8, sings=1, busy=0, grow=0.2, fit=0.3)),  # melodies that can stand alone
    ("phone", dict(entry=1, lift=0.6, clash=1, fit=0, sings=0, soft=0, tune=0)),    # chords that do not fit
    ("scratch", dict(busy=0.9, entry=1, alike=0, fit=0, sings=1, lift=0.2, soft=0.5, tune=0))])  # a fresh beat, and a voice
def test_each_style_has_songs_that_it_suits_best(style, traits):
    assert suits(**traits) == style


def test_no_style_takes_most_of_the_songs():
    """Part swaps once made up four out of five changes. Going by what was measured on 187 pairs of real
    songs (the numbers only: nothing of the songs is in that file), every style is used and none rules."""
    import json
    from pathlib import Path
    real = json.loads((Path(__file__).parent / "real_traits.json").read_text())
    won = [suits(**dict(zip(real["traits"], row))) for row in real["pairs"]]
    share = {k: won.count(k) / len(won) for k in mixer.SUITS}
    assert len(won) > 150 and max(share.values()) < 0.25 and min(share.values()) >= 0.02, share
    assert share["parts"] > 0.1 and share["filter"] > 0.08          # the two that the listener rated highest
    # nor where the new beat has no moment to hit; four of the first ten mixes of a playlist were flangers
    calm = [suits(**dict(zip(real["traits"], row), hit=0, entry=0)) for row in real["pairs"]]
    assert max(calm.count(k) for k in mixer.SUITS) < 0.3 * len(calm) and calm.count("jet") and calm.count("swap")
    rng = np.random.default_rng(0)  # and whatever the songs are like, none wins most of the time
    names = ("fit", "far", "grow", "soft", "alike", "lift", "busy", "tune", "sings")
    won = [suits(hit=float(rng.random() < 0.8), entry=float(rng.random() < 0.25),
                 **dict(zip(names, rng.random(len(names))))) for _ in range(2000)]
    assert max(won.count(k) for k in mixer.SUITS) < 0.3 * len(won)


def test_neither_wash_nor_backspin_is_the_favorite():
    rng = np.random.default_rng(0)
    won = []
    for _ in range(2000):
        t = dict(zip(("driven", "soft", "apart"), rng.random(3)), fades=float(rng.random() < 0.25),
                 quiet=max(0, rng.random() - 0.5))
        won.append(max(("wash", "spin"), key=lambda k: mixer.LEVEL[k][0] + sum(
            w * t[name] for name, w in mixer.LEVEL[k][1].items())))
    assert 0.4 < won.count("wash") / len(won) < 0.6, won.count("wash")


@pytest.mark.parametrize("snare, style", [(0.9, "spin"), (0.01, "wash")])
@pytest.mark.parametrize("effects", [("wash", "spin"), ("spin", "wash")])
def test_how_the_old_song_ends_decides_between_wash_and_backspin(snare, style, effects):
    """A beat is stopped dead, a melody dissolves. Tempos and the new song are the same."""
    _, s = transition(song(120, 40, snare=snare), song(84, 40, seed=5), listener=Split(), effects=effects)
    assert s.kind == style and s.note.startswith("not on one beat: tempos too far apart; " + style), s.note


def test_traits_are_measured_from_the_songs(desk):  # noqa: F811
    mix("parts", b_bpm=120, enter=0)
    same = desk[0].traits(1.0)
    mix("parts", b_bpm=140, enter=8)
    late = desk[0].traits(140 / 120)
    for t in (same, late):
        assert all(0 <= v <= 1 for v in t.values()), t
        assert {k for _, adds in mixer.SUITS.values() for k in adds} <= set(t)
    assert same["busy"] > 0.9 > 0.8 > late["busy"] and same["alike"] > 0.6
    assert (same["entry"], late["entry"]) == (0, 1) and same["far"] == 0 < 0.5 < late["far"]


@pytest.mark.parametrize("enter", [4, 6, 8])
def test_the_new_beat_hits_where_it_comes_in(enter, desk):  # noqa: F811
    mix("riser", enter=enter)
    assert desk[0].moment() == enter and desk[0].until == enter


# --- the four styles -----------------------------------------------------------------------------

def test_bass_swap_plays_both_beats_but_never_two_basses(desk):  # noqa: F811
    _, s = mix("swap", enter=0)
    d, n = desk[0], desk[0].n
    hats, lows = band(s.audio, 5000, 20000), band(s.audio, 30, 100)
    old, new = (bars(d, hats[:, k:k + 1], 0, n) for k in (0, 1))
    mid = slice(n // 4, int(0.7 * n))
    assert min(old[mid]) > -60 and min(new[mid]) > -60 and abs(np.median(old[mid] - new[mid])) < 8
    old, new = (bars(d, lows[:, k:k + 1], 0, n) for k in (0, 1))
    at = int(np.argmax(new > old))
    assert n // 4 < at < n and (old[1:at - 1] > new[1:at - 1] + 10).all() and \
        (new[at + 1:-1] > old[at + 1:-1] + 10).all(), (old.round(), new.round())
    beat = bars(d, lows, at - 1, at + 1, d.m)
    assert beat[d.m - 1] < beat[:d.m - 1].mean() - 6 < beat[d.m] - 6  # a breath before the new bass


def test_chop_cuts_between_the_beats_in_shorter_and_shorter_turns(desk):  # noqa: F811
    _, s = mix("chop", enter=0)
    d = desk[0]
    span = 8 if d.n >= 16 else 4
    hats = band(s.audio, 5000, 20000)
    old, new = (bars(d, hats[:, k:k + 1], d.until - span, d.until, d.m) for k in (0, 1))
    mine = new > old
    assert (np.abs(new - old) > 12).all(), (old.round(), new.round())  # one beat at a time
    cuts = np.flatnonzero(np.diff(mine.astype(int)))
    turns = np.diff(np.concatenate([[-1], cuts, [len(mine) - 1]]))
    assert mine[0] and not mine[-1] and len(turns) >= 6 and turns[-1] == 1
    assert list(turns) == sorted(turns, reverse=True), turns
    after = d.pre + int(d.at(d.until)) + SR // 10
    assert db(hats[after:after + 2 * SR, :1]) < db(hats[after:after + 2 * SR, 1:]) - 20


def test_riser_climbs_and_leaves_the_bar_line_to_the_new_beat(desk):  # noqa: F811
    _, s = mix("riser", enter=8)
    d = desk[0]
    hit = d.pre + int(d.at(d.until))
    lows, both = band(s.audio, 30, 100), s.audio.sum(1, keepdims=True)
    assert db(lows[hit - SR:hit - SR // 4]) < db(lows[hit:hit + SR]) - 10         # the bass is back at once
    noise = [db(band(both, 9000, 15000)[hit - k * SR:hit - (k - 1) * SR]) for k in (6, 1)]
    assert noise[1] > noise[0] + 3
    level = [db(s.audio[i:i + SR // 2]) for i in range(hit - 6 * SR, hit - SR // 2, SR // 2)]
    assert min(level) > max(level) - 7                                            # and nothing thins out
    late = s.audio[hit + 4 * SR:hit + 6 * SR]
    assert db(late[:, :1]) < db(late[:, 1:]) - 15                                 # the old song is gone


def test_backspin_ends_on_the_bar_line(desk):  # noqa: F811
    _, s = mix("spin", enter=8)
    d = desk[0]
    hit = d.pre + int(d.at(d.until))
    hats = band(s.audio, 5000, 20000)
    assert db(hats[hit - 3 * SR:hit - 2 * SR, 1:]) < db(hats[hit:hit + SR, 1:]) - 20  # its beat waited
    assert db(s.audio[hit - SR:hit - SR // 2, :1]) > db(s.audio[hit - 3 * SR:hit - 2 * SR, :1]) - 10
    assert db(s.audio[hit + 2 * SR:hit + 4 * SR, :1]) < db(s.audio[hit + 2 * SR:hit + 4 * SR, 1:]) - 15


def test_only_a_record_that_still_plays_is_spun_back(layout, monkeypatch):
    """Heard live: "close to perfect", then a rewind of the drums that were left under the new song."""
    monkeypatch.setitem(mixer.SUITS, "spin", (9, {}))           # it would win every time
    every = tuple(k for k in mixer.EFFECTS if k not in ("key", "ride"))
    s = clashing(every)
    _, lay = layout[0]
    assert lay.bed and "other" not in lay.parts and s.kind != "spin"
    assert clashing(("spin",)).kind == "spin"                   # unless nothing else may be used
    a, b = song(135, 60, chan=0, snare=0.3), song(140, 80, chan=1, seed=5, snare=0.3)
    monkeypatch.setattr(mixer, "_bed", lambda p: None)
    s = transition(a, b, budget=60, max_blend=40, listener=Split(), effects=every + ("ride",))[1]
    assert not layout[0][1].bed and s.kind == "spin"            # the old song itself


@pytest.mark.parametrize("style", ["riser", "spin"])
@pytest.mark.parametrize("listener", [Split(), None], ids=["parts", "whole"])
def test_without_a_shared_beat(style, listener):
    a, b = song(120, 30, chan=0), song(150, 40, chan=1, seed=5)
    kw = dict(listener=listener) if listener else {}
    tl, s = transition(a, b, budget=6, effects=(style,), **kw)
    assert s.kind == style and s.detail.startswith(mixer.EFFECTS[style]) and s.drain <= 6 * SR
    assert np.abs(s.audio).max() <= 1 and np.isfinite(s.audio).all()
    assert np.array_equal(s.audio[-2000:], tl.get(s.src_in - 2000, s.src_in))
    k = SR // 100
    assert np.abs(s.audio[:k] - tl.get(s.src_out, s.src_out + k)).max() < 0.02
    assert db(s.audio[s.b_at + 3 * SR:, :1]) < db(s.audio[s.b_at + 3 * SR:, 1:]) - 15


# --- their sounds --------------------------------------------------------------------------------

def test_backspin_runs_backwards_and_out():
    n = SR
    t = np.arange(3 * SR) / SR
    x = np.repeat(np.sin(2 * np.pi * np.cumsum(200 + 200 * t) / SR)[:, None], 2, 1).astype(np.float32)
    y = fx.backspin(x, n)
    tones = [np.abs(np.fft.rfft(y[i:i + n // 8, 0] * np.hanning(n // 8))).argmax() * 8 for i in
             (n // 6, n // 2, 3 * n // 4)]
    assert len(y) == n and tones[0] > 1.8 * 700 and tones[0] > tones[1] > tones[2]  # fast, then slower
    assert np.abs(y[-20:]).max() < 0.02 and np.abs(y[:20]).max() < 0.2


def test_impact_starts_loud_and_dies_away():
    y = fx.impact(2 * SR)
    lv = [db(y[i:i + SR // 4]) for i in range(0, 2 * SR, SR // 4)]
    assert -4 < lv[0] < 2 and all(q < p for p, q in zip(lv, lv[1:])) and np.abs(y[-20:]).max() < 0.01


def test_a_looped_beat_with_dead_rests_gets_a_room(monkeypatch):
    from types import SimpleNamespace as NS
    rng = np.random.default_rng(1)
    n, bar = 24 * SR, 2 * SR
    hit = rng.normal(0, 0.2, (bar, 2)).astype(np.float32)
    hit[int(1.5 * SR):] = 0                              # half a second of nothing in every bar
    gated = np.tile(hit, (n // bar, 1))
    full = gated + rng.normal(0, 0.03, gated.shape).astype(np.float32)   # the song had something there
    zero = np.zeros_like(gated)
    me = NS(ai=True, lay=NS(parts=("drums", "bass")), p=NS(a=full, solid=n / SR), rings=0.0)
    a = dict(drums=gated, bass=zero, other=zero, vocals=zero)
    out = mixer.Desk._ring(me, a, 4 * SR, 20 * SR)
    rest = lambda x, k: float(np.sqrt((x[k * bar + int(1.6 * SR):k * bar + int(1.9 * SR)] ** 2).mean()))
    assert me.rings > 0.1 and rest(gated, 5) == 0 and rest(out["drums"], 5) > 0.003
    assert rest(out["drums"], 5) < 0.3 * 0.2             # well under the hits
    assert np.array_equal(out["drums"][:4 * SR], gated[:4 * SR]) and np.array_equal(out["drums"][20 * SR:], gated[20 * SR:])
    assert out["bass"] is zero
    # a beat that keeps going, or a song that has such rests itself, is left as it is
    steady = dict(a, drums=full)
    assert mixer.Desk._ring(me, steady, 4 * SR, 20 * SR) is steady
    me.p = NS(a=gated, solid=n / SR)
    assert mixer.Desk._ring(me, a, 4 * SR, 20 * SR) is a
    me.lay = NS(parts=("drums", "bass", "other"))
    assert mixer.Desk._ring(me, a, 4 * SR, 20 * SR) is a


# --- chords that clash ---------------------------------------------------------------------------

def clashing(effects, **kw):
    """Two songs a semitone apart, with head start for a long overlap and no key shift to help."""
    a = song(135, 60, root=45, chan=0, snare=0.3)
    b = song(140, 80, root=46, chan=1, seed=5, snare=0.3)
    return transition(a, b, budget=60, max_blend=40, listener=Split(), effects=effects + ("ride",), **kw)[1]


def silent(s, d):
    """Seconds from where the new song begins until it is heard."""
    x = s.audio[d.pre:, 1]
    step = SR // 4
    level = np.sqrt((x[:len(x) // step * step].reshape(-1, step) ** 2).mean(1))
    return np.flatnonzero(level > 0.2 * np.median(level[-16:]))[0] / 4


@pytest.mark.parametrize("style", mixer.WAITING)
def test_the_opening_of_a_song_with_other_chords_is_heard(style, layout):
    """It once stayed silent for 18 of 24 bars, and then burst in 31 seconds into the song."""
    s = clashing((style,))
    d, lay = layout[0]
    assert s.kind == style and d.clash and lay.bed and lay.own <= 2  # the old song has ended, and only its beat is left
    assert silent(s, d) < 6


@pytest.mark.parametrize("style", [k for k in mixer.WAITING if k != "breakdown"])
def test_other_chords_and_no_beat_to_carry_on(style, layout, monkeypatch):
    monkeypatch.setattr(mixer, "_bed", lambda p: None)
    s = clashing((style,))
    d, lay = layout[0]
    assert s.kind == style and d.clash and lay.bars <= 4  # nothing to lie under for long
    assert silent(s, d) < 8


def test_a_style_that_waits_is_not_chosen_for_a_long_overlap_with_other_chords(layout, monkeypatch):
    monkeypatch.setattr(mixer, "_bed", lambda p: None)
    s = clashing(tuple(k for k in mixer.EFFECTS if k not in ("key", "ride")))
    d, _ = layout[0]
    assert d.clash and d.n > 4 and s.kind not in mixer.WAITING


def test_songs_whose_chords_fit_still_overlap_as_recorded(layout):
    a = song(135, 60, chan=0, snare=0.3)
    b = song(140, 80, chan=1, seed=5, snare=0.3)
    s = transition(a, b, budget=60, max_blend=40, listener=Split(), effects=("build", "ride"))[1]
    d, lay = layout[0]
    assert s.kind == "build" and not d.clash and lay.own > 2 and silent(s, d) < 8
