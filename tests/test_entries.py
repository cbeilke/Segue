"""How songs begin and end in a mix: loud voices climb in, bare endings are not dragged out, and what is choppy."""
import re

import numpy as np
import pytest
from scipy.signal import butter, sosfiltfilt
from sim import song
from test_engine import Split, desk, transition  # noqa: F401 (desk is a fixture)
from test_variety import bars, db

from segue import SR, mixer
from segue.analysis import choppiness
from segue.effects import band

LOW = butter(4, 150, "low", fs=SR, output="sos")


# --- a new song that starts loud -----------------------------------------------------------------

def voiced(style, level, a_voice=0.0, **kw):
    """The old song in the left channel into a new one in the right with a voice from its first beat on."""
    a, b = song(140, 60, chan=0, snare=0.3)[0].copy(), song(145, 60, chan=1, seed=5, drums=(8, 999), snare=0.3)[0].copy()
    for x, side, g in ((a, 0, a_voice), (b, 1, level)):
        x[:, side] += g * np.sin(2 * np.pi * 3300 * np.arange(len(x)) / SR).astype(np.float32)
    return transition((a, None), (b, None), budget=5, max_blend=40, listener=Split(), effects=(style, "ride"), **kw)[1]


@pytest.mark.parametrize("a_voice", [0, 0.1], ids=["alone", "after a voice"])
@pytest.mark.parametrize("style", [k for k in mixer.SUITS])
def test_a_loud_voice_climbs_in(style, a_voice, desk):  # noqa: F811
    """"A loud vocal synth that needed to be faded in rather than played all at once"."""
    s = voiced(style, 0.25, a_voice)
    d = desk[0]
    assert s.kind == style and d.climbs["vocals"] >= 10 and "new voice climbs" in s.note, (d.climbs, s.note)
    voice = band(s.audio[:, 1:], 3200, 3400)
    level = bars(d, voice, 0, d.n, 2)                           # of every half bar
    own = level[-6:].max()
    heard = level[level > own - 17]                             # below that are only the hits of the old drums
    assert heard[0] < own - 7 and heard[-1] > own - 3, (own.round(), level.round())
    assert np.diff(heard).max() < 11, heard.round()             # the largest step is the one where the beat hits


@pytest.mark.parametrize("style", ["riser", "parts", "echo"])
def test_a_soft_voice_comes_in_as_it_is(style, desk):  # noqa: F811
    s = voiced(style, 0.015)
    assert s.kind == style and not desk[0].climbs["vocals"] and "new voice" not in s.note


def test_without_parts_there_is_no_voice_to_fade(desk):  # noqa: F811
    s = transition(song(140, 60), song(145, 60, seed=5), max_blend=40, effects=("riser", "ride"))[1]
    assert s.kind == "riser" and "vocals" not in desk[0].climbs


# --- an old song that ends bare ------------------------------------------------------------------

def ending(n, how, bpm=120, total=40):
    """A song whose last n bars are only its bass, or everything but much softer."""
    x = song(bpm, total)[0].copy()
    at = int((total - n) * 4 * 60 / bpm * SR)
    x[at:] = 0.7 * sosfiltfilt(LOW, x[at:], axis=0) if how == "bass" else 0.45 * x[at:]
    return x.astype(np.float32), None


APART = ("echo", "reverse", "riser", "build", "spin")
ROOM = dict(budget=3, floor_gap=20 * SR)


def left_out(s):
    """Seconds of the old song that were not played, going by what the log says."""
    found = re.search(r"(\d+) s of its end left out", s.detail)
    return int(found[1]) if found else 0


@pytest.mark.parametrize("listener", [Split(), None], ids=["parts", "whole"])
@pytest.mark.parametrize("how", ["bass", "soft"])
@pytest.mark.parametrize("style", APART)
def test_a_thin_ending_is_played_once(style, how, listener):
    """Its last two bars were once played three times: "left the last mix sounding empty"."""
    kw = dict(listener=listener) if listener else {}
    tl, s = transition(ending(4, how), song(84, 40, seed=5), effects=(style,), worth=8 * SR, **ROOM, **kw)
    assert s.kind == style and "played" not in s.detail and not left_out(s), s.detail
    assert s.src_out == pytest.approx(76 * SR, abs=0.1 * SR)         # its real last two bars
    assert np.abs(s.audio[:480] - tl.get(s.src_out, s.src_out + 480)).max() < 0.02


@pytest.mark.parametrize("how", ["bass", "soft"])
def test_a_long_soft_end_is_not_cut_off(how):
    """"Sounds like it missed the end": a song may go soft 12 s before it is over."""
    a, b = ending(6, how), song(84, 40, seed=5)
    kw = dict(effects=("echo",), worth=8 * SR, budget=15, floor_gap=20 * SR)
    s = transition(a, b, **kw)[1]
    assert not left_out(s) and s.src_out == pytest.approx(76 * SR, abs=0.1 * SR), s.detail
    s = transition(a, b, short=True, **kw)[1]                       # unless there is hardly any head start
    assert left_out(s) in (11, 12, 13) and "played" in s.detail, s.detail


def test_a_fade_is_left_before_it_is_silent():
    a = song(120, 40)[0].copy()
    a[-16 * SR:] *= np.linspace(1, 0, 16 * SR, dtype=np.float32)[:, None] ** 2
    s = transition((a, None), song(84, 40, seed=5), effects=("echo",), budget=8, worth=8 * SR)[1]
    left = len(a) / SR - s.src_out / SR - 4                          # the effect takes two bars
    assert 1 < left < 6.1 and "played" not in s.detail, (left, s.detail)


def test_a_full_ending_may_still_be_repeated():
    s = transition(song(120, 40), song(84, 40, seed=5), effects=("echo",), worth=8 * SR, **ROOM)[1]
    assert "last 2 bars played 2x" in s.detail, s.detail
    s = transition(song(120, 40), song(84, 40, seed=5), effects=("echo",), short=True, **ROOM)[1]
    assert "last 2 bars played 3x" in s.detail, s.detail            # when head start is needed badly


def test_the_style_that_fits_best_may_cost_a_little_more(monkeypatch):
    """A wash scored best where a build was made of bars played three times: it cost a few seconds too many."""
    monkeypatch.setitem(mixer.LEVEL, "wash", (1.5, {}))
    a, b = song(120, 40), song(84, 40, seed=5)
    kw = dict(budget=1, gap=3, effects=("wash", "build"))
    assert transition(a, b, **kw)[1].kind == "build"
    s = transition(a, b, worth=8 * SR, **kw)[1]
    assert s.kind == "wash" and SR < s.drain <= 8 * SR


# --- a song that is choppy -----------------------------------------------------------------------

def stutter(x, bpm, share, gap):
    """In `share` of all beats, the first quarter of the beat four times, or bursts with gaps."""
    y, beat = x.copy(), 60 / bpm * SR
    for k in range(int(len(x) / beat) - 1):
        if (k * 7) % 10 >= 10 * share:
            continue
        at, n = int(k * beat), int(beat / 4)
        piece = x[at:at + n].copy()
        if gap:
            piece[n // 2:] = 0
        for i in range(4):
            y[at + i * n:at + (i + 1) * n] = piece
    return y


def chords(bpm, seconds=30):
    """A voice and chords that move all the time, as other + vocals of a song would."""
    rng, t = np.random.default_rng(3), np.arange(int(seconds * SR)) / SR
    y = sum(np.sin(2 * np.pi * np.cumsum(f * (1 + 0.02 * np.interp(t, np.arange(0, seconds + 1, 0.15), rng.normal(
        0, 1, len(np.arange(0, seconds + 1, 0.15)))))) / SR) * np.interp(t, np.arange(0, seconds + 1, 0.04), 10 ** rng.uniform(
            -1.2, 0, len(np.arange(0, seconds + 1, 0.04)))) for f in np.geomspace(220, 9000, 24))
    return np.repeat((0.02 * y)[:, None], 2, 1).astype(np.float32)


@pytest.mark.parametrize("bpm", [70, 128, 174])
def test_choppiness_tells_stutter_from_music(bpm):
    x, index = chords(bpm), lambda t: t * bpm / 60
    fast = bpm * 2 if bpm < 88 else bpm
    assert choppiness(x, x, index) < 0.1
    for gap in (False, True):
        some, much = (choppiness(y, y, index) for y in (stutter(x, fast, q, gap) for q in (0.1, 0.5)))
        assert much > 0.8 and some < much + 1e-9, (gap, some, much)


def test_pumping_is_not_choppy():
    """The kick of a house track pushes everything else down on every beat."""
    x, beat = chords(126), 60 / 126
    t = np.arange(len(x)) / SR % beat
    pumped = x * np.interp(t, (0, 0.004, 0.1, 0.3), (1, 0.05, 0.1, 1))[:, None].astype(np.float32)
    assert choppiness(pumped, pumped, lambda s: s / beat) < 0.1


def test_choppiness_needs_enough_to_go_by():
    x = stutter(chords(128), 128, 0.5, True)
    assert choppiness(x[:7 * SR], x[:7 * SR], lambda t: t * 128 / 60) == 0
    assert choppiness(0 * x, 0 * x, lambda t: t * 128 / 60) == 0


def test_a_choppy_old_song_speaks_for_a_beat_chop(desk, monkeypatch):  # noqa: F811
    a, b = song(128, 40, snare=0.3), song(130, 60, seed=5, snare=0.3)
    kw = dict(budget=5, max_blend=40, listener=Split(), effects=("chop", "ride"))
    plain = transition(a, b, **kw)[1]
    was = desk[0].traits(1.0)["choppy"]
    monkeypatch.setattr(mixer, "choppiness", lambda *x: 0.8)
    choppy = transition(a, b, **kw)[1]
    score = lambda s: float(s.note.split("chop ")[1].split(";")[0].split(",")[0])
    assert was < 0.2 and "choppy 0.80" in choppy.note
    assert score(choppy) - score(plain) == pytest.approx(0.25 * (0.8 - was), abs=0.011)


def test_the_choppiness_of_the_whole_app_is_heard_at_the_right_place(monkeypatch):
    """Only the old song counts, up to its last sound, and beats are counted where they are."""
    seen, real = [], mixer.choppiness
    monkeypatch.setattr(mixer, "choppiness", lambda tune, mix, index: seen.append((len(tune), index(0.0), index(1.0))) or
                        real(tune, mix, index))
    a, b = song(128, 60), song(130, 60, seed=5)
    n = len(a[0]) - 30 * SR                                     # the engine splits the end of a song early
    transition(a, b, budget=5, max_blend=40, listener=Split(), effects=("chop", "ride"),
               a_stems=(n, Split().stems(a[0][n:])))
    size, first, second = seen[0]
    assert size == pytest.approx(30 * SR, abs=SR) and second - first == pytest.approx(128 / 60, abs=0.01)
    assert (first - n / SR * 128 / 60 + 0.5) % 1 == pytest.approx(0.5, abs=0.05)
