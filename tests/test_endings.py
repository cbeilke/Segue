"""How old songs end: with applause, out of time, dying away, or with a voice that never pauses. A listener heard all of them go
wrong in one playlist: "it just kept playing distorted applause well into the intro"."""
import numpy as np
import pytest

from sim import ambient, song
from test_engine import Split, desk, singer, transition  # noqa: F401
from segue import SR, mixer
from segue.analysis import applause
from segue.effects import band

EVERY = tuple(mixer.EFFECTS)


def clapping(seconds, level=0.1, seed=0):
    r, n = np.random.default_rng(seed), int(seconds * SR)
    y = np.zeros((n, 2))
    for _ in range(int(seconds * 200)):
        at, size = int(r.integers(0, n - 1000)), int(r.integers(250, 900))
        y[at:at + size] += (r.normal(0, 1, size) * np.exp(-np.arange(size) / 150) * r.uniform(0.2, 1))[:, None] * r.uniform(0.3, 1, 2)
    y *= level / np.sqrt((y ** 2).mean())
    return (y * np.interp(np.arange(n) / SR, [0, 1, seconds - 2, seconds], [0, 1, 1, 0.2])[:, None]).astype(np.float32)


def level(x):
    return 10 * np.log10((x ** 2).mean() + 1e-12)


def then(a, x):
    return np.concatenate([a[0], x.astype(np.float32)]), a[1]


@pytest.mark.parametrize("seconds", [4, 8, 14])
def test_applause_is_told_from_music(seconds):
    x = song(120, 16)[0]
    at = applause(np.concatenate([x, clapping(seconds)]))
    assert abs(at - len(x) / SR) < 1.1
    assert applause(np.concatenate([x, clapping(seconds), np.zeros((SR, 2), np.float32)])) is not None


@pytest.mark.parametrize("x", [song(120, 16)[0], song(85, 12, snare=0.6)[0], song(174, 24, ending="fade")[0], ambient(30)[0],
                               np.concatenate([song(120, 16)[0], clapping(1.5)]),
                               np.concatenate([song(120, 16)[0], np.repeat(0.2 * np.sin(np.arange(9 * SR) / SR * 300)[:, None], 2, 1)])])
def test_music_is_not_applause(x):
    assert applause(x) is None


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("bpm", [124, 95])
def test_applause_is_neither_looped_nor_stretched(bpm, dynamic, desk):  # noqa: F811
    a = song(120, 24)
    music = len(a[0])
    tl, s = transition(then(a, clapping(12)), song(bpm, 40, seed=5), listener=Split(), effects=EVERY, max_blend=24, dynamic=dynamic,
                       worth=15 * SR)
    assert s.src_out < music + SR                       # the mix begins where the music ends, or before
    for d in desk:
        for x in d.a.values():                          # nothing of it is left once the new song has taken over
            assert level(x[int(d.at(min(d.n, d.own + 2))):]) < -20 or d.bed
    new = tl.get(s.src_in - SR, s.src_in)
    assert np.array_equal(s.audio[-SR // 20:], new[-SR // 20:])


def test_applause_fades_out_under_the_new_song():
    a = song(120, 24)
    _, s = transition(then(a, clapping(10)), ambient(60), effects=("echo",), worth=15 * SR)
    assert s.kind == "echo" and "applause fades out" in s.detail


class Timed(Split):
    """Hears beats of its own at the end of the old song."""

    def __init__(self, beats):
        self.heard = beats

    def pulses(self, x):
        return self.heard(len(x) / SR)


def even(seconds):
    return np.arange(0.0, seconds, 0.5)


def rubato(seconds):
    return np.cumsum(np.random.default_rng(3).uniform(0.35, 1.3, 40))[:int(seconds)]


def test_an_end_out_of_time_is_neither_looped_nor_stretched(desk):  # noqa: F811
    _, s = transition(song(120, 24), song(124, 40, seed=5), listener=Timed(rubato), effects=EVERY)
    assert not desk and s.kind in ("freeze", "wash", "brake", "echo") and "does not keep time" in s.note


@pytest.mark.parametrize("beats", [even, lambda seconds: None, lambda seconds: np.arange(0.0, seconds, 1.0)])
def test_an_end_in_time_is_mixed_on_the_beat(beats, desk):  # noqa: F811
    # without the beat model nothing is known about it, and half as many beats are in time as well
    _, s = transition(song(120, 24), song(124, 40, seed=5), listener=Timed(beats), effects=EVERY)
    assert desk and "not on one beat" not in s.note


def dying(seconds=14, bpm=120):
    """A song that is 13 dB down at once, and then takes this long to go."""
    x, beats = song(bpm, 32)
    x, n = x.copy(), int(seconds * SR)
    x[-n:] *= 10 ** (np.interp(np.arange(n), [0, SR // 2, n], [0, -13, -34]) / 20)[:, None].astype(np.float32)
    return x, beats


@pytest.mark.parametrize("style", ["echo", "riser", "reverse", "wash"])
def test_no_hole_after_a_song_that_dies_away(style):
    a = dying()
    tl, s = transition(a, song(83, 40, seed=5), gap=0, effects=(style,), worth=12 * SR, budget=12)
    assert s.kind == style
    heard = np.concatenate([tl.get(s.src_out - 4 * SR, s.src_out), s.audio])
    lv = np.array([level(heard[i:i + SR]) for i in range(0, len(heard) - SR, SR // 4)])
    usual = level(a[0][:20 * SR])
    assert lv.min() > usual - 19                        # it used to go on until it was 30 dB down


def test_nothing_is_wound_up_or_stopped_that_has_died_away():
    kw = dict(gap=0, worth=12 * SR, budget=12)
    _, s = transition(dying(), song(83, 40, seed=5), effects=("wind", "spin", "brake", "echo"), **kw)
    assert s.kind == "echo"
    _, s = transition(dying(), song(83, 40, seed=5), effects=("wind",), **kw)
    assert s.kind == "wind"                             # unless nothing else is wanted


def test_a_short_head_start_is_not_spent_on_a_long_end():
    _, s = transition(dying(), song(83, 40, seed=5), gap=0, effects=("echo",), budget=2, short=True)
    assert s is None or s.drain <= 2.1 * SR


@pytest.mark.parametrize("tail", ["stop", "note"])
def test_a_held_chord_can_be_heard(tail):
    """A song that stops dead, and one with a soft deep note after that: what was held used to be next to nothing."""
    x, beats = song(120, 20)
    t = np.arange(int(1.6 * SR)) / SR
    rest = 0.02 * np.sin(2 * np.pi * 48 * t) * np.exp(-t) if tail == "note" else np.zeros(SR // 2)
    a = then((x, beats), np.repeat(rest[:, None], 2, 1))
    b = np.zeros((40 * SR, 2), np.float32), beats
    _, s = transition(a, b, gap=0, effects=("freeze",), budget=12)
    assert s.kind == "freeze"
    held = band(s.audio[s.b_at + SR // 4:s.b_at + 2 * SR], 200, 8000)
    assert level(held) > level(band(x[-10 * SR:], 200, 8000)) - 9


def voice(x):
    """The level of the voice of singer(), every 50 ms."""
    y = band(x, 3200, 3400)
    return np.array([level(y[i:i + SR // 20]) for i in range(0, len(y) - SR // 20, SR // 20)])


@pytest.mark.parametrize("style", ["riser", "gate", "parts", "echo", "phone"])
def test_a_voice_that_never_pauses_is_not_cut_off(style, desk):  # noqa: F811
    _, s = transition(singer(120, 30, 0), song(124, 40, seed=5), listener=Split(), effects=(style, "ride"))
    d = desk[-1]
    fader, _, out = d.singers(*([d.until] if style in ("riser", "gate", "phone") else []))
    going = np.flatnonzero((fader[:, 0] < 0.95) & (fader[:, 0] > 0.05))
    assert s.kind == style and len(going) > 0.7 * SR    # it was gone within 0.2 s
    assert out <= d.until + 0.01                        # and not still there when everything else of the old song ends


def test_a_voice_that_pauses_stops_there(desk):  # noqa: F811
    x, beats = singer(120, 30, 0)
    x = x.copy()
    transition((x, beats), song(124, 40, seed=5), listener=Split(), effects=("parts",))
    d = desk[-1]
    at = d.at([0.45 * d.n, 0.6 * d.n]).astype(int)
    d.a["vocals"][at[0]:at[1]] = 0
    fader, _, out = d.singers()
    assert at[0] <= d.at(out) <= at[1] + SR // 4
    going = np.flatnonzero((fader[:, 0] < 0.95) & (fader[:, 0] > 0.05))
    assert len(going) < 0.5 * SR
