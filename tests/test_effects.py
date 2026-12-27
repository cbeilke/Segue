import numpy as np
import pytest

from sim import attacks, song
from segue import SR
from segue import effects as fx


def tone(f, sec=4):
    t = np.arange(int(sec * SR)) / SR
    return np.repeat(0.3 * np.sin(2 * np.pi * f * t)[:, None], 2, 1).astype(np.float32)


def pitch(x):
    s = np.abs(np.fft.rfft(x[:, 0] * np.hanning(len(x)), 8 * len(x)))
    return np.argmax(s) * SR / (8 * len(x))


def rms(x):
    return float(np.sqrt((x ** 2).mean()))


@pytest.mark.parametrize("faster", [1.25, 1.08, 1.03, 0.97, 0.92, 0.8])
def test_warp_places_beats(faster):
    x, b = song(120, 16)
    y = fx.warp(x, b[:33], b[:33] / faster, reach=0.004)
    d = attacks(y[:, 0], b[1:31] / faster) - attacks(x[:, 0], b[1:31])
    assert np.abs(np.median(d)) < 5 and np.abs(d).max() < 10


@pytest.mark.parametrize("ratio", [0.85, 1.2])
def test_tonal_warp_keeps_pitch_level_and_steadiness(ratio):
    x = tone(220) + tone(277.2) + tone(329.6)
    n = len(x)
    y = fx.warp_tonal(x, [0, n], [0, n * ratio])
    assert abs(len(y) - n * ratio) < 2
    mid = y[SR // 2:-SR // 2]
    assert abs(pitch(mid) - pitch(x)) < 1
    lv = np.array([rms(mid[i:i + 4800]) for i in range(0, len(mid) - 4800, 4800)])
    ref = np.array([rms(x[i:i + 4800]) for i in range(0, len(x) - 4800, 4800)])
    assert abs(lv.mean() / ref.mean() - 1) < 0.06 and lv.std() / lv.mean() < 0.12


def test_tonal_warp_starts_as_the_original():
    """The first moment must continue the untouched capture without a click."""
    x, _ = song(120, 8)
    y = fx.warp_tonal(x, [0, SR, 5 * SR], [0, SR, 4.4 * SR])
    k = SR // 2
    assert np.abs(y[:k] - x[:k]).max() < 0.02


@pytest.mark.parametrize("semis", [-2, 1, 2])
@pytest.mark.parametrize("tonal", [True, False])
def test_pitch_shift(semis, tonal):
    x = tone(330)
    n = len(x)
    y = fx.render(x, [0, n], [0, n], [semis, semis], tonal)
    assert len(y) == n
    cents = 1200 * np.log2(pitch(y[SR // 2:-SR // 2]) / 330)
    assert abs(cents - 100 * semis) < 8


def test_open_filters_change_nothing_and_closed_ones_remove():
    x, _ = song(120, 4)
    n = len(x)
    assert np.abs(fx.sweep(x, ((0, 20), (n, 20)), "high") - x).max() < 1e-3
    assert np.abs(fx.sweep(x, ((0, 20000), (n, 20000)), "low") - x).max() < 1e-3
    assert rms(fx.sweep(tone(80), ((0, 800), (4 * SR, 800)), "high")) < 0.01 * rms(tone(80))
    assert rms(fx.sweep(tone(6000), ((0, 800), (4 * SR, 800)), "low")) < 0.01 * rms(tone(6000))


def test_echo_repeats_on_time_and_dies_away():
    x = np.zeros((SR // 10, 2), np.float32)
    x[:480] = np.random.default_rng(0).normal(0, 0.3, (480, 2))
    d = int(0.3 * SR)
    y = fx.echo(x, d, 6 * SR)
    lv = [rms(y[k * d:k * d + 960]) for k in range(1, 8)]
    assert rms(y[:d - 500]) < 1e-3 * lv[0]
    assert all(b < a for a, b in zip(lv, lv[1:])) and lv[-1] < 0.1 * lv[0]
    assert rms(y[-SR:]) < 0.02 * lv[0]


def test_reverb_is_as_loud_as_its_input_and_ends():
    x = np.random.default_rng(0).normal(0, 0.1, (6 * SR, 2)).astype(np.float32)
    x = fx.band(x, 200, 3000)
    y = fx.reverb(x, 2, 12 * SR)
    assert 0.6 < rms(y[4 * SR:6 * SR]) / rms(x[4 * SR:]) < 1.6
    assert rms(y[9 * SR:]) < 1e-3


def test_brake_falls_and_stops():
    y = fx.brake(tone(440), 2 * SR)
    assert pitch(y[:SR // 4]) > 380 > pitch(y[SR:SR + SR // 4]) and np.abs(y[-50:]).max() < 0.01


@pytest.mark.parametrize("beats", [3, 4, 6, 8])
def test_roll(beats):
    p = fx.roll_pattern(beats)
    assert sum(p) == beats and p[0] == 1 and p[-1] == 0.25
    x, b = song(120, 2)
    e = np.concatenate([[0], np.cumsum(p)]) * SR / 2
    y = fx.roll(x, e)
    assert len(y) == round(e[-1])
    assert np.array_equal(y[int(e[1]) + 300:int(e[1]) + 5000], x[300:5000])


def test_riser_climbs():
    y = fx.riser(4 * SR)
    lv = [rms(y[i * SR:(i + 1) * SR]) for i in range(4)]
    assert lv == sorted(lv) and lv[0] < 0.1 and 0.5 < lv[3] < 1.1


@pytest.mark.parametrize("reach", [0.004, 0.012])
@pytest.mark.parametrize("faster", [1.3, 1.1, 1.02, 0.98, 0.9, 0.75])
def test_drum_hits_are_neither_early_nor_late(faster, reach):
    rng = np.random.default_rng(0)
    hit = (rng.normal(0, 0.2, 6000) * np.exp(-np.arange(6000) / 500)).astype(np.float32)
    x, src = np.zeros((SR * 21, 2), np.float32), 4800 + np.arange(40) * SR // 2
    for i in src:
        x[i:i + len(hit)] += hit[:, None]
    y = fx.warp(x, src, src / faster, reach)
    late = attacks(y[:, 0], src[1:-1] / faster - src[0] / faster) - attacks(x[:, 0], src[1:-1])
    assert abs(np.median(late)) < 3 and np.abs(late).max() < 7.5


def test_stretching_looks_only_at_the_stretch_it_is_asked_for():
    x = song(124, 30, seed=3)[0]
    src = np.linspace(8 * SR, 20 * SR, 25)
    out = np.concatenate([[0], np.cumsum(np.diff(src) * np.linspace(1, 1.05, 24))])
    other = x.copy()
    other[:5 * SR] = 0
    other[24 * SR:] *= -1
    for stretch in (fx.warp, fx.warp_tonal):
        assert np.array_equal(stretch(x, src, out), stretch(other, src, out))


@pytest.mark.parametrize("kind,points,open,busy", [
    ("high", ((0, 25), (20, 25), (24, 900)), (0, 19.8), (20, 30)), ("high", ((0, 20), (30, 20)), (0, 30), None),
    ("low", ((5, 18000), (9, 300), (14, 20000)), (14.2, 30), (5, 13.8)),
    ("low", ((0, 400), (6, 20000), (30, 20000)), (6.2, 30), (0, 5.8))])
def test_a_sweep_leaves_alone_what_the_open_filter_passes(kind, points, open, busy):
    x = song(124, 30, seed=3)[0]
    points = [(t * SR, hz) for t, hz in points]
    whole = fx._sweep(x, np.array([p[0] for p in points], float), np.array([p[1] for p in points], float), kind)
    y = fx.sweep(x, points, kind)
    assert y.dtype == np.float32 and len(y) == len(x)
    lo, hi = (int(t * SR) for t in open)
    assert np.array_equal(y[lo:hi], x[lo:hi])
    if busy:  # the same as when all of it goes through the filter
        lo, hi = (int(t * SR) for t in busy)
        assert np.abs(y[lo:hi] - whole[lo:hi]).max() < 2e-4 * np.abs(x).max()
        assert np.abs(whole[lo:hi] - x[lo:hi]).max() > 0.02
    # where the two meet, one fades into the other
    assert np.all(np.abs(y - whole) <= np.abs(x - whole) + 1e-4)


def test_limiter_does_not_roughen_held_notes():
    t = np.arange(6 * SR) / SR
    tone = 0.5 * np.sin(2 * np.pi * 440 * t)
    bass = 0.9 * np.tanh(6 * np.sin(2 * np.pi * 50 * t)) * (t % 0.5 < 0.3) * (t > 1) * (t < 5)
    x = np.repeat((tone + bass)[:, None], 2, 1).astype(np.float32)
    y = fx.limit(x)
    assert np.abs(y).max() <= 0.9801
    ok = np.abs(x[:, 0]) > 0.1
    g = np.interp(np.arange(len(x)), np.flatnonzero(ok), y[ok, 0] / x[ok, 0])   # what it did to the tone
    k = slice(3 * SR // 2, 3 * SR // 2 + 65536)
    p = np.abs(np.fft.rfft((tone * g)[k] * np.blackman(65536))) ** 2
    f = np.fft.rfftfreq(65536, 1 / SR)
    near = np.abs(f - 440) < 20
    assert 10 * np.log10(p[~near].sum() / p[near].sum()) < -45                  # it was -33 up to a1.00
    assert np.array_equal(y[:SR // 2], x[:SR // 2]) and np.array_equal(y[-SR // 2:], x[-SR // 2:])


def test_limiter_keeps_the_ends_as_they_are_and_never_clips():
    x = np.full((2 * SR, 2), 0.5, np.float32)
    x[SR // 20:-SR // 20] = 1.7                                                 # loud 50 ms from either end
    y = fx.limit(x)
    k = SR // 50
    assert np.abs(y).max() <= 0.9801 and np.array_equal(y[:k], x[:k]) and np.array_equal(y[-k:], x[-k:])
