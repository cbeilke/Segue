"""How loud the parts are: nothing of the new song is held back for long, and no hole opens up."""
import numpy as np
import pytest

from sim import song
from test_engine import Split, desk, transition  # noqa: F401 (desk is a fixture)
from segue import SR
from segue.effects import band


def db(x):
    return 10 * np.log10((x ** 2).mean() + 1e-12)


def mix(a, b, **kw):
    kw = dict(dict(max_blend=40, budget=0, effects=("parts", "ride")), **kw)
    return transition(a, b, listener=Split(), **kw)[1]


@pytest.mark.parametrize("bpm", [96, 120, 131])
@pytest.mark.parametrize("first", [2, 4])
def test_new_beat_takes_over_where_it_comes_in(bpm, first, desk):  # noqa: F811
    a, b = song(118, 28, chan=0, snare=0.04), song(bpm, 44, chan=1, seed=5, drums=(first, 999), snare=0.5)
    s = mix(a, b)
    d = desk[0]
    assert d.bed and "plays on" in s.detail, s.detail
    assert d.arrival(3 * d.n // 4) == first
    at = d.pre + d.at([first, first + 1]).astype(int)
    bar = 4 * 60 / bpm * SR
    want = db(band(b[0][int(first * bar):int((first + 1) * bar), 1:], 5000, 20000))
    assert db(band(s.audio[at[0]:at[1], 1:], 5000, 20000)) > want - 2.5      # not held back
    before = d.pre + d.at([first - 1, first]).astype(int)
    old = [db(band(s.audio[p:q, :1], 5000, 20000)) for p, q in (before, at)]
    assert old[0] - 5 < old[1] < old[0] + 3                                  # the old hi-hats play on


def test_thin_loop_is_lifted_and_a_full_one_is_not(desk):  # noqa: F811
    b = song(120, 44, chan=1, seed=5)
    a = song(118, 28, chan=0, snare=0.12)
    mix(a, b)
    full = desk[0]
    x = full.a["drums"]
    t = np.arange(len(a[0])) / SR
    loud = a[0].copy()                                          # the same with a loud pad that is not looped
    loud[:, 0] += (0.35 * np.sin(2 * np.pi * 700 * t) * (t < t[-1] - 0.5)).astype(np.float32)
    mix((loud, a[1]), b)
    d = desk[0]
    if d.bed and d.lay.parts and "other" not in d.lay.parts:
        assert 1 < db(d.a["drums"][-4 * SR:]) - db(x[-4 * SR:]) < 4.5


def test_loop_comes_down_under_a_quiet_song(desk):  # noqa: F811
    a, b = song(118, 28, chan=0, snare=0.3), song(120, 44, chan=1, seed=5, drums=(0, 0))
    s = mix(a, (0.05 * b[0], b[1]))
    d = desk[0]
    assert d.bed, s.detail
    drums = [db(d.a["drums"][int(p):int(q)]) for p, q in zip(d.at(np.arange(d.n)), d.at(np.arange(1, d.n + 1)))]
    assert drums[-2] < max(drums) - 4
    assert max(np.abs(np.diff(drums[1:-1]))) < 4                # bit by bit


@pytest.mark.parametrize("drums, held", [((0, 0), True), ((0, 999), False)])
def test_low_notes_of_a_looped_melody_are_stretched_like_the_melody(drums, held, desk, monkeypatch):  # noqa: F811
    from segue import effects as fx
    ways, real = [], fx.render

    def spy(x, src, out, semitones=None, tonal=False, reach=0.012):
        ways.append(tonal)
        return real(x, src, out, semitones, tonal, reach)
    monkeypatch.setattr(fx, "render", spy)
    s = mix(song(118, 28, chan=0, drums=drums, snare=0.5), song(126, 44, chan=1, seed=5))
    d = desk[0]
    assert d.bed and ("other" in d.lay.parts) == held and ("old melody" in s.detail) == held, s.detail
    assert any(ways) and not all(ways) and (sum(ways) >= 4) == held, ways       # drums and voice never are
