"""Both songs' drums meet on the beat, also where a grid sits a little off them."""
from dataclasses import replace

import numpy as np
import pytest

from sim import song
from test_engine import Split, desk, transition  # noqa: F401 (desk is a fixture)
from segue import SR
from segue.analysis import dsp_beats, drum_lag


@pytest.mark.parametrize("late", [-0.02, -0.01, 0, 0.01, 0.02])
def test_lag_is_measured(late):
    a, ta = song(120, 16)
    b, tb = song(97, 16, seed=3)
    lag = drum_lag(a, ta / SR, b, tb / SR - late)
    assert abs(lag - late) <= 0.0026


def test_no_lag_without_drums_in_both():
    a, ta = song(120, 16)
    b, tb = song(97, 16, seed=3, drums=(0, 0))
    assert drum_lag(a, ta / SR, np.zeros_like(b), tb / SR) == 0
    assert drum_lag(np.zeros_like(a), ta / SR, b, tb / SR) == 0
    assert drum_lag(a, ta[:5] / SR, b, tb / SR) == 0


def test_no_lag_from_noise():
    a, ta = song(120, 16)
    noise = np.random.default_rng(1).normal(0, 0.1, (SR * 30, 2)).astype(np.float32)
    assert drum_lag(a, ta / SR, noise, np.arange(1, 28, 0.5)) == 0


@pytest.mark.parametrize("late_a, late_b", [(0, -0.015), (0.012, 0), (-0.01, 0.012)])
def test_drums_meet_although_the_grids_are_off(late_a, late_b, desk):  # noqa: F811
    class Off(Split):
        calls = 0

        def beats(self, x):  # the old song is asked for first
            g = dsp_beats(x)
            self.calls += 1
            return g and replace(g, times=g.times - (late_a if self.calls == 1 else late_b))
    transition(song(120, 28, chan=0, snare=0.3), song(124, 40, chan=1, seed=5, snare=0.3), listener=Off(),
               max_blend=40, effects=("parts", "ride"))
    d = desk[0]
    assert abs(d.lag - (late_b - late_a)) < 0.006
    beats = d.at(np.arange(1, d.n * d.m - 1) / d.m) / SR
    assert abs(drum_lag(d.a["drums"], beats, d.b["drums"], beats)) <= 0.005
