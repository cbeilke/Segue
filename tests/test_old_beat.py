"""Styles made of the old song's beat need one. A listener heard a beat chop from a song whose end had none into one with a
big beat: "it was just going super loud bass to silence back and forth"."""
from types import SimpleNamespace

import numpy as np
import pytest

from sim import song
from test_engine import Split, desk, transition  # noqa: F401
from segue import mixer


def mix(only, ends=99, old=0.4, new=0.4, enter=0, **kw):
    """From a song whose drums stop at bar `ends` of 40."""
    a = song(75, 40, chan=0, drums=(0, ends), snare=old)
    b = song(75, 60, chan=1, seed=5, drums=(enter, 999), snare=new)
    return transition(a, b, budget=8, max_blend=40, listener=Split(), effects=(*only, "ride"), **kw)[1]


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("style", mixer.BEAT_ONLY)
def test_without_an_old_beat_there_is_nothing_to_chop_or_swap(style, dynamic, desk):  # noqa: F811
    s = mix((style,), ends=24, dynamic=dynamic)
    assert not desk[0].old_beat()
    assert s.kind != style and "no beat left in the old song" in s.note


@pytest.mark.parametrize("style", mixer.OLD_BEAT)
def test_with_two_good_beats_every_one_of_them_is_there(style, desk):  # noqa: F811
    s = mix((style,))
    assert desk[0].old_beat() and s.kind == style and "no beat left" not in s.note


@pytest.mark.parametrize("style", [k for k in mixer.OLD_BEAT if k not in mixer.BEAT_ONLY])
def test_the_others_give_way_to_a_style_that_needs_no_beat(style):
    assert mix((style, "dive"), ends=24).kind == "dive"


class Levels(mixer.Desk):
    """Only the levels per bar of two songs: decibels of drums and bass."""

    def __init__(self, old, new, n=16, hit=8, ai=True, loop=("drums", "bass")):
        self.lay = SimpleNamespace(parts=loop)
        self.ai, self.n, self.bed, self.hit = ai, n, True, hit
        self.a, self.b = {}, {}
        self.loud = {}
        for x, (drums, bass) in ((self.a, old), (self.b, new)):
            lv = {k: np.broadcast_to(np.asarray(v, float), n).copy() for k, v in (("drums", drums), ("bass", bass))}
            lv["mix"] = 10 * np.log10(sum(10 ** (v / 10) for v in lv.values()) + 10 ** -1.8)
            self.loud[id(x)] = lv

    def moment(self, least=0):
        return self.hit

    def at(self, bar):
        return np.asarray(bar) * 2.0 * mixer.SR


BEAT = (-15, -15)


@pytest.mark.parametrize("old, new, fits", [
    (BEAT, BEAT, True),
    ((-21, -21), BEAT, True), (BEAT, (-21, -21), True),              # evened out by the chop
    ((-30, -30), BEAT, False), (BEAT, (-30, -30), False),            # not by that much, either way
    ((-60, -15), BEAT, False), (BEAT, (-60, -15), False),            # a bass alone is no beat
    ((np.r_[np.full(12, -15), np.full(4, -60)], -40), BEAT, False)])  # it stops halfway through the chop
def test_a_beat_chop_needs_two_beats_of_about_the_same_strength(old, new, fits):
    assert Levels(old, new).beats_match() == fits


def test_a_beat_that_is_long_over_is_not_taken_for_one():
    assert Levels(BEAT, BEAT).old_beat()
    assert Levels((-32, -15), BEAT).old_beat()                       # a soft one is still a beat
    assert not Levels(BEAT, BEAT, loop=("drums", "bass", "other")).old_beat()  # no steady one was found to loop
    assert not Levels((np.r_[np.full(5, -15), np.full(11, -40)], -40), BEAT).old_beat()
    assert Levels((np.r_[np.full(7, -15), np.full(9, -60)], -40), BEAT).old_beat()  # one bar of rest before the new one
