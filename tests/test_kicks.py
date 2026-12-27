"""Drops go together only when their kicks do."""
import numpy as np
import pytest

from segue import SR, whole
from segue.drops import kicks
from segue.timeline import Timeline
from segue.whole import Drop, fit, why


def drums(bpm, pattern, seconds=16):
    """Bass drum hits at the given quarters of each bar, over a bass line that never stops."""
    beat, n = 60 / bpm, int(seconds * SR)
    t = np.arange(n) / SR
    y = 0.15 * np.sin(2 * np.pi * 55 * t)
    hit = np.arange(int(0.18 * SR)) / SR
    hit = np.sin(2 * np.pi * 60 * hit) * np.exp(-hit * 22)
    for bar in range(int(seconds / beat / 4)):
        for at in pattern:
            i = int((bar * 4 + at) * beat * SR)
            y[i:i + len(hit)] += 0.7 * hit[:len(y[i:i + len(hit)])]
    tl = Timeline(60)
    tl.append(np.repeat(y[:, None], 2, 1).astype(np.float32))
    return tl


HOUSE, HALF, TRAP = (0, 1, 2, 3), (0, 2.5), (0, 0.75, 2.5, 3.25)


def test_kicks_tells_house_from_half_time():
    k = {(bpm, p): kicks(drums(bpm, p), 0, 16 * SR, 60 / bpm) for bpm in (124, 136, 140) for p in (HOUSE, HALF, TRAP)}
    assert min(v for (_, p), v in k.items() if p == HOUSE) > 0.6
    assert max(v for (_, p), v in k.items() if p != HOUSE) < 0.3


@pytest.mark.parametrize("pattern", [HOUSE, HALF])
def test_kicks_when_the_beat_is_counted_at_half_speed(pattern):
    tl = drums(140, pattern)
    assert abs(kicks(tl, 0, 16 * SR, 60 / 70) - kicks(tl, 0, 16 * SR, 60 / 140)) < 0.02


def test_kicks_is_silent_about_what_it_cannot_hear():
    tl = drums(128, HOUSE)
    assert kicks(tl, 0, 5 * SR, 60 / 128) is None       # too short
    quiet = Timeline(60)
    quiet.append(np.zeros((16 * SR, 2), np.float32))
    assert kicks(quiet, 0, 16 * SR, 60 / 128) is None


NOTES = np.array([5, 0, 1, 0, 4, 1, 0, 5, 0, 1, 0, 1.0])


def drop(k, bpm=138):
    return Drop(0, 14, 60 / bpm, NOTES, (-10, -8), k)


def test_half_time_does_not_lead_into_house():
    assert fit(drop(0.05, 140), drop(0.7, 136), True) is None
    assert fit(drop(0.7, 136), drop(0.05, 140), True) is None
    for a, b in ((0.05, 0.1), (0.7, 0.6), (0.3, 0.6), (None, 0.7), (0.05, None)):
        assert fit(drop(a), drop(b), True) is not None


def test_edm_mode_only_refuses_what_is_far_apart():
    apart, alike = fit(drop(0.2), drop(0.65)), fit(drop(0.65), drop(0.65))
    assert apart is not None and alike > apart > alike - 0.5
    assert fit(drop(0.2), drop(0.65), True) is None
    assert fit(drop(0.05), drop(0.7)) is None and fit(drop(0.7), drop(0.05)) is None


def test_route_takes_the_song_as_a_whole_instead():
    length = 240 * SR
    def songs(k):
        return [whole.Song(i * length, (i + 1) * length,
                           [Drop(i * length + int(s * SR), 14, 60 / 138, NOTES, (-10, -8), v) for s in (60, 150)])
                for i, v in enumerate((0.05, k))]
    assert whole.route(songs(0.1), 0, sure=True)[0] is not None
    assert whole.route(songs(0.7), 0, sure=True) == [None]


def test_the_log_says_what_was_compared():
    assert why(drop(0.05), drop(0.7)) == "kicks 0.05 and 0.70, rise 14 and 14 dB, chords 1.00"
    assert why(Drop(0, 12, 0.5), drop(0.7)) == "kicks ? and 0.70, rise 12 and 14 dB, chords ?"
