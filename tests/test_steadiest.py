"""A beat grid from the clearest part of a passage, for songs with a quiet or confusing intro."""
import numpy as np
import pytest

from sim import song
from test_engine import Split, transition
from segue import SR
from segue.analysis import make_grid, steadiest, whole_beats


def detected(times):
    return np.round(np.asarray(times) * 50) / 50  # the model works in 20 ms frames


def worst_ms(grid, true):
    """Largest distance of a true beat from the grid, counted as it is or at half or double speed."""
    k = np.array([grid.index(t) for t in true])
    return 1000 * min(np.abs(k * f - np.round(k * f)).max() * grid.period / f for f in (1, 2, 0.5))


@pytest.mark.parametrize("bpm", [75, 98, 137])
@pytest.mark.parametrize("seed", range(6))
def test_a_messy_intro_does_not_spoil_the_grid(bpm, seed):
    rng = np.random.default_rng(seed)
    p = 60 / bpm
    true = 0.3 + p * np.arange(int(44 / p))
    quiet = true[true < 18]
    quiet = quiet[rng.random(len(quiet)) > 0.4]
    quiet = np.sort(quiet + (rng.random(len(quiet)) < 0.4) * rng.uniform(-0.45, 0.45, len(quiet)) * p)
    raw = np.unique(detected(np.r_[quiet, true[true >= 18]]))
    g = steadiest(raw, true[::4], 45)
    assert g.confidence > 0.6 and abs(g.bpm / bpm - 1) < 0.004 and worst_ms(g, true) < 25
    assert (round(g.index(true[0])) - g.down) % 4 == 0  # bar lines where they belong


@pytest.mark.parametrize("bpm", [75, 98, 137])
def test_a_detector_that_doubles_the_tempo_halfway(bpm):
    p = 60 / bpm
    true = 0.3 + p * np.arange(int(44 / p))
    raw = np.sort(detected(np.r_[true, true[true > 20] + p / 2]))
    g = steadiest(raw, true[::4], 45)
    assert g.confidence > 0.7 and worst_ms(g, true) < 15


@pytest.mark.parametrize("bpm", [70, 105, 128])
@pytest.mark.parametrize("extra", [0.05, 0.3, 0.5, 0.65])
@pytest.mark.parametrize("seed", range(3))
def test_beats_in_between_are_left_out(bpm, extra, seed):
    """The detector adds some of the half beats, in runs, here and there."""
    p, rng = 60 / bpm, np.random.default_rng(seed)
    true = 0.3 + p * np.arange(int(44 / p))
    runs = np.repeat(rng.random(len(true) // 4 + 1) < extra, 4)[:len(true)]
    runs[:3] = True
    raw = np.sort(detected(np.r_[true, true[runs] + p / 2]))
    kept, downs = whole_beats(raw, true[::4])
    g = steadiest(raw, true[::4], 45)
    assert g.confidence > 0.85 and worst_ms(g, true) < 15
    if len(kept) < len(raw):  # else nearly all half beats were there, and double tempo is as good
        assert np.abs(kept[:, None] - true).min(1).max() < 0.02 and len(kept) >= 0.95 * len(true)
        assert g.confidence > 0.97 and abs(g.bpm / bpm - 1) < 0.003
        assert (round(g.index(true[0])) - g.down) % 4 == 0
    else:
        assert extra > 0.4


def test_whole_beats_leaves_other_songs_alone():
    even = detected(0.2 + np.arange(90) * 0.5)
    gaps = np.delete(even, [10, 11, 30, 55])                  # a detector that misses some
    live = np.cumsum(60 / np.linspace(118, 125, 90))
    noise = np.sort(np.random.default_rng(0).uniform(0, 45, 80))
    for raw in (even, gaps, live, noise, even[:5]):
        assert np.array_equal(whole_beats(raw, raw[::4])[0], raw)


def test_what_was_steady_or_had_no_beat_stays_as_it_was():
    live = np.cumsum(60 / np.linspace(118, 125, 90))  # a drummer who speeds up
    a, b = (f(detected(live), live[::4]) for f in (make_grid, lambda r, d: steadiest(r, d, 45)))
    assert np.array_equal(a.times, b.times)
    noise = np.sort(np.random.default_rng(0).uniform(0, 45, 80))
    g = steadiest(noise, noise[::4], 45)
    assert g is None or g.confidence < 0.45
    assert steadiest([1, 2, 3], [1], 45) is None


def test_two_tempos_in_one_passage_are_not_forced_onto_one_grid():
    """The end of one song and the start of the next in a DJ mix: no grid for both."""
    a, b = np.arange(0, 22, 60 / 128), 22.2 + np.arange(0, 22, 60 / 141)
    g = steadiest(detected(np.r_[a, b]), np.r_[a[::4], b[::4]], 45)
    assert g is None or g.confidence < 0.9


def two_tempos(bpm, other, seconds, first):
    """A song whose tempo changes `seconds` after its start (first) or before its end."""
    one, two = song(bpm, 40, seed=1, snare=0.3)[0], song(other, 40, seed=2, snare=0.3)[0]
    n = int(seconds * SR)
    return (np.concatenate([one[:n], two]) if first else np.concatenate([two[:40 * SR], one[:n]])), None


class Rough:
    """Finds no single tempo in a passage with two of them, like the real detector."""
    def __init__(self, change):
        self.change, self.ears, self.asked = change, Split(), []
        self.stem_model, self.stem_speed, self.stems = True, 50.0, self.ears.stems

    def beats(self, x):
        g = self.ears.beats(x)
        self.asked.append(len(x) / SR)
        if len(x) > self.change * SR:
            g.confidence = 0.3
        return g


@pytest.mark.parametrize("where", ["old", "new"])
def test_a_change_of_tempo_away_from_the_overlap_does_not_matter(where):
    ears = Rough(29)
    a = two_tempos(124, 90, 28.5, False) if where == "old" else song(124, 24, snare=0.3)
    b = two_tempos(120, 88, 28.5, True) if where == "new" else song(120, 12, seed=5, snare=0.3)
    s = transition(a, b, listener=ears, max_blend=24)[1]
    assert "bars, 124 to 120 BPM" in s.detail, (s.detail, s.note, ears.asked)


def test_no_steady_beat_near_the_change_either():
    s = transition(two_tempos(124, 90, 28.5, False), song(120, 12, seed=5, snare=0.3), listener=Rough(5), max_blend=24)[1]
    assert "old and the new song" in s.note


@pytest.mark.parametrize("bpm", [90, 125, 150])
@pytest.mark.parametrize("early", [0.08, 0.1])
@pytest.mark.parametrize("seed", range(3))
def test_a_soft_hit_just_before_the_beat_is_not_a_beat(bpm, early, seed):
    true, rng = 0.4 + 60 / bpm * np.arange(int(44 * bpm / 60)), np.random.default_rng(seed)
    also = true[rng.random(len(true)) < 0.5] - early
    raw = np.sort(detected(np.r_[true, also]))
    g = steadiest(raw, np.unique(np.r_[true[::4], also[::5]]), 45)
    assert g.confidence > 0.97 and abs(g.bpm / bpm - 1) < 0.003 and worst_ms(g, true) < 15
