"""Dynamic Length: the two songs decide how long a mix is. Asked for by a listener in place of a length by chance."""
import json

import numpy as np
import pytest

from sim import Sim, song
from test_engine import Split, desk, transition  # noqa: F401
from segue import SR, engine, mixer, settings
from segue.analysis import Listener

C, A_MINOR, F_SHARP = (np.isin(np.arange(12), k).astype(float) for k in ((0, 4, 7), (9, 0, 4), (6, 10, 1)))


class Bars(mixer._Bars):
    """A song of `n` bars: for each part the bars in which it plays, and the notes."""

    def __init__(self, n=36, notes=C, like=0.35, **parts):
        def level(where):
            x = np.full(n, -80.0)
            for first, last in where:
                x[first:last] = -20
            return x
        self.n, self.m, self.chord, self.like = n, 4, notes, like
        self.level = {k: level(parts.get(k, ())) for k in ("drums", "bass", "vocals", "other")}
        self.level["mix"] = 10 * np.log10(sum(10 ** (x / 10) for x in self.level.values()))

    def notes(self, first, last):
        return self.chord

    def likeness(self, other):
        return self.like


ALL = ((0, 99),)
OLD = dict(n=12, drums=ALL, bass=ALL, other=ALL)


def rank(a, b, most=24, bar=2.0):
    found = mixer._rank(a, b, most, bar)
    assert all(goal <= n <= most and n * bar >= mixer.ENOUGH for n, goal in found)
    assert len({n for n, _ in found}) == len(found)             # each length once
    return found


@pytest.mark.parametrize("at", [4, 8, 12, 16])
@pytest.mark.parametrize("notes", [C, F_SHARP], ids=["fits", "clashes"])
def test_a_mix_lasts_until_the_new_beat_is_there(at, notes):
    n, goal = rank(Bars(**OLD), Bars(notes=notes, drums=((at, 99),), bass=((at, 99),), other=ALL))[0]
    assert goal == at and at + 2 <= n <= at + 8


def test_songs_that_go_together_are_mixed_for_longer():
    def bars(notes, **more):
        return rank(Bars(**OLD), Bars(notes=notes, drums=ALL, bass=ALL, other=ALL, **more))[0][0]
    assert bars(C) >= 16 > 8 >= bars(F_SHARP)
    assert bars(F_SHARP) * 2.0 >= mixer.ENOUGH                  # but it is still a mix


def test_two_voices_make_it_shorter():
    old, new = dict(OLD, vocals=ALL), dict(drums=ALL, bass=ALL, other=ALL, notes=A_MINOR)
    assert rank(Bars(**old), Bars(vocals=ALL, **new))[0][0] <= 8 < 16 <= rank(Bars(**old), Bars(**new))[0][0]


def test_all_of_a_song_coming_in_counts_more_than_its_voice():
    b = Bars(drums=((16, 99),), bass=((16, 99),), vocals=((8, 99),), other=ALL)
    assert rank(Bars(**OLD), b)[0][1] == 16
    assert rank(Bars(**OLD), b, most=14)[0][1] == 8             # what cannot be reached does not count


def test_a_soft_beat_counts_for_less():
    b = Bars(drums=((8, 99),), other=ALL)
    loud = b.comes()[8]
    b.level["drums"] -= 16
    assert 0.3 < b.comes()[8] < 0.7 * loud
    b.level["drums"] -= 12
    assert b.comes()[8] < 0.3                                   # nobody would notice, so it is no place to end a mix


def test_one_entry_is_one_event():
    """Drums, bass and voice that come in a bar apart must not make three places of one."""
    b = Bars(drums=((8, 99),), bass=((9, 99),), vocals=((7, 99),), other=ALL)
    assert np.flatnonzero(b.comes()).tolist() == [8]


@pytest.mark.parametrize("listener", [Split(), Listener(use_ai=False)], ids=["split", "whole"])
@pytest.mark.parametrize("starts", [6, 10])
def test_real_overlaps_reach_the_new_beat(listener, starts, desk):  # noqa: F811
    a, b = song(120, 40), song(124, 40, seed=5, drums=(starts, 999), snare=0.4)
    tl, s = transition(a, b, budget=60, listener=listener, max_blend=40, dynamic=True)
    d = desk[0]
    assert d.lay.goal == starts and d.n >= starts + 2, s.detail
    assert np.array_equal(s.audio[-2000:], tl.get(s.src_in - 2000, s.src_in))
    assert np.abs(s.audio).max() <= 1 and np.isfinite(s.audio).all()
    assert "length by the songs" in s.note


def test_the_old_beat_leaves_where_the_new_one_comes_in(desk):  # noqa: F811
    a, b = song(120, 40), song(124, 40, seed=5, drums=(12, 999), snare=0.4)
    for style in ("riser", "gate", "scratch"):
        _, s = transition(a, b, budget=60, listener=Split(), max_blend=40, dynamic=True, effects=(style,))
        assert s.kind == style and desk[0].until == desk[0].lay.goal == 12
        assert "takes over at bar 12" in s.note


@pytest.mark.parametrize("most", [8, 12, 24, 40])
def test_the_slider_is_the_limit(most, desk):  # noqa: F811
    for starts in (0, 8, 14):
        a, b = song(120, 40), song(124, 40, seed=5, drums=(starts, 999))
        transition(a, b, budget=60, listener=Split(), max_blend=most, dynamic=True)
        assert desk[0].n * 4 * 60 / 124 <= 1.05 * most


def test_nothing_changes_while_it_is_off(desk, monkeypatch):  # noqa: F811
    monkeypatch.setattr(mixer, "_fitting", None)                # is not even asked
    a, b = song(120, 40), song(124, 40, seed=5, drums=(6, 999))
    _, s = transition(a, b, budget=60, listener=Split(), max_blend=40)
    assert desk[0].n == 16 or desk[0].n == 24, s.detail         # the longest that fits
    assert not desk[0].lay.goal and "length" not in s.note


def test_a_short_head_start_still_gets_a_mix():
    a, b = song(120, 40), song(124, 40, seed=5, drums=(8, 999))
    for budget in (0, 2, 6):
        for gap in (0, 12 * SR):
            _, s = transition(a, b, budget=budget, played=20, listener=Split(), max_blend=24, dynamic=True, floor_gap=gap)
            assert s.kind in mixer.SUITS and s.drain <= (budget + 1.5) * SR, s.detail


def test_the_new_beat_covers_an_ending_without_drums():
    """Where the new beat comes in first, it does so a little before the old one stops."""
    class P:
        a_lo = 0
    for thin in (0, 2, 6):
        x, _ = song(120, 30, drums=(0, 30 - thin), snare=0.4)
        p, L = P(), Split()
        p.ga, p.solid, p.a_stems = L.beats(x), len(x) / SR - 0.5, (0, L.stems(x))
        assert mixer._beatless(p) == thin


def test_the_engine_passes_it_on_and_keeps_the_longest(monkeypatch, caplog):
    asked, real = [], engine.make_transition

    def spy(*a, **kw):
        asked.append((kw["dynamic"], kw["max_blend"]))
        return real(*a, **kw)
    monkeypatch.setattr(engine, "make_transition", spy)
    caplog.set_level("INFO", "segue")
    sim = Sim(Split(), [song(120, 40), song(122, 40, seed=2, drums=(8, 999))], lead=90, max_blend=30, dynamic=True)
    sim.run()
    assert asked == [(True, 30)] and "length by the songs" in caplog.text
    sim.e.adjust(90, 30, False, sim.e.effects, True)
    assert not sim.e.dynamic


def test_settings_from_when_it_was_left_to_chance(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "HOME", tmp_path)
    for old, dynamic, longest in ((dict(random_length=True, max_blend=12), True, 40),  # chance went up to 40 s
                                  (dict(random_length=False, max_blend=12), False, 12), (dict(max_blend=12), False, 12)):
        (tmp_path / "settings.json").write_text(json.dumps(dict(old, lead=120)), "utf-8")
        s = settings.Settings.load()
        assert (s.dynamic_length, s.max_blend, s.lead) == (dynamic, longest, 120)
    s.dynamic_length, s.max_blend = True, 20
    s.save()
    assert "random" not in (tmp_path / "settings.json").read_text("utf-8")
    assert settings.Settings.load() == s                        # and is not changed once more
