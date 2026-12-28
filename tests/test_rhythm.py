"""Live EDM mode mixes two drops only when their rhythms go together."""
import logging
import time

import pytest
from sim import Sim, edm
from test_drops import hunt
from test_engine import Drums

from segue import SR
from segue.engine import LOW


def heard(a_half, b_half, lead=230, times=2, edm_mode=True, more=lambda s: None, **kw):
    """(run, where each song has its drops) from a track with four drops into one with `times`. Those in a_half and
    b_half are in half time."""
    a, a_drops = edm(128, times=4, half=a_half)
    b, b_drops = edm(128, times=times, seed=5, half=b_half, **kw)
    s, asked = hunt(a, b, lead=lead, edm=edm_mode, more=more)
    assert len(asked) == 1 and s.e.hunt is None
    return s, a_drops, b_drops


@pytest.fixture(autouse=True)
def watch(monkeypatch):
    """Keeps where the drops lie that are mixed."""
    from segue import engine
    real = engine.mix_drops

    def spy(tl, listener, a_start, a_drop, a_end, b_start, b_drop, *rest):
        out = real(tl, listener, a_start, a_drop, a_end, b_start, b_drop, *rest)
        mixes.append((a_drop, b_drop - b_start))
        return out
    mixes = []
    monkeypatch.setattr(engine, "mix_drops", spy)
    return mixes


def near(at, drop):
    return abs(at - drop) < 0.3 * SR


@pytest.mark.parametrize("half", [(), (0, 1, 2, 3)], ids=["house", "half time"])
def test_drops_of_one_rhythm_are_mixed_at_the_first_one_of_the_new_song(half, watch, caplog):
    caplog.set_level(logging.INFO)
    s, a, b = heard(half, half)
    assert s.e.tracks[-1].kind == "drop" and len(watch) == 1
    assert near(watch[0][0], a[2]) and near(watch[0][1], b[0])
    line = next(r.getMessage() for r in caplog.records if "Drop to drop" in r.getMessage())
    assert "kicks" in line and "?" not in line


def test_another_drop_of_the_new_song_is_waited_for(watch):
    s, a, b = heard((), (0,))
    assert s.e.tracks[-1].kind == "drop" and len(watch) == 1
    assert near(watch[0][0], a[2]) and near(watch[0][1], b[1])
    assert s.e.lead > 40 * SR                                  # enough for the next change


def test_an_earlier_drop_of_the_old_song_takes_the_place_of_the_last_one(watch):
    s, a, b = heard((2,), ())
    assert s.e.tracks[-1].kind == "drop" and len(watch) == 1
    assert near(watch[0][0], a[1]) and near(watch[0][1], b[0])
    assert s.e.lead > 40 * SR


def test_songs_without_a_pair_that_matches_get_an_ordinary_mix(watch, caplog):
    caplog.set_level(logging.INFO)
    s, _, _ = heard((), (0, 1))
    t = s.e.tracks[-1]
    assert not watch and t.kind and t.kind != "drop" and "BPM" in t.how
    assert "different rhythms" in s.e.last_note and s.e.lead > LOW * SR
    assert any("different rhythms (kicks " in r.getMessage() for r in caplog.records)


def test_no_waiting_where_the_head_start_would_run_out(watch):
    """With 90 s of head start the second drop of the new song is out of reach."""
    s, _, _ = heard((), (0,), lead=90)
    assert s.e.tracks[-1].kind and all(near(b, 45 * SR) for _, b in watch)


def test_a_drop_near_the_end_of_the_new_song_is_not_waited_for(watch):
    def tell(s):                                               # what the player's clock says
        while not s.e.hunt or not s.e.hunt.asked:
            s.step()
        while s.e.tracks[-1].title != "B" or not s.e.tracks[-1].start:
            s.step()
        s.e.tracks[-1].end = s.e.tracks[-1].start + 150 * SR   # the second drop comes at 120 s
    s, _, _ = heard((), (0,), more=tell)
    assert not watch and s.e.tracks[-1].kind not in ("", "drop")


def test_the_button_mixes_any_two(watch):
    s, a, b = heard((), (0, 1), edm_mode=False)
    # the first one. The simple beat detector of the tests is a beat off in half time after a few seconds of it
    assert s.e.tracks[-1].kind == "drop" and abs(watch[0][1] - b[0]) < SR


@pytest.mark.parametrize("seconds", [0, 1.7, 3])
def test_a_slow_pc_does_not_wait_past_the_last_moment(seconds, watch, monkeypatch):
    """The more time a search takes, the longer the pause before the next one. While the rhythm of the new drop was
    waited for, the moment for the mix went by."""
    from segue import engine
    real = engine.listen_for_drops

    def slow(x, listener):
        began, found = time.monotonic(), real(x, listener)
        time.sleep(max(0, seconds - time.monotonic() + began))
        return found
    monkeypatch.setattr(engine, "listen_for_drops", slow)
    a, at = edm(128, times=2)
    b, new = edm(126, intro=8, seed=5)
    s = Sim(Drums(), [(a, None), (b, None)], lead=90, max_blend=40)
    while s.e.p < at[1] - 62 * SR:
        s.step()
    s.e.edm = True
    while s.t < len(s.src) and s.e.tracks[-1].state != "done" or s.e.tracks[-1].title != "Song 1":
        s.step()
    # with only a few seconds of the drop heard, the simple beat detector of the tests can be some beats off
    assert s.e.tracks[-1].kind == "drop" and abs(watch[0][1] - new[0]) < 2 * SR, (s.e.tracks[-1].how, s.e.last_note)
