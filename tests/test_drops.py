"""Drop to Drop: finding drops, mixing two of them, and the button that asks for it."""
from dataclasses import replace

import numpy as np
import pytest

from segue import SR, drops, effects as fx
from segue.analysis import dsp_beats
from segue.drops import find_drops, listen_for_drops, mix_drops
from segue.timeline import Timeline
from sim import Sim, ambient, edm, song
from test_engine import L, Drums


@pytest.mark.parametrize("bpm", [100, 124, 128, 150])
def test_drops_are_found_on_the_beat(bpm):
    x, drops = edm(bpm, times=2)
    found = find_drops(x, dsp_beats(x))
    assert len(found) == 2
    assert np.abs(np.array([s for s, _ in found]) - drops / SR).max() < 0.03


@pytest.mark.parametrize("x", [song(120, 60)[0], song(100, 40, ending="fade")[0], ambient(60)[0]])
def test_music_without_a_drop_has_none(x):
    assert find_drops(x, dsp_beats(x)) == []


def test_bass_that_only_gets_louder_is_no_drop():
    x, (drop,) = edm(128)
    bars = int(8 * 4 * 60 / 128 * SR)
    x[:3 * bars] += 0.45 * np.tile(fx.band(x[int(drop):int(drop) + bars], 35, 150), (3, 1))
    assert find_drops(x, dsp_beats(x)) == []


def test_drops_are_found_where_only_stretches_have_a_beat():
    a, (da,) = edm(140, intro=8)
    b, (db,) = edm(97, intro=8, seed=3)
    x = np.concatenate([a, ambient(20)[0], b])

    class Moody(Drums):               # hears no steady beat in the whole, as with some dubstep
        def beats(self, x):
            g = super().beats(x)
            if g and len(x) > 60 * SR:
                g.confidence = 0.3
            return g
    found, beat = listen_for_drops(x, Moody())
    true = np.array([da, len(a) + len(ambient(20)[0]) + db]) / SR
    assert len(found) == 2 and np.abs(np.array([t for t, _ in found]) - true).max() < 0.05
    assert 0.4 < beat < 0.65


def pair(bpm_a, bpm_b, root=45):
    a, da = edm(bpm_a, chan=0)
    b, db = edm(bpm_b, root=root, seed=4, chan=1)
    tl, a_end = Timeline(300), int(da[0] + 9 * SR)
    tl.append(a[:a_end])
    tl.append(b[:int(db[0] + 12 * SR)])
    return tl, (0, int(da[0]), a_end, a_end, a_end + int(db[0]))


@pytest.mark.parametrize("bpm_a,bpm_b,root", [(128, 126, 45), (124, 132, 48), (150, 75, 45)])
def test_new_drop_lands_where_the_old_one_was_due(bpm_a, bpm_b, root):
    tl, at = pair(bpm_a, bpm_b, root)
    s = mix_drops(tl, Drums(), *at, 10 * SR)
    assert s.detail.startswith("Drop to Drop")
    n = s.b_at
    low = fx.band(s.audio, 35, 150)

    def bass(channel, lo, hi):
        return 10 * np.log10((low[lo:hi, channel] ** 2).mean() + 1e-12)
    assert bass(1, n, n + SR) > bass(1, n - SR, n) + 20       # the new drop arrives here
    assert bass(0, n, n + SR) < bass(1, n, n + SR) - 25       # and has the bass to itself
    assert np.abs(s.audio).max() <= 1
    # what is heard before and after the mix is the recording itself
    assert np.abs(s.audio[:50] - tl.get(s.src_out, s.src_out + 50)).max() < 0.05
    assert np.array_equal(s.audio[-2000:], tl.get(s.src_in - 2000, s.src_in))
    # A's build-up is not repeated: it takes as long as it did, give or take the change of tempo
    assert abs(n - (at[1] - s.src_out)) < 0.12 * n


@pytest.mark.parametrize("listener", [Drums(), L], ids=["parts", "whole"])
def test_clashing_chords_are_refused_when_it_has_to_fit(listener):
    tl, at = pair(128, 126, 51)
    assert mix_drops(tl, listener, *at, 10 * SR, sure=True) == "the chords do not fit"
    assert not isinstance(mix_drops(tl, listener, *at, 10 * SR), str)
    tl, at = pair(128, 126)
    assert not isinstance(mix_drops(tl, listener, *at, 10 * SR, sure=True), str)


def test_drops_far_apart_in_tempo_are_refused():
    tl, at = pair(128, 150)
    assert mix_drops(tl, Drums(), *at, 10 * SR) == "tempos too far apart"


def hunt(a, b, lead=90, press=2, more=lambda s: None, edm=False):
    """Presses the button while A plays, or uses EDM mode. The player goes to B when it is asked to."""
    s, asked = Sim(Drums(), [(a, None)], lead=lead, max_blend=40, edm=edm), []

    def jump():
        asked.append(s.t)
        s.src = np.concatenate([s.src[:s.t], np.zeros((SR // 2, 2), np.float32), b])
        s.e.track("B", "Artist", "Album B", skipped=True)
    s.e.on_need_next = jump
    while s.e.state != "playing":
        s.step()
    s.run(press)
    if not edm:
        s.e.drop()
    more(s)
    while s.t < len(s.src) and not (s.e.status().now and s.e.status().now.title == "B"):
        s.step()
    return s, asked


def test_button_mixes_drop_into_drop():
    s, asked = hunt(edm(128, times=3)[0], edm(126, seed=5)[0])
    assert s.e.tracks[-1].how.startswith("Drop to Drop") and len(asked) == 1
    assert s.e.hunt is None and not s.e.skip and s.e.lead > 21 * SR


def test_next_song_without_a_drop_gets_an_ordinary_mix():
    s, asked = hunt(edm(128, times=3)[0], song(120, 60)[0])
    assert len(asked) == 1 and s.e.hunt is None
    assert "BPM" in s.e.tracks[-1].how and "Drop" not in s.e.tracks[-1].how
    assert "no drop in time" in s.e.last_note


def test_band_coming_in_after_a_short_intro_is_not_used():
    s, _ = hunt(edm(128, times=3)[0], edm(126, intro=4, build=2, seed=5)[0])
    assert "Drop" not in s.e.tracks[-1].how


def test_button_says_when_the_head_start_is_too_small():
    s = Sim(Drums(), [(edm(128, times=2)[0], None)], lead=45)
    while s.e.state != "playing":
        s.step()
    s.e.drop()
    assert s.e.hunt is None and "head start" in s.e.last_note


def test_edm_mode_mixes_drops_after_one_was_heard():
    a, drops = edm(128, times=3)
    s, asked = hunt(a, edm(126, seed=5)[0], edm=True)
    assert s.e.tracks[-1].how.startswith("Drop to Drop") and s.e.tracks[-1].dropped
    assert drops[1] < asked[0] < drops[2]                     # not at the first drop of the song


def test_edm_mode_leaves_other_songs_alone():
    songs = [song(120, 110, seed=1), song(124, 70, seed=2)]
    s = Sim(Drums(), songs, lead=90, max_blend=40, edm=True)
    s.e.on_need_next = lambda: pytest.fail("a song without a drop was cut short")
    while s.t < len(s.src) and not (s.e.status().now and s.e.status().now.title == "Song 1"):
        s.step()
    assert "BPM" in s.e.status().now.how and s.e.last_note == ""


def test_edm_mode_with_the_next_song_already_captured():
    songs = [(edm(128, times=2)[0], None), (edm(126, seed=5)[0], None)]
    s = Sim(Drums(), songs, lead=230, max_blend=40, edm=True)
    s.e.on_need_next = lambda: pytest.fail("the next song had started already")
    mixes, ears = [], s.e.listener.stems
    s.e.listener.stems = lambda x: mixes.append(len(x)) or ears(x)
    while s.e.state != "playing" or not (s.e.status().now and s.e.status().now.title == "Song 1"):
        s.step()
    assert s.e.tracks[1].how.startswith("Drop to Drop")
    assert len(mixes) <= 4                                    # planned once, not over and over


def test_a_drop_that_comes_too_late_does_not_use_up_the_head_start():
    s, _ = hunt(edm(128, times=3)[0], edm(126, intro=26, seed=5)[0])  # its drop comes at 65 s
    assert "Drop" not in s.e.tracks[-1].how and s.e.lead > 40 * SR


def test_edm_mode_waits_for_enough_head_start():
    s = Sim(Drums(), [(edm(128, times=2)[0], None)], lead=60, edm=True)
    while s.e.state != "playing":
        s.step()
    s.run(5)
    assert s.e.hunt is None


def test_edm_mode_can_be_switched_off_while_it_looks():
    s = Sim(Drums(), [(edm(128, times=2)[0], None)], lead=90, edm=True)
    while not s.e.hunt:
        s.step()
    s.e.edm = False
    s.run(5)
    assert s.e.hunt is None and s.e.last_note == ""


def test_second_press_cancels():
    s = Sim(Drums(), [(edm(128, times=2)[0], None)], lead=90)
    s.e.drop()
    assert s.e.hunt is None                                   # nothing plays yet
    while s.e.state != "playing":
        s.step()
    s.e.drop()
    assert s.e.hunt
    s.e.drop()
    assert s.e.hunt is None


def test_mix_to_next_during_the_hunt_skips_one_song_only():
    def press(s):
        while not s.e.hunt.asked:
            s.step()
        s.e.next()
    s, asked = hunt(edm(128, times=3)[0], edm(126, seed=5)[0], more=press)
    assert len(asked) == 1 and s.e.status().now.title == "B"


class Misled(Drums):
    """Hears 192 BPM in every stretch that a build-up is part of, as happened in "Tsunami"."""

    def beats(self, x):
        g = dsp_beats(x)
        if len(x) in (16 * SR, 10 * SR):
            return g
        return replace(g, times=np.arange(g.times[0], g.times[-1], g.period / 1.5), confidence=0.95)


def test_a_build_up_in_triplets_does_not_set_the_tempo():
    x, at = edm(128)
    tl = Timeline(200)
    tl.append(x)
    lo, g = drops._beats_near(tl, Misled(), 0, int(at[0]), tl.head)
    assert abs(g.bpm - 128) < 0.3
    k = g.index((at[0] - lo) / SR)
    assert abs(k - round(k)) * g.period < 0.02


def test_a_drop_that_was_hardly_heard_is_counted_from_its_first_beat():
    """Seen live: the player moved on right after the drop was found, and its beat was not clear yet."""
    class Late(Drums):
        def beats(self, x):
            return dsp_beats(x) if len(x) > 45 * SR else None
    x, at = edm(128)
    tl = Timeline(200)
    tl.append(x[:int(at[0]) + 5 * SR])
    lo, g = drops._beats_near(tl, Late(), 0, int(at[0]), tl.head)
    assert g.confidence > 0.9 and abs(g.bpm - 128) < 0.3
    k = g.index((at[0] - lo) / SR)
    assert abs(k - round(k)) * g.period < 0.005


def test_the_player_moves_on_after_enough_of_the_drop():
    x, at = edm(128, times=2)
    s = Sim(Drums(), [(x, None)], lead=110, edm=True)
    asked = []
    s.e.on_need_next = lambda: asked.append(s.e.tl.head)
    while not asked and s.t < len(s.src) - SR:
        s.step()
    assert asked and 12.8 * SR < asked[0] - at[1] < 16 * SR


@pytest.mark.parametrize("pause", [True, False])
def test_next_song_that_begins_by_itself_can_still_be_mixed_at_a_drop(pause):
    """Seen live: "Tremor" began while the last drop of "Cannonball" was 62 s away. That was taken for
    too near, although nothing had to be hurried, and Segue was paused as well."""
    a, at = edm(128, times=2)
    b = edm(126, intro=16 if pause else 8, seed=5)[0]
    s = Sim(Drums(), [(a, None), (b, None)], lead=90, max_blend=40)
    while s.e.p < at[1] - 62 * SR:
        s.step()
    s.e.edm = True
    if pause:
        s.e.target = 180 * SR
        s.e.hold()
        while s.e.lead < 140 * SR:
            s.step()
        assert s.e.paused
        s.e.resume()
    while s.t < len(s.src) and not (s.e.tracks[-1].title == "Song 1" and s.e.tracks[-1].state == "done"):
        s.step()
    assert s.e.tracks[-1].how.startswith("Drop to Drop"), (s.e.tracks[-1].how, s.e.last_note)
