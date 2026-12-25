"""The new song's beat first, then the new song: the overlap that needs no head start."""
import numpy as np
import pytest
from scipy.signal import correlate

from sim import Sim, attacks, song
from segue import SR, mixer
from segue.analysis import Beats
from test_engine import Drums, Split, desk, transition  # noqa: F401 (desk is a fixture)

BED = mixer._bed


def first_beat(a_bpm=120, b_bpm=124, a_drums=(0, 24), b_drums=(4, 999), budget=0, played=30, gap=0.0, **kw):
    a = song(a_bpm, 28, chan=0, drums=a_drums, snare=0.3)
    b = song(b_bpm, 40, chan=1, seed=5, drums=b_drums, snare=0.3)
    return (a, b) + transition(a, b, gap=gap, budget=budget, played=played, listener=Split(),
                               **dict(dict(max_blend=40, effects=("parts", "ride")), **kw))


@pytest.fixture(autouse=True)
def no_bed(monkeypatch):
    """The old song has no beat that could play on."""
    monkeypatch.setattr(mixer, "_bed", lambda p: None)


@pytest.mark.parametrize("a_bpm,b_bpm", [(120, 124), (124, 118), (100, 118), (87, 174), (120, 88)])
@pytest.mark.parametrize("style", ["parts", "filter"])
def test_the_new_beat_comes_first_and_costs_nothing(a_bpm, b_bpm, style, desk):
    (_, _), (b, beats), tl, s = first_beat(a_bpm, b_bpm, effects=(style, "ride"))
    assert s and "new beat first" in s.detail and s.kind == style, s and s.detail
    d = desk[0]
    assert s.drain <= 0.05 * SR
    # both beats at once: the old song's drums and the loop of the new one
    near = d.at(np.arange(d.m // 2, d.m * d.lay.own // 2 - 1, 0.5) / d.m)
    off = attacks(d.seed[:, 1], near) - attacks(d.a["drums"][:, 0], near)
    assert abs(np.median(off)) < 10 and np.abs(off).max() < 25, off.round(1)
    # the new song itself starts on the bar line, at its own tempo, and is heard once
    at = int(d.at(d.lay.enter))
    assert np.abs(d.b["other"][:at - SR // 2]).max() < 1e-3
    heard, true = d.b["other"][at + SR:at + 2 * SR, 1], Split().stems(b[:30 * SR])["other"][:, 1]
    power = np.concatenate([[0], np.cumsum(true[:6 * SR].astype(float) ** 2)])
    size = np.sqrt((power[SR:] - power[:-SR]) * (heard.astype(float) ** 2).sum())
    fit = correlate(true[:6 * SR], heard, "valid") / size
    lag = int(np.argmax(fit))
    assert fit[lag] > 0.99  # unaltered, from one of the first beats on
    # its chords come in over 20 ms and nothing sharper marks its first bars
    assert np.abs(beats[:5] - (lag - SR)).min() < 0.025 * SR
    # and both ends are the untouched recordings
    assert np.abs(s.audio[-2000:] - tl.get(s.src_in - 2000, s.src_in)).max() < 1e-6
    n = SR // 100
    assert np.abs(s.audio[:n] - tl.get(s.src_out, s.src_out + n)).max() < 0.02
    assert np.abs(s.audio).max() <= 1 and np.isfinite(s.audio).all()


def test_the_beat_alone_wins_head_start_back(desk):
    *_, s = first_beat(floor_gap=20 * SR)
    assert "new beat first" in s.detail and s.drain < -3 * SR
    *_, s = first_beat(floor_gap=20 * SR, gap=2.5)  # a silence between the songs is paid for by it
    assert "new beat first" in s.detail and s.drain < -SR // 2


def test_a_new_song_without_drums_in_reach_is_mixed_in_another_way(desk):
    *_, s = first_beat(b_drums=(39, 40))
    assert not s or "new beat first" not in s.detail


def test_moving_on_brings_in_the_new_beat_where_the_listener_is(desk):
    *_, tl, s = first_beat(leaving=True, played=50, b_bpm=88, budget=0)
    assert "new beat first" in s.detail
    assert s.src_out < tl.head - 40 * SR - 45 * SR + 5 * SR


@pytest.mark.parametrize("a_bpm,b_bpm,meet", [(150, 105, 105), (105, 150, 75), (120, 88, 88), (88, 120, None),
                                              (100, 200, 100), (90, 128, 64)])
def test_a_beat_slows_down_rather_than_rush(a_bpm, b_bpm, meet):
    grid = lambda bpm: Beats(np.arange(0, 40, 60 / bpm), 0, 1.0)
    p = mixer.Pair(None, Split(), 0, 0, 0, 0, ga=grid(a_bpm), gb=grid(b_bpm))
    g, ratio = mixer._match(p)
    assert (g and round(g.bpm)) == meet and (g is None or ratio < 1.45)


def test_the_beat_is_never_louder_than_the_songs(desk):
    *_, s = first_beat()
    d = desk[0]
    level = lambda x: 10 * np.log10((x ** 2).mean() + 1e-12)
    end = int(d.at(d.lay.own))
    assert level(s.audio[:end]) < level(sum(d.a.values())[:end]) + 3


@pytest.mark.parametrize("edm, start, least", [(False, 58, 66), (True, 50, 70)])
def test_head_start_comes_back_song_by_song(edm, start, least, monkeypatch):
    """Without a repeat that is heard as one: only the old song's beat plays on by itself."""
    monkeypatch.setattr(mixer, "_bed", BED)
    s = Sim(Drums(), [song(b, 44, seed=i) for i, b in enumerate((124, 120, 128, 122, 126))],
            lead=start, max_blend=40, edm=edm, gap=0.5)
    while s.e.state != "playing":
        s.step()
    s.e.target = 90 * SR
    how = {}
    while s.t < len(s.src):
        s.step()
        how.update((t.title, t.how) for t in s.e.tracks if t.how)
    assert len(how) >= 4 and all("old beat plays on" in h for h in how.values()), how
    assert s.e.lead > least * SR, (s.e.lead / SR, how)
