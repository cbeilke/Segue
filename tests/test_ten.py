"""The ten styles of a0.22: what each of them does to the two songs, and the sounds they are made of."""
import numpy as np
import pytest

from sim import ambient, song
from segue import SR, mixer
from segue import effects as fx
from segue.effects import band
from test_engine import Split, desk, transition  # noqa: F401 (desk is a fixture)
from test_variety import bars, db, mix

SHARED = ("dive", "jet", "gate", "half", "breakdown", "phone", "scratch")
APART = ("reverse", "wind", "freeze")


def test_there_are_ten_and_each_can_be_switched_off():
    assert len(SHARED + APART) == 10 and set(SHARED + APART) <= set(mixer.EFFECTS)
    assert set(SHARED) <= set(mixer.SUITS) and set(APART) <= set(mixer.LEVEL)
    assert len(set(mixer.EFFECTS.values())) == len(mixer.EFFECTS) == 22
    a, b = song(120, 40, chan=0), song(124, 60, chan=1, seed=5)
    for style in SHARED:
        others = tuple(k for k in mixer.EFFECTS if k != style)
        assert transition(a, b, max_blend=40, listener=Split(), effects=others)[1].kind != style


# --- songs on one beat ---------------------------------------------------------------------------

@pytest.mark.parametrize("style", SHARED)
@pytest.mark.parametrize("enter", [0, 4, 8])
def test_the_old_song_is_gone_and_the_new_one_is_itself_afterwards(style, enter, desk):  # noqa: F811
    tl, s = mix(style, enter=enter)
    d = desk[0]
    assert s.kind == style and s.detail.startswith(mixer.EFFECTS[style]) and 0 < d.until <= d.n
    assert np.abs(s.audio).max() <= 1 and np.isfinite(s.audio).all()
    assert np.array_equal(s.audio[-2000:], tl.get(s.src_in - 2000, s.src_in))
    k = SR // 100
    assert np.abs(s.audio[:k] - tl.get(s.src_out, s.src_out + k)).max() < 0.02
    after = s.audio[d.pre + int(d.at(d.n)) + SR:]
    assert db(after[:, :1]) < db(after[:, 1:]) - 30
    level = bars(d, s.audio.sum(1, keepdims=True), 0, d.n)
    assert level.min() > level.max() - 14, level.round()            # no hole anywhere


def test_low_pass_dive_takes_the_top_off_the_old_song_first(desk):  # noqa: F811
    _, s = mix("dive")
    d, n = desk[0], desk[0].n
    hats, lows = band(s.audio, 5000, 20000), band(s.audio, 30, 100)
    top, low = bars(d, hats[:, :1], 0, n), bars(d, lows[:, :1], 0, n)
    gone = int(np.argmax(top < top[0] - 25))
    assert n // 4 < gone < n and low[gone] > low[0] - 6             # its bass is still there
    new = bars(d, hats[:, 1:], 0, n), bars(d, lows[:, 1:], 0, n)
    assert np.argmax(new[0] > -50) < np.argmax(new[1] > -50)        # the new song comes down from the top
    assert (np.minimum(low, new[1])[1:-1] < -40).all()              # never two basses


def test_flanger_keeps_the_old_beat_to_the_end(desk):  # noqa: F811
    _, s = mix("jet")
    d, n = desk[0], desk[0].n
    old = bars(d, band(s.audio, 5000, 20000)[:, :1], 0, n)
    assert (old[:n - 4] > old[0] - 6).all() and old[-1] < old[0] - 10 and (np.diff(old[-4:]) < 0).all()


def test_flanger_sound():
    x = np.random.default_rng(0).normal(0, 0.1, (4 * SR, 2)).astype(np.float32)
    y = fx.flanger(x, 2 * SR)
    assert y.shape == x.shape and abs(db(y) - db(x)) < 1

    def comb(at):  # what it does to each pitch: deep dips at even distances
        was, now = (np.abs(np.fft.rfft(v[at:at + 8192, 0] * np.hanning(8192))) for v in (x, y))
        ratio = np.convolve(now, np.ones(12) / 12, "valid")[40:2000] / np.convolve(was, np.ones(12) / 12, "valid")[40:2000]
        return 20 * np.log10(ratio.max() / ratio.min()), int(np.argmin(ratio[:400]))
    first, later = comb(SR // 4), comb(SR // 2)
    assert first[0] > 10 and later[0] > 10 and first[1] != later[1]  # and they move


def test_gate_chops_the_old_song_into_shorter_and_shorter_bursts(desk):  # noqa: F811
    _, s = mix("gate")
    d, u = desk[0], desk[0].until
    r = 2 if u > 2 else 1
    first = bars(d, s.audio[:, :1], u - r, u - r / 2, 32).reshape(-1, 4)   # eighths, in quarters
    last = bars(d, s.audio[:, :1], u - r / 2, u, 32).reshape(-1, 2)        # sixteenths, in halves
    assert (first[:, 0] - first[:, 3]).mean() > 8 and (last[:, 0] - last[:, 1]).mean() > 8, (first.round(), last.round())
    assert len(last) == 2 * len(first)                              # twice as fast in the second half
    whole = bars(d, s.audio[:, :1], u - 4, u)
    assert whole[-1] > whole[0] - 9                                 # still the old song, not a fade
    assert db(s.audio[d.pre + int(d.at(u)) + SR // 4:, :1][:SR]) < -50


def test_gate_sound():
    g = fx.gate(SR, np.arange(0, SR + 1, SR // 8), np.linspace(0.75, 0.45, 8))
    assert g.shape == (SR, 1) and g.max() == 1 and g[0, 0] == 0
    open_ = [float(g[i:i + SR // 8].mean()) for i in range(0, SR, SR // 8)]
    assert all(q < p for p, q in zip(open_, open_[1:])) and 0.7 < open_[0] < 0.78 and 0.4 < open_[-1] < 0.48
    assert np.abs(np.diff(g[:, 0])).max() < 0.01                    # no click


def test_half_time_plays_the_old_beat_at_half_speed(desk):  # noqa: F811
    _, s = mix("half")
    d, u = desk[0], desk[0].until
    lo, hi = d.pre + int(d.at(u - 2)), d.pre + int(d.at(u))
    env = lambda x: np.convolve(np.abs(x), np.ones(480) / 480, "same")[::480]
    kick = band(s.audio, 30, 100)[:, 0]
    plain = band(sum(d.a.values()), 30, 100)[:, 0]                  # the old song as it would have gone on
    was = env(plain[lo - d.pre:lo - d.pre + (hi - lo) // 2])
    now = env(kick[lo:hi])[::2][:len(was)]                          # the two bars, played back twice as fast
    assert np.corrcoef(was[:len(now)], now)[0, 1] > 0.7
    assert np.corrcoef(was[:len(now)], env(kick[lo:lo + (hi - lo) // 2])[:len(now)])[0, 1] < 0.5
    assert db(s.audio[hi + SR // 4:hi + SR, :1]) < -50


def test_breakdown_leaves_the_melodies_alone_before_the_new_beat(desk):  # noqa: F811
    _, s = mix("breakdown", enter=8)
    d, u = desk[0], desk[0].until
    hit = d.moment()
    assert hit == 8 and u in (6, 7)
    lows, hats, mids = band(s.audio, 30, 100), band(s.audio, 5000, 20000), band(s.audio, 150, 900)
    old = bars(d, lows[:, :1], 0, d.n)
    assert old[u:hit].max() < old[:u].min() - 30                    # the old bass and beat are out
    new_beat, tune = bars(d, hats[:, 1:], 0, d.n), bars(d, mids[:, 1:], 0, d.n)
    assert new_beat[u:hit].max() < new_beat[hit] - 15 and tune[u:hit].min() > tune[hit:].mean() - 8
    both = bars(d, s.audio.sum(1, keepdims=True), 0, d.n)
    assert both[u:hit].mean() < both[hit:hit + 2].mean() - 3        # quieter, so that the beat lands


def test_telephone_narrows_the_old_song(desk):  # noqa: F811
    a = song(120, 40, chan=0, snare=0.3)
    a[0][:, 0] += np.random.default_rng(2).normal(0, 0.02, len(a[0])).astype(np.float32)  # something everywhere
    b = song(124, 60, chan=1, seed=5, drums=(4, 999), snare=0.3)
    _, s = transition(a, b, budget=40, max_blend=40, effects=("phone", "ride"))
    d, u = desk[0], desk[0].until
    x = s.audio[:, :1]
    inside, lows, highs = (bars(d, band(x, lo, hi), u - 6, u) for lo, hi in ((500, 2500), (30, 150), (6000, 20000)))
    assert lows[-1] < lows[0] - 25 and highs[-1] < highs[0] - 25, (lows.round(), highs.round())
    assert inside[-1] > inside[0] - 3                               # what is left is no quieter
    assert db(x[d.pre + int(d.at(u)) + SR // 4:][:SR]) < -50


@pytest.mark.parametrize("clash", [False, True])
@pytest.mark.parametrize("enter", [0, 4])
def test_telephone_lets_a_loud_song_climb_in(clash, enter, desk, monkeypatch):  # noqa: F811
    """"Came in a bit loud, but that is kind of how it starts": there was one bar between nothing and all of it."""
    real = mixer.Desk.__init__
    monkeypatch.setattr(mixer.Desk, "__init__", lambda self, p, gb, lay, c=False: real(self, p, gb, lay, clash))
    a = song(120, 40, chan=0, snare=0.3)
    b = song(124, 60, chan=1, seed=5, drums=(enter, 999), snare=0.3)
    _, s = transition(a, b, budget=40, max_blend=40, listener=Split(), effects=("phone", "ride"))
    d = desk[0]
    assert s.kind == "phone" and d.clash == clash
    u, first = d.until, int(np.ceil(d.enters()))
    assert u - first >= 5                                           # there is time to climb
    new = bars(d, s.audio[:, 1:], 0, d.n)[first:u]
    plain = bars(d, sum(d.b[k] for k in ("other", "bass"))[:, 1:], 0, d.n)[first:u]
    under = new - plain                                             # how far below its own level it is
    assert under[0] < -9 and under[-1] > -8, under.round()
    assert (np.diff(under[:min(8, len(under))]) > -2.5).all(), under.round()
    hit = d.pre + int(d.at(u))
    assert db(s.audio[hit:hit + SR, 1:]) > db(s.audio[hit - SR:hit, 1:])  # and the beat still lands


def test_scratch_brings_the_new_beat_in_by_hand(desk):  # noqa: F811
    _, s = mix("scratch")
    d, u = desk[0], desk[0].until
    new = band(s.audio, 5000, 20000)[:, 1:]
    eighths = bars(d, new, u - 2, u, 8)
    assert eighths[:-4].max() < -80 and eighths[-4:].min() > eighths[:-4].max() + 30  # in the last two beats
    hit = d.pre + int(d.at(u))
    assert db(new[hit:hit + SR]) > eighths[-4:].max() - 3           # then the beat itself, no quieter


def test_scratch_sound():
    t = np.arange(SR // 2) / SR
    x = np.repeat(np.sin(2 * np.pi * 400 * t)[:, None], 2, 1).astype(np.float32)
    y = fx.scratch(x, [(1000, 12000), (20000, 6000), (47000, 9000)], SR)
    assert y.shape == (SR, 2) and not y[:1000].any() and not y[13000:20000].any() and not y[26000:].any()
    assert np.abs(y[1000:1010]).max() < 0.05 and np.abs(y[12990:13000]).max() < 0.05  # it starts and ends still
    quarter = y[1000 + 2500:1000 + 3500, 0]                         # fastest a quarter of the way in
    tone = np.abs(np.fft.rfft(quarter * np.hanning(1000))).argmax() * SR / 1000
    assert 1.5 * 400 < tone < 2.2 * 400
    assert np.abs(y[1000 + 5900:1000 + 6100]).max() < 0.2           # and still where it turns round


# --- songs without a shared beat -----------------------------------------------------------------

def apart(style, bpm=150, listener=Split()):
    a, b = song(120, 30, chan=0), song(bpm, 40, chan=1, seed=5)
    return transition(a, b, budget=6, effects=(style,), listener=listener)


@pytest.mark.parametrize("style", APART)
@pytest.mark.parametrize("bpm", [150, 88])
@pytest.mark.parametrize("listener", [Split(), None], ids=["parts", "whole"])
def test_without_a_shared_beat(style, bpm, listener):
    tl, s = apart(style, bpm, **(dict(listener=listener) if listener else {}))
    assert s.kind == style and s.detail.startswith(mixer.EFFECTS[style]) and s.drain <= 6 * SR
    assert np.abs(s.audio).max() <= 1 and np.isfinite(s.audio).all()
    assert np.array_equal(s.audio[-2000:], tl.get(s.src_in - 2000, s.src_in))
    k = SR // 100
    assert np.abs(s.audio[:k] - tl.get(s.src_out, s.src_out + k)).max() < 0.02
    late = s.audio[-SR:]
    assert db(late[:, :1]) < db(late[:, 1:]) - 30


def test_reverse_swell_rises_into_the_new_song():
    _, s = apart("reverse")
    k, q = s.b_at, SR // 4
    rise = [db(s.audio[i:i + q, 1:]) for i in range(k - 6 * q, k, q)]
    assert all(b > a + 2 for a, b in zip(rise, rise[1:])) and rise[-1] > rise[0] + 20
    assert db(s.audio[k - 3 * SR:k - 2 * SR, 1:]) < -90             # nothing of the new song before it
    assert rise[-1] < db(s.audio[k:k + q, 1:])                      # and the beat is the loudest of it


def test_swell_sound():
    x = song(120, 2)[0][:SR // 3]
    y = fx.swell(x, 2 * SR)
    lv = [db(y[i:i + SR // 4]) for i in range(0, 2 * SR, SR // 4)]
    assert len(y) == 2 * SR and all(b > a for a, b in zip(lv[:-1], lv[1:-1])) and -1.5 < lv[-1] < 1.5
    assert np.abs(y[-10:]).max() < 1e-3 and np.abs(y[:10]).max() < 1e-3


def test_wind_up_gets_faster_and_higher():
    _, s = apart("wind")
    _, plain = apart("echo")
    assert 0.1 * SR < plain.b_at - s.b_at < 0.6 * SR                # the last bar is over sooner
    t = np.arange(SR) / SR
    x = np.repeat(np.sin(2 * np.pi * 300 * t)[:, None], 2, 1).astype(np.float32)
    y = fx.wind(x, 1.6)
    assert len(y) == int(SR / 1.2) and np.abs(y[:200] - x[:200]).max() < 0.02
    tone = lambda v: np.abs(np.fft.rfft(v[:, 0] * np.hanning(len(v)))).argmax() * SR / len(v)
    assert abs(tone(y[:2000]) - 300) < 30 and 1.45 * 300 < tone(y[-2000:]) < 1.65 * 300


def test_freeze_holds_the_last_chord_over_the_new_song():
    _, s = apart("freeze")
    k, q = s.b_at, SR // 4
    held = [db(s.audio[i:i + q, :1]) for i in range(k, k + 20 * q, q)]
    assert max(held[:5]) - min(held[:5]) < 4                        # still: no beat in it
    assert held[-1] < held[0] - 30 and all(b < a + 1 for a, b in zip(held[5:], held[6:]))
    new = [db(s.audio[i:i + SR, 1:]) for i in range(k, k + 5 * SR, SR)]
    assert new[0] > -30 and new[-1] > new[0] + 2                    # the new song comes up under it


def test_freeze_also_works_for_music_without_a_beat():
    _, s = transition(ambient(40, chan=0), song(118, 40, chan=1), effects=("freeze",))
    assert s.kind == "freeze"
    k = s.b_at
    assert abs(db(s.audio[k:k + SR, :1]) - db(s.audio[k - 2 * SR:k - SR, :1])) < 6


def test_freeze_sound():
    x = song(120, 8)[0]
    chord = band(x, 150, 2000)[4 * SR:4 * SR + SR // 2]
    y = fx.freeze(chord, 3 * SR)
    assert y.shape == (3 * SR, 2) and abs(db(y) - db(chord[-4096:])) < 0.5
    lv = [db(y[i:i + SR // 10]) for i in range(0, 3 * SR, SR // 10)]
    assert max(lv) - min(lv) < 3                                    # held still
    spec = lambda v: np.convolve(np.abs(np.fft.rfft(v[-16384:, 0] * np.hanning(16384))), np.ones(8), "same")
    assert np.corrcoef(spec(chord), spec(y))[0, 1] > 0.9            # and the same notes
