"""Finds drops, where the bass and drums return after a build-up, and mixes one song's drop in at the
moment the other song's drop was due."""
from dataclasses import replace

import numpy as np

from . import SR
from . import effects as fx
from .analysis import harmony, level_db
from .mixer import CLASH, MIN_CONFIDENCE, PAD, Splice, _shift

BEFORE, SURE = 16, 8     # beats that are compared: before a drop, and of the drop itself
RISE = 9                 # decibels by which the bass has to rise; 7 to 11 is a rock band coming in
EARLIEST = 32            # beats of a song before its first drop; sooner, it is the end of the intro
MAX_TEMPO = 1.16         # tempo difference that a build-up can absorb
BUILD, LAYER = (32, 16, 8), 16  # beats before and after the drop in which both songs play
TOGETHER = 0.35          # harmony() above which both drops may sound at once
SURE_FIT = 0.5           # and that of the mixed passage where the mix is only wanted if it clearly fits


def _db(e):
    return 10 * np.log10(np.maximum(e, 1e-9))


def find_drops(x, grid):
    """[(second, decibels)] of the drops in x: how far the bass rises there."""
    if grid is None or grid.confidence < MIN_CONFIDENCE:
        return []
    k = np.arange(int(np.ceil(grid.index(0.0))), int(np.floor(grid.index(len(x) / SR))) + 1)
    edges = np.clip((grid.at(k) * SR).astype(int), 0, len(x))
    if len(k) < BEFORE + SURE + 1:
        return []
    low = fx.band(x, 35, 150)

    def per_beat(y):
        total = np.concatenate([[0], np.cumsum((y.astype(float) ** 2).mean(1))])
        return np.diff(total[edges]) / np.maximum(1, np.diff(edges))
    bass, full = per_beat(low), per_beat(x)
    bars = np.convolve(bass, np.ones(4) / 4, "valid")
    top = _db(np.percentile(bars, 90))
    n, found = len(bass), []
    for i in range(BEFORE, n - SURE + 1):
        after = _db(bass[i:i + SURE].reshape(-1, 4).mean(1).min())
        before = _db(bass[i - 8:i].mean())
        loud = _db(full[i - BEFORE:i].mean()) - _db(full[i:i + SURE].mean())
        if after - before >= RISE and after >= top - 4 and loud > -14 and _db(bass[i]) > top - 7:
            found.append((i, after - before))
    drops = []
    for i, gain in found:  # the strongest of those that belong together
        if drops and i - drops[-1][0] < BEFORE:
            if gain > drops[-1][1]:
                drops[-1] = i, gain
        else:
            drops.append((i, gain))
    return [(_attack(low, edges[i], grid.period), float(gain)) for i, gain in drops]


def listen_for_drops(x, listener):
    """find_drops, for songs too whose beat is only clear in shorter stretches, such as dubstep.
    Returns (drops, seconds per beat)."""
    grid = listener.beats(x)
    if grid is not None and grid.confidence >= MIN_CONFIDENCE:
        return find_drops(x, grid), grid.period
    found, periods = [], []
    for at in range(0, max(1, len(x) - 8 * SR), 12 * SR):
        part = x[at:at + 28 * SR]
        grid = listener.beats(part)
        for t, gain in find_drops(part, grid):
            if all(abs(t + at / SR - d) > 4 for d, _ in found):
                found.append((t + at / SR, gain))
                periods.append(grid.period)
    return sorted(found), min(periods, default=0.5)


def strength(tl, drop, end):
    """(bass, everything) in decibels of the first seconds of a drop, as far as they are stored."""
    x = tl.get(drop, min(end, drop + int(7.5 * SR)))
    if len(x) < SR:
        return None
    return tuple(float(_db((y.astype(float) ** 2).mean())) for y in (fx.band(x, 35, 150), x))


def weaker(new, old):
    """Whether a drop is a let-down after another one. It is then most likely none: as long as only the
    quiet opening of a song has been heard, the bass that joins the verse looks like a drop. Measured on
    ten songs: real ones are within 4.3 dB of each other in the bass and 3.6 dB overall, and such a verse
    was 8.5 and 6.3 dB below."""
    return new is not None and old is not None and (old[0] - new[0] > 6 or old[1] - new[1] > 5)


def kicks(tl, drop, end, period):
    """How much the bass drum of a drop repeats from one beat to the next: 0.5 to 0.8 with a kick on every
    beat, as in house, and mostly below 0.2 where the beat is broken or in half time, as in dubstep or trap.
    Measured on 101 drops. None when too little of the drop is stored."""
    while 60 / period < 88:
        period /= 2
    while 60 / period > 176:
        period *= 2
    x, hop = tl.get(drop, min(end, drop + int(32 * period * SR))), SR // 100
    if len(x) < 20 * period * SR:
        return None
    e = np.sqrt((fx.band(x, 35, 120).astype(float) ** 2).mean(1))
    e = e[:len(e) // hop * hop].reshape(-1, hop).mean(1)
    if e.max() < 1e-4:
        return None
    hits = np.maximum(0, np.diff(np.log(e / e.max() + 0.05), prepend=np.log(e[0] / e.max() + 0.05)))
    hits = np.convolve(hits, np.hanning(7), "same")
    hits -= hits.mean()
    best = -1.0
    for lag in period * 100 + np.arange(-2, 2.1, 0.5):  # the tempo is not known to the last digit
        i = np.arange(len(hits) - int(np.ceil(lag)) - 1)
        a, b = hits[i], np.interp(i + lag, np.arange(len(hits)), hits)
        best = max(best, float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12)))
    return best


def rhythm(tl, listener, start, drop, end):
    """kicks() of a drop of a song that plays from `start` to `end`. None while too little of it is stored."""
    _, grid = _beats_near(tl, listener, max(start, tl.tail), drop, end)
    return None if grid is None or grid.confidence < MIN_CONFIDENCE else kicks(tl, drop, end, grid.period)


def _attack(low, at, period):
    """Second at which the first bass note of a drop starts, near a beat."""
    a, b = max(0, int(at - 0.3 * period * SR)), int(at + 0.4 * period * SR)
    w = int(0.004 * SR)
    e = np.sqrt(np.convolve((low[a:b] ** 2).mean(1), np.ones(w) / w, "same"))
    if not len(e) or e.max() < 1e-4:
        return at / SR
    return (a + int(np.argmax(e > 0.3 * e.max()))) / SR


def _beats_near(tl, listener, start, drop, end):
    """(first sample, beats) of a stretch around a drop.

    Build-ups mislead the beat finder: the drums thin out or stop, and triplets make 128 BPM look like
    192. The seconds after the drop are the clearest of the whole song, so they decide the tempo. Where
    too few of them were captured, the song is counted from the drop, at the tempo it has before."""
    def beats(before, after):
        lo, hi = int(max(start, drop - before * SR)), int(min(end, drop + after * SR))
        return lo, listener.beats(tl.get(lo, hi)) if hi - lo > 6 * SR else None

    def same(a, b):  # the same tempo; the beat of dubstep seems to halve and double
        r = np.log2(a.period / b.period)
        return abs(r - round(r)) < 0.03
    clear = [(lo, g) for lo, g in (beats(0, 16), beats(0, 10)) if g is not None and g.confidence > 0.9]
    best = drop, None
    for before in (16, 30):
        lo, grid = beats(before, 12)
        if grid is None or clear and not same(grid, clear[0][1]):
            continue
        if best[1] is None or grid.confidence > best[1].confidence:
            best = lo, grid
        if grid.confidence > 0.9:
            return best
    if clear:
        return clear[0]
    lo, grid = beats(75, 12)
    if grid is not None and grid.confidence > 0.9:
        k = np.arange(np.ceil((lo - drop) / SR / grid.period), np.floor((end - drop) / SR / grid.period))
        return lo, replace(grid, times=(drop - lo) / SR + k * grid.period)
    return best


def mix_drops(tl, listener, a_start, a_drop, a_end, b_start, b_drop, earliest, key=True,
              time_left=lambda s0: 1e9, sure=False):
    """A's build-up runs into B's drop. All positions are samples of the timeline. Returns a Splice, or
    the reason why it cannot be done.

    Up to the drop A is heard, ridden to B's tempo, with B's melody rising under it. From the drop on
    B is heard exactly as captured, and A's melody plays along for four bars if the chords fit. With
    `sure` they have to.
    """
    lo, ga = _beats_near(tl, listener, max(a_start, tl.tail), a_drop, a_end)
    b_lo, gb = _beats_near(tl, listener, b_start, b_drop, tl.head)
    if any(g is None or g.confidence < MIN_CONFIDENCE for g in (ga, gb)):
        return "no steady beat around the drop"
    ga = ga.doubled() if ga.bpm < 90 else ga  # dubstep, counted at half speed
    gb = min((gb, gb.halved(), gb.doubled()), key=lambda g: abs(np.log(g.period / ga.period)))
    if max(gb.period / ga.period, ga.period / gb.period) > MAX_TEMPO:
        return "tempos too far apart"

    def beats(grid, start, drop):  # samples of the beats counted from the drop
        k0 = grid.index((drop - start) / SR)
        return lambda k: drop + (grid.at(k0 + np.asarray(k, float)) - grid.at(k0)) * SR
    ta, tb = beats(ga, lo, a_drop), beats(gb, b_lo, b_drop)
    pre = next((n for n in BUILD if ta(-n) - PAD >= max(earliest, a_start, tl.tail)), 0)
    after = next((n for n in range(LAYER, 3, -4) if tb(n) + SR // 5 <= tl.head), 0)
    if not pre or not after:
        return "too little room before the drop" if not pre else "too little of the drop heard"
    s0, src_in = int(ta(-pre)), int(tb(after))
    # every beat of the build-up moves a little closer to the new tempo
    glide = np.clip((np.arange(pre) + 1) / (0.75 * pre), 0, 1)
    lengths = ga.period * (gb.period / ga.period) ** glide * SR
    out = np.concatenate([[0], np.cumsum(lengths)])
    n = int(round(out[-1]))                             # the drop, in the output
    post = tl.get(b_drop, src_in)
    layer = next((k for k in range(after, 3, -4) if ta(k) + PAD <= a_end), 0)
    rise = next((k for k in (16, 8, 4) if k <= pre and tb(-k) - PAD >= b_start), 0)
    a_hi, b_from = int(ta(layer)) + PAD, int(tb(-rise)) - PAD
    xa, xb = tl.get(s0 - PAD, a_hi), tl.get(b_from, src_in)
    y = np.zeros((n + len(post), 2), np.float32)
    k = np.arange(-pre, layer + 1)
    src = ta(k) - s0 + PAD
    dst = np.concatenate([out, n + tb(np.arange(1, layer + 1)) - b_drop])
    detail = f"Drop to drop, {ga.bpm:.0f} to {gb.bpm:.0f} BPM"
    sa = sb = None
    if listener.stem_model is not None and \
            (len(xa) + len(xb)) / SR / max(listener.stem_speed, 1e-3) * 1.3 + 5 < time_left(s0):
        sa, sb = listener.stems(xa), listener.stems(xb)
    if sa is None:
        if sure and harmony(xa, xb).get(0, 0) < SURE_FIT:
            return "the chords do not fit"
        old = fx.render(xa, src[:pre + 1], out)
        y[:n] = old[:n]
    else:
        fit = harmony(sa["other"] + sa["bass"], sb["other"] + sb["bass"])
        shift = _shift(fit) if key else 0
        good = fit.get(shift, 0)
        if sure and good < SURE_FIT:
            return "the chords do not fit"
        bend = np.clip((k + pre) / 8, 0, 1) * shift
        old = {name: fx.render(x, src, dst, None if name == "drums" else bend, name == "other",
                               0.004 if name == "drums" else 0.012) for name, x in sa.items()}
        y[:n] = sum(old.values())[:n]
        if shift:
            detail += f", key shifted {shift:+d}"
        if rise and good >= CLASH:
            m = int(round(out[pre - rise]))
            x = fx.render(sb["other"] + sb["vocals"], tb(np.arange(-rise, 1)) - b_from,
                          out[pre - rise:], None, True)[:n - m]
            x = fx.sweep(x, ((0, 900), (len(x), 200)), "high")
            y[m:m + len(x)] += x * np.linspace(0, 0.7, len(x), dtype=np.float32)[:, None] ** 1.5
        if layer and good >= TOGETHER:
            x = (old["other"] + old["vocals"])[n:n + len(post)]
            x = fx.sweep(x, ((0, 300), (max(1, len(x)), 300)), "high")
            v = np.interp(np.arange(len(x)) / max(1, len(x)), (0, 0.7, 1), (0.5, 0.5, 0))
            y[n:n + len(x)] += x * v[:, None].astype(np.float32)
            detail += f", both drops together for {layer // 4} bars"
    # A as recorded where it starts, and gone when the drop hits
    edge = int(0.02 * SR)
    r = np.linspace(0, 1, edge, dtype=np.float32)[:, None]
    y[:edge] = tl.get(s0, s0 + edge) * (1 - r) + y[:edge] * r
    edge = int(0.006 * SR)
    y[n - edge:n] *= np.linspace(1, 0, edge, dtype=np.float32)[:, None]
    y[n:] += post
    y = fx.limit(y)
    y[-SR // 10:] = post[-SR // 10:]
    beats = np.concatenate([out[:-1], n + tb(np.arange(after)) - b_drop])
    return Splice(s0, y, src_in, "drop", detail, n, beats=beats)
