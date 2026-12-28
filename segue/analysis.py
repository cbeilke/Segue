"""Listening: where songs begin and end, their beat grid, key and stems.

The AI models (Beat This! for beats, Demucs for stems) are optional at run time. If one cannot be
loaded, the plain signal-processing path is used and the app says so.
"""
from dataclasses import dataclass
import hashlib
import logging
import os
from pathlib import Path
import shutil
import subprocess
import time
import urllib.request

import numpy as np
from scipy.signal import resample_poly, savgol_filter, stft

from . import SR
from .settings import DATA

log = logging.getLogger("segue")
STEM_URL = "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th"
NOISE = 0.42  # flatness of a spectrum from which on it is noise and not music


def level_db(x, win=0.01):
    """RMS level in dBFS for consecutive windows."""
    n = max(1, int(win * SR))
    k = len(x) // n
    if not k:
        return np.zeros(0)
    e = (x[:k * n].astype(np.float64) ** 2).mean(1).reshape(k, n).mean(1)
    return 10 * np.log10(e + 1e-12)


# --- how choppy a song is ------------------------------------------------------------------------

_STEP, _WIDE = SR // 200, 512  # 5 ms from one look to the next, and samples in each
_EDGES = np.geomspace(190, 14000, 20)
CUTS, REPEATS = (0.2, 0.8), 0.1  # sudden stops per second that begin to count, and that make a song choppy through
                                 # and through; the same for the share of the time that repeats itself


def _spectrum(x):
    """Decibels of 19 bands every 5 ms."""
    x = np.lib.stride_tricks.sliding_window_view(x.mean(1), _WIDE)[::_STEP]
    power, f = np.abs(np.fft.rfft(x * np.hanning(_WIDE).astype(np.float32), axis=1)) ** 2, np.fft.rfftfreq(_WIDE, 1 / SR)
    lines = np.concatenate([[0], np.searchsorted(f, _EDGES[1:])])
    lines = np.maximum(lines, np.arange(len(lines)) + 2)  # one line each at least, and none below 190 Hz
    total = np.concatenate([np.zeros((len(power), 1)), np.cumsum(power, 1)], 1)
    return 10 * np.log10(np.diff(total[:, lines], axis=1) + 1e-7)


def _mean(x, n):
    total = np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(x, 0)])
    return (total[n:] - total[:-n]) / n


def choppiness(tune, mix, index):
    """How choppy the melody and voice of a stretch of a song are, 0 to 1: how often they stop dead, or say
    the same short piece again and again. `index` gives the beat at a second of it.

    Stops on the beat do not count. In house, the kick pushes everything else down on every beat, and that
    pumps but does not stutter. Measured on 135 stretches of 70 real songs: most stop less than 0.05 times a second
    away from the beat, one in ten more than 0.4 times, and glitch hop and choppy bass music 0.8 to 1.5 times."""
    if len(tune) < 8 * SR:
        return 0.0
    e, whole = _spectrum(tune), _spectrum(mix)
    seconds = len(e) / 200
    m = _mean(e, 5)
    before, after = m[:-9], m[9:]                         # 25 ms each, with 20 between them
    loud = before > np.maximum(np.percentile(e, 50, 0), np.percentile(whole, 90, 0) - 30)
    stops = ((before - after > 12) & loud).sum(1) > 0.6 * np.maximum(loud.sum(1), 8)
    at = np.flatnonzero(stops)
    at = at[np.diff(at, prepend=-99) > 12] + 5            # one stop is seen several times
    beat, count = seconds / max(1e-6, index(seconds) - index(0.0)), 1.0
    while 60 / beat * count < 88:                         # the same beats, whichever way they are counted
        count *= 2
    while 60 / beat * count > 176:
        count /= 2
    phase = np.array([index(k / 200) for k in at]) * count % 1
    cuts = float((np.minimum(phase, 1 - phase) > 0.12).sum()) / seconds
    again = _again(np.maximum(e, np.percentile(e, 95) - 45), beat / count * 200)
    return min(1.0, max(0.0, (cuts - CUTS[0]) / (CUTS[1] - CUTS[0])) + again / REPEATS)


def _again(e, beat):
    """Share of the time in which a piece of a third to an eighth of a beat is heard three times in a row."""
    same = np.zeros(len(e), bool)
    for part in (3, 4, 6, 8):
        n = int(round(beat / part))
        size = len(e) - 3 * n - 4
        if size < 1:
            continue
        apart = np.min([_mean(np.abs(e[lag:] - e[:-lag]).mean(1), 2 * n)[:size] for lag in (n - 1, n, n + 1)], 0)
        inside = np.sqrt(np.maximum(_mean(e ** 2, n) - _mean(e, n) ** 2, 0)).mean(1)[:size]
        for k in np.flatnonzero((apart < 0.45 * inside) & (inside > 2.5)):  # not a chord that is only held
            same[k:k + 3 * n] = True
    return float(same.mean())


# --- where one song stops and the next starts ----------------------------------------------------

def find_boundary(timeline, hint, before=4.0, after=2.5, max_gap=12.0):
    """Refine a track-change notification into (end of A, start of B) in samples.

    Media-session events arrive within a couple of seconds of the audio, so look for the gap
    nearest to the hint. Songs that run together have no gap; use the biggest change in sound.
    """
    lo, hi = int(hint - before * SR), int(min(hint + after * SR, timeline.head))
    lo = max(lo, timeline.tail)
    step = int(0.01 * SR)
    x = timeline.get(lo, hi)
    quiet = level_db(x) < -58
    runs, start = [], None
    for i, q in enumerate(np.append(quiet, False)):
        if q and start is None:
            start = i
        elif not q and start is not None:
            if i - start >= 4:
                runs.append((start, i))
            start = None
    if runs:
        centre = (hint - lo) / step
        # long gaps win; distance from the hint breaks ties between short ones
        s, e = max(runs, key=lambda r: (r[1] - r[0]) - 0.15 * abs((r[0] + r[1]) / 2 - centre))
        a_end, b_start = lo + s * step, lo + e * step
        limit = max(timeline.tail, a_end - int(max_gap * SR))
        while s == 0 and a_end > limit and level_db(timeline.get(a_end - step, a_end))[0] < -58:
            a_end -= step
        while b_start + step <= timeline.head and \
                level_db(timeline.get(b_start, b_start + step))[0] < -58:
            b_start += step
        return int(a_end), int(b_start)
    if len(x) < SR:
        return int(hint), int(hint)
    f, t, z = stft(x.mean(1), SR, nperseg=4096, noverlap=4096 - 960)
    mag = np.log1p(200 * np.abs(z[:400]))
    w = 50  # compare 1 s either side
    c = np.cumsum(np.pad(mag, ((0, 0), (1, 0))), 1)
    idx = np.arange(w, mag.shape[1] - w)
    left, right = (c[:, idx] - c[:, idx - w]) / w, (c[:, idx + w] - c[:, idx]) / w
    novelty = np.linalg.norm(left - right, axis=0)
    novelty *= np.exp(-0.5 * ((t[idx] * SR + lo - hint) / (1.0 * SR)) ** 2)
    cut = int(lo + t[idx[int(np.argmax(novelty))]] * SR)
    return cut, cut


def solid_end(x, below=7):
    """Seconds into `x` at which the song stops being at full strength (a fade or ring-out), or falls this many
    decibels below it for good."""
    lv = level_db(x, 0.1)
    if len(lv) < 30:
        return len(x) / SR
    p = np.convolve(10 ** (lv / 10), np.ones(10) / 10, "same")
    p[-5:] = 10 ** (lv[-5:] / 10)
    lv = 10 * np.log10(p + 1e-12)
    ref = np.percentile(lv[:len(lv) * 2 // 3], 60)
    return min(len(x) / SR, (np.flatnonzero(lv >= ref - below)[-1] + 1) * 0.1)


def applause(x, least=3.0):
    """Second of x from which on there is only noise up to its end, as when a hall claps, or None. Music has clear
    tones between 400 and 6000 Hz: the flatness of its spectrum stayed below 0.35 in real songs, and noise has 0.56."""
    if len(x) < (least + 2) * SR:
        return None
    f, _, z = stft(x.mean(1), SR, nperseg=2048, noverlap=1024)
    power, whole = np.abs(z[(f > 400) & (f < 6000)]) ** 2 + 1e-14, (np.abs(z) ** 2).sum(0) + 1e-9
    share = power.sum(0) / whole  # a deep bass alone has nothing there but what is left of rounding
    flat = np.exp(np.log(power).mean(0)) / power.mean(0)
    k = SR // 2048  # half a second
    n = len(flat) // k
    flat = np.median(flat[:n * k].reshape(n, k), 1)
    loud = 10 * np.log10(whole[:n * k].reshape(n, k).mean(1))
    claps = (flat > NOISE) & (np.median(share[:n * k].reshape(n, k), 1) > 0.2) & (loud > loud.max() - 45)
    noise = claps | (loud < loud.max() - 45)  # the silence after it does not count against it
    first = n
    while first and noise[max(0, first - 3):first].any():  # a whistle or a shout is part of it
        first -= 1
    first += int(np.argmax(noise[first:])) if first < n else 0
    heard = claps[first:].sum() * k * 1024 / SR
    return first * k * 1024 / SR if heard >= least else None


# --- beats ---------------------------------------------------------------------------------------

@dataclass
class Beats:
    times: np.ndarray      # seconds, smoothed, evenly indexed (no missing beats)
    down: int              # index of the first downbeat, 0..meter-1
    confidence: float      # 0..1, how metronomic the passage is
    meter: int = 4

    @property
    def period(self):
        """Seconds per beat. Asked for very often, so it is worked out once for each set of times."""
        kept = self.__dict__.get("_period")
        if kept is None or kept[0] is not self.times:
            kept = self.times, float(np.polyfit(np.arange(len(self.times)), self.times, 1)[0])
            self.__dict__["_period"] = kept
        return kept[1]

    @property
    def bpm(self):
        return 60 / self.period

    def at(self, k):
        """Time of beat k; extrapolates past either end."""
        k = np.asarray(k, float)
        n = len(self.times)
        t = np.interp(k, np.arange(n), self.times)
        t = np.where(k < 0, self.times[0] + k * self.period, t)
        return np.where(k > n - 1, self.times[-1] + (k - n + 1) * self.period, t)

    def index(self, t):
        """Fractional beat index at time t."""
        n = len(self.times)
        if t < self.times[0]:
            return (t - self.times[0]) / self.period
        if t > self.times[-1]:
            return n - 1 + (t - self.times[-1]) / self.period
        return float(np.interp(t, self.times, np.arange(n)))

    def halved(self):
        """The same grid counted at half speed."""
        first = self.down % 2
        return Beats(self.times[first::2], (self.down // 2) % self.meter, self.confidence,
                     self.meter)

    def doubled(self):
        n = len(self.times)
        return Beats(np.interp(np.arange(2 * n - 1) / 2, np.arange(n), self.times),
                     (self.down * 2) % self.meter, self.confidence, self.meter)


def make_grid(raw, downs):
    """Turn detected beats into a gap-free, de-jittered grid. None when there is no steady pulse."""
    raw = np.asarray(raw, float)
    if len(raw) < 8:
        return None
    period = np.median(np.diff(raw))
    for _ in range(3):  # lock on to the true period despite frame quantisation
        idx = np.concatenate([[0], np.cumsum(np.maximum(1, np.round(np.diff(raw) / period)))])
        keep = np.append(True, np.diff(idx) > 0)
        slope = np.polyfit(idx[keep], raw[keep], 1)[0]
        if abs(slope / period - 1) > 0.1:
            break
        period = slope
    full = np.arange(int(idx[-1]) + 1)
    line = np.polyval(np.polyfit(idx, raw, 1), full)
    dev = np.interp(full, idx, raw) - line
    inlier = np.abs(raw - line[idx.astype(int)]) < 0.25 * period
    coverage = len(raw) / len(full)
    steps = np.diff(raw) / period
    regular = np.mean(np.abs(steps - np.round(steps)) < 0.12)
    # Follow real tempo drift (live drummers) but ignore jitter from the detector. Local straight
    # lines rather than a moving average, which would lag at the ends, where songs are joined.
    k = 17
    dev = savgol_filter(dev, k, 1, mode="interp") if len(full) > 2 * k else 0 * dev
    if np.abs(dev).max() < 0.006:
        dev[:] = 0
    grid = line + dev
    conf = float(np.clip(regular * min(1, coverage + 0.1) * (0.5 + 0.5 * inlier.mean()), 0, 1))
    meter, down = 4, 0
    if len(downs) >= 2:
        di = np.round(np.interp(downs, grid, full)).astype(int)
        gaps = np.diff(di)
        if len(gaps) >= 3 and np.mean(gaps == 3) > 0.6:
            meter = 3
        down = int(np.bincount(di % meter, minlength=meter).argmax())
    return Beats(grid, down, conf, meter)


def single_beats(raw, downs, near=0.13):
    """One beat where the detector heard two in a row, such as a soft hit just before the real one."""
    raw, downs = np.asarray(raw, float), np.asarray(downs, float)
    twice = np.flatnonzero(np.diff(raw) < near)
    if len(raw) < 12 or not len(twice):
        return raw, downs
    # the same one of the two is the real beat all the way through
    kept = [np.delete(raw, twice + late) for late in (0, 1)]
    raw = min(kept, key=lambda t: np.abs(np.diff(t) - np.median(np.diff(t))).mean())
    downs = np.unique(raw[np.abs(downs[:, None] - raw).argmin(1)]) if len(downs) else downs
    return raw, downs


def whole_beats(raw, downs):
    """Without the beats in between that the detector adds here and there, when it cannot decide
    between a tempo and its double. As it was when that is not what is going on."""
    raw, downs = np.asarray(raw, float), np.asarray(downs, float)
    steps = np.diff(raw)
    if len(raw) < 12:
        return raw, downs
    long = steps[steps > 1.6 * np.percentile(steps, 10)]
    beat = np.median(long if len(long) >= 0.25 * len(steps) else steps)
    halves = np.abs(steps / beat - 0.5) < 0.12
    if halves.sum() < 2:
        return raw, downs
    step = beat / 2
    for _ in range(3):
        k = np.concatenate([[0], np.cumsum(np.maximum(1, np.round(steps / step)))])
        step, zero = np.polyfit(k, raw, 1)
    if np.abs(raw - zero - k * step).std() > 0.02 or abs(2 * step / beat - 1) > 0.05:
        return raw, downs
    # beats that stand alone say which half is the beat
    alone = np.append(True, ~halves) & np.append(~halves, True)
    side = int(np.sum(k[alone] % 2) > alone.sum() / 2)
    keep = k % 2 == side
    real = raw[keep & alone]
    near = np.abs(downs[:, None] - real).min(1) < 0.03 if len(real) and len(downs) else np.zeros(len(downs), bool)
    return raw[keep], downs[near] if near.sum() >= 2 else downs


def steadiest(raw, downs, seconds):
    """make_grid() for a passage that is not steady all the way: a quiet intro, or a detector that
    changes its mind between a tempo and its double. The beat of the clearest 20 s is laid over the
    rest, if the music keeps time like a machine and the rest does not speak against it."""
    raw, downs = single_beats(raw, downs)
    whole = make_grid(raw, downs)
    if whole and whole.confidence >= 0.97 or len(raw) < 8:
        return whole
    clean = whole_beats(raw, downs)
    if len(clean[0]) < len(raw):
        g = make_grid(*clean)
        if g and (whole is None or g.confidence > whole.confidence):
            whole, (raw, downs) = g, clean
            if whole.confidence >= 0.97:
                return whole
    raw, downs, best = np.asarray(raw, float), np.asarray(downs, float), None
    for lo in np.arange(0, max(0.1, seconds - 14), 4):
        inside = (raw >= lo) & (raw < lo + 20)
        g = make_grid(raw[inside], downs[(downs >= lo) & (downs < lo + 20)]) if inside.sum() >= 12 else None
        if g is None or g.confidence < 0.9:
            continue
        # follow it outwards from there, a little further each time, on beats and half beats
        slope, zero, reach = g.period, g.times[0], [lo, lo + 20]
        for _ in range(12):
            near = (raw >= reach[0]) & (raw < reach[1])
            k = np.round((raw - zero) / slope * 2) / 2
            on = near & (np.abs(raw - zero - k * slope) < 0.1 * slope)
            if on.sum() >= 8 and np.ptp(k[on]) > 4:
                slope, zero = np.polyfit(k[on], raw[on], 1)
            reach = [reach[0] - 5, reach[1] + 5]
        k = np.round((raw - zero) / slope * 2) / 2
        off = raw - zero - k * slope
        on = np.abs(off) < 0.1 * slope
        if abs(slope / g.period - 1) > 0.01 or on.sum() < 12 or off[on].std() > 0.015:
            continue
        score = g.confidence * (0.4 + 0.6 * float(on.mean()))
        if best is None or score > best[0]:
            best = score, slope, zero, g.meter, (lo, lo + 20)
    if best is None or whole and best[0] <= whole.confidence:
        return whole
    score, slope, zero, meter, (lo, hi) = best
    first = int(np.ceil(-zero / slope))
    times = zero + slope * np.arange(first, int((seconds - zero) / slope) + 1)
    k = np.round((downs - times[0]) / slope).astype(int)
    on = np.abs(downs - times[0] - k * slope) < 0.15 * slope
    clear = on & (downs >= lo) & (downs < hi)
    k = k[clear if clear.sum() >= 3 else on]
    down = int(np.bincount(k % meter, minlength=meter).argmax()) if len(k) else 0
    return Beats(times, down, float(score), meter)


def _onsets(mono, fps=100):
    hop = SR // fps
    _, _, z = stft(mono, SR, nperseg=2048, noverlap=2048 - hop, boundary="zeros")
    mag = np.log1p(100 * np.abs(z))
    edges = np.unique(np.geomspace(2, mag.shape[0] - 1, 41).astype(int))
    bands = np.stack([mag[a:b].mean(0) for a, b in zip(edges[:-1], edges[1:])])
    flux = np.maximum(0, np.diff(bands, axis=1, prepend=bands[:, :1]))
    env = flux.sum(0)
    env -= np.convolve(env, np.ones(fps) / fps, "same")
    return np.maximum(0, env), flux[:6].sum(0)


def dsp_beats(x):
    """Beat tracking without AI: onset strength, autocorrelation tempo, dynamic programming."""
    fps = 100
    env, low = _onsets(x.mean(1))
    if len(env) < 6 * fps or env.max() < 1e-3:
        return None
    env = env / (env.std() + 1e-9)
    ac = np.correlate(env, env, "full")[len(env) - 1:]
    ac /= np.arange(len(env), 0, -1)
    lags = np.arange(int(fps * 60 / 185), int(fps * 60 / 65))
    score = (ac[lags] + 0.5 * ac[2 * lags] + 0.25 * ac[np.minimum(4 * lags, len(ac) - 1)]) * \
        np.exp(-0.5 * (np.log2(60 * fps / lags / 118) / 0.7) ** 2)
    lag = int(lags[np.argmax(score)])
    best, prev = env.copy(), np.full(len(env), -1)
    offs = np.arange(-2 * lag, -lag // 2 + 1)
    penalty = -80 * np.log(-offs / lag) ** 2
    for i in range(2 * lag, len(env)):
        c = best[i + offs] + penalty
        j = int(np.argmax(c))
        best[i] += c[j]
        prev[i] = i + offs[j]
    i = len(best) - lag + int(np.argmax(best[-lag:]))
    beats = []
    while i >= 0:
        beats.append(i)
        i = prev[i]
    beats = np.array(beats[::-1])
    # downbeat: the phase with the most bass onset energy
    lowp = np.array([low[max(0, b - 3):b + 4].max() for b in beats])
    phase = int(np.argmax([lowp[p::4].mean() for p in range(4)])) if len(beats) >= 8 else 0
    # centred STFT frames see an attack about half a hop early on average; both songs share the bias
    grid = make_grid(beats / fps, beats[phase::4] / fps)
    if grid:
        contrast = env[beats].mean() / (env.mean() + 1e-9)
        grid.confidence *= float(np.clip((contrast - 1.2) / 1.5, 0, 1))
    return grid


def attacks(x):
    """How strongly something is struck, every 2.5 ms."""
    hop = SR // 400
    _, _, z = stft(x.mean(1), SR, nperseg=512, noverlap=512 - hop, boundary="zeros")
    mag = np.log1p(100 * np.abs(z))
    env = np.maximum(0, np.diff(mag, axis=1, prepend=mag[:, :1])).sum(0)
    return np.convolve(env, np.hanning(7) / np.hanning(7).sum(), "same")


def drum_lag(xa, ta, xb, tb, reach=0.03):
    """Seconds by which the drums of B sit later on their beats than those of A do on theirs, from
    the average attack around a beat. `ta` and `tb` are the beats in seconds. 0 when that is unclear."""
    wide = np.arange(-28, 29)  # 70 ms either side

    def around(x, times):
        env = attacks(x)
        at = np.round(np.asarray(times) * 400).astype(int)
        at = at[(at > 30) & (at < len(env) - 30)]
        if len(at) < 8:
            return None
        rows = env[at[:, None] + wide]
        top = rows.max(1)
        rows = rows[top > 0.35 * np.percentile(env, 98)]
        if len(rows) < 8:
            return None
        y = (rows / rows.max(1, keepdims=True)).mean(0)
        return y - y.mean()
    a, b = around(xa, ta), around(xb, tb)
    if a is None or b is None:
        return 0.0
    steps = np.arange(-int(reach * 400), int(reach * 400) + 1)
    n, far = len(wide), steps[-1]
    mid = a[far:n - far]
    fit = np.array([np.corrcoef(mid, b[far + s:n - far + s])[0, 1] for s in steps])
    i = int(fit.argmax())
    if not fit[i] > 0.7 or i in (0, len(steps) - 1):
        return 0.0
    return float(steps[i] / 400)


def refine_phase(x, grid, reach=0.045):
    """Slide the whole grid onto the actual attacks.

    The AI model works in 20 ms frames, so a song can sit a whole frame early or late. Two songs
    that disagree by that much sound like a flam, so measure attacks at 2.5 ms resolution.
    """
    hop, env = SR // 400, attacks(x)
    shifts = np.arange(-reach, reach + 1e-9, hop / SR)
    t = np.arange(len(env)) * hop / SR
    inside = grid.times[(grid.times > reach) & (grid.times < len(x) / SR - reach)]
    if len(inside) < 8:
        return grid
    # capping each beat keeps one loud fill from deciding for the whole passage
    score = np.array([np.mean(np.minimum(v, 3 * np.median(v) + 1e-9)) for v in
                      (np.interp(inside + s, t, env) for s in shifts)])
    i = int(np.argmax(score))
    if score[i] > 1.3 * np.median(score):
        grid.times = grid.times + shifts[i]
    return grid


# --- harmony -------------------------------------------------------------------------------------

def chroma(x):
    """How strongly each of the 12 notes sounds, from spectral peaks only: the skirts of a loud note
    and the noise of drums would otherwise count as its neighbours."""
    f, _, z = stft(resample_poly(x.mean(1), 1, 8), SR / 8, nperseg=4096, noverlap=2048)
    mag = np.abs(z)
    peak = np.zeros(mag.shape, bool)
    peak[2:-2] = (mag[2:-2] > mag[1:-3]) & (mag[2:-2] >= mag[3:-1]) & \
        (mag[2:-2] > 3 * np.minimum(mag[:-4], mag[4:]))
    use = (f > 100) & (f < 2000)
    note = np.round(12 * np.log2(f[use] / 440) + 9).astype(int) % 12
    # square root: a balance between "how loud" and "how often"
    weight = np.sqrt(np.where(peak, mag, 0)[use])
    return np.bincount(note, weights=weight.mean(1), minlength=12)


def harmony(a, b, reach=2):
    """How well two passages go together, -1 to 1, with the first one moved by each number of
    semitones up to `reach`. Empty when one of them has no notes to speak of."""
    if min(level_db(a, 1).max(initial=-99), level_db(b, 1).max(initial=-99)) < -45:
        return {}
    ca, cb = chroma(a), chroma(b)
    if min(ca.std(), cb.std()) < 1e-9:
        return {}
    return {d: float(np.corrcoef(np.roll(ca, d), cb)[0, 1]) for d in range(-reach, reach + 1)}


def fetch(url, path, sha256_prefix):
    """Download and verify. Python on Windows can lack root certificates that Windows itself would
    fetch on demand, so fall back to Windows' own certificate check and then its own curl."""
    part = path.with_suffix(".part")

    def with_python():
        with urllib.request.urlopen(url, timeout=30) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f)

    def with_system_certificates():
        import ssl
        import truststore
        ctx = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        with urllib.request.urlopen(url, timeout=30, context=ctx) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f)

    def with_curl():
        subprocess.run(["curl", "-fsSL", "--connect-timeout", "30", "-o", str(part), url],
                       check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    problem = None
    for attempt in (with_python, with_system_certificates, with_curl):
        try:
            attempt()
            digest = hashlib.sha256(part.read_bytes()).hexdigest()
            if not digest.startswith(sha256_prefix):
                raise OSError(f"{url} arrived damaged")
            part.replace(path)
            return
        except Exception as e:
            log.warning("download %s failed: %s", attempt.__name__, e)
            problem = e
    raise problem


def nvidia_present():
    root = os.environ.get("SystemRoot")
    return bool(root) and (Path(root) / "System32" / "nvcuda.dll").exists()


# --- models --------------------------------------------------------------------------------------

class Listener:
    """Owns the AI models. Load once, off the audio thread."""

    def __init__(self, use_ai=True, use_stems=True):
        self.use_ai, self.use_stems = use_ai, use_stems
        self.beat_model = self.stem_model = None
        self.device = "cpu"
        self.hardware = ""
        self.stem_speed = 0.0  # seconds of audio separated per second of computing
        self.notes = []

    def load(self, progress=lambda text: None):
        if not self.use_ai:
            return self
        try:
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.hardware = torch.cuda.get_device_name() if self.device == "cuda" else "the processor"
            log.info("PyTorch %s, AI runs on %s", torch.__version__, self.hardware)
            if self.device == "cpu" and nvidia_present():
                self.notes.append("This PC has an NVIDIA card, but Segue cannot use it yet. Update "
                                  "the NVIDIA driver, then run the Segue Setup again")
        except Exception as e:
            self._note("PyTorch is not available, so beats use the basic detector", e)
            return self
        try:
            progress("Loading the beat model")
            from .beatmodel import BeatModel
            self.beat_model = BeatModel(self.device)
        except Exception as e:
            self._note("The beat model could not be loaded, so beats use the basic detector", e)
        return self

    def load_stems(self):
        """Slow the first time (an 84 MB download), so the app runs this in the background."""
        if not self.use_ai or not self.use_stems:
            return self
        try:
            import torch
            from demucs.pretrained import get_model
            folder = DATA / "models"
            folder.mkdir(parents=True, exist_ok=True)
            weights = folder / STEM_URL.rsplit("/", 1)[1]
            earlier = Path(torch.hub.get_dir()) / "segue-demucs" / weights.name  # a0.2 and before
            if earlier.exists() and not weights.exists():
                shutil.move(earlier, weights)
            if not weights.exists():
                # Straight from Meta's server: the library's default route can stall without error.
                fetch(STEM_URL, weights, "8726e21a")
            index, text = folder / "htdemucs.yaml", "models: ['955717e8']\n"
            if not index.exists() or index.read_text() != text:  # another Segue may be reading it
                index.write_text(text)
            model = get_model("htdemucs", repo=folder).to(self.device).eval()
            self.benchmark(model)
            self.stem_model = model
        except Exception as e:
            self._note("The stem model could not be loaded, so songs are not split into parts", e)
        return self

    def _note(self, text, err):
        self.notes.append(f"{text} ({type(err).__name__}, details in segue.log)")
        log.warning("%s", text, exc_info=err)

    def benchmark(self, model):
        x = np.random.default_rng(0).normal(0, 0.05, (8 * SR, 2)).astype(np.float32)
        self.stems(x, model)  # the first run includes one-off setup
        self.stems(x, model)

    def beats(self, x):
        if self.beat_model is not None:
            try:
                b, d = self.beat_model(x.mean(1), SR)
                grid = steadiest(b, d, len(x) / SR)
                return refine_phase(x, grid) if grid else None
            except Exception as e:
                log.warning("beat model failed on this passage: %s", e)
        grid = dsp_beats(x)
        return refine_phase(x, grid) if grid else None

    def pulses(self, x):
        """The beats heard in x by itself, in seconds, without making them even. None without the beat model."""
        if self.beat_model is None:
            return None
        try:
            return np.asarray(self.beat_model(x.mean(1), SR)[0], float)
        except Exception as e:
            log.warning("beat model failed on the end of a song: %s", e)

    def stems(self, x, model=None):
        """Split into {"drums", "bass", "vocals", "other"}, which sum exactly to x."""
        import soxr
        import torch
        from demucs.apply import apply_model
        t0 = time.perf_counter()
        m = model or self.stem_model
        y = torch.from_numpy(soxr.resample(x, SR, m.samplerate).T.copy()).float()
        mean, std = y.mean(), y.std() + 1e-6
        with torch.inference_mode():
            out = apply_model(m, ((y - mean) / std)[None], device=self.device, shifts=0,
                              split=True, overlap=0.1)[0]
        out = (out * std).cpu().numpy()
        parts, rest = {}, x.copy()
        for name in ("drums", "bass", "vocals"):
            y = soxr.resample(out[m.sources.index(name)].T, m.samplerate, SR).astype(np.float32)
            y = np.pad(y[:len(x)], ((0, max(0, len(x) - len(y))), (0, 0)))
            parts[name] = y
            rest -= y
        parts["other"] = rest  # whatever is left, so that nothing is lost
        self.stem_speed = len(x) / SR / (time.perf_counter() - t0)
        return parts
