"""The effects rack. Audio is float32 with shape (samples, 2) at 48 kHz.

Filters and reverb are zero-phase or energy-normalised, so an effect that is turned down to nothing
returns its input and nothing jumps when one is brought in.
"""
from functools import lru_cache

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from scipy.signal import butter, fftconvolve, istft, sosfiltfilt, stft

from . import SR


# --- time and pitch ------------------------------------------------------------------------------

def _hits(mono):
    """Samples at which something is struck: where the level jumps within a few milliseconds."""
    k = SR // 400
    n = len(mono) // k
    if n < 8:
        return np.zeros(0)
    lv = 10 * np.log10((mono[:n * k].reshape(n, k) ** 2).mean(1) + 1e-9)
    before = np.maximum(np.maximum(lv[1:-2], lv[:-3]), lv[2:-1])  # the 7.5 ms before
    rise = np.concatenate([[0, 0, 0], lv[3:] - before])
    hit = (rise > 9) & (lv > lv.max() - 30)
    at = np.flatnonzero(hit & ~np.concatenate([[False], hit[:-1]]))
    return at * k


def warp(x, src, out, reach=0.012):
    """Stretch x so that sample positions src[i] land on out[i]. Pitch is unchanged.

    Waveform-similarity overlap-add. Each slice is taken within `reach` seconds of exactly where the
    map says it belongs, so timing errors never build up. All slices with the same drum hit in them
    put it on the same spot, where the map says. Best for drums, voices and full mixes.
    """
    src, out = np.asarray(src, float), np.asarray(out, float)
    out = out - out[0]
    n = int(round(out[-1]))
    if np.abs(np.diff(src) / np.diff(out) - 1).max() < 5e-4:
        y = x[int(round(src[0])):][:n]
        return np.pad(y, ((0, n - len(y)), (0, 0))).astype(np.float32)
    hop, search = int(0.03 * SR), int(reach * SR)
    size = 2 * hop
    pad = size + search
    # only the stretch that the map points at is looked at, however long x is
    lo = max(0, int(src.min()) - 2 * pad) // (SR // 400) * (SR // 400)  # in step with _hits
    x, src = x[lo:int(src.max()) + 2 * pad + size], src - lo
    nfft = next_fast_len(2 * size + 2 * search, real=True)
    xp = np.pad(x, ((pad, pad + size), (0, 0)))
    mono = xp.mean(1)
    hits = _hits(mono)
    win = np.sin(np.pi * (np.arange(size) + 0.5) / size)[:, None] ** 2
    y = np.zeros((n + 2 * size, 2))
    prefer = 1 - 0.1 * (np.arange(-search, search + 1) / search) ** 2
    last = None
    # y is offset by one hop so that the first output sample already has full overlap
    for at in range(0, n + hop, hop):
        centre = np.interp(at, out, src)
        want = int(round(centre)) - hop + pad
        want = min(max(want, search), len(mono) - size - search - 1)
        pos = want
        near = hits[np.searchsorted(hits, want):np.searchsorted(hits, want + size)]
        if len(near):
            hit = near[np.abs(near - want - hop).argmin()]
            lands = np.interp(hit - pad, src, out)
            if src[0] <= hit - pad <= src[-1]:
                pos = int(np.clip(round(hit - (lands - at + hop)), 0, len(mono) - size))
        elif last is not None:
            follow = mono[last + hop:last + hop + size]  # what would naturally come next
            if len(follow) == size:
                region = mono[want - search:want + search + size]
                corr = irfft(rfft(region, nfft) * rfft(follow[::-1], nfft), nfft)[size - 1:size + 2 * search]
                c = np.concatenate([[0], np.cumsum(region.astype(float) ** 2)])
                norm = np.sqrt(np.maximum(c[size:] - c[:-size], 1e-6) * max(1e-6, float((follow ** 2).sum())))
                sim = corr / norm
                if sim.max() > 0.2:
                    pos = want - search + int(np.argmax(sim * np.where(sim > 0, prefer, 1)))
        y[at:at + size] += xp[pos:pos + size] * win
        last = pos
    return y[hop:hop + n].astype(np.float32)


def warp_tonal(x, src, out, size=4096):
    """Like warp(), for chords and sustained sounds: a phase vocoder with locked peaks.

    Both channels are turned by the same phase, which keeps the stereo picture.
    """
    src, out = np.asarray(src, float), np.asarray(out, float)
    out = out - out[0]
    n = int(round(out[-1]))
    if np.abs(np.diff(src) / np.diff(out) - 1).max() < 5e-4:
        return warp(x, src, out)
    hop = size // 4
    win = np.hanning(size + 1)[:-1][:, None]
    lo = max(0, int(src.min()) - 2 * size)
    x, src = x[lo:int(src.max()) + 3 * size], src - lo
    xp = np.pad(x, ((size + hop, 2 * size), (0, 0)))
    y = np.zeros((n + 2 * size, 2))
    turn = None
    bins = np.arange(size // 2 + 1)
    for at in range(0, n + size, hop):
        # y is offset by half a window; frame centres follow the map, also past its ends
        t = at - hop
        p = np.interp(t, out, src) if 0 <= t <= out[-1] else (
            src[0] + t if t < 0 else src[-1] + t - out[-1])
        p = int(round(p)) + size + hop - size // 2
        p = min(max(p, hop), len(xp) - size)
        now = np.fft.rfft(xp[p:p + size] * win, axis=0)
        mono = now.sum(1)
        if turn is None:
            turn = np.zeros(len(bins))
        else:
            before = np.fft.rfft(xp[p - hop:p - hop + size].sum(1) * win[:, 0])
            # what the previous output frame advances to, minus where this input frame stands
            free = previous + np.angle(mono * np.conj(before)) - np.angle(mono)
            mag = np.abs(mono)
            peaks = np.flatnonzero((mag[2:-2] > mag[1:-3]) & (mag[2:-2] >= mag[3:-1]) &
                                   (mag[2:-2] > mag[:-4]) & (mag[2:-2] >= mag[4:])) + 2
            if len(peaks):
                edges = (peaks[1:] + peaks[:-1]) // 2
                turn = free[peaks[np.searchsorted(edges, bins, "left")]]
            else:
                turn = free
        previous = np.angle(mono) + turn
        y[at:at + size] += np.fft.irfft(now * np.exp(1j * turn)[:, None], size, axis=0) * win
    y /= 1.5  # overlap-add gain of a squared Hann window at 75 % overlap
    lead = size // 2 + hop
    return y[lead:lead + n].astype(np.float32)


def read_at(x, pos):
    """x at fractional sample positions (cubic)."""
    pos = np.clip(pos, 0, max(0, len(x) - 1))
    i = pos.astype(int)
    f = (pos - i)[:, None].astype(np.float32)
    p = np.pad(x, ((1, 3), (0, 0)), mode="edge")
    a, b, c, d = p[i], p[i + 1], p[i + 2], p[i + 3]
    return b + 0.5 * f * (c - a + f * (2 * a - 5 * b + 4 * c - d + f * (3 * (b - c) + d - a)))


def render(x, src, out, semitones=None, tonal=False, reach=0.012):
    """Stretch as warp() does and, optionally, shift the pitch by a curve given at each point."""
    def stretch(*a):
        return warp_tonal(*a) if tonal else warp(*a, reach=reach)
    if semitones is None or not np.any(semitones):
        return stretch(x, src, out)
    out = np.asarray(out, float) - out[0]
    n = int(round(out[-1]))
    fine = np.linspace(0, out[-1], max(2, int(out[-1] / (0.02 * SR))))
    rate = 2 ** (np.interp(fine, out, semitones) / 12)
    # stretch by the pitch ratio first; reading the result faster or slower undoes the stretch
    q = np.concatenate([[0], np.cumsum((rate[1:] + rate[:-1]) / 2 * np.diff(fine))])
    y = stretch(x, np.interp(fine, out, src), q)
    return read_at(y, np.interp(np.arange(n), fine, q)).astype(np.float32)


def brake(x, n):
    """A turntable being switched off: speed and pitch fall to nothing over n samples."""
    u = np.arange(n) / n
    y = read_at(x, n * (u - u ** 2 / 2))
    return (y * np.minimum(1, (1 - u) * 5)[:, None]).astype(np.float32)


def backspin(x, n):
    """A record spun back by hand for n samples: it races backwards from the end of x, then runs out."""
    u = np.arange(n) / n
    speed = 4 * np.minimum(1, u / 0.12) * (1 - u) ** 1.2
    x = sosfiltfilt(_SPIN, x, axis=0) if len(x) > 100 else x  # four times as fast must not alias
    y = read_at(x, len(x) - 1 - np.cumsum(speed))
    return (y * (np.minimum(1, u * 40) * np.minimum(1, (1 - u) * 4))[:, None]).astype(np.float32)


def wind(x, ratio):
    """A turntable pushed faster: all of x, with speed and pitch rising to `ratio` times. Shorter than x."""
    n = int(len(x) / (1 + (ratio - 1) / 3))
    u = np.arange(n) / n
    dull = sosfiltfilt(butter(6, 0.45 * SR / ratio, "low", fs=SR, output="sos"), x, axis=0)  # must not alias
    w = np.minimum(1, np.arange(len(x)) / (0.2 * len(x)))[:, None]  # it starts as it was
    return read_at(x * (1 - w) + dull * w, len(x) * (u + (ratio - 1) * u ** 3 / 3) /
                   (1 + (ratio - 1) / 3)).astype(np.float32)


def scratch(x, moves, n):
    """A record pushed forward and pulled back by hand: for each (start, length) in samples, the start
    of x is played there and back again, fastest in between. n samples long."""
    y = np.zeros((n, 2), np.float32)
    for at, size in moves:
        at, size = int(at), int(size)
        if size < 64 or at < 0 or at + size > n:
            continue
        u = (np.arange(size) + 0.5) / size
        reach = min(len(x) - 2, 0.6 * size)
        speed = np.pi * reach / size * np.abs(np.sin(2 * np.pi * u))
        # a record that stands still makes no sound
        y[at:at + size] = read_at(x, reach * np.sin(np.pi * u) ** 2) * np.minimum(1, speed / 0.5)[:, None]
    return y


def flanger(x, period, depth=0.7, turns=5):
    """A jet sweep: x and copies of it that come a moment late and go round again, ever quieter. The
    moment grows from 0.6 to 6 ms and back once per `period` samples. About as loud as x."""
    t = np.arange(len(x), dtype=float)
    delay = SR * (0.0006 + 0.0027 * (1 - np.cos(2 * np.pi * t / period)))
    y = x + sum(depth ** k * read_at(x, t - k * delay) for k in range(1, turns + 1))
    return (y / np.sqrt(sum(depth ** (2 * k) for k in range(turns + 1)))).astype(np.float32)


def gate(n, edges, duty=0.5):
    """A fader that is open for the first part of each step between consecutive edges (samples) and shut
    for the rest. `duty` is that part, one number or one per step."""
    g, ramp = np.zeros(n, np.float32), int(0.003 * SR)
    duty = np.broadcast_to(duty, len(edges) - 1)
    for a, b, part in zip(edges[:-1], edges[1:], duty):
        a, b = int(max(0, a)), int(min(n, a + part * (b - a)))
        if b - a < 2 * ramp:
            continue
        g[a:b] = 1
        g[a:a + ramp], g[b - ramp:b] = np.linspace(0, 1, ramp), np.linspace(1, 0, ramp)
    return g[:, None]


def freeze(x, n, size=4096):
    """The last moment of x held still for n samples, as loud as it was: every note in it rings on at
    its own pitch."""
    hop, win = size // 4, np.hanning(size + 1)[:-1][:, None]
    x = np.pad(x, ((max(0, size + hop - len(x)), 0), (0, 0)))
    before = np.fft.rfft(x[-size - hop:-hop].sum(1) * win[:, 0])
    last = np.fft.rfft(x[-size:] * win, axis=0)
    # how far each note moves on in one step, from how far it moved in the last one
    even = 2 * np.pi * np.arange(size // 2 + 1) * hop / size
    step = even + np.angle(last.sum(1) * np.conj(before) * np.exp(-1j * even))
    y = np.zeros((n + size, 2))
    for k, at in enumerate(range(0, n + size // 2, hop)):  # the same turn left and right keeps the stereo picture
        y[at:at + size] += np.fft.irfft(last * np.exp(1j * (k + 1) * step)[:, None], size, axis=0)[:len(y) - at] * \
            win[:len(y) - at]
    y = y[size // 2:size // 2 + n]
    return (y * np.sqrt((x[-size:] ** 2).mean() / ((y ** 2).mean() + 1e-12))).astype(np.float32)


# --- filters -------------------------------------------------------------------------------------

_SPIN = butter(4, 6000, "low", fs=SR, output="sos")


def sweep(x, points, kind):
    """High- or low-pass whose cutoff glides through (sample, Hz) points, with a little emphasis at
    the cutoff, as on a DJ mixer."""
    if not len(x):
        return x
    size = 2048
    at, hz = np.array([p[0] for p in points], float), np.array([p[1] for p in points], float)
    # where the filter is open the music is left as it is, so only the rest is worked on
    grid = np.arange(0, len(x) + size // 8, size // 8)
    fc = np.exp(np.interp(grid, at, np.log(hz)))
    busy = np.flatnonzero(fc > 25 if kind == "high" else fc < 18000)
    if not len(busy):
        return x.astype(np.float32)
    a, b = max(0, int(grid[busy[0]]) - 2 * size), min(len(x), int(grid[busy[-1]]) + 2 * size)
    a -= a % (size // 4)  # in step with the filter's frames, so that it does the same as on all of x
    if b - a < len(x):
        y, part = x.astype(np.float32), _sweep(x[a:b], at - a, hz, kind)
        ramp = np.linspace(0, 1, size, dtype=np.float32)[:, None]
        if a:
            part[:size] = y[a:a + size] * (1 - ramp) + part[:size] * ramp
        if b < len(x):
            part[-size:] = part[-size:] * (1 - ramp) + y[b - size:b] * ramp
        y[a:b] = part
        return y
    return _sweep(x, at, hz, kind)


def _sweep(x, at, hz, kind):
    size = 2048
    pad = np.pad(x, ((0, size), (0, 0)))
    f, t, z = stft(pad, SR, nperseg=size, noverlap=size * 3 // 4, axis=0)
    fc = np.exp(np.interp(t * SR, at, np.log(hz)))
    r = (np.maximum(f, 1)[:, None] / fc[None]).astype(np.float32)
    r4 = np.square(np.square(r))
    gain = r4 / (1 + r4) if kind == "high" else 1 / (1 + r4)
    gain = gain + 0.35 * np.exp(-np.square(np.log2(r) / 0.35))
    # fully open means untouched
    shut = np.clip(np.log2(fc / 25), 0, 1) if kind == "high" else np.clip(np.log2(18000 / fc), 0, 1)
    gain = 1 + (gain - 1) * shut
    _, y = istft(z * gain[:, None, :], SR, nperseg=size, noverlap=size * 3 // 4, time_axis=-1,
                 freq_axis=0)
    y = y.T if y.shape[0] == 2 and y.shape[1] != 2 else y
    return y[:len(x)].astype(np.float32)


@lru_cache(8)
def _band(lo, hi):
    return butter(2, (lo, hi), "band", fs=SR, output="sos")


def band(x, lo, hi):
    return sosfiltfilt(_band(lo, hi), x, axis=0).astype(np.float32) if len(x) > 100 else x


# --- space ---------------------------------------------------------------------------------------

def echo(x, delay, n, feedback=0.6):
    """The repeats only, n samples long: darker and thinner each time, bouncing left and right."""
    y = np.zeros((n, 2), np.float32)
    rep, k, d = band(x, 180, 7000), 1, max(1, int(delay))
    while k * d < n and feedback ** (k - 1) > 0.02:
        part = rep[:n - k * d]
        side = 0.3 if k % 2 else -0.3
        y[k * d:k * d + len(part)] += part * feedback ** (k - 1) * np.float32([1 - side, 1 + side])
        rep = band(rep, 180 + 60 * k, max(1800, 7000 - 1100 * k))
        k += 1
    return y


@lru_cache(8)
def _room(seconds):
    n = int(1.3 * seconds * SR)
    t = np.arange(n) / SR
    rng = np.random.default_rng(7)
    h = np.zeros((n, 2))
    for lo, hi, length in ((150, 700, 1.0), (700, 3000, 0.8), (3000, 9000, 0.45)):
        noise = sosfiltfilt(butter(2, (lo, hi), "band", fs=SR, output="sos"),
                            rng.normal(0, 1, (n, 2)), axis=0)
        h += noise * np.exp(-6.9 * t / (seconds * length))[:, None]
    h *= np.minimum(1, t / 0.012)[:, None]
    h = np.pad(h, ((int(0.015 * SR), 0), (0, 0)))
    power = np.abs(np.fft.rfft(h, axis=0)) ** 2
    f = np.fft.rfftfreq(len(h), 1 / SR)
    return h / np.sqrt(power[(f > 200) & (f < 3000)].mean())  # unity gain where the music is


def reverb(x, seconds, n):
    """The reverberation only, n samples long, about as loud as the input."""
    y = fftconvolve(x, _room(seconds), axes=0)[:n]
    return np.pad(y, ((0, n - len(y)), (0, 0))).astype(np.float32)


def swell(x, n, seconds=2.5):
    """The reverberation of x backwards: it rises out of nothing over n samples and stops dead. Its
    loudest quarter of a second is at 1 RMS."""
    y = reverb(x, seconds, n)[::-1] * np.minimum(1, np.arange(n) / (0.1 * n + 1))[:, None]
    k = min(n, SR // 4)
    return (y / np.sqrt((y[-k:] ** 2).mean() + 1e-12)).astype(np.float32)


# --- rhythm --------------------------------------------------------------------------------------

def roll_pattern(beats):
    """Slice lengths in beats: half the time in whole beats, a quarter in halves, a quarter in
    quarters."""
    whole = max(1, int(beats) // 2)
    rest = beats - whole
    halves = int(rest / 2 / 0.5) if rest > 1 else 1
    quarters = int(round((rest - halves * 0.5) / 0.25))
    return [1.0] * whole + [0.5] * halves + [0.25] * quarters


def roll(x, edges, rise=0.0):
    """Repeat the start of x once per slice between consecutive edges (samples), optionally climbing
    `rise` semitones."""
    edges = np.round(edges).astype(int) - int(round(edges[0]))
    y = np.zeros((edges[-1], 2), np.float32)
    fade = int(0.004 * SR)
    for a, b in zip(edges[:-1], edges[1:]):
        rate = 2 ** (rise * a / edges[-1] / 12)
        s = read_at(x, np.arange(b - a) * rate) if rise else x[:b - a].copy()
        k = min(fade, len(s) // 2)
        if k:
            if a:
                s[:k] *= np.linspace(0, 1, k, dtype=np.float32)[:, None]
            s[-k:] *= np.linspace(1, 0, k, dtype=np.float32)[:, None]
        y[a:a + len(s)] = s
    return y


def riser(n):
    """Noise that climbs in pitch and level, peaking at 1 RMS."""
    x = np.random.default_rng(3).normal(0, 1, (n, 2)).astype(np.float32)
    y = sweep(sweep(x, ((0, 300), (n, 5000)), "high"), ((0, 1500), (n, 12000)), "low")
    y *= (np.linspace(0, 1, n) ** 2)[:, None]
    return (y / np.sqrt((y[-SR // 4:] ** 2).mean() + 1e-12)).astype(np.float32)


def impact(n):
    """The crash after a riser: noise that falls in pitch and dies away, starting at 1 RMS."""
    x = np.random.default_rng(5).normal(0, 1, (n, 2)).astype(np.float32)
    y = sweep(x, ((0, 9000), (n, 500)), "low")
    y *= np.exp(-5 * np.arange(n) / n)[:, None] * np.minimum(1, (n - np.arange(n)) / (0.1 * n))[:, None]
    return (y / np.sqrt((y[:SR // 8] ** 2).mean() + 1e-12)).astype(np.float32)


def limit(x, ceiling=0.98):
    peak = np.abs(x).max(1)
    if not len(x) or peak.max() <= ceiling:
        return x
    need = np.minimum(1, ceiling / np.maximum(peak.astype(np.float64), 1e-9))

    def gain(seconds):
        w = 2 * int(seconds * SR) + 1
        return uniform_filter1d(minimum_filter1d(need, w), w)
    # A gain that follows every beat of a loud bass roughens held notes, so it moves slowly. Only at both
    # ends it is quick, because there the sound has to meet the recording.
    quick, at = gain(0.006), np.arange(len(x))
    g = quick + (gain(0.1) - quick) * np.clip(np.minimum(at, at[::-1]) / (0.2 * SR) - 0.1, 0, 1)
    return x * g[:, None].astype(np.float32)
