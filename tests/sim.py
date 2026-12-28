"""Synthetic songs with known beats, and a virtual-time run of the engine."""
import numpy as np
from scipy.signal import butter, sosfiltfilt

from segue import SR
from segue.engine import Engine

PROG = [0, 5, 3, 4]


def song(bpm, bars=48, root=45, chan=None, ending="cold", intro_bars=0, lead_in=0.0, seed=0,
         minor=False, meter=4, drums=(0, 999), snare=0.12):
    """Returns (audio, beat times in samples). chan 0/1 puts the song in one stereo channel. `drums`
    are the first bar with drums and the first one without them again, `snare` is how loud they are."""
    rng = np.random.default_rng(seed)
    beat = 60 / bpm
    n = int((bars * meter * beat + lead_in + 0.5) * SR)
    y = np.zeros(n)
    t_kick = np.arange(int(0.18 * SR)) / SR
    kick = np.sin(2 * np.pi * (45 * t_kick + 8 * (1 - np.exp(-t_kick * 40)))) * np.exp(-t_kick * 18)
    t_hat = np.arange(int(0.05 * SR)) / SR
    beats = []

    def add(at, x, g):
        i = int(at * SR)
        k = min(len(x), n - i)
        if k > 0:
            y[i:i + k] += g * x[:k]
    scale = [0, 2, 3, 5, 7, 8, 10] if minor else [0, 2, 4, 5, 7, 9, 11]
    for bar in range(bars):
        deg = PROG[bar % 4]
        for b in range(meter):
            at = lead_in + (bar * meter + b) * beat
            beats.append(at * SR)
            if not drums[0] <= bar < drums[1]:
                continue
            add(at, kick, 0.55 if b == 0 else 0.4)
            if b % 2 and bar >= intro_bars:
                add(at, rng.normal(0, 1, int(0.12 * SR)) *
                    np.exp(-np.arange(int(0.12 * SR)) / SR * 30), snare)
            for h in (0, 0.5):
                add(at + h * beat, rng.normal(0, 1, len(t_hat)) * np.exp(-t_hat * 90), snare / 2)
        dur = np.arange(int(meter * beat * SR)) / SR
        env = np.minimum(1, dur * 50) * np.exp(-dur * 0.6)
        for j in (0, 2, 4):
            idx = deg + j
            f = 440 * 2 ** ((root + 12 + scale[idx % 7] + 12 * (idx // 7) - 69) / 12)
            add(lead_in + bar * meter * beat,
                sum(np.sin(2 * np.pi * f * h * dur) / h for h in (1, 2, 3)) * env, 0.05)
        f = 440 * 2 ** ((root - 12 + scale[deg] - 69) / 12)
        add(lead_in + bar * meter * beat, np.sin(2 * np.pi * f * dur) * env, 0.15)
    if ending == "fade":
        k = int(12 * SR)
        y[-k:] *= np.linspace(1, 0, k) ** 2
    y = (0.7 * y / np.abs(y).max()).astype(np.float32)
    st = np.zeros((n, 2), np.float32)
    if chan is None:
        st[:] = y[:, None]
    else:
        st[:, chan] = y
    return st, np.array(beats)


def ambient(seconds=60, chan=None, seed=1):
    """A song with no beat."""
    t = np.arange(int(seconds * SR)) / SR
    y = sum(np.sin(2 * np.pi * f * t + i) * (0.6 + 0.4 * np.sin(2 * np.pi * t / (7 + i)))
            for i, f in enumerate((220, 277.2, 329.6, 440))) * 0.08
    y *= np.minimum(1, t / 3) * np.minimum(1, (t[-1] - t) / 6)
    st = np.zeros((len(t), 2), np.float32)
    st[:, slice(None) if chan is None else chan] = y[:, None] if chan is None else y
    return st.astype(np.float32), np.array([])


class Sim:
    """Plays songs into an Engine as the Windows app would, without waiting for real time."""

    def __init__(self, listener, songs, gap=1.2, lead=60, event_delay=0.4, compute=3.0, names=None,
                 albums=None, **kw):
        self.e = Engine(listener, lead=lead, **kw)
        self.out, self.leads = [], []
        self.block = SR // 10
        parts, self.events, at = [], [], 0
        for i, (x, _) in enumerate(songs):
            self.events.append((at + int((event_delay if i else 0) * SR), names[i] if names else
                                f"Song {i}", albums[i] if albums else f"Album {i}"))
            parts += [x, np.zeros((int(gap * SR), 2), np.float32)]
            at += len(x) + int(gap * SR)
        self.src = np.concatenate(parts)
        self.t = 0
        self.compute = compute
        self.play = True

    def step(self, feed=True):
        if feed and self.t < len(self.src):
            while self.events and self.events[0][0] <= self.t:
                _, name, album = self.events.pop(0)
                self.e.track(name, "Artist", album)
            self.e.feed(self.src[self.t:self.t + self.block])
            self.t += self.block
            if self.t >= len(self.src):
                self.e.finish()
        self.out.append(self.e.read(self.block))
        self.leads.append(self.e.lead / SR)
        self.e.tick()

    def run(self, seconds=None):
        steps = int(seconds * 10) if seconds else 10 ** 9
        for _ in range(steps):
            self.step()
            if self.t >= len(self.src) and self.e.lead <= 0:
                break
        return np.concatenate(self.out)


_HIGH = butter(4, 6000, "high", fs=SR, output="sos")


def attacks(x, near, reach=0.06):
    """Offset in ms of the hi-hat attack closest to each position in `near` (samples).

    Listens above 6 kHz only: a kick detector is fooled by bass notes in the same range.
    """
    e = np.convolve(np.abs(sosfiltfilt(_HIGH, x)), np.ones(48) / 48, "same")
    r = int(reach * SR)
    out = []
    for t in near:
        w = e[max(0, int(t) - r):int(t) + r]
        out.append((max(0, int(t) - r) + np.argmax(w > 0.35 * w.max()) - t) / SR * 1000)
    return np.array(out)


def edm(bpm, intro=16, build=8, drop=16, root=45, seed=0, chan=None, times=1, half=()):
    """A dance track: an intro without bass, a build-up with a snare roll and a beat of silence, and a
    drop, `times` over. The drops numbered in `half` are in half time, as in dubstep, and the others have a
    kick on every beat. Returns (audio, samples at which the drops start)."""
    rng = np.random.default_rng(seed)
    beat, m = 60 / bpm, 4
    n = int((times * (intro + build + drop) * m * beat + 0.5) * SR)
    y, drops = np.zeros(n), []
    t = np.arange(int(0.18 * SR)) / SR
    kick = np.sin(2 * np.pi * (48 * t + 8 * (1 - np.exp(-t * 40)))) * np.exp(-t * 14)
    t = np.arange(int(0.1 * SR)) / SR

    def noise(decay):
        return rng.normal(0, 1, len(t)) * np.exp(-t * decay)

    def add(at, x, g):
        i = int(at * SR)
        k = min(len(x), n - i)
        if k > 0:
            y[i:i + k] += g * x[:k]
    for bar in range(times * (intro + build + drop)):
        at, k = bar * m * beat, bar % (intro + build + drop)
        building, dropped = intro <= k < intro + build, k >= intro + build
        if k == intro + build:
            drops.append(at * SR)
        d = np.arange(int(m * beat * SR)) / SR
        for j, s in enumerate((0, 4, 7)):
            f = 440 * 2 ** ((root + 12 + PROG[bar % 4] + s - 69) / 12)
            add(at, np.sin(2 * np.pi * f * d) + 0.5 * np.sin(4 * np.pi * f * d), 0.05)
        for b in range(m):
            for h in (0, 0.5):
                add(at + (b + h) * beat, noise(90), 0.05)
            if k < intro:
                add(at + b * beat, noise(40), 0.10)
            if building and not (k == intro + build - 1 and b == m - 1):
                rolls = 1 if k < intro + build // 2 else 2 if k < intro + build - 2 else 4
                for r in range(rolls):
                    add(at + (b + r / rolls) * beat, noise(35), 0.10 + 0.10 * (k - intro) / build)
            if dropped and bar // (intro + build + drop) in half:
                if b == 0:
                    e = np.arange(int(m * beat * SR)) / SR
                    add(at, np.sin(2 * np.pi * 55 * e), 0.3)
                    add(at, kick, 0.55)
                    add(at + 2.5 * beat, kick, 0.55)
                    add(at + 2 * beat, noise(30), 0.4)
            elif dropped:
                add(at + b * beat, kick, 0.55)
                e = np.arange(int(beat * 0.5 * SR)) / SR
                add(at + (b + 0.5) * beat, np.sin(2 * np.pi * 55 * e), 0.35)
                if b % 2:
                    add(at + b * beat, noise(30), 0.25)
        if k == intro + build - 1:  # the breath before the drop
            i = int((at + (m - 1) * beat) * SR)
            y[i:int((at + m * beat) * SR)] *= 0.05
    y = (0.7 * y / np.abs(y).max()).astype(np.float32)
    st = np.zeros((n, 2), np.float32)
    st[:, slice(None) if chan is None else chan] = y[:, None] if chan is None else y
    return st, np.array(drops)
