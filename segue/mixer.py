"""Choosing and rendering one transition.

A transition is a Splice: play the captured audio up to `src_out`, play `audio`, then carry on with
the captured audio from `src_in`.

Two songs whose tempos can be brought together are laid over each other on one shared beat, with the
tempo gliding from the first song's to the second's. The parts of both (drums, bass, vocals and the
rest, separated by AI when the PC is fast enough) are then handed over in one of several styles.
Songs that cannot share a beat change on the bar line, covered by an effect.

The capture arrives at normal speed, so overlapping two songs by eight seconds uses up eight
seconds of our head start. `budget` says how much may be spent. Loops cost nothing, and loops that
carry on after the first song has ended win time back.
"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfiltfilt

from . import SR
from . import effects as fx
from .analysis import harmony, level_db, solid_end
from .effects import limit

EFFECTS = {              # what can be switched off in Settings
    "parts": "Part swap", "filter": "Filter sweep", "echo": "Echo out", "build": "Loop build",
    "wash": "Reverb wash", "brake": "Tape stop", "key": "Key shift", "ride": "Tempo ride"}
MAX_STRETCH = 1.08       # tempo difference that any song can absorb
MAX_RIDE = 1.26          # with "Tempo ride": each song covers part of the distance
MAX_RIDE_MIX = 1.16      # the same when the songs could not be split into parts
MIN_CONFIDENCE = 0.45
CLASH = 0.05             # harmony() below this sounds wrong when chords overlap
MAX_PASSES = 2           # loops before the song moves on; with the real one, heard 3 times at most
A_WINDOW = 45.0          # seconds of the outgoing song to study
B_WINDOW = 26.0          # seconds of the incoming song to study
PAD = int(0.1 * SR)
_LOW = butter(2, 180, "low", fs=SR, output="sos")


@dataclass
class Splice:
    src_out: int
    audio: np.ndarray
    src_in: int
    kind: str            # a key of EFFECTS, or "blend", "fade", "join", "skip"
    detail: str = ""
    b_at: int = 0        # sample within `audio` at which the new song takes over

    @property
    def drain(self):
        """Head start used up, in samples. Negative when the transition gains some."""
        return self.src_in - self.src_out - len(self.audio)


@dataclass
class Pair:
    """The end of one song, the start of the next, and what is known about them."""
    timeline: object
    listener: object
    a_end: int
    b_start: int
    earliest: int
    budget: int
    floor_gap: int = 0
    max_blend: float = 24.0
    time_left: object = lambda s0: 1e9
    a_stems: tuple = None
    effects: tuple = tuple(EFFECTS)
    recent: tuple = ()       # styles used lately, newest first
    a_lo: int = 0
    a: np.ndarray = None
    b: np.ndarray = None
    ga: object = None
    gb: object = None
    solid: float = 0.0

    def study(self):
        tl = self.timeline
        self.a_lo = max(tl.tail, int(self.a_end - A_WINDOW * SR))
        self.a = tl.get(self.a_lo, self.a_end)
        self.b = tl.get(self.b_start, min(tl.head, self.b_start + int(B_WINDOW * SR)))
        self.ga = self.listener.beats(self.a) if len(self.a) > 8 * SR else None
        self.gb = self.listener.beats(self.b) if len(self.b) > 8 * SR else None
        self.solid = solid_end(self.a)
        return self

    def steady(self, grid):
        return grid is not None and grid.confidence >= MIN_CONFIDENCE

    def a_audio(self, lo, hi):
        """[lo, hi) of the outgoing song with nothing of what follows it."""
        x = self.timeline.get(lo, min(hi, self.a_end))
        return np.pad(x, ((0, hi - lo - len(x)), (0, 0)))

    def split(self, lo, hi, b_need):
        """Both songs as parts: A between two samples and the first b_need samples of B.

        (None, None) when there is no model or no time to run it.
        """
        L = self.listener
        if L.stem_model is None:
            return None, None
        ready = self.a_stems is not None and self.a_stems[0] <= lo and \
            min(hi, self.a_end) <= self.a_stems[0] + len(self.a_stems[1]["bass"])
        cost = (b_need + (0 if ready else hi - lo)) / SR / max(L.stem_speed, 1e-3)
        if cost * 1.3 + 5 > self.time_left(lo):  # 5 s: rendering the effects afterwards
            return None, None
        if ready:
            i = lo - self.a_stems[0]
            sa = {k: v[i:i + hi - lo] for k, v in self.a_stems[1].items()}
            sa = {k: np.pad(v, ((0, hi - lo - len(v)), (0, 0))) for k, v in sa.items()}
        else:
            sa = L.stems(self.a_audio(lo, hi))
        return sa, L.stems(self.b[:b_need]) if b_need else None

    def on(self, name):
        return name in self.effects

    def pick(self, scores):
        """Styles from most to least suitable. Recently used ones step back, so that a session does
        not repeat itself."""
        for i, name in enumerate(self.recent[:3]):
            if name in scores:
                scores[name] -= (0.45, 0.25, 0.12)[i]
        return sorted((k for k in scores if self.on(k)), key=lambda k: -scores[k])


def make_transition(timeline, listener, a_end, b_start, earliest, budget, **kw):
    """Plan and render the change from the song ending at a_end to the one starting at b_start.

    earliest   first sample of A that has not been played and may still be altered
    budget     samples of head start that may be spent
    floor_gap  samples by which the head start is below where it should be; asks for extra loops
    time_left  seconds until a transition starting at a given sample is needed
    a_stems    (first sample, parts) already separated from the end of A, if there was time
    effects    keys of EFFECTS that may be used
    recent     styles used lately, newest first
    Returns None when the best thing to do is leave the audio alone.
    """
    p = Pair(timeline, listener, int(a_end), int(b_start), int(earliest), int(budget), **kw).study()
    gb, ratio = _match(p)
    s = gb and _overlap(p, gb, ratio)
    return s or _change(p) or _fade(p)


def _match(p):
    """B's grid (as is, half or double time) whose tempo is closest to A's, if close enough."""
    ga, gb = p.ga, p.gb
    if not p.steady(ga) or not p.steady(gb) or ga.meter != gb.meter:
        return None, 0
    options = [g for g in (gb, gb.halved(), gb.doubled()) if len(g.times) >= 4]
    g = min(options, key=lambda g: abs(np.log(g.period / ga.period)))
    ratio = float(np.exp(abs(np.log(g.period / ga.period))))
    most = MAX_STRETCH if not p.on("ride") else \
        MAX_RIDE_MIX if p.listener.stem_model is None else MAX_RIDE
    return (g, ratio) if ratio <= most else (None, ratio)


# --- songs that share a beat ---------------------------------------------------------------------

@dataclass
class Layout:
    s0: int              # sample of A at which the overlap starts
    kx: int              # beat of A at which it ends
    bars: int
    loop: int            # bars per loop of B's opening, 0 for none
    passes: int
    k0: int              # B's first downbeat
    out: np.ndarray      # output time (s) of every beat until B is alone and at its own tempo
    lead_in: int         # beats spent on loops
    k_end: int           # beat of B at the end of `out`


def _layout(p, gb, ratio):
    """The longest overlap that the head start and the captured audio allow."""
    ga, m, have = p.ga, p.ga.meter, len(p.b) / SR
    bar = m * ga.period
    # first downbeat of B (a little slack, because the song may start right on it)
    k0 = int(np.ceil((gb.index(0.0) - 0.2 - gb.down) / m) * m + gb.down)
    d0 = max(0.0, float(gb.at(k0)))
    ends = []
    for t in (p.solid, len(p.a) / SR):
        k = int(np.floor((ga.index(t) + 0.35 - ga.down) / m) * m + ga.down)
        if k not in ends:
            ends.append(k)
    longest = 16 if ratio <= MAX_STRETCH else 8
    if p.listener.stem_model is None and \
            harmony(p.a[-20 * SR:], p.b[:20 * SR]).get(0, 1) < CLASH:
        longest = 4  # with separate parts, clashing chords can simply be kept apart
    lengths = [n for n in (16, 12, 8, 6, 4, 2) if n <= longest and n * bar <= p.max_blend]
    loops = [n for n in (8, 4, 2) if d0 + n * bar < have and level_db(
        p.b[int(d0 * SR):int((d0 + n * bar) * SR)], 0.5).mean() >= -42]  # too quiet to loop

    def beats_out(kx, n, lead_in):
        """The tempo glides from A's to B's own over the overlap."""
        out, total = [0.0], max(n * m, lead_in)
        for i in range(total):
            w = min(1.0, (i + 0.5) / (n * m))
            w = w * w * (3 - 2 * w)
            j = k0 + (i % (loop * m) if i < lead_in else i - lead_in)
            theirs = float(gb.at(j + 1) - gb.at(j))
            ours = float(ga.at(kx - n * m + i + 1) - ga.at(kx - n * m + i)) if i < n * m else theirs
            out.append(out[-1] + ours * (1 - w) + theirs * w)
        return np.array(out)

    # The longest overlap wins. Within one length, loop as little as the budget allows, unless the
    # head start needs rebuilding, when as many looped bars as possible come first.
    for n in lengths:
        looped = [(loop, c) for loop in loops for c in range(1, MAX_PASSES + 1) if loop * c <= n + 4]
        if p.floor_gap > 0:
            ways = sorted(looped, key=lambda w: (-w[0] * w[1], w[1]))
        else:
            ways = [(0, 0)] + sorted(looped, key=lambda w: (w[0] * w[1], w[1]))
        if p.floor_gap > 0 and n == 2:
            ways.append((0, 0))
        for loop, c in ways:
            for kx in ends:
                s0 = p.a_lo + int(round(float(ga.at(kx - n * m)) * SR))
                if s0 - PAD < max(p.earliest, p.a_lo):
                    continue
                lead_in = loop * c * m
                out = beats_out(kx, n, lead_in)
                k_end = k0 + len(out) - 1 - lead_in
                if float(gb.at(k_end)) + 0.5 > have:
                    continue
                if p.b_start + gb.at(k_end) * SR - s0 - out[-1] * SR <= p.budget:
                    return Layout(s0, kx, n, loop, c, k0, out, lead_in, k_end)
    return None


def _shift(fit):
    """Semitones by which to move the old song: only when it clearly helps."""
    if not fit or fit[0] >= 0.35:
        return 0
    best = max(fit, key=fit.get)
    return best if fit[best] > max(0.45, fit[0] + 0.3) else 0


class Desk:
    """The overlap on the mixing desk. Positions are bars from its start; `n` is where A is gone."""

    def __init__(self, p, gb, lay):
        ga, m = p.ga, p.ga.meter
        self.p, self.m, self.n = p, m, lay.bars
        self.beats = lay.out * SR
        self.body = int(round(self.beats[-1]))
        b_out = max(0, int(round(float(gb.at(lay.k_end)) * SR)))
        self.tail = min(4 * SR, len(p.b) - b_out - SR // 10)
        self.total = self.body + self.tail
        self.src_in = p.b_start + b_out + self.tail
        self.wet = np.zeros((self.total, 2), np.float32)
        self.rest = p.b[b_out:b_out + self.tail]
        # the moment before `rest`, to fade into it
        self.seam = p.b[max(0, b_out - int(0.03 * SR)):b_out]
        k_a = np.arange(lay.kx - self.n * m, lay.kx + 1)
        a_src = ga.at(k_a) * SR + p.a_lo
        lo, hi = lay.s0 - PAD, int(a_src[-1]) + PAD
        b_need = int(float(gb.at(lay.k0 + max(lay.loop * m, len(lay.out) - 1 - lay.lead_in))) * SR)
        sa, sb = p.split(lo, hi, min(len(p.b), b_need + PAD))
        self.ai = sa is not None
        self.shift, self.clash = 0, False
        if self.ai:
            self._harmony(sa, {k: v[int(max(0, gb.at(lay.k0)) * SR):] for k, v in sb.items()})
        else:
            sa, sb = {"mix": p.a_audio(lo, hi)}, {"mix": p.b[:b_need + PAD]}

        glide = np.clip(np.arange(len(k_a)) / (2 * m), 0, 1) * self.shift
        a_out = self.beats[:len(k_a)]
        self.a = {}
        for name, x in sa.items():
            y = np.zeros((self.total, 2), np.float32)
            if np.abs(x).max() > 1e-4:
                part = fx.render(x, a_src - lo, a_out, None if name == "drums" else glide,
                                 name == "other", 0.004 if name == "drums" else 0.012)
                y[:len(part)] = part
            self.a[name] = y
        self.b = {name: self._incoming(name, x, gb, lay) for name, x in sb.items()}
        if not self.ai:  # stand-ins for the parts: the bass, and everything above it
            for song in (self.a, self.b):
                x = song.pop("mix")
                song["bass"] = sosfiltfilt(_LOW, x, axis=0).astype(np.float32)
                song["other"] = x - song["bass"]
        self.loud = {id(song): self._levels(song) for song in (self.a, self.b)}

    def _incoming(self, name, x, gb, lay):
        """One part of B on the output's beat, with its opening looped. Looped passes carry no
        vocals, so no lyric is repeated."""
        y = np.zeros((self.body, 2), np.float32)
        if np.abs(x).max() < 1e-4:
            return np.pad(y, ((0, self.tail), (0, 0)))
        lb, edge = lay.loop * self.m, int(0.008 * SR)
        spans = [(i, i + lb, lay.k0) for i in range(0, lay.lead_in, lb)] if lb else []
        if name == "vocals":
            spans = []
        if len(lay.out) - 1 > lay.lead_in:
            spans.append((lay.lead_in, len(lay.out) - 1, lay.k0))
        for first, last, k in spans:
            src = np.maximum(gb.at(np.arange(k, k + last - first + 1)), 0) * SR
            piece = fx.render(x[:int(src[-1]) + PAD], src, self.beats[first:last + 1],
                              None, name == "other", 0.004 if name == "drums" else 0.012)
            at = int(round(self.beats[first]))
            piece = piece[:self.body - at]
            if first and name != "vocals":
                piece[:edge] *= np.linspace(0, 1, edge, dtype=np.float32)[:, None]
                y[at - edge:at] *= np.linspace(1, 0, edge, dtype=np.float32)[:, None]
            y[at:at + len(piece)] = piece
        return np.pad(y, ((0, self.tail), (0, 0)))

    def _harmony(self, sa, sb):
        """How well the chords of the two songs go together, and whether moving A by a semitone or
        two would help."""
        fit = harmony(sa["other"] + sa["bass"], sb["other"] + sb["bass"])
        if self.p.on("key") and self.n >= 4:
            self.shift = _shift(fit)
        self.clash = fit.get(self.shift, 1) < CLASH

    # -- helpers for the styles --
    def at(self, bar):
        """Output sample of a position in bars; past the end, at B's own tempo."""
        k, last = np.asarray(bar, float) * self.m, len(self.beats) - 1
        step = self.beats[-1] - self.beats[-2]
        return np.where(k <= last, np.interp(k, np.arange(last + 1), self.beats),
                        self.beats[-1] + (k - last) * step)

    def curve(self, *points):
        """A fader move through (bar, 0..1). Two faders moving opposite ways keep the level."""
        v = np.interp(np.arange(self.total), self.at([q[0] for q in points]), [q[1] for q in points])
        return np.sin(np.pi / 2 * v)[:, None].astype(np.float32)

    def sweep(self, x, points, kind):
        return fx.sweep(x, [(float(self.at(bar)), hz) for bar, hz in points], kind)

    def beat(self, bar):
        """Samples per beat around a position."""
        return float(self.at(bar + 1 / self.m) - self.at(bar))

    def _levels(self, song):
        edges = self.at(np.arange(self.n + 1)).astype(int)
        out = {k: np.array([10 * np.log10((x[a:b] ** 2).mean() + 1e-12)
                            for a, b in zip(edges[:-1], edges[1:])]) for k, x in song.items()}
        mix = sum(song.values())
        out["mix"] = np.array([10 * np.log10((mix[a:b] ** 2).mean() + 1e-12)
                               for a, b in zip(edges[:-1], edges[1:])])
        return out

    def plays(self, song, name, frm=0, to=None):
        """First bar in [frm, to) in which a part is really there, or None."""
        lv = self.loud[id(song)]
        if name not in lv:
            return None
        floor = max(-50, lv["mix"].max() - 24)
        for bar in range(int(frm), int(self.n if to is None else to)):
            if lv[name][bar] > floor:
                return bar
        return None

    def hand_over(self, name, bar, width):
        """Faders for one part: A's goes down as B's comes up, `width` bars long, on the first bar
        from `bar` on at which B has that part. Until then A's keeps playing."""
        k = self.plays(self.b, name, bar)
        if k is None:
            k, width = self.n, 1
        elif self.plays(self.a, name) is None:  # nothing to replace, so there is no need to wait
            k, width = max(1, self.plays(self.b, name)), 1
        return self.curve((k - width, 1), (k, 0)), self.curve((k - width, 0), (k, 1))

    def singers(self, latest=None):
        """(A's fader, B's fader, bar at which A stops). They never sing at the same time. A stops
        where the voice pauses, and its last words go into the echo."""
        if self.plays(self.a, "vocals") is None:
            return self.curve((0, 1), (self.n, 0)), self.curve((0, 0), (1, 1)), None
        x, lo, hi = self.a["vocals"], 0.3 * self.n, min(0.75 * self.n, latest or self.n)
        spots = np.arange(np.ceil(lo * self.m), np.floor(hi * self.m) + 1) / self.m
        level = [float((x[int(self.at(s - 0.5 / self.m)):int(self.at(s + 0.5 / self.m))] ** 2).mean())
                 for s in spots]
        out = float(spots[int(np.argmin(level))])
        return (self.curve((out - 0.1, 1), (out, 0)),
                self.curve((out + 0.25, 0), (out + 0.5, 1)), out)

    def throw(self, x, bar, length, level=0.8, feedback=0.6, beats=0.75):
        """Send the `length` bars of x before `bar` into an echo that repeats every `beats` beats."""
        a, b = int(max(0, self.at(bar - length))), int(self.at(bar))
        send = x[a:b].copy()
        ramp = min(len(send), int(0.02 * SR))
        send[:ramp] *= np.linspace(0, 1, ramp, dtype=np.float32)[:, None]
        send[-ramp:] *= np.linspace(1, 0, ramp, dtype=np.float32)[:, None]
        self.wet[a:] += level * fx.echo(send, beats * self.beat(bar), self.total - a, feedback)

    def splash(self, x, level, seconds=2.5):
        """Add the reverberation of x (already faded as wanted)."""
        self.wet += level * fx.reverb(x, seconds, self.total)

    def finish(self, a, b):
        """A, B and the effects together, ending on B exactly as it was captured."""
        k = len(self.seam)
        if k:
            r = np.linspace(0, 1, k, dtype=np.float32)[:, None]
            b[self.body - k:self.body] = b[self.body - k:self.body] * (1 - r) + self.seam * r
        b[self.body:] = self.rest
        end = np.ones(self.total, np.float32)
        end[-self.tail:] = np.cos(np.linspace(0, np.pi / 2, self.tail)) ** 2
        return limit(a + b + self.wet * end[:, None])


def _overlap(p, gb, ratio):
    lay = _layout(p, gb, ratio)
    if lay is None:
        return None
    d = Desk(p, gb, lay)
    n = d.n
    a_sings = d.plays(d.a, "vocals", max(0, n - max(1, n // 4) - 1)) is not None
    scores = {"filter": 0.8 - 0.4 * d.clash, "echo": 0.7 + 0.15 * a_sings + 0.1 * d.clash}
    if d.ai:
        scores["parts"] = 1.0
    if n >= 4:  # a build-up needs something to arrive at
        after = level_db(d.rest[:int(2 * d.m * gb.period * SR)], 0.5)
        jump = after.mean() - d.loud[id(d.b)]["mix"].mean() if len(after) else 0
        drums = d.plays(d.a, "drums" if d.ai else "other", n - 2) is not None
        scores["build"] = 0.55 + 0.5 * float(np.clip(jump / 6, 0, 1)) - 0.5 * (not drums)
    order = p.pick(scores)
    kind = order[0] if order else "blend"
    y = {"parts": _parts, "filter": _filter, "echo": _echo, "build": _build, "blend": _blend}[kind](d)
    detail = f"{EFFECTS.get(kind, 'Blend')}, {n} bars, {p.ga.bpm:.0f} to {gb.bpm:.0f} BPM"
    if d.shift:
        detail += f", key shifted {d.shift:+d}"
    if lay.loop:
        detail += f", {lay.loop}-bar intro played {lay.passes + 1}x"
    if not d.ai and p.listener.stem_model is not None:
        detail += ", no time to split the songs"
    return Splice(lay.s0, y, d.src_in, kind, detail, int(d.at(n / 2)))


def _blend(d):
    """No effects: highs cross gradually, bass swaps quickly at the midpoint."""
    n, a, b = d.n, d.a, d.b
    av, bv, _ = d.singers()
    down, up = d.curve((0.4 * n, 1), (n, 0)), d.curve((0, 0), (0.6 * n, 1))
    half = 0.5 / d.m
    ab, bb = d.curve((n / 2 - half, 1), (n / 2 + half, 0)), d.curve((n / 2 - half, 0), (n / 2 + half, 1))
    ya = a["bass"] * ab + a["other"] * down
    yb = b["bass"] * bb + b["other"] * up
    if d.ai:
        ya += a["drums"] * down + a["vocals"] * av
        yb += b["drums"] * up + b["vocals"] * bv
    return d.finish(ya, yb)


def _parts(d):
    """The new song takes over one part at a time: drums, then bass, then melody and voice."""
    n, a, b, beat = d.n, d.a, d.b, 1 / d.m
    start = min(2, n / 4) if d.shift else 0
    dr_a, dr_b = d.hand_over("drums", max(1, n // 4), beat)
    ba_a, ba_b = d.hand_over("bass", n // 2, beat)
    vo_a, vo_b, out = d.singers()
    if d.clash:
        ot_a, ot_b = d.hand_over("other", n // 2, beat)
    else:
        ot_a, ot_b = d.curve((n / 2, 1), (n, 0)), d.curve((start, 0), (n / 2, 1))
    other = d.sweep(a["other"], ((n / 2, 25), (n, 2500)), "high") * ot_a
    if out is not None:
        d.throw(a["vocals"], out, 2 * beat)
    d.splash(other * d.curve((0.6 * n, 0), (n - 0.5, 1), (n, 0)), 0.6)
    return d.finish(a["drums"] * dr_a + a["bass"] * ba_a + other + a["vocals"] * vo_a,
                    b["drums"] * dr_b + b["bass"] * ba_b + b["other"] * ot_b + b["vocals"] * vo_b)


def _filter(d):
    """The old song thins out from below while the new one opens up from underneath."""
    n, a, b, beat = d.n, d.a, d.b, 1 / d.m
    start = min(2, n / 4) if d.shift else 0
    vo_a, vo_b, out = d.singers()
    top_a = a["other"] + a.get("drums", 0)
    top_a = d.sweep(top_a + a["bass"] * d.curve((n / 2 - beat, 1), (n / 2, 0)),
                    ((n / 4, 25), (n / 2, 220), (n, 4500)), "high")
    top_a = top_a * d.curve((0.65 * n, 1), (n, 0))
    d.splash(top_a * d.curve((n / 2, 0), (0.85 * n, 1), (n, 0)), 0.7, 3)
    top_b = b["other"] * d.curve((start, 0), (start + n / 4, 1))
    if d.ai:
        top_b = top_b + b["drums"] * d.curve((start, 0), (n / 2 - beat, 0.7), (n / 2, 1))
    top_b = d.sweep(top_b, ((start, 260), (n / 2, 2500), (0.75 * n, 20000)), "low")
    _, ba_b = d.hand_over("bass", n // 2, beat)
    ya, yb = top_a, top_b + b["bass"] * ba_b
    if d.ai:
        ya = ya + a["vocals"] * vo_a
        yb = yb + b["vocals"] * vo_b
        if out is not None:
            d.throw(a["vocals"], out, 2 * beat)
    return d.finish(ya, yb)


def _echo(d):
    """The old song stops dead on a bar line and rings out in echoes over the new one."""
    n, a, b, beat = d.n, d.a, d.b, 1 / d.m
    start = min(2, n / 4) if d.shift else 0
    cut = n - max(1, n // 4)
    stop, go = d.curve((cut - 0.02, 1), (cut, 0)), d.curve((cut - 0.02, 0), (cut, 1))
    ba_a, ba_b = d.hand_over("bass", n // 2, beat)
    top_a = a["other"] + a.get("vocals", 0)
    drums_a = a.get("drums", 0 * a["other"])
    d.throw(top_a + 0.6 * drums_a, cut, 2 * beat, 0.9, 0.62)
    d.splash((top_a + 0.5 * drums_a) * d.curve((cut - 2 * beat, 0), (cut - beat, 1), (cut, 1),
                                               (cut + 0.01, 0)), 0.5, 2)
    top_b = b["other"] * (go if d.clash else d.curve((start, 0), (n / 2, 0.75), (cut, 1)))
    yb = top_b + b["bass"] * (go if d.clash else ba_b)
    if d.ai:
        yb = yb + b["vocals"] * go + b["drums"] * go
    return d.finish((top_a + drums_a) * stop + a["bass"] * (stop if d.clash else ba_a * stop), yb)


def _build(d):
    """The old song is caught in a loop that gets shorter and climbs, then the new one drops."""
    n, a, b, beat = d.n, d.a, d.b, 1 / d.m
    start = min(2, n / 4) if d.shift else 0
    r = 2 if n >= 8 or d.m == 3 else 1
    s = n - r
    vo_a, _, out = d.singers(s)
    until, drop = d.curve((s - 0.01, 1), (s, 0)), d.curve((n - 0.01, 0), (n, 1))
    ya = (a["other"] + a["bass"] + a.get("drums", 0)) * until
    if d.ai:
        ya = ya + a["vocals"] * vo_a * until
        if out is not None:
            d.throw(a["vocals"], out, 2 * beat)
    lo, hi = int(d.at(s)), int(d.at(n))
    edges = d.at(s + np.concatenate([[0], np.cumsum(fx.roll_pattern(r * d.m))]) / d.m)
    source = a["other"] + a.get("drums", 0) + 0.7 * a["bass"]
    rolled = np.zeros_like(ya)
    x = fx.roll(source[lo:hi + SR], edges, rise=4)
    rolled[lo:lo + len(x)] = x
    ya += _tension(d, rolled, lo, hi, float(np.sqrt((source[lo:hi] ** 2).mean())))
    quiet = d.sweep(b["other"], ((start, 300), (s, 1500)), "low")
    level = 0 if d.clash else 0.6
    yb = quiet * d.curve((start, 0), (s, level), (n - beat, 0.3 * level), (n - beat / 2, 0)) * (
        1 - drop) + sum(b.values()) * drop
    return d.finish(ya, yb)


def _tension(d, rolled, lo, hi, loudness):
    """Filter, reverb and rising noise over a roll between two samples, with a breath at the end."""
    y = rolled.copy()
    y[lo:hi] = fx.sweep(rolled[lo:hi], ((0, 40), (hi - lo, 900)), "high")
    # the filter takes level away just when it should be building, so put it back
    w = SR // 4
    now = np.sqrt(uniform_filter1d((y[lo:hi] ** 2).mean(1), 2 * w, mode="nearest"))
    want = loudness * np.linspace(0.9, 1.0, hi - lo)
    y[lo:hi] *= np.clip(want / (now + 1e-6), 1, 5)[:, None].astype(np.float32)
    ramp = np.zeros((len(y), 1), np.float32)
    ramp[lo:hi, 0] = np.linspace(0, 1, hi - lo)
    d.splash(y * ramp, 0.6, 2)
    noise = fx.riser(hi - lo) * loudness * 0.35
    y[lo:hi] += noise
    breath = int(0.08 * SR)
    y[hi - breath:hi] *= np.linspace(1, 0, breath, dtype=np.float32)[:, None] ** 2
    return y


# --- songs that cannot share a beat --------------------------------------------------------------

class Rack:
    """Just enough of a Desk for effects outside a shared beat."""
    splash = Desk.splash

    def __init__(self, total):
        self.total = total
        self.wet = np.zeros((total, 2), np.float32)


def _change(p):
    """Change on the bar line, covered by an effect."""
    ga, gb = p.ga if p.steady(p.ga) else None, p.gb if p.steady(p.gb) else None
    if len(p.b) < 8 * SR:
        return None
    lv = level_db(p.b, 0.5)
    first = float(gb.at(int(np.ceil((gb.index(0.0) - 0.2 - gb.down) / gb.meter) * gb.meter +
                            gb.down))) if gb else 0.0
    d0 = int(max(0.0, first) * SR)
    opening = lv[int(d0 / SR * 2):][:8].mean()
    punch = 1 - float(np.clip((np.percentile(lv, 80) - opening) / 12, 0, 1))
    fades = len(p.a) / SR - p.solid > 3
    scores = {"wash": 0.55 + 0.4 * (1 - punch) + 0.15 * fades + 0.3 * (ga is None),
              "echo": 0.75 if ga else 0.45}
    if ga:
        scores["build"] = 0.55 + 0.4 * punch
        scores["brake"] = 0.45 + 0.25 * punch
    for kind in p.pick(scores):
        s = _wash(p) if kind == "wash" else _hit(p, kind, ga, gb, d0)
        if s:
            return s
    return None


def _hit(p, kind, ga, gb, d0):
    """Echo out, loop build or tape stop, with B's first downbeat landing right after it."""
    per_a = ga.period if ga else 0.5
    per_b = gb.period if gb else per_a
    m = ga.meter if ga else 4
    tail = min(6 * SR, len(p.b) - d0 - SR // 10)
    ends = []
    for t in (p.solid, len(p.a) / SR):
        if ga:
            t = float(ga.at(np.floor((ga.index(t) + 0.35 - ga.down) / m) * m + ga.down))
        ends.append(p.a_lo + int(t * SR))
    bar = int(m * per_a * SR)
    pattern = fx.roll_pattern(2 * m)
    # the roll's tempo leads into the new one, unless that is too far away
    goal = per_b if 0.6 < per_b / per_a < 1.65 else per_a
    done = (np.concatenate([[0], np.cumsum(pattern)[:-1]]) + np.array(pattern) / 2) / (2 * m)
    steps = np.array(pattern) * (per_a * (1 - done) + goal * done) * SR
    edges = np.concatenate([[0], np.cumsum(steps)])
    stop = int(np.clip(2 * per_a, 0.7, 1.4) * SR)
    for end in ends:
        for hold in ((1, 2, 0) if p.floor_gap > 0 else (0, 1, 2)):  # repeats of A's last two bars
            keep = 2 * bar
            s0 = end - keep
            if s0 - PAD < max(p.earliest, p.a_lo) or (hold and not ga):
                continue
            length = keep + hold * keep
            if kind == "build":
                length += int(edges[-1]) - bar
            elif kind == "brake":
                length += stop // 2 + int(0.1 * SR)
            if p.b_start + d0 - s0 - length <= p.budget:
                break
        else:
            continue
        break
    else:
        return None
    sa, _ = p.split(s0 - PAD, end + PAD, 0)
    full = p.a_audio(s0, end)
    band = full - sa["vocals"][PAD:PAD + len(full)] if sa else full  # never repeat a lyric
    fade = int(0.006 * SR)

    def join(parts):
        out = parts[0].copy()
        for x in parts[1:]:
            x = x.copy()
            x[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)[:, None]
            out[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)[:, None]
            out = np.concatenate([out, x])
        return out
    a = join([full] + [band] * hold) if hold else full
    last = band if hold else full
    r_len = 0
    if kind == "build":
        r_len = int(round(edges[-1]))
        source = band[-bar:] - (sa["bass"][PAD:PAD + len(full)][-bar:] * 0.3 if sa else 0)
        a = join([a[:-bar], fx.roll(source, edges, rise=4)])
    elif kind == "brake":
        half = stop // 2
        a = np.concatenate([a[:-half], fx.brake(last[-half:], stop), np.zeros((int(0.1 * SR), 2))])
    n = len(a)
    d = Rack(n + tail)
    dry = np.zeros((d.total, 2), np.float32)
    dry[:n] = a
    beat = int(per_a * SR)
    if kind == "build":
        dry = _tension(d, dry, n - r_len, n, float(np.sqrt((source ** 2).mean())))
    elif kind == "echo":
        dry[:n] = fx.sweep(dry[:n], ((n - bar, 25), (n, 380)), "high")
        send = dry[n - 2 * beat:n] * np.linspace(0, 1, 2 * beat, dtype=np.float32)[:, None]
        k = min(fade, len(send))
        send[-k:] *= np.linspace(1, 0, k, dtype=np.float32)[:, None]
        dry[n - fade:n] *= np.linspace(1, 0, fade, dtype=np.float32)[:, None]
        # timed to the new song, so the repeats land on its beat
        d.wet[n - 2 * beat:] += 0.9 * fx.echo(send, 0.75 * per_b * SR, tail + 2 * beat, 0.62)
        wide = np.zeros_like(dry)
        wide[n - 2 * beat:n] = send
        d.splash(wide, 0.35, 2)
    else:
        d.splash(np.pad(dry[:n - stop // 2], ((0, d.total - n + stop // 2), (0, 0))) *
                 np.clip((np.arange(d.total) - n + bar) / bar, 0, 1)[:, None].astype(np.float32), 0.35, 1.8)
    y = _with_new_song(p, d, dry, n, d0, tail)
    what = {"echo": "Echo out", "build": "Loop build", "brake": "Tape stop"}[kind]
    detail = what + (f", {ga.bpm:.0f} to {gb.bpm:.0f} BPM" if ga and gb else "")
    if hold:
        detail += f", last 2 bars played {hold + 1}x"
    return Splice(s0, y, p.b_start + d0 + tail, kind, detail, n)


def _with_new_song(p, d, dry, at, d0, tail):
    """Put B's first downbeat at `at`, with whatever leads up to it underneath the old song."""
    pick = min(d0, at)
    b = np.zeros((d.total, 2), np.float32)
    b[at - pick:at + tail] = p.b[d0 - pick:d0 + tail]
    if pick:
        b[at - pick:at] *= 0.8 * np.minimum(1, np.linspace(0, 2, pick, dtype=np.float32))[:, None]
    end = np.ones(d.total, np.float32)
    end[-tail:] = np.cos(np.linspace(0, np.pi / 2, tail)) ** 2
    y = limit(dry + b + d.wet * end[:, None])
    y[-SR // 10:] = b[-SR // 10:]
    return y


def _wash(p):
    """The old song dissolves into a long reverb and the new one rises out of it."""
    for t in (p.solid, len(p.a) / SR):
        end = p.a_lo + int(t * SR)
        for over in (4.0, 2.5, 1.5, 0.5):
            pre, over = int(5 * SR), int(over * SR)
            s0 = end - pre
            if s0 - PAD >= max(p.earliest, p.a_lo) and p.b_start + over - end <= p.budget and \
                    len(p.b) > over + 7 * SR:
                break
        else:
            continue
        break
    else:
        return None
    tail = 6 * SR
    need = min(len(p.b), over + 8 * SR)
    sa, sb = p.split(s0 - PAD, end + PAD, need)
    total = pre + tail
    d = Rack(total)
    t = np.arange(total) / SR - 5.0  # 0 where the old song ends

    def fader(*pts):
        v = np.interp(t, [q[0] for q in pts], [q[1] for q in pts])
        return np.sin(np.pi / 2 * v)[:, None].astype(np.float32)
    dry = np.zeros((total, 2), np.float32)
    shift = 0
    if sa:  # drums would only smear, so they fade first and stay out of the reverb
        if p.on("key"):
            shift = _shift(harmony(sa["other"] + sa["bass"], sb["other"] + sb["bass"]))
        tonal = sa["other"] + sa["vocals"]
        marks = np.array([0, 1, 3, 5]) * SR
        tonal = fx.render(tonal, marks + PAD, marks, np.array([0, 0, 1, 1]) * shift, True)
        dry[:pre] = tonal
        rhythm = np.zeros_like(dry)
        rhythm[:pre] = (sa["drums"] + sa["bass"])[PAD:PAD + pre]
        old = dry * fader((-3, 1), (0, 0)) + rhythm * fader((-3.5, 1), (-1.5, 0))
    else:
        dry[:pre] = p.a_audio(s0, end)
        old = dry * fader((-3, 1), (0, 0))
    d.splash(dry * fader((-4.5, 0), (-2, 1), (-0.05, 1), (0, 0)), 0.9, 5)
    b = np.zeros((total, 2), np.float32)
    b[pre - over:] = p.b[:over + tail]
    lift = over / SR
    new = fx.sweep(b, ((pre - over, 350), (pre, 25)), "high") * fader((-lift, 0), (0, 1))
    new[pre + SR // 2:] = b[pre + SR // 2:]
    end_f = np.ones(total, np.float32)
    end_f[-tail:] = np.cos(np.linspace(0, np.pi / 2, tail)) ** 2
    y = limit(old + new + d.wet * end_f[:, None])
    y[-SR // 10:] = b[-SR // 10:]
    detail = f"Reverb wash, {(over + tail) / SR:.0f} s"
    if shift:
        detail += f", key shifted {shift:+d}"
    return Splice(s0, y, p.b_start + over + tail, "wash", detail, pre)


# --- nothing else fits ---------------------------------------------------------------------------

def crossfade(a, b):
    """Highs cross gradually, bass swaps quickly at the midpoint."""
    n = len(a)
    u = np.arange(n) / n

    def up(v):
        return np.sin(np.pi / 2 * np.clip(v, 0, 1))[:, None].astype(np.float32)
    al, bl = sosfiltfilt(_LOW, a, axis=0), sosfiltfilt(_LOW, b, axis=0)
    s = (u - 0.375) / 0.25
    y = (a - al) * up((1 - u) / 0.6) + (b - bl) * up(u / 0.6) + al * up(1 - s) + bl * up(s)
    return y.astype(np.float32)


def _fade(p):
    """A short crossfade that never lets two different tempos run together for long."""
    gap = p.b_start - p.a_end
    for t in (p.solid, len(p.a) / SR):
        out = p.a_lo + int(t * SR)
        for sec in (5.0, 3.5, 2.0):
            n = int(sec * SR)
            if out - n < p.earliest or len(p.b) < 2 * n or p.b_start - out + n > p.budget:
                continue
            y = limit(crossfade(p.timeline.get(out - n, out), p.b[:n]))
            return Splice(out - n, y, p.b_start + n, "fade", f"{sec:g} s crossfade", n // 2)
    if 0 < gap <= p.budget and p.a_end > p.earliest:
        return Splice(p.a_end, np.zeros((0, 2), np.float32), p.b_start, "join", "gap removed")
    return None
