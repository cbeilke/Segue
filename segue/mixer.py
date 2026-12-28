"""Choosing and rendering one transition.

A transition is a Splice: play the captured audio up to `src_out`, play `audio`, then carry on with
the captured audio from `src_in`.

Two songs whose tempos can be brought together are laid over each other on one shared beat, with the
tempo gliding from the first song's to the second's. The parts of both (drums, bass, vocals and the
rest, separated by AI when the PC is fast enough) are then handed over in one of several styles.
Songs that cannot share a beat change on the bar line, covered by an effect.

The capture arrives at normal speed, so overlapping two songs by eight seconds uses up eight
seconds of our head start. `budget` says how much may be spent. Loops cost nothing, and loops that
carry on after the first song has ended win time back. Long overlaps come from the first song's
drums and bass, which play on in a loop under the second song once the rest of the first has ended.
"""
import itertools
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfilt, sosfiltfilt

from . import SR
from . import effects as fx
from .analysis import applause, choppiness, chroma, drum_lag, harmony, level_db, solid_end
from .effects import limit

EFFECTS = {              # what can be switched off in Settings
    "parts": "Part Swap", "filter": "Filter Sweep", "swap": "Bass Swap", "chop": "Beat Chop",
    "echo": "Echo Out", "build": "Loop Build", "riser": "Riser", "spin": "Backspin",
    "wash": "Reverb Wash", "brake": "Tape Stop",
    "dive": "Low-Pass Dive", "jet": "Flanger", "gate": "Gate", "half": "Half-Time",
    "breakdown": "Breakdown", "phone": "Telephone", "scratch": "Scratch",
    "reverse": "Reverse Swell", "wind": "Wind-Up", "freeze": "Freeze",
    "key": "Key Shift", "ride": "Tempo Ride"}
# Styles for songs on one beat: a start value, and what each trait of the pair (Desk.traits) adds to it.
# The start values are set so that each style wins about as often as a DJ would use it. On 107 pairs of
# real songs (a0.19, eight styles): parts 23 %, filter 18, swap 14, riser 12, chop 9, build 8, echo 8, spin 5.
# With fifteen styles the kinds of music differ more. On those pairs: swap 17 %, filter 13, chop 11, riser 10,
# build 8, parts 7, gate 7, scratch 5, jet 4, spin 4, dive 4, breakdown 3, phone 3, half 2, echo 2. On 89 pairs
# from a bass music station: parts 25 %, filter 11, echo 10, breakdown 10, dive 8, phone 6, scratch 6, half 6,
# riser 4, jet 4, build 3, spin 3, chop 2, swap 1. tests/real_traits.json holds what was measured on both
# (numbers only, nothing of the songs). Where B's beat has no moment to hit (`hit` 0, in 4 of 10 overlaps of
# Listen first), flangers used to win 65 % and 42 % of the two groups; since a0.24 it is 22 and 25 %.
SUITS = {
    "parts": (0.55, dict(tune=0.25, sings=0.2, busy=-0.15, fit=0.1)),          # a melody over the old beat
    "filter": (0.68, dict(fit=0.45, lift=-0.2, entry=-0.1, soft=0.1)),         # chords that go together
    "swap": (0.56, dict(alike=0.35, busy=0.3, fit=0.1, clash=-0.5, far=-0.1)),  # two beats of one kind
    "chop": (0.75, dict(busy=0.35, alike=-0.25, sings=-0.2, soft=-0.25, clash=-0.5, hit=0.3, choppy=0.25)),
    "echo": (0.50, dict(soft=0.35, clash=0.3, fit=-0.15, entry=0.1)),          # the new song is quieter
    "build": (0.38, dict(grow=0.35, lift=0.2, tune=-0.15, sings=0.1, hit=0.3)),  # it is about to get bigger
    "riser": (0.37, dict(lift=0.35, entry=0.2, grow=0.1, hit=0.3)),            # its beat comes in with force
    "spin": (0.63, dict(far=0.35, fit=-0.25, alike=-0.1, soft=-0.2, hit=0.3)),  # they have little in common
    "dive": (0.64, dict(tune=0.25, fit=0.2, busy=-0.2, soft=0.1, hit=-0.1)),   # a melody to sink away under
    "jet": (0.63, dict(alike=0.2, tune=0.2, busy=0.1, fit=0.1, hit=-0.1, clash=-0.3)),  # no moment to work towards
    "gate": (0.58, dict(lift=0.25, entry=0.2, sings=-0.15, alike=-0.1, hit=0.3)),
    "half": (0.32, dict(far=0.45, grow=0.15, soft=-0.2, hit=0.3)),              # hides a change of tempo
    "breakdown": (0.26, dict(tune=0.25, lift=0.25, entry=0.15, sings=0.1, busy=-0.2, hit=0.3)),  # melodies fill the gap
    "phone": (0.57, dict(entry=0.25, lift=0.15, clash=0.1, fit=-0.15, sings=-0.2, hit=0.3)),
    "scratch": (0.35, dict(busy=0.3, entry=0.2, alike=-0.15, fit=-0.1, sings=0.1, hit=0.3))}
# These keep the new song back until its beat hits, unless its chords can be heard under the old song.
LOW_START = 15     # decibels below its own level at which a new song starts to climb in
CLIMB = 8          # bars that this takes at most
# Decibels, against the old song, from which on a voice or melody of the new song is loud where it enters, and at
# which it has to climb in all the way from LOW_START. A softer one comes in as it is, and that is most of them.
BURSTS = {"vocals": (-11, -4), "other": (-7, -2)}
WAITING = ("echo", "build", "riser", "spin", "gate", "half", "breakdown", "phone", "scratch")
OLD_BEAT = ("swap", "chop", "build", "riser", "spin", "gate", "half", "breakdown", "phone", "scratch")
BEAT_ONLY = ("swap", "chop", "breakdown")  # there is nothing to them when the old song has no beat left
BEAT = 24          # decibels below the old song's fullest bar from which on its drums are no beat any more
LEVEL_BY = 6       # decibels by which a beat chop brings the two beats closer together
MATCH = 9          # and by which they may differ before that, or it cuts between a beat and next to nothing
# The same for the two that cover a change between songs without a shared beat. Neither is the favorite:
# melodies and voices dissolve well, and a beat that is stopped dead makes room for any other.
LEVEL = {
    "wash": (0.67, dict(driven=-0.3, soft=0.35, fades=0.15)),
    "spin": (0.33, dict(driven=0.3, soft=0.35, apart=0.15, quiet=-0.3)),
    "reverse": (0.84, dict(punch=0.3, driven=-0.3, quiet=-0.3)),               # a swell needs a hit to end on
    "wind": (0.72, dict(faster=0.45, punch=0.2, quiet=-0.3)),                   # the new song is the faster one
    "freeze": (0.99, dict(driven=-0.35, fades=-0.1, soft=0.2))}                # a chord to hold, not a beat
# A style is never used twice in a row, and counts for less if it was used 2, 3 or 4 mixes ago: without that, two
# styles that suit a playlist take turns. On the 196 measured pairs, put in order so that like follows like,
# A-B-A-B came up in 3 % of all mixes without any rule, in 10 % with the first rule alone, and in 0.3 % with both.
COOL = {2: 0.12, 3: 0.06, 4: 0.03}
MAX_STRETCH = 1.08       # tempo difference that any song can absorb
MAX_RIDE = 1.26          # with "Tempo ride": each song covers part of the distance
MAX_RIDE_MIX = 1.16      # the same when the songs could not be split into parts
MAX_RIDE_LOOP = 1.45     # when only the old song has to cover it, before the new one enters
MAX_RUSH = 1.36          # the same when that makes it faster, which sounds hurried sooner
CLEAR = 0.9              # confidence that a part of a song needs when the whole has no steady beat
MIN_CONFIDENCE = 0.45
CLASH = 0.05             # harmony() below this sounds wrong when chords overlap
MAX_PASSES = 2           # loops before the song moves on; with the real one, heard 3 times at most
SIZES = 24, 16, 12, 8, 6  # bars that an overlap may last, longest first
# How much it counts for the length of a mix that a part of the new song comes in
COMES = {"drums": 1.0, "bass": 0.8, "vocals": 0.6, "other": 0.25}
EVENT = 0.6              # so much of it at once is a good place for a mix to end
ENOUGH = 7.5             # seconds of overlap worth having without looping the new song's opening
A_WINDOW = 45.0          # seconds of the outgoing song to study
B_WINDOW = 26.0          # seconds of the incoming song to study
LONGEST_LOOP = 8.2       # seconds of the old song's beat to loop; more sounds like it starts again
THIN = 6           # decibels, by ear, by which the end of a song is thinner than the song: not worth repeating
LEFT_OUT = 4.0     # seconds of a soft end of a song that an effect may cut off. A longer one is played
PAUSE = 9          # decibels by which a voice gets softer where it pauses
DYING = 10         # decibels below itself from which on a long soft end is as good as over: the new song comes in there
UNDER = 5.6        # seconds that the rest of such an end, or applause, goes on under the new song at most
FAINT = 16         # decibels below the old song, by ear, from which on a held chord is not worth it
FREE = 8.0         # seconds at the end of the old song that are looked at for a beat of their own
PAD = int(0.1 * SR)
DESK = {"other": "melody", "vocals": "voice"}  # what the log calls these parts
_LOW = butter(2, 180, "low", fs=SR, output="sos")
_THIN = butter(2, 1500, "low", fs=SR, output="sos")
_HATS = butter(4, 5000, "low", fs=SR, output="sos")
_EAR = butter(1, 200, "high", fs=SR, output="sos")


@dataclass
class Splice:
    src_out: int
    audio: np.ndarray
    src_in: int
    kind: str            # a key of EFFECTS, or "blend", "fade", "join", "skip"
    detail: str = ""
    b_at: int = 0        # sample within `audio` at which the new song takes over
    note: str = ""       # what decided between the styles, for the log
    beats: tuple = ()    # samples within `audio` at which a beat falls, for the window

    @property
    def drain(self):
        """Head start used up, in samples. Negative when the transition gains some."""
        return self.src_in - self.src_out - len(self.audio)


def ticks(grid, zero, start, stop):
    """Samples from `start` to `stop` of a mix at which beats of a song fall. zero: the sample at which second
    0 of its beat grid lies. Nothing without a grid."""
    if grid is None or stop <= start:
        return np.zeros(0)
    k = np.arange(np.ceil(grid.index((start - zero) / SR) - 0.01), np.floor(grid.index((stop - zero) / SR) - 0.01) + 1)
    return zero + grid.at(k) * SR


@dataclass
class Pair:
    """The end of one song, the start of the next, and what is known about them."""
    timeline: object
    listener: object
    a_end: int
    b_start: int
    earliest: int
    budget: int
    spare: int = 0
    worth: int = 0
    last: int = 0
    floor_gap: int = 0
    short: bool = False      # the head start is low in itself, and not only for what EDM mode wants
    gain: int = 0
    max_blend: float = 24.0
    dynamic: bool = False    # the two songs decide how long the mix is, up to max_blend
    time_left: object = lambda s0: 1e9
    a_stems: tuple = None
    effects: tuple = tuple(EFFECTS)
    near: dict = field(default_factory=dict)  # styles used lately, and how many mixes ago: 1 is the last one
    leaving: bool = False    # the listener asked to move on
    a_start: int = 0
    a_lo: int = 0
    a: np.ndarray = None
    b: np.ndarray = None
    ga: object = None
    gb: object = None
    solid: float = 0.0
    claps: float = None      # second of A from which on there is only applause
    free: bool = False       # A ends without keeping time: nothing of that is stretched or looped
    loose: bool = False      # only what comes after `solid` does so
    gone: tuple = None       # samples between which A is faded out, while its end is left out
    b_stems: dict = None     # parts of the start of B, once separated
    why: str = ""            # why the songs could not be laid over each other, for the log
    known: dict = field(default_factory=dict)  # what every style asks for and takes a while, worked out once

    def hurry(self, seconds):
        """Let A end this long after `earliest` at the latest. What is left out is not to be paid for
        like an overlap."""
        end = min(self.a_end, self.earliest + int(seconds * SR))
        self.budget += self.a_end - end
        self.a_end = end
        if self.a is not None:
            self.a = self.a[:max(0, end - self.a_lo)]
            self.claps = self.claps if self.claps and self.claps < len(self.a) / SR else None
            self.solid = min(solid_end(self.a), self.claps or 1e9)

    def study(self):
        tl = self.timeline
        self.a_lo = max(tl.tail, min(self.a_start, self.a_end), int(self.a_end - A_WINDOW * SR))
        self.a = tl.get(self.a_lo, self.a_end)
        self.b = tl.get(self.b_start, min(tl.head, self.b_start + int(
            max(B_WINDOW, self.max_blend + 6) * SR)))
        self.ga = self.listener.beats(self.a) if len(self.a) > 8 * SR else None
        self.gb = self.listener.beats(self.b) if len(self.b) > 8 * SR else None
        # a song that changes its tempo is as good as steady when it does so away from the change
        near = int(B_WINDOW * SR)
        if len(self.a) > near + 2 * SR and not self.steady(self.ga):
            g = self.listener.beats(self.a[-near:])
            if g is not None and g.confidence >= CLEAR:
                self.a_lo, self.a, self.ga = self.a_lo + len(self.a) - near, self.a[-near:], g
        if len(self.b) > near + 2 * SR and not self.steady(self.gb):
            g = self.listener.beats(self.b[:near])
            if g is not None and g.confidence >= CLEAR:
                self.b, self.gb = self.b[:near], g
        self.solid = solid_end(self.a)
        self._listen_to_the_end()
        return self

    def _listen_to_the_end(self):
        """Whether A still keeps time where it ends. The grid is laid over all of it, and the beat model goes on
        counting through applause, so both would be stretched and looped like a beat."""
        last = max(0, len(self.a) - int(30 * SR))
        claps = applause(self.a[last:])
        if claps is not None and last / SR + claps > 4:
            self.claps = last / SR + claps
            self.solid = min(self.solid, self.claps)
        if not self.steady(self.ga):
            return
        if not self.keeps_time(self.solid):
            self.free, self.ga = True, None
        elif not self.claps:
            heard = solid_end(self.a, 20)
            self.loose = heard - self.solid > LEFT_OUT and not self.keeps_time(heard)

    def keeps_time(self, end):
        """Whether the beats heard in the last seconds before this one, by themselves, lie on A's grid."""
        lo = max(0.0, end - FREE)
        beats = self.listener.pulses(self.a[int(lo * SR):int(end * SR)]) if end - lo > 5 and \
            hasattr(self.listener, "pulses") else None
        if beats is None:
            return True
        k = 2 * np.array([self.ga.index(float(t) + lo) for t in beats])
        on = np.abs(k - np.round(k)) < 0.2  # beats and half beats
        return bool(len(on) and on.mean() >= 0.8 or on.sum() * self.ga.period >= 0.6 * (end - lo))

    def music_only(self):
        """A without what does not keep time at its end, for an overlap on the beat. Returns what undoes that."""
        whole = self.a
        if self.claps or self.loose:
            end = min(len(whole), int((self.solid + 1.5) * SR))
            self.a, self.gone = whole[:end], (self.a_lo + int(self.solid * SR), self.a_lo + end)

        def undo():
            self.a, self.gone = whole, None
        return undo

    def _faded(self, x, lo):
        """x, which starts at sample lo of A, without what music_only() leaves out."""
        if not self.gone or lo + len(x) <= self.gone[0]:
            return x
        fader = np.interp(np.arange(lo, lo + len(x)), self.gone, [1, 0]) ** 2
        return x * fader[:, None].astype(np.float32)

    def steady(self, grid):
        return grid is not None and grid.confidence >= MIN_CONFIDENCE

    def a_audio(self, lo, hi):
        """[lo, hi) of the outgoing song with nothing of what follows it."""
        x = self.timeline.get(lo, min(hi, self.a_end))
        return self._faded(np.pad(x, ((0, hi - lo - len(x)), (0, 0))), lo)

    def split(self, lo, hi, b_need, due=None):
        """Both songs as parts: A between two samples and the first b_need samples of B. `due` is the
        sample at which the result starts to play, if that is later than lo.

        (None, None) when there is no model or no time to run it.
        """
        L = self.listener
        if L.stem_model is None:
            return None, None
        ready = self.a_stems is not None and self.a_stems[0] <= lo and \
            min(hi, self.a_end) <= self.a_stems[0] + len(self.a_stems[1]["bass"])
        b_ready = self.b_stems is not None and b_need <= len(self.b_stems["bass"])
        cost = ((0 if b_ready else b_need) + (0 if ready else hi - lo)) / SR / max(L.stem_speed, 1e-3)
        if cost * 1.3 + 5 > self.time_left(due or lo):  # 5 s: rendering the effects afterwards
            return None, None
        if ready:
            i = lo - self.a_stems[0]
            sa = {k: v[i:i + hi - lo] for k, v in self.a_stems[1].items()}
            sa = {k: np.pad(v, ((0, hi - lo - len(v)), (0, 0))) for k, v in sa.items()}
        else:
            gone, self.gone = self.gone, None
            sa = L.stems(self.a_audio(lo, hi))
            self.a_stems, self.gone = (lo, sa), gone
        sa = {k: self._faded(v, lo) for k, v in sa.items()}
        if b_need and not b_ready:
            self.b_stems = L.stems(self.b[:b_need])
        return sa, {k: v[:b_need] for k, v in self.b_stems.items()} if b_need else None

    def ends(self):
        """Seconds of A at which it may end, best first: where it goes soft or has only its bass left, and its real
        end. What comes after the first is cut off. That has to be short, or it sounds as if the end was missed, so a
        song that goes soft long before its end is played until it is softer still. Only when there is no
        head start for that, or the listener wants to move on, it may be cut off anywhere."""
        anywhere = self.short or self.leaving

        def look():
            real, soft = len(self.a) / SR, min(self.solid, self.once(self.bare, "bare"))
            if not anywhere and not self.claps:
                softer = (solid_end(self.a, below) for below in (12, 15, 18, 24))
                soft = next((t for t in itertools.chain([soft], softer) if real - t <= LEFT_OUT), real)
            return tuple(dict.fromkeys((soft, real)))
        return self.once(look, "ends", anywhere)

    def entries(self):
        """[(second of A at which the new song may come in, whether A goes on underneath)], best first. Where A dies
        away for long, or a hall claps, waiting for the end would leave a hole."""
        real, usual = len(self.a) / SR, [(t, False) for t in self.ends()]
        first = self.claps + 0.4 if self.claps else self.once(lambda: solid_end(self.a, DYING), "dying")
        if self.leaving or not self.claps and (self.short or real - first <= LEFT_OUT):
            return usual
        if not self.claps:  # a long quiet end that goes on is still music, but not once it has all but gone
            first = max(first, min(real - 10, self.once(lambda: solid_end(self.a, DYING + 5), "gone")))
        return [(float(t), True) for t in np.arange(first, real - 1.5, 2.5)] + usual

    def once(self, work, *what):
        """The result of work(), kept for as long as the end of A stays the same."""
        what += len(self.a), self.solid
        if what not in self.known:
            self.known[what] = work()
        return self.known[what]

    def bare(self):
        """Second of A from which on only its bass is left, or its end."""
        n, real = 2 * SR, len(self.a) / SR
        pieces = [self.a[i:i + n] for i in range(int(self.solid * SR) % n, int(self.solid * SR) - n + 1, n)]
        if len(pieces) < 8:
            return real
        high, low = (np.array([_loudness(f, x) for x in pieces]) for f in (_EAR, _LOW))
        bare = (high < np.percentile(high, 60) - THIN) & (low > np.percentile(low, 60) - 8)
        left = len(bare) if bare.all() else int(np.argmin(bare[::-1]))
        return self.solid - 2.0 * left if left else real

    def choppy(self):
        """choppiness() of the end of A, as far as it was split into parts."""
        lo, parts = self.a_stems
        first, last = max(0, self.a_lo - lo), max(0, self.a_lo - lo + int(self.solid * SR))
        parts = {k: x[first:last] for k, x in parts.items()}
        return choppiness(parts["other"] + parts["vocals"], sum(parts.values()),
                          lambda t: self.ga.index(t + (lo + first - self.a_lo) / SR))

    def on(self, name):
        return name in self.effects and self.near.get(name) != 1

    def cool(self, name):
        """What a style that was used lately counts for less. Nothing when the head start is short: a loop build,
        which wins the most back, may then come every other time."""
        return 0 if self.short else COOL.get(self.near.get(name), 0)

    def pick(self, scores):
        """Styles from most to least suitable for these two songs. Those used lately count for less."""
        return sorted((k for k in scores if self.on(k)), key=lambda k: self.cool(k) - scores[k])

    def told(self, scores, order):
        """For the log: the best three, and any that would have won if it had not been used lately."""
        least, out = scores[order[0]] if order else -9, []
        for k in order[:3] + [k for k in scores if k not in order[:3] and k in self.effects and scores[k] > least]:
            n, text = self.near.get(k), f"{k} {scores[k]:.2f}"
            out.append(f"not {text} twice in a row" if n == 1 else
                       f"{text} less {self.cool(k):.2f} for {n} mixes ago" if self.cool(k) else text)
        return ", ".join(out)


def make_transition(timeline, listener, a_end, b_start, earliest, budget, **kw):
    """Plan and render the change from the song ending at a_end to the one starting at b_start.

    earliest   first sample of A that has not been played and may still be altered
    budget     samples of head start that may be spent
    spare      the same when there is no beat of A to loop, so that nothing else makes it longer
    worth      the same for the style that suits the songs best, where they share no beat
    last       the same when the songs would not be mixed at all otherwise
    floor_gap  samples by which the head start is below where it should be; asks for extra loops
    short      whether it is so low that this comes before letting a voice finish
    gain       samples of head start to win back, if a bar or more of the beat alone can do it
    time_left  seconds until a transition starting at a given sample is needed
    a_stems    (first sample, parts) already separated from the end of A, if there was time
    effects    keys of EFFECTS that may be used
    near       those that the mixes next to this one have, and how many mixes away: see COOL
    max_blend  the most seconds that an overlap may last
    dynamic    what is heard in the two songs decides how long it is, up to that. See _fitting
    leaving    the listener asked to move on: start at `earliest`, and repeat nothing of A
    a_start    first sample of A, so that the song before it is not studied
    Returns None when the best thing to do is leave the audio alone.
    """
    p = Pair(timeline, listener, int(a_end), int(b_start), int(earliest), int(budget), **kw)
    if p.leaving:
        p.hurry(24)
    p.study()
    gb, ratio = _match(p)
    # an overlap under 4 bars is over before it is noticed, so an effect on the bar line goes first
    undo = p.music_only()
    s = gb and _overlap(p, gb, ratio, 4)
    undo()
    apart = "" if s else f"not on one beat: {_apart(p, gb)}"
    if not s and p.leaving:  # the effects need two bars
        p.hurry(3 * p.ga.meter * p.ga.period + 0.5 if p.steady(p.ga) else 6)
    s = s or _change(p)
    if not s and gb:
        undo = p.music_only()
        s = _overlap(p, gb, ratio, 2)
        undo()
    s = s or _fade(p)
    while s is None and p.budget < p.last:  # no more than it takes to close the gap
        p.budget = min(p.last, max(p.budget, 0) + int(2.5 * SR))
        s = _change(p) or _fade(p)
    if s and apart:
        s.note = apart + (f"; {s.note}" if s.note else "")
    return s


def _apart(p, gb):
    songs = [name for name, g in (("old", p.ga), ("new", p.gb)) if not p.steady(g)]
    if p.free:
        return "the old song does not keep time at its end"
    if songs:
        return f"no steady beat in the {' and the '.join(songs)} song"
    if p.ga.meter != p.gb.meter:
        return "bars of different length"
    return p.why or "too little room" if gb else "tempos too far apart"


def _match(p):
    """B's grid (as is, half or double time) whose tempo is closest to A's, if close enough."""
    ga, gb = p.ga, p.gb
    if not p.steady(ga) or not p.steady(gb) or ga.meter != gb.meter:
        return None, 0
    options = [g for g in (gb, gb.halved(), gb.doubled()) if len(g.times) >= 4]
    # between a slower and a faster beat that are about as far away, take the slower one
    g = min(options, key=lambda g: abs(np.log(g.period / ga.period)) * (1.2 if g.period < ga.period else 1))
    ratio = float(np.exp(abs(np.log(g.period / ga.period))))
    most = MAX_STRETCH if not p.on("ride") else \
        MAX_RIDE_MIX if p.listener.stem_model is None else \
        MAX_RIDE_LOOP if g.period > ga.period else MAX_RUSH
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
    own: int = 0         # bars of the overlap in which A plays as recorded; below 0, bars of the
                         # loop alone before B enters, which win head start back
    bed: int = 0         # bars per loop of the parts of A that play on after that, or 0
    ks: int = 0          # beat of A at which that loop ends
    turn: int = 0        # beat of the overlap from which it plays; negative if it starts before B
    pre: int = 0         # bars of A alone, at the start of `out`, before B enters
    parts: tuple = ()    # the parts that are looped
    seed: tuple = ()     # (beat, bars) of B's drums that play in a loop before B itself, or nothing
    enter: int = 0       # bar at which B itself starts, if they do
    take: int = 0        # bar at which its own drums take over from the loop, or `bars` if they do not
    goal: int = 0        # bar at which B takes over, if that has decided how long the overlap is


def _bed(p):
    """(beat, bars, parts): where in A the last steady groove ends, how many bars of it can be looped,
    and what to loop: drums and bass, or everything but the voice where there are no drums."""
    ga, m = p.ga, p.ga.meter
    if p.listener.stem_model is None:
        return None
    top = int(np.floor((ga.index(p.solid) + 0.35 - ga.down) / m) * m + ga.down)
    ks = np.arange(top - 14 * m, top + 1, m)
    ks = ks[ga.at(ks) * SR > 2 * PAD]
    if len(ks) < 3:
        return None
    at = p.a_lo + (ga.at(ks) * SR).astype(int)
    sa, _ = p.split(int(at[0]) - PAD, int(at[-1]) + PAD, 0, max(int(at[0]), p.earliest))
    if sa is None:
        return None
    beats = p.a_lo + (ga.at(np.arange(ks[0], ks[-1] + 1)) * SR).astype(int) - at[0] + PAD
    at = at - at[0] + PAD

    def level(x, at):
        return np.array([10 * np.log10((x[a:b] ** 2).mean() + 1e-12) for a, b in zip(at[:-1], at[1:])])

    def even(x):
        """Bars that keep going on every beat. A last hit that dies away would pump in a loop."""
        lv = level(x, beats).reshape(-1, m)
        return lv.min(1) > lv.max() - 16
    mix, rhythm = sum(sa.values()), sa["drums"] + sa["bass"]
    tune = mix - sa["vocals"]
    lv = level(mix, at)
    loud, top = lv > lv.max() - 6, lv.max()
    for good, parts in (
            (loud & even(rhythm) & (level(sa["drums"], at) > max(-42, top - 18)), ("drums", "bass")),
            (loud & even(tune) & (level(tune, at) > max(-42, top - 8)), ("drums", "bass", "other"))):
        most = 4 if 4 * m * ga.period <= LONGEST_LOOP and "other" not in parts else 2
        short = None
        for end in range(len(good), max(1, len(good) - 6), -1):  # what stopped long ago is over
            run = 0
            while run < min(most, end) and good[end - 1 - run]:
                run += 1
            if run >= most:
                return int(ks[end]), most, parts
            if run >= 2 and not short:
                short = int(ks[end]), 2, parts
        if short:
            return short
    return None


def _first(gb):
    """B's first downbeat. A little slack, because the song may start right on it."""
    return int(np.ceil((gb.index(0.0) - 0.2 - gb.down) / gb.meter) * gb.meter + gb.down)


def _sizes(p, gb, few=()):
    """[(bars, bar at which B takes over, or 0)] for an overlap, the first choice first: the longest, or with
    `dynamic` the one that suits the two songs. `few`: what else may do when there is little room."""
    usual = [(n, 0) for n in SIZES + few]
    if not p.dynamic:
        return usual
    found = p.once(lambda: _fitting(p, gb), "sizes", float(gb.period))
    return found + [w for w in usual if w[0] not in {n for n, _ in found}]


def _fitting(p, gb):
    """The lengths that `_rank` finds for these two songs, or [] when too little of them is known."""
    ga, m, k0 = p.ga, p.ga.meter, _first(gb)
    most = 0
    while most < SIZES[0] and float(gb.at(k0 + (most + 1) * m)) + 0.5 <= len(p.b) / SR and \
            (most + 1) * gb.period * m <= 1.05 * p.max_blend:
        most += 1
    heard = most
    while heard < most + 8 and float(gb.at(k0 + (heard + 1) * m)) + 0.1 <= len(p.b) / SR:
        heard += 1
    top = int(np.floor((ga.index(p.solid) + 0.35 - ga.down) / m) * m + ga.down)
    bars = int(min(12, (top - ga.index(0.1)) // m))
    if most < 4 or bars < 2:
        return []
    a_beats, b_beats = ga.at(np.arange(top - bars * m, top + 1)), gb.at(np.arange(k0, k0 + heard * m + 1))
    lo, hi = p.a_lo + int(a_beats[0] * SR) - PAD, min(p.a_end, p.a_lo + int(a_beats[-1] * SR) + PAD)
    if p.a_stems is not None:
        lo = max(lo, p.a_stems[0])  # a bar less is better than splitting it once more
    sa, sb = p.split(lo, hi, min(len(p.b), int(b_beats[-1] * SR) + PAD), p.earliest) if hi - lo > 4 * SR else (None, None)
    if sa is None:
        lo, sa, sb = p.a_lo, _bands(p.a), _bands(p.b)
    return _rank(_Bars(sa, a_beats + (p.a_lo - lo) / SR, m), _Bars(sb, b_beats, m), most, (ga.period + gb.period) / 2 * m)


def _rank(a, b, most, bar):
    """[(bars, bar at which B takes over)]: every length worth thinking of up to `most` bars of `bar` seconds, from the
    one that suits the two songs best to the least.

    A mix is to end where B takes over: where its beat, bass or voice comes in. Up to there A's beat carries
    B's thin start. How long they go on together after that, and which of several such places it is, depends
    on how well they go together."""
    comes, stands = b.comes(), b.stands(np.percentile(a.level["mix"], 60))
    alike, sings, found = a.likeness(b), a.share("vocals", -8, None), {}
    ends = [n for n in range(4, most + 1) if comes[n] >= EVENT]
    for goal in range(most + 1):
        if goal and comes[goal] < 0.3:
            continue
        fit = _fit(a.notes(-12, None), b.notes(0, max(4, goal)))
        together = np.clip(1.2 * (fit - 0.4) + 0.3 * (alike - 0.35), -0.5, 0.5) - 0.25 * sings * b.share(
            "vocals", 0, max(2, goal))
        after = {goal + more for more in (2, 4, 8)} | {n for n in ends if n > goal} if goal else \
            {4, 6, 8, 12, 16, 20, 24, *ends}
        for n in after:
            if n > most or n < 4 or n * bar < ENOUGH or n < 6 and n * bar < 9:
                continue
            # B's thin start is best heard over the old beat, and least of all by itself after the mix
            carried = int((~stands[:goal]).sum()) if stands[goal:goal + 4].any() else 0
            rest = np.flatnonzero(stands[n:])
            bare = min(8, int(rest[0])) if len(rest) else 0
            worth = 1.6 * (comes[goal] if goal else 0.5 * stands[:2].all()) + 0.4 * comes[n] + bar / 2 * (
                0.05 * carried + 0.12 * together * int(stands[:n].sum()) - 0.12 * bare)
            if worth > found.get(n, (-99,))[0]:
                found[n] = float(worth), goal
    return [(n, found[n][1]) for n in sorted(found, key=lambda n: -found[n][0])]


def _bands(x):
    """Stand-ins for the parts of a song that was not split: what is low, what is high, and the rest."""
    low, top = (sosfiltfilt(f, x, axis=0).astype(np.float32) for f in (_LOW, _HATS))
    return {"bass": low, "drums": x - top, "other": top - low}


def _fit(a, b):
    """harmony() of two sets of notes, with the key shift that the mix would make."""
    if min(a.std(), b.std()) < 1e-9:
        return 0.5
    fit = {d: float(np.corrcoef(np.roll(a, d), b)[0, 1]) for d in range(-2, 3)}
    return fit[_shift(fit)]


class _Bars:
    """What happens in each bar of one song, from its parts: for the length of a mix."""

    def __init__(self, parts, beats, m):
        self.parts, self.m = parts, m
        self.at = np.clip(beats * SR, 0, len(parts["bass"])).astype(int)
        edges = self.at[::m]
        self.level = {k: np.array([10 * np.log10((x[i:j] ** 2).mean() + 1e-12) if j > i else -99.0
                                   for i, j in zip(edges[:-1], edges[1:])])
                      for k, x in [*parts.items(), ("mix", sum(parts.values()))]}
        self.n, self.tunes = len(edges) - 1, {}

    def notes(self, first, last):
        """chroma() of the bars [first, last), from pieces of up to 4 bars."""
        out = np.zeros(12)
        for k in range(*slice(first, last).indices(self.n)):
            if k // 4 not in self.tunes:
                i, j = self.at[k // 4 * 4 * self.m], self.at[min(self.n, k // 4 * 4 + 4) * self.m]
                self.tunes[k // 4] = chroma((self.parts["other"] + self.parts["bass"])[i:j]) if j - i > SR else np.zeros(12)
            out += self.tunes[k // 4]
        return out

    def share(self, name, first, last):
        """The share of these bars in which a part is really heard."""
        return float((self.level[name][first:last] > self.level["mix"].max() - 14).mean()) if name in self.level else 0.0

    def comes(self):
        """For each bar, how much of the song comes in there: 0 for nothing, 2 to 3 for all of it at once."""
        mean = lambda x: 10 * np.log10((10 ** (x / 10)).mean())
        mix, out = self.level["mix"], np.zeros(self.n + 1)
        for i in range(1, self.n - 1):
            for name, counts in COMES.items():
                x = self.level.get(name)
                if x is None or min(x[i], x[i + 1]) <= max(-50, x.max() - 14):
                    continue
                rise = mean(x[i:i + 2]) - mean(x[max(0, i - 2):i])
                clear = np.clip((mean(x[i:i + 2]) - mix.max() + 26) / 12, 0, 1)  # a soft beat counts for less
                out[i] += counts * clear * min(1.0, (rise - 2) / 10) if rise > 5 else 0
            before = mean(mix[max(0, i - 4):i])
            if min(mix[i], mix[i + 1]) > before + 1.5:  # it gets bigger right here
                out[i] += 0.6 * min(1.0, (mean(mix[i:i + 4]) - before - 1.5) / 6)
        # what comes in over two or three bars is one event, and it is where most of it does
        return np.array([x if x == out[max(0, i - 2):i + 3].max() else 0.0 for i, x in enumerate(out)])

    def stands(self, old):
        """For each bar, whether the song can carry the music by itself, after one that was `old` dB loud."""
        mix = self.level["mix"]
        return (np.maximum(self.level["drums"], self.level["bass"]) > max(-45, mix.max() - 18)) & (mix > old - 8)

    def likeness(self, other):
        """How alike the beats of two songs are, -1 to 1: where in the bar the hits are."""
        def pattern(s):
            steps = np.interp(np.arange(4 * s.m * s.n + 1) / 4, np.arange(len(s.at)), s.at).astype(int)
            power = np.concatenate([[0], np.cumsum((s.parts["drums"].astype(float) ** 2).mean(1))])
            bars = np.sqrt(np.maximum(np.diff(power[steps]), 0) + 1e-12).reshape(s.n, -1)
            bars = bars[s.level["drums"] > max(-45, s.level["mix"].max() - 24)]
            return (bars / bars.max(1, keepdims=True)).mean(0) if len(bars) > 1 else np.zeros(1)
        a, b = pattern(self), pattern(other)
        return float(np.corrcoef(a, b)[0, 1]) if len(a) == len(b) and min(a.std(), b.std()) > 1e-6 else 0.35


def _seed(p, gb, k0):
    """(beat, bars, first): B's first steady bars of drums, to be looped before B enters, and how many
    bars after its start its drums come in. None if what was heard so far has no such bars."""
    m = gb.meter
    if p.listener.stem_model is None:
        return None
    lo = max(p.a_lo, p.a_end - int(p.max_blend * SR)) - PAD
    if p.split(lo, p.a_end, len(p.b), p.earliest)[0] is None:
        return None
    last = int((gb.index(len(p.b) / SR - 0.3) - k0) // m)  # whole bars
    if last < 2:
        return None
    beats = (np.maximum(gb.at(k0 + np.arange(last * m + 1)), 0) * SR).astype(int)

    def level(x, at):
        return np.array([10 * np.log10((x[a:b] ** 2).mean() + 1e-12) for a, b in zip(at[:-1], at[1:])])
    drums = p.b_stems["drums"]
    lv, mix = level(drums, beats[::m]), level(p.b, beats[::m])
    there = lv > max(-42, mix.max() - 18)
    halves = np.interp(np.arange(2 * last * m + 1) / 2, np.arange(len(beats)), beats).astype(int)
    bar = level(drums, halves).reshape(last, -1)  # the pattern of each bar, by its eighths
    bar = np.maximum(bar, bar.max(1, keepdims=True) - 30)
    hits = np.sort(bar, 1)[:, -3] > bar.max(1) - 14  # more than one hit that rings out
    most = 4 if 4 * m * gb.period <= LONGEST_LOOP else 2
    for bars in dict.fromkeys((most, 2)):
        for k in range(last - bars + 1):
            # the bars of one groove are alike; a fill or a break is not
            x = bar[k:k + bars]
            if (there & hits)[k:k + bars].all() and np.abs(x - np.roll(x, 1, 0)).mean(1).max() < 4:
                return k0 + k * m, bars, int(np.flatnonzero(there)[0])
    return None


def _beatless(p):
    """How many of A's last bars have no drums any more."""
    ga, m, (lo, parts) = p.ga, p.ga.meter, p.a_stems
    top = int(np.floor((ga.index(p.solid) + 0.35 - ga.down) / m) * m + ga.down)
    beats = ga.at(np.arange(top - min(8, int((top - ga.index(max(0.1, (lo - p.a_lo) / SR + 0.1))) // m)) * m, top + 1))
    if len(beats) <= m:
        return 0
    a = _Bars(parts, beats + (p.a_lo - lo) / SR, m)
    there = np.flatnonzero(a.level["drums"] > max(-45, a.level["mix"].max() - 18))
    return a.n - 1 - int(there[-1]) if len(there) else a.n


def _seed_layout(p, gb, ratio):
    """B's beat comes in first, under the last bars of A, and B itself starts when A has ended. That
    needs no head start at all. Bars of the beat alone between the two songs win some back."""
    ga, m, have = p.ga, p.ga.meter, len(p.b) / SR
    k0 = _first(gb)
    seed = _seed(p, gb, k0)
    if seed is None:
        p.why = "no steady drums at the start of the new song"
        return None
    kg, loop, first = seed
    ends = []
    for t in (len(p.a) / SR, p.solid):
        k = int(np.floor((ga.index(t) + 0.35 - ga.down) / m) * m + ga.down)
        if k not in ends:
            ends.append(k)
    now = int(np.ceil((ga.index((max(p.earliest, p.a_lo) - p.a_lo + 2 * PAD) / SR) - ga.down) / m) * m +
              ga.down)
    least = 6 if ratio > MAX_RIDE else 4  # bars in which the tempo moves
    # the beat plays on under a start without drums, but not for so long that it becomes another song
    more = first if first <= 8 else 4
    while more and float(gb.at(k0 + more * m)) + 1 > have:
        more -= 1
    if float(gb.at(k0 + more * m)) + 1 > have:
        p.why = "too little of the new song heard"
        return None
    fits = [own for own in (12, 8, 6, 4) if own >= least and own * m * ga.period <= max(9, 0.6 * p.max_blend)]
    if p.dynamic:  # the new beat comes in a little before the old one stops
        fits.sort(key=lambda own: abs(own - 4 - _beatless(p)))
    p.why = "too little of the old song left"
    rests = (0, 1)
    if p.gain > 0:
        rests = (2, 1, 0)
    if p.floor_gap > 0 and not p.leaving:
        rests = ((4,) if p.floor_gap > 12 * SR and 4 * m * gb.period <= LONGEST_LOOP else ()) + (2, 1, 0)
    for own in fits or [least]:
        for alone in rests:
            for kx in ends if not p.leaving else [now + own * m] if now + own * m <= max(ends) else []:
                s0 = p.a_lo + int(round(float(ga.at(kx - own * m)) * SR))
                if s0 - PAD < max(p.earliest, p.a_lo):
                    continue
                enter, out = own + alone, [0.0]
                glide = min(own, 8) * m
                for i in range((enter + more) * m):
                    w = float(np.clip((i + 0.5 - (own * m - glide)) / glide, 0, 1))
                    w = w * w * (3 - 2 * w)
                    j, k = k0 + max(0, i - enter * m), min(kx - own * m + i, kx - 1)
                    out.append(out[-1] + float(ga.at(k + 1) - ga.at(k)) * (1 - w) +
                               float(gb.at(j + 1) - gb.at(j)) * w)
                out, k_end = np.array(out), k0 + more * m
                unheard = p.a_end - p.a_lo - float(ga.at(kx)) * SR if p.leaving else 0
                p.why = "too little head start"
                if p.b_start + gb.at(k_end) * SR - s0 - out[-1] * SR - unheard <= max(p.budget, 0):
                    p.why = ""
                    return Layout(s0, kx, enter + more, 0, 0, k0, out, 0, k_end, own, seed=(kg, loop),
                                  enter=enter, take=enter + (first if first <= more else more))
    return None


def _long_layout(p, gb, ratio, bed, limit=24):
    """The longest overlap in which B plays once, from its start. A plays on in a loop of its last
    bars for as long as the head start cannot pay for, or a little longer to win some back. None if
    even that does not fit. `limit`: the most bars of A as recorded that B may lie under.

    Before B enters, A may need `pre` bars: for the loop to carry a fading end, and for the tempo to
    move towards B's while only A is there to be stretched.
    """
    ga, m, have = p.ga, p.ga.meter, len(p.b) / SR
    k0 = _first(gb)
    ks, loop, parts = bed
    ends = []
    for t in (len(p.a) / SR, p.solid):
        k = int(np.floor((ga.index(t) + 0.35 - ga.down) / m) * m + ga.down)
        if k >= ks and k not in ends:
            ends.append(k)
    far = ratio > MAX_RIDE
    ride = 0 if ratio <= MAX_STRETCH else 6 if far else 4
    most = min(limit, 24 if ratio <= MAX_STRETCH else 8)  # bars of A as recorded, which may be sung
    for budget in (-p.gain, -2 * p.gain // 3, -p.gain // 3, p.budget) if p.gain > 0 else (p.budget,):
        lay = _long_layout_for(p, gb, bed, k0, ends, far, ride, most, have, budget)
        if lay:
            return lay
    return None


def _long_layout_for(p, gb, bed, k0, ends, far, ride, most, have, budget):
    ga, m, (ks, loop, parts) = p.ga, p.ga.meter, bed
    for n, goal in _sizes(p, gb, (4,) if p.floor_gap > 0 else ()):
        if float(gb.at(k0 + n * m)) + 0.5 > have or n * gb.period * m > 1.05 * p.max_blend:
            continue
        alone = (-4, -2) if 4 * m * ga.period <= LONGEST_LOOP else (-2,)
        ways = alone + (0, 1, 2) if p.floor_gap > 0 else (n, 12, 8, 6, 4, 3, 2, 1, 0, -2)
        if goal:  # A's recording is over when B takes over
            ways = [goal] * (goal not in ways and not p.floor_gap) + [o for o in ways if o <= goal]
        for own in [o for o in ways if o <= min(n, most)]:
            for kx in ends:
                looped = own < n
                turn = own * m - (kx - ks) if looped else n * m
                need = max(0, -(-(m - turn) // m))
                for pre in sorted({max(need, ride), need}, reverse=True):
                    first = kx - (own + pre) * m
                    if pre > 10 or far and pre < ride or ga.at(first) * SR < 2 * PAD:
                        continue
                    s0 = p.a_lo + int(round(float(ga.at(first)) * SR))
                    if s0 - PAD < p.earliest:
                        continue
                    i = np.arange((pre + n) * m)
                    w = np.minimum(1.0, (i + 0.5) / (min(n + pre, 8) * m))
                    w = w * w * (3 - 2 * w)
                    k = np.where(i >= (pre + own) * m,
                                 ks - loop * m + (i - pre * m - turn) % max(1, loop * m), first + i)
                    b = k0 + np.maximum(0, i - pre * m)
                    out = np.concatenate([[0.0], np.cumsum((ga.at(k + 1) - ga.at(k)) * (1 - w) +
                                                           (gb.at(b + 1) - gb.at(b)) * w)])
                    if p.b_start + float(gb.at(k0 + n * m)) * SR - s0 - out[-1] * SR <= budget:
                        return Layout(s0, kx, n, 0, 0, k0, out, 0, k0 + n * m, own,
                                      loop if looped else 0, ks, turn, pre, parts, goal=goal)
    return None


def _layout(p, gb, ratio, least=2, max_loop=8, limit=16):
    """The longest overlap that the head start and the captured audio allow. Looping B's opening
    makes it free, but the listener may notice the song starting twice. So loops are for when the
    head start cannot pay for ENOUGH seconds, and never outlast A."""
    ga, m, have = p.ga, p.ga.meter, len(p.b) / SR
    bar = m * ga.period
    k0 = _first(gb)
    d0 = max(0.0, float(gb.at(k0)))
    ends = []
    for t in (p.solid, len(p.a) / SR):
        k = int(np.floor((ga.index(t) + 0.35 - ga.down) / m) * m + ga.down)
        if k not in ends:
            ends.append(k)
    now = int(np.ceil((ga.index((max(p.earliest, p.a_lo) - p.a_lo + 2 * PAD) / SR) - ga.down) / m) * m +
              ga.down)
    longest = min(limit, 16 if ratio <= MAX_STRETCH else 8)
    if p.listener.stem_model is None and \
            harmony(p.a[-20 * SR:], p.b[:20 * SR]).get(0, 1) < CLASH:
        longest = 4  # with separate parts, clashing chords can simply be kept apart
    goals = {n: goal for n, goal in _sizes(p, gb, (4, 2)) if least <= n <= longest and n * bar <= p.max_blend}
    lengths = list(goals)
    loops = []
    for n in (n for n in (8, 6, 4, 2) if n <= max_loop):
        end = float(gb.at(k0 + n * m))  # in B's own tempo: a loop past the capture is silent
        if end + 0.3 < have and level_db(p.b[int(d0 * SR):int(end * SR)], 0.5).mean() >= -42:
            loops.append(n)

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

    # In each group the longest overlap wins, with as few looped bars as the budget allows.
    plain = [(n, 0, 0) for n in lengths]
    looped = [(n, loop, c) for n in lengths for loop, c in sorted(
        ((loop, c) for loop in loops for c in range(1, MAX_PASSES + 1) if loop * c <= n),
        key=lambda w: (w[0] * w[1], w[1]))]
    for n, loop, c in [w for w in plain if w[0] * bar >= ENOUGH] + looped + \
            [w for w in plain if w[0] * bar < ENOUGH]:
        # when moving on, from where the listener is instead of up to the end
        for kx in ends if not p.leaving else [now + n * m] if now + n * m <= max(ends) else []:
            s0 = p.a_lo + int(round(float(ga.at(kx - n * m)) * SR))
            unheard = p.a_end - p.a_lo - float(ga.at(kx)) * SR if p.leaving else 0
            if s0 - PAD < max(p.earliest, p.a_lo):
                continue
            lead_in = loop * c * m
            out = beats_out(kx, n, lead_in)
            k_end = k0 + len(out) - 1 - lead_in
            if float(gb.at(k_end)) + 0.5 > have:
                continue
            if p.b_start + gb.at(k_end) * SR - s0 - out[-1] * SR - unheard <= p.budget:
                return Layout(s0, kx, n, loop, c, k0, out, lead_in, k_end, n, goal=0 if loop else goals[n])
    return None


def _shift(fit):
    """Semitones by which to move the old song: only when it clearly helps."""
    if not fit or fit[0] >= 0.35:
        return 0
    best = max(fit, key=fit.get)
    return best if fit[best] > max(0.45, fit[0] + 0.3) else 0


class Desk:
    """The overlap on the mixing desk. Positions are bars from its start; `n` is where A is gone."""

    def __init__(self, p, gb, lay, clash=False):  # clash: more of the songs has shown that they do
        ga, m = p.ga, p.ga.meter
        self.p, self.m, self.n, self.lay = p, m, lay.bars, lay
        self.until = lay.bars  # the bar at which the style really ends A's beat
        e = lay.pre * m
        whole_out = lay.out * SR
        self.pre = int(round(whole_out[e]))  # samples of A alone before the overlap
        self.beats = whole_out[e:] - whole_out[e]
        self.body = int(round(self.beats[-1]))
        self.bed, self.own = bool(lay.bed), max(0, lay.own)
        first, lo = lay.kx - lay.own * m, lay.s0 - PAD
        if self.bed:  # the recording rings on after its last bar, over the loop
            over = min(self.n * m, max(lay.own * m, int(np.ceil(ga.index(len(p.a) / SR))) - first))
            loop = lay.bed * m
            groove = [(0, e + lay.turn, first - e)] + [
                (i, min(i + loop, e + self.n * m), lay.ks - loop)
                for i in range(e + lay.turn, e + self.n * m, loop)]
            lo = min(lo, p.a_lo + int(float(ga.at(lay.ks - loop)) * SR) - PAD)
        else:
            over = self.n * m
        whole = [(0, e + over, first - e)]
        hi = p.a_lo + int(float(ga.at(first + over)) * SR) + PAD
        b_need = int(float(gb.at(max(lay.k0 + lay.loop * m, lay.k_end, lay.seed[0] + lay.seed[1] * m
                                     if lay.seed else 0))) * SR)
        sa, sb = p.split(lo, hi, min(len(p.b), b_need + PAD), lay.s0 - PAD)
        self.ai = sa is not None
        self.lag = 0.0
        if self.ai:  # each grid follows its whole song; here only the drums have to meet
            k_b = lay.seed[0] + np.arange(lay.seed[1] * m) if lay.seed else np.arange(lay.k0, lay.k_end + 1)
            self.lag = drum_lag(sa["drums"], ga.at(np.arange(first + over)) + (p.a_lo - lo) / SR,
                                sb["drums"], gb.at(k_b))
            gb = replace(gb, times=gb.times + self.lag)
        b_out = max(0, int(round(float(gb.at(lay.k_end)) * SR)))
        self.tail = min(4 * SR, len(p.b) - b_out - SR // 10)
        self.total = self.body + self.tail
        self.src_in = p.b_start + b_out + self.tail
        self.wet = np.zeros((self.total, 2), np.float32)
        self.rest = p.b[b_out:b_out + self.tail]
        # the moment before `rest`, to fade into it
        self.seam = p.b[max(0, b_out - int(0.03 * SR)):b_out]
        self.shift, self.clash, self.fit, self.rings, self.climbs = 0, False, 0.5, 0.0, {}
        if self.ai:
            self._harmony(sa, {k: v[int(max(0, gb.at(lay.k0)) * SR):] for k, v in sb.items()})
            self.clash = self.clash or clash
        else:
            sa, sb = {"mix": p.a_audio(lo, hi)}, {"mix": p.b[:b_need + PAD]}
        self.groove = self._groove(sb, gb, lay) if self.ai and lay.loop else 0
        self.melody_repeats = self.groove < lay.loop

        glide = np.clip(np.arange(-e, self.n * m + 1) / (2 * m), 0, 1) * self.shift
        a = {name: self._outgoing(name, x, groove if name in lay.parts and self.bed else whole,
                                  whole_out, glide, lambda k: ga.at(k) * SR + p.a_lo - lo)
             for name, x in sa.items()}
        if self.bed:
            at = int(whole_out[max(0, e + lay.turn)])
            a = self._ring(self._lift(a, at), at, int(whole_out[-1]))
        self.before = sum(a.values())[:self.pre]
        self.a = {name: x[self.pre:] for name, x in a.items()}
        # the bar at which B's chords take over from A's
        self.mid = self.n // 2
        if self.bed and self.clash:
            self.mid = max(1, min(self.n - 1, self.own + 1))
            self.a["bass"] *= self.curve((self.mid - 1, 1), (self.mid, 0))
        self.b = {name: self._incoming(name, x, gb, lay) for name, x in sb.items()}
        if not self.ai:  # stand-ins for the parts: the bass, and everything above it
            for song in (self.a, self.b):
                x = song.pop("mix")
                song["bass"] = sosfiltfilt(_LOW, x, axis=0).astype(np.float32)
                song["other"] = x - song["bass"]
        self.loud = {id(song): self._levels(song) for song in (self.a, self.b)}
        if self.bed:
            self._ride()
        self.seed = self._seeded(sb["drums"], gb, lay) if lay.seed and self.ai else None

    def _ring(self, a, at, end):
        """A loop of drums and bass alone has lost the reverberation that the other parts carried. Where
        that leaves dead silence between its hits, which the song did not have, a short room rings on."""
        if not self.ai or "other" in self.lay.parts or end - at < 2 * SR:
            return a

        def dead(x):  # share of the time, in steps of 50 ms, at which hardly anything sounds
            k = len(x) // (SR // 20)
            power = (x[:k * (SR // 20)].astype(np.float64) ** 2).reshape(k, -1).mean(1) if k else np.ones(1)
            return float((power < np.percentile(power, 90) * 10 ** -4.5).mean())
        loop = sum(a[k] for k in self.lay.parts)[at:end]
        holes = dead(loop)
        if holes < 0.03 or holes < 3 * dead(self.p.a[:int(self.p.solid * SR)][-30 * SR:]) + 0.02:
            return a
        ring = 0.8 * fx.reverb(loop, 2.5, end - at)
        edge = min(SR, (end - at) // 4)
        ring[:edge] *= np.linspace(0, 1, edge, dtype=np.float32)[:, None]
        ring[-edge:] *= np.linspace(1, 0, edge, dtype=np.float32)[:, None]
        self.rings = holes
        drums = a["drums"].copy()
        drums[at:end] += ring
        return dict(a, drums=drums)

    def _lift(self, a, at):
        """A's loop, which starts at sample `at`, a little louder where it is much thinner than the full
        song was: from there on the beat has to carry the music."""
        def level(x):  # of every second, as the ear hears it, which is less keen on deep bass
            n = len(x) // SR
            x = sosfilt(_EAR, x[:n * SR], axis=0).reshape(n, -1)
            return 10 * np.log10((x ** 2).mean(1) + 1e-12) if n else np.full(1, -99.0)
        bar, mix = int(self.beats[self.m]), sum(a.values())
        full, loop = np.percentile(level(self.p.a), 60), level(mix[at + bar:at + 5 * bar]).mean()
        up = float(np.clip(full - 3 - loop, 0, 4))
        if up < 0.5 or loop < -50:
            return a
        fader = 10 ** (np.interp(np.arange(len(mix)), [at, at + bar], [0, up]) / 20)
        return {name: x * fader[:, None].astype(np.float32) for name, x in a.items()}

    def _ride(self):
        """The loop comes down little by little when it is much louder than the song it plays under."""
        start = min(self.own, self.n - 1)
        under = self.loud[id(self.a)]["mix"][start:]
        song = self.loud[id(self.b)]["mix"][start:]
        late = len(song) // 2
        down = float(np.clip(np.median(under[late:]) - np.median(song[late:]) - 4, 0, 9))
        if down < 1:
            return
        fader = 10 ** (np.interp(np.arange(self.total), self.at([start, self.n - 1]), [0, -down]) / 20)
        for name, x in self.a.items():
            self.a[name] = x * fader[:, None].astype(np.float32)
        self.loud[id(self.a)] = self._levels(self.a)

    def arrival(self, before):
        """First bar at which B's own beat is there and clearly bigger than what plays while it is held
        back: A's loop and the rest of B. That is where a listener expects it. None if there is none."""
        if not (self.bed and self.ai):
            return None
        power = lambda song, *names: sum(10 ** (self.loud[id(song)][k] / 10) for k in names)
        held = 10 * np.log10(power(self.a, "drums", "bass") + power(self.b, "other", "vocals"))
        more = self.loud[id(self.b)]["mix"] - held
        drums = self.loud[id(self.b)]["drums"] - self.loud[id(self.a)]["drums"]
        first = self.plays(self.b, "drums")
        if first is None:
            return None
        # a beat that B has had from its start is not awaited as much as one that comes in now
        for bar in range(max(1, self.own, first or self.n // 4), int(before)):
            if (more[bar:bar + 2].mean() > 3 or drums[bar:bar + 2].mean() > 5) and self.plays(self.b, "drums", bar, bar + 1) is not None:
                return bar
        return None

    def moment(self, least=0):
        """The bar at which B's beat hits, for the styles that make something of it: where its drums
        come in, or halfway where it has had them all along. None if there is no such bar, from `least` on."""
        if not self.ai:
            return self.n - max(1, self.n // 4)
        lv = self.loud[id(self.b)]
        there = lv["drums"] > max(-50, lv["mix"].max() - 24, lv["drums"].max() - 8)
        first = max(self.own, least, 2 if self.n <= 8 else 4) if self.bed else self.n - max(1, self.n // 4)
        # B has to carry the music by itself from there on, about as loudly as A's beat did
        old = self.loud[id(self.a)]["mix"]
        there &= np.array([lv["mix"][k:k + 4].mean() > np.median(old[max(0, k - 4):max(1, k)]) - 7
                           for k in range(self.n)])
        early = self.arrival(self.n)
        if early is not None and early >= first and there[early]:
            return early
        steady = [k for k in range(first, self.n - 1) if there[k] and there[k + 1]]
        fresh = [k for k in steady if lv["drums"][k] > lv["drums"][k - 1] + 6]
        if fresh or not steady:
            return fresh[0] if fresh else None
        # no such bar, so take the start of a phrase, best of all one at which B gets bigger
        phrases = [k for k in steady if k % 4 == 0] or steady
        grows = lambda k: lv["mix"][k:k + 4].mean() - lv["mix"][k - 4 if k >= 4 else 0:k].mean()
        return max(phrases, key=lambda k: grows(k) - 6 * abs(k / self.n - 0.5))

    def traits(self, ratio):
        """What tells a pair of songs apart, each from 0 to 1. The choice of style rests on it."""
        a, b, hit = self.loud[id(self.a)], self.loud[id(self.b)], self.moment()
        at = hit or self.n
        rest = float(level_db(self.rest[:int(2 * self.m * self.beat(self.n))], 0.5).mean()) if \
            len(self.rest) > SR else -60.0
        power = lambda k: 10 ** (k / 10)
        clip = lambda x: float(np.clip(x, 0, 1))
        t = dict(fit=clip(self.fit), clash=float(self.clash), far=clip((ratio - 1) / 0.25),
                 grow=clip((rest - b["mix"].mean()) / 8), hit=float(hit is not None),
                 choppy=self.p.choppy() if self.ai else 0.0)
        after = np.append(b["mix"][at:at + 3], [rest] * max(0, at + 3 - self.n)).mean()
        old = power(a["bass"]) + power(a.get("drums", a["other"]))
        t["soft"] = clip((10 * np.log10(np.median(old[:at])) - after) / 8)
        if self.ai:
            before = slice(max(0, at - 3), at)
            held = 10 * np.log10((old + power(b["other"]) + power(b["vocals"]))[before].mean())
            heard = max(-50, b["mix"].max() - 24)
            t.update(alike=clip(self.likeness()), lift=clip((after - held + 5) / 8),
                     busy=float((b["drums"] > max(heard, b["drums"].max() - 8)).mean()),
                     tune=float((b["other"] > max(heard, b["mix"].max() - 14))[:at].mean()),
                     sings=float((b["vocals"] > heard).mean()),
                     entry=float(hit is not None and b["drums"][hit] > b["drums"][hit - 1] + 6))
        return t

    def likeness(self):
        """How alike the patterns of the two beats are, -1 to 1: where in the bar the hits are."""
        if not self.ai:
            return 0.0
        steps = 4 * self.m
        edges = self.at(np.arange(self.n * steps + 1) / steps).astype(int)
        both = (self.loud[id(self.a)]["drums"] > -45) & (self.loud[id(self.b)]["drums"] > -45)
        if both.sum() < 2:
            return 0.0

        def pattern(x):
            power = np.concatenate([[0], np.cumsum((x[:edges[-1]].astype(float) ** 2).mean(1))])
            bars = np.sqrt(np.diff(power[edges]) + 1e-12).reshape(self.n, steps)[both]
            return (bars / bars.max(1, keepdims=True)).mean(0)
        a, b = pattern(self.a["drums"]), pattern(self.b["drums"])
        return float(np.corrcoef(a, b)[0, 1]) if min(a.std(), b.std()) > 1e-6 else 0.0

    def enters(self):
        """The bar from which `held` lets B in."""
        return self.mid - 1 if self.clash and self.bed else min(2, self.n / 4) if self.shift else 0

    def held(self, hit, level=1.0, build=False):
        """B without its beat up to bar `hit`, and all of it from there on. build: it climbs to its own level
        little by little even where it starts softly."""
        start, b = min(2, self.n / 4) if self.shift else 0, self.b
        drop = self.curve((hit - 0.01, 0), (hit, 1))
        always = LOW_START if build and hit > self.enters() else 0
        if self.clash:
            into = self.curve((self.mid - 1, 0), (self.mid, 1)) if self.bed else drop
        else:
            into = self.curve((start, 0), (max(self.own if self.bed else self.n / 2, start + 1), level))
        bass = into if self.clash and self.bed else drop
        fader = np.maximum(self.climb("other", self.enters(), hit, always), drop)
        y = (b["other"] * np.maximum(into, drop) + b["bass"] * np.maximum(bass, drop)) * fader
        if self.ai:
            y = y + b["vocals"] * self.singers(hit, always)[1] + b["drums"] * drop
        return y

    def climb(self, name, start, until, least=0.0):
        """A fader for a part of B that enters at bar `start`. One that is as loud there as the old song would be
        there all at once, so it climbs in from up to LOW_START decibels below its level, in CLIMB bars or up to bar
        `until`. A soft one is left alone, unless `least` decibels are asked for."""
        if name not in self.b:  # the songs were not split
            return np.ones((1, 1), np.float32)
        k = int(np.clip(round(float(start)), 0, self.n - 1))
        old = np.median(self.loud[id(self.a)]["mix"][max(0, k - 2):k + 2])
        new = 10 * np.log10((10 ** (self.loud[id(self.b)][name][k:k + 2] / 10)).mean())
        soft, loud = BURSTS[name]
        depth = max(least, LOW_START * float(np.clip((new - old - soft) / (loud - soft), 0, 1)))
        self.climbs[name] = round(depth) if until - start > 0.5 else 0
        if not self.climbs[name]:
            return np.ones((1, 1), np.float32)
        bars = self.at([start, min(until, start + CLIMB)])
        return (10 ** (np.interp(np.arange(self.total), bars, [-depth, 0]) / 20))[:, None].astype(np.float32)

    def bass_line(self, early):
        """The bar at which the bass changes hands: with the drums if they do so early, unless A's
        bass is much the bigger one and may stay."""
        if not early or early >= self.mid:
            return early or self.mid
        a, b = (self.loud[id(song)]["bass"][early:early + 2].mean() for song in (self.a, self.b))
        return self.mid if a - b > 3 else early

    def _seeded(self, x, gb, lay):
        """B's drums in a loop, from the start of the overlap until B's own take over."""
        y, edge = np.zeros((self.total, 2), np.float32), int(0.008 * SR)
        k, loop, stop = lay.seed[0], lay.seed[1] * self.m, lay.take * self.m
        # counted back from where B starts, so that B comes in on the first bar of the loop
        for first in range(lay.enter * self.m % loop - loop, stop, loop):
            i, last = max(0, first), min(first + loop, stop)
            if last <= i:
                continue
            src = np.maximum(gb.at(np.arange(k + i - first, k + last - first + 1)), 0) * SR
            piece = fx.render(x[:int(src[-1]) + PAD], src, self.beats[i:last + 1], None, False, 0.004)
            at = int(round(self.beats[i]))
            if i:
                piece[:edge] *= np.linspace(0, 1, edge, dtype=np.float32)[:, None]
                y[at - edge:at] *= np.linspace(1, 0, edge, dtype=np.float32)[:, None]
            y[at:at + len(piece)] = piece[:len(y) - at]
        return y

    def _outgoing(self, name, x, spans, beats, glide, source):
        """One part of A on the output's beat: pieces (first beat, last beat, beat of A)."""
        y, edge = np.zeros((self.pre + self.total, 2), np.float32), int(0.008 * SR)
        if np.abs(x).max() < 1e-4:
            return y
        # where A has no drums and its melody is looped, the low notes are held too: a piano's left hand
        held = name == "other" or name == "bass" and self.bed and "other" in self.lay.parts
        for first, last, k in spans:
            piece = fx.render(x, source(np.arange(k, k + last - first + 1)),
                              beats[first:last + 1],
                              None if name == "drums" else glide[first:last + 1],
                              held, 0.004 if name == "drums" else 0.012)
            at = int(round(beats[first]))
            if first:
                piece[:edge] *= np.linspace(0, 1, edge, dtype=np.float32)[:, None]
                y[at - edge:at] *= np.linspace(1, 0, edge, dtype=np.float32)[:, None]
            y[at:at + len(piece)] = piece[:len(y) - at]
        end = int(round(beats[spans[-1][1]]))
        if self.bed and spans[-1][1] < len(beats) - 1:
            y[end - edge:end] *= np.linspace(1, 0, edge, dtype=np.float32)[:, None]
        return y

    def _groove(self, sb, gb, lay):
        """How many of the looped bars, from the first, have drums that can carry the loop."""
        at = (np.maximum(gb.at(lay.k0 + np.arange(lay.loop + 1) * self.m), 0) * SR).astype(int)
        drums, mix = (np.array([10 * np.log10((x[a:b] ** 2).mean() + 1e-12)
                                for a, b in zip(at[:-1], at[1:])])
                      for x in (sb["drums"], sum(sb.values())))
        silent = np.flatnonzero(drums < max(-42, mix.max() - 18))
        return int(silent[0]) if len(silent) else lay.loop

    def _incoming(self, name, x, gb, lay):
        """One part of B on the output's beat, with its opening looped. Looped passes carry only
        drums and bass where they can, so that the song is not heard starting twice, and never
        vocals, so no lyric is repeated."""
        y = np.zeros((self.body, 2), np.float32)
        if np.abs(x).max() < 1e-4:
            return np.pad(y, ((0, self.tail), (0, 0)))
        lb, edge = lay.loop * self.m, int(0.008 * SR)
        if lay.seed:  # B at its own tempo from its first downbeat on, and what leads up to that
            at, k = int(round(self.beats[lay.enter * self.m])), max(0, int(float(gb.at(lay.k0)) * SR))
            pick = min(k, at)
            piece = x[k - pick:k + self.body - at].copy()
            rise = min(edge, len(piece))
            piece[:rise] *= np.linspace(0, 1, rise, dtype=np.float32)[:, None]
            y[at - pick:at - pick + len(piece)] = piece
            return np.pad(y, ((0, self.tail), (0, 0)))
        spans = [(i, i + lb, lay.k0) for i in range(0, lay.lead_in, lb)] if lb else []
        if name == "vocals" or name == "other" and not self.melody_repeats:
            spans = []
        if len(self.beats) - 1 > lay.lead_in:
            spans.append((lay.lead_in, len(self.beats) - 1, lay.k0))
        for first, last, k in spans:
            src = np.maximum(gb.at(np.arange(k, k + last - first + 1)), 0) * SR
            piece = fx.render(x[:int(src[-1]) + PAD], src, self.beats[first:last + 1],
                              None, name == "other", 0.004 if name == "drums" else 0.012)
            at = int(round(self.beats[first]))
            piece = piece[:self.body - at]
            if first and spans[0][0] == 0:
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
        self.fit = fit.get(self.shift, 0.5)

    def ticks(self):
        """Samples of the whole mix at which a beat falls, past the overlap at B's own tempo."""
        grid = self.lay.out * SR
        step = grid[-1] - grid[-2]
        return np.concatenate([grid, np.arange(grid[-1] + step, self.pre + self.total, step)])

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

    def old_beat(self):
        """Whether A still has a beat in the last bars before B's hits, by its own drums or by their loop."""
        if not self.ai:
            return self.plays(self.a, "other", self.n - 2) is not None
        if self.bed and "other" in self.lay.parts:  # _bed has found no steady beat, so the melody is looped
            return False
        lv, hit = self.loud[id(self.a)], self.moment() or self.n
        there = lv["drums"][max(0, hit - 4):hit] > max(-50, lv["mix"].max() - BEAT)
        return bool(there.mean() >= 0.75)

    def turns(self):
        """(first bar, bars) in which a beat chop cuts back and forth."""
        n = self.n
        span = min(n, 8 if n >= 16 and self.at(8) < 17 * SR else 4 if n >= 8 or not self.bed else 2)
        return min(self.moment() or n, n - span), span

    def beats_match(self):
        """Whether both beats are there, and about equally strong, in the bars that a beat chop would cut. If not,
        it goes back and forth between a loud beat and next to nothing."""
        first, span = self.turns()
        power = lambda song: sum(10 ** (self.loud[id(song)][k][first:first + span] / 10)
                                 for k in ("drums", "bass") if k in self.loud[id(song)])
        a, b = power(self.a) + 1e-9, power(self.b) + 1e-9
        apart = np.abs(10 * np.log10(a / b))
        if abs(10 * np.log10(a.mean() / b.mean())) > MATCH or (apart > MATCH + LEVEL_BY).mean() > 0.25:
            return False
        # a bass alone is no beat
        return not self.ai or all((self.loud[id(x)]["drums"][first:first + span] >
                                   self.loud[id(x)]["mix"].max() - BEAT).mean() >= 0.75 for x in (self.a, self.b))

    def hand_over(self, name, bar, width):
        """Faders for one part: A's goes down as B's comes up, `width` bars long, on the first bar
        from `bar` on at which B has that part. Until then A's keeps playing."""
        k = self.plays(self.b, name, bar)
        if k is None:
            k, width = self.n, 1
        elif self.plays(self.a, name) is None:  # nothing to replace, so there is no need to wait
            k, width = max(1, self.plays(self.b, name)), 1
        return self.curve((k - width, 1), (k, 0)), self.curve((k - width, 0), (k, 1))

    def singers(self, latest=None, least=0.0):
        """(A's fader, B's fader, bar at which A stops). They never sing at the same time. A stops
        at the last pause of the voice before the new one. If it never pauses, it fades out over a bar or more instead of
        being cut off in the middle of a word. Its last words go into the echo. A voice of B that is loud where it enters
        climbs in up to bar `latest`, or the one at which B's own beat takes over."""
        until = latest or self.arrival(self.n) or self.n
        if self.plays(self.a, "vocals") is None:
            return self.curve((0, 1), (self.n, 0)), self.curve((0, 0), (1, 1)) * self.climb(
                "vocals", 0, until, least), None
        x, lo, hi = self.a["vocals"], 0.3 * self.n, min(0.75 * self.n, latest or self.n)
        if self.bed:  # its recording ends early, and the voice of B is not to wait for long
            hi = max(1, min(self.own, latest or self.n))  # what sings on past `latest` would be cut off there
            lo = 0.5 * min(self.own, hi)
        spots = np.arange(np.ceil(lo * self.m), np.floor(hi * self.m) + 1) / self.m
        near = lambda s: 10 * np.log10(float((x[int(max(0, self.at(s - 0.5 / self.m))):int(self.at(
            s + 0.5 / self.m))] ** 2).mean()) + 1e-12)
        level = np.array([near(s) for s in spots])
        sung = np.percentile([near(s) for s in np.arange(1, np.floor(hi * self.m) + 1) / self.m], 80)
        first = self.plays(self.b, "vocals")  # nothing of it is to be lost by waiting for the old one
        free = spots <= (max(first, lo) if first is not None else self.n)
        out, fall = float(spots[int(np.argmin(level))]), 0.1
        if level.min() > sung - PAUSE:
            out = float(spots[-1]) if free.all() else out
            fall = min(1.5, max(0.5, 0.6 * out))
        elif (free & (level <= level.min() + 3)).any():
            out = float(spots[free & (level <= level.min() + 3)][-1])
        return (self.curve((out - fall, 1), (out, 0)),
                self.curve((out + 0.25, 0), (out + 0.5, 1)) * self.climb("vocals", out + 0.25, until, least), out)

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
        y = limit(np.concatenate([self.before, a + b + self.wet * end[:, None]]))
        # the last moment is the recording itself, to the sample, whatever the limiter and effects left
        k = min(SR // 10, self.tail // 2)
        if k:
            r = np.linspace(0, 1, k, dtype=np.float32)[:, None]
            y[-2 * k:-k] = y[-2 * k:-k] * (1 - r) + self.rest[-2 * k:-k] * r
            y[-k:] = self.rest[-k:]
        return y


def _beat_first(p, gb, ratio):
    """The overlap that needs no head start: the new song's beat, then the new song."""
    if not (p.on("parts") or p.on("filter")):
        return None
    lay = _seed_layout(p, gb, ratio)
    d = lay and Desk(p, gb, lay)
    if not d or d.seed is None:
        return None
    # a sweep takes a full sound away bit by bit; an ending that is thin already only needs a new beat
    drums = d.plays(d.a, "drums", lay.own - 2, lay.own) is not None
    full = d.loud[id(d.a)]["mix"][max(0, lay.own - 2):lay.own].mean() > d.loud[id(d.a)]["mix"].max() - 4
    order = p.pick({"parts": 1.0, "filter": 0.85 + 0.3 * (drums and full)})
    y = _seeded(d, order[0])
    detail = f"{EFFECTS[order[0]]}, new beat first, {lay.take} bars, {p.ga.bpm:.0f} to {gb.bpm:.0f} BPM"
    return Splice(lay.s0, y, d.src_in, order[0], detail, d.pre + int(d.at(lay.enter)), beats=d.ticks())


def _seeded(d, kind):
    n, a, b, beat, lay = d.n, d.a, d.b, 1 / d.m, d.lay
    own, enter = lay.own, lay.enter
    loud = d.loud[id(a)]
    # A's drums go halfway, or where they stop by themselves
    last = [k for k in range(own) if d.plays(a, "drums", k, k + 1) is not None]
    swap = max(1, min(own // 2, last[-1] + 1 if last else 1))
    # the beat must not drown either song: at most as loud as what it plays under
    x, edges = d.seed, d.at([swap, own, enter, max(enter + 1, n)]).astype(int)
    beat_db = 10 * np.log10((x[edges[0]:edges[1]] ** 2).mean() + 1e-12)
    under_a = loud["mix"][:own].mean()
    b_mix = d.loud[id(b)]["mix"][enter:]
    under_b = b_mix.mean() if len(b_mix) else 10 * np.log10((d.rest[:SR * 2] ** 2).mean() + 1e-12)
    ga, gb = (float(np.clip(lv - 1 - beat_db, -12, 3)) for lv in (under_a, under_b))
    gain = np.interp(np.arange(d.total), d.at([own - 1, enter + 1]), [ga, gb])
    x = x * (10 ** (gain / 20))[:, None].astype(np.float32)
    thin = x - sosfiltfilt(_THIN, x, axis=0).astype(np.float32)
    end = d.curve((lay.take - 0.01, 1), (lay.take, 0)) if lay.take < n or n == enter else \
        d.curve((enter + max(0, (n - enter) // 2), 1), (n, 0))
    drums = (thin * d.curve((0, 0), (swap - beat, 0.8), (swap, 0)) +
             x * d.curve((swap - beat, 0), (swap, 1))) * end
    # A ends by itself, or is cut short here because the listener wants to move on
    out = d.curve((own - beat, 1), (own, 0)) if d.p.leaving or n == own else \
        d.curve((own, 1), (min(n, own + (0.5 if d.clash else 2)), 0))
    if kind == "filter":
        top = a["other"] + a["drums"] + a["bass"] * d.curve((swap - beat, 1), (swap, 0.8), (own - 1, 0.8), (own, 0))
        top = d.sweep(top, ((swap, 25), (own - 1, 900), (own, 2500)), "high")
        ya = top * out + a["vocals"] * out
        drums = d.sweep(drums, ((0, 600), (own - 1, 6000), (own, 20000)), "low")
    else:
        ya = a["drums"] * d.curve((swap - beat, 1), (swap, 0)) + (a["bass"] + a["other"] + a["vocals"]) * out
    tail = (a["other"] + a["vocals"]) * out
    d.throw(tail, own, 2 * beat, 0.7 if d.p.leaving else 0.45, 0.55)
    d.splash(tail * d.curve((own - 1, 0), (own, 1), (own + 0.01, 0)), 0.4, 2.5)
    if enter > own:  # something has to announce the new song while the beat is alone
        lo, hi = int(d.at(enter - 1)), int(d.at(enter))
        drums[lo:hi] += fx.riser(hi - lo) * 10 ** (under_a / 20) * 0.3
    return d.finish(ya, sum(b.values()) + drums)


def _overlap(p, gb, ratio, least):
    s = _lay_over(p, gb, ratio, least)
    return s or (_beat_first(p, gb, ratio) if least > 2 else None)


def _lay_over(p, gb, ratio, least):
    if ratio > MAX_RIDE and not any(p.on(k) for k in SUITS):
        return None
    # with least = 2, everything longer has been tried
    bed = _bed(p) if least > 2 and not p.leaving else None
    lay = bed and _long_layout(p, gb, ratio, bed)
    d = lay and Desk(p, gb, lay)
    if d and lay.bed and (not d.ai or d.clash and "other" in lay.parts):
        lay = None  # no time to split the songs, or the looped chords do not fit
    if lay and d.ai and d.clash and lay.own > 2 and "other" not in bed[2]:
        # B's chords have to wait until A's are gone, so A plays to its end first, and B then gets
        # its beat alone. Under many bars of A nothing of B would be heard, and its opening be lost.
        apart = _long_layout(p, gb, ratio, bed, 2)
        if apart and apart.bed:
            lay, d = apart, Desk(p, gb, apart, True)
    if lay is None and ratio > MAX_RIDE:
        return None  # too far for A and B to meet halfway
    if lay is None:
        p.budget = max(p.budget, p.spare)
        lay = _layout(p, gb, ratio, least)
    if lay is None:
        return None
    d = d if d and d.lay is lay else Desk(p, gb, lay)
    if d.ai and d.melody_repeats:  # loop only the bars that have drums, if any
        lay = _layout(p, gb, ratio, least, d.groove)
        if lay is None:
            return None
        d = Desk(p, gb, lay)
    waits = d.ai and d.clash and not d.bed and d.n > 4
    if waits and not any(p.on(k) for k in SUITS if k not in WAITING):
        short = _layout(p, gb, ratio, least, limit=4) if least <= 4 else None
        if short:
            lay, d, waits = short, Desk(p, gb, short, True), False
    n = d.n
    traits = d.traits(ratio)
    scores = {k: start + sum(w * traits.get(name, 0.5) for name, w in adds.items())
              for k, (start, adds) in SUITS.items() if d.ai or k not in ("parts", "breakdown")}
    scores["echo"] += 0.15 * (d.plays(d.a, "vocals", max(0, n - max(1, n // 4) - 1)) is not None)
    if waits:
        scores = {k: v for k, v in scores.items() if k not in WAITING}
    if lay.bed and "other" not in lay.parts and any(p.on(k) for k in scores if k != "spin"):
        # Only the old beat is left, under a new song that is heard already. Spun back, it is no record
        # that stops but a noise on top of that song.
        scores.pop("spin", None)
    beat = d.old_beat()
    for k in OLD_BEAT:
        if n < 4:  # too short for them
            scores.pop(k, None)
        elif k in scores and not beat:
            scores[k] -= 0.5  # they are made of the old beat
            if d.ai and k in BEAT_ONLY:
                scores.pop(k)
    if "chop" in scores and not d.beats_match():
        scores.pop("chop")
    order = p.pick(scores)
    kind = order[0] if order else "blend"
    y = {"parts": _parts, "filter": _filter, "echo": _echo, "build": _build, "swap": _swap, "chop": _chop,
         "riser": _riser, "spin": _spin, "dive": _dive, "jet": _jet, "gate": _gate, "half": _half,
         "breakdown": _breakdown, "phone": _phone, "scratch": _scratch, "blend": _blend}[kind](d)
    detail = f"{EFFECTS.get(kind, 'Blend')}, {n} bars, {p.ga.bpm:.0f} to {gb.bpm:.0f} BPM"
    if d.shift:
        detail += f", key shifted {d.shift:+d}"
    if lay.loop:
        detail += f", {lay.loop}-bar intro played {lay.passes + 1}x" if d.melody_repeats else \
            f", over {lay.loop * lay.passes} bars of its drum intro"
    if lay.bed:
        what = "melody" if "other" in lay.parts else "beat"
        detail += f", old {what} plays on for {d.until - lay.turn / d.m:.0f} bars"
    if not d.ai and p.listener.stem_model is not None:
        detail += ", no time to split the songs"
    return Splice(lay.s0, y, d.src_in, kind, detail, d.pre + int(d.at(n / 2)),
                  "; ".join([p.told(scores, order)] * bool(p.told(scores, order)) +
                            [f"chords fit {d.fit:.2f}"] * d.ai +
                            [f"length by the songs, the new one takes over at bar {lay.goal}" if lay.goal else
                             "length by the songs"] * p.dynamic +
                            ["no beat left in the old song"] * (not beat) +
                            [f"old song choppy {traits['choppy']:.2f}"] * (traits["choppy"] > 0) +
                            [f"new {DESK[k]} climbs {v} dB" for k, v in d.climbs.items() if v]), d.ticks())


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
    swap = max(1, n // 4)
    if d.bed and (d.plays(d.b, "other", 0, swap) is not None or
                  d.plays(d.b, "vocals", 0, swap) is not None):
        swap = 3 * n // 4  # B is heard without its drums, so A's can stay for longer
    early, hats = d.arrival(swap), 0
    if early:  # the hi-hats of the old beat stay until it would have gone
        hats = a["drums"] - sosfiltfilt(_HATS, a["drums"], axis=0).astype(np.float32)
        hats = hats * d.curve((early - beat, 0), (early, 0.7), (swap, 0.7), (min(n, swap + 1), 0))
        swap = early
    dr_a, dr_b = d.hand_over("drums", swap, beat)
    ba_a, ba_b = d.hand_over("bass", d.bass_line(early), beat)
    vo_a, vo_b, out = d.singers()
    if d.clash or d.plays(d.b, "other", 0, n // 2 + 1) is None:
        ot_a, ot_b = d.hand_over("other", d.mid, beat)
    elif d.bed:
        ot_a, ot_b = d.curve((d.own, 1), (n, 0)), d.curve((start, 0), (max(d.own, start + 1), 1)) * \
            d.climb("other", start, early or n)
    else:
        ot_a, ot_b = d.curve((n / 2, 1), (n, 0)), d.curve((start, 0), (n / 2, 1))
    other = d.sweep(a["other"], ((n / 2, 25), (n, 2500)), "high") * ot_a
    if out is not None:
        d.throw(a["vocals"], out, 2 * beat)
    d.splash(other * d.curve((0.6 * n, 0), (n - 0.5, 1), (n, 0)), 0.6)
    return d.finish(a["drums"] * dr_a + hats + a["bass"] * ba_a + other + a["vocals"] * vo_a,
                    b["drums"] * dr_b + b["bass"] * ba_b + b["other"] * ot_b + b["vocals"] * vo_b)


def _filter(d):
    """The old song thins out from below while the new one opens up from underneath."""
    n, a, b, beat = d.n, d.a, d.b, 1 / d.m
    start = min(2, n / 4) if d.shift else 0
    vo_a, vo_b, out = d.singers()
    low = n / 2  # the bar at which A has lost its lows
    if d.bed and d.ai:  # not before B can do without them
        song = d.loud[id(b)]
        ready = np.maximum(song["drums"], song["bass"]) > d.loud[id(a)]["mix"] - 12
        while low < 0.75 * n and not ready[int(low):int(low) + 2].all():
            low += 1
    top_a = a["other"] + a.get("drums", 0)
    top_a = d.sweep(top_a + a["bass"] * d.curve((low - beat, 1), (low, 0)),
                    ((low / 2, 25), (low, 220), (n, 4500)), "high")
    top_a = top_a * d.curve((max(low, 0.65 * n), 1), (n, 0))
    d.splash(top_a * d.curve((n / 2, 0), (0.85 * n, 1), (n, 0)), 0.7, 3)
    top_b = b["other"] * d.curve((start, 0), (start + n / 4, 1))
    early = d.arrival(n // 2)
    if d.ai:
        full = early or n / 2
        top_b = top_b + b["drums"] * d.curve((min(start, full / 2), 0), (full - beat, 0.7), (full, 1))
    clear = 0.75 * min(n, 10) if d.bed else 0.75 * n  # B is not to be muffled for too long
    if early:  # the filter is open when B's own beat comes in
        clear = min(clear, max(1, early))
    top_b = d.sweep(top_b, ((start, 260), (clear / 1.5, 2500), (clear, 20000)), "low")
    _, ba_b = d.hand_over("bass", d.mid, beat)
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
    cut = d.until = (d.bed and d.moment()) or n - max(1, n // 4)
    stop, go = d.curve((cut - 0.02, 1), (cut, 0)), d.curve((cut - 0.02, 0), (cut, 1))
    ba_a, ba_b = d.hand_over("bass", d.mid, beat)
    vo_a, vo_b, _ = d.singers() if d.bed else (1, go, None)
    top_a = a["other"] + a.get("vocals", 0) * vo_a
    drums_a = a.get("drums", 0 * a["other"])
    d.throw(top_a + 0.6 * drums_a, cut, 2 * beat, 0.9, 0.62)
    d.splash((top_a + 0.5 * drums_a) * d.curve((cut - 2 * beat, 0), (cut - beat, 1), (cut, 1),
                                               (cut + 0.01, 0)), 0.5, 2)
    late = d.clash and not d.bed
    if d.bed:
        in_b = d.curve((d.mid - 1, 0), (d.mid, 1)) if d.clash else \
            d.curve((start, 0), (max(d.own, start + 1), 1)) * np.maximum(d.climb("other", start, cut), go)
    else:
        in_b = go if d.clash else d.curve((start, 0), (n / 2, 0.75), (cut, 1))
    yb = b["other"] * in_b + b["bass"] * (go if late else ba_b)
    if d.ai:
        yb = yb + b["vocals"] * vo_b + b["drums"] * go
    return d.finish((top_a + drums_a) * stop + a["bass"] * (stop if late else ba_a * stop), yb)


def _swap(d):
    """Both records run side by side, and only the lows change hands, all at once."""
    n, a, b, beat = d.n, d.a, d.b, 1 / d.m
    start = min(2, n / 4) if d.shift else 0
    bar = d.mid if d.clash else n // 2
    for k in range(bar, n):  # the new bass has to be there
        if d.plays(b, "bass", k, k + 1) is not None:
            bar = k
            break
    vo_a, vo_b, out = d.singers()
    lows = lambda x: sosfiltfilt(_LOW, x, axis=0).astype(np.float32)
    # for the last beat before the change there are no lows at all, so that the new ones hit
    old, new = d.curve((bar - beat - 0.02, 1), (bar - beat, 0)), d.curve((bar - 0.02, 0), (bar, 1))
    gone = d.curve((max(bar, 0.7 * n), 1), (n, 0))
    come = d.curve((start, 0), (start + min(4, n / 4), 0.9), (bar, 1))
    top_a, top_b = a["other"], b["other"] * (new if d.clash else come)
    low_a, low_b = a["bass"], b["bass"]
    if d.ai:
        kick_a, kick_b = lows(a["drums"]), lows(b["drums"])
        top_a, top_b = top_a + a["drums"] - kick_a, top_b + (b["drums"] - kick_b) * come
        low_a, low_b = low_a + kick_a, low_b + kick_b
    top_a = d.sweep(top_a, ((bar, 25), (n, 1800)), "high") * gone
    ya, yb = top_a + low_a * old, top_b + low_b * new
    if d.ai:
        ya, yb = ya + a["vocals"] * vo_a, yb + b["vocals"] * vo_b
        if out is not None:
            d.throw(a["vocals"], out, 2 * beat)
    return d.finish(ya, yb)


def _chop(d):
    """The beat is cut back and forth between the two songs, in shorter and shorter turns, until the
    new one keeps it."""
    n, a, b, m = d.n, d.a, d.b, d.m
    first, span = d.turns()
    d.until = first + span
    turns = [span * m // 4] * 2 + [span * m // 8] * 2
    while sum(turns) < span * m:
        turns += [max(1, min(turns[-1] // 2, (span * m - sum(turns)) // 2))] * 2
    turns = turns[:-1] if sum(turns) > span * m else turns
    # who has the beat, from beat to beat; the cut is a little ahead of the hit
    edges = d.at(first + np.concatenate([[0], np.cumsum(turns)]) / m) - 0.006 * SR
    t, mine = np.arange(d.total), np.zeros(d.total, np.float32)
    for lo, hi in zip(edges[::2], edges[1::2]):
        mine += np.clip((t - lo) / (0.004 * SR) + 0.5, 0, 1) - np.clip((t - hi) / (0.004 * SR) + 0.5, 0, 1)
    mine = np.maximum(mine, np.clip((t - edges[-1]) / (0.004 * SR) + 0.5, 0, 1))[:, None]
    his = 1 - mine
    vo_a, vo_b, out = d.singers(first)
    rhythm = lambda song: song["bass"] + song.get("drums", 0)
    beat_a, beat_b = rhythm(a), rhythm(b)
    lo, hi = int(max(0, edges[0])), int(edges[-1])
    level = lambda x: 10 * np.log10((x[lo:hi] ** 2).mean() + 1e-12)
    # both beats equally loud, or the cuts sound like a fault
    up = float(np.clip(level(beat_b) - level(beat_a), -LEVEL_BY, LEVEL_BY))
    beat_a = beat_a * 10 ** (np.interp(t, d.at([max(0, first - 2), first]), [0, up]) / 20)[:, None].astype(
        np.float32)
    ducked = 1 - 0.55 * his * (t > edges[0])[:, None]
    start = min(2, n / 4) if d.shift else 0
    into = d.curve((d.mid - 1, 0), (d.mid, 1)) if d.clash and d.bed else \
        d.curve((first, 0), (first + 0.01, 1)) if d.clash else \
        d.curve((start, 0), (max(d.own if d.bed else 1, start + 1), 1)) * d.climb("other", start, first)
    ya = (beat_a + a["other"]) * his
    yb = beat_b * mine + b["other"] * into * ducked
    if d.ai:
        ya, yb = ya + a["vocals"] * vo_a, yb + b["vocals"] * vo_b
        if out is not None:
            d.throw(a["vocals"], out, 2 / m)
    return d.finish(ya, yb)


def _riser(d):
    """A filter and rising noise pull everything upwards until the new beat drops."""
    a, hit = d.a, d.moment() or d.n
    d.until = hit
    r = next((r for r in (4, 2) if r <= hit and d.at(hit) - d.at(hit - r) < 9 * SR), 1)
    s, lo, hi = hit - r, int(d.at(hit - r)), int(d.at(hit))
    until, before = d.curve((hit - 0.01, 1), (hit, 0)), d.curve((s + r / 2 - 0.02, 1), (s + r / 2, 0))
    vo_a, _, out = d.singers(hit)
    old = a["other"] + a.get("drums", 0) + a["bass"] * before
    loud = float(np.sqrt(((sum(a.values()) + d.b["other"])[lo:hi] ** 2).mean()))
    ya = d.sweep(old, ((s, 25), (hit, 700)), "high") * until
    if d.ai:
        ya = ya + a["vocals"] * vo_a * until
        if out is not None:
            d.throw(a["vocals"], out, 2 / d.m)
    yb = d.held(hit, 1 if d.ai else 0.7)
    yb[:hi] = fx.sweep(yb[:hi], ((lo, 25), (hi, 350)), "high")
    both = _filled(ya[lo:hi] + yb[lo:hi], loud, 2.5) + fx.riser(hi - lo) * loud * 0.45
    d.splash(old * d.curve((s, 0), (hit, 1), (hit + 0.01, 0)), 0.4, 2)
    breath = int(0.06 * SR)
    fall = np.linspace(1, 0, breath, dtype=np.float32)[:, None] ** 2
    both[-breath:] *= fall
    ya[lo:hi], yb[lo:hi] = both, 0
    crash = fx.impact(min(d.total - hi, int(2.5 * SR)))
    d.wet[hi:hi + len(crash)] += crash * loud * 0.5
    return d.finish(ya, yb)


def _spun(x, size):
    """The end of x spun back, no louder to the ear than x was: at that speed its bass is heard better."""
    ear = lambda y: float(np.sqrt((sosfilt(_EAR, y, axis=0) ** 2).mean()) + 1e-9)
    y = fx.backspin(x, size)
    return y * min(1.5, 0.9 * ear(x[-size:]) / ear(y[:size // 2]))


def _spin(d):
    """The old record is spun back, and the new beat lands on the bar line."""
    hit = d.until = d.moment() or d.n
    hi = int(d.at(hit))
    size = int(np.clip(2 * d.beat(hit - 1), 0.8 * SR, 1.3 * SR))
    size = min(size, hi // 2)
    vo_a, _, out = d.singers(hit)
    ya = d.a["other"] + d.a["bass"] + d.a.get("drums", 0)
    if d.ai:
        ya = ya + d.a["vocals"] * vo_a
        if out is not None and out < hit - 1:
            d.throw(d.a["vocals"], out, 2 / d.m)
    lo, spun = hi - size, np.zeros_like(ya)
    spun[lo:hi] = _spun(ya[max(0, lo - 2 * size):lo], size)
    edge = int(0.004 * SR)
    ya[lo - edge:lo] *= np.linspace(1, 0, edge, dtype=np.float32)[:, None]
    ya[lo:] = 0
    d.splash(spun, 0.4, 1.5)
    yb = d.held(hit, 1 if d.ai else 0.7)
    yb *= 1 - 0.5 * d.curve((hit - size / d.beat(hit - 1) / d.m - 0.05, 0), (hit - size / d.beat(hit - 1) / d.m, 1),
                            (hit - 0.01, 1), (hit, 0))
    return d.finish(ya + spun, yb)


def _dive(d):
    """The old song sinks under a closing filter, and the new one comes down from the top to meet it."""
    n, a, b, beat = d.n, d.a, d.b, 1 / d.m
    start = min(2, n / 4) if d.shift else 0
    vo_a, vo_b, out = d.singers()
    early = d.arrival(n // 2)
    full = early or n / 2  # the bar from which B has all of its sound
    tune_a = a["other"] * d.curve((d.mid - 1, 1), (d.mid, 0)) if d.clash else a["other"]
    top_a = d.sweep(tune_a + a.get("drums", 0), ((n / 4, 20000), (max(full, n / 4 + 1), 900), (n, 150)), "low")
    top_a = top_a * d.curve((max(full, 0.6 * n), 1), (n, 0))
    ba_a, ba_b = d.hand_over("bass", d.bass_line(early), beat)
    top_b = b["other"] * (d.curve((d.mid - 1, 0), (d.mid, 1)) if d.clash else
                          d.curve((start, 0), (start + min(2, n / 4), 1)))
    if d.ai:
        top_b = top_b + b["drums"] * d.curve((min(start, full / 2), 0), (full - beat, 0.7), (full, 1))
    clear = min(full, 0.75 * min(n, 10))  # B is not to be thin for too long
    top_b = d.sweep(top_b, ((start, 2500), (max(start + 1, clear), 25)), "high")
    ya, yb = top_a + a["bass"] * ba_a, top_b + b["bass"] * ba_b
    if d.ai:
        ya, yb = ya + a["vocals"] * vo_a, yb + b["vocals"] * vo_b
        if out is not None:
            d.throw(a["vocals"], out, 2 * beat)
    return d.finish(ya, yb)


def _jet(d):
    """A flanger sweeps through the old song while it leaves."""
    n, a, b, beat = d.n, d.a, d.b, 1 / d.m
    start = min(2, n / 4) if d.shift else 0
    vo_a, vo_b, out = d.singers()
    early = d.arrival(n // 2)
    full = early or n / 2
    first = max(0.0, min(full, n / 2) - 2)  # the bar at which the flanger sets in
    tune_a = a["other"] * d.curve((d.mid - 1, 1), (d.mid, 0)) if d.clash else a["other"]
    top_a = tune_a + a.get("drums", 0)
    lo, wet = int(d.at(first)), d.curve((first, 0), (first + 1, 1))
    swept = top_a.copy()
    swept[lo:] = fx.flanger(top_a[lo:], 4 * d.m * d.beat(n / 2))
    top_a = d.sweep(top_a * (1 - wet) + swept * wet, ((full, 25), (n, 1200)), "high")
    top_a = top_a * d.curve((max(full, 0.5 * n), 1), (n, 0))
    d.splash(top_a * d.curve((0.6 * n, 0), (n - 0.5, 1), (n, 0)), 0.4, 2)
    ba_a, ba_b = d.hand_over("bass", d.bass_line(early), beat)
    top_b = b["other"] * (d.curve((d.mid - 1, 0), (d.mid, 1)) if d.clash else
                          d.curve((start, 0), (max(start + 1, min(full, n / 2)), 1)))
    if d.ai:
        top_b = top_b + b["drums"] * d.curve((min(start, full / 2), 0), (full - beat, 0.7), (full, 1))
    ya, yb = top_a + a["bass"] * ba_a, top_b + b["bass"] * ba_b
    if d.ai:
        ya, yb = ya + a["vocals"] * vo_a, yb + b["vocals"] * vo_b
        if out is not None:
            d.throw(a["vocals"], out, 2 * beat)
    return d.finish(ya, yb)


def _old(d, hit):
    """All of the old song up to bar `hit`, for the styles that do something to it before the new beat."""
    vo_a, _, out = d.singers(hit)
    ya = d.a["other"] + d.a["bass"] + d.a.get("drums", 0)
    if d.ai:
        ya = ya + d.a["vocals"] * vo_a
        if out is not None and out < hit - 1:
            d.throw(d.a["vocals"], out, 2 / d.m)
    return ya


def _last(d, hit, most=2, longest=9.0):
    """How many bars before the hit an effect on the old beat lasts."""
    return next((r for r in (most, 2, 1) if r < hit and d.at(hit) - d.at(hit - r) < longest * SR), 1)


def _gate(d):
    """The old song is chopped into bursts that get shorter and faster, and the new beat lands in the gap."""
    hit = d.until = d.moment() or d.n
    r = _last(d, hit)
    steps = np.concatenate([np.full(r * d.m, 0.5), np.full(2 * r * d.m, 0.25)])  # in beats
    edges = d.at(hit - r + np.concatenate([[0], np.cumsum(steps)]) / d.m)
    lo, hi = int(edges[0]), int(edges[-1])
    g = np.ones((d.total, 1), np.float32)
    g[lo:hi] = fx.gate(hi - lo, edges - edges[0], np.linspace(0.75, 0.45, len(steps)))
    g[hi:] = 0
    ya = _old(d, hit) * g
    d.splash(ya * d.curve((hit - r, 0), (hit - r + 0.25, 1), (hit, 1), (hit + 0.01, 0)), 0.35, 1.5)
    return d.finish(ya, d.held(hit, 1 if d.ai else 0.7))


def _half(d):
    """The old song drops to half speed for its last bars, then the new beat hits at full speed."""
    hit = d.until = d.moment() or d.n
    r = _last(d, hit)
    lo, hi = int(d.at(hit - r)), int(d.at(hit))
    k = np.linspace(0, 1, r * d.m + 1)  # its half beats become beats
    vo_a, _, out = d.singers(hit)
    tune = d.a["other"] + (d.a["vocals"] * vo_a if d.ai else 0)
    beat = d.a["bass"] + d.a.get("drums", 0)
    if d.ai and out is not None and out < hit - 1:
        d.throw(d.a["vocals"], out, 2 / d.m)
    ya = tune + beat
    slow = sum(fx.render(x[lo:lo + (hi - lo) // 2 + PAD], k * ((hi - lo) // 2), k * (hi - lo), None, tonal,
                         0.012)[:hi - lo] for x, tonal in ((tune, True), (beat, False)))
    edge = int(0.008 * SR)
    ramp = np.linspace(0, 1, edge, dtype=np.float32)[:, None]
    slow[:edge] = ya[lo:lo + edge] * (1 - ramp) + slow[:edge] * ramp
    slow[-edge:] *= 1 - ramp
    ya[lo:lo + len(slow)] = slow
    ya[lo + len(slow):] = 0
    ya = d.sweep(ya, ((hit - r, 20000), (hit, 3000)), "low")  # it sinks as it slows
    d.splash(ya * d.curve((hit - 1, 0), (hit, 1), (hit + 0.01, 0)), 0.4, 2)
    return d.finish(ya, d.held(hit, 1 if d.ai else 0.7))


def _breakdown(d):
    """The old beat and bass drop away and leave the melodies to themselves for a bar or two. Then the
    new beat comes in with a crash."""
    a, hit = d.a, d.moment() or d.n
    r = _last(d, hit)
    s = d.until = hit - r
    hi = int(d.at(hit))
    vo_a, _, out = d.singers(hit)
    cut, gone = d.curve((s - 0.02, 1), (s, 0)), d.curve((s, 1), (hit, 0))
    rhythm = a["bass"] + a.get("drums", 0)
    tune = a["other"] * gone
    loud = float(np.sqrt((sum(a.values())[int(d.at(max(0, s - 1))):int(d.at(s))] ** 2).mean()))
    d.throw(rhythm + a["other"], s, 2 / d.m, 0.9, 0.62)
    d.splash(tune * d.curve((s, 0), (s + 0.5, 1), (hit, 1), (hit + 0.01, 0)), 0.5, 2.5)
    ya = rhythm * cut + tune
    if d.ai:
        ya = ya + a["vocals"] * vo_a * gone
        if out is not None and out < hit - 1:
            d.throw(a["vocals"], out, 2 / d.m)
    crash = fx.impact(min(d.total - hi, int(2.5 * SR)))
    d.wet[hi:hi + len(crash)] += crash * loud * 0.5
    return d.finish(ya, d.held(hit))


def _phone(d):
    """The old song shrinks to the sound of a small radio, and the new beat opens everything up again. The
    new song climbs in little by little, however softly it starts: it would jump out of the small sound."""
    least = d.enters() + 6 if d.bed and d.n >= d.enters() + 10 else 0  # room for that before the beat hits
    hit = d.until = least and d.moment(least) or d.moment() or d.n
    r = _last(d, hit, 4, 16.0)
    s, lo, hi = hit - r, int(d.at(hit - r)), int(d.at(hit))
    ya = _old(d, hit)
    loud = float(np.sqrt((ya[lo:hi] ** 2).mean()))
    ya = d.sweep(d.sweep(ya, ((s, 25), (s + r / 2, 300), (hit, 400)), "high"),
                 ((s, 20000), (s + r / 2, 3600), (hit, 3000)), "low")
    ya[lo:hi] = _filled(ya[lo:hi], 0.6 * loud, 4)  # so narrow, it would nearly be gone
    ya = ya * d.curve((hit - 0.01, 1), (hit, 0))
    return d.finish(ya, d.held(hit, 1 if d.ai else 0.7, True))


def _scratch(d):
    """The new song's first beat is scratched in over the end of the old one, then let go on the bar line."""
    hit = d.until = d.moment() or d.n
    hi, beat = int(d.at(hit)), d.beat(hit - 1)
    ya, yb = _old(d, hit), d.held(hit, 1 if d.ai else 0.7)
    record = sum(d.b.values())[hi:hi + int(min(0.45 * SR, beat))]
    # (beats before the hit, length in beats): two pushes, two quick ones, and a last pull
    moves = [(d.at(hit - k / d.m), n * beat) for k, n in ((2, 0.5), (1.5, 0.5), (1, 0.25), (0.75, 0.25), (0.5, 0.5))]
    ya = ya * (1 - 0.4 * d.curve((hit - 2 / d.m - 0.02, 0), (hit - 2 / d.m, 1))) * \
        d.curve((hit - 0.01, 1), (hit, 0))
    return d.finish(ya + 0.9 * fx.scratch(record, moves, d.total), yb)


def _build(d):
    """The old song is caught in a loop that gets shorter and climbs, then the new one drops."""
    a, b, beat = d.a, d.b, 1 / d.m
    # under a long loop of A's beat, B is heard as it is, and gets its own beat early
    n = d.until = (d.bed and d.moment()) or d.n
    start = min(2, n / 4) if d.shift else 0
    r = 2 if n >= 8 or d.m == 3 else 1
    if d.at(n) - d.at(n - r) > 5.5 * SR:
        r = 1  # it thins out towards the drop, which must not take long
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
    if d.bed:
        yb = d.held(n)
        return d.finish(ya, yb * (1 - 0.5 * d.curve((s, 0), (n - beat, 1), (n - 0.01, 1), (n, 0))))
    quiet = d.sweep(b["other"], ((start, 300), (s, 1500)), "low")
    level = 0 if d.clash else 0.6
    yb = quiet * d.curve((start, 0), (s, level), (n - beat, 0.3 * level), (n - beat / 2, 0)) * (
        1 - drop) + sum(b.values()) * drop
    return d.finish(ya, yb)


def _filled(x, loudness, most):
    """A filter takes level away just when it should be building, so put it back."""
    now = np.sqrt(uniform_filter1d((x ** 2).mean(1), SR // 2, mode="nearest"))
    want = loudness * np.linspace(0.9, 1.0, len(x))
    return x * np.clip(want / (now + 1e-6), 1, most)[:, None].astype(np.float32)


def _tension(d, rolled, lo, hi, loudness):
    """Filter, reverb and rising noise over a roll between two samples, with a breath at the end."""
    y = rolled.copy()
    y[lo:hi] = fx.sweep(rolled[lo:hi], ((0, 40), (hi - lo, 900)), "high")
    y[lo:hi] = _filled(y[lo:hi], loudness, 5)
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


def _driven(p):
    """How much the drums carry the end of the old song, 0 to 1, going by its parts. 0.5 if there is no
    time to split it."""
    end = p.a_lo + int(p.solid * SR)
    lo = max(p.a_lo, end - 12 * SR)
    sa, _ = p.split(lo, p.a_end + PAD, 0)
    if not sa or end - lo < 2 * SR:
        return 0.5
    sa = {k: v[:end - lo] for k, v in sa.items()}
    ear = lambda x: float((sosfilt(_EAR, x, axis=0) ** 2).mean()) + 1e-9
    more = 10 * np.log10(ear(sa["drums"]) / ear(sa["bass"] + sa["other"] + sa["vocals"]))
    return float(np.clip((more + 12) / 12, 0, 1))


def _faster(ga, gb):
    """How many times as fast the new song is, as it is felt: twice as fast is the same pulse again."""
    if not (ga and gb):
        return 1.0
    r = ga.period / gb.period
    return float(r / 2 ** np.round(np.log2(r)))  # between 0.71 and 1.41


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
    fades = len(p.a) / SR - min(p.solid, p.once(p.bare, "bare")) > 3
    before, after = level_db(p.a[-8 * SR:], 0.5).mean(), level_db(p.b[d0:d0 + 4 * SR], 0.5)
    louder = after.mean() - before
    traits = dict(driven=_driven(p) if ga else 0.0, soft=1 - punch, fades=float(fades),
                  apart=min(1, abs(np.log(gb.period / ga.period)) / 0.5) if ga and gb else 0.5,
                  quiet=float(np.clip((before - after[:4].mean() - 8) / 8, 0, 1)),  # leaves a hole
                  punch=punch, faster=float(np.clip((_faster(ga, gb) - 1.1) / 0.3, 0, 1)))
    scores = {k: start + sum(w * traits[name] for name, w in adds.items())
              for k, (start, adds) in LEVEL.items() if ga or k in ("wash", "freeze")}
    scores["echo"] = 0.9 - 0.6 * abs(punch - 0.5) if ga else 0.45
    if ga:
        slower = gb.period / ga.period - 1 if gb else 0
        # a build-up wins the most head start back, which counts the more the less there is
        scores["build"] = 0.55 + 0.4 * punch + 0.3 * min(1, p.floor_gap / SR / 20)
        scores["brake"] = 0.5 + 0.25 * punch + 0.35 * float(np.clip((slower - 0.1) / 0.3, 0, 1))
        scores["riser"] = 0.5 + 0.25 * punch + 0.3 * float(np.clip(louder / 8, 0, 1))
    if p.free and not p.entries()[0][1]:
        scores["brake"] = 0.8  # it needs no beat to stop
    if p.entries()[0][1]:  # what stops or whirls the record away needs one that still plays
        calm = {k: v for k, v in scores.items() if k not in ("build", "brake", "spin", "wind")}
        scores = calm if any(p.on(k) for k in calm) else scores
    order = p.pick(scores)
    usual = p.budget
    for kind in order:
        for p.budget in sorted({usual, max(usual, p.worth)}):  # rather a few seconds more than a style that suits them less
            s = _wash(p) if kind == "wash" else _freeze(p) if kind == "freeze" else _hit(p, kind, ga, gb, d0)
            if s:
                s.note = p.told(scores, order)
                return s
    p.budget = usual
    return None


def _loudness(heard_through, x):
    """Decibels of x behind a filter: _EAR is less keen on deep bass, as the ear is, and _LOW hears nothing else."""
    return 10 * np.log10((sosfilt(heard_through, x, axis=0) ** 2).mean() + 1e-12)


def _hit(p, kind, ga, gb, d0, may_hold=True):
    """Echo out, loop build, riser, tape stop, backspin, reverse swell or wind-up, with B's first downbeat
    right after it."""
    per_a = ga.period if ga else 0.5
    per_b = gb.period if gb else per_a
    m = ga.meter if ga else 4
    tail = min(6 * SR, len(p.b) - d0 - SR // 10)
    ends = []
    real = len(p.a) / SR
    for t, under in p.entries():
        if under and kind in ("build", "brake", "spin", "wind"):
            continue
        if ga:
            k = np.floor((ga.index(t) + 0.35 - ga.down) / m) * m + ga.down
            early = not under and real - ga.at(k) > LEFT_OUT and not (p.short or p.leaving) and ga.at(k + m) < real + 0.1
            t = float(ga.at(k + m if early else k))
        ends.append((p.a_lo + int(t * SR), under))
    bar = int(m * per_a * SR)
    pattern = fx.roll_pattern(2 * m)
    # the roll's tempo leads into the new one, unless that is too far away
    goal = per_b if 0.6 < per_b / per_a < 1.65 else per_a
    done = (np.concatenate([[0], np.cumsum(pattern)[:-1]]) + np.array(pattern) / 2) / (2 * m)
    steps = np.array(pattern) * (per_a * (1 - done) + goal * done) * SR
    edges = np.concatenate([[0], np.cumsum(steps)])
    stop = int(np.clip(2 * per_a, 0.7, 1.4) * SR)
    pause = int((0.1 if kind == "brake" else 0.03) * SR)
    # how much faster the old record gets: up to the new tempo, if that is within reach
    speed = float(np.clip(_faster(ga, gb), 1.25, 1.42)) if _faster(ga, gb) > 1.05 else 1.3
    keep = 2 * bar

    usual = p.once(lambda: np.percentile([_loudness(_EAR, p.a[i:i + bar]) for i in range(
        0, max(1, len(p.a) - bar), bar)], 60), "bars", bar)

    def repeats(end):
        """Whether A's last bars before this can be repeated to win head start back. A repeat leaves the voice
        out, and so would cut off one that goes on up to here. And where little more than a bassline is left,
        it would only be empty for longer."""
        if p.short:
            return True
        full, sa = p.a_audio(end - keep, end), None
        if end - keep - PAD >= p.a_lo:
            sa = p.split(end - keep - PAD, end + PAD, 0)[0]
        voice = sa["vocals"][PAD:PAD + len(full)] if sa else 0 * full
        if _loudness(_EAR, full - voice) < usual - THIN:
            return False
        return kind == "build" or (voice[-int(per_a * SR):] ** 2).mean() <= 0.04 * (full ** 2).mean()
    ways = []  # (where A ends, repeats of its last two bars, what that may cost)
    low = p.floor_gap / SR
    for end, under in dict.fromkeys(ends):
        if under:
            ways.append((end, 0, p.budget if low > 0 else max(p.budget, p.worth), False, True))
            continue
        again = not p.leaving and may_hold and repeats(end)
        once = p.budget if again else max(p.budget, p.worth)  # rather a few seconds than bars that are not worth it
        more = low > 0 and again
        for hold in (0,) if p.leaving or not may_hold else (0, 1, 2) if not more else (3, 2, 1, 0) if low > 15 \
                else (1, 2, 0):
            if hold < 2 or p.short:  # three times the same is too much while there is another way
                ways.append((end, hold, p.budget if hold else once, hold and not more, False))
    # without a wish to win head start back, any end that can be played as it is comes before the first repeat
    for end, hold, budget, _, under in sorted(ways, key=lambda way: way[3]):
        s0 = end - keep
        if hold > 1 and hold * keep > LONGEST_LOOP * SR:
            continue
        if s0 - PAD < max(p.earliest, p.a_lo) or (hold and not ga):
            continue
        length = keep + hold * keep
        if kind == "build":
            length += int(edges[-1]) - bar
        elif kind in ("brake", "spin"):
            length += stop // 2 + pause
        elif kind == "wind":
            length -= bar - int(bar / (1 + (speed - 1) / 3))
        if p.b_start + d0 - s0 - length <= budget:
            break
    else:
        return None
    sa, _ = p.split(s0 - PAD, end + PAD, 0)
    full = p.a_audio(s0, end)
    band = full - sa["vocals"][PAD:PAD + len(full)] if sa else full  # never repeat a lyric
    if (hold or kind == "build") and (band ** 2).mean() < 0.15 * (full ** 2).mean():
        # hardly anything but the voice: repeating the rest would leave a hole of 8 dB or more
        return _hit(p, kind, ga, gb, d0, False) if hold and kind != "build" else None
    fade = int(0.006 * SR)

    def join(parts):
        out = parts[0].copy()
        for x in parts[1:]:
            x = x.copy()
            x[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)[:, None]
            out[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)[:, None]
            out = np.concatenate([out, x])
        return out

    def rung(a, at):
        """The voice is over at this sample, before the rest of the song: its last words ring out in an echo."""
        two = 2 * int(per_a * SR)
        edge = np.minimum(1, np.minimum(np.arange(two), np.arange(two)[::-1]) / fade)
        words = sa["vocals"][PAD + at - two:PAD + at] * edge[:, None].astype(np.float32)
        a = a.copy()
        a[at - two:] += 0.8 * fx.echo(words, 0.75 * per_a * SR, len(a) - at + two)
        return a
    a = join([full] + [band] * hold) if hold else full
    if sa and hold and kind != "build":
        a = rung(a, keep)
    last = band if hold else full
    r_len = 0
    if kind == "build":
        r_len = int(round(edges[-1]))
        source = band[-bar:] - (sa["bass"][PAD:PAD + len(full)][-bar:] * 0.3 if sa else 0)
        a = join([a[:-bar], fx.roll(source, edges, rise=4)])
    elif kind in ("brake", "spin"):
        half = stop // 2
        turn = fx.brake(last[-half:], stop) if kind == "brake" else _spun(a[-half - 2 * stop:-half], stop)
        a = np.concatenate([a[:-half], turn, np.zeros((pause, 2))])
        if kind == "spin":  # the record is grabbed, which is a cut, but not a click
            k = len(a) - pause - stop
            a[k - fade:k] *= np.linspace(1, 0, fade, dtype=np.float32)[:, None]
    elif kind == "wind":
        a = np.concatenate([a[:-bar], fx.wind(a[-bar:], speed)])
    n = len(a)
    d = Rack(n + tail)
    dry = np.zeros((d.total, 2), np.float32)
    dry[:n] = a
    beat = int(per_a * SR)
    if kind == "build":
        dry = _tension(d, dry, n - r_len, n, float(np.sqrt((source ** 2).mean())))
    elif kind == "echo":
        if not under:  # one that dies away is thin enough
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
    elif kind == "riser":
        rise = min(n - PAD, 2 * bar)
        loud = float(np.sqrt((dry[n - rise:n] ** 2).mean()))
        up = fx.sweep(dry[:n], ((n - rise, 25), (n, 900)), "high")[n - rise:]
        up = _filled(up, loud, 2.5) + fx.riser(rise) * loud * 0.45
        up[-SR // 16:] *= np.linspace(1, 0, SR // 16, dtype=np.float32)[:, None] ** 2
        dry[n - rise:n] = up
        d.splash(dry * np.clip((np.arange(d.total) - n + bar) / bar, 0, 1)[:, None].astype(np.float32), 0.35, 1.8)
        crash = fx.impact(min(tail, int(2.5 * SR)))
        d.wet[n:n + len(crash)] += crash * loud * 0.5
    elif kind == "reverse":  # the new song's first beat, backwards, so that it is drawn in
        rise = min(n - PAD, bar)
        loud = float(np.sqrt((dry[n - rise:n] ** 2).mean()))
        d.wet[n - rise:n] += fx.swell(p.b[d0:d0 + int(min(per_b, 0.6) * SR)], rise) * loud * 0.9
        dry[n - rise:n] *= np.linspace(1, 0.5, rise, dtype=np.float32)[:, None]  # the old song makes room
        dry[n - fade:n] *= np.linspace(1, 0, fade, dtype=np.float32)[:, None]
    elif kind == "wind":
        dry[n - fade:n] *= np.linspace(1, 0, fade, dtype=np.float32)[:, None]
        d.splash(dry * np.clip((np.arange(d.total) - n + bar // 2) / (bar // 2), 0, 1)[:, None].astype(np.float32),
                 0.3, 1.5)
    else:
        d.splash(np.pad(dry[:n - stop // 2], ((0, d.total - n + stop // 2), (0, 0))) *
                 np.clip((np.arange(d.total) - n + bar) / bar, 0, 1)[:, None].astype(np.float32), 0.35, 1.8)
    rest = min(p.a_end - end, int(min(UNDER, tail / SR - 0.3) * SR)) if under else 0
    if rest > SR // 2:  # the old song goes on underneath, without its bass, until it is gone
        x = p.a_audio(end - PAD, end + rest)
        x = (x - sosfiltfilt(_LOW, x, axis=0).astype(np.float32))[PAD:]
        x *= 0.8 * np.cos(np.linspace(0, np.pi / 2, rest, dtype=np.float32))[:, None]
        x[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)[:, None]
        dry[n:n + rest] += x
    y = _with_new_song(p, d, dry, n, d0, tail)
    detail = EFFECTS[kind] + (f", {ga.bpm:.0f} to {gb.bpm:.0f} BPM" if ga and gb else "")
    if hold:
        detail += f", last 2 bars played {hold + 1}x"
    if rest > SR // 2:
        detail += f", {'applause' if p.claps else 'old ending'} fades out under the new song"
    elif p.a_end - end > LEFT_OUT * SR:
        detail += f", {(p.a_end - end) / SR:.0f} s of its end left out"
    old = ticks(ga, p.a_lo - s0, 0, keep)
    old = np.concatenate([old + i * keep for i in range(hold + 1)])
    if kind == "build":           # the beats of the bar that the roll has taken the place of come faster
        roll = np.interp(np.arange(2 * m), np.concatenate([[0], np.cumsum(pattern)]), edges)
        old = np.concatenate([old[old < n - r_len - fade], n - r_len + roll])
    still = pause + stop if kind in ("brake", "spin") else 0
    beats = np.concatenate([old[old < n - still - 0.4 * per_a * SR], ticks(gb, n - d0, n, d.total)])
    return Splice(s0, y, p.b_start + d0 + tail, kind, detail, n, beats=beats)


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
    first, dies = p.entries()[0]  # a song that dies away is dissolved while there is still something to hear
    for t in ((first + 3,) if dies and not p.claps else ()) + p.ends():
        end = p.a_lo + int(t * SR)
        # without a beat on both sides, nothing can be out of step, so there is no hurry
        calm = not (p.steady(p.ga) and p.steady(p.gb)) and p.max_blend >= 20 and len(p.b) > 11 * SR
        for over in ((10.0, 8.0, 6.0) if calm else ()) + (4.0, 2.5, 1.5, 0.5):
            pre, over = int(max(5, over + 1) * SR), int(over * SR)
            s0 = end - pre
            if s0 - PAD >= max(p.earliest, p.a_lo) and p.b_start + over - end <= p.budget and \
                    len(p.b) > over + (10 if calm else 7) * SR:
                break
        else:
            continue
        break
    else:
        return None
    tail = (9 if calm else 6) * SR
    need = min(len(p.b), over + 8 * SR)
    sa, sb = p.split(s0 - PAD, end + PAD, need)
    total = pre + tail
    d = Rack(total)
    t = (np.arange(total) - pre) / SR  # 0 where the old song ends

    def fader(*pts):
        v = np.interp(t, [q[0] for q in pts], [q[1] for q in pts])
        return np.sin(np.pi / 2 * v)[:, None].astype(np.float32)
    dry = np.zeros((total, 2), np.float32)
    shift = 0
    if sa:  # drums would only smear, so they fade first and stay out of the reverb
        if p.on("key"):
            shift = _shift(harmony(sa["other"] + sa["bass"], sb["other"] + sb["bass"]))
        tonal = sa["other"] + sa["vocals"]
        marks = np.array([0, SR, pre - 2 * SR, pre])
        tonal = fx.render(tonal, marks + PAD, marks, np.array([0, 0, 1, 1]) * shift, True)
        dry[:pre] = tonal
        rhythm = np.zeros_like(dry)
        rhythm[:pre] = (sa["drums"] + sa["bass"])[PAD:PAD + pre]
        old = dry * fader((-3, 1), (0, 0)) + rhythm * fader((-3.5, 1), (-1.5, 0))
    else:
        dry[:pre] = p.a_audio(s0, end)
        old = dry * fader((-3, 1), (0, 0))
    d.splash(dry * fader((-4.5, 0), (-2, 1), (-0.05, 1), (0, 0)), 0.9, 8 if calm else 5)
    b = np.zeros((total, 2), np.float32)
    b[pre - over:] = p.b[:over + tail]
    lift = over / SR
    new = fx.sweep(b, ((pre - over, 350), (pre, 25)), "high") * fader((-lift, 0), (0, 1))
    new[pre + SR // 2:] = b[pre + SR // 2:]
    end_f = np.ones(total, np.float32)
    end_f[-tail:] = np.cos(np.linspace(0, np.pi / 2, tail)) ** 2
    y = limit(old + new + d.wet * end_f[:, None])
    y[-SR // 10:] = b[-SR // 10:]
    detail = f"Reverb Wash, {(over + tail) / SR:.0f} s"
    if shift:
        detail += f", key shifted {shift:+d}"
    beats = np.concatenate([ticks(p.ga if p.steady(p.ga) else None, p.a_lo - s0, 0, pre - 2 * SR),
                            ticks(p.gb if p.steady(p.gb) else None, pre - over, pre, total)])
    return Splice(s0, y, p.b_start + over + tail, "wash", detail, pre, beats=beats)


def _freeze(p):
    """The old song's last chord is held still, and the new song begins underneath it."""
    pre, tail, hold = 3 * SR, 7 * SR, 5 * SR
    for t, _ in p.entries():
        end = p.a_lo + int((min(t, p.claps) if p.claps else t) * SR)
        s0 = end - pre
        if s0 - PAD >= max(p.earliest, p.a_lo) and p.b_start - end <= p.budget and len(p.b) > tail + SR:
            break
    else:
        return None
    old = p.a_audio(s0, end)
    if level_db(old[-SR // 2:], 0.5).mean() < np.percentile(level_db(p.a, 0.5), 60) - 15:
        return None  # it has all but faded away: there is no chord left to hold
    sa, _ = p.split(s0 - PAD, end + PAD, 0)
    # drums held still are only noise, so they are left out where the parts are known
    chord = (sa["other"] + sa["vocals"] + sa["bass"])[PAD:PAD + pre] if sa else old
    rise, size, step = SR // 2, int(0.4 * SR), SR // 10
    # the last moment at which it is about as strong as it gets: the very end may be only its echo, or a bass note
    spots = np.arange(len(chord), size + SR, -step)
    fourth = size // 4  # all of it has to sound: with a song that stops halfway through, next to nothing would be held
    level = np.array([min(_loudness(_EAR, chord[j:j + fourth]) for j in range(k - size, k - fourth + 1, fourth)) for k in spots])
    at = int(np.argmax(level >= level.max() - 4))
    usual = p.once(lambda: np.percentile([_loudness(_EAR, p.a[i:i + SR]) for i in range(0, len(p.a) - SR, SR)], 60), "usual")
    if level[at] < usual - FAINT:
        return None  # nobody would hear that a chord is held
    late = len(chord) - int(spots[at])  # what follows it has died away, and the held chord takes its place
    if late:
        s0, end = s0 - late, end - late
        if s0 - PAD < max(p.earliest, p.a_lo) or p.b_start - end > p.budget:
            return None
        old = p.a_audio(s0, end)
    k = int(spots[at])
    held = fx.freeze(chord[k - size:k], rise + hold)
    held *= 10 ** (np.clip(usual - 5 - _loudness(_EAR, held[:2 * SR]), -6, 12) / 20)
    held *= np.interp(np.arange(len(held)), [0, rise, rise + int(2.5 * SR), len(held)], [0, 1, 1, 0])[:, None].astype(
        np.float32) ** 2
    y = np.zeros((pre + tail, 2), np.float32)
    y[:pre] = old
    y[pre - rise // 2:pre] *= np.linspace(1, 0, rise // 2, dtype=np.float32)[:, None] ** 2
    y[pre - rise:pre + hold] += held
    b = p.b[:tail]
    # the new song comes up under the chord, and is itself at the end
    y[pre:] += b * np.interp(np.arange(tail), [0, 3 * SR], [0.5, 1])[:, None].astype(np.float32)
    y = limit(y)
    y[-SR // 10:] = b[-SR // 10:]
    beats = np.concatenate([ticks(p.ga if p.steady(p.ga) else None, p.a_lo - s0, 0, pre - rise),
                            ticks(p.gb if p.steady(p.gb) else None, pre, pre + SR, pre + tail)])
    return Splice(s0, y, p.b_start + tail, "freeze", f"Freeze, {hold / SR:.0f} s", pre, beats=beats)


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
    for t in p.ends():
        out = p.a_lo + int(t * SR)
        for sec in (5.0, 3.5, 2.0):
            n = int(sec * SR)
            if out - n < p.earliest or len(p.b) < 2 * n or p.b_start - out + n > p.budget:
                continue
            y = limit(crossfade(p.timeline.get(out - n, out), p.b[:n]))
            return Splice(out - n, y, p.b_start + n, "fade", f"{sec:g} s crossfade", n // 2)
    start = max(p.a_end, p.earliest)  # what is left of the silence, if part of it has been heard
    if 0 < p.b_start - start <= p.budget:
        return Splice(start, np.zeros((0, 2), np.float32), p.b_start, "join", "gap removed")
    return None
