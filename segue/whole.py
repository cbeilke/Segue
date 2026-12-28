"""Listen first: record as much as there is, then plan the way through all of it with every song known.

Live, Segue is a minute or a few ahead, so the next song's drop may come too late to be used, and what
follows after that is not known at all. Here nothing has to be hurried."""
import ctypes
from functools import lru_cache
from dataclasses import dataclass, field

import numpy as np

from . import SR
from .analysis import chroma
from .drops import EARLIEST, MAX_TEMPO, _beats_near, find_drops, kicks, listen_for_drops, \
    strength, weaker
from .mixer import MIN_CONFIDENCE, _shift

HEARD = 45         # seconds of a song that are heard at least
LIKED = 100        # and what suits most of them, when it is left at a drop
LENGTHY = 15 * 60  # a "song" longer than this is a mix already, and is left as it is
REST = 30          # seconds that have to follow the drop at which a song is entered
# Without EDM mode a song is played whole, unless its drop and the next song's are clearly made for each other
SURE_HEARD = 90    # seconds of the song that are heard at least
SURE_TEMPO = 1.1   # tempo difference; 130 to 141 BPM was liked
SURE_RISE = 10     # decibels by which the bass has to rise at both; many drops at 140 BPM have 10 or 11
SURE_POWER = 4.5, 4  # decibels by which the new drop may be softer, in the bass and overall
SURE_KICKS = 0.35  # how far apart kicks() of both drops may be: house does not lead into half-time dubstep
COOL_DROP = {2: 0.4, 3: 0.2, 4: 0.1}  # what drop to drop is worth less so many mixes after the last one; it is
                   # worth 1.4 or so. mixer.COOL has the same for the other kinds
EDM_KICKS = 0.5    # the same in EDM mode; up to a1.01 any two would do, and 11 of 51 mixes were further apart
SURE_CHORDS = 0.6  # how well the notes around both drops go together; 0.53 is usual for any two songs
ROOM = 8e9         # bytes of memory that a recording takes at most, which is eleven and a half hours
KEEP_FREE = 3e9    # bytes of memory that are left to everything else
KEEP_GIVE = 1.5e9  # bytes that Windows can still promise, page file included; it usually makes that larger in time


class Record:
    """Like Timeline, but without an end. Keeps 16 bits per sample, which takes 0.7 GB per hour."""
    BLOCK = 10 * SR

    def __init__(self):
        self.blocks, self.first, self.head = [], 0, 0   # `first` is the number of the oldest block
        self.cap = int(ROOM // 4)  # samples, of two channels with two bytes each

    @property
    def tail(self):
        return min(self.head, self.first * self.BLOCK)

    def larger(self, seconds):
        self.cap = max(self.cap, int(seconds * SR))
        return self

    def append(self, x):
        while len(x):
            i, at = divmod(self.head, self.BLOCK)
            while len(self.blocks) <= i - self.first:
                self.blocks.append(np.zeros((self.BLOCK, 2), np.int16))
            n = min(len(x), self.BLOCK - at)
            self.blocks[i - self.first][at:at + n] = np.round(np.clip(x[:n], -1, 1) * 32767)
            self.head += n
            x = x[n:]

    def get(self, a, b):
        a, b = int(a), int(b)
        out = np.zeros((max(0, b - a), 2), np.float32)
        at, hi = max(a, self.tail), min(b, self.head)
        while at < hi:
            i, k = divmod(at, self.BLOCK)
            n = min(hi - at, self.BLOCK - k)
            out[at - a:at - a + n] = self.blocks[i - self.first][k:k + n] / np.float32(32767)
            at += n
        return out

    def drop_trailing_silence(self, max_seconds, floor, threshold=1e-4):
        lo = max(self.tail, self.head - int(max_seconds * SR), int(floor))
        loud = np.flatnonzero(np.abs(self.get(lo, self.head)).max(1) > threshold)
        old, self.head = self.head, int(lo + (loud[-1] + 1 if len(loud) else 0))
        return old - self.head

    def forget(self, before):
        """Give the memory of what has been heard back."""
        while self.blocks and (self.first + 1) * self.BLOCK <= before:
            self.blocks.pop(0)
            self.first += 1

    def fade_out(self, seconds):
        """For a recording that breaks off in the middle of a song."""
        lo = max(self.tail, self.head - int(seconds * SR))
        x = self.get(lo, self.head)
        self.head = lo
        self.append(x * np.linspace(1, 0, len(x), dtype=np.float32)[:, None] ** 2)


def _memory(field):
    class Status(ctypes.Structure):
        _fields_ = [("size", ctypes.c_ulong), ("load", ctypes.c_ulong)] + \
            [(n, ctypes.c_ulonglong) for n in ("total", "free", "limit", "give", "c", "d", "e")]
    s = Status()
    s.size = ctypes.sizeof(s)
    try:
        return getattr(s, field) if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)) else None
    except AttributeError:
        return None


def memory_left():
    """Bytes of memory that are free, or None when Windows does not say."""
    return _memory("free")


def memory_to_give():
    """Bytes that Windows can still promise to programs, or None. What they reserve counts, used or not. When this
    is used up, every request fails, even with memory free."""
    return _memory("give")


@dataclass(eq=False)
class Drop:
    at: int                  # sample
    gain: float              # decibels by which the bass rises
    period: float            # seconds per beat
    notes: np.ndarray = None # how much there is of each of the 12 notes around it
    power: tuple = None      # decibels of the bass and of everything
    kicks: float = None      # how much the bass drum repeats from one beat to the next


@dataclass
class Song:
    start: int
    end: int
    drops: list = field(default_factory=list)
    joined: bool = False     # runs on into the next one, as on an album without gaps


def study(tl, listener, start, end):
    """The drops of a song that another one can be mixed in at, or that can lead into another one's."""
    if not 2 * REST * SR <= end - start <= LENGTHY * SR:
        return []
    x, out = tl.get(start, end), []
    found = list(listen_for_drops(x, listener)[0])
    # a song that changes its tempo, or halves it for the drop, shows some only in shorter stretches
    for at in range(0, len(x) - 14 * SR, 14 * SR):
        part = x[at:at + 28 * SR]
        found += [(s + at / SR, gain) for s, gain in find_drops(part, listener.beats(part))
                  if all(abs(s + at / SR - d) > 4 for d, _ in found)]
    found = [(start + int(s * SR), gain) for s, gain in sorted(found)]
    power = {at: strength(tl, at, end) for at, _ in found}
    best = max((p for p in power.values() if p), default=None, key=sum)
    for at, gain in found:
        if power[at] is None or weaker(power[at], best):
            continue
        _, grid = _beats_near(tl, listener, start, at, end)
        if grid is None or grid.confidence < MIN_CONFIDENCE:
            continue
        near = tl.get(max(start, at - 8 * SR), min(end, at + 8 * SR))
        if listener.stem_model is not None and listener.stem_speed > 2:  # else it would fall behind
            parts = listener.stems(near)
            near = parts["other"] + parts["bass"]
        notes = chroma(near)
        out.append(Drop(at, gain, grid.period, notes if notes.std() > 1e-9 else None,
                        power[at], kicks(tl, at, end, grid.period)))
    return out


@lru_cache(20000)
def fit(a, b, sure=False):
    """How well drop `a` leads into drop `b`, about 0 to 2, or None when it cannot. With `sure`, also
    None when it can but does not clearly suit both."""
    if weaker(b.power, a.power):
        return None
    if sure and (min(a.gain, b.gain) < SURE_RISE or a.power is None or b.power is None or
                 any(x - y > most for x, y, most in zip(a.power, b.power, SURE_POWER))):
        return None
    pa = a.period / 2 if 60 / a.period < 90 else a.period
    ratio = min((abs(np.log2(b.period * k / pa)) for k in (0.5, 1, 2)))
    if ratio > np.log2(SURE_TEMPO if sure else MAX_TEMPO):
        return None
    chords, shift = 0.2, 0
    if a.notes is not None and b.notes is not None:
        fits = {d: float(np.corrcoef(np.roll(a.notes, d), b.notes)[0, 1]) for d in range(-2, 3)}
        shift = _shift(fits)
        chords = fits[shift]
    apart = 0.0 if a.kicks is None or b.kicks is None else abs(a.kicks - b.kicks)
    if apart > (SURE_KICKS if sure else EDM_KICKS) or sure and chords < SURE_CHORDS:
        return None
    return 1 - 0.5 * apart + 0.7 * chords - 0.1 * abs(shift) - 0.6 * ratio / np.log2(MAX_TEMPO) + \
        0.3 * min(1.0, b.gain / 20)


def why(a, b):
    """For the log: what fit() has compared."""
    def two(x, y, form):
        return " and ".join("?" if v is None else format(v, form) for v in (x, y))
    chords = "?" if a.notes is None or b.notes is None else format(
        max(np.corrcoef(np.roll(a.notes, d), b.notes)[0, 1] for d in range(-2, 3)), ".2f")
    return f"kicks {two(a.kicks, b.kicks, '.2f')}, rise {two(a.gain, b.gain, '.0f')} dB, chords {chords}"


def _played(seconds):
    """What a stretch of a song of this length is worth."""
    return -0.6 * min(2.0, ((seconds - LIKED) / LIKED) ** 2)


def route(songs, entry, dropped=False, refused=(), soonest=0, sure=False, vary=False, ago=9):
    """The best way through the songs: for each change (drop to leave at, drop to enter at), or None
    for an ordinary change from the end of one song to the start of the next.

    entry    sample at which the first song is entered, at a drop or not
    soonest  sample before which it is not left at a drop
    refused  pairs of samples of drops that turned out not to go together
    sure     only where it clearly suits both songs: the first is past its middle, and the second is
             entered before its own, so that most of both is heard
    vary     never from drop to drop twice in a row, and less gladly soon again
    ago      how many mixes before the first change the last one was: 1 for the one right before it
    """
    known, heard = {}, SURE_HEARD if sure else HEARD

    def best(k, at, dropped, ago):
        """(worth, changes) from song k on, when that is entered at a sample, at a drop or not."""
        if k == len(songs) - 1:
            return 0.0, ()
        ago = min(ago, 5) if vary else 5
        if (k, at, ago) in known:
            return known[k, at, ago]
        a, b = songs[k], songs[k + 1]
        worth, after = best(k + 1, b.start, False, ago + (not a.joined))  # there is no mix between joined songs
        top = worth + _played(min(LIKED, (a.end - at) / SR)), (None,) + after
        # one drop of each song is heard in full before it is left at another
        for d in () if ago == 1 else a.drops if dropped else a.drops[1:]:
            if d.at - at < heard * SR or d.at < soonest or \
                    sure and (a.joined or 2 * d.at < a.start + a.end):
                continue
            for e in b.drops:
                if e.at - b.start < EARLIEST * e.period * SR or b.end - e.at < REST * SR or \
                        (d.at, e.at) in refused or sure and 2 * e.at > b.start + b.end:
                    continue
                f = fit(d, e, sure)
                if f is None:
                    continue
                worth, after = best(k + 1, e.at, True, 1)
                s = (d.at - at) / SR
                worth += f + _played(min(LIKED, s) if sure else s) - COOL_DROP.get(ago, 0)
                if worth > top[0]:
                    top = worth, ((d, e),) + after
        known[k, at, ago] = top
        return top
    return list(best(0, entry, dropped, ago)[1]) if songs else []
