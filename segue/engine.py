"""The part that sits between Apple Music and your speakers. Knows nothing about Windows or audio
devices, so it can be driven by the real app or by a simulation.

    feed()     captured audio goes in
    read()     mixed audio comes out, `lead` seconds later
    track()    "a new song has started", from the system media session
    tick()     does the thinking; call it regularly from a worker thread
"""
from dataclasses import dataclass, field
import logging
import threading
import time

import numpy as np

from . import SR
from .analysis import find_boundary
from .mixer import B_WINDOW, EFFECTS, Splice, make_transition
from .timeline import Timeline

log = logging.getLogger("segue")
SILENCE = 2e-4
B_SHORT = 17  # seconds of the next song that are enough to loop its opening
BRIEF = 20    # a track shorter than this, in seconds, is an interlude or was skipped


@dataclass
class Track:
    title: str
    artist: str = ""
    album: str = ""
    start: int = 0       # sample at which it takes over in the captured audio
    hint: int = 0
    prev_end: int = 0
    skipped: bool = False
    finished: bool = False   # the previous song is known to have played to its end
    brief: bool = False      # a short track that is left as recorded
    state: str = "new"   # new, located, done
    how: str = ""        # what was done, for display
    stems: tuple = None  # (first sample, parts) of the end of the previous song

    @property
    def key(self):
        return self.title, self.artist


@dataclass
class Status:
    state: str = "waiting"   # waiting, buffering, playing, paused
    lead: float = 0.0
    target: float = 0.0
    now: Track = None
    next: Track = None
    filling: bool = False


class Engine:
    def __init__(self, listener, lead=60.0, max_blend=24.0, on_need_next=lambda: None,
                 on_filled=lambda: None, effects=tuple(EFFECTS)):
        self.listener = listener
        self.target = int(lead * SR)
        self.max_blend = max_blend
        self.effects = effects
        self.recent = []           # styles of the latest transitions, newest first
        self.on_need_next = on_need_next
        self.on_filled = on_filled
        self.lock = threading.RLock()
        self.tl = Timeline(lead + 180)
        self.p = 0                 # playhead, in captured samples
        self.splice = None         # the splice being played
        self.splice_pos = 0
        self.pending = []          # rendered splices ahead of the playhead
        self.tracks = []
        self.state = "waiting"
        self.paused = False        # nothing is played
        self.filling = False       # paused, but still listening to rebuild the head start
        self.asked_at = None       # when the player was last asked to stop because we are full
        self.gate = True           # swallow silence until music arrives
        self.ended = False
        self.skip = False
        self.last_note = ""

    # -- capture side ---------------------------------------------------------------------------
    def feed(self, x):
        with self.lock:
            if self.ended or (self.paused and not self.filling):
                return
            if self.gate:
                loud = np.flatnonzero(np.abs(x).max(1) > SILENCE)
                if not len(loud):
                    return
                x = x[loud[0]:]
                self.gate = False
            # never overwrite audio that has not been heard yet
            room = self.tl.cap - (self.tl.head - self._oldest_needed()) - SR
            self.tl.append(x[:max(0, room)])
            if self.state == "waiting":
                self.state = "buffering"

    def _oldest_needed(self):
        return self.p if self.splice is None else min(self.p, self.splice.src_in)

    def track(self, title, artist="", album="", skipped=False, finished=False):
        with self.lock:
            t = Track(title, artist, album, hint=self.tl.head, skipped=skipped,
                      finished=finished)
            if self.tracks and self.tracks[-1].key == t.key and \
                    self.tl.head - self.tracks[-1].hint < 5 * SR:
                return  # the same change reported twice
            if not self.tracks:
                t.state, t.start = "done", 0
            self.tracks.append(t)
            self.ended = False
            if skipped:
                self.skip = True

    # -- transport ------------------------------------------------------------------------------
    def hold(self):
        """Silence the speakers but keep listening until the head start is full. The player is then
        asked to stop, and listening goes on until it has, so that no music is lost."""
        with self.lock:
            if not self.paused:
                self.paused = True
                self.filling, self.asked_at = not self.ended, None

    def pause(self):
        """The player has stopped."""
        with self.lock:
            if self.filling or not self.paused:
                self.paused, self.filling, self.asked_at = True, False, None
                if not self.gate:
                    self.tl.drop_trailing_silence(2.0, self.p)
                self.gate = True

    def resume(self, keep_ended=False):
        with self.lock:
            self.paused = self.filling = False
            self.asked_at = None
            if not keep_ended:
                self.ended = False

    def finish(self):
        """The queue has ended: play out what is stored."""
        with self.lock:
            self.ended = True
            self.filling = False
            self.gate = True

    def quiet_for(self, limit=3.0):
        """Seconds of silence at the end of the capture."""
        with self.lock:
            x = np.abs(self.tl.get(self.tl.head - int(limit * SR), self.tl.head)).max(1)
        loud = np.flatnonzero(x > SILENCE)
        return (len(x) - 1 - loud[-1]) / SR if len(loud) else limit

    def next(self):
        """Move on as soon as a transition into the next song is ready."""
        with self.lock:
            s = self.splice
            if self.skip or (s is not None and self.splice_pos < s.b_at):
                return  # already on the way to the next song
            self.skip = True
            pos = self._position()  # past the song that a transition is bringing in right now
            ask = not any(t.state != "done" or t.start > pos for t in self.tracks[1:])
        if ask:
            self.on_need_next()

    # -- speaker side ---------------------------------------------------------------------------
    @property
    def lead(self):
        """Samples of finished audio between the listener and the newest capture."""
        if self.splice is not None:
            return len(self.splice.audio) - self.splice_pos + self.tl.head - self.splice.src_in
        return self.tl.head - self.p

    def read(self, n):
        out = np.zeros((n, 2), np.float32)
        with self.lock:
            if self.paused:
                return out
            if self.state in ("waiting", "buffering"):
                if not (self.lead >= self.target or (self.ended and self.lead > 0)):
                    return out
                self.state = "playing"
            i = 0
            while i < n:
                if self.splice is not None:
                    k = min(n - i, len(self.splice.audio) - self.splice_pos)
                    out[i:i + k] = self.splice.audio[self.splice_pos:self.splice_pos + k]
                    self.splice_pos += k
                    i += k
                    if self.splice_pos >= len(self.splice.audio):
                        self.p, self.splice = self.splice.src_in, None
                    continue
                stop = self.pending[0].src_out if self.pending else self.tl.head
                k = min(n - i, stop - self.p)
                if k > 0:
                    out[i:i + k] = self.tl.get(self.p, self.p + k)
                    self.p += k
                    i += k
                elif self.pending:
                    self.splice, self.splice_pos = self.pending.pop(0), 0
                else:  # caught up with the capture
                    self.state = "waiting" if self.ended else "buffering"
                    self.gate = self.gate or self.ended
                    break
        return out

    # -- thinking -------------------------------------------------------------------------------
    def tick(self):
        """Locate song boundaries and prepare at most one transition."""
        with self.lock:
            self._forget()
            now = time.monotonic()
            full = self.filling and self.lead >= self.target and \
                (self.asked_at is None or now - self.asked_at > 2)
            if full:
                self.asked_at = now
        if full:
            self.on_filled()
        with self.lock:
            job = self._next_job()
        if job:
            self._prepare(*job)
        else:
            self._separate_early()
        self._try_skip()

    def _separate_early(self):
        """Use the wait for the next song's opening to split the end of this one into parts."""
        if self.listener.stem_model is None:
            return
        with self.lock:
            t = next((t for t in self.tracks if t.state == "located"), None)
            if t is None or t.stems is not None:
                return
            seconds = self.max_blend + 4
            wait = B_SHORT - (self.tl.head - t.start) / SR
            if seconds / max(self.listener.stem_speed, 1e-3) > wait - 1:
                return
            a = max(self.tl.tail, int(t.prev_end - seconds * SR))
            if t.prev_end - a < SR:
                return  # nothing worth splitting, and the model fails on empty input
            x = self.tl.get(a, t.prev_end)
        t.stems = a, self.listener.stems(x)

    def _next_job(self):
        for i, t in enumerate(self.tracks):
            if t.state == "new" and self.tl.head >= t.hint + int(2.5 * SR):
                t.prev_end, t.start = find_boundary(self.tl, t.hint)
                t.state = "located"
            if t.state != "located":
                continue
            later = self.tracks[i + 1] if i + 1 < len(self.tracks) else None
            brief = later and later.hint - t.start < BRIEF * SR
            if brief and later.finished:  # an interlude, too short to mix in and out of
                t.brief, t.state, t.how = True, "done", "left as recorded, short track"
                continue
            if brief:
                # Too short to be worth hearing: the listener was skipping through songs.
                if later.state == "new":
                    if self.tl.head < later.hint + int(2.5 * SR):
                        return None
                    _, later.start = find_boundary(self.tl, later.hint)
                    later.state = "located"
                if t.prev_end > self.p:
                    later.prev_end, later.skipped = t.prev_end, True
                    self.tracks.pop(i)
                    return None
            enough = self.tl.head - t.start >= B_WINDOW * SR
            # Low on head start: work with what there is rather than miss the change.
            urgent = self.tl.head - t.start >= B_SHORT * SR and \
                t.prev_end - self.p < (self.max_blend + 12) * SR
            if enough or urgent or self.ended:
                return i, t
            return None
        return None

    def _prepare(self, i, t):
        prev, began = self.tracks[i - 1], time.monotonic()
        with self.lock:
            t.state = "done"
            lead, p = self.lead, self._position()
        gap = t.start - t.prev_end
        if prev.album and prev.album == t.album and not t.skipped and gap < 0.05 * SR:
            t.how = "left as recorded, same album"
            return
        if prev.brief:
            t.how = "left as recorded, after a short track"
            return
        # Leave room to compute. If the playhead is already past this, the change is left alone.
        earliest = p + int(8 * SR)
        reserve = max(min(self.target, 45 * SR), self.target - 12 * SR)
        budget = max(0, lead - reserve)
        if self.skip:  # the unheard part of the old song is being dropped anyway
            budget = max(budget, 18 * SR)
        s = make_transition(
            self.tl, self.listener, t.prev_end, t.start, earliest, budget,
            floor_gap=max(0, self.target - 6 * SR - lead), max_blend=self.max_blend,
            time_left=lambda s0: (s0 - self._position()) / SR - 1,
            a_stems=t.stems, effects=self.effects, recent=tuple(self.recent))
        t.stems = None
        with self.lock:
            if s is None:
                t.how = "played straight through"
            elif s.src_out < self._position() + int(0.1 * SR):
                t.how = "played straight through"
                log.info("transition into %s was ready too late", t.title)
            else:
                self.pending.append(s)
                self.recent = [s.kind] + self.recent[:2]
                t.how = s.detail
        log.info("%s -> %s: %s (lead %.1f s, took %.1f s)", prev.title, t.title, t.how,
                 lead / SR, time.monotonic() - began)

    def _position(self):
        return self.p if self.splice is None else self.splice.src_in

    def _try_skip(self):
        with self.lock:
            if not self.skip or self.splice is not None or self.state != "playing":
                return
            if self.pending:
                s, n = self.pending[0], int(0.3 * SR)
                if s.src_out - self.p > 2 * n:
                    u = np.linspace(0, np.pi / 2, n, dtype=np.float32)[:, None]
                    x = self.tl.get(self.p, self.p + n) * np.cos(u) + \
                        self.tl.get(s.src_out - n, s.src_out) * np.sin(u)
                    self.splice, self.splice_pos = Splice(self.p, x, s.src_out, "skip"), 0
                self.skip = False
                return
            ahead = [t for t in self.tracks[1:] if t.start > self.p or t.state != "done"]
            if ahead and all(t.state == "done" for t in ahead):  # no transition was made: cut to it
                t = ahead[0]
                n = int(0.3 * SR)
                u = np.linspace(0, np.pi / 2, n, dtype=np.float32)[:, None]
                x = self.tl.get(self.p, self.p + n) * np.cos(u) + \
                    self.tl.get(t.start, t.start + n) * np.sin(u)
                self.splice, self.splice_pos = Splice(self.p, x, t.start + n, "skip"), 0
                self.skip = False

    def _forget(self):
        while len(self.tracks) > 1 and self.tracks[1].state == "done" and \
                self.tracks[1].start < self.p - 60 * SR:
            self.tracks.pop(0)

    # -- display --------------------------------------------------------------------------------
    def status(self):
        with self.lock:
            pos = self.p
            if self.splice is not None:
                s = self.splice
                pos = s.src_in if self.splice_pos >= s.b_at else s.src_out
            now = nxt = None
            for t in self.tracks:
                if t.state == "done" and t.start <= pos:
                    now = t
                elif nxt is None:
                    nxt = t
            state = "paused" if self.paused else self.state
            return Status(state, self.lead / SR, self.target / SR, now, nxt, self.filling)
