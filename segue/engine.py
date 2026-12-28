"""The part that sits between the music app and your speakers. Knows nothing about Windows or audio
devices, so it can be driven by the real app or by a simulation.

    feed()     captured audio goes in
    read()     mixed audio comes out, `lead` seconds later
    track()    "a new song has started", from the system media session
    tick()     does the thinking; call it regularly from a worker thread
"""
from dataclasses import dataclass, field
import logging
import random
import threading
import time

import numpy as np

from . import SR
from .analysis import find_boundary
from .drops import EARLIEST, listen_for_drops, mix_drops, rhythm, strength, weaker
from .mixer import B_WINDOW, EFFECTS, Splice, make_transition
from .timeline import Timeline
from .whole import EDM_KICKS, HEARD, KEEP_FREE, KEEP_GIVE, Record, Song, memory_left, memory_to_give, route, study, why

log = logging.getLogger("segue")
SILENCE = 2e-4
B_SHORT = 17  # seconds of the next song that are enough to loop its opening
B_LEAST = 9   # the same when skipping has used up the head start: enough for an effect
EARLY = 3     # seconds that have to be stored when the listener starts the music before the head start is full
LOW = 45      # seconds of head start below which the old song's end is repeated to win some back
B_LEAVE = 20  # the same when the listener has asked to move on
DROP_LEAD = 80  # head start that a drop to drop mix needs; the next song's intro uses it up
DROP_AWAY = 75  # how far ahead a drop has to be, so that the next song can be heard up to its own;
                # less by as much of the next song as is stored already
DROP_SOON = 45  # the same when the next song has begun by itself
DROP_HEARD = 13  # how much of a drop is heard before the player moves on, if there is time
DROP_LATE = 18  # when the drop is this near and the next song has none yet, it is too late: what
                # is left of the head start after the mix would be too little for the next change
DROP_TOLD = 14  # seconds of a drop that are enough to tell its rhythm, however slow it is
CUT = 30      # seconds of head start above which moving on cuts the old song short. Below, its end is
              # near anyway, and is needed to win head start back
LENGTHS = 8, 40  # seconds that a mix may last at most, from one end of the slider to the other
ENDED = 20    # seconds of silence after the last song before a recorded mix starts by itself
LOOK = 3      # changes of a recorded mix that are kept ready
ALONE = 600   # seconds without anybody at the PC after which a mix that is ready waits for Play
BRIEF = 20    # a track shorter than this, in seconds, is an interlude or was skipped
STOPS = 4     # seconds that a player may take to stop, once a recording is over
JOINS = 15    # seconds of live music within which its first title has to arrive, after a recorded mix
WAITS = 20    # seconds that music which stops while the head start still fills has to come back, before
              # the little that is stored is played
AGAIN = 20    # seconds after which a player that did not start again is asked once more, twice at most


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
    hurried: bool = False    # planned after the listener asked to move on
    dropped: bool = False    # came in on its drop
    tried: bool = False      # EDM mode is done with it
    state: str = "new"   # new, located, done
    how: str = ""        # what was done, for display
    kind: str = ""       # Splice.kind of the mix into it, if there is one
    stems: tuple = None  # (first sample, parts) of the end of the previous song
    drops: list = None   # its drops, once it was looked at as a whole
    entry: int = 0       # sample at which a recorded mix enters it
    number: int = 0      # its place in a recorded mix
    end: int = 0         # sample at which it ends, going by the player's clock; 0 if that is not known
    length: float = 0.0  # seconds that the mix into it may last, when that is left to chance

    @property
    def key(self):
        return self.title, self.artist


def joined(a, b):
    """Whether a song runs on into the next one, as on an album without gaps."""
    return bool(a.album and a.album == b.album and not b.skipped and b.start - b.prev_end < 0.05 * SR)


@dataclass
class Hunt:
    """A drop to drop mix that the listener has asked for."""
    song: Track              # the song whose drop is wanted
    drop: int = None         # where that is, once found
    asked: bool = False      # the player was asked for the next song
    auto: bool = False       # EDM mode started it: one drop of the song has to be heard first
    drops: list = field(default_factory=list)  # those found in the song so far
    left: list = field(default_factory=list)   # those that could be used when one was picked
    kicks: dict = field(default_factory=dict)  # the rhythm of drops of both songs, by sample: see drops.kicks
    unlike: bool = False     # the next song has a drop, but with another rhythm
    seen: int = 0            # end of the capture when it was last searched
    pause: int = 2 * SR      # new audio to wait for before the next search
    text: str = "Looking for a drop in this song"


@dataclass
class Status:
    state: str = "waiting"   # waiting, buffering, playing, paused; recording, planning
    lead: float = 0.0
    target: float = 0.0
    now: Track = None
    next: Track = None
    filling: bool = False
    songs: int = 0           # recorded so far, or in the mix
    seconds: float = 0.0     # how much is recorded
    whole: bool = False      # everything is recorded before it is mixed
    left: float = None       # seconds until the next song takes over, if that is known
    sure: bool = False       # it is planned, and not just what is left of the song by the player's clock
    mix: float = None        # seconds until the mix starts, 0 while it plays, None if none is planned
    wait: float = 0.0        # seconds of the next song still to be heard before its mix can be planned
    mixing: Splice = None    # the mix that is heard
    into: int = 0            # samples of it that have been
    through: float = None    # how much of the song `now` has been heard, 0 to 1, if that is known
    rest: float = 0.0        # the music stopped while the head start was filling: seconds it may take to go on
    room: float = None       # seconds that can still be recorded, if that is known
    ready: bool = False      # a recorded mix waits for the listener, because nobody was there when it was done


class Engine:
    def __init__(self, listener, lead=60.0, max_blend=24.0, on_need_next=lambda: None,
                 on_filled=lambda: None, effects=tuple(EFFECTS), edm=False, whole=False, on_live=None,
                 random_length=False, nobody=lambda: 0.0, vary=True):
        self.listener = listener
        self.target = int(lead * SR)
        self.max_blend = max_blend
        self.random_length = random_length
        self.vary = vary           # no kind of mix comes twice in a row, or gladly soon again
        self.past = []             # kinds of the mixes into songs that are forgotten by now
        self.effects = effects
        self.on_need_next = on_need_next
        self.on_filled = on_filled
        self.on_live = on_live     # asks the player to go on, so that live music follows a recorded mix
        self.lock = threading.RLock()
        self.nobody = nobody       # seconds since somebody has used the PC
        self.room, self.ready = None, False
        self.whole = whole         # listen first: record everything, then mix it
        self.tl = Record() if whole else Timeline(lead + 180)
        self.p = 0                 # playhead, in captured samples
        self.splice = None         # the splice being played
        self.splice_pos = 0
        self.pending = []          # rendered splices ahead of the playhead
        self.tracks = []
        self.state = "recording" if whole else "waiting"
        self.over = False          # a recorded mix has been played to its end
        self.done = None           # samples of silence since the last song of a recording ended
        self.tight = None          # where in a recording the memory began to be low
        self.broken = False        # a recording stopped in the middle of a song that may still go on
        self.closing = None        # sample up to which it waits for the player to stop
        self.joint = None          # sample at which live music follows a recorded mix
        self.back = False          # and it has begun to
        self.nudged = None         # a song that the player was asked to leave, since it had just been heard
        self.calls = 0             # how often the player was asked for it, and when
        self.called = 0.0
        self.refused = set()       # drops that turned out not to go together
        self.songs = 0
        self.paused = False        # nothing is played
        self.filling = False       # paused, but still listening to rebuild the head start
        self.asked_at = None       # when the player was last asked to stop because we are full
        self.gate = True           # swallow silence until music arrives
        self.ended = False
        self.waited = 0            # samples since the music ended before any of it was heard
        self.skip = False
        self.leaving = None        # the song that was playing when moving on was asked for
        self.early = False         # the listener does not want to wait for the whole head start
        self.hunt = None           # looking for two drops to mix
        self.edm = edm             # do so in every song
        self.took = 6.0            # seconds that planning takes
        self.wishes = 0            # how often the settings for mixes have been changed
        self.last_note, self.noted = "", 0  # why a drop to drop mix was not possible, and when

    def adjust(self, lead, max_blend, random_length, effects, vary):
        """Other settings while it runs. What is stored stays, and what is heard goes on. Mixes that are planned
        already are planned again, except for those that are due soon and from drop to drop: the player has left the
        old song for these."""
        with self.lock:
            self.target = int(lead * SR)
            if not self.whole:         # a recording has all the room there is
                self.tl = self.tl.larger(lead + 180)
            old = self.max_blend, self.random_length, tuple(self.effects), self.vary
            new = max_blend, random_length, tuple(effects), vary
            self.max_blend, self.random_length, self.effects, self.vary = new
            if new == old:
                return
            self.wishes += 1
            again = [] if self.skip else [s for s in self.pending if s.kind != "drop" and self._in_time(s.src_out)]
            for s in again:
                for t in self.tracks[1:]:
                    if t.state == "done" and s.src_out <= t.start <= s.src_in:
                        self._replan(t)
            self.pending = [s for s in self.pending if not any(s is x for x in again)]
        log.info("new settings for the mixes, %d planned again", len(again))

    def _in_time(self, at):
        """Whether a mix that starts there can still be planned again."""
        return at - self._position() > max(20, 3 * self.took) * SR

    # -- capture side ---------------------------------------------------------------------------
    def feed(self, x):
        with self.lock:
            if self.closing is not None:  # the mix is being planned, and the player is about to stop
                self.tl.append(x)
                if self.tl.head >= self.closing:
                    self._stopped(STOPS)
                return
            if self.ended or (self.paused and not self.filling):
                return
            if self.gate:
                loud = np.flatnonzero(np.abs(x).max(1) > SILENCE)
                if not len(loud):
                    if self.done is not None:
                        self.done += len(x)
                    return
                x = x[loud[0]:]
                self.gate, self.done = False, None
            # never overwrite audio that has not been heard yet
            room = self.tl.cap - (self.tl.head - self._oldest_needed()) - SR
            self.tl.append(x[:max(0, room)])
            if self.state == "waiting":
                self.state = "buffering"

    def _oldest_needed(self):
        return self.p if self.splice is None else min(self.p, self.splice.src_in)

    def track(self, title, artist="", album="", skipped=False, finished=False, left=None):
        """left: seconds of the song that are left, given for the first song after a recorded mix."""
        with self.lock:
            if self.whole and self.state != "recording":
                return  # the player does something else while its recording is heard
            t = Track(title, artist, album, hint=self.tl.head, skipped=skipped,
                      finished=finished)
            if self.joint is None or not self._join(t, left):
                self._append(t)
            again = self.nudged is t
        if again:
            self.on_need_next()

    def _append(self, t):
        if self.tracks and self.tracks[-1].key == t.key and \
                self.tl.head - self.tracks[-1].hint < 5 * SR:
            return  # the same change reported twice
        if len(self.tracks) == 1 and self.tl.head < 3 * SR:
            self.tracks.clear()  # it was shown by a player, but another song is what plays
        if not self.tracks:
            t.state, t.start = "done", 0
        self._came_back()
        if self.nudged is not None:
            t.skipped = t.skipped and self.tracks[-1] is not self.nudged  # that was not the listener
        self.tracks.append(t)
        self.ended = False
        if t.skipped and not self.hunt and not self.whole:
            self._move_on()

    def _join(self, t, left):
        """The first song after a recorded mix. False if this is not it, but one that comes later."""
        heard = self.tl.head - self.joint
        if heard > JOINS * SR:
            return False
        if self.tracks and self.tracks[-1].hint >= self.joint and self.tracks[-1].state == "located":
            if self.tracks[-1].key == t.key:
                return True        # the same change reported twice
            if heard > 3 * SR:
                return False
            self.tracks.pop()      # it was shown by a player, but another song is what plays
        last = self.tracks[-1] if self.tracks else None
        same = last is not None and last.key == t.key
        if same and self.broken and (left is None or not last.end or
                                     abs(left * SR - (last.end - self.tl.head)) < 10 * SR):
            return True            # it goes on where the recording stopped
        if heard > 3 * SR:
            return False
        # Nothing is between the two, so there is no need to look for the place where they meet
        t.hint = t.start = t.prev_end = self.joint
        t.state, t.skipped = "located" if last else "done", self.broken
        self.tracks.append(t)
        if same and not self.broken:
            self.nudged = t        # a playlist that is over starts its last song again
        return True

    def ends_in(self, seconds):
        """The player says how much is left of the song that is being captured."""
        with self.lock:
            if self.tracks and not (self.whole and self.state != "recording"):
                endless = seconds > 12 * 3600  # such as a live stream
                self.tracks[-1].end = 0 if endless else self.tl.head + int(seconds * SR)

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
            if self.closing is not None:
                self._stopped(2.0)
            if self.whole and self.state != "recording" or self._silent() and not self.paused:
                return  # it has not started again yet, which must not stop the mix
            if self.filling or not self.paused:
                self.paused, self.filling, self.asked_at = True, False, None
                if not self.gate:
                    self._cut_silence(2.0)
                self.gate = True

    def _cut_silence(self, seconds):
        """Cut silence off the end of the capture. The place where a mix that is planned or heard goes on has to stay,
        or the listener would end up behind the end. A song that was found there is looked for again."""
        planned = self.pending + ([self.splice] if self.splice is not None else [])
        self.tl.drop_trailing_silence(seconds, max([self.p] + [s.src_in for s in planned]))
        for t in self.tracks:
            if t.state == "located" and t.start > self.tl.head:
                t.state = "new"

    def stall(self):
        """The player has paused in the middle of a song by itself, and is about to be asked to go on. Until
        then the silence is left out, and what is stored plays on. False when it was meant to stop."""
        with self.lock:
            if self.paused or self.ended or self.asked_at is not None or self.closing is not None or \
                    self._silent() or self.whole and self.state != "recording":
                return False
            if not self.gate:
                self._cut_silence(6.0)
            self.gate = True
            return True

    def resume(self, keep_ended=False):
        with self.lock:
            if self.whole and self.state != "recording" and not keep_ended:
                return  # that is the player, not the listener
            self.paused = self.filling = self.ready = False
            self.asked_at = None
            if not keep_ended:
                self._came_back()
                self.ended = False

    def start_now(self):
        """The listener wants to hear music before the head start is full."""
        with self.lock:
            if self.whole or self.state != "buffering":
                return
            self.early, self.paused, self.filling, self.asked_at = True, False, False, None

    def _afford(self):
        """Mixes that were planned while nothing played count on the whole head start. When the music starts
        without it, those that would leave too little are planned again, unless they are due already."""
        lead = self.lead
        for k, s in enumerate(self.pending):
            lead -= max(0, s.drain)
            if lead < LOW * SR and s.drain > 3 * SR and s.src_out - self._position() > 20 * SR:
                for x in self.pending[k:]:
                    for t in self.tracks:
                        if t.state == "done" and x.src_out <= t.start <= x.src_in:
                            self._replan(t)
                del self.pending[k:]
                return

    def finish(self):
        """The queue has ended: play out what is stored."""
        with self.lock:
            if self.closing is not None:
                self._stopped(6.0)
            if self._silent():     # the mix is still heard, and music may follow yet
                self.filling = False
                return
            if not self.ended and not self.gate:
                self._cut_silence(6.0)  # the wait for a song that did not come
            if self.whole:  # more may follow; if nothing does, the mix starts
                if self.state == "recording" and not self.gate:
                    self.gate, self.done = True, 0
                return
            if not self.ended:
                self.waited = 0
            self.ended = True
            self.filling = False
            self.gate = True
            if self._may_return() and not self.waited and self.lead > 0:
                log.info("the music stopped after %.0f s, before the head start was full: waiting %d s for it "
                         "to go on", self.lead / SR, WAITS)

    def _may_return(self):
        """The music has ended while the head start was filling, a moment ago. Another song may have been
        picked. To play the little that is stored would leave too little head start for any mix."""
        return self.ended and self.state in ("waiting", "buffering") and self.waited < WAITS * SR

    def _came_back(self):
        if self._may_return() and self.lead > 0:
            log.info("it is back after %.0f s, the head start goes on filling", self.waited / SR)

    def play_mix(self, why="the listener wants to hear the mix", waits=False):
        """Enough is recorded: plan the mix and play it, or let it wait for the listener."""
        with self.lock:
            if not self.whole or self.state != "recording" or not self.tl.head:
                return
            if self.paused or self.done is None:  # in the middle of a song
                last = self.tracks[-1] if len(self.tracks) > 1 else None
                if last and last.state == "new":
                    last.prev_end = last.start = min(last.hint, self.tl.head)
                self.broken = True
                if self.on_live is None:
                    self.tl.drop_trailing_silence(6.0, 0)
                    self._round_off()
                elif not self.paused:  # what the player still plays is part of the song that goes on
                    self.closing = self.tl.head + STOPS * SR
            self.ended, self.gate, self.paused, self.filling = True, True, False, False
            self.state, self.ready = "planning", waits
            log.info("recording over after %.0f s, song %d: %s", self.tl.head / SR, len(self.tracks), why)
        self.on_filled()

    def _stopped(self, seconds):
        """The player has stopped after a recording. The silence since then is not part of it."""
        self.tl.drop_trailing_silence(seconds, self.tracks[-1].start if self.tracks else 0)
        self.closing = None

    def _hardly(self, t):
        """Whether a recording stopped when this song had hardly begun."""
        return self.broken and len(self.tracks) > 1 and t is self.tracks[-1] and t.state != "done" and \
            self.tl.head - t.start < HEARD * SR

    def _round_off(self):
        """Give a recording that stopped in the middle of a song an end, because it does not go on."""
        last = self.tracks[-1] if self.tracks else None
        if last and self._hardly(last):
            self.tracks.pop()      # so the one before is the last
            self.tl.head = last.prev_end
        else:
            p = max([self._position()] + [s.src_in for s in self.pending])
            n = min(8, (self.tl.head - p) / SR - 0.5)
            if n > 0:
                self.tl.fade_out(n)
        self.broken = False
        if self.tracks:
            self.tracks[-1].end = self.tl.head

    def _silent(self):
        """Whether the music that is to follow a recorded mix has not started yet."""
        return self.joint is not None and self.tl.head == self.joint

    def quiet_for(self, limit=3.0):
        """Seconds of silence at the end of the capture."""
        with self.lock:
            x = np.abs(self.tl.get(self.tl.head - int(limit * SR), self.tl.head)).max(1)
        loud = np.flatnonzero(x > SILENCE)
        return (len(x) - 1 - loud[-1]) / SR if len(loud) else limit

    def next(self):
        """Move on as soon as a transition into the next song is ready."""
        with self.lock:
            if self.whole and (self.state != "playing" or self._heard(self._position()) is self.tracks[-1]):
                return
            asked, self.hunt = self.hunt is not None and self.hunt.asked, None
            s = self.splice
            if self.skip or (s is not None and self.splice_pos < s.b_at):
                return  # already on the way to the next song
            self._move_on()
            if self.whole:
                return
            pos = self._position()  # past the song that a transition is bringing in right now
            ask = not asked and \
                not any(t.state != "done" or t.start > pos for t in self.tracks[1:])
        if ask:
            self.on_need_next()

    def drop(self):
        """Mix the next drop of this song into the first one of the next song, or stop trying to."""
        with self.lock:
            if self.whole:
                return
            h = self.hunt
            if h and h.auto and h.drop is None:
                h.auto, h.seen = False, 0  # now any drop will do
                h.text = Hunt.text
                return
            if self.pending and self.pending[0].kind == "drop":
                return  # it is planned already
            if h or self.skip or self.state != "playing":
                if h:
                    h.song.tried, self.hunt = True, None
                return
            if self.lead < DROP_LEAD * SR:
                return self._say(f"it needs {DROP_LEAD} s of head start. " + (
                    "Pause refills it" if self.target >= DROP_LEAD * SR else "Settings has a slider"))
            song = self._heard(self._position())
            if self.splice is not None or not song:
                return self._say("two songs are being mixed right now")
            if not self._make_way(song):
                return self._say("this song is nearly over")
            self.last_note, self.hunt = "", Hunt(song)

    def _make_way(self, song):
        """Take back the change planned for the end of the song. False when that is too near."""
        i = self.tracks.index(song) + 1
        if self.pending:
            if self.pending[0].src_out - self.p < DROP_AWAY * SR or i >= len(self.tracks):
                return False
            self.pending.pop(0)
            self._replan(self.tracks[i])
        return True

    @staticmethod
    def _replan(t):
        """The mix into this song has been taken back."""
        t.state, t.how, t.kind = "located", "", ""

    def _near(self, i):
        """The kinds of the mixes near the one into song i, and how many mixes away each was last used, or will be
        next if that is planned already: 1 for the mix right beside it. Songs that were not mixed do not count."""
        near = {}
        if self.vary:
            for side in (self.past + [t.kind for t in self.tracks[:i]])[::-1], [t.kind for t in self.tracks[i + 1:]]:
                for n, kind in enumerate(filter(None, side), 1):
                    near[kind] = min(n, near.get(kind, n))
        return near

    def _heard(self, pos):
        """The song at a position."""
        return next((t for t in reversed(self.tracks) if t.state == "done" and t.start <= pos), None)

    def _move_on(self):
        if not self.skip:
            self.skip, self.leaving = True, self._heard(self._position())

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
            if self.paused or self.state in ("recording", "planning"):
                return out
            if self.state in ("waiting", "buffering"):
                if self.ended and 0 < self.lead < self.target:
                    self.waited += n
                    if not self._may_return():
                        log.info("nothing came back: playing the %.0f s that are stored", self.lead / SR)
                if self.early and self.lead < self.target:
                    if self.lead < EARLY * SR and not (self.ended and self.lead > 0):
                        return out
                    log.info("started early by the listener, with %.0f of %.0f s", self.lead / SR, self.target / SR)
                    self._afford()
                elif not (self.lead >= self.target or (self.ended and self.lead > 0)) or \
                        self._may_return() and self.lead < self.target:
                    return out
                self.state, self.early = "playing", False
            i = 0
            while i < n:
                if self.splice is not None:
                    k = min(n - i, len(self.splice.audio) - self.splice_pos)
                    out[i:i + k] = self.splice.audio[self.splice_pos:self.splice_pos + k]
                    self.splice_pos += k
                    i += k
                    if self.splice_pos >= len(self.splice.audio):
                        self.p, self.splice = self.splice.src_in, None
                        # what was planned for a stretch that this one has left out
                        while self.pending and self.pending[0].src_out < self.p:
                            self.pending.pop(0)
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
                    self.state = "waiting" if self.ended or self._silent() else "buffering"
                    self.over = self.whole
                    self.gate = self.gate or self.ended
                    break
        return out

    # -- thinking -------------------------------------------------------------------------------
    def tick(self):
        """Locate song boundaries and prepare at most one transition."""
        if self.whole:
            return self._tick_whole()
        if self.joint is not None:
            self._rejoin()
        with self.lock:
            self._forget()
            self.tl.forget(self.p - 180 * SR)
            now = time.monotonic()
            full = self.filling and self.lead >= self.target and \
                (self.asked_at is None or now - self.asked_at > 2)
            if full:
                self.asked_at = now
        if full:
            self.on_filled()
        if self.edm and not self.hunt:
            self._hunt_unasked()
        if self.hunt:
            self._look_for_drops()
            return
        with self.lock:
            job = self._next_job()
        if job:
            self._prepare(*job)
        else:
            self._separate_early()
        self._try_skip()

    def _full(self):
        """Whether a recording has to end for want of memory. Other programs may take a lot of it for a moment
        only, so a lack has to last for a minute, unless there is next to nothing left."""
        left, give = memory_left(), memory_to_give()
        spare = [(n - keep, n < keep / 4) for n, keep in ((left, KEEP_FREE), (give, KEEP_GIVE)) if n is not None]
        self.room = max(0.0, min([self.tl.cap / SR - 30 - self.tl.head / SR] + [n / 4 / SR for n, _ in spare]))
        if all(n >= 0 for n, _ in spare):
            self.tight = None
            return False
        if self.tight is None:
            self.tight = self.tl.head
            log.info("memory is low: %s", ", ".join(f"{n / 1e9:.1f} GB {what}" for n, what in (
                (left, "free"), (give, "that Windows can still give")) if n is not None))
        return any(gone for _, gone in spare) or self.tl.head - self.tight > 60 * SR

    def _tick_whole(self):
        """One step of recording everything first, or of playing the mix of it."""
        if self.state == "recording":
            self._locate_all()
            if self._study_one():
                return
            if (self.done or 0) > ENDED * SR or self.tl.head > self.tl.cap - 30 * SR or self._full():
                self.play_mix("the music has ended" if self.done else "there is no room for more",
                              waits=self.nobody() >= ALONE)
        elif self.state == "planning":
            self._locate_all()
            if self._study_one():
                return
            with self.lock:
                self.p = self.tracks[0].start if self.tracks else 0
                self.songs = len(self.tracks)
                for i, t in enumerate(self.tracks):
                    t.number, t.entry = i + 1, t.start
                self.state, self.paused = "playing", self.paused or self.ready
            log.info("mixing %d songs, %.0f s recorded", self.songs, self.tl.head / SR)
            if self.ready:
                log.info("nobody has been at the PC for %.0f min, so the mix waits for Play", self.nobody() / 60)
        elif self.state == "playing":
            self._mix_next()
            self._try_skip()
            with self.lock:
                self._forget()
                self.tl.forget(self.p - 60 * SR)
            self._go_live()

    def _go_live(self):
        """Towards the end of a recorded mix: listen to the player again, a head start before the end, so
        that the last song of the mix is mixed into what comes next like any other."""
        with self.lock:
            if self.on_live is None or not self.whole or self.paused or self.closing is not None:
                return
            left = self.lead - sum(max(0, s.drain) for s in self.pending)
            unplanned = any(t.state != "done" and not self._hardly(t) for t in self.tracks[1:])
            if left > (self.target // 2 if unplanned else self.target + 5 * SR):
                return
            self.whole, self.ended, self.gate, self.done = False, False, True, None
            self.joint, self.calls, self.called = self.tl.head, 1, time.monotonic()
            self.tl.cap = self.target + 180 * SR
            for t in self.tracks[:-1]:
                t.tried = True     # EDM mode is not to take back what is planned for them
        log.info("%.0f s of the mix are left: listening to the music app again", self.lead / SR)
        self.on_live()

    def _rejoin(self):
        """One step from a recorded mix to live music."""
        with self.lock:
            now, silent = time.monotonic(), self._silent()
            left = self.lead / SR
            if not silent and not self.back:
                self.back = True
                log.info("live music follows the mix, %.0f s ahead of the listener", left)
            if not silent:
                if self.tl.head - self.joint > JOINS * SR and self._position() >= self.joint:
                    log.info("the mix is over, live music goes on")
                    self.joint, self.broken = None, False
                elif self.tl.head - self.joint > JOINS * SR:
                    self.broken = False  # it has gone on, or another song has taken its place
                return
            if self.broken:
                last, soon = self.tracks[-1] if self.tracks else None, 15
                if last and self._hardly(last):  # before it is mixed in for want of time
                    left -= (self.tl.head - last.prev_end) / SR
                    soon = min(self._window()[1] + 8, max(15, self.target // 2 / SR))
                if left < soon:
                    self._round_off()
                    self.joint = self.tl.head
            if self.state == "waiting" and self.calls < 9:
                self.calls = 9
                log.info("the mix is over, and no music has followed")
            if self.paused or self.calls > 2 or now - self.called < AGAIN:
                return
            self.calls, self.called = self.calls + 1, now
        log.info("the music app did not start, asking it again")
        self.on_live()

    def _locate_all(self):
        with self.lock:
            for t in self.tracks[1:]:
                if t.state == "new" and not self._locate(t):
                    if not self.ended:
                        return
                    if self.broken and self.on_live is not None and t is self.tracks[-1]:
                        break      # located once it goes on
                    t.prev_end = t.start = min(t.hint, self.tl.head)
                    t.state = "located"
            # songs that were skipped after a moment are left out
            i = 0
            while i + 1 < len(self.tracks) and self.tracks[i + 1].state != "new":
                t, later = self.tracks[i], self.tracks[i + 1]
                if later.start - t.start >= BRIEF * SR or later.finished:
                    i += 1
                    continue
                later.prev_end, later.skipped = t.prev_end, True
                self.tracks.pop(i)
                if i == 0:
                    later.state = "done"

    def _end_of(self, i):
        return self.tracks[i + 1].prev_end if i + 1 < len(self.tracks) else self.tl.head

    def _study_one(self):
        """Look for the drops of one song that is recorded to its end. False when there is none left."""
        with self.lock:
            i = next((i for i, t in enumerate(self.tracks) if t.drops is None), None)
            if i is None or not self.ended and (
                    i + 1 >= len(self.tracks) or self.tracks[i + 1].state == "new"):
                return False
            t, end = self.tracks[i], self._end_of(i)
        t.drops = study(self.tl, self.listener, t.start, end)
        log.info("recorded %s: %.0f s, %d drops", t.title, (end - t.start) / SR, len(t.drops))
        return True

    def _mix_next(self):
        """Prepare the next change of a recorded mix that is not ready yet."""
        with self.lock:
            i = next((i for i, t in enumerate(self.tracks) if i and t.state != "done"), None)
            if i is None or self._hardly(self.tracks[i]):
                return
            # all of them have to be ready when the end is near, and live music is to follow
            near = self.on_live is not None and self.lead < self.target + 120 * SR
            if len(self.pending) >= LOOK and not self.skip and not near:
                return
            prev, t, p = self.tracks[i - 1], self.tracks[i], self._position()
            # where the song before is as recorded again after its own change
            p = max([p] + [s.src_in for s in self.pending if s.src_in <= t.prev_end])
            songs = [Song(x.start, self._end_of(k), x.drops or [], joined(x, y)) for k, (x, y) in
                     enumerate(zip(self.tracks, self.tracks[1:] + [Track("")])) if k >= i - 1]
            sure = not self.edm  # songs are played whole then, except where two drops clearly fit
            ago = self._near(i).get("drop", 9)
        way = [None] if self.skip else \
            route(songs, prev.entry, prev.dropped, self.refused, p + 20 * SR, sure, self.vary, ago)
        if way[0] is None:
            t.entry = t.start
            return self._prepare(i, t)
        old, new = way[0]
        began = time.monotonic()
        s = mix_drops(self.tl, self.listener, prev.start, old.at, t.prev_end, t.start, new.at,
                      p + 4 * SR, "key" in self.effects, lambda s0: (s0 - self._position()) / SR - 1, sure)
        with self.lock:
            if self.skip or t.state == "done":
                return
            if isinstance(s, str) or s.src_out < self._position() + int(0.1 * SR):
                self.refused.add((old.at, new.at))
                log.info("no drop to drop at %.0f s of %s: %s", (old.at - prev.start) / SR, prev.title,
                         s if isinstance(s, str) else "too late")
                return
            self.pending.append(s)
            self.pending.sort(key=lambda s: s.src_out)
            t.state, t.how, t.kind, t.dropped, t.entry = "done", s.detail, s.kind, True, new.at
        log.info("%s -> %s: %s (listened first; %.0f s of the old song heard, the new one from %.0f s; "
                 "%s; took %.1f s)", prev.title, t.title, t.how, (old.at - prev.entry) / SR,
                 (new.at - t.start) / SR, why(old, new), time.monotonic() - began)

    def _hunt_unasked(self):
        """EDM mode: look for a drop in the song that plays, once there is enough head start for it. A song that
        came in on its drop is played on instead, and gets another kind of mix at its end."""
        with self.lock:
            song = self._heard(self._position())
            if song and not song.tried and self.splice is None and not self.skip and \
                    self.state == "playing" and self.lead >= DROP_LEAD * SR and \
                    self._near(self.tracks.index(song) + 1).get("drop") != 1 and self._make_way(song):
                self.hunt = Hunt(song, auto=True, text="EDM Mode: looking for a drop in this song")

    def _look_for_drops(self):
        """One step towards a drop to drop mix. The drop of this song is found while it is still far
        ahead of the listener. That leaves time to ask for the next song and hear it up to its own."""
        with self.lock:
            h, p, head = self.hunt, self._position(), self.tl.head
            if h is None:
                return
            i = self.tracks.index(h.song) + 1 if h.song in self.tracks else 0
            t = self.tracks[i] if 0 < i < len(self.tracks) else None
            if t and t.state == "new" and not self._locate(t):
                return
            if not i or t and (t.state == "done" or p >= t.start):
                self.hunt = None  # the next song has begun
                return
            if h.auto and h.drop is None and (
                    not self.edm or self.ended and not t or t and t.skipped):
                return self._give_up("")
            end = t.prev_end if t else head
            fresh = head - h.seen >= h.pause or t is not None and h.drop is None and h.seen < end
            x = lo = None
            if h.drop is None and fresh:
                whole = h.auto and not h.seen  # all of it once, for the drops that were heard already
                h.seen, lo = head, max(h.song.start, self.tl.tail, 0 if whole else p - 12 * SR)
                x = self.tl.get(lo, end)
            elif h.drop is not None and t and fresh:
                h.seen, lo = head, t.start
                x = self.tl.get(lo, head)
        if x is not None and h.drop is None:
            began = time.monotonic()
            for s, _ in listen_for_drops(x, self.listener)[0] if len(x) > 20 * SR else ():
                at = lo + int(s * SR)
                if all(abs(at - d) > 4 * SR for d in h.drops):
                    h.drops.append(at)
            # searching may take a fifth of the time at most, which matters without a graphics card
            h.pause = max(2 * SR, int(5 * (time.monotonic() - began) * SR))
        if h.drop is None:
            first = min(h.drops, default=0)
            whole = not h.auto or h.song.dropped or self.tl.tail > h.song.start
            # A song that has begun by itself costs nothing to wait for, so its drop may come sooner
            # than one that the player has to be sent on for
            away = max(DROP_LATE, DROP_SOON - (head - t.start) / SR) * SR if t else DROP_AWAY * SR
            left = sorted(d for d in h.drops if d - p > DROP_LATE * SR and (whole or d != first))
            ready = [d for d in left if d - p > away]
            if ready and t is None and head - ready[-1] < DROP_HEARD * SR and \
                    ready[-1] - p > away + DROP_HEARD * SR:
                pass  # there is time to hear more of it before the player moves on
            elif ready:
                h.drop, h.left, h.seen = ready[-1], left, 0
                h.text = "Drop found. Waiting for the drop of the next song"
                if t is None:
                    h.asked = True
                    self.on_need_next()
            elif t and not (left and self.paused):  # a pause gives it all the time it needs
                self._give_up("" if h.auto else "no drop far enough ahead in the old song")
            return
        if x is not None and len(x) > 20 * SR:
            found, beat = listen_for_drops(x, self.listener)
            old = [strength(self.tl, d, end) for d in {h.drop, *h.drops}]
            old = max((s for s in old if s), default=None, key=sum)
            found = [d for d in found if d[0] > EARLIEST * beat and
                     not weaker(strength(self.tl, lo + int(d[0] * SR), head), old)]
            pair = found and self._pair_up(h, t, end, [lo + int(d[0] * SR) for d in found], head)
            if pair:
                began, (old, new) = time.monotonic(), pair
                s = mix_drops(self.tl, self.listener, h.song.start, old, end, t.start, new,
                              self._position() + 4 * SR, "key" in self.effects,
                              lambda s0: (s0 - self._position()) / SR - 1)
                if isinstance(s, str):
                    return self._give_up(s)
                with self.lock:
                    if self.hunt is not h or s.src_out < self._position() + int(0.1 * SR):
                        return self._give_up("the mix was ready too late")
                    self.pending.append(s)
                    self.pending.sort(key=lambda s: s.src_out)
                    t.state, t.how, t.kind, t.dropped, self.hunt = "done", s.detail, s.kind, True, None
                    h.song.tried = True
                took = time.monotonic() - began
                two = [self._kicks(h, *d) for d in ((h.song.start, old, end), (t.start, new, head))]
                log.info("%s -> %s: %s (lead %.1f s, kicks %s, took %.1f s)", h.song.title, t.title, t.how,
                         self.lead / SR, " and ".join("?" if k is None else f"{k:.2f}" for k in two), took)
                return
        if h.drop is not None and h.drop - self._position() < (LOW if h.unlike else DROP_LATE) * SR:
            self._give_up("their drops have different rhythms" if h.unlike else
                          "no drop in time in the next song" if t else "the next song did not start",
                          ", ".join(f"{k:.2f}" for _, k in sorted(h.kicks.items())) if h.unlike else "")

    def _pair_up(self, h, t, end, new, head):
        """(drop of the old song, drop of the new one) to mix. In EDM mode their rhythms have to go together. If those
        of the first two do not, another drop of either song will do, where that leaves LOW seconds of head start.
        None if there is no such pair, or not yet. On the button any two will do."""
        if not h.auto:
            return h.drop, new[0]
        ahead = lambda d: (d - self._position()) / SR
        olds = [h.drop] + [d for d in reversed(h.left) if d < h.drop and ahead(d) > LOW]
        for i, b in enumerate(new):
            if i and (ahead(h.drop) < LOW or t.end and t.end - b < HEARD * SR):
                break
            kb = self._kicks(h, t.start, b, head)
            # The next look comes `pause` later, which is long on a slow PC, and takes a fifth of that
            wait = min(h.pause, b + DROP_TOLD * SR - head)
            if kb is None and wait > 0 and ahead(h.drop) - (wait + h.pause / 5) / SR > DROP_LATE + 2:
                h.seen = head + wait - h.pause
                return None  # there is time to hear more of it
            for a in olds:
                ka = self._kicks(h, h.song.start, a, end)
                if ka is None or kb is None or abs(ka - kb) <= EDM_KICKS:
                    return a, b
        h.unlike, h.text = True, "These two drops do not match. Waiting for another one"
        return None

    def _kicks(self, h, start, drop, end):
        """rhythm() of a drop, which is worked out once."""
        k = next((k for d, k in h.kicks.items() if abs(d - drop) < SR // 2), None)
        if k is None:
            k = rhythm(self.tl, self.listener, start, drop, end)
            if k is not None:
                h.kicks[drop] = k
        return k

    def _give_up(self, why, kicks=""):
        """Back to an ordinary change."""
        with self.lock:
            h, self.hunt = self.hunt, None
            if h is None:
                return
            h.song.tried = True
            i = self.tracks.index(h.song) + 1 if h.song in self.tracks else 0
            if 0 < i < len(self.tracks) and self.tracks[i].skipped and not h.asked:
                self._move_on()
        if not why:
            return
        self._say(why)
        log.info("no drop to drop from %s: %s%s", h.song.title, why, kicks and f" (kicks {kicks})")

    def _say(self, why):
        self.last_note, self.noted = f"No Drop to Drop this time: {why}.", time.monotonic()

    def _locate(self, t):
        if self.tl.head < t.hint + int(2.5 * SR):
            return False
        t.prev_end, t.start = find_boundary(self.tl, t.hint)
        t.state = "located"
        return True

    def _separate_early(self):
        """Use the wait for the next song's opening to split the end of this one into parts."""
        if self.listener.stem_model is None:
            return
        with self.lock:
            t = next((t for t in self.tracks if t.state == "located"), None)
            if t is None or t.stems is not None or self._cuts():
                return
            seconds = self._longest() + 4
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
            if t.state == "new":
                self._locate(t)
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
            window, close = self._window()
            enough = self.tl.head - t.start >= window * SR
            # Low on head start: work with what there is rather than miss the change. A silence
            # between the songs takes up head start too.
            short = min(B_SHORT, max(B_LEAST, (self.lead - t.start + t.prev_end) / SR - 17))
            urgent = self.tl.head - t.start >= short * SR and \
                t.prev_end - self.p < close * SR
            if enough or urgent or self.ended and not self._may_return():
                return i, t
            return None
        return None

    def _prepare(self, i, t):
        prev, began = self.tracks[i - 1], time.monotonic()
        with self.lock:
            t.state, near, wishes = "done", self._near(i), self.wishes
            lead, p = self.lead, self._position()
            still = self.state in ("waiting", "buffering") and not self.early and \
                (not self.ended or self._may_return())
            if still:
                lead = max(lead, self.target)  # nothing plays until it is complete
            if self.whole:  # nothing has to be saved or won back
                lead = 240 * SR
                p = max([p] + [s.src_in for s in self.pending if s.src_in <= t.prev_end])
            if any(s.src_out < t.start < s.src_in for s in self.pending):
                return  # it begins in a stretch that a planned mix leaves out
        gap = t.start - t.prev_end
        if joined(prev, t):
            t.how = "left as recorded, same album"
            return
        if prev.brief:
            t.how = "left as recorded, after a short track"
            return
        # Leave room to compute. If the playhead is already past this, the change is left alone.
        # With little head start there is less of the old song left, and part of it has to be mixed.
        margin, leaving = min(8, max(4, lead / SR - 18)), self._cuts()
        t.hurried = self.skip
        if leaving:  # the mix starts right there, so it has to be ready
            margin = max(margin, min(20, 1.4 * self.took + 3, (t.prev_end - p) / SR - 10))
        earliest = p + int(margin * SR)
        # The head start is there to be spent: what an overlap cannot pay for, it takes from
        # repeating music. Half of what can be spared at a time leaves some for the next songs.
        reserve = self._reserve()
        spare = max(0, lead - reserve)
        budget = spare if t.skipped else min(spare, max(6 * SR, spare // 2))
        # a gap or a short effect is worth a little more, or the songs would not be mixed at all
        low = min(self.target, LOW * SR)
        budget = max(budget, min(3 * SR, lead - low + 10 * SR), 0)
        if leaving:  # the unheard part of the old song is being dropped anyway
            budget = max(budget, 18 * SR)
        # and a little of what is missing up to there comes back with each song
        gain = 0 if leaving else min(6 * SR, max(0, min(self.target, reserve + 8 * SR) - lead) // 2)
        # A long silence between the songs, such as while another playlist loads, is worth its length
        last = min(8 + max(0, gap / SR - 2), max(2.5, lead / SR - 20)) if lead > 15 * SR else 0
        # and so is the style that suits two songs best, as long as enough is left for the next ones
        worth = min(last * SR, lead - low - 8 * SR)
        full = min(self.target - 6 * SR, self.target if self.edm else low + 8 * SR)
        s = make_transition(
            self.tl, self.listener, t.prev_end, t.start, earliest, budget, gain=int(gain),
            spare=int(spare), worth=int(max(0, worth)), last=int(last * SR),
            floor_gap=int(max(0, full - lead)), short=lead < low + 8 * SR,
            max_blend=self._length(t),
            time_left=lambda s0: (s0 - self._position()) / SR - 1,
            a_stems=t.stems, effects=self.effects, near=near, leaving=leaving,
            a_start=prev.start)
        t.stems = None
        with self.lock:
            if self.wishes != wishes and not leaving and self._in_time(t.prev_end if s is None else s.src_out):
                return self._replan(t)  # the settings have been changed in the meantime
            if s is None:
                t.how = "played straight through"
            elif s.src_out < self._position() + int(0.1 * SR):
                t.how = "played straight through"
                log.info("transition into %s was ready too late", t.title)
            elif s.src_in > self.tl.head:  # the music has stopped meanwhile, and the silence was cut off
                t.how = "played straight through"
                log.info("%s stopped before the transition into it was ready", t.title)
            else:
                self.pending.append(s)
                self.pending.sort(key=lambda s: s.src_out)
                t.how, t.kind = s.detail, s.kind if s.kind != "join" else ""
                if self.lead < lead - 2 * SR and still and self.state == "playing":
                    self._afford()     # started early in the meantime
        took = time.monotonic() - began
        self.took = max(took, 0.7 * self.took)
        log.info("%s -> %s: %s (lead %.1f s, took %.1f s%s%s)", prev.title, t.title, t.how,
                 lead / SR, took, ", moving on" if leaving else "",
                 (f", {s.note}" if s and s.note else "") +
                 (f", length by chance: up to {t.length:.0f} s" if t.length else ""))

    def _longest(self):
        """Seconds that any mix may last, for what has to be known before one is planned."""
        return LENGTHS[1] if self.random_length else self.max_blend

    def _length(self, t):
        """Seconds that the mix into this song may last. By chance it is drawn once, and goes a little past
        the longest: only whole phrases fit, so 24 bars would hardly ever come up otherwise."""
        if not self.random_length:
            t.length = 0.0
            return self.max_blend
        t.length = t.length or min(LENGTHS[1], random.uniform(LENGTHS[0], 1.2 * LENGTHS[1]))
        return t.length

    def _reserve(self):
        """Head start that is kept. Long overlaps need more, to hear enough of the next song. EDM mode
        keeps all of it, because a drop to drop mix needs more than an ordinary change leaves."""
        if self.whole:
            return 68 * SR
        if self.edm:
            return self.target
        return int(min(self.target, max(LOW * SR, min(self.target - 12 * SR,
                                                     (self._longest() + 28) * SR))))

    def _window(self):
        """Seconds of the next song to wait for, and how close the change may come meanwhile."""
        if self._cuts():
            return B_LEAVE, 22
        if self.listener.stem_model is None:
            return B_WINDOW, self._longest() + 12
        lead = self.target if self.state in ("waiting", "buffering") else self.lead
        return min(max(B_WINDOW, self._longest() + 6), max(B_WINDOW, lead / SR - 30)), 22

    def _cuts(self):
        """Whether the listener has asked to move on, and there is enough head start to do it at once."""
        return self.skip and self.lead >= CUT * SR

    def _position(self):
        return self.p if self.splice is None else self.splice.src_in

    def _try_skip(self):
        with self.lock:
            if not self.skip or self.splice is not None or self.state != "playing":
                return
            if self._heard(self.p) is not self.leaving:
                self.skip = False  # the next song has begun by itself
                return
            ahead = [t for t in self.tracks[1:] if t.start > self.p or t.state != "done"]
            if self.pending and ahead and self.pending[0].src_out < ahead[0].start:
                if self.pending[0].src_out - self.p > 12 * SR and not ahead[0].hurried:
                    # planned for the end of the song: plan it again, from where the listener is.
                    # A jump to that end would sound as if the old song started somewhere again.
                    self.pending.pop(0)
                    self._replan(ahead[0])
                else:
                    self.skip = False
                return
            if ahead and all(t.state == "done" for t in ahead) and not self._cuts():
                self.skip = False  # no transition was made, and the old song is about to end
            elif ahead and all(t.state == "done" for t in ahead):  # no transition was made: cut to it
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
            self.past = (self.past + [self.tracks.pop(0).kind])[-20:]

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
            left, sure, mix = self._countdown(now, nxt)
            s = self.splice if self.splice is not None and self.splice.kind not in ("join", "skip") else None
            done = pos - now.start + (self.splice_pos if s and self.splice_pos < s.b_at else 0) if now else 0
            return Status(state, self.lead / SR, self.target / SR, now, nxt, self.filling,
                          self.songs or len(self.tracks), self.tl.head / SR, self.whole,
                          left, sure, mix, self._hearing(nxt), s, self.splice_pos if s else 0,
                          max(0.0, min(1.0, done / (done + left * SR))) if left and done > 0 else None,
                          max(0.0, WAITS - self.waited / SR) if self._may_return() and self.lead > 0 else 0.0,
                          self.room if self.state == "recording" else None, self.ready and self.paused)

    def _hearing(self, nxt):
        """Status.wait: a mix is planned once enough of the next song is there to lay over the old one."""
        if nxt is None or nxt.state not in ("new", "located") or self.whole or self.ended:
            return 0.0
        start = nxt.start if nxt.state == "located" else nxt.hint
        return float(max(0.0, self._window()[0] - (self.tl.head - start) / SR))

    def _countdown(self, now, nxt):
        """Status.left, sure and mix, for the song `now` that the listener hears."""
        s, at, first = self.splice, self.p, 0  # `first`: samples to be heard before `at`
        if s is not None:
            if self.splice_pos < s.b_at:
                return (s.b_at - self.splice_pos) / SR, True, 0.0
            at, first = s.src_in, len(s.audio) - self.splice_pos
        if now is None or self.skip:
            return None, False, None
        if nxt is None:
            end, sure = (self.tl.head, True) if self.ended else (now.end, False)
        else:
            mix = next((m for m in self.pending if m.src_out <= nxt.start <= m.src_in), None)
            if mix is not None and nxt.state == "done":
                start = first + mix.src_out - at
                return (start + mix.b_at) / SR, True, start / SR if len(mix.audio) else None
            end = nxt.hint if nxt.state == "new" else nxt.prev_end
            sure = nxt.state == "done" and bool(nxt.how)  # else it is being worked out
        left = first + end - at
        return (left / SR, sure, None) if left > 0 else (None, False, None)
