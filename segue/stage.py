"""Draws the decks of decks.py in the window, and moves them: records that turn, tone arms, a crossfader, and
a glow over the whole window that takes on a new color with each beat of a mix. Nearly all pictures are worked out ahead on a
thread of their own and only swapped here, so that a moving window takes next to nothing from the sound. `Mini` is
the same at half the size, for the mini player."""
import ctypes
import logging
import queue
import threading
import time
import tkinter as tk
from tkinter import font as fonts
import zlib

import numpy as np

from . import SR, decks as D

log = logging.getLogger("segue")
TEXT, DIM, ACCENT = "#f2f2f4", "#a3a6b1", "#ff5a6e"
FAST, SLOW, STILL = 25, 66, 150     # milliseconds between two pictures; beside a full-screen game; at rest
FADER = 380, 372, 46                # the middle of the crossfader, and how far it goes to each side
GLOW = 0.048                        # seconds between two pictures of the glow


class Words:
    """Text on the canvas that is used like a label: words["text"] = ..."""

    def __init__(self, canvas, x, y, font, color=TEXT, anchor="nw", fit=0, **kw):
        self.c, self.font, self.fit, self.text = canvas, fonts.Font(root=canvas, font=font), fit, ""
        self.item = canvas.create_text(x, y, font=self.font, fill=color, anchor=anchor, **kw)

    def __setitem__(self, key, value):
        if key == "text":
            if value == self.text:
                return
            self.text = value
            if self.fit and self.font.measure(value) > self.fit:
                while value and self.font.measure(value + "…") > self.fit:
                    value = value[:-1]
                value = value.rstrip() + "…"
        self.c.itemconfigure(self.item, **{"fill" if key == "foreground" else key: value})

    def __getitem__(self, key):
        return self.text if key == "text" else self.c.itemcget(self.item, key)


class Painter(threading.Thread):
    """Works out pictures one after the other. Tk must only be used by the thread of the window, so they are
    handed over as files in memory."""

    def __init__(self):
        super().__init__(daemon=True, name="paint")
        self.jobs, self.done = queue.PriorityQueue(), queue.SimpleQueue()
        self.count = 0

    def ask(self, name, work, first=5):
        self.count += 1
        self.jobs.put((first, self.count, name, work))

    def run(self):
        while True:
            _, _, name, work = self.jobs.get()
            if work is None:
                return
            try:
                for part in work():
                    self.done.put((name, part))
                    time.sleep(0.002)   # the sound comes first
            except Exception:
                log.exception("a picture failed")

    def stop(self):
        self.ask("", None, 0)


def full_screen():
    """Whether a game or a film fills a screen."""
    state = ctypes.c_int()
    try:
        ctypes.windll.shell32.SHQueryUserNotificationState(ctypes.byref(state))
    except (AttributeError, OSError):
        return False
    return state.value in (2, 3)


def keep_awake():
    """Have Windows send this thread a message four times a second. Tk looks whether a message is there and then
    fetches it. When it has gone in between, such as one to repaint a window that no longer needs it, Tk waits for
    the next one, and all its timers with it: for minutes, when nobody moves the mouse."""
    try:
        ctypes.windll.user32.SetTimer(None, 0, 250, None)
    except AttributeError:
        pass


class Stage:
    place, cut, table = staticmethod(lambda x, y: (x, y)), staticmethod(lambda x: x), staticmethod(D.table)
    size, most, bends = 1.0, 4, 56         # most: how many new pictures are taken in at a time; bends: of the arm

    def __init__(self, canvas, cover=lambda key: None, on_play=lambda: None, on_next=lambda: None,
                 on_hint=lambda text: None, glow=True, painter=None):
        self.c, self.cover = canvas, cover
        self.on_play, self.on_next, self.on_hint, self.glow = on_play, on_next, on_hint, glow
        self.decks = D.Decks()
        self.painter = painter or Painter()
        self.pictures = {}                 # name: [PhotoImage, ...], filled bit by bit
        self.going = self.paused = False
        self.angle, self.speed = [0.0, 0.0], [0.0, 0.0]
        self.reach = [D.needle(None)] * 2  # of the needles
        self.through = None
        self.fader, self.held = 0.0, None  # where the crossfader is, and where the mouse holds it
        self.goal = 0.0
        self.mix = None                    # (beats, samples into the mix, when that was, its length)
        self.lit, self.hue = 0.0, 0.0      # how far the glow has come up, and its color
        self.glower = self.lamp = None     # what works its pictures out, and the one that is shown
        self.lamped = -1.0                 # when that was made
        self.at = time.monotonic()
        self.looked, self.busy = 0.0, False
        self.shown = {}                    # item: picture
        self.covers = [None, None]
        self.over = None
        self.down = None                   # (deck, when) the mouse was pressed on a record
        self.gripped = None                # (x, when) it was pressed on the crossfader
        self.woken = -1.0                  # when the window last came to the front
        c, self.middles = canvas, [self.place(*at) for at in D.AT]
        self.back = c.create_image(0, 0, anchor="nw")
        self.rings = [c.create_image(*at, state="hidden") for at in self.middles]
        self.marks = [c.create_image(*at) for at in self.middles]
        self.labels = [c.create_image(*at) for at in self.middles]
        self.arms = [c.create_image(*self.place(x + D.PIVOT[0] - D.HUB[0], y + D.PIVOT[1] - D.HUB[1]), anchor="nw")
                     for x, y in D.AT]
        self._furnish(c)
        self._start()

    def _furnish(self, c):
        """What there is besides the decks: names, the crossfader, and what the mouse does."""
        self.roles = [Words(c, x, 340, ("Segoe UI Semibold", 8), ACCENT, "n") for x, _ in D.AT]
        self.titles = [Words(c, x, 355, ("Segoe UI Semibold", 14), TEXT, "n", 264) for x, _ in D.AT]
        self.artists = [Words(c, x, 382, ("Segoe UI", 10), DIM, "n", 264) for x, _ in D.AT]
        x, y, far = FADER
        c.create_rectangle(x - far - 9, y - 1, x + far + 9, y + 2, fill="#3a3d47", outline="", tags="fader")
        for i in range(5):
            at = x - far + i * far / 2
            c.create_line(at, y - 12, at, y - 8, fill="#5a5e6b", tags="fader")
        c.create_rectangle(0, 0, 0, 0, fill="#d9dbe2", outline="#0c0d10", tags=("fader", "knob"))
        c.create_line(0, 0, 0, 0, fill=ACCENT, width=2, tags=("fader", "line"))
        self._place_knob()
        c.bind("<Motion>", self._moved)
        c.bind("<Leave>", lambda e: self._hover(None))
        c.bind("<Button-1>", self._pressed)
        c.bind("<B1-Motion>", self._dragged)
        c.bind("<ButtonRelease-1>", self._released)
        c.winfo_toplevel().bind("<FocusIn>", lambda e: self._woke(), "+")

    def _start(self):
        """The pictures that are always the same."""
        self.pictures["back", (False, False)] = [self._photo(D.ppm(D.backdrop(self.table((False, False)))))]
        self._put(self.back, self.pictures["back", (False, False)][0])
        for pair in ((True, True), (True, False), (False, True)):
            self.painter.ask(("back", pair), lambda pair=pair: [D.ppm(D.backdrop(self.table(pair)))], 1)
        self.steps = np.linspace(D.arm_angle(D.needle(None)), D.arm_angle(D.needle(1)), self.bends)
        self.painter.ask("arm", lambda: (D.png(self.cut(D.arm(a))) for a in self.steps), 2)
        self.spots = [[self.size * v for v in D.mark(i * 360 / D.FRAMES)[1:]] for i in range(D.FRAMES)]
        self.painter.ask("mark", lambda: (D.png(self.cut(D.mark(i * 360 / D.FRAMES)[0])) for i in range(D.FRAMES)), 2)
        self.painter.ask("ring", lambda: [D.png(D.ring((255, 255, 255)))], 3)
        self.painter.ask("glow", lambda: [D.Glow(self.size < 1)], 4)
        if not self.painter.is_alive():
            self.painter.start()

    def _photo(self, data):
        return tk.PhotoImage(master=self.c, data=data, format="PPM" if data[:2] == b"P6" else "PNG")

    def _put(self, item, picture):
        if self.shown.get(item) is not picture:
            self.shown[item] = picture
            self.c.itemconfigure(item, image=picture or "")

    # -- what goes on ---------------------------------------------------------------------------------
    def show(self, now=None, coming=None, mixing=None, into=0, going=False, through=None, role=""):
        """mixing: the Splice that is heard, `into` samples of it so far. role: what to call the song that is
        heard instead of "playing"."""
        self.going, self.through, self.paused = going, through, role == "PAUSED"
        for i in self.decks.show(now, coming, mixing is not None):
            self.covers[i] = None
            self.angle[i] = 0.0
        self._ask_for_pictures()
        self._write(role)
        start = self.decks.live if not self.decks.leaving else 1 - self.decks.live
        if mixing is None:
            self.mix, self.goal = None, float(self.decks.live)
            return
        share = min(1.0, max(0.0, into / max(1, len(mixing.audio))))
        self.goal = share if start == 0 else 1 - share
        clock = time.monotonic()
        if self.mix and self.mix[0] is mixing.beats and going:
            # where it is by the clock, corrected a little: the engine works in blocks
            guess = self.mix[1] + (clock - self.mix[2]) * SR
            if abs(guess - into) < 0.1 * SR:
                into = guess + 0.15 * (into - guess)
        self.mix = mixing.beats, into, clock, len(mixing.audio)

    def _write(self, role):
        """The names under the decks."""
        for i, song in enumerate(self.decks.songs):
            self.roles[i]["text"] = role if role and i == self.decks.live and song else self.decks.role(i)
            self.titles[i]["text"] = song.title if song else ""
            self.artists[i]["text"] = song.artist if song else ""

    def follow(self, other):
        """Go on where another stage is, which is no longer looked at: the same songs on the same decks."""
        for name in ("decks", "going", "paused", "through", "fader", "goal", "mix", "lit", "hue", "glow"):
            setattr(self, name, getattr(other, name))
        for name in ("angle", "speed", "reach", "covers"):
            setattr(self, name, list(getattr(other, name)))
        self.at, self.lamped, self.held = time.monotonic(), -1.0, None
        self._ask_for_pictures()
        self._tidy()
        self._place_knob()

    def _name(self, i):
        """The name under which the pictures of a song's label are kept."""
        song = self.decks.songs[i]
        return song and ("label", song.key, i, 0 if self.covers[i] is None else id(self.covers[i]))

    def _ask_for_pictures(self):
        fresh = False
        for i, song in enumerate(self.decks.songs):
            if song is None:
                continue
            art = self.cover(song.key)
            if art is not None and art is not self.covers[i]:
                self.covers[i] = art
            name = self._name(i)
            if name not in self.pictures:
                self.pictures[name], fresh = [], True
                art = self.covers[i]
                if art is None:
                    art = D.plain_label(zlib.crc32(repr(song.key).encode()), D.TINTS[i])
                for part, first in ((range(1), 1), (range(1, D.FRAMES), 5)):    # one soon, to have something to show
                    self.painter.ask(name, lambda art=art, part=part: (
                        D.png(self.cut(D.label(art, k * 360 / D.FRAMES))) for k in part), first)
        if fresh:
            self._tidy()

    def _tidy(self):
        """Forget the pictures of songs that are gone."""
        keep = {self._name(i) for i in (0, 1)}
        for name in [n for n in self.pictures if n[0] == "label"]:
            if name not in keep:
                del self.pictures[name]

    def _collect(self):
        for _ in range(self.most):
            try:
                name, data = self.painter.done.get_nowait()
            except queue.Empty:
                return
            if name == "glow":
                self.glower = data
                continue
            if name in self.pictures or name[0] != "label":
                self.pictures.setdefault(name, []).append(self._photo(data))
            if data[:2] == b"P6":
                return                     # a whole window is enough for one turn

    # -- motion ---------------------------------------------------------------------------------------
    def tick(self):
        """Move everything by the time since the last call. Returns the milliseconds until the next one."""
        clock = time.monotonic()
        dt, self.at = min(0.2, clock - self.at), clock
        self._collect()
        moving = not self.painter.done.empty()
        records = tuple(s is not None for s in self.decks.songs)
        for i in (0, 1):
            goal = D.SPEED if self.decks.turns(i, self.going) else 0.0
            change = D.SPEED * dt / (0.9 if goal else 0.7)
            self.speed[i] += float(np.clip(goal - self.speed[i], -change, change))
            self.angle[i] = (self.angle[i] + self.speed[i] * dt) % 360
            moving |= self._draw_arm(i, dt) or self.speed[i] > 0
            self._draw_record(i, records[i])
        if self.held is None and abs(self.goal - self.fader) > 0.002:
            self.fader += (self.goal - self.fader) * min(1.0, dt * 7)
            self._place_knob()
            moving = True
        self._draw_back(records, clock, dt)
        if clock - self.looked > 2:
            self.looked, self.busy = clock, full_screen()
        return SLOW if self.busy else FAST if moving or self.lit else STILL

    def _draw_record(self, i, there):
        frames = self.pictures.get(self._name(i), []) if there else []
        k = int(self.angle[i] * D.FRAMES / 360) % D.FRAMES
        ready = len(frames) == D.FRAMES
        if frames or not there:
            self._put(self.labels[i], (frames[k] if ready else frames[0]) if frames else None)
        tape = self.pictures.get("mark", [])
        if there and len(tape) == D.FRAMES:
            if not ready:
                k = 0
            if self.shown.get(self.marks[i]) is not tape[k]:
                self._put(self.marks[i], tape[k])
                x, y = self.spots[k]
                self.c.coords(self.marks[i], self.middles[i][0] + x, self.middles[i][1] + y)
        else:
            self._put(self.marks[i], None)

    def _draw_arm(self, i, dt):
        """Lift it over to where the song is. True while it moves."""
        live, there = i == self.decks.live, self.decks.songs[i] is not None
        old = self.decks.mixing and self.decks.leaving and not live
        goal = self.reach[i] if old else D.needle((self.through or 0.0) if live else 0.0) if \
            there and (live or self.decks.mixing) else D.needle(None)
        off = goal - self.reach[i]
        self.reach[i] += off * min(1.0, dt * 5) if abs(off) > 0.05 else 0
        pictures = self.pictures.get("arm", [])
        if len(pictures) == len(self.steps):
            k = int(np.abs(self.steps - D.arm_angle(self.reach[i])).argmin())
            self._put(self.arms[i], pictures[k])
        return abs(off) > 0.5

    def _draw_back(self, records, clock, dt):
        on = self.glow and self.mix is not None and self.decks.mixing
        if self.glower is not None:         # until it is there, a glow taken over from another stage waits
            self.lit = min(1.0, self.lit + dt / 2) if on else max(0.0, self.lit - dt / 1.5)
        if not self.lit or self.glower is None:
            plain = self.pictures.get(("back", records))
            if plain:
                self._put(self.back, plain[0])
            return
        if clock - self.lamped < GLOW:
            return
        self.lamped = clock
        if on:                              # afterwards it goes down in the color it had
            self.hue = D.hue(self.beat(clock + GLOW / 2))
        ease = self.lit * self.lit * (3 - 2 * self.lit)
        data = D.ppm(self.glower.picture(self.hue, D.GLOW * ease))
        if self.lamp is None:
            self.lamp = self._photo(data)
        else:
            self.lamp.configure(data=data)
        self._put(self.back, self.lamp)

    def beat(self, clock):
        """How many beats of this mix have been heard, with the part of the one that is going on."""
        beats, into, when, _ = self.mix
        at = into + ((clock - when) * SR if self.going else 0)
        n = len(beats)
        if n < 2:                           # no beat that could be followed
            return at / SR
        if at < beats[0]:
            return float((at - beats[0]) / (beats[1] - beats[0]))
        if at > beats[-1]:
            return float(n - 1 + (at - beats[-1]) / (beats[-1] - beats[-2]))
        return float(np.interp(at, beats, np.arange(n)))

    # -- the mouse ------------------------------------------------------------------------------------
    def _place_knob(self):
        x, y, far = FADER
        x += (2 * self.fader - 1) * far
        self.c.coords("knob", x - 7, y - 15, x + 7, y + 16)
        self.c.coords("line", x, y - 13, x, y + 14)

    def _deck_at(self, x, y):
        return next((i for i, (a, b) in enumerate(D.AT) if np.hypot(x - a, y - b) <= D.PLATTER), None)

    def _can(self, i):
        """What a click on a deck does. While paused neither record turns, so nobody sees which one is the song
        that plays: both play it, or a click meant for that would leave it early."""
        if i is None or self.decks.songs[i] is None:
            return ""
        if i == self.decks.live or self.paused:
            return "Click the record to pause" if self.going else "Click the record to play"
        return "" if self.decks.mixing else "Click the record, or push the crossfader over, to mix it in now"

    def _hover(self, i):
        i = i if self._can(i) else None
        if i == self.over:
            return
        self.over = i
        for k, item in enumerate(self.rings):
            if k == i and self.pictures.get("ring"):
                self._put(item, self.pictures["ring"][0])
            self.c.itemconfigure(item, state="normal" if k == i else "hidden")
        self.c.configure(cursor="hand2" if i is not None else "")
        self.on_hint(self._can(i))

    def _moved(self, e):
        self._hover(self._deck_at(e.x, e.y))

    def _on_fader(self, x, y):
        return abs(y - FADER[1]) < 20 and abs(x - FADER[0]) < FADER[2] + 14

    def _pressed(self, e):
        if self._on_fader(e.x, e.y):
            if not self.decks.mixing and not self.paused and self.decks.songs[1 - self.decks.live]:
                self.gripped = e.x, time.monotonic()
            return
        self.down = self._deck_at(e.x, e.y), time.monotonic()

    def _woke(self):
        self.woken = time.monotonic()

    def _dragged(self, e):
        if self.gripped and (self.held is not None or abs(e.x - self.gripped[0]) > 8):  # pushed, not just clicked
            self.held = float(np.clip((e.x - FADER[0]) / FADER[2] / 2 + 0.5, 0, 1))
            self.fader = self.held
            self._place_knob()

    def _released(self, e):
        """A click that only brings the window to the front must not pause the music or skip a song: the
        records are what it hits most of the time."""
        down, self.down = self.down, None
        grip, self.gripped = self.gripped, None
        if self.held is not None:
            over, self.held = abs(self.held - self.decks.live) > 0.6, None
            if over and not self.decks.mixing and grip and abs(grip[1] - self.woken) > 0.3:
                self.on_next()
        elif down and abs(down[1] - self.woken) > 0.3:
            i = self._deck_at(e.x, e.y)
            if i == down[0] and self._can(i):
                (self.on_play if i == self.decks.live or self.paused else self.on_next)()

    def close(self):
        self.painter.stop()


class Mini(Stage):
    """The decks of the mini player: the names of the songs, a line of text, the kind of mix, and one button to
    play or pause.
    A click on a record does nothing here. They are small, and it would be too easy to leave a song by mistake."""
    place, cut, table = staticmethod(D.small), staticmethod(D.half), staticmethod(D.small_table)
    size, most, bends = 0.5, 12, 28

    def _furnish(self, c):
        middle, high = D.MINI[0] / 2, self.middles[0][1]
        self.titles = [Words(c, x, 149, ("Segoe UI Semibold", 10), TEXT, "n", 176) for x, _ in self.middles]
        self.line = Words(c, middle, 170, ("Segoe UI Semibold", 11), TEXT, "n", D.MINI[0] - 16)
        self.kind = Words(c, middle, 192, ("Segoe UI", 10), DIM, "n", D.MINI[0] - 16)
        self.signs = {(going, over): self._photo(D.png(D.sign(going, over)))
                      for going in (True, False) for over in (True, False)}
        self.pauses, self.touched = False, False    # whether a press pauses, and whether the mouse is on it
        self.button = c.create_image(middle, high, state="hidden")
        self.press(None)
        c.tag_bind(self.button, "<Enter>", lambda e: self._touch(True))
        c.tag_bind(self.button, "<Leave>", lambda e: self._touch(False))
        c.tag_bind(self.button, "<Button-1>", lambda e: self.on_play())
        c.bind("<space>", lambda e: self.on_play())

    def press(self, pauses):
        """What the button is for: True to pause, False to play, None while there is nothing to do."""
        self.pauses = bool(pauses)
        self._put(self.button, self.signs[self.pauses, self.touched])
        self.c.itemconfigure(self.button, state="hidden" if pauses is None else "normal")

    def _touch(self, over):
        self.touched = over
        self.c.configure(cursor="hand2" if over else "")
        self._put(self.button, self.signs[self.pauses, over])

    def _write(self, role):
        for i, song in enumerate(self.decks.songs):
            self.titles[i]["text"] = song.title if song else ""
            self.titles[i]["foreground"] = TEXT if i == self.decks.live or self.decks.mixing else DIM

    def _place_knob(self):
        """There is no crossfader."""
