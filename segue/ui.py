"""The window."""
import logging
import os
from pathlib import Path
import threading
import time
import tkinter as tk
from tkinter import ttk
import webbrowser

from . import SR, __version__, devices, update
from .analysis import Listener
from .engine import LENGTHS, Engine
from .mixer import EFFECTS
from .media import Follower, MediaSession, name_of
from .decks import H, MINI, W
from .settings import LEADS, Settings
from .stage import Mini, Stage, Words, keep_awake

log = logging.getLogger("segue")
BG, PANEL, TEXT, DIM, ACCENT, WARN = "#16171b", "#25272e", "#f2f2f4", "#a3a6b1", "#ff5a6e", "#ffb454"
LIGHT = "#c9ccd6"  # for small text that the glow gets close to
CABLE_URL = "https://vb-audio.com/Cable/"
SWITCHES = (("stems", "Stem Separation", "Splits songs into parts. Needs a restart"),
            ("keep", "Auto Resume", "Presses Play if the music stops by itself"),
            ("glow", "Beat Glow", "A new color on every beat of a mix"),
            ("vary", "Mix Variety", "Never the same mix twice in a row"))
# What each effect sounds like, shown while the mouse is over its name in the settings. docs/guide.html says the same
SOUNDS = {
    "parts": "The new song takes over the drums, then the bass, then melody and voice.",
    "filter": "The old song thins out into reverb while the new one opens up.",
    "swap": "Both beats run side by side, then the bass changes hands all at once.",
    "chop": "The beat is cut back and forth between the songs, faster and faster.",
    "echo": "The old song stops on the beat and rings out in echoes over the new one.",
    "build": "The old song loops, shorter and higher each time, then the new one drops.",
    "riser": "A filter and rising noise pull everything up, then the new beat drops.",
    "spin": "The old record is spun back, and the new beat lands on the bar line.",
    "wash": "The old song dissolves into reverb and the new one rises out of it.",
    "brake": "The old song slows down like a record being switched off.",
    "dive": "The old song sinks under a closing filter while the new one comes in above.",
    "jet": "A jet-like sweep runs through the old song while it leaves.",
    "gate": "The old song is chopped into ever shorter bursts, then the new beat lands.",
    "half": "The old song drops to half speed for its last bars, then the new beat hits.",
    "breakdown": "The old beat drops out for a bar or two, then the new one crashes in.",
    "phone": "The old song shrinks to a small radio's sound until the new beat opens up.",
    "scratch": "The new song's first beat is scratched in by hand, then let go.",
    "reverse": "The new song's first beat, played backwards, rises into the change.",
    "wind": "The old song speeds up towards a faster one.",
    "freeze": "The old song's last chord is held still while the new song begins under it.",
    "key": "Moves the old song by one or two semitones when that makes the chords fit.",
    "ride": "Lets songs with different tempos share a beat: one glides into the other."}


class Tip:
    """A line of text beside the mouse while it rests on a widget."""
    WAIT = 350  # milliseconds, so that nothing flickers while the mouse only passes

    def __init__(self, widget, text):
        self.widget, self.text, self.window, self.due = widget, text, None, None
        widget.bind("<Enter>", self._enter, add="+")
        for event in ("<Leave>", "<Destroy>"):
            widget.bind(event, self.hide, add="+")

    def _enter(self, _=None):
        self.hide()
        self.due = self.widget.after(self.WAIT, self.show)

    def show(self):
        self.hide()
        self.window = w = tk.Toplevel(self.widget, bg=DIM)
        w.withdraw()
        w.overrideredirect(True)
        w.attributes("-topmost", True)
        tk.Label(w, text=self.text, bg=PANEL, fg=TEXT, font=("Segoe UI", 9), padx=8, pady=4).pack(padx=1, pady=1)
        w.update_idletasks()
        at, below = self.widget, self.widget.winfo_rooty() + self.widget.winfo_height() + 4
        top = at.winfo_toplevel()                 # it stays within the window that it belongs to
        most = top.winfo_rootx() + top.winfo_width() - w.winfo_reqwidth() - 8
        w.geometry(f"+{max(top.winfo_rootx() + 8, min(at.winfo_rootx(), most))}+{below}")
        w.deiconify()

    def hide(self, _=None):
        if self.due:
            self.widget.after_cancel(self.due)  # also when the settings are closed
        if self.window:
            self.window.destroy()
        self.due = self.window = None


def countdown(s):
    """What is left of the song that is heard, and when the mix starts. "" when that is not known."""
    if s.left is None:
        return ""

    def clock(seconds):
        return f"{int(seconds + 0.5) // 60}:{int(seconds + 0.5) % 60:02d}"
    text = f"{'' if s.sure else 'About '}{clock(s.left)} Left"
    if s.mix is not None:
        text += f", Mix Starts in {clock(s.mix)}" if s.mix > 0 else ", Mixing Now"
    return text


def room(seconds):
    """How much longer a recording can get. Rounded, because it also depends on what other programs need."""
    if seconds is None:
        return ""
    if seconds >= 5400:
        return f"Room for About {round(seconds / 1800) / 2:g} More Hours"
    if seconds >= 600:
        return f"Room for About {round(seconds / 300) * 5} More Minutes"
    return "Room for a Few More Minutes, Then the Mix Starts"


LITTLE = {"a", "and", "as", "for", "in", "into", "of", "s", "the", "to", "with"}  # words that stay small in a title


def titled(text):
    """What a mix is made of, written like the names in the window: Low-Pass Dive, 16 Bars, 175 to 132 BPM."""
    return " ".join(w if i and w in LITTLE else "-".join(part[:1].upper() + part[1:] for part in w.split("-"))
                    for i, w in enumerate(text.split(" ")))


def working(s):
    """What is going on while the next song has no mix yet: most of that time it is still arriving."""
    if s.wait >= 1:
        return f"Listening to the start of this song, {int(s.wait + 0.5)} s more before it can be mixed in"
    return "Working out the transition"


class App:
    def __init__(self, media_factory=MediaSession, listener=None, io_factory=devices.AudioIO):
        self.cfg = Settings.load()
        self.media_factory, self.io_factory = media_factory, io_factory
        self.listener = listener
        self.updater = update.Updater()
        self.engine = self.io = self.media = None
        self.using = ["", ""]           # the devices that are listened to and played through
        self.loading = ""
        self.problem = ""
        self.ready = threading.Event()  # set by the loader; Tk may only be touched from here
        self.root = r = tk.Tk()
        r.title(f"Segue {__version__}")
        icon = Path(__file__).parents[1] / "Segue.ico"
        if os.name == "nt" and icon.exists():
            r.iconbitmap(default=str(icon))
        r.configure(bg=BG)
        r.resizable(False, False)       # the pictures of the decks are made for this size
        self._style()
        self._build()
        r.protocol("WM_DELETE_WINDOW", self.close)
        if listener is None:
            self._load_models()
        else:
            self.start()
        keep_awake()
        self._refresh()
        self._animate()

    def _style(self):
        s = ttk.Style(self.root)
        s.theme_use("clam")
        s.configure(".", background=BG, foreground=TEXT, fieldbackground=PANEL, bordercolor=PANEL,
                    lightcolor=PANEL, darkcolor=PANEL, font=("Segoe UI", 10))
        s.configure("Dim.TLabel", foreground=DIM)
        s.configure("Title.TLabel", font=("Segoe UI Semibold", 17))
        s.configure("Warn.TLabel", foreground=WARN)
        s.configure("TButton", background=PANEL, padding=(9, 7), relief="flat")
        s.map("TButton", background=[("active", "#343843")], foreground=[("disabled", DIM)])
        s.configure("Accent.TButton", background=ACCENT, foreground="#1a0a0d")
        s.map("Accent.TButton", background=[("disabled", PANEL), ("active", "#ff7b8b")])
        s.configure("Lead.Horizontal.TProgressbar", background=ACCENT, troughcolor=PANEL,
                    thickness=6)
        s.map("TCombobox", fieldbackground=[("readonly", PANEL)], foreground=[("readonly", TEXT)])
        s.configure("TCombobox", arrowcolor=TEXT)
        s.configure("TEntry", insertcolor=TEXT, selectbackground=ACCENT, selectforeground="#1a0a0d", padding=4)
        s.map("TEntry", bordercolor=[("focus", ACCENT)])
        s.configure("Wrong.TEntry", foreground=WARN)
        s.configure("Small.TButton", font=("Segoe UI", 9), padding=(7, 0))
        s.map("TCheckbutton", background=[("active", BG)])
        self.root.option_add("*TCombobox*Listbox.background", PANEL)
        self.root.option_add("*TCombobox*Listbox.foreground", TEXT)

    def _build(self):
        """Everything is on one canvas, so that the glow of a mix can lie under all of it."""
        c = self.canvas = tk.Canvas(self.root, width=W, height=H, bg=BG, highlightthickness=0)
        c.pack()
        self.hint = ""
        self.stage = self.full = Stage(c, self._cover, self.toggle, lambda: self.go_next("decks"), self._hint,
                                       self.cfg.glow)
        self.mini = self.little = None  # the decks of the mini player, and what they are on, once it has been used
        self.trouble = ""
        self.places = {}                # where the window was as a mini player (True) and otherwise
        middle = W / 2
        self.state = Words(c, 24, 14, ("Segoe UI", 10), LIGHT)
        self.left = Words(c, W - 24, 11, ("Segoe UI Semibold", 12), TEXT, "ne")
        self.title = Words(c, middle, 408, ("Segoe UI Semibold", 17), TEXT, "n", 700)
        self.artist = Words(c, middle, 440, ("Segoe UI", 10), DIM, "n", width=640, justify="center")
        self.how = Words(c, middle, 418, ("Segoe UI", 11), TEXT, "n", width=700, justify="center")
        self.bar = ttk.Progressbar(c, style="Lead.Horizontal.TProgressbar", maximum=1)
        self.bar_at = c.create_window(24, 464, window=self.bar, anchor="nw", width=W - 48, height=14)
        self.lead = Words(c, 24, 480, ("Segoe UI", 10), LIGHT)
        self.play = self._button("Pause", 8, self.toggle, "Pause or play. While paused, the head start fills up again",
                                 "Accent.TButton")
        self.skip = self._button("Mix to Next", 11, self.go_next, "Mixes the next song in as soon as that is possible")
        self.drop = self._button("Drop to Drop", 12, self.drop_mix,
                                 "Runs the build-up of this song into the drop of the next one")
        self.edm = self._button("", 14, self.edm_mode, "In EDM Mode, Segue mixes drop to drop by itself")
        self.first = self._button("Listen First", 12, self.listen_first,
                                  "Records your playlist in silence, then mixes it knowing every song")
        self.cancel = self._button("Cancel", 7, self.cancel_recording, "Forgets the recording and goes back to live")
        self.setup = self._button("Settings", 8, self.settings, "Head start, length of the mixes, effects, updates")
        self.get = self._button("Get VB-CABLE", 13, lambda: webbrowser.open(CABLE_URL), "", "Accent.TButton")
        self.again = self._button("Try Again", 9, self.start, "")
        self.shrink = self._button("Mini Player", 10, self.switch,
                                   "A small window with both decks and the times, in front of all others", "Small.TButton")
        self.shrink_at = c.create_window(W - 24, 481, window=self.shrink, anchor="ne")
        self.row = ()
        self._arrange(self.play, self.skip, self.drop, self.edm, self.first, self.setup)
        self._show_edm()
        self.note = Words(c, middle, 552, ("Segoe UI", 10), WARN, "n", width=700, justify="center")
        self.about = Words(c, middle, 584, ("Segoe UI", 9), LIGHT, "n", 710)

    def _button(self, text, width, command, hint, style="TButton"):
        b = ttk.Button(self.canvas, text=text, width=width, style=style, command=command)
        b.bind("<Enter>", lambda e: self._hint(hint))
        b.bind("<Leave>", lambda e: self._hint(""))
        return b

    def _hint(self, text):
        self.hint = text

    def _cover(self, key):
        return self.media.cover(key) if self.media else None

    def switch(self):
        """From the window to the mini player, or back. It is one window, so it stays one entry in the taskbar.
        Each of the two remembers where it was."""
        if self.mini is None:
            c = self.little = tk.Canvas(self.root, width=MINI[0], height=MINI[1], bg=BG, highlightthickness=0)
            self.mini = Mini(c, self._cover, self.toggle, glow=self.cfg.glow)
            self.grow = ttk.Button(c, text="Full Window", width=0, style="Small.TButton", command=self.switch)
            c.create_window(MINI[0] / 2, 147, window=self.grow, anchor="s")
        small, r = self.stage is self.full, self.root
        self.places[not small] = r.geometry().partition("+")[2]
        old, self.stage = self.stage, self.mini if small else self.full
        self.stage.follow(old)
        old.c.pack_forget()
        self._show()
        self.stage.c.pack()
        r.attributes("-topmost", small)
        if self.places.get(small):
            r.geometry("+" + self.places[small])
        self._hint("")
        self.stage.c.focus_set()
        log.info("mini player %s", "on" if small else "off")

    def _arrange(self, *buttons):
        """Put these buttons side by side, and take away the others."""
        if buttons == self.row:
            return
        self.canvas.delete("row")
        self.row, gap = buttons, 8
        wide = [b.winfo_reqwidth() for b in buttons]
        x = (W - sum(wide) - gap * (len(wide) - 1)) / 2
        for b, w in zip(buttons, wide):
            self.canvas.create_window(round(x), 508, window=b, anchor="nw", tags="row")
            x += w + gap

    # -- running --------------------------------------------------------------------------------
    def _load_models(self):
        def work():
            def say(t):
                self.loading = t
            say("Loading the AI models. The first time, this downloads them.")
            self.listener = Listener(use_stems=self.cfg.stems).load(lambda t: say(t + "..."))
            self.loading = ""
            self.ready.set()
            self.listener.load_stems()
        threading.Thread(target=work, daemon=True, name="models").start()

    def start(self, whole=False):
        self.stop()
        self.problem = ""
        try:
            ins, outs = devices.list_devices()
            source, speakers = devices.pick_devices(ins, outs, self.cfg.source, self.cfg.speakers,
                                                    devices.default_output())
            if not source:
                self.problem = "cable"
                return
            if not speakers:
                self.problem = "No speakers or headphones were found."
                return
            self.engine = Engine(self.listener, self.cfg.lead, self.cfg.max_blend,
                                 on_need_next=lambda: self.media.next(),
                                 on_filled=lambda: self.media.pause(),
                                 on_live=lambda: self.media.listen(),
                                 effects=tuple(k for k in EFFECTS if k not in self.cfg.off),
                                 edm=self.cfg.edm, whole=whole, dynamic=self.cfg.dynamic_length,
                                 nobody=lambda: self.media.f.nobody(), vary=self.cfg.vary)
            self.media = self.media_factory(Follower(self.engine, self.cfg.keep))
            self.io = self.io_factory(self.engine, ins[source], outs[speakers])
            self.using = [source, speakers]
            self.media.start()
            self.io.start()
            log.info("listening to %s, playing to %s%s", source, speakers,
                     ", recording everything first" if whole else "")
        except Exception as e:
            log.exception("could not start audio")
            self.stop()  # otherwise the window would look as if it were running
            self.problem = f"Audio could not start: {e}"

    def _apply(self, ins, outs):
        """New settings while the sound runs. Nothing starts again, so the head start and a recording are kept."""
        cfg = self.cfg
        self.media.f.keep = cfg.keep
        self.engine.adjust(cfg.lead, cfg.max_blend, cfg.dynamic_length,
                           tuple(k for k in EFFECTS if k not in cfg.off), cfg.vary)
        for which, (key, known, what) in enumerate((("source", ins, "listening to"), ("speakers", outs, "playing to"))):
            name, old = getattr(cfg, key), self.using[which]
            if name == old or name not in known:
                continue
            try:
                self.io.move(which, known[name])
                self.using[which] = name
                log.info("now %s %s", what, name)
            except Exception:
                log.exception("could not change to %s", name)
                setattr(cfg, key, old)
                self.engine.last_note = f"{name} could not be used. Segue is still {what} {old}."
                self.engine.noted = time.monotonic()

    def stop(self):
        if self.io:
            self.io.stop()
        self.io = None
        if self.media:  # it holds on to the engine and all of its stored audio
            self.media.stop()

    def toggle(self):
        if not self.io:
            return
        if self.engine.whole and self.engine.state == "recording":
            if self.engine.paused:
                self.engine.resume()
                self.media.play()
            else:
                self.media.pause()
                self.engine.pause()
            return
        if self.engine.state == "buffering":  # nothing is heard yet, so there is nothing to pause
            away = self.engine.paused and not self.engine.ended
            self.engine.start_now()
            if away:
                self.media.play()
            return
        if self.engine.paused:
            over = self.engine.ended  # the queue has run out; only the stored audio is left
            self.engine.resume(keep_ended=True)
            if not over:
                self.media.play()
        else:
            self.engine.hold()

    def go_next(self, where="button"):
        if self.io:
            log.info("asked to mix to the next song (%s)%s", where, ", while paused" if self.engine.paused else "")
            self.engine.next()

    def listen_first(self):
        """Start to record everything, play the mix of what was recorded, or end that."""
        if not self.io:
            return
        if not self.engine.whole:
            self.start(whole=True)
            self.media.play()
        elif self.engine.state == "recording":
            self.engine.play_mix()
        elif self.engine.state != "planning":
            log.info("mix ended by the listener, %.0f s before its end", self.engine.lead / SR)
            self.start()

    def cancel_recording(self):
        log.info("recording cancelled after %.0f s", self.engine.tl.head / SR)
        self.start()

    def drop_mix(self):
        if self.io:
            self.engine.drop()

    def edm_mode(self):
        self.cfg.edm = not self.cfg.edm
        self.cfg.save()
        if self.engine:
            self.engine.edm = self.cfg.edm
        log.info("EDM mode %s", "on" if self.cfg.edm else "off")
        self._show_edm()

    def _show_edm(self):
        self.edm.configure(text="EDM Mode: On" if self.cfg.edm else "EDM Mode: Off",
                           style="Accent.TButton" if self.cfg.edm else "TButton")

    def close(self, why="by the listener"):
        log.info("Segue closed %s", why)
        self.stop()
        for stage in (self.full, self.mini):
            if stage:
                stage.close()
        self.root.destroy()

    # -- display --------------------------------------------------------------------------------
    def _refresh(self):
        if self.updater.state == "ready" and self.updater.install():
            self.close("for an update")  # the Patch is waiting for this
            return
        if self.ready.is_set():
            self.ready.clear()
            self.start()
        if self.io and self.engine.over:  # the recorded mix has been heard: back to mixing live
            log.info("the mix is over")
            self.start()
        self._show()
        self.root.after(150, self._refresh)

    def _animate(self):
        """Move the records. Nothing is drawn while the window is minimized."""
        try:
            wait = 500 if self.root.state() == "iconic" else self.stage.tick()
        except Exception:
            log.exception("the decks could not be drawn")
            return
        self.root.after(wait, self._animate)

    def _show(self):
        self.trouble = ""
        self._show_all()
        if self.stage is self.mini:
            self._show_mini()

    def _show_mini(self):
        """One line, from what the window says in several places."""
        state = self.state["text"]
        ready = state in ("The Mix Is Ready", "Planning the Mix")
        self.mini.line["text"] = self.trouble or (state if ready else self.left["text"] or self.title["text"] or state)
        self.mini.line["foreground"] = WARN if self.trouble or self.problem else TEXT
        # the kind of mix without what it is made of, as soon as it is known
        what, _, how = self.how["text"].partition(": ")
        how = how.partition(",")[0]
        self.mini.kind["text"] = how if what == "Mixing Now" else f"{what}: {how}" if what == "Next Mix" else ""
        self.mini.kind["foreground"] = TEXT if what == "Mixing Now" else DIM
        self.mini.press(None if self.loading or not self.io else self.play["text"] == "Pause")

    def _show_all(self):
        on = self.io is not None
        L = self.listener
        self.left["text"] = ""
        about = ""
        if L is not None and L.hardware and not self.loading:
            split = f", splits songs {L.stem_speed:.0f}x faster than they play" \
                if L.stem_model is not None and L.stem_speed >= 2 else ""
            about = f"AI runs on {L.hardware}{split}"
        self.about["text"] = self.hint or about
        for b in (self.play, self.skip, self.drop):
            b.state(["!disabled" if on else "disabled"])
        if self.loading or not on:
            self.stage.show()
            self.bar["value"] = 0
            self.how["text"] = self.lead["text"] = self.artist["text"] = self.note["text"] = ""
            self.state["text"] = "Starting" if self.loading else "Not Running"
            self.title["text"] = "Getting Ready" if self.loading else "Setup Needed"
            self.artist["text"] = self.loading
            if self.problem == "cable":
                self.artist["text"] = (
                    "Segue needs a virtual audio cable, so that your music reaches it and not your speakers. Install "
                    "VB-CABLE (free) and restart the PC. Then, in Windows Settings, System, Sound, Volume mixer, set "
                    "the output of your music app to CABLE Input while a song is playing.")
            elif self.problem:
                self.artist["text"] = self.problem
            help_ = bool(self.problem) and not self.loading
            for item in (self.bar_at, self.shrink_at):
                self.canvas.itemconfigure(item, state="hidden" if help_ else "normal")
            self._arrange(*((self.get, self.again) if help_ else ()), self.setup)
            return
        for item in (self.bar_at, self.shrink_at):
            self.canvas.itemconfigure(item, state="normal")
        s = self.engine.status()
        self._show_whole(s)
        if s.whole and s.state in ("recording", "planning"):
            return
        self.play["text"] = {"paused": "Play", "buffering": "Play Now"}.get(s.state, "Pause")
        self.state["text"] = {"waiting": "Waiting for Music", "buffering": "Getting Ahead",
                              "playing": "Now Playing", "paused": "Paused"}[s.state]
        self.title["text"] = self.artist["text"] = self.how["text"] = ""
        self._show_decks(s)
        if s.state == "buffering":
            left = max(0, s.target - s.lead)
            self.title["text"] = f"Music Starts in {left:.0f} s"
            self.artist["text"] = "Listening ahead. Play Now starts at once, with fewer seconds for the mixes"
            if s.rest:
                self.title["text"] = "The Music Has Stopped"
                self.artist["text"] = f"Waiting for it to go on. What is stored plays in {s.rest:.0f} s"
        elif s.now:
            self.left["text"] = countdown(s)
            self.how["text"] = self._mix_text(s)
            if s.ready:
                self.state["text"] = "The Mix Is Ready"
                self.how["text"] = "The mix has waited for you. Press Play to hear it"
        else:
            self.title["text"] = "Press Play in Your Music App" if s.state == "waiting" else "Playing"
        hunt = self.engine.hunt
        looking = hunt and hunt.auto and hunt.drop is None  # not asked for, and nothing found yet
        self.drop["text"] = "Cancel Drop" if hunt and not looking else "Drop to Drop"
        self.bar["value"] = min(1, s.lead / max(1, s.target))
        self.lead["text"] = f"{s.lead:.0f} s Ahead of You"
        if s.whole:
            self.bar["value"] = 1 - min(1, s.lead / max(1, s.seconds))
            self.lead["text"] = f"Song {s.now.number if s.now else 1} of {s.songs}"
        if s.filling and s.lead < s.target:
            self.lead["text"] += f", Catching Up to {s.target:.0f} s While Paused"
        self.note["text"] = self._warning(s)

    def _show_decks(self, s):
        going = s.state == "playing"
        behind = getattr(self.io, "behind", 0.0)  # what is seen is to go with what is heard
        into = s.into - int(behind * SR)
        self.stage.show(s.now, s.next, s.mixing if into >= 0 else None, into, going, s.through,
                        {"paused": "PAUSED", "buffering": "UP FIRST"}.get(s.state, ""))

    def _mix_text(self, s):
        """The line under the decks: what is being mixed, or what will be."""
        decks = self.stage.decks
        if decks.mixing:
            song = decks.songs[decks.live if decks.leaving else 1 - decks.live]
            return f"Mixing Now: {titled(song.how)}" if song and song.how else "Mixing Now"
        if self.engine.hunt:
            return self.engine.hunt.text
        if self.engine.skip:
            return "Moving on as soon as the next song can be mixed in"
        if not s.next or s.state == "waiting":  # nothing is stored, so there is nothing to mix
            return ""
        return f"Next Mix: {titled(s.next.how)}" if s.next.how else working(s)

    def _show_whole(self, s):
        """The mode that listens to everything first."""
        recording = s.whole and s.state in ("recording", "paused") and self.engine.state == "recording"
        for b in (self.skip, self.drop):
            b.state(["disabled" if s.whole and (recording or b is self.drop) else "!disabled"])
        planning = s.whole and self.engine.state == "planning"
        self.first["text"] = "Listen First" if not s.whole else \
            "Play the Mix" if recording or planning else "End the Mix"
        self.first["style"] = "Accent.TButton" if recording and s.seconds else "TButton"
        self.first.state(["disabled" if planning or recording and not s.seconds else "!disabled"])
        self._arrange(self.play, self.skip, self.drop, self.edm, self.first, *([self.cancel] if recording else []),
                      self.setup)
        if s.whole and s.state in ("recording", "planning"):
            now = self.engine.tracks[-1] if self.engine.tracks else None
            self.stage.show(now, None, None, 0, recording and bool(self.media.f.playing), None,
                            "RECORDED" if planning else "RECORDING")
            self.play["text"] = "Pause"
            self.state["text"] = "Planning the Mix" if planning else "Listening First"
            self.title["text"] = "Start Your Playlist" if not s.seconds else \
                f"{s.songs} Song{'' if s.songs == 1 else 's'}, " \
                f"{int(s.seconds // 60)}:{int(s.seconds % 60):02d} Recorded"
            self.artist["text"] = "" if planning else "The mix starts when the playlist ends, or with Play the Mix"
            self.how["text"], self.lead["text"] = "", "" if planning else room(s.room)
            self.bar["value"] = 0
            self.note["text"] = self._warning(s)

    def _warning(self, s):
        m = self.media
        if m.error:
            self.trouble = "Something is wrong, see the full window"
            return m.error
        if m.f.playing and not s.lead and self.io.level < 1e-4:
            self.trouble = "No sound yet, see the full window"
            return (f"{name_of(m.app) if m.app else 'Music'} is playing but no sound is reaching "
                    "Segue. In Windows Settings, System, Sound, Volume mixer, set its output to "
                    "CABLE Input.")
        if m.elsewhere and s.state == "waiting":
            self.trouble = "Not playing through Segue, see the full window"
            return (f"{m.elsewhere} is playing, but not through Segue. To mix it, open Windows "
                    "Settings, System, Sound, Volume mixer and set its output to CABLE Input.")
        if self.engine.last_note and time.monotonic() - self.engine.noted < 20:
            return self.engine.last_note
        return " ".join(n + "." for n in self.listener.notes)

    def settings(self):
        w = tk.Toplevel(self.root, bg=BG)
        w.title("Segue Settings")
        w.transient(self.root)
        f = ttk.Frame(w, padding=(20, 8))
        f.pack(fill="both", expand=True)
        try:
            ins, outs = devices.list_devices()
        except Exception:
            ins, outs = {}, {}
        source, speakers = devices.pick_devices(ins, outs, self.cfg.source, self.cfg.speakers,
                                                devices.default_output())
        values = {}

        def row(text, widget):
            label = ttk.Label(f, text=text)
            label.pack(anchor="w", pady=(8, 2))
            widget.pack(fill="x")
            return label
        for key, text, names, cur in (
                ("source", "Listen To", list(ins), source),
                ("speakers", "Play Through", [n for n in outs if not devices.is_cable(n)],
                 speakers)):
            values[key] = tk.StringVar(value=cur)
            row(text, ttk.Combobox(f, textvariable=values[key], values=names, state="readonly",
                                   width=46))
        def slider(master, key, lo, hi):
            values[key] = tk.IntVar(value=getattr(self.cfg, key))
            return tk.Scale(master, from_=lo, to=hi, orient="horizontal", variable=values[key],
                            bg=BG, fg=TEXT, troughcolor=PANEL, highlightthickness=0, bd=0,
                            activebackground=ACCENT, showvalue=False)
        box = ttk.Frame(f)
        row(f"Head Start ({LEADS[0]} to {LEADS[1]} Seconds)", box)
        box.columnconfigure(0, weight=1)
        slider(box, "lead", *LEADS).grid(row=0, column=0, sticky="we")
        settle = self._number(box, values["lead"], *LEADS)
        box = ttk.Frame(f)
        length = row("Transition Length", box)
        box.columnconfigure(0, weight=1)
        slider(box, "max_blend", *LENGTHS).grid(row=0, column=0, sticky="we")
        ends = ttk.Frame(box)
        ends.grid(row=1, column=0, sticky="we")
        dynamic = values["dynamic_length"] = tk.BooleanVar(value=self.cfg.dynamic_length)

        def show_dynamic():
            on = dynamic.get()
            songs.configure(text="Dynamic: On" if on else "Dynamic: Off", style="Accent.TButton" if on else "TButton")
            length["text"] = "Dynamic Length (the Slider Sets the Longest)" if on else "Transition Length"

        def toggle_dynamic():
            dynamic.set(not dynamic.get())
            show_dynamic()
        songs = ttk.Button(box, width=12, command=toggle_dynamic)
        songs.grid(row=0, column=1, rowspan=2, padx=(12, 0))
        show_dynamic()
        for i, (text, side) in enumerate((("Short", "w"), ("Medium", ""), ("Long", "e"))):
            ends.columnconfigure(i, weight=1, uniform="ends")
            ttk.Label(ends, text=text, style="Dim.TLabel").grid(row=0, column=i, sticky=side)
        switches = ttk.Frame(f)
        switches.pack(fill="x", pady=(8, 0))
        for i, (key, name, what) in enumerate(SWITCHES):  # two by two, each with a line that says what it does
            values[key] = tk.BooleanVar(value=getattr(self.cfg, key))
            switches.columnconfigure(i % 2, weight=1, uniform="switches")
            cell = ttk.Frame(switches)
            cell.grid(row=i // 2, column=i % 2, sticky="nw", pady=(0, 3))
            ttk.Checkbutton(cell, text=name, variable=values[key]).pack(anchor="w")
            ttk.Label(cell, text=what, style="Dim.TLabel", font=("Segoe UI", 9)).pack(anchor="w", padx=(19, 0))
        ttk.Label(f, text="Effects").pack(anchor="w", pady=(5, 2))
        grid = ttk.Frame(f)
        grid.pack(fill="x")
        effects = {k: tk.BooleanVar(value=k not in self.cfg.off) for k in EFFECTS}
        for i, (k, name) in enumerate(EFFECTS.items()):
            tick = ttk.Checkbutton(grid, text=name, variable=effects[k])
            tick.grid(row=i // 5, column=i % 5, sticky="w", padx=(0, 12), pady=1)  # five across: it has to fit a laptop
            tick.tip = Tip(tick, SOUNDS[k])

        def save():
            settle()                        # a click on Save leaves the cursor in the field
            for k, v in values.items():
                setattr(self.cfg, k, v.get())
            self.cfg.off = [k for k, v in effects.items() if not v.get()]
            w.destroy()
            self.stage.glow = self.cfg.glow
            if self.io:
                self._apply(ins, outs)
            elif self.listener and not self.loading:  # there was no sound yet, such as for want of a device
                self.start()
            self.cfg.save()
        buttons = ttk.Frame(f)
        buttons.pack(fill="x", pady=(6, 0))
        ttk.Button(buttons, text="Save", style="Accent.TButton", command=save).pack(side="left")
        if hasattr(os, "startfile"):
            ttk.Button(buttons, text="Windows Volume Mixer",
                       command=lambda: os.startfile("ms-settings:apps-volume")
                       ).pack(side="left", padx=8)
        ttk.Label(f, text="The music plays on when you save. A longer head start fills up while you pause.", style="Dim.TLabel"
                  ).pack(anchor="w", pady=(6, 0))
        self._updates(f)
        return w

    def _number(self, box, value, lo, hi):
        """A field beside a slider, for typing the number. Returns what makes a number of whatever is in it."""
        typed = tk.StringVar(value=str(value.get()))
        field = ttk.Entry(box, textvariable=typed, width=5, justify="center", validate="key",
                          validatecommand=(box.register(lambda s: not s or s.isdecimal() and len(s) <= 3), "%P"))
        field.grid(row=0, column=1, padx=(12, 4))
        ttk.Label(box, text="s", style="Dim.TLabel").grid(row=0, column=2)

        def number():
            return int(typed.get() or -1)

        def show(*_):                       # the slider has moved
            if number() != value.get():
                typed.set(value.get())

        def read(*_):                       # half a number, such as the 12 of 120, leaves the slider where it is
            fits = lo <= number() <= hi
            field.configure(style="TEntry" if fits else "Wrong.TEntry")
            if fits and number() != value.get():
                value.set(number())

        def settle(*_):                     # the nearest number that is allowed, or the slider's for an empty field
            if typed.get():
                value.set(min(hi, max(lo, number())))
            typed.set(value.get())
        value.trace_add("write", show)
        typed.trace_add("write", read)
        for key in ("<Return>", "<KP_Enter>", "<FocusOut>"):
            field.bind(key, settle)
        return settle

    def _updates(self, f):
        """The part of Settings that gets new versions from GitHub."""
        u = self.updater
        ttk.Label(f, text="Updates").pack(anchor="w", pady=(10, 2))
        text = ttk.Label(f, style="Dim.TLabel", wraplength=340, justify="left")
        text.pack(anchor="w")
        row = ttk.Frame(f)
        row.pack(anchor="w", pady=(6, 0))

        def act():
            if u.state == "available":
                u.download()
            else:
                u.check()
        button = ttk.Button(row, command=act)
        page = ttk.Button(row, text="Download Page", command=lambda: webbrowser.open(update.PAGE))

        def show():
            can = u.state != "available" or update.installed()
            text["text"] = u.text or f"This is Segue {__version__}."
            if u.state == "available":
                text["text"] += " Segue closes, updates and opens again. Your settings are kept." \
                    if can else " This copy runs from the source, so it cannot update itself."
            button["text"] = {"available": "Update Now", "failed": "Try Again"}.get(
                u.state, "Check for Updates")
            button.state(["disabled" if u.state in ("busy", "ready") or not can else "!disabled"])
            button.pack(side="left")
            if u.state in ("available", "failed"):
                page.pack(side="left", padx=8)
            else:
                page.pack_forget()
            f.after(150, show)
        show()


def main():
    App().root.mainloop()
