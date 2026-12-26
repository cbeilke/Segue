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
from .engine import Engine
from .mixer import EFFECTS
from .media import Follower, MediaSession, name_of
from .settings import Settings

log = logging.getLogger("segue")
BG, PANEL, TEXT, DIM, ACCENT, WARN = "#16171b", "#202228", "#f2f2f4", "#9a9da8", "#ff5a6e", "#ffb454"
CABLE_URL = "https://vb-audio.com/Cable/"


def countdown(s):
    """What is left of the song that is heard, and when the mix starts. "" when that is not known."""
    if s.left is None:
        return ""

    def clock(seconds):
        return f"{int(seconds + 0.5) // 60}:{int(seconds + 0.5) % 60:02d}"
    text = f"{'' if s.sure else 'about '}{clock(s.left)} left"
    if s.mix is not None:
        text += f", mix starts in {clock(s.mix)}" if s.mix > 0 else ", mixing now"
    return text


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
        self.loading = ""
        self.problem = ""
        self.ready = threading.Event()  # set by the loader; Tk may only be touched from here
        self.root = r = tk.Tk()
        r.title(f"Segue {__version__}")
        icon = Path(__file__).parents[1] / "Segue.ico"
        if os.name == "nt" and icon.exists():
            r.iconbitmap(default=str(icon))
        r.configure(bg=BG)
        r.geometry("480x500")
        r.minsize(480, 480)
        self._style()
        self._build()
        r.protocol("WM_DELETE_WINDOW", self.close)
        if listener is None:
            self._load_models()
        else:
            self.start()
        self._refresh()

    def _style(self):
        s = ttk.Style(self.root)
        s.theme_use("clam")
        s.configure(".", background=BG, foreground=TEXT, fieldbackground=PANEL, bordercolor=PANEL,
                    lightcolor=PANEL, darkcolor=PANEL, font=("Segoe UI", 10))
        s.configure("Dim.TLabel", foreground=DIM)
        s.configure("Title.TLabel", font=("Segoe UI Semibold", 17))
        s.configure("Warn.TLabel", foreground=WARN)
        s.configure("TButton", background=PANEL, padding=(9, 7), relief="flat")
        s.map("TButton", background=[("active", "#2c2f37")], foreground=[("disabled", DIM)])
        s.configure("Accent.TButton", background=ACCENT, foreground="#1a0a0d")
        s.map("Accent.TButton", background=[("disabled", PANEL), ("active", "#ff7b8b")])
        s.configure("Lead.Horizontal.TProgressbar", background=ACCENT, troughcolor=PANEL,
                    thickness=6)
        s.map("TCombobox", fieldbackground=[("readonly", PANEL)], foreground=[("readonly", TEXT)])
        s.configure("TCombobox", arrowcolor=TEXT)
        s.map("TCheckbutton", background=[("active", BG)])
        self.root.option_add("*TCombobox*Listbox.background", PANEL)
        self.root.option_add("*TCombobox*Listbox.foreground", TEXT)

    def _build(self):
        f = self.main = ttk.Frame(self.root, padding=22)
        f.pack(fill="both", expand=True)

        def label(style, **pack):
            w = ttk.Label(f, style=style, wraplength=430, justify="left")
            w.pack(anchor="w", **pack)
            return w
        row = ttk.Frame(f)
        row.pack(fill="x")
        self.state = ttk.Label(row, style="Dim.TLabel")
        self.state.pack(side="left")
        self.left = ttk.Label(row)
        self.left.pack(side="right")
        self.title = label("Title.TLabel", pady=(10, 0))
        self.artist = label("Dim.TLabel")
        self.next = label("TLabel", pady=(16, 0))
        self.how = label("Dim.TLabel")
        self.bar = ttk.Progressbar(f, style="Lead.Horizontal.TProgressbar", maximum=1)
        self.bar.pack(fill="x", pady=(18, 4))
        self.lead = label("Dim.TLabel")
        row = ttk.Frame(f)
        row.pack(anchor="w", pady=(16, 0))
        self.play = ttk.Button(row, text="Pause", style="Accent.TButton", command=self.toggle)
        self.play.pack(side="left")
        self.skip = ttk.Button(row, text="Mix to next", command=self.go_next)
        self.skip.pack(side="left", padx=6)
        self.drop = ttk.Button(row, text="Drop to drop", command=self.drop_mix)
        self.drop.pack(side="left", padx=(0, 6))
        ttk.Button(row, text="Settings", command=self.settings).pack(side="left")
        row = ttk.Frame(f)
        row.pack(anchor="w", pady=(8, 0))
        self.edm = ttk.Button(row, command=self.edm_mode)
        self.edm.pack(side="left")
        ttk.Label(row, style="Dim.TLabel", text="Mixes drop to drop by itself").pack(
            side="left", padx=10)
        row = ttk.Frame(f)
        row.pack(anchor="w", pady=(8, 0))
        self.first = ttk.Button(row, text="Listen first", command=self.listen_first)
        self.first.pack(side="left")
        self.cancel = ttk.Button(row, text="Cancel", command=self.cancel_recording)
        self.about = ttk.Label(row, style="Dim.TLabel", wraplength=300, justify="left")
        self.about.pack(side="left", padx=10)
        self._show_edm()
        self.hardware = ttk.Label(f, style="Dim.TLabel", wraplength=430, justify="left")
        self.hardware.pack(side="bottom", anchor="w")
        self.note = label("Warn.TLabel", pady=(14, 0))
        self.help = ttk.Frame(f)  # shown only while the virtual cable is missing
        ttk.Button(self.help, text="Get VB-CABLE", style="Accent.TButton",
                   command=lambda: webbrowser.open(CABLE_URL)).pack(side="left")
        ttk.Button(self.help, text="Try again", command=self.start).pack(side="left", padx=8)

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
                                 edm=self.cfg.edm, whole=whole)
            self.media = self.media_factory(Follower(self.engine))
            self.io = self.io_factory(self.engine, ins[source], outs[speakers])
            self.media.start()
            self.io.start()
            log.info("listening to %s, playing to %s%s", source, speakers,
                     ", recording everything first" if whole else "")
        except Exception as e:
            log.exception("could not start audio")
            self.stop()  # otherwise the window would look as if it were running
            self.problem = f"Audio could not start: {e}"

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
        if self.engine.paused:
            over = self.engine.ended  # the queue has run out; only the stored audio is left
            self.engine.resume(keep_ended=True)
            if not over:
                self.media.play()
        else:
            self.engine.hold()

    def go_next(self):
        if self.io:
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
        self.edm.configure(text="EDM mode: on" if self.cfg.edm else "EDM mode: off",
                           style="Accent.TButton" if self.cfg.edm else "TButton")

    def close(self, why="by the listener"):
        log.info("Segue closed %s", why)
        self.stop()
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

    def _show(self):
        on = self.io is not None
        L = self.listener
        self.left["text"] = ""
        if L is not None and L.hardware and not self.loading:
            split = f", splits songs {L.stem_speed:.0f}x faster than they play" \
                if L.stem_model is not None and L.stem_speed >= 2 else ""
            self.hardware["text"] = f"AI runs on {L.hardware}{split}"
        if self.problem and not self.loading and not on:
            self.help.pack(anchor="w", pady=(4, 0))
        else:
            self.help.pack_forget()
        for b in (self.play, self.skip, self.drop):
            b.state(["!disabled" if on else "disabled"])
        if self.loading or not on:
            self.bar["value"] = 0
            self.next["text"] = self.how["text"] = self.lead["text"] = self.artist["text"] = ""
            self.state["text"] = "Starting" if self.loading else "Not running"
            self.title["text"] = "Getting ready" if self.loading else "Setup needed"
            self.artist["text"] = self.loading
            if self.problem == "cable":
                self.artist["text"] = (
                    "Segue needs a virtual audio cable so that your music reaches it and not your "
                    "speakers. Install VB-CABLE (free) and restart the PC. Then, in Windows "
                    "Settings, System, Sound, Volume mixer, set the output of your music app to "
                    "CABLE Input while a song is playing.")
            elif self.problem:
                self.artist["text"] = self.problem
            return
        s = self.engine.status()
        self._show_whole(s)
        if s.whole and s.state in ("recording", "planning"):
            return
        self.play["text"] = "Play" if s.state == "paused" else "Pause"
        self.state["text"] = {"waiting": "Waiting for music", "buffering": "Getting ahead",
                              "playing": "Now playing", "paused": "Paused"}[s.state]
        if s.state == "buffering":
            left = max(0, s.target - s.lead)
            self.title["text"] = f"Music starts in {left:.0f} s"
            self.artist["text"] = f"Listening ahead to {s.now.title}" if s.now else \
                "Listening ahead"
            if s.rest:
                self.title["text"] = "The music has stopped"
                self.artist["text"] = f"Waiting for it to go on. What is stored plays in {s.rest:.0f} s"
        elif s.now:
            self.left["text"] = countdown(s)
            self.title["text"] = s.now.title
            self.artist["text"] = s.now.artist
        else:
            self.title["text"] = "Press play in your music app" if s.state == "waiting" else "Playing"
            self.artist["text"] = ""
        self.next["text"] = f"Next: {s.next.title}" if s.next else ""
        self.how["text"] = "" if not s.next else (s.next.how or working(s))
        if self.engine.skip:
            self.how["text"] = "Moving on as soon as the next song can be mixed in"
        hunt = self.engine.hunt
        if hunt:
            self.how["text"] = hunt.text
        looking = hunt and hunt.auto and hunt.drop is None  # not asked for, and nothing found yet
        self.drop["text"] = "Cancel drop" if hunt and not looking else "Drop to drop"
        self.bar["value"] = min(1, s.lead / max(1, s.target))
        self.lead["text"] = f"{s.lead:.0f} s ahead of you"
        if s.whole:
            self.bar["value"] = 1 - min(1, s.lead / max(1, s.seconds))
            self.lead["text"] = f"Song {s.now.number if s.now else 1} of {s.songs}"
        if s.filling and s.lead < s.target:
            self.lead["text"] += f", catching up to {s.target:.0f} s while paused"
        self.note["text"] = self._warning(s)

    def _show_whole(self, s):
        """The mode that listens to everything first."""
        recording = s.whole and s.state in ("recording", "paused") and self.engine.state == "recording"
        for b in (self.skip, self.drop):
            b.state(["disabled" if s.whole and (recording or b is self.drop) else "!disabled"])
        planning = s.whole and self.engine.state == "planning"
        self.first["text"] = "Listen first" if not s.whole else \
            "Play the mix" if recording or planning else "End the mix"
        self.first["style"] = "Accent.TButton" if recording and s.seconds else "TButton"
        self.first.state(["disabled" if planning or recording and not s.seconds else "!disabled"])
        if recording and not self.cancel.winfo_manager():
            self.cancel.pack(side="left", padx=(6, 0), after=self.first)
        elif not recording:
            self.cancel.pack_forget()
        self.about["text"] = (
            "Records your playlist in silence, then mixes it knowing every song" if not s.whole else
            "Starts when the playlist ends" if recording else "Playing what was recorded")
        if s.whole and s.state in ("recording", "planning"):
            self.play["text"] = "Pause"
            self.state["text"] = "Planning the mix" if planning else "Listening first"
            self.title["text"] = "Start your playlist" if not s.seconds else \
                f"{s.songs} song{'' if s.songs == 1 else 's'}, " \
                f"{int(s.seconds // 60)}:{int(s.seconds % 60):02d} recorded"
            now = self.engine.tracks[-1] if self.engine.tracks else None
            self.artist["text"] = f"Hearing {now.title}" if now and not planning else ""
            self.next["text"] = self.how["text"] = self.lead["text"] = ""
            self.bar["value"] = 0
            self.note["text"] = self._warning(s)

    def _warning(self, s):
        m = self.media
        if m.error:
            return m.error
        if m.f.playing and not s.lead and self.io.level < 1e-4:
            return (f"{name_of(m.app) if m.app else 'Music'} is playing but no sound is reaching "
                    "Segue. In Windows Settings, System, Sound, Volume mixer, set its output to "
                    "CABLE Input.")
        if m.elsewhere and s.state == "waiting":
            return (f"{m.elsewhere} is playing, but not through Segue. To mix it, open Windows "
                    "Settings, System, Sound, Volume mixer and set its output to CABLE Input.")
        if self.engine.last_note and time.monotonic() - self.engine.noted < 20:
            return self.engine.last_note
        return " ".join(n + "." for n in self.listener.notes)

    def settings(self):
        w = tk.Toplevel(self.root, bg=BG)
        w.title("Segue settings")
        w.transient(self.root)
        f = ttk.Frame(w, padding=20)
        f.pack(fill="both", expand=True)
        try:
            ins, outs = devices.list_devices()
        except Exception:
            ins, outs = {}, {}
        source, speakers = devices.pick_devices(ins, outs, self.cfg.source, self.cfg.speakers,
                                                devices.default_output())
        values = {}

        def row(text, widget):
            ttk.Label(f, text=text).pack(anchor="w", pady=(8, 2))
            widget.pack(fill="x")
        for key, text, names, cur in (
                ("source", "Listen to", list(ins), source),
                ("speakers", "Play through", [n for n in outs if not devices.is_cable(n)],
                 speakers)):
            values[key] = tk.StringVar(value=cur)
            row(text, ttk.Combobox(f, textvariable=values[key], values=names, state="readonly",
                                   width=46))
        for key, text, lo, hi in (("lead", "Head start (seconds of silence at the start)", 45, 240),
                                  ("max_blend", "Transition length", 8, 40)):
            values[key] = tk.IntVar(value=getattr(self.cfg, key))
            row(text, tk.Scale(f, from_=lo, to=hi, orient="horizontal", variable=values[key],
                               bg=BG, fg=TEXT, troughcolor=PANEL, highlightthickness=0, bd=0,
                               activebackground=ACCENT, showvalue=key == "lead"))
        ends = ttk.Frame(f)
        ends.pack(fill="x")
        for i, (text, side) in enumerate((("Short", "w"), ("Medium", ""), ("Long", "e"))):
            ends.columnconfigure(i, weight=1, uniform="ends")
            ttk.Label(ends, text=text, style="Dim.TLabel").grid(row=0, column=i, sticky=side)
        values["stems"] = tk.BooleanVar(value=self.cfg.stems)
        ttk.Checkbutton(f, text="Split songs into parts (applies after a restart)",
                        variable=values["stems"]).pack(anchor="w", pady=(12, 0))
        ttk.Label(f, text="Effects Segue may use").pack(anchor="w", pady=(12, 2))
        grid = ttk.Frame(f)
        grid.pack(fill="x")
        effects = {k: tk.BooleanVar(value=k not in self.cfg.off) for k in EFFECTS}
        for i, (k, name) in enumerate(EFFECTS.items()):
            ttk.Checkbutton(grid, text=name, variable=effects[k]).grid(
                row=i // 4, column=i % 4, sticky="w", padx=(0, 12), pady=1)  # four across: it has to fit a laptop

        def save():
            for k, v in values.items():
                setattr(self.cfg, k, v.get())
            self.cfg.off = [k for k, v in effects.items() if not v.get()]
            self.cfg.save()
            w.destroy()
            if self.io and self.engine.whole:  # a restart would throw the recording away
                self.engine.max_blend = self.cfg.max_blend
                self.engine.effects = tuple(k for k in EFFECTS if k not in self.cfg.off)
            elif self.listener and not self.loading:
                self.start()
        buttons = ttk.Frame(f)
        buttons.pack(fill="x", pady=(6, 0))
        ttk.Button(buttons, text="Save", style="Accent.TButton", command=save).pack(side="left")
        if hasattr(os, "startfile"):
            ttk.Button(buttons, text="Windows volume mixer",
                       command=lambda: os.startfile("ms-settings:apps-volume")
                       ).pack(side="left", padx=8)
        ttk.Label(f, text="Saving starts the head start again.", style="Dim.TLabel"
                  ).pack(anchor="w", pady=(10, 0))
        self._updates(f)
        return w

    def _updates(self, f):
        """The part of Settings that gets new versions from GitHub."""
        u = self.updater
        ttk.Label(f, text="Updates").pack(anchor="w", pady=(14, 2))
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
        page = ttk.Button(row, text="Download page", command=lambda: webbrowser.open(update.PAGE))

        def show():
            can = u.state != "available" or update.installed()
            text["text"] = u.text or f"This is Segue {__version__}."
            if u.state == "available":
                text["text"] += " Segue closes, updates and opens again. Your settings are kept." \
                    if can else " This copy runs from the source, so it cannot update itself."
            button["text"] = {"available": "Update now", "failed": "Try again"}.get(
                u.state, "Check for updates")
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
