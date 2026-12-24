"""Real-time run of the whole app on Linux, with PulseAudio null sinks standing in for VB-CABLE and
the speakers and a scripted player standing in for Apple Music. Not collected by pytest.

    xvfb-run python tests/live_linux.py OUTDIR [--ai]
"""
import pathlib
import subprocess
import sys
import threading
import time

sys.path[:0] = [str(pathlib.Path(__file__).parent), str(pathlib.Path(__file__).parents[1])]
import logging
import numpy as np
from sim import attacks, song
from segue import SR, devices, ui
from segue.analysis import Listener
from segue.media import PAUSED, PLAYING

out = pathlib.Path(sys.argv[1])
logging.basicConfig(level=20, format="%(asctime)s %(message)s")
songs = [song(120, 32, chan=0), song(124, 33, chan=1, seed=5)]
gap = np.zeros((SR, 2), np.float32)
audio = np.concatenate([songs[0][0], gap, songs[1][0]])
change = (len(songs[0][0]) + SR) / SR
T0 = [None]


class Player(threading.Thread):
    app = error = ""

    def __init__(self, follower):
        super().__init__(daemon=True)
        self.f = follower

    def run(self):
        p = subprocess.Popen(["pacat", "--device=cable", "--format=float32le", f"--rate={SR}",
                              "--channels=2", "--latency-msec=60"], stdin=subprocess.PIPE)
        threading.Thread(target=lambda: (p.stdin.write(audio.tobytes()), p.stdin.close()),
                         daemon=True).start()
        T0[0] = t0 = time.monotonic()
        while True:
            t = time.monotonic() - t0
            second = t > change + 0.3
            done = t > len(audio) / SR + 0.5
            self.f.update(time.monotonic(), "Second Song" if second else "First Song",
                          "Test Artist \u2014 Album " + "AB"[second], "", PAUSED if done else PLAYING,
                          t - change * second, change if not second else 60)
            time.sleep(0.2)

    def play(self): pass
    def pause(self): pass
    def next(self): pass
    def stop(self): pass


devices.list_devices = lambda: ({"CABLE Output (VB-Audio Virtual Cable)": "pulse"}, {"Speakers": "pulse"})
devices.default_output = lambda: "Speakers"
ui.Settings.load = classmethod(lambda c: c(lead=60))
rec = subprocess.Popen(["parec", "--device=speakers.monitor", "--format=float32le", f"--rate={SR}",
                        "--channels=2"], stdout=open(out / "heard.raw", "wb"))
app = ui.App(media_factory=Player, listener=None if "--ai" in sys.argv else Listener(use_ai=False))


def shot(name):
    from PIL import ImageGrab
    app.root.update()
    r = app.root
    x, y = r.winfo_rootx(), r.winfo_rooty()
    ImageGrab.grab((x, y, x + r.winfo_width(), y + r.winfo_height()), xdisplay="").save(out / name)


for at, name in ((12, "1.png"), (70, "2.png"), (126, "3.png")):
    app.root.after(at * 1000, shot, name)
app.root.after(20000, lambda: (setattr(app, "w", app.settings()), app.root.after(700, lambda: shot("4.png")),
                               app.root.after(1500, lambda: app.w.destroy())))
app.root.after(134000, lambda: (print("stems", app.listener.stem_speed, "dropouts", app.io.dropouts, "tracks", [(t.title, t.how) for t in app.engine.tracks]), app.close()))
app.root.mainloop()
rec.terminate()
y = np.fromfile(out / "heard.raw", np.float32)
y = y[:len(y) // 2 * 2].reshape(-1, 2)
first = np.flatnonzero(np.abs(y).max(1) > 1e-3)[0]
y = y[first:]
print("silence before music: %.1f s" % ((first / SR)))
lv = np.abs(y).max(1)[:len(y) // 480 * 480].reshape(-1, 480).max(1)
runs = np.diff(np.flatnonzero(np.diff(np.concatenate([[0], lv < 1e-4, [0]]))))[::2] * 10
print("silent stretches after start (ms):", runs[runs > 20])
both = np.minimum(*[np.convolve(np.abs(y[::48, c]), np.ones(500) / 500, "same") for c in (0, 1)])
on = np.flatnonzero(both > 0.012) * 48
print("both songs audible for %.1f s, from %.1f s" % ((on[-1] - on[0]) / SR, on[0] / SR))
step = 60 / 120 * SR / 2
from segue.analysis import dsp_beats
mid = y[on[0]:on[-1]]
g = dsp_beats(np.repeat(y[max(0, on[0] - 10 * SR):on[-1], :1], 2, 1))
off = max(0, on[0] - 10 * SR)
near = [off + t * SR for t in g.times if on[0] < off + t * SR < on[-1]]
d = attacks(y[:, 1], near) - attacks(y[:, 0], near)
print("beat offset between songs, ms:", d.round(0))
