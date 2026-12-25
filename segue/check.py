"""`python -m segue check`: tests each part of the setup and says what to fix."""
import sys
import time

import numpy as np

from . import SR, __version__, devices
from .settings import HOME


def main():
    problems = []

    def report(ok, text, fix=""):
        print(("  OK    " if ok else "  FIX   ") + text)
        if not ok:
            problems.append(fix or text)
            if fix:
                print("        " + fix)

    print(f"\nSegue {__version__}")
    print("\nSound devices")
    ins, outs = devices.list_devices()
    source, speakers = devices.pick_devices(ins, outs, default_out=devices.default_output())
    report(bool(source), f"virtual cable: {source or 'not found'}",
           f"Install VB-CABLE from https://vb-audio.com/Cable/ and restart.")
    report(bool(speakers), f"speakers: {speakers or 'not found'}")

    print("\nMusic app (start a song now if none is playing)")
    from .media import Follower, MediaSession

    class Log:
        titles = []

        def track(self, title, artist="", album="", skipped=False, finished=False):
            self.titles.append(f"{title} by {artist}")

        def quiet_for(self):
            return 0
        asked_at = None

        def pause(self):
            pass
        resume = finish = pause
    m = MediaSession(Follower(Log()))
    m.start()
    for _ in range(100):
        time.sleep(0.1)
        if Log.titles:
            break
    report(bool(m.app), f"music app: {m.app or 'not found'}",
           "Play a song and set the app's output to CABLE Input. Players Windows can see: "
           f"{m.others or 'none'}")
    if Log.titles:
        report(True, f"song: {Log.titles[-1]}")
        t = m.f.left_at
        print(f"        time remaining is {'reported' if t else 'not reported'} by the player")

    if source:
        print("\nCapture (5 seconds)")
        import sounddevice as sd
        dev = ins[source]
        try:
            api = sd.query_hostapis(sd.query_devices(dev)["hostapi"])["name"]
            extra = sd.WasapiSettings(auto_convert=True) if "WASAPI" in api else None
            ch = min(2, sd.query_devices(dev)["max_input_channels"])
            x = sd.rec(5 * SR, SR, ch, "float32", device=dev, blocking=True, extra_settings=extra)
            peak = float(np.abs(x).max())
            report(peak > 1e-3, f"level: {20 * np.log10(peak + 1e-9):.0f} dB peak",
                   "No sound on the cable. Settings > System > Sound > Volume mixer: set the "
                   "output of your music app to CABLE Input. Also allow desktop apps to use the microphone "
                   "in Settings > Privacy & security, because Windows treats the cable as one.")
        except Exception as e:
            report(False, f"recording failed: {e}", "Allow desktop apps to use the microphone in "
                   "Settings > Privacy & security > Microphone.")

    print("\nAI models (the first run downloads them)")
    from .analysis import Listener
    listener = Listener().load().load_stems()
    report(listener.beat_model is not None, f"beat model on {listener.device}")
    report(listener.stem_model is not None,
           f"stem model, {listener.stem_speed:.1f}x real time" if listener.stem_model else
           "stem model")
    print(f"\nLog: {HOME / 'segue.log'}")
    print("\nReady." if not problems else f"\n{len(problems)} thing(s) to fix, listed above.")
    if sys.stdin and sys.stdin.isatty():
        input("\nPress Enter to close.")
