"""Collect the ends and openings of real songs, to measure and tune the mixing on.

    python tools/listen.py [--hours 4] [--opening 30] [--play]

Records from the virtual cable, next to Segue if that is open, and follows the player's song
changes. For every song that is heard in full it keeps the last 50 s and the first 30 s, in shared
memory only: nothing captured is written to disk, and it is gone when this program ends. While it
runs, tools/measure.py can read the songs. index.json in the output folder lists them.

--play presses play once, at the start. After that the player is left alone.
"""
import argparse
import json
import pathlib
import queue
import sys
import time
from multiprocessing.shared_memory import SharedMemory

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

from segue import SR
from segue.analysis import find_boundary
from segue.timeline import Timeline

END, OPENING = 50 * SR, 30 * SR
SHORTEST = 75 * SR  # a song heard for less than this was skipped, or is an interlude


class Recorder:
    """Cuts a stream of audio into songs. Takes the place of the Engine for a media Follower."""
    asked_at = None

    def __init__(self, keep, opening=OPENING):
        self.opening = opening
        self.keep = keep          # called with (song, "end" or "opening", audio)
        self.tl = Timeline(150)
        self.songs = []           # dicts; the last one is playing
        self.breaks = []          # samples at which the music was paused

    def feed(self, x):
        self.tl.append(x)
        self._cut()

    # -- called by the Follower --
    def track(self, title, artist="", album="", skipped=False, finished=False):
        self.songs.append(dict(title=title, artist=artist, album=album, hint=self.tl.head,
                               start=None, after_skip=skipped, opening=False, end=False))

    def pause(self):
        self.breaks.append(self.tl.head)
    resume = finish = pause

    def quiet_for(self):
        return 0

    def ends_in(self, seconds):
        pass

    def _whole(self, a, b):
        return a >= self.tl.tail and not any(a - SR < k < b + SR for k in self.breaks)

    def _cut(self):
        if not self.songs:
            return
        s = self.songs[-1]
        if s["start"] is None and self.tl.head >= s["hint"] + int(2.5 * SR):
            if len(self.songs) == 1:
                s["start"], s["opening"] = s["hint"], None  # joined somewhere in the middle
                return
            a_end, s["start"] = find_boundary(self.tl, s["hint"])
            prev = self.songs[-2]
            if prev["start"] is not None and not s["after_skip"] and \
                    a_end - prev["start"] >= SHORTEST and self._whole(a_end - END, a_end):
                prev["end"] = True
                self.keep(prev, "end", self.tl.get(a_end - END, a_end))
        if s["start"] is not None and s["opening"] is False and \
                self.tl.head >= s["start"] + self.opening:
            s["opening"] = None
            if self._whole(s["start"], s["start"] + self.opening):
                s["opening"] = True
                self.keep(s, "opening", self.tl.get(s["start"], s["start"] + self.opening))


class Store:
    """Audio in shared memory, everything else in index.json."""

    def __init__(self, folder):
        self.folder, self.blocks, self.index = folder, [], {}
        folder.mkdir(parents=True, exist_ok=True)

    def keep(self, song, part, audio):
        key = f"{song['title']}\n{song['artist']}"
        entry = self.index.setdefault(key, dict(title=song["title"], artist=song["artist"],
                                                album=song["album"]))
        if part in entry:
            return
        x = np.round(np.clip(audio, -1, 1) * 32767).astype(np.int16)
        m = SharedMemory(create=True, size=x.nbytes)
        np.ndarray(x.shape, np.int16, m.buf)[:] = x
        self.blocks.append(m)
        entry[part] = dict(block=m.name, samples=len(x))
        self.save()
        print(f"{time.strftime('%H:%M:%S')} kept the {part} of song {list(self.index).index(key)}",
              flush=True)

    def save(self):
        t = self.folder / "index.part"
        t.write_text(json.dumps(list(self.index.values()), indent=1), "utf-8")
        t.replace(self.folder / "index.json")


def load(folder):
    """The songs so far, as floats: [{title, ..., "end": array, "opening": array}]."""
    out = []
    for e in json.loads((pathlib.Path(folder) / "index.json").read_text("utf-8")):
        s = {k: e[k] for k in ("title", "artist", "album")}
        for part in ("end", "opening"):
            if part in e:
                m = SharedMemory(name=e[part]["block"])
                x = np.ndarray((e[part]["samples"], 2), np.int16, m.buf)
                s[part] = x.astype(np.float32) / 32767
                del x
                m.close()
        out.append(s)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--hours", type=float, default=4)
    ap.add_argument("--play", action="store_true")
    ap.add_argument("--opening", type=int, default=30, help="seconds to keep of each song's start")
    ap.add_argument("--out", default=str(ROOT / "build" / "listen"))
    o = ap.parse_args()
    import ctypes
    import sounddevice as sd
    from segue import devices
    from segue.media import Follower, MediaSession
    # keep the PC (not the screen) awake for as long as this runs
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    ins, _ = devices.list_devices()
    source = next(n for n in ins if devices.is_cable(n))
    store = Store(pathlib.Path(o.out))
    store.save()
    rec, heard, lost = Recorder(store.keep, o.opening * SR), queue.SimpleQueue(), [0]

    def on_input(data, frames, when, status):
        lost[0] += bool(status)
        heard.put(data.copy())
    stop, media = store.folder / "stop", MediaSession(Follower(rec))
    stop.unlink(missing_ok=True)
    media.start()
    with sd.InputStream(SR, SR // 20, ins[source], 2, "float32", "high",
                        sd.WasapiSettings(auto_convert=True), on_input):
        print(f"{time.strftime('%H:%M:%S')} listening", flush=True)
        if o.play:
            time.sleep(1.5)
            media.play()
        end, told, loud = time.time() + o.hours * 3600, 0, time.time()
        while time.time() < end and not stop.exists():
            try:
                x = heard.get(timeout=1)
            except queue.Empty:
                continue
            rec.feed(x)
            if np.abs(x).max() > 1e-3:
                loud = time.time()
            if time.time() - told > 300:
                told = time.time()
                print(f"{time.strftime('%H:%M:%S')} {len(rec.songs)} songs heard, input problems: "
                      f"{lost[0]}, silent for {time.time() - loud:.0f} s", flush=True)
    media.stop()
    print("finished; the audio is gone from memory", flush=True)


if __name__ == "__main__":
    main()
