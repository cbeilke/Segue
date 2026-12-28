"""Sound devices: record what the music app sends to the virtual cable, play the mix."""
import logging
import queue
import threading
import time

import numpy as np

from . import SR
from .whole import memory_left

log = logging.getLogger("segue")
BLOCK = SR // 50


def _sd():
    import sounddevice
    return sounddevice


def list_devices():
    """({name: index} of inputs, {name: index} of outputs), WASAPI only when it exists."""
    sd = _sd()
    apis = sd.query_hostapis()
    wasapi = [i for i, a in enumerate(apis) if "WASAPI" in a["name"]]
    ins, outs = {}, {}
    for i, d in enumerate(sd.query_devices()):
        if wasapi and d["hostapi"] not in wasapi:
            continue
        if d["max_input_channels"]:
            ins[d["name"]] = i
        if d["max_output_channels"]:
            outs[d["name"]] = i
    return ins, outs


def is_cable(name):
    n = name.lower()
    return "cable" in n and ("vb-audio" in n or "virtual" in n) or n.startswith("cable ")


def pick_devices(ins, outs, want_in="", want_out="", default_out=""):
    """Names of the devices to use; "" where nothing suitable exists."""
    source = want_in if want_in in ins else next((n for n in ins if is_cable(n)), "")
    if want_out in outs and not is_cable(want_out):
        return source, want_out
    # never play into the cable: the mix would feed back into itself
    if default_out in outs and not is_cable(default_out):
        return source, default_out
    return source, next((n for n in outs if not is_cable(n)), "")


def default_output():
    sd = _sd()
    try:
        for a in sd.query_hostapis():
            if "WASAPI" in a["name"] and a["default_output_device"] >= 0:
                return sd.query_devices(a["default_output_device"])["name"]
        return sd.query_devices(kind="output")["name"]
    except Exception:
        return ""


class Watch:
    """Writes to the log what goes wrong with the sound, and every hour how things are. The callbacks of
    the devices only count, because they must never wait for a file."""
    QUIET = 1.0     # seconds without another dropout after which those so far are reported
    LONGEST = 60.0  # and how long that is put off at most
    STUCK = 3.0     # seconds without a call from a device that are worth a line

    def __init__(self, now):
        self.began, self.hours = now, 0
        self.missing = self.lost = 0             # blocks not ready for the speakers, or lost on the way in
        self.told = {"missing": 0, "lost": 0}
        self.seen = dict(self.told)              # as of the last look
        self.first, self.last = {}, {}           # when the ones not reported yet began and ended
        self.calls = {"cable": None, "speakers": None}  # when each device last called
        self.stuck = {}

    def check(self, now, lead=0.0, end=False):
        """lead: seconds of music that are ready. end: report what is left, because the sound is stopped."""
        for kind, text in (("missing", "the sound dropped out for %.2f s, with %.0f s of music ready"),
                           ("lost", "%.2f s or more of the music was lost on its way in, %.0f s are ready")):
            count = getattr(self, kind)
            if count > self.seen[kind]:
                self.first.setdefault(kind, now)
                self.last[kind], self.seen[kind] = now, count
            if kind in self.first and (end or now - self.last[kind] >= self.QUIET or
                                       now - self.first[kind] >= self.LONGEST):
                log.warning(text, (count - self.told[kind]) * BLOCK / SR, lead)
                self.told[kind] = count
                del self.first[kind]
        for name, at in self.calls.items():
            if at is None or end:
                continue
            if name in self.stuck:
                if at > self.stuck[name]:
                    log.warning("the %s work again after %.0f s" if name == "speakers" else
                                "the %s works again after %.0f s", name, at - self.stuck.pop(name))
            elif now - at > self.STUCK:
                self.stuck[name] = at
                log.warning("nothing from the %s for %.0f s", name, now - at)
        if end or now - self.began >= (self.hours + 1) * 3600:
            self.hours = int((now - self.began) // 3600)
            free = memory_left()
            log.info("%s %.1f h of sound: dropouts %.2f s, lost on the way in %.2f s, %.0f s of music ready%s",
                     "stopped after" if end else "so far", (now - self.began) / 3600, self.missing * BLOCK / SR,
                     self.lost * BLOCK / SR, lead, "" if free is None else f", {free / 1e9:.1f} GB of memory free")


class AudioIO:
    """Connects the engine to real devices. The device callbacks only touch queues, so slow
    analysis can never cause a dropout."""

    def __init__(self, engine, in_index, out_index, cushion=0.4):
        self.e = engine
        self.captured = queue.SimpleQueue()
        self.ready = queue.Queue(maxsize=max(2, int(cushion * SR / BLOCK)))
        self.level = 0.0
        self.watch = Watch(time.monotonic())
        self.begun = False       # something has been played
        self.running = True
        self.gain = 0.0
        self.streams = [self._open(0, in_index), self._open(1, out_index)]
        self.threads = [threading.Thread(target=f, daemon=True, name=n) for f, n in
                        ((self._feed, "feed"), (self._fill, "fill"), (self._think, "think"))]

    def _open(self, which, index):
        """A stream from the device that is listened to (0), or to the speakers (1)."""
        sd = _sd()
        about = sd.query_devices(index)
        extra = sd.WasapiSettings(auto_convert=True) \
            if "WASAPI" in sd.query_hostapis(about["hostapi"])["name"] else None
        if which == 0:
            return sd.InputStream(SR, BLOCK, index, min(2, about["max_input_channels"]), "float32", "high", extra,
                                  self._on_input)
        return sd.OutputStream(SR, BLOCK, index, 2, "float32", "high", extra, self._on_output)

    def move(self, which, index):
        """Go on with another device to listen to (0) or to play through (1). The engine notices nothing of it, so
        the music that is stored stays. If the new one does not work, the old one goes on, and the error is raised."""
        new, old = self._open(which, index), self.streams[which]
        old.stop()                # never both at once: they would share the blocks between them
        if which == 1:
            self.gain = 0.0       # fades in, or it would click
        try:
            new.start()
        except Exception:
            new.close()
            old.start()
            raise
        self.streams[which] = new
        old.close()

    def start(self):
        for t in self.threads:
            t.start()
        for s in self.streams:
            s.start()

    def stop(self):
        self.running = False
        self.watch.check(time.monotonic(), self.e.lead / SR, end=True)
        for s in self.streams:
            try:
                s.stop()
                s.close()
            except Exception as e:
                log.debug("closing stream: %s", e)

    @property
    def behind(self):
        """Seconds from what the engine has just handed out to what is heard, for the window."""
        return self.ready.qsize() * BLOCK / SR + float(self.streams[1].latency)

    @property
    def dropouts(self):
        return self.watch.missing

    def _on_input(self, data, frames, when, status):
        self.captured.put(data.copy())
        self.watch.calls["cable"] = time.monotonic()
        if status and status.input_overflow:
            self.watch.lost += 1

    def _on_output(self, out, frames, when, status):
        self.watch.calls["speakers"] = time.monotonic()
        target = 0.0 if self.e.paused else 1.0
        if self.e.paused and self.gain == 0.0:
            out[:] = 0
            return
        try:
            x = self.ready.get_nowait()
        except queue.Empty:
            self.watch.missing += self.begun
            out[:] = 0
            return
        self.begun = True
        out[:] = x * np.linspace(self.gain, target, frames, dtype=np.float32)[:, None]
        self.gain = target

    def _feed(self):
        looked = 0.0
        while self.running:
            if time.monotonic() - looked > 0.5:
                looked = time.monotonic()
                self.watch.check(looked, self.e.lead / SR)
            try:
                x = self.captured.get(timeout=0.2)
            except queue.Empty:
                continue
            if x.shape[1] == 1:
                x = np.repeat(x, 2, 1)
            self.level = max(float(np.abs(x).max()), self.level * 0.9)
            self.e.feed(x)

    def _fill(self):
        while self.running:
            if self.e.paused:
                time.sleep(0.02)
                continue
            x = self.e.read(BLOCK)
            while self.running:
                try:
                    self.ready.put(x, timeout=0.2)
                    break
                except queue.Full:
                    pass

    def _think(self):
        while self.running:
            try:
                self.e.tick()
            except Exception:
                log.exception("transition planning failed")
            time.sleep(0.1)
