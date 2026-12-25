"""Sound devices: record what the music app sends to the virtual cable, play the mix."""
import logging
import queue
import threading
import time

import numpy as np

from . import SR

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


class AudioIO:
    """Connects the engine to real devices. The device callbacks only touch queues, so slow
    analysis can never cause a dropout."""

    def __init__(self, engine, in_index, out_index, cushion=0.4):
        self.e = engine
        self.captured = queue.SimpleQueue()
        self.ready = queue.Queue(maxsize=max(2, int(cushion * SR / BLOCK)))
        self.level = 0.0
        self.dropouts = 0
        self.running = True
        self.gain = 0.0
        sd = _sd()

        def extra(index):
            api = sd.query_hostapis(sd.query_devices(index)["hostapi"])["name"]
            return sd.WasapiSettings(auto_convert=True) if "WASAPI" in api else None
        ch = min(2, sd.query_devices(in_index)["max_input_channels"])
        self.streams = [
            sd.InputStream(SR, BLOCK, in_index, ch, "float32", "high", extra(in_index),
                           self._on_input),
            sd.OutputStream(SR, BLOCK, out_index, 2, "float32", "high", extra(out_index),
                            self._on_output)]
        self.threads = [threading.Thread(target=f, daemon=True, name=n) for f, n in
                        ((self._feed, "feed"), (self._fill, "fill"), (self._think, "think"))]

    def start(self):
        for t in self.threads:
            t.start()
        for s in self.streams:
            s.start()

    def stop(self):
        self.running = False
        for s in self.streams:
            try:
                s.stop()
                s.close()
            except Exception as e:
                log.debug("closing stream: %s", e)

    def _on_input(self, data, frames, when, status):
        self.captured.put(data.copy())

    def _on_output(self, out, frames, when, status):
        target = 0.0 if self.e.paused else 1.0
        if self.e.paused and self.gain == 0.0:
            out[:] = 0
            return
        try:
            x = self.ready.get_nowait()
        except queue.Empty:
            self.dropouts += 1
            out[:] = 0
            return
        out[:] = x * np.linspace(self.gain, target, frames, dtype=np.float32)[:, None]
        self.gain = target

    def _feed(self):
        while self.running:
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
