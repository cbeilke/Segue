"""Rolling store of captured audio, addressed by absolute sample index."""
import numpy as np

from . import SR


class Timeline:
    def __init__(self, seconds=300):
        self.cap = int(seconds * SR)
        self.buf = np.zeros((self.cap, 2), np.float32)
        self.head = 0  # absolute index one past the newest sample

    @property
    def tail(self):
        """Oldest index that is still stored."""
        return max(0, self.head - self.cap)

    def append(self, x):
        n = len(x)
        i = self.head % self.cap
        first = min(n, self.cap - i)
        self.buf[i:i + first] = x[:first]
        self.buf[:n - first] = x[first:]
        self.head += n

    def get(self, a, b):
        """Copy of [a, b). Anything outside what is stored reads as silence."""
        a, b = int(a), int(b)
        out = np.zeros((max(0, b - a), 2), np.float32)
        lo, hi = max(a, self.tail), min(b, self.head)
        if hi > lo:
            i, n = lo % self.cap, hi - lo
            first = min(n, self.cap - i)
            out[lo - a:lo - a + first] = self.buf[i:i + first]
            out[lo - a + first:hi - a] = self.buf[:n - first]
        return out

    def forget(self, before):
        """Old audio is overwritten by itself. A Record has to be told."""

    def drop_trailing_silence(self, max_seconds, floor, threshold=1e-4):
        """Rewind the head over silence, never past `floor`. Returns samples dropped."""
        lo = max(self.tail, self.head - int(max_seconds * SR), int(floor))
        x = np.abs(self.get(lo, self.head)).max(1)
        loud = np.flatnonzero(x > threshold)
        new = lo + (loud[-1] + 1 if len(loud) else 0)
        dropped = self.head - new
        self.head = int(new)
        return int(dropped)
