"""Seen live: the player of a browser went away, the browser made one more sound, and in the end the window said
"-3 s ahead of you". The listener must never get behind the end of the capture."""
import numpy as np
import pytest

from sim import song
from segue import SR
from segue.analysis import Listener
from segue.engine import Engine
from segue.media import PLAYING, Follower

BLOCK = SR // 10
A, NOISE = song(120, 60)[0], song(100, 30, seed=4)[0]


@pytest.mark.parametrize("seconds", [0.3, 0.5, 2, 6])
@pytest.mark.parametrize("left", [25, 45])
def test_a_last_sound(left, seconds):
    """`left` seconds of the head start remain when the sound comes, which is followed by ear."""
    e = Engine(Listener(use_ai=False), lead=60)
    f = Follower(e)
    gone = len(A) / SR
    at = gone + 60 - left
    x = np.zeros((int((at + seconds + left + 30) * SR), 2), np.float32)
    x[:len(A)] = A
    x[int(at * SR):int(at * SR) + int(seconds * SR)] = NOISE[:int(seconds * SR)]
    heard = False
    for i in range(len(x) // BLOCK):
        t, y = i / 10, x[i * BLOCK:(i + 1) * BLOCK]
        e.feed(y)
        loud = bool(np.abs(y).max() > 1e-5)
        if i % 2 == 0 and t < gone:
            f.update(1000 + t, "A", "X", "", PLAYING, t, 300.0)
        elif i % 2 == 0 and (heard or t >= at and loud):
            if not heard:
                f.switch()
            heard = True
            f.by_ear(1000 + t, "msedge", loud)
        elif i % 2 == 0:
            f.gone()
        e.read(BLOCK)
        e.tick()
        assert e.lead >= 0, (t, e.lead / SR)
    assert heard and e.status().state == "waiting" and e.lead == 0
