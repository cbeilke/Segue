"""Album covers, as the music app gives them to Windows. Decoded by GDI+, which every Windows has, so that no
package is needed for it. They are kept in memory only."""
import ctypes
import logging
import threading
from ctypes import POINTER, byref, c_float, c_int, c_uint, c_void_p

import numpy as np

log = logging.getLogger("segue")
SIZE = 192          # pixels along each side of a decoded cover
ARGB, READ, PIXELS, SMOOTH = 0x26200A, 1, 2, 7  # 32 bits with alpha; lock for reading; unit; bicubic


class _Data(ctypes.Structure):
    _fields_ = [("width", c_uint), ("height", c_uint), ("stride", c_int), ("format", c_int),
                ("scan", c_void_p), ("reserved", c_void_p)]


class _Start(ctypes.Structure):
    _fields_ = [("version", c_uint), ("callback", c_void_p), ("thread", c_int), ("codecs", c_int)]


_ready, _lock = None, threading.Lock()


def _gdi():
    global _ready
    with _lock:
        if _ready is None:
            g = ctypes.WinDLL("gdiplus")
            token = c_void_p()
            if g.GdiplusStartup(byref(token), byref(_Start(1, None, 0, 0)), None):
                raise OSError("GDI+ did not start")
            _ready = g
    return _ready


def decode(data, size=SIZE):
    """The middle square of a picture file as an array (size, size, 3) of bytes, or None."""
    try:
        return _decode(data, size)
    except (OSError, AttributeError, ValueError) as e:
        log.debug("cover: %s", e)
        return None


def _decode(data, size):
    g = _gdi()

    def ask(name, *args):
        status = getattr(g, name)(*args)
        if status:
            raise ValueError(f"{name}: {status}")
    make = ctypes.WinDLL("shlwapi").SHCreateMemStream
    make.restype, make.argtypes = c_void_p, [ctypes.c_char_p, c_uint]
    stream = make(data, len(data))
    if not stream:
        raise ValueError("no stream")
    source, small, canvas = c_void_p(), c_void_p(), c_void_p()
    try:
        ask("GdipCreateBitmapFromStream", c_void_p(stream), byref(source))
        w, h = c_uint(), c_uint()
        ask("GdipGetImageWidth", source, byref(w))
        ask("GdipGetImageHeight", source, byref(h))
        side = min(w.value, h.value)
        if not side:
            raise ValueError("empty picture")
        ask("GdipCreateBitmapFromScan0", size, size, 0, ARGB, None, byref(small))
        ask("GdipGetImageGraphicsContext", small, byref(canvas))
        ask("GdipSetInterpolationMode", canvas, SMOOTH)
        ask("GdipSetPixelOffsetMode", canvas, 2)
        f = c_float
        ask("GdipDrawImageRectRect", canvas, source, f(0), f(0), f(size), f(size), f((w.value - side) / 2),
            f((h.value - side) / 2), f(side), f(side), PIXELS, None, None, None)
        locked = _Data()
        ask("GdipBitmapLockBits", small, byref((c_int * 4)(0, 0, size, size)), READ, ARGB, byref(locked))
        try:
            raw = ctypes.string_at(locked.scan, locked.stride * size)
        finally:
            g.GdipBitmapUnlockBits(small, byref(locked))
        x = np.frombuffer(raw, np.uint8).reshape(size, locked.stride)[:, :size * 4].reshape(size, size, 4)
        return x[:, :, 2::-1].copy()
    finally:
        if canvas:
            g.GdipDeleteGraphics(canvas)
        for image in (small, source):
            if image:
                g.GdipDisposeImage(image)
        table = ctypes.cast(c_void_p(stream), POINTER(POINTER(c_void_p)))[0]
        ctypes.WINFUNCTYPE(c_uint, c_void_p)(table[2])(c_void_p(stream))
