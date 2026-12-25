"""Which apps are sending sound into the virtual cable, asked from Windows. Sound does not say where
it comes from, and Windows lists every player that is open, also those that use the speakers."""
import ctypes
import logging
import os
from ctypes import POINTER, byref, c_float, c_int, c_ubyte, c_uint, c_ulong, c_void_p, c_wchar_p

from .devices import is_cable

log = logging.getLogger("segue")
RENDER, ACTIVE, ALL = 0, 1, 23     # eRender, AudioSessionStateActive, CLSCTX_ALL
AUDIBLE = 1e-5


def _guid(text):
    g = (c_ubyte * 16)()
    ctypes.oledll.ole32.CLSIDFromString(c_wchar_p("{" + text + "}"), byref(g))
    return g


class _Com:
    """A COM object, released at the end of its `with` block. Methods are called by their place in
    the interface, which never changes once an interface has been published."""

    def __init__(self, pointer):
        self.p = pointer

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.p:
            self(2, ctypes.c_ulong)

    def __call__(self, place, result=ctypes.HRESULT, *args):
        table = ctypes.cast(self.p, POINTER(POINTER(c_void_p)))[0]
        kinds = [k for k, _ in args]
        return ctypes.WINFUNCTYPE(result, c_void_p, *kinds)(table[place])(
            self.p, *[v for _, v in args])

    def get(self, place, *args):
        """Call a method whose last argument receives another object."""
        out = c_void_p()
        self(place, ctypes.HRESULT, *args, (c_void_p, byref(out)))
        return _Com(out)

    def number(self, place, kind=c_uint):
        out = kind()
        self(place, ctypes.HRESULT, (c_void_p, byref(out)))
        return out.value

    def cast(self, guid):
        return self.get(0, (c_void_p, byref(_guid(guid))))


class _Key(ctypes.Structure):
    _fields_ = [("id", c_ubyte * 16), ("pid", c_ulong)]


class _Value(ctypes.Structure):
    _fields_ = [("kind", ctypes.c_ushort), ("pad", ctypes.c_ushort * 3), ("text", c_wchar_p),
                ("more", c_void_p)]


def _name(device):
    """The name of a sound device as Windows shows it."""
    key = _Key(_guid("A45C254E-DF1C-4EFD-8020-67D146A850E0"), 14)
    with device.get(4, (c_ulong, 0)) as store:
        value = _Value()
        store(5, ctypes.HRESULT, (c_void_p, byref(key)), (c_void_p, byref(value)))
        name = value.text or ""
        ctypes.oledll.ole32.PropVariantClear(byref(value))
        return name


def _program(pid):
    """The file name of a running program in lower case, without its folder and ending."""
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.OpenProcess.restype = c_void_p
    handle = k.OpenProcess(0x1000, False, c_ulong(pid))
    if not handle:
        return ""
    try:
        text, size = ctypes.create_unicode_buffer(1024), c_ulong(1024)
        if not k.QueryFullProcessImageNameW(c_void_p(handle), 0, text, byref(size)):
            return ""
        return os.path.splitext(os.path.basename(text.value))[0].lower()
    finally:
        k.CloseHandle(c_void_p(handle))


def _programs(manager):
    with manager.get(5) as sessions:                    # GetSessionEnumerator
        for i in range(sessions.number(3, c_int)):
            with sessions.get(4, (c_int, i)) as s:
                if s.number(3, c_int) != ACTIVE:
                    continue
                with s.cast("BFB7FF88-7239-4FC9-8FA2-07C950BE9C6D") as more, \
                        s.cast("C02216F6-8C67-4B5B-9D00-D008E73E0064") as meter:
                    yield _program(more.number(14, c_ulong)), meter.number(3, c_float) > AUDIBLE


def programs():
    """{program: whether it can be heard right now} for all that have a cable open, or None when
    Windows does not say. The calling thread must have COM started."""
    found = {}
    try:
        p = c_void_p()
        ctypes.oledll.ole32.CoCreateInstance(
            byref(_guid("BCDE0395-E52F-467C-8E3D-C4579291692E")), None, ALL,
            byref(_guid("A95664D2-9614-4F35-A746-DE8DB63617E6")), byref(p))
        with _Com(p) as devices, devices.get(3, (c_int, RENDER), (c_ulong, 1)) as outputs:
            for i in range(outputs.number(3)):
                with outputs.get(4, (c_uint, i)) as device:
                    if not is_cable(_name(device)):
                        continue
                    manager = _guid("77AA99A0-1BD6-484F-8BC7-2C654C9A9B6F")
                    with device.get(3, (c_void_p, byref(manager)), (c_ulong, ALL),
                                    (c_void_p, None)) as m:
                        for name, heard in _programs(m):
                            if name:
                                found[name] = found.get(name, False) or heard
        return found
    except (OSError, AttributeError, ValueError) as e:
        log.debug("which apps use the cable: %s", e)
        return None
