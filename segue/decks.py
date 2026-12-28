"""The two record decks of the window: which song lies on which of them, and their pictures. The pictures are
worked out ahead with numpy, with smooth edges, so that a moving window only has to swap them. No tkinter in here."""
import struct
import zlib

import numpy as np

W, H = 760, 612                       # the window
R, PLATTER, LABEL = 128, 137, 60      # radii of a record, of what it lies on, and of its label
AT = ((186, 188), (574, 188))         # the middle of each deck
FRAMES = 72                           # pictures of a label per turn
SPEED = 200.0                         # degrees per second: 33 1/3 turns per minute
GLOW = 0.5                            # how strong the glow is
COLORS = 6                            # of the glow, one per beat: red, yellow, green, cyan, blue, magenta
INK = np.array([0x13, 0x14, 0x18], np.float32)
TINTS = ((255, 90, 110), (92, 128, 255))  # of labels without a cover, left and right
MINI = 380, 218                       # the mini player: the same decks at half the size,
TOP = 36                              # without so much of the window above them


class Decks:
    """Which song lies where. The one that is heard stays on its deck, the next one lies on the other. Once
    they are mixed, the decks swap roles, and the song after that takes the place of the old one."""

    def __init__(self):
        self.songs = [None, None]
        self.live = 0            # the deck of the song that is heard
        self.leaving = False     # the other deck still holds the song that a mix is leaving
        self.mixing = False

    def show(self, now, coming=None, mixing=False):
        """Called again and again with what is going on. Returns the decks whose song has changed."""
        old, self.mixing = list(self.songs), mixing and now is not None
        if now is None:
            self.songs, self.leaving = [None, None], False
        elif now is not self.songs[self.live]:
            before = self.songs[self.live]
            if now is self.songs[1 - self.live] or before is not None:
                self.live = 1 - self.live
            self.songs[self.live] = now
            self.leaving = self.mixing and before is not None
        if now is not None:
            self.leaving = self.leaving and self.mixing
            if not self.leaving:
                self.songs[1 - self.live] = coming
        return [i for i in (0, 1) if self.songs[i] is not old[i]]

    def turns(self, i, going=True):
        """Whether the record on a deck turns: the one that is heard, and during a mix both."""
        return going and self.songs[i] is not None and (i == self.live or self.mixing)

    def role(self, i):
        if self.songs[i] is None:
            return ""
        if i == self.live:
            return "PLAYING"
        return "UP NEXT" if not self.mixing else "FADING OUT" if self.leaving else "MIXING IN"


def hue(beats):
    """Where the glow is on the color circle after so many beats: one color further with each. The fade starts on
    the beat, slows down, and is over when the next one comes."""
    whole = np.floor(beats)
    return float(whole + 1 - (1 - (beats - whole)) ** 2) / COLORS


# --- pictures ------------------------------------------------------------------------------------

def _grid(w, h, cx, cy):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    x, y = x + 0.5 - cx, y + 0.5 - cy
    return x, y, np.hypot(x, y)


def _inside(distance):
    """How much of a pixel is inside an edge, whose distance is given in pixels (positive inside)."""
    return np.clip(distance + 0.5, 0, 1)


def _over(under, color, alpha):
    return under + (np.asarray(color, np.float32) - under) * alpha[..., None]


def ppm(x):
    return b"P6 %d %d 255\n" % (x.shape[1], x.shape[0]) + x.tobytes()


def png(x):
    """A picture with transparency, (h, w, 4) bytes, as a file that tkinter reads."""
    def part(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))
    h, w = x.shape[:2]
    rows = np.concatenate([np.zeros((h, 1), np.uint8), x.reshape(h, w * 4)], 1).tobytes()
    return b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)) + \
        part(b"IDAT", zlib.compress(rows, 1)) + part(b"IEND", b"")


def _bytes(color, alpha):
    return np.concatenate([np.clip(color, 0, 255), np.clip(alpha, 0, 1)[..., None] * 255],
                          -1).round().astype(np.uint8)


def half(x):
    """A picture at half its size. Where it is transparent, a color counts by how much of it there is."""
    x = np.asarray(x, np.float32)
    h, w = x.shape[0] // 2, x.shape[1] // 2
    if x.shape[2] == 4:
        x = np.concatenate([x[..., :3] * x[..., 3:], x[..., 3:]], -1)
    x = x[:2 * h, :2 * w].reshape(h, 2, w, 2, -1).mean((1, 3))
    return x if x.shape[2] == 3 else _bytes(x[..., :3] / np.maximum(x[..., 3:], 1e-6), x[..., 3] / 255)


def small(x, y):
    """Where a place in the window is in the mini player."""
    return x / 2, (y - TOP) / 2


def small_table(records=(True, True)):
    return half(table(records)[TOP:TOP + 2 * MINI[1]])


def table(records=(True, True)):
    """The window without its glow: both platters, with or without a record on them."""
    x = np.zeros((H, W, 3), np.float32) + INK
    x += np.linspace(5, -4, H, dtype=np.float32)[:, None, None]
    for (cx, cy), full in zip(AT, records):
        dx, dy, r = _grid(W, H, cx, cy)
        a = np.arctan2(dy, dx)
        x = _over(x, (0, 0, 0), 0.55 * np.clip(1 - (np.hypot(dx, dy - 7) - PLATTER) / 16, 0, 1) ** 2)
        rim = 58 + 34 * np.cos(a + 2.2) ** 2
        x = _over(x, np.repeat(rim[..., None], 3, -1) * (1, 1.01, 1.06), _inside(PLATTER - r))
        dots = _inside(1.5 - np.hypot(r - PLATTER + 4.5, ((a * 90 / np.pi) % 2 - 1) * np.pi / 90 * r))
        x = _over(x, (150, 152, 162), dots)
        if full:
            groove = 15 + 3.2 * np.sin(r * 2.4) + 1.6 * np.sin(r * 5.3 + 1)
            for at in (0.62, 0.79, 0.965):    # the smooth bands between tracks, and at the edge
                groove -= 7 * np.exp(-((r / R - at) * R / 1.3) ** 2)
            light = np.maximum(0, np.cos(2 * (a + 0.95))) ** 9 * 46 + np.maximum(0, np.cos(2 * (a - 0.35))) ** 22 * 20
            shine = groove + light * np.clip((R - r) / 6, 0, 1) * (0.72 + 0.28 * np.sin(r * 2.4))
            x = _over(x, np.repeat(shine[..., None], 3, -1) * (1, 1, 1.07), _inside(R - r))
        else:                                 # the slip mat
            mat = 31 + 5 * np.cos(r * 0.9) * (r > LABEL)
            x = _over(x, np.repeat(mat[..., None], 3, -1) * (1, 1.02, 1.12), _inside(R - r))
            x = _over(x, (52, 54, 64), _inside(1.2 - np.abs(r - LABEL)))
            x = _over(x, (120, 122, 132), _inside(4 - r))
    return x


def light(w=W, h=H, at=AT, size=1.0):
    """How much of the glow every pixel gets, 0 to 1: from the edges of the window, and around both records."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    dark = 1.0                                # how little arrives from the four edges, without seams in the corners
    for far in (x, w - 1 - x, y, h - 1 - y):
        dark = dark * (1 - 0.6 * np.exp(-far / (46 * size)))
    much = 1.1 - 0.98 * dark
    for cx, cy in at:
        r = _grid(w, h, cx, cy)[2]
        much = much + 0.62 * np.exp(-np.maximum(0, r - PLATTER * size) / (34 * size)) * _inside(r - PLATTER * size)
    for cx, cy in at:
        much = much * (1 - 0.86 * _inside(PLATTER * size - _grid(w, h, cx, cy)[2]))
    return np.minimum(much, 1)[..., None]


_NOISE = np.random.default_rng(1).uniform(-0.5, 0.5, (H, W, 1)).astype(np.float32)


def backdrop(base):
    """A whole window without the glow, as bytes. The noise hides the steps between dark shades."""
    return np.clip(base + _NOISE[:base.shape[0], :base.shape[1]] + 0.5, 0, 255).astype(np.uint8)


def rainbow(hue):
    """The color of a place on the color circle (1 = once around). Blue is made brighter and green darker, which
    look alike to the eye then: a change of color must not look like a flash."""
    c = 128 + 127 * np.cos(2 * np.pi * (np.asarray(hue, np.float32)[..., None] - np.array([0, 1, 2]) / 3))
    return c * (130 / (c @ (0.3, 0.59, 0.11))[..., None]) ** 0.8


class Glow:
    """The window during a mix. Its colors flow, so each picture is worked out when it is needed (2 ms)."""

    def __init__(self, mini=False):
        base, much = (small_table(), light(*MINI, [small(*at) for at in AT], 0.5)) if mini else (table(), light())
        h, w = base.shape[:2]
        self.much = (much * (1 - base / 400)).astype(np.float32)
        self.base = (base + _NOISE[:h, :w] + 0.5).astype(np.float32)
        self.x = np.zeros_like(self.base)
        self.across = np.linspace(0, -1 / COLORS, w)     # a color arrives at the right edge a beat after the left one

    def picture(self, hue, level):
        color = (level * rainbow(hue + self.across)).astype(np.float32)
        np.multiply(self.much, color, out=self.x)
        np.add(self.x, self.base, out=self.x)
        return np.clip(self.x, 0, 255, out=self.x).astype(np.uint8)


def plain_label(seed, color):
    """A paper label for a song without a cover. Its pattern makes the turning visible."""
    n = 2 * LABEL + 8
    dx, dy, r = _grid(n, n, n / 2, n / 2)
    a = np.arctan2(dy, dx) + (seed % 360) * np.pi / 180
    c = np.asarray(color, np.float32)
    x = np.zeros((n, n, 3), np.float32) + c * 0.82
    x = _over(x, c * 0.42 + 8, _inside(np.sin(a * (1 + seed % 3)) * r + 6))
    x = _over(x, (240, 236, 228), _inside(1.4 - np.abs(r - LABEL * 0.78)))
    x = _over(x, (240, 236, 228), _inside(LABEL * 0.36 - r))
    return np.clip(x, 0, 255).astype(np.uint8)


def label(art, turn):
    """A record's label with a cover on it, turned by some degrees, as (n, n, 4) bytes."""
    n, size = 2 * LABEL + 4, art.shape[0]
    dx, dy, r = _grid(n, n, n / 2, n / 2)
    t = np.deg2rad(turn)
    k = size / (2 * LABEL) * 0.94             # a little of the corners is wanted, not of the edge
    u = np.clip((dx * np.cos(t) + dy * np.sin(t)) * k + size / 2 - 0.5, 0, size - 1.001)
    v = np.clip((dy * np.cos(t) - dx * np.sin(t)) * k + size / 2 - 0.5, 0, size - 1.001)
    i, j = u.astype(int), v.astype(int)
    fu, fv = (u - i)[..., None], (v - j)[..., None]
    s = art.astype(np.float32)
    x = (s[j, i] * (1 - fu) + s[j, i + 1] * fu) * (1 - fv) + (s[j + 1, i] * (1 - fu) + s[j + 1, i + 1] * fu) * fv
    x = _over(x, (12, 12, 14), 0.85 * _inside(1.1 - np.abs(r - LABEL + 0.6)))
    x = _over(x, (18, 18, 21), _inside(8.5 - r))
    x = _over(x, (196, 198, 208), _inside(3.6 - r))
    return _bytes(x, _inside(LABEL - r))


def mark(turn):
    """The strip of tape that DJs stick on a record to see how it turns: (picture, x, y) from the middle."""
    n, t = 44, np.deg2rad(turn)
    dx, dy, _ = _grid(n, n, n / 2, n / 2)
    along, across = dx * np.cos(t) + dy * np.sin(t), dy * np.cos(t) - dx * np.sin(t)
    a = np.minimum(_inside(15 - np.abs(along)), _inside(2.1 - np.abs(across)))
    far = R - 21
    return _bytes(np.zeros((n, n, 3), np.float32) + (236, 236, 240), a * 0.92), far * np.cos(t), far * np.sin(t)


ARM = 166                   # from the pivot of a tone arm to its needle
PIVOT = 134, -112           # from the middle of its deck
PARKED, OUTSIDE, INNER = 1.10, 0.945, 0.53  # where the needle is, in radii of the record
BOX = 214, 236              # size of the picture of an arm, and where the pivot is in it
HUB = 176, 38


def arm_angle(reach):
    """Direction of the arm, in radians, whose needle is `reach` pixels from the middle of the record."""
    px, py = PIVOT
    d = np.hypot(px, py)
    inner = np.arccos(np.clip((ARM ** 2 + d ** 2 - reach ** 2) / (2 * ARM * d), -1, 1))
    return np.arctan2(-py, -px) - inner


def needle(through):
    """How far from the middle the needle is when some share of a song has been played; None: it is parked."""
    return R * (PARKED if through is None else OUTSIDE + (INNER - OUTSIDE) * float(np.clip(through, 0, 1)))


def arm(angle):
    w, h = BOX
    x, y, r = _grid(w, h, *HUB)
    c, s = np.cos(angle), np.sin(angle)
    along, across = x * c + y * s, y * c - x * s

    def bar(a, b, wide):
        d = np.hypot(np.maximum(0, np.abs(along - (a + b) / 2) - (b - a) / 2), across)
        return _inside(wide - d)
    color, alpha = np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32)

    def add(shape, shade):
        nonlocal color, alpha
        color = _over(color, shade, np.where(alpha + shape > 0, shape / np.maximum(1e-6, np.maximum(alpha, shape)), 0))
        alpha = np.maximum(alpha, shape)
    add(_inside(17 - r), (38, 40, 47))
    add(_inside(1.0 - np.abs(r - 16)), (92, 95, 106))
    add(bar(-30, -14, 7.5), (112, 115, 126))
    add(bar(-14, ARM - 24, 2.9), (176, 180, 192))
    add(bar(4, ARM - 26, 0.8), (232, 234, 242))
    add(bar(ARM - 26, ARM - 4, 5.6), (46, 48, 56))
    add(bar(ARM - 24, ARM - 6, 1.4), (255, 90, 110))
    add(_inside(8 - r), (150, 153, 165))
    add(_inside(3 - r), (60, 62, 70))
    return _bytes(color, alpha)


def ring(color):
    """Around a record that the mouse is over."""
    n = 2 * PLATTER + 12
    r = _grid(n, n, n / 2, n / 2)[2]
    a = np.maximum(_inside(1.3 - np.abs(r - PLATTER - 2)), 0.28 * np.exp(-np.abs(r - PLATTER - 2) / 2.5))
    return _bytes(np.zeros((n, n, 3), np.float32) + np.asarray(color, np.float32), a)


def sign(going, over=False):
    """The round button of the mini player: two bars while there is music to pause, otherwise a triangle."""
    n = 44
    x, y, r = _grid(n, n, n / 2, n / 2)
    if going:
        shape = np.minimum(2.6 - np.abs(np.abs(x) - 5.2), 8.5 - np.abs(y))
    else:
        shape = np.minimum(x + 5.5, ((10.5 - x) * 9.5 - np.abs(y) * 16) / np.hypot(9.5, 16))
    color = _over(np.zeros((n, n, 3), np.float32) + ((255, 123, 139) if over else TINTS[0]), INK, _inside(shape))
    return _bytes(color, _inside(20.5 - r))
