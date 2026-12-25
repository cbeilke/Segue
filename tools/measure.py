"""Mix real songs into each other in every style and measure what can go wrong.

    python tools/measure.py [--pairs 200] [--part 0/4]     while tools/listen.py is running

Writes numbers only, one line of JSON per rendered transition, to results-*.jsonl. What is measured:

hole, bump   dB by which the loudness falls below what both songs do at that moment by themselves,
             or rises above both
flam, spread ms between the drums of both songs where they share a beat: typical, and its scatter
clash        harmony() of what sounds together, -1 to 1, after any key shift
steady_*     whether beats and bar lines come out the same from only part of the passage: a check on
             the beat model that needs no right answers
"""
import argparse
import json
import pathlib
import sys
import time
from dataclasses import replace

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import numpy as np
from scipy.signal import stft

from segue import SR, mixer
from segue.analysis import Listener, chroma, harmony, level_db
from segue.mixer import A_WINDOW, B_WINDOW, EFFECTS, make_transition
from segue.timeline import Timeline

STYLES = [k for k in EFFECTS if k not in ("key", "ride")]


class Ears:
    """The real models, asked once per song. Stands in for the Listener in make_transition."""
    stem_model, stem_speed = "cached", 1e6

    def __init__(self, listener):
        self.real = listener

    def study(self, song):
        """Everything about a song that does not depend on its neighbour."""
        if "end" in song and "end_stems" not in song:
            x = song["end"]
            song["end_stems"] = self.real.stems(x)
            song["end_grid"] = self.real.beats(x[-int(A_WINDOW * SR):])
            song["steady_end"] = agree(song["end_grid"], self.real.beats(x[-int(30 * SR):]),
                                       A_WINDOW - 30)
        if "opening" in song and "opening_stems" not in song:
            x = song["opening"]
            song["opening_stems"] = self.real.stems(x)
            song["opening_grid"] = self.real.beats(x[:int(B_WINDOW * SR)])
            song["steady_opening"] = agree(song["opening_grid"], self.real.beats(x[:18 * SR]), 0)
        return song

    def seat(self, a, b):
        self.a, self.b = a, b

    def beats(self, x):
        """Asked for the end of A or the opening of B, or for a part of one of them."""
        opening = self.b["opening"]
        song, key = (self.b, ("opening", len(x))) if len(x) <= len(opening) and \
            np.array_equal(x[:SR], opening[:SR]) else (self.a, ("end", len(x)))
        grids = song.setdefault("grids", {})
        if key not in grids:
            grids[key] = self.real.beats(x)
        g = grids[key]
        return g and replace(g)

    def stems(self, x):  # only ever asked for the first samples of B: A's parts are handed over
        return {k: v[:len(x)].copy() for k, v in self.b["opening_stems"].items()}


def agree(full, part, offset):
    """Compare two grids of the same music: {tempo, beat, bar: do they agree?}. `offset` is where
    the second passage starts in the first, in seconds."""
    if full is None or part is None:
        return None
    ratio = part.period / full.period
    at = part.times[len(part.times) // 2] + offset
    k = full.index(at)
    bar = (round(k) - full.down) % full.meter == (len(part.times) // 2 - part.down) % part.meter
    beat = abs(k - round(k)) < 0.12
    return dict(tempo=abs(ratio - 1) < 0.02, beat=bool(beat), octave=round(float(ratio), 3),
                bar=bool(beat and bar and full.meter == part.meter))


def loudness(x):
    p = 10 ** (level_db(x, 0.1) / 10)
    return 10 * np.log10(np.convolve(p, np.ones(5) / 5, "valid") + 1e-12)


def alone(tl, s, a_end, desk):
    """Loudness of each song by itself, moment by moment, under the transition."""
    if desk:  # both songs on the output's beat, before any fader
        d = desk[0]
        a, b = sum(d.a.values()), sum(d.b.values())
        b[d.body:] = d.rest
        return loudness(a), loudness(b)
    n = len(s.audio)  # A runs from the start at its own speed, B up to the end at its own
    return loudness(tl.get(s.src_out, min(a_end, s.src_out + n))), \
        loudness(tl.get(max(a_end, s.src_in - n), s.src_in))


def dips(y, a, b):
    """(hole, bump) of a mix in dB, against the two songs by themselves."""
    n = len(y)
    a, b = a[:n], b[-n:]
    la = np.concatenate([a, np.full(n - len(a), np.nan)])
    lb = np.concatenate([np.full(n - len(b), np.nan), b])
    both = np.stack([la, lb])
    low, high = np.nanmin(both, 0), np.nanmax(both, 0)
    # the level may already be on its way to the other song, so allow for 0.5 s either side
    low = np.array([np.nanmin(low[max(0, i - 5):i + 6]) for i in range(n)])
    return float(np.nanmax(low - y)), float(np.nanmax(y) - np.nanmax(high))


def onsets(x):
    """Attack strength every 2.5 ms."""
    hop = SR // 400
    _, _, z = stft(x.mean(1), SR, nperseg=512, noverlap=512 - hop, boundary="zeros")
    m = np.log1p(100 * np.abs(z))
    return np.convolve(np.maximum(0, np.diff(m, axis=1, prepend=m[:, :1])).sum(0), np.hanning(5),
                       "same")


def flam(d):
    """(typical ms, scatter ms, beats used) between the drums of both songs on the shared beat."""
    if not d.ai or d.plays(d.a, "drums") is None or d.plays(d.b, "drums") is None:
        return None
    ea, eb = onsets(d.a["drums"][:d.body]), onsets(d.b["drums"][:d.body])
    fa, fb = 0.35 * np.percentile(ea, 98), 0.35 * np.percentile(eb, 98)
    out, r = [], 32  # 80 ms either side
    for t in d.at(np.arange(1, d.n * d.m) / d.m) / (SR // 400):
        i = int(t)
        wa, wb = ea[max(0, i - r):i + r], eb[max(0, i - r):i + r]
        if len(wa) == len(wb) == 2 * r and wa.max() > fa and wb.max() > fb:
            out.append((int(wb.argmax()) - int(wa.argmax())) * 2.5)
    if len(out) < 6:
        return None
    return float(np.median(out)), float(np.subtract(*np.percentile(out, (75, 25)))), len(out)


def measure(ears, a, b, style, budget=12.0, gap=0.5):
    """One transition in one style ("auto" for Segue's own choice), as numbers."""
    tl = Timeline(90)
    tl.append(a["end"])
    a_end = tl.head
    tl.append(np.zeros((int(gap * SR), 2), np.float32))
    b_start = tl.head
    tl.append(b["opening"])
    ears.seat(a, b)
    desk, init = [], mixer.Desk.__init__

    def spy(self, *k):
        init(self, *k)
        desk[:] = [self]
    mixer.Desk.__init__ = spy
    t0 = time.perf_counter()
    try:
        s = make_transition(tl, ears, a_end, b_start, a_end - int(44 * SR), int(budget * SR),
                            a_stems=(0, a["end_stems"]),
                            effects=tuple(EFFECTS) if style == "auto" else (style, "key", "ride"))
    finally:
        mixer.Desk.__init__ = init
    if s is None or style not in ("auto", s.kind):
        return None
    before = loudness(tl.get(s.src_out - 8 * SR, s.src_out))
    after = loudness(tl.get(s.src_in, min(tl.head, s.src_in + 8 * SR)))
    if len(before) < 20 or len(after) < 20 or len(s.audio) < SR:
        return None
    hole, bump = dips(loudness(s.audio[desk[0].pre if desk else 0:]), *alone(tl, s, a_end, desk))
    la, lb = float(np.median(before)), float(np.median(after))
    r = dict(style=style, kind=s.kind, shared=bool(desk), seconds=round(len(s.audio) / SR, 1),
             drain=round(s.drain / SR, 1), hole=round(hole, 1), bump=round(bump, 1),
             level_a=round(la, 1), level_b=round(lb, 1), took=round(time.perf_counter() - t0, 2),
             detail=s.detail)
    if desk:
        d = desk[0]
        fit = harmony(d.a["other"][:d.body] + d.a["bass"][:d.body],
                      d.b["other"][:d.body] + d.b["bass"][:d.body], 0)
        f = flam(d)
        r.update(bars=d.n, shift=d.shift, clash_flag=bool(d.clash),
                 clash=round(fit[0], 3) if fit else None, flam=f and round(f[0], 1),
                 spread=f and round(f[1], 1), beats=f and f[2])
    return r


def about(song):
    """What is known about one song, as numbers."""
    out = {}
    for part in ("end", "opening"):
        g = song.get(part + "_grid")
        out[part] = g and dict(bpm=round(g.bpm, 1), confidence=round(g.confidence, 3),
                               meter=g.meter, steady=song["steady_" + part])
        if part + "_stems" in song:
            lv = {k: level_db(v, 1.0) for k, v in song[part + "_stems"].items()}
            out[part + "_levels"] = {k: round(float(np.percentile(v, 75)), 1) for k, v in lv.items()}
    return out


def main():
    from listen import load
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--pairs", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--part", default="0/1", help="which share of the pairs, to run several at once")
    ap.add_argument("--songs", default=str(ROOT / "build" / "listen"))
    ap.add_argument("--out", default="results")
    o = ap.parse_args()
    part, parts = map(int, o.part.split("/"))
    if sys.platform == "win32":  # give way to the music
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)
    ears = Ears(Listener().load().load_stems())
    songs = [ears.study(s) for s in load(o.songs)]
    folder = pathlib.Path(o.songs)
    (folder / "songs.json").write_text(json.dumps([about(s) for s in songs], indent=1), "utf-8")
    pairs = [(i, j) for i, a in enumerate(songs) for j, b in enumerate(songs)
             if i != j and "end" in a and "opening" in b]
    np.random.default_rng(o.seed).shuffle(pairs)
    n, t0 = 0, time.time()
    with open(folder / f"{o.out}-{part}.jsonl", "w", encoding="utf-8") as f:
        for i, j in pairs[:o.pairs][part::parts]:
            for style in ["auto"] + STYLES:
                r = measure(ears, songs[i], songs[j], style)
                if r:
                    f.write(json.dumps(dict(a=int(i), b=int(j), **r)) + "\n")
                    n += 1
            f.flush()
    print(f"{len(songs)} songs, {len(pairs[:o.pairs][part::parts])} pairs, {n} transitions in "
          f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
