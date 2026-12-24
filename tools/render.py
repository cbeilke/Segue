"""Render the change between two songs in every style, to listen to and compare.

    python tools/render.py FIRST SECOND [--style echo] [--out renders] [--no-stems]
    python tools/render.py --demo          two synthetic songs, when no audio files are at hand

Writes one WAV per style: 8 s of the first song, the transition, 6 s of the second. "auto" is the
style Segue picks by itself. Styles that do not suit the pair (for example "parts" when the tempos
are far apart) are skipped, as in the app. Reads ogg, mp3, flac and wav.
"""
import argparse
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import numpy as np
import soxr
from scipy.io import wavfile

from segue import SR
from segue.analysis import Listener, level_db
from segue.mixer import EFFECTS, make_transition
from segue.timeline import Timeline

STYLES = [k for k in EFFECTS if k not in ("key", "ride")]


def load(path):
    import sphn
    x, rate = sphn.read(path)
    x = soxr.resample(np.asarray(x, np.float32).T, rate, SR).astype(np.float32)
    x = np.repeat(x, 2, 1) if x.shape[1] == 1 else x[:, :2]
    loud = np.flatnonzero(np.abs(x).max(1) > 1e-3)
    return x[loud[0]:loud[-1] + 1]


def demo():
    from sim import song
    return song(120, 48, chan=0)[0], song(100, 32, chan=1, seed=5, root=47)[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("songs", nargs="*")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--style", choices=STYLES)
    ap.add_argument("--out", default=str(ROOT / "renders"))
    ap.add_argument("--no-stems", action="store_true")
    o = ap.parse_args()
    if not o.demo and len(o.songs) != 2:
        ap.error("give two audio files, or --demo")
    a, b = demo() if o.demo else map(load, o.songs)
    a, b = a[-100 * SR:], b[:45 * SR]
    ears = Listener(use_stems=not o.no_stems).load().load_stems()
    print(f"AI runs on {ears.hardware},",
          f"splits songs {ears.stem_speed:.1f}x faster than they play" if ears.stem_model else
          "songs are not split into parts")
    for note in ears.notes:
        print("note:", note)
    split, done = ears.stems, {}

    def split_once(x):  # the styles share most of the slow work
        key = hash(x.tobytes())
        if key not in done:
            done[key] = split(x)
        return {k: v.copy() for k, v in done[key].items()}
    ears.stems = split_once
    out = pathlib.Path(o.out)
    out.mkdir(parents=True, exist_ok=True)
    for style in [o.style] if o.style else ["auto"] + STYLES:
        tl = Timeline(300)
        tl.append(a)
        a_end = tl.head
        tl.append(np.zeros((SR, 2), np.float32))
        b_start = tl.head
        tl.append(b)
        t0 = time.perf_counter()
        allowed = tuple(EFFECTS) if style == "auto" else (style, "key", "ride")
        s = make_transition(tl, ears, a_end, b_start, a_end - 40 * SR, 12 * SR, effects=allowed)
        took = time.perf_counter() - t0
        if s is None or style not in ("auto", s.kind):
            print(f"{style:7} does not suit these two songs")
            continue
        x = np.concatenate([tl.get(s.src_out - 8 * SR, s.src_out), s.audio,
                            tl.get(s.src_in, s.src_in + 6 * SR)])
        wavfile.write(out / f"{style}.wav", SR, (np.clip(x, -1, 1) * 32767).astype(np.int16))
        level = level_db(x, 1.0)
        print(f"{style:7} {s.detail} | {len(s.audio) / SR:.0f} s, head start {-s.drain / SR:+.0f} s, "
              f"took {took:.1f} s, level {level.min():.0f} to {level.max():.0f} dB")
    print("WAV files are in", out)


if __name__ == "__main__":
    main()
