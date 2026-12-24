# Segue

Segue gives the Apple Music app on Windows what AutoMix does on the iPhone. It captures Apple Music
through VB-CABLE, stays about a minute ahead of the listener, and mixes each song into the next
with DJ-style effects. Python, PyTorch, tkinter. Current version: **a0.4 (alpha 4)**, delivered on
2026-12-23. `README.md` describes what it does for the listener.

Development so far happened in a Linux cloud container without Windows, a graphics card, Apple Music
or a way to hear the result.

## Goals

- The mixing must be clearly more than the crossfade Apple Music already has: reverb, delay, loops,
  pitch changes and more, with the AI running on an NVIDIA card where there is one.
- Overlap songs as much as possible. Pausing must let the head start catch up.
- Version numbers look like `a0.4 (alpha 4)`.
- Updates are patches, with no need to uninstall and reinstall. Settings survive updates.
- A real Windows installer, with an uninstaller in Installed apps. No .bat files.
- Some networks block downloads, so failed downloads must be handled well.

## Not verified yet: start here

1. **Does it use the NVIDIA card?** The bottom line of the window and the "AI runs on" line in the
   log say so. The a0.3 installer could settle for the processor version of PyTorch; the a0.4 Patch
   and Setup retry (`installer/packages.py`). The retry was tested only for the case where the
   download fails.
2. **How do the styles sound?** They were checked by measurement only: beats, levels, peaks, seams.
   Listen to each style (its name is shown under the next song's title) and note what sounds bad.
3. **The real thing on Windows**: `segue/media.py` (media session), `segue/devices.py` (WASAPI) and
   the capture of Apple Music. No log from a real session has been reviewed.

Read `%APPDATA%\Segue\segue.log` first. It records the version, the hardware, every change with its
style, how long it took to compute, and the reason for any failure. It also lists the songs played,
so keep it on this PC.

## Commands (PowerShell, in this folder)

Set up once. The first line is the installed app's folder, which includes uv:

    $seg = "$env:LOCALAPPDATA\Programs\Segue"
    & "$seg\uv\uv.exe" venv --python 3.12 .venv
    & "$seg\uv\uv.exe" pip install --python .venv -r requirements.txt pytest pytest-xdist --torch-backend=auto

Then:

    .venv\Scripts\python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
    .venv\Scripts\python -m pytest -q -n 4 tests                  # 133 tests; all pass on Windows
    .venv\Scripts\python tools\render.py --demo                   # styles that suit two synthetic songs, to renders\*.wav
    .venv\Scripts\python tools\render.py "one.mp3" "two.flac"     # the same for real songs
    .venv\Scripts\python Segue.pyw check                          # tests cable, media session, AI
    .venv\Scripts\python Segue.pyw                                # the app, from this source

These were written on Linux. The tests have been run on Windows (without the AI packages); the other
PowerShell lines have not. Songs downloaded by Apple Music
are copy-protected and cannot be read by `render.py`; it needs ordinary audio files.

Close the installed Segue before running from source: only one copy may be open (a mutex), and both
share the settings, log and stem model in `%APPDATA%\Segue` and `%LOCALAPPDATA%\Segue`. Do not edit
files in the installed folder; change the source here and build a Patch.

## Building the Setup and the Patch

On Linux or in WSL (Ubuntu), from this folder:

    sudo apt-get install -y nsis gcc-mingw-w64-x86-64 python3-pip python3-pil
    installer/fetch.sh build
    installer/build.sh build/python build/uv.exe dist

The Setup (about 61 MB) holds Python, uv and the beat model; it downloads the packages on the user's
PC. The Patch (about 300 KB) replaces only the app's own files, and needs a0.3 or later installed.
Neither is signed, so Windows shows a warning. Without WSL, NSIS and a mingw-w64 compiler for
Windows would do, but `build.sh` has not been tried that way.

For a new version: change `segue/__init__.py`, the title, file name and Versions list in
`README.md`, and this file. Run the tests, build, and install the Patch over the previous version.

## How it works

| File | Role |
|---|---|
| `segue/engine.py` | Captured audio in (`feed`), mixed audio out (`read`), song changes (`track`), planning on a worker thread (`tick`). No Windows or device code |
| `segue/timeline.py` | Ring buffer of the captured audio, addressed by absolute sample number |
| `segue/analysis.py` | Finds where songs meet, beats and bars, harmony; `Listener` owns the AI models |
| `segue/beatmodel.py` | Beat This! (`models/beat_this-final0.pt`, ships with the app) |
| `segue/mixer.py` | `make_transition`: studies a pair, picks a style, renders a `Splice` |
| `segue/effects.py` | Signal processing: time and pitch stretching, echo, reverb, filters, loops, tape stop |
| `segue/media.py` | Windows media session: titles, play, pause, next |
| `segue/devices.py` | Sound devices and streams (WASAPI) |
| `segue/ui.py`, `settings.py`, `check.py` | Window, settings, "Check Segue setup" |
| `installer/` | NSIS script, `Segue.exe` host (`launcher.c`), the package download during Setup (`packages.py`) |
| `tests/sim.py` | Synthetic songs with known beats, and a virtual-time run of the engine |

Ideas that explain most of the code:

- **Head start.** Music arrives at normal speed, so each overlap uses some up (`Splice.drain`).
  Looping the next song's opening is free. Looping the old song past its end wins time back.
- **A splice replaces a stretch of the timeline.** Outside it the listener hears the untouched
  capture, so the audio at both ends of a splice must match the original sample for sample. The
  tests check this for every style.
- **Two paths in `mixer.py`.** `_overlap`: tempos within 8% (`MAX_STRETCH`), or 26% with tempo ride
  (`MAX_RIDE`; 16% when songs are not split into parts), both songs on one beat grid, in styles
  `_parts`, `_filter`, `_echo`, `_build`. `_change`: everything else, as `_hit` (echo, build, brake)
  or `_wash`. `_fade` is the last resort.
- **The choice of style is a set of hand-written scores**, fed by what the models hear, with a
  penalty for styles used in the last three changes (`Pair.pick`). It is not a trained model.
- **Stems.** Demucs gives drums, bass and vocals; "other" is the remainder, so the parts always add
  up to the input. If there is no time, the same effects work on the whole mix.

## Pitfalls already met

- The first a0.x versions crossfaded nearly everything because pairs over 8% apart in tempo had no
  other option. Watch the log for `fade` creeping back in.
- Demucs crashes on zero-length input. `Pair.split` guards against it.
- Stretch drums, bass and vocals with `warp` (overlap-add) and "other" with `warp_tonal` (phase
  vocoder). Measured on real songs, drums stay within about 5 ms of the beat at the median.
- The basic beat detector, used without the AI model, is overconfident on music without a beat.
- `--torch-backend=auto` needs pytorch.org. PyPI's Windows build of PyTorch has no graphics support.
- `Segue.exe` must point the standard streams at NUL before starting Python, or it may not start.
- `tests/live_linux.py` runs the whole app in real time, but only on Linux with PulseAudio.

## Working here

- The repository is public. Keep names, email addresses, local paths and logs out of it.
- Say plainly what was tested, and what was only measured rather than heard.
- Audio stays on this PC: nothing captured is written to disk or uploaded.
