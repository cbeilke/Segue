# Segue a0.5 (alpha 5)

DJ-style transitions for the Apple Music app on Windows. Segue sits between Apple Music and
your speakers. It listens about a minute ahead of you, works out where each song ends and the next
begins, splits both into drums, bass, vocals and the rest, and mixes them. Everything runs on your PC, and no audio is saved to disk or uploaded.

## Set up (once)

1. Download **Segue-a0.5-Setup.exe** from
   [Releases](https://github.com/cbeilke/Segue/releases) and run it. It needs no administrator
   rights. Windows may say it does not recognise the app, because the installer is not signed:
   choose *More info*, then *Run anyway*.
2. Install **VB-CABLE** (free) from https://vb-audio.com/Cable/ and restart the PC. It is a virtual
   sound device that carries Apple Music's sound to Segue and keeps it out of your speakers.
3. If Windows switched your default output to "CABLE Input", switch it back to your speakers.
4. Play a song in Apple Music. Then open Windows Settings > System > Sound > Volume mixer and set
   Apple Music's **output device** to **CABLE Input**. The music goes silent, which is right.
5. In Apple Music's own settings, turn **Crossfade off**.
6. Open **Segue** from the Start menu. If something is wrong, **Check Segue setup** in the Start
   menu tests each part and says what to fix.

**Coming from a0.1 or a0.2?** Install the new Setup, check that it works, then delete the old Segue
folder. Your settings carry over. Do not run the old Uninstall.bat: it would delete those settings.

## Update and remove

- **Update**: in Segue, open Settings and choose *Check for updates*. If there is a newer version,
  *Update now* downloads it from GitHub, closes Segue, installs it and opens Segue again. Your
  settings are kept. If new packages cannot be downloaded, the old version stays.
- **From a0.3 or a0.4**, which have no such button: close Segue and run **Segue-a0.5-Patch.exe** from
  [Releases](https://github.com/cbeilke/Segue/releases). It is small, and only works where Segue is
  installed.
- **Remove**: Windows Settings > Apps > Installed apps > Segue > Uninstall. Then set Apple Music's
  output device back to Default, or it stays silent.

## Use

Open Segue, then play an album or playlist in Apple Music. After the head start, music begins.

- **Pause in Segue** silences the speakers but lets Apple Music play on until the head start is
  full, then stops it. Pausing in Apple Music, or with the media keys, stops it at once.
- **Mix to next** moves on as soon as the next song can be mixed in, usually 25 to 40 seconds.
  Skipping in Apple Music does the same.

## What it does at each change

Songs whose tempos are within about 25% of each other (counting half and double time) share one
beat. The tempo glides from the first song's to the second's, for up to 24 seconds:

| Style | What you hear |
|---|---|
| Part swap | The new song takes over the drums, then the bass, then melody and voice. The old singer's last words echo away |
| Filter sweep | The old song thins out from below into reverb while the new one opens up |
| Echo out | The old song stops dead on a bar line and rings out over the new one |
| Loop build | The old song is caught in a loop that shortens and climbs in pitch, then the new one drops |

Songs further apart change on the bar line, with an effect across the join: **Echo out** (timed to
the new song), **Loop build** (its tempo leads into the new song), **Reverb wash** (the old song
dissolves into a long reverb and the new one rises out of it), or **Tape stop** (the old song slows
down like a record being switched off).

Two more work inside the others. **Key shift** moves the old song by one or two semitones when that
makes the chords fit, and **Tempo ride** allows the larger tempo differences.

Segue picks the style that suits the two songs and avoids repeating the last few. A plain crossfade
is left only for when the head start is too short for anything else, or the effects are off.
Consecutive songs that run together on one album are left exactly as recorded, and so are
interludes shorter than 20 seconds.

Music arrives at normal speed, so every overlap uses up some of the head start. Looping the next
song's opening, or the old song's last bars, costs nothing and can win time back.

## Graphics card

The bottom line of the window says what the AI runs on. Splitting songs needs a fast PC, ideally an
NVIDIA card. If Segue says that it cannot use yours, update the NVIDIA driver and run the Setup
again. When there is no time to split two songs, Segue still uses the effects, on the whole mix.

## Settings

- **Head start**: 45 to 120 seconds. Slower PCs need more to split songs in time.
- **Longest blend**: 6 to 32 seconds. If you saved settings in a0.1, yours is still 16.
- **Split songs into parts**: uses the Demucs model, an 84 MB download the first time Segue opens.
- **Effects Segue may use**: untick any that you do not like.
- **Updates**: Segue contacts GitHub only when you press *Check for updates*.

Log: `%APPDATA%\Segue\segue.log`

## Versions

- **a0.5**: updates from GitHub, in Settings. *Mix to next* no longer gets stuck when it is pressed
  during a transition; interludes under 20 seconds are kept; saving settings no longer uses up more
  memory each time; a sound device that does not start is reported; no more errors in the log when
  Segue is opened before any music has played.
- **a0.4**: four beat-matched styles and four effects for songs with different tempos, in place of
  crossfades; reverb, echo, filters, loops, tape stop, pitch and tempo changes; songs split into
  four parts; each effect can be switched off; the window shows whether the graphics card is used,
  and the installer tries again to add support for it.
- **a0.3**: Windows installer, uninstaller in Installed apps, small patches, Start menu entry, and
  Segue.exe with its own icon. Opening Segue twice brings up the window that is already open.
- **a0.2**: beat model ships with the app instead of downloading; Update and Uninstall added;
  version numbers; longer blends, up to 24 s; pausing in Segue rebuilds the head start; the log
  now records why something failed.
- **a0.1**: first version.

## For developers

`segue/engine.py` has no Windows or audio-device code. `python -m pytest` runs it on synthetic
songs. `tests/live_linux.py` runs the whole app in real time on Linux with virtual sound devices.
`tools/render.py` renders the change between two songs in every style, to listen to.
`installer/fetch.sh` and `installer/build.sh` build the Setup and the Patch, on Linux or in Git Bash
on Windows.
`CLAUDE.md` holds the state of the project and its pitfalls.
Beats: [Beat This!](https://github.com/CPJKU/beat_this). Stems:
[Demucs](https://github.com/adefossez/demucs).
