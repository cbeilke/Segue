# Segue

Segue gives music apps on Windows what AutoMix does for Apple Music on the iPhone. It captures any app
through VB-CABLE, stays about a minute ahead of the listener, and mixes each song into the next
with DJ-style effects. Python, PyTorch, tkinter. Current version: **a1.07 (alpha 35)**, built on
2026-12-28. `README.md` describes what it does for the listener.

Up to a0.4, development happened in a Linux cloud container without Windows, a graphics card, Apple
Music or a way to hear the result. a0.5 was built and tested on Windows 11 with an NVIDIA card.

## Goals

- The mixing must be clearly more than the crossfade Apple Music already has: reverb, delay, loops,
  pitch changes and more, with the AI running on an NVIDIA card where there is one.
- Overlap songs as much as possible. Pausing must let the head start catch up.
- Version numbers look like `a0.5 (alpha 5)`. After a0.27 came a1.00 (alpha 28), for the new window.
- Updates are patches, with no need to uninstall and reinstall. Settings survive updates.
- A real Windows installer, with an uninstaller in Installed apps. No .bat files.
- Some networks block downloads, so failed downloads must be handled well.

## Not verified yet: start here

1. **How do the styles sound?** They were checked by measurement only: beats, levels, peaks, seams.
   Listen to each style (its name is shown under the decks) and note what sounds bad.
2. **The four styles of a0.19** (`_swap`, `_chop`, `_riser`, `_spin`) and the new choice of style. A listener
   liked the first of each, and the new echo out. They have been heard once each, so keep listening.
3. **The ten styles of a0.22** (`_dive`, `_jet`, `_gate`, `_half`, `_breakdown`, `_phone`, `_scratch`, and
   `reverse`, `wind`, `_freeze` without a shared beat). A listener liked two flangers, two low-pass
   dives and a scratch (from a song without vocals into one full of them), and gave the
   first telephone 6 of 10: the new song started loud and was there within one bar. Since a0.25 it climbs from
   15 dB below its level over up to 8 bars (`held(build=…)`), and its beat waits for that. The change has been
   measured, not heard. The first three half-time changes were all liked (130 to 155, 155 to 128, 128 to 92 BPM). The rest
   have not been judged by ear yet.
   They were tested on synthetic songs and measured on real ones for levels only. Expect some to need work
   or to go.
4. **Drop to drop since a0.18**: that a new song's drop must be as strong as the old one's was measured on
   recorded songs only. Listen for a next song that enters on its verse instead of its drop.
5. **From the mix into live music** (a0.25) has worked once with YouTube Music in Chrome: the player started again
   160 s before the end, where the recording had stopped, and live music followed without a dropout in the log. The
   wait after an interruption (`WAITS`, a0.26) has run with a simulated player only. Pressing play when a
   player pauses by itself (a0.27) was tried once with YouTube Music in Chrome, paused by a script after 315 s without
   input, and it played again within a second. Whether that gets past a "Continue watching?" message is not known.
6. **The window of a1.00** has been seen during one real mix, with a first glow that flashed on the beat. The listener
   asked for one color per beat instead. In one real mix from 135 to 150 BPM the colors changed 2.45 times a second,
   which is 147 BPM. Not checked: whether they change on the beat as it is heard, and covers from Apple Music
   (YouTube Music in Chrome gives them).

Reviewed live: a0.18 played 24 changes in a row with EDM mode off (19 part swaps, 3 filter sweeps, 2
effects). The head start went from 240 s to about 80 s in the first hour and then held at 70 to 80 s.
Replaying 18 of them showed no gaps and no song starting again. This was measured, not heard.

Checked on Windows: the Setup installs the PyTorch build for the NVIDIA card, and both models run on
it (about 60x real time for the stems on a fast card). Not checked: `installer/packages.py` adding
that build later, where an earlier installation had to settle for the processor version.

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
    .venv\Scripts\python -m pytest -q -n 4 tests                  # 1140 tests, about 12 minutes with 10 workers in 40 parts
    .venv\Scripts\python tools\render.py --demo                   # styles that suit two synthetic songs, to renders\*.wav
    .venv\Scripts\python tools\render.py "one.mp3" "two.flac"     # the same for real songs
    .venv\Scripts\python Segue.pyw check                          # tests cable, media session, AI
    .venv\Scripts\python Segue.pyw                                # the app, from this source

Not yet run on Windows: `render.py` on real songs, and the last line. Songs downloaded by Apple
Music are copy-protected and cannot be read by `render.py`; it needs ordinary audio files.

Close the installed Segue before running from source: only one copy may be open (a mutex), and both
share the settings, log and stem model in `%APPDATA%\Segue` and `%LOCALAPPDATA%\Segue`. Do not edit
files in the installed folder; change the source here and build a Patch.

## Building the Setup and the Patch

On Linux: `sudo apt-get install -y nsis gcc-mingw-w64-x86-64 python3-pip python3-pil`. On Windows, in
Git Bash: unpack [NSIS](https://nsis.sourceforge.io) (the zip) and
[w64devkit](https://github.com/skeeto/w64devkit) into `build/tools`, which needs no administrator
rights, put the folders with `makensis` and `gcc` at the end of `PATH`, and set `PY` to a Python that has
pip and Pillow. Then, from this folder:

    installer/fetch.sh build
    installer/build.sh build/python build/uv.exe dist

The Setup (about 61 MB) holds Python, uv and the beat model; it downloads the packages on the user's
PC. The Patch (about 300 KB) replaces only the app's own files, and needs a0.3 or later installed.
Neither is signed, so Windows shows a warning when they come from a browser.

For a new version: change `segue/__init__.py`, the title, file names and Versions list in
`README.md`, `docs/guide.html`, and this file. Print the guide to `docs/How to use Segue.pdf` with
Edge: `msedge --headless=new --no-pdf-header-footer --print-to-pdf=...`. Run the tests, build, and
install the Patch over the previous version. Then publish on GitHub, or the updater will not find it:

    gh release create a1.07 dist/Segue-a1.07-Setup.exe dist/Segue-a1.07-Patch.exe "docs/How to use Segue.pdf" --title "Segue a1.07 (alpha 35)"

The tag must be the bare version and the Patch must keep its file name: `segue/update.py` skips
releases that differ. It compares the download with the SHA-256 that GitHub reports. That catches a
damaged file, not a hijacked GitHub account, because nothing is signed.

## How it works

| File | Role |
|---|---|
| `segue/engine.py` | Captured audio in (`feed`), mixed audio out (`read`), song changes (`track`), planning on a worker thread (`tick`). No Windows or device code |
| `segue/timeline.py` | Ring buffer of the captured audio, addressed by absolute sample number |
| `segue/analysis.py` | Finds where songs meet, beats and bars, harmony; `Listener` owns the AI models |
| `segue/beatmodel.py` | Beat This! (`models/beat_this-final0.pt`, ships with the app) |
| `segue/mixer.py` | `make_transition`: studies a pair, picks a style, renders a `Splice` |
| `segue/whole.py` | *Listen first*: a recording without a limit, and the way through all songs of it |
| `segue/drops.py` | Finds drops, and mixes one song's build-up into the other's drop |
| `segue/effects.py` | Signal processing: time and pitch stretching, echo, reverb, filters, loops, tape stop, flanger, gate, scratch, freeze |
| `segue/media.py` | Which app to follow, and its titles, play, pause, next (Windows media session) |
| `segue/cable.py` | Which programs send sound into the cable (Windows audio sessions, by ctypes) |
| `segue/devices.py` | Sound devices and streams (WASAPI) |
| `segue/update.py` | Looks for a newer release on GitHub, downloads its Patch and starts it with `/UPDATE`, which waits for the app to close and opens it again |
| `segue/ui.py`, `settings.py`, `check.py` | Window, settings, "Check Segue setup" |
| `segue/decks.py` | Which song lies on which record deck, and all pictures of the decks (numpy only) |
| `segue/stage.py` | Draws and moves the decks on the canvas of the window: records, arms, crossfader, glow, mouse; `Mini` for the mini player |
| `segue/covers.py` | Decodes album covers with GDI+, by ctypes |
| `docs/` | The guide for listeners: `guide.html`, and the PDF printed from it |
| `installer/` | NSIS script, `Segue.exe` host (`launcher.c`), the package download during Setup (`packages.py`) |
| `tests/sim.py` | Synthetic songs with known beats, and a virtual-time run of the engine |

Ideas that explain most of the code:

- **Head start.** Music arrives at normal speed, so each overlap uses some up (`Splice.drain`).
  `Engine._prepare` spends down to 45 s before it asks for music to be repeated. Looping the next
  song's opening is free, but is heard as the song starting twice unless only drums and bass loop.
  Looping the old song past its end wins time back.
- **Long overlaps** (`_long_layout`, needs the stems): A's last steady bars (`_bed`: drums and bass, or
  everything but the voice) play on under B for as long as the overlap lasts. `Layout.pre` bars come
  before B enters, for fading ends and for riding the tempo while only A is stretched. `own` below 0
  lets the loop play alone, which wins head start back. Loops stay under `LONGEST_LOOP` seconds.
- **New beat first** (`_seed`, `_seed_layout`, `_beat_first`, needs the stems): for when A has no beat to
  loop. B's first steady bars of drums play in a loop under A's last bars, at A's tempo, which then moves
  to B's. B starts on the bar line after A, so nothing is spent; `rests` bars of the beat alone win some
  back. B's drums often start 15 to 25 s in, so this depends on how much of B is stored.
- **Winning head start back**: `gain` asks for a little on every change below the reserve, only by means of
  the beat alone; `floor_gap` (below 53 s, in EDM mode always) also allows loops of A's last two bars.
- **Beat grid** (`steadiest`): the tempo of the clearest 20 s is laid over the whole passage, because the
  model guesses in quiet intros (107 for 98 BPM, 176 for 140) and switches to double tempo halfway.
  Before that, `single_beats` merges two beats closer than 130 ms (a swung hit before the beat) and
  `whole_beats` drops the half beats that the model adds here and there. When a passage has two tempos,
  `Pair.study` looks at the 26 s next to the change only.
- **Drums on the same spot**: `fx.warp` puts all slices with the same hit in them where the map says (it
  used to be up to 12 ms late), and `drum_lag` lines the drums of B up with those of A once both are
  split, because each grid follows its full mix. Measured on real pairs: 8 to 15 ms apart before, 0 to 5 after.
- **Dynamic Length** (`Pair.dynamic`, `mixer._fitting`, `_rank`, `_Bars`, since a1.05): the listener asked whether the random length of
  a1.01 looked for the best one, and wanted that instead. Without it a mix is as long as `max_blend` and the head start
  allow. With it, `_rank` puts all lengths of 4 to 24 bars in order and the layouts take the first that they can pay for. A length
  counts for more when a lot of the new song comes in (`comes`: drums, bass, voice, melody, by how clearly each is heard) at the bar
  where it takes over (`Layout.goal`), when the old beat carries a thin start up to there (`stands`), and when no thin
  bars are left alone after it. How long both go on after that depends on chords, on how alike the beats are, and on whether both sing.
  A's own recording ends at `goal` at the latest, so the styles that cut the old beat do it there. Without stems, three
  bands stand in for the parts. Not touched: drop to drop, and songs without a shared beat. Measured on 2,500 pairs of 90 songs at 40 s:
  65% end where something comes in (41% with the longest that fits), 6% leave 4 s or more of a thin start alone (12%), and
  songs whose chords clash get 24 s, those that fit 35. With the slider at 24 s there is little to choose from: 57% against
  38%. The weights were set by hand, looking at such maps of real songs. Nobody has heard it yet. The log says
  "the new one takes over at bar 8".
- **The voice where bars are repeated** (`_hit`: `sings`, `rung`, since a1.01): repeats leave the voice out, so it used
  to stop dead up to three times two bars before the new song. A listener gave such a wind-up 8 of 10: "the vocals
  cut out early". Now nothing is repeated under a voice that sings up to the bar line, unless the head start is
  below 53 s (`short`); EDM mode wants more, but that is no reason. Otherwise the last two beats go into an echo.
  Loop build is left as it was: one with two such bars repeated, 70 to 135 BPM, got 10 of 10. Measured on synthetic
  songs, not heard yet.
- **Held notes** (since a1.01): a listener heard "distortion in the piano towards the end" of a part swap whose old
  melody was looped, 70 to 65 BPM and two semitones down. Measured on a made-up piano, as what lies between its
  notes: overlap-add (`warp`) -27 dB, the phase vocoder (`warp_tonal`) -51 dB, so the bass part goes through the
  vocoder too where a melody is looped (`held` in `_outgoing`). And `fx.limit` followed each beat of a loud bass
  within 6 ms, -40 dB at worst; at 100 ms it is -54, for 0.3 to 0.9 dB less level in the loudest overlaps. Which of
  the two the listener heard is not known, because the audio was gone.
- **Dead rests** (`Desk._ring`): a loop of drums and bass has lost what the other parts played in its
  rests. Where 3% or more of the loop is dead silence (45 dB down, in steps of 50 ms) and the song had
  none, the loop goes through a 2.5 s room at 0.8. Measured on a real dubstep loop: rests at -58 dB before,
  -15 to -31 dB after, -10 to -19 dB in the song itself. Not heard yet.
- **Levels** (`_lift`, `_ride`, `arrival`): A's loop is lifted by up to 4 dB where it is thinner than the
  full song was, and comes down under a much quieter B. B's drums and bass take over at the first bar at
  which they are clearly bigger than the loop; A's hi-hats stay until the loop would have ended.
- **Moving on** (`Pair.leaving`, `Engine.skip`): the old song is cut short at `earliest`, so the mix
  starts where the listener is. A change already planned for the end of the song is planned again.
  Below `CUT` seconds of head start the old song plays to its end instead, which wins some back.
- **Listen first** (`Engine.whole`, `whole.py`): an engine of its own, with a `Record` in place of the
  `Timeline`. States: `recording` (silent), `planning`, `playing`. `route` picks the drops for all changes together, `mix_drops` and `_prepare` make
  the mixes. While the mix plays, what the player does is ignored. 16 bits per sample, 0.7 GB per hour,
  in memory only, 8 GB at most (`ROOM`, 11.5 hours; up to a1.00 it was four hours, which a listener who wanted to
  record all night would have met at 4 in the morning). A recording also ends when less than `KEEP_FREE` has been left for a minute (`Engine._full`). Up to a0.27
  a moment was enough: eleven test workers beside a real recording ended it after 31 minutes.
  The longest one so far (a1.01) ran 11 h 34 min and took 210 songs without a dropout. Segue grew by 7.4 GiB, of which
  7.3 were audio, on top of a constant 4.9; Chrome grew by 4.6 beside it. 4.7 GiB were free at the end, but Windows
  could promise only 2.2 more: programs reserve more than they use. So `_full` also looks at that since a1.02
  (`memory_to_give`, `KEEP_GIVE`), and `Status.room` tells the window how much longer a recording can get.
- **A mix that waits** (`ALONE`, `Engine.ready`, since a1.02): that recording was full at noon, and the mix began out loud
  in an empty home. When a recording ends by itself and nobody has used the PC for ten minutes, the mix is
  prepared and paused. *Play the mix* always plays. Tested with a simulated player only.
- **No audio on the disk**: moving long recordings there to save memory was considered for a1.02. The listener decided
  against it.
- **From the mix into live music** (`Engine._go_live`, `_rejoin`, `_join`, since a0.25): when what is left of the
  mix is worth one head start, not counting what planned overlaps still use up, the same engine drops `whole`,
  captures again behind the recording (`joint`) and asks the player to go on (`on_live`, `MediaSession.listen`).
  The last song is then mixed like any other. Cut off by *Play the mix*, it is captured until the player has
  stopped (`closing`), so it goes on where it was; `Follower.join` has the song reported again, and its time
  left tells whether it is the same place. A last song with less than 45 s recorded is planned live
  (`_hardly`). When nothing follows, the player is asked twice more, then the recording gets its end after all
  (`_round_off`). Until live music arrives, a player that is paused must not pause the mix (`_silent`). A
  playlist that is over tends to start its last song again, so the player is sent on once (`nudged`). Without
  `on_live` it is as before: `over`, and the window makes a new engine.
- **Music that stops while the head start fills** (`Engine._may_return`, `WAITS`, since a0.26): a listener picked
  another song 15 s after the start. The player was gone for 11 s, which `finish` took for the end of the
  queue: the 12 s that were stored were played, and 10 s of head start were left for good, too little for any
  mix. Now nothing is played or planned for 20 s after that; `Status.rest` counts them down in the window.
  Once music has been heard, an ending is played out at once as before.
- **A player that pauses by itself** (`Follower._by_itself`, `Engine.stall`, since a0.27): a listener saw both Apple
  Music and YouTube Music stop after about two to three hours with nobody at the PC. When a player pauses in
  the middle of a song and Windows has seen no mouse or keyboard for `AWAY` seconds, it is asked to go on, up to
  `PRESSES` times. Meanwhile the capture is closed and the head start plays on, so nothing is heard of it. A
  pause within `SETTLED` seconds after that is respected: it may come from headphones. Not covered: a stop
  between two songs, which looks like the end of the playlist, and a pause while the PC is used for
  something else. No mouse is moved, because a page only sees what happens inside it. The log says where in the
  song each stop was and how long nobody had been there.
- **The window** (`stage.py`, `decks.py`, since a1.00): the listener asked for two records that take turns and a
  glow over the whole window that goes with the beat of a mix, with the progress bar and the countdown kept. One
  canvas holds everything. Its pictures are painted ahead on a thread of their own (72 of each label), and a tick
  only swaps them: 1 ms, 40 times a second, less often beside a full-screen game, not at all when minimized. The
  glow is worked out when it is shown (`decks.Glow`), 20 times a second, which takes about 29% of one core during
  a mix. A thread that needs Python every 20 ms, as the sound does, was at worst 1.5 ms late then, and 0.6 ms
  without the window. `Splice.beats` has the beats of each mix, `Status.mixing` and `into` where it is, and
  `AudioIO.behind` how far the ears are behind the engine. The first glow flashed on each beat, in the colors of
  both covers. The listener found that too intense and asked for a steady one that fades through colors, one per
  beat: `decks.hue` and `rainbow`, six colors that look about equally bright, because a flash could harm people
  with epilepsy. Covers come from the media session and stay in memory. A browser first shows the one of the song
  before (`media.LOOKS`). Tests share one main window per process: Windows sometimes fails to load Tk a second
  time.
- **Settings while the music plays** (`App._apply`, `Engine.adjust`, `AudioIO.move`, since a1.04): Save used to make a new
  engine, which threw the head start away even for one ticked box, as the listener pointed out. Now nothing starts
  again. A longer head start needs a larger ring buffer: `Timeline.larger` makes a new one, because the planning thread reads
  the old one without the lock. Mixes planned with the old settings are planned again if they are far enough away
  (`_in_time`), also one that was being worked out (`wishes`). Drop to drop mixes stay, because the player has left the
  old song for them. Devices are changed one stream at a time, and a device that fails leaves the old one playing.
  `tests/test_live_settings.py`: 12 s after a Save the music is the same sample for sample, whatever was changed. On real
  devices (speakers there and back, the cable opened anew, one that does not exist) a change took 0.05 s, without a dropout.
- **Apps installed from Edge** (`media.WEB_APP`, since a1.04): Windows calls them after their website, such as
  `music.youtube.com-5929C7FA_…!App`, while their sound comes from `msedge` (Chrome's are called `Chrome._crx_…`). So Segue followed
  such a player only while it said that it played. At a pause or between two songs the sound was still metered for a moment, and
  Segue went on by ear: "Song 1" came up as the next song, *Play* and *Pause* had no player to reach, and a pause was taken
  for the end of the music, so the whole head start was played out. A listener saw all of that on a laptop. Now the
  name counts as Edge's, and a player whose name tells nothing is kept for 5 s. The form of the name comes from another
  project's notes, not from that laptop. `tests/test_edge_app.py` replays it: with the Edge name all three tests fail on a1.03.
- **Behind the end of the capture** (`Engine._cut_silence`, since a1.04): the same laptop showed "-3 s ahead of you". When the
  music stops, the silence at the end of the capture is cut off, and that also took the place where the mix into that
  "Song 1" was to go on. In the replay a1.03 ends at -2.7 s (`tests/test_behind.py`). The listener has since used the
  real Edge app with it, on that laptop, and it does well.
- **The mini player** (`stage.Mini`, `App.switch`, since a1.04, asked for by the listener): the same decks at half the size, in the
  same main window with another canvas, so there is one entry in the taskbar and `show_other_window` finds it. Its pictures are
  those of the window, made half as large on the painter's thread (`decks.half`). Only the stage that is seen gets
  `show` and `tick`; `follow` hands over where the records are. One line of text comes from what the window would say, and
  `App.trouble` sends the listener back to it when something is wrong. Its records cannot be clicked, because a
  click on the wrong one has cost a song before. It is not remembered: Segue always opens with the full window. A tick
  takes 1 ms, 2 to 3 ms during a mix. Since a1.05 a second line gives the kind of mix as soon as it is planned (`Mini.kind`), taken
  from the line under the big decks.
- **Play now** (`Engine.start_now`, `_afford`, since a1.02): with 240 s of head start the listener pressed Play during the
  wait and took it for broken, because only the full head start began the music. Now it starts with what is stored,
  3 s at least (`EARLY`). Mixes planned during the wait count on the whole head start (a real drain was 41 s), so
  those that would leave less than `LOW` are planned again if they are 20 s or more away. Below about 17 s
  nothing is mixed until a pause fills it up. Not used by a listener yet.
- **Clicks that were not meant** (since a1.01): a listener pressed play after a pause, and the old song was left early.
  The log had "moving on" but not why. While paused neither record turns, and a click on the wrong one, or anywhere on
  the far side of the crossfader, asked for the next song. Now both records play while paused, and the crossfader
  has to be pushed. The listener had used the Play button, which only plays (clicked in a hidden copy of a1.00): a
  request made while paused is kept, and Play carries it out. By the log it came in the seconds before. What was
  hit is not known. The log now says "asked to mix to the next song", by what, and whether that was while paused.
- **A window that stands still** (`stage.keep_awake`): Tk on Windows looks whether a message is there and then waits
  for it. When it has gone in between, all of Tk's timers wait until the next message, which took 40 s and more on
  a PC where nobody moved the mouse, while the music played on. A Windows timer that sends a message four times a
  second ends that: 0.3 s at most when Tk was put into that state on purpose, for good without it.
- **The log on sound** (`devices.Watch`, since a0.25): dropouts, music lost on the way in, a device that stops
  calling, and a line per hour and at the end. The callbacks only count; the feed thread writes. A log without
  "Segue closed" at the end means that Segue was ended from outside or crashed.
- **Listen first without EDM mode** (`sure` in `whole.route`, `whole.fit` and `mix_drops`, since a0.24): the
  listener wants a drop to drop mix there "when it fits, but only when it fits". Every song is studied for drops,
  in EDM mode or not. Both drops must rise by 10 dB, the new one must be about as strong, the tempos lie within
  10%, and the chords have to fit: 0.6 around the drops, where any two songs have 0.53 at the median, and 0.5
  in the passage that is mixed. Measured on 48 real songs: 2 to 6 such mixes per 30 changes among songs of
  about one tempo, hardly any in a mixed playlist (at 12 dB it was one in 60 changes at 140 BPM). Of 14 pairs
  that passed `fit`, `mix_drops` made 11 and refused 3 for their chords. None has been heard yet. The old song is past its middle and was heard for 90 s, the new one is entered before its middle.
  Everything else is an ordinary change. Album tracks without a gap are left alone.
  Since a0.27 the rhythm counts too (`drops.kicks`, `SURE_KICKS`), after a listener said of one from 140 to 136
  BPM that the drops "didnt work super well together". That a half-time drop met a kick on every beat there is a
  guess, because the audio was gone. On 48 real songs the rule refuses 69 of 380 pairs that passed before, such
  as dubstep into house. The log gives kicks, rise and chords of each such mix, to compare with what is heard.
- A new song's drop has to be about as strong as the old one's (`drops.weaker`). As long as only a quiet
  opening has been heard, the bass that joins the verse looks like a drop.
- **Drop to drop** (`Engine.hunt`, `drops.py`): on the button, or in EDM mode. A drop of this song is looked for
  near the end of the capture, `DROP_AWAY` or more ahead of the listener. Only then is the player asked for
  the next song, whose first drop must be captured before the listener is `DROP_LATE` from the old one.
  Otherwise `_give_up` hands over to an ordinary change, and the rest of the old song is lost.
  `Engine.edm` does it unasked, from the second drop of a song on. Each one costs the next song's intro,
  about 55 s of head start, so `DROP_LEAD` keeps songs from being cut for a drop that cannot be reached.
  Apple Music reports no genre and cannot jump inside a song (checked), so drops are found by ear only.
- **Countdown** (`Engine._countdown`, `ends_in`): the player's own clock says where the captured song ends,
  which the listener reaches one head start later. That is shown as "about", because the mix may hand over
  earlier or later. Once the change is planned, the numbers come from the splice itself and are exact.
- **A splice replaces a stretch of the timeline.** Outside it the listener hears the untouched
  capture, so the audio at both ends of a splice must match the original sample for sample. The
  tests check this for every style.
- **Two paths in `mixer.py`.** `_overlap`: tempos within 8% (`MAX_STRETCH`), or 26% with tempo ride
  (`MAX_RIDE`; 16% when songs are not split into parts), both songs on one beat grid, in the styles of
  `SUITS`. `_change`: everything else, as `_hit` (echo, build, riser, spin, brake, reverse, wind), `_wash` or
  `_freeze`. `_fade` is the last resort.
- **Twenty styles since a0.22**, fifteen of them on one beat. Seven are new there: `_dive` (the mirror of the
  filter sweep: A under a closing low-pass, B from the top), `_jet` (flanger), and five that do something to
  the old beat in the last bars before `Desk.moment` and cut it there (`OLD_BEAT`): `_gate`, `_half` (parts
  stretched to twice their length), `_breakdown` (beat and bass out, needs the stems), `_phone` (300 to
  3000 Hz) and `_scratch` (B's first beat, there and back). Without a shared beat: `reverse` (B's first beat
  as a backwards reverb into the bar line), `wind` (A's last bar speeds up, to B's tempo if that is within
  reach; `_faster` counts double time as the same pulse) and `_freeze` (A's last chord held by a phase
  vocoder, without the drums; it declines an ending that has faded away). `tests/test_ten.py` says what each
  must do. Settings lists them five across, or the window is too tall for a small laptop.
- **No old beat, no beat chop** (`Desk.old_beat`, `beats_match`, `BEAT_ONLY`, since a1.06): of a chop from "Invincible" to "Tie-Dye
  Sky" the listener said "it was just going super loud bass to silence back and forth": the old song had no beat at its end. The
  rule was one bar with drums less than 24 dB below the mix, and cost half a point. Now three of the last four bars before the new beat
  need drums within `BEAT` dB of the old song's fullest bar, or chop, swap and breakdown are out and the other `OLD_BEAT` styles lose half
  a point. The same goes when the melody is looped, because `_bed` then found no steady beat, as in that mix. A chop also needs both beats within `MATCH` dB in the bars that it cuts. On 32 real pairs old beats were at most 13 dB down
  (one at 19 without a loop) and endings without one 35 or more. That mix itself was not replayed. The log says
  "no beat left in the old song".
- **Endings that keep no time** (`Pair._listen_to_the_end`, `analysis.applause`, `Pair.keeps_time`, since a1.07): in one playlist
  "Take Five" ended on applause and a part swap "just kept playing distorted applause well into the intro", and the free piano at the end of
  "Bohemian Rhapsody" "sounded like a horror movie" under a low-pass dive. The grid is laid over the whole passage, and the beat model goes on
  counting through applause, so both were looped and stretched like a beat. Now noise at the end is told by the flatness of its spectrum (`NOISE`;
  at most 0.35 in the last seconds of 32 real songs, 0.5 and more in made-up applause), and the last `FREE` seconds are heard once more by themselves: with fewer than
  80% of those beats on the grid, and too few of them, nothing is laid over (31 of 32 made-up free pianos, one of 32 real endings). What
  comes after the music is kept out of overlaps (`music_only`), which costs its length in head start.
- **Songs that die away** (`Pair.entries`, `DYING`, `UNDER`, since a1.07): "it just kinda ended leaving mostly dead air". That was the other side of
  `LEFT_OUT`: endings are heard in full, also when that is 10 s of next to nothing. Now the new song comes in where the old one is 10 dB down, and the rest
  goes on under it for up to 5.6 s without its bass. Wind-up, backspin, tape stop and loop build are left out there. Without a beat in
  common only, and not while the head start is `short`. Made-up fade behind a real song: 9.5 s of near silence before, none after.
- **Freeze** (since a1.07): "sounded like one song ended and another began". It held the last 0.4 s, which is often only what rings on after
  the end: 23 to 55 dB below the song in 9 of 10 real songs cut dead. Now it holds the last piece that sounds all the way through, 5 dB below the song, and
  declines if there is none within `FAINT` dB.
- **Voices that never pause** (`Desk.singers`, `PAUSE`, since a1.07): of a riser "it cut the vocals of the first song abruptly and too soon". The voice
  went within 0.2 s at the softest beat, pause or not, and with a loop of the old beat it could even be booked to sing on past the bar at which everything of the
  old song stops. Now it stops at its last pause, or fades over a bar or so. All of this was measured, not heard yet.
- **Chords that clash** (`Desk.clash`): B's chords wait until A's are gone. With much head start A used to
  play as recorded for the whole overlap, so the styles in `WAITING` kept B silent until bar 18 of 24 and
  its first 31 s were lost; the listener called one of those "a bad mix". Since a0.23 A plays to its end, B
  comes in at most two bars before that, and only A's beat goes on (`_long_layout` with `limit`), as it
  always did at low head start. Without a beat to loop, the `WAITING` styles are left out, or get 4 bars.
- **Backspin in overlaps**: `_lay_over` drops `spin` where the bed is A's beat alone (a0.24). The listener called
  such a mix "close to perfect then it played the back swipe": what was spun back was a loop of drums and
  bass, under a new song that had played for bars. It stays where A itself still plays, and in `_hit`.
- **Where the new beat hits** (`Desk.moment`): at the usual head start B enters over a loop of A's beat, so
  styles differ in how that beat is handed over. `_echo`, `_build`, `_riser`, `_spin` and `_chop` do it at the
  bar where B's drums come in, or at the start of a phrase near the middle if B has had them all along.
- **No kind of mix twice in a row** (`Engine._near`, `mixer.COOL`, `whole.COOL_DROP`, `Settings.vary`, since a1.02): up to a1.01 only the
  two songs counted, as the listener had asked. In a mix of 210 songs, 24 of the first 151 changes were of the same
  kind as the one before: 16 drop to drop (once six in a row), 5 part swaps, 3 half-times. The listener then asked for a
  rule against that, and for a cooldown against two styles taking turns. The last style cannot be picked; one used 2, 3
  or 4 mixes ago scores 0.12, 0.06 or 0.03 less. On the 196 measured pairs in an order where like follows like,
  A-B-A-B came up in 3% of the changes without a rule, in 10% with the first rule alone, in 0.3% with both; the style
  picked scores 0.02 below the best on average. A mix that is planned again also looks at the one after it. Songs that
  were not mixed do not count. *Listen first* spreads its drop to drop mixes with that in view (`route`). In live EDM
  mode a song that came in on its drop is not searched for another one; the button still allows it. With no other style
  left there is a plain blend or crossfade, which is the only kind that can come twice. While the head start is `short`, the
  cooldown rests, because loop builds win the most back: without stems, seven songs then end up 2 to 5 s lower than
  before the rule (3 to 5 without that exception), with stems no lower at all. The log says `not parts 0.95 twice in a row`
  and `jet 0.90 less 0.12 for 2 mixes ago`. Not heard yet.
- **Drops with different rhythms in EDM mode** (`EDM_KICKS`, since a1.02): the limit on `kicks` used to hold without EDM mode only.
  In the 210-song mix, 11 of 51 drop to drop mixes had kicks more than 0.5 apart, which is the kind that the listener had
  said "didnt work super well together" (see a0.27). Nobody heard those 11. *Listen first* now takes another drop or an ordinary mix.
- **The same live** (`drops.rhythm`, `Engine._pair_up`, `DROP_TOLD`, since a1.03): the kicks of both drops must be within 0.5
  there too. If they are not, another drop of the old song that can still be reached is taken, or a later one of the new song
  while the head start allows the wait, or else an ordinary mix. `kicks` needs 20 beats: with 12, one good pair
  in nine would be refused (measured on 101 real drops), so the search waits up to 14 s of the new drop for them, but
  never past the last moment for the mix: on a slow PC the pause between two searches is long, and at first it was missed. On
  the *Drop to drop* button any two drops will do. The log gives the kicks of each mix and each refusal. Tested on synthetic
  songs only.
- **A song is heard to its end** (`Pair.ends`, `LEFT_OUT`, `Pair.worth`, since a1.03): of a loop build after a song with a soft
  ending the listener said "not even a mix, sounds like it missed the end". Without a shared beat, a song used to
  end where it falls 7 dB below itself, and its last two bars before that were played up to three times. Of 115 real
  songs, more than half do that over 4 s before they end, a quarter over 10 s. Now at most `LEFT_OUT` seconds are
  cut off, unless the head start is `short` or the listener wants to move on. Any end that can be played as it is comes
  before a repeat, three times in a row is only for a `short` head start, and `worth` lets the best style cost up to 8 s
  instead of falling back to one that suits less. On 29 real pairs: endings cut by more than 4 s from 3 of 16 to none, repeats
  from 4 to none, 4.3 s of head start per change instead of 4.0. Overlaps on a shared beat still
  begin where the old song goes soft. Measured, not heard yet.
- **Thin endings are not repeated** (`Pair.bare`, `THIN`, `repeats` in `_hit`, since a1.03): two bars with little more than a
  bassline were played three times, and "left the last mix sounding empty". Where the last bars are 6 dB thinner by ear than the
  song, they are played once. That is rare: 4% of 114 real songs end more than 8 dB thinner.
- **Loud new songs climb in** (`Desk.climb`, `BURSTS`, `CLIMB`, since a1.03): "a loud vocal synth that needed to be faded in
  rather than played all at once". What Telephone has done since a0.25 now goes for every style on a shared beat, for voice and
  melody each: from up to 15 dB below over up to 8 bars, but only when that part is about as loud as the old song where
  it enters. On 11 real pairs that was so for a voice in 5, by 8 to 15 dB, and for a melody in one; style and layout stayed
  the same in all 11. The log says "new voice climbs 11 dB". Not heard yet: if first lines get lost, raise `BURSTS`.
- **Choppy songs** (`analysis.choppiness`, trait `choppy`, since a1.03): the listener liked a beat chop "a lot for a stuttery song".
  Counted are sudden stops of melody and voice away from the beat, and short pieces heard three times in a row. Stops on the
  beat are the pumping of house and do not count. Of 135 stretches of 70 real songs, 8% are above 0.6, such as glitch hop. With
  those measured values spread over the 196 pairs, beat chops win 44% of the pairs above 0.5 instead of 7%, and
  8% of all others as before. The log says "old song choppy 0.62".
- **The choice of style is a set of hand-written scores** (`SUITS`), fed by what the models hear
  (`Desk.traits`: 0 to 1 each). It depends on the two songs, apart from the rule above. The listener wants variety,
  as from a real DJ. Up to a0.18 part swaps had a fixed score of 1.0 and
  won 82% of 96 real pairs. Now each style has a niche, and the start values in `SUITS` were fitted on real
  pairs, with both kinds of music counting the same. With fifteen styles: on 107 pairs of varied songs
  bass swaps lead with 17% and part swaps are 7%, on 89 pairs from a bass music station part swaps lead with
  25%; no style is above that, and all are used. `tests/real_traits.json` keeps the measured traits of those
  pairs (numbers only) so that a test can check this. After adding a trait or style, fit them again,
  also with `hit` at 0: *Listen first* has that in 4 of 10 overlaps, which gave flangers four of the first ten
  changes of a playlist up to a0.23. In a1.01 three were moved by what the listener praised: half-time goes more by the
  tempo gap (all three liked ones crossed 19% or more), a scratch now likes a new song that sings ("from no vocals to a
  vocal heavy track" was perfect, and singing used to count against it), and so does a loop build a little. Start
  values were refitted so that each style keeps its share: 6 of 196 real pairs change style. Of 20 praised overlaps
  none loses its style by what the log tells, four could, depending on how much the new song sings. Praised part
  swaps (nine) had tempo gaps of all sizes, so nothing was changed there, though the listener calls it the
  favorite: no style gets a bonus for being liked. It is
  not a trained model. The log says what came close (`Splice.note`). In `_change`, loop builds count for more when head start is short: they
  win the most back. Wash and backspin are scored from `LEVEL` in the same way (`_driven`: drums against
  the rest in A's last 12 s; `quiet`: a new song that starts too softly for a dead stop). The listener
  wants neither favored. On 164 real pairs without a shared beat, wash scores above backspin in 46%, and
  the three new styles there take about a tenth each.
- **Planning time.** A long overlap took 5 to 15 s to compute, now 3 to 6 s (the same six real changes: 41 s
  before, 23 s after). What was slow: `Beats.period` fitted a line on every call (now kept per grid),
  `_long_layout_for` ran beat by beat in Python, `fx.warp` and `fx.warp_tonal` padded and scanned the whole
  song for each piece (now only the stretch the map points at; the output is the same sample for sample),
  and `fx.sweep` filtered stretches where the filter was open (now left as captured, with a short fade
  where the two meet). What is left is mostly the stretching of four parts per song and the two models.
  The wait a listener sees is something else: 46 s of the next song must arrive before a long overlap
  can be planned (`Engine._window`). `Status.wait` says how much is missing, and the window shows it.
- **Stems.** Demucs gives drums, bass and vocals; "other" is the remainder, so the parts always add
  up to the input. If there is no time, the same effects work on the whole mix.

## Pitfalls already met

- The first a0.x versions crossfaded nearly everything because pairs over 8% apart in tempo had no
  other option. Watch the log for `fade` creeping back in.
- a0.5 kept 78 of 90 s of head start in reserve, so nearly every overlap was paid for by playing the
  next song's intro twice, sometimes alone, and slow songs had silence in the loop: its length was
  counted in the old song's tempo and ran past the captured audio.
- a0.7 looped up to 8 bars of the old song, played its last two bars up to 4 times, and after "Mix to
  next" jumped ahead inside it first. The listener heard the old song starting again.
- a0.8 mixed nothing at 30 to 35 s of head start: it planned too late, kept 8 s to compute and would not
  spend 2 s. Nothing mixed also meant nothing won back. Only a run of several songs shows this.
- a0.9 still left songs unmixed at about 31 s when the old one faded out and 2 s or more of silence
  followed. A silence uses up head start as well. Test with silences, not only with songs back to back.
- Up to a0.11, "Mix to next" for every new song took the head start from 90 to 9 s in 12 presses. Below
  about 17 s nothing can be mixed, and it does not come back by itself; Pause refills it.
- Demucs crashes on zero-length input. `Pair.split` and `Engine._separate_early` guard against it.
- Apple Music can hang while it loads a song and still say that it plays. Follow what can be heard on the
  cable, not what a player says about itself.
- Build-ups mislead the beat model: triplets in "Tsunami" gave 192 instead of 128 BPM at full confidence.
  The seconds after a drop are clear, so `drops._beats_near` takes the tempo from there.
- Browsers name another, paused tab for a moment while the next song loads, or take their player away
  for a second. Neither is a song.
- A planned mix can leave out the place where another one was planned. The engine drops that one, or the
  music would jump back to it.
- Browsers can set the clock of the next song before its title, show the page's address as the artist at
  first, and say "paused" while the next song loads. `Follower` allows for all three.
- Before anything plays, Apple Music reports a song called "Not Playing", without artist or length.
- Stretch drums, bass and vocals with `warp` (overlap-add) and "other" with `warp_tonal` (phase
  vocoder). Measured on real songs, drums stay within about 5 ms of the beat at the median.
- The basic beat detector, used without the AI model, is overconfident on music without a beat.
- `--torch-backend=auto` needs pytorch.org. PyPI's Windows build of PyTorch has no graphics support.
- `Segue.exe` must point the standard streams at NUL before starting Python, or it may not start.
- `tests/live_linux.py` runs the whole app in real time, but only on Linux with PulseAudio.

## Working here

- Wording in the window, asked for by the listener: title case for buttons, headings, names of settings and effects, and short
  lines such as the countdown (`ui.titled` does that for what a mix is made of). Ordinary sentences are for explanations,
  hints and warnings only. A switch in Settings has a short name and a line that explains it (`ui.SWITCHES`).
- The repository is public. Keep names, email addresses, local paths and logs out of it.
- Say plainly what was tested, and what was only measured rather than heard.
- Audio stays on this PC: nothing captured is written to disk or uploaded.
