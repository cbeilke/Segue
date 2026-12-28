# Segue a1.07 (alpha 35)

## The two-minute pitch

You know the moment. The song is great, everybody is in it, and then it ends. Two seconds of nothing, and
the next one starts from zero. Streaming gave us every song there is, and left a gap after each of them.

A DJ would never let that happen. A DJ hears the next record before you do, finds the spot where the two
belong together, and makes the change the best part of the night.

**Segue puts that DJ on your PC.** Play what you like in Apple Music, YouTube Music, Spotify or almost any other
music app on Windows. Segue listens a minute or more ahead of you. It finds the beat, the chords and the drops,
takes each song apart into drums, bass, vocals and the rest, and mixes it into the next one.

This is not a crossfade. There are twenty transitions, from a bass swap to a filter sweep to a scratch into the
first beat, and the two songs decide which one they get. The tempo glides from one to the other. You prepare no
playlist, load no files and learn no software.

Is it a dance music night? Segue can run the build-up of one song straight into the drop of the next. Do you
have a playlist ready? Let Segue *listen first*, and it plans the whole set, knowing every song in it.

And you can watch it work. Two records lie side by side. One turns while its song plays. The other waits with
the next song, starts to turn when the mix begins, and the whole window glows in a new color on every beat until
the change is done. Then the song after that lands on the free deck, and it goes on.

All of it happens on your own PC. There is no account, and no audio is saved or uploaded.

It is an alpha, so now and then it will surprise you. But press play once, let two songs meet, and the
silence between songs will never sound normal again.

![Two records on their decks during a mix. The one on the left is playing, the next one is coming in, and the window glows](docs/window.png)

## What it does

DJ-style transitions for Apple Music, YouTube Music, Spotify and other music apps on Windows. Segue
sits between the music app and your speakers. It listens a minute or more ahead of you, works out where
each song ends and the next begins, splits both into drums, bass, vocals and the rest, and mixes them.
Everything runs on your PC, and no audio is saved to disk or uploaded.

New here? [How to use Segue](docs/How%20to%20use%20Segue.pdf) is a five-page guide with every step, the
settings, and what to do when something does not work.

## Set up (once)

1. Download **Segue-a1.07-Setup.exe** from
   [Releases](https://github.com/cbeilke/Segue/releases) and run it. It needs no administrator
   rights. Windows may say it does not recognise the app, because the installer is not signed:
   choose *More info*, then *Run anyway*.
2. Install **VB-CABLE** (free) from https://vb-audio.com/Cable/ and restart the PC. It is a virtual
   sound device that carries your music to Segue and keeps it out of your speakers.
3. If Windows switched your default output to "CABLE Input", switch it back to your speakers.
4. Play a song in your music app. Then open Windows Settings > System > Sound > Volume mixer and set
   that app's **output device** to **CABLE Input**. The music goes silent, which is right.
5. In the music app's own settings, turn **Crossfade off**.
6. Open **Segue** from the Start menu. If something is wrong, **Check Segue setup** in the Start
   menu tests each part and says what to fix.

**Coming from a0.1 or a0.2?** Install the new Setup, check that it works, then delete the old Segue
folder. Your settings carry over. Do not run the old Uninstall.bat: it would delete those settings.

## Update and remove

- **Update**: in Segue, open Settings and choose *Check for Updates*. If there is a newer version,
  *Update Now* downloads it from GitHub, closes Segue, installs it and opens Segue again. Your
  settings are kept. If new packages cannot be downloaded, the old version stays.
- **From a0.3 or a0.4**, which have no such button: close Segue and run **Segue-a1.07-Patch.exe** from
  [Releases](https://github.com/cbeilke/Segue/releases). It is small, and only works where Segue is
  installed.
- **Remove**: Windows Settings > Apps > Installed apps > Segue > Uninstall. Then set the music
  app's output device back to Default, or it stays silent.

## Use

Open Segue, then play an album or playlist. After the head start, music begins. *Play Now* starts it
at once, with the seconds that are stored so far. The top right corner counts down what is left of the song and,
once the next mix is planned, when it starts.

The window shows two decks. The record of the song you hear turns, with its cover on the label, and the needle moves
inwards as the song goes on. The next song waits on the other deck. It starts to turn when the mix begins, and
until the mix is over the window glows and fades to another color with every beat. Then the song after that takes the
place of the old one. Click the record that turns to pause. Click the one that waits, or push the crossfader over
to it, for *Mix to Next*. While paused, a click on either record plays. The bottom line says what the thing under the mouse does.

*Mini Player* makes the window small: two small decks with the names of the songs, how much of the song is left, when the
next mix starts and which kind it will be, and a button to play or pause. It stays in front of other windows. *Full Window*
leads back. A click on its records does nothing, so that no song is left by mistake.

![The mini player: two small decks, a pause button between them, the time that is left, and the kind of mix](docs/mini.png)

Segue follows whichever app plays into the cable, so there is nothing to choose:
- **Apple Music, Spotify and the YouTube Music desktop app** each have their own output device. Spotify should work,
  but has not been tried yet.
- **A browser**, or a web app installed from one, has one output device for everything in it. All of its
  sound then goes through Segue, also videos and advertisements.
- **Apps that do not tell Windows what they play** are followed by ear: a silence of a second counts as
  the end of a song. They show up as "Song 1", "Song 2", and *Mix to Next* cannot move them on.
- A video or DJ set that is one long recording is played as it is. There is no change to mix.

- **Pause in Segue** silences the speakers but lets the music app play on until the head start is
  full, then stops it. Pausing in the music app, or with the media keys, stops it at once.
- **Mix to Next** moves on as soon as the next song can be mixed in, usually 25 to 40 seconds.
  Skipping in the music app does the same.
- **Drop to Drop** is for dance music. The build-up of this song runs into the drop of the next one,
  which lands on the beat where this song's own drop was due. Segue waits for a drop in this song, then
  moves the music app on and listens for the first drop of the next song. It needs a steady beat in both,
  tempos within 16%, and 80 seconds of head start. If it does not work out, the window says why and
  the songs are mixed the ordinary way. Press the button again to cancel.
- **EDM Mode** is a switch to turn on while you listen to dance music. Segue then mixes drop to drop by
  itself, whenever both songs have a drop and there is enough head start. You hear at least one full
  drop of each song first. Songs without a drop are mixed the ordinary way, and so is every song that has just come
  in on its drop, because no kind of mix comes twice in a row. A switch in Settings allows it. The two drops also have
  to go together: one with a kick on every beat is not mixed with one in half time. Segue then takes another drop of either
  song, or mixes them the ordinary way.
- **Listen First** records your playlist in silence, for up to eleven and a half hours, and then plays a mix of it.
  Because Segue knows every song by then, no drop comes too late, and it picks the drops that go together
  best. The mix starts when the playlist ends or when you press *Play the Mix*. If nobody has used the PC for ten
  minutes when the playlist ends, the mix waits until you press *Play*. With EDM Mode off, the
  songs are played whole, except where two of them clearly suit a drop to drop mix: strong drops in both,
  chords and rhythms that fit, tempos within 10%, and most of both songs still to be heard. An hour takes about 0.7 GB
  of memory, and a recording takes 8 GB at most. The window shows how much longer it can get. Nothing is written to
  disk, and closing Segue forgets it.
  Shortly before the mix ends, Segue starts your music app again and listens ahead, so that the last song
  is mixed into whatever plays next. A song that was cut off by *Play the Mix* goes on where it stopped.

A drop to drop mix leaves out the next song's intro, and that uses up about a minute of head start.
With 90 seconds there is enough for one. The ordinary changes after it win it back over about seven
songs, *Pause* does so at once, and a head start of up to 250 seconds in Settings leaves room for more of them.

## What it does at each change

Nearly all songs with a steady beat share one beat for a while: about 24 seconds, or as long as you set
in Settings. Within about 25% of each other (counting half and double time), the tempo glides from the
first song's to the second's. Further apart, the old song's drums play on alone and move to the new
tempo before the new song comes in. The styles are:

| Style | What you hear |
|---|---|
| Part Swap | The new song takes over the drums, then the bass, then melody and voice. The old singer's last words echo away |
| Filter Sweep | The old song thins out from below into reverb while the new one opens up |
| Bass Swap | Both beats run side by side. In the middle the lows drop out for one beat and come back as the new song's |
| Beat Chop | The beat is cut back and forth between the songs, in shorter and shorter turns, until the new one keeps it |
| Echo Out | The old song stops dead on a bar line and rings out over the new one |
| Loop Build | The old song is caught in a loop that shortens and climbs in pitch, then the new one drops |
| Riser | A filter and rising noise pull everything upwards, then the new beat drops |
| Backspin | The old record is spun back, and the new beat lands on the bar line |
| Low-Pass Dive | The old song sinks under a closing filter while the new one comes down from the top |
| Flanger | A jet-like sweep runs through the old song while it leaves |
| Gate | The old song is chopped into bursts that get shorter and faster, and the new beat lands in the gap |
| Half-Time | The old song drops to half speed for its last bars, then the new beat hits at full speed |
| Breakdown | The old beat and bass drop out and leave the melodies alone for a bar or two, then the new beat comes in with a crash |
| Telephone | The old song shrinks to the sound of a small radio, and the new beat opens everything up again |
| Scratch | The new song's first beat is scratched in by hand over the end of the old one, then let go |

Songs that cannot share a beat, mostly because one of them has no steady one, change on the bar line
with an effect across the join: **Echo Out** (timed to the new song), **Loop Build** (its tempo leads into the new song), **Reverb Wash** (the old song
dissolves into a long reverb and the new one rises out of it), **Riser**, **Backspin**, **Tape Stop**
(the old song slows down like a record being switched off), **Wind-Up** (it speeds up instead, towards a
faster song), **Reverse Swell** (the new song's first beat, played backwards, rises into the join), or
**Freeze** (the old song's last chord is held still while the new song begins underneath).

Two more work inside the others. **Key Shift** moves the old song by one or two semitones when that
makes the chords fit, and **Tempo Ride** allows the larger tempo differences.

Where the old song has no beat that could play on, the **new beat comes first**: the drums of the new
song start under the last bars of the old one, and the new song itself follows on that beat.

Segue picks the style that suits the two songs, but never the same one twice in a row. A style that was used two to
four mixes ago counts for a little less, so that two styles do not take turns. It goes by how alike their
beats are, how well their chords fit, how far apart the tempos are, and how the new song begins: with a
voice, a melody or its full beat, quietly or with force. Between songs without a shared beat, a hard-driving
ending is more likely to be spun back, and one of melodies and voices to dissolve. A plain crossfade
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

Changes apply while the music plays, and what is stored is kept. Mixes that are planned already are planned again, except
those that are about to start. A longer head start fills up when you press *Pause* in Segue.

- **Head Start**: 45 to 250 seconds. Move the slider, or type the number into the field beside it. Slower PCs need more
  to split songs in time.
- **Transition Length**: a slider from Short (about 8 seconds) through Medium (24) to Long (40). Long
  works best with a head start of 90 seconds or more.
- **Dynamic**, the button beside it, is *Dynamic Length*: Segue decides for each mix how long it is, from what it hears in the
  two songs. The mix lasts until the new song's beat, bass or voice comes in, longer when beats and chords go well
  together, and shorter when the chords clash or both songs sing. The slider then sets the longest mix you want, so
  leave it plenty of room. Songs that share no beat keep their short effects.
- **Stem Separation**: splits songs into drums, bass, voice and the rest. It uses the Demucs model,
  an 84 MB download the first time Segue opens.
- **Auto Resume**: some music services pause after hours without anyone at the PC. If nobody has used the mouse or
  keyboard for five minutes, Segue asks the app to go on, up to three times. If it pauses again within a minute, Segue leaves it alone.
- **Beat Glow**: the window glows during a mix and takes on a new color on every beat. The colors fade
  into each other and stay about equally bright, so nothing flashes. Switch it off if you want a plain window.
- **Mix Variety**: no kind of mix comes twice in a row. If you switch it off, only the two songs count,
  whatever was played before.
- **Effects**: untick any that you do not like. Rest the mouse on one to read what it does.
- **Updates**: Segue contacts GitHub only when you press *Check for Updates*.

Log: `%APPDATA%\Segue\segue.log`

## Versions

- **a1.07**: better changes from songs that end in an unusual way. Applause after a song, or an ending that is played freely
  without a steady beat, is no longer looped or stretched under the next song. When a song fades out for a long time, the next one
  comes in while there is still something to hear, instead of after a stretch of near silence. *Freeze* now holds a chord that
  you can hear; it often held the faint rest after the last note. A voice that never pauses fades out instead of being cut off.
- **a1.06**: *Beat Chop* needs a real beat in both songs, about equally strong. Before, it could cut back and forth between a
  big bass and next to nothing, when the old song's beat was already over. *Bass Swap* and *Breakdown* need an old beat
  too, and *Loop Build*, *Riser*, *Backspin*, *Gate*, *Half-Time*, *Telephone* and *Scratch* now give way to other
  styles when there is none. In Settings, each effect says what it does when the mouse rests on it.
- **a1.05**: *Dynamic Length* takes the place of *Random*. A mix used to be as long as the slider and the head start
  allowed, or as long as chance would have it. Now Segue can listen for the place where the new song takes over, and
  let the old one go there. If *Random* was on, *Dynamic* is on now, with the slider at Long. And the mini player shows the kind
  of mix that comes next, as soon as Segue has worked it out.
- **a1.04**: *Mini Player*, a small window with both decks, the names of the songs, the time that is left, the time to the
  next mix, and play and pause. It stays in front of other windows. The head start can also be typed as a number,
  and goes up to 250 seconds instead of 240. Saving the settings no longer starts the head start again: all of them
  apply while the music plays, also other devices and effects. Buttons and names are written alike everywhere, and four
  settings have shorter names: *Stem Separation*, *Auto Resume*, *Beat Glow* and *Mix Variety*.
  YouTube Music and other apps that were installed from Edge are followed like those from Chrome: no more "Song 1", *Play* and
  *Pause* reach them, and a pause no longer uses up the head start.
- **a1.03**: songs are heard to their end. Where two songs share no beat, eight seconds and more of a soft ending could be
  left out, and its last bars played three times. Now no more than about four seconds are left out, a bare ending is
  not repeated, and the style that suits the songs best may cost a few seconds more. A new song that starts with a loud voice or
  melody climbs in over several bars instead of being there at once, in all mixes on a shared beat. EDM Mode no longer
  mixes a drop with a kick on every beat with one in half time while you listen. And *Beat Chop* is picked more
  often when the old song is choppy itself.
- **a1.02**: *Play Now* starts the music before the head start is full. Before, *Play* did nothing until then.
  A *Listen First* mix that is done while nobody is at the PC waits for *Play*, and no longer starts out loud in an
  empty home. While recording, the window shows how much more there is room for. A recording also ends in time when
  other programs have reserved nearly all the memory without using it. No kind of mix comes twice in a row any more,
  drop to drop included, and one that was used lately is less likely to come back soon. Settings has a switch for it.
  In EDM Mode, *Listen First* no longer runs a drop with a kick on every beat into one in half time.
- **a1.01**: *Listen First* can record all night: up to 8 GB of memory, which is about eleven and a half hours.
  Before, the mix started by itself after four hours. *Random* beside the length slider gives every mix a length
  of its own. Where the last bars of a song are repeated, its voice no longer stops dead: it sings to the end
  when there is enough head start, and rings out in an echo when there is not. A piano or another held melody that
  plays on under a loud new song is cleaner. While paused, a click on either record plays, and the crossfader has
  to be pushed over, so neither skips a song by accident. Half-Time, Loop Build and Scratch are chosen a little
  differently, going by mixes that were praised.
- **a1.00**: a new window with two turning records, the song that plays and the one up next, with their covers. While
  they are mixed, the window glows and changes its color with the beat. The records and the crossfader can be used with the mouse.
  *Listen First* no longer ends a recording when the PC is short of memory for a moment only.
- **a0.27**: Segue presses play again when the music app pauses by itself in the middle of a song and nobody has
  used the PC for five minutes, as music services do after some hours. It can be switched off in Settings.
  *Listen First* no longer mixes drop to drop between songs with a kick on every beat and songs in half time.
- **a0.26**: when the music stops while Segue is still getting ahead, such as when you pick another song, Segue
  waits 20 seconds for it to go on and keeps filling the head start. Before, it played the few seconds it had
  at once, and the songs after that could not be mixed until you paused.
- **a0.25**: a *Listen First* mix goes on into live music without a gap. Segue starts the music app again one
  head start before the mix ends and mixes the last song into what plays next. Before, it went silent.
  The log now says why a recording or a mix ended, and reports dropouts and sound devices that stop working.
  With *Telephone*, a new song that starts loud climbs in over several bars instead of being there at once.
- **a0.24**: *Listen First* throws in a drop to drop mix by itself where two songs clearly suit it, with EDM
  mode off too. All other songs are still played whole. *Backspin* is no longer used where only the beat of the
  old song is left under the new one: the rewind was heard as a noise on top of it.
  *Flanger* is chosen less often in *Listen First*, where it had become the usual style for songs alike.
- **a0.23**: when the chords of two songs clash, the new song is heard almost from its start. Before, *Echo Out*,
  *Loop Build* and seven other styles could keep it silent for up to 30 seconds and then burst in.
- **a0.22**: ten more transition styles, which makes twenty: *Low-Pass Dive*, *Flanger*, *Gate*,
  *Half-Time*, *Breakdown*, *Telephone*, *Scratch*, *Reverse Swell*, *Wind-Up* and *Freeze*. Each can be
  switched off in Settings.
- **a0.21**: working out a transition takes about half as long. Under the next song's title the window
  now says when Segue is still listening to its start, which is most of the wait, and for how long.
  *Backspin* and *Reverb Wash* are on an equal footing where songs cannot share a beat: how much the
  drums carry the end of the old song, and how the new one begins, decides between them. A looped beat
  that would have dead silence between its hits rings on in a short room instead. Filter Sweeps leave
  the music untouched where the filter is open.
- **a0.20**: a countdown shows how much of the song is left and when the next mix starts.
- **a0.19**: four more transition styles, *Bass Swap*, *Beat Chop*, *Riser* and *Backspin*, and much more
  variety. Part Swaps used to make up about four out of five changes and are now about one in four, for
  songs that open with a melody or a voice. *Echo Out* and *Loop Build* are used in long transitions too, and
  bring in the new beat where the new song has it. A filter sweep no longer takes the old bass away
  before the new song has drums or bass of its own.
- **a0.18**: *Listen First* records a playlist and then mixes it with every song known. A bass line that
  joins a quiet verse is no longer taken for the drop of a new song.
- **a0.17**: drop to drop works with more songs: build-ups with triplets or without drums no longer hide
  the beat, and a drop that comes soon is used when the next song has already begun. A browser that names
  another tab, or nothing, between two songs no longer confuses Segue. A silence of more than eight
  seconds, such as while another playlist loads, is taken out also when the song before it has no beat.
- **a0.16**: works with any app that plays into the cable, such as YouTube Music, Spotify or a browser,
  and changes over when another one starts.
- **a0.15**: the drums of both songs meet more exactly: they could be about 15 ms apart. The new song's
  own beat takes over where it comes in, instead of being held back, and the old beat no longer sounds
  thin by itself or too loud under a quiet song. The beat is found in more songs, among them songs that
  change their tempo away from the transition.
- **a0.14**: the new song's beat can come in first, under the last bars of the old one. That needs no
  head start, so more songs are laid over each other instead of changed with an effect. The beat is found
  in more songs with a quiet intro, and more exactly. The head start sinks less over many songs, and
  EDM Mode fills it up again for the next drop to drop mix.
- **a0.13**: the *Drop to Drop* button and *EDM Mode*. The head start can be up to 240 seconds.
- **a0.12**: pressing *Mix to Next* again and again no longer uses up the head start, after which
  nothing was mixed any more.
- **a0.11**: the style depends on the two songs only, no longer on what was played before. That gives
  more part swaps, and filter sweeps where the chords of both songs fit well.
- **a0.10**: songs with a long silence between them are mixed too when little head start is left.
- **a0.9**: songs are still mixed when skipping has left little head start; a0.8 played most of them
  straight through at about 30 s. Longer overlaps where the old song has no beat to loop, and shorter
  build-ups in slow songs.
- **a0.8**: *Mix to Next* starts mixing from where you are, sooner, and repeats nothing of the old song.
  Elsewhere, only a few seconds of the old song's beat are looped, so it no longer sounds as if that
  song were starting again.
- **a0.7**: much longer transitions. The old song's beat plays on under the new song, which is heard
  once, from its start; it also covers fading endings and tempos that were too far apart before. A
  slider in Settings goes from Short to Long. *Mix to Next* no longer gets stuck when little head
  start is left, and that head start is won back by itself.
- **a0.6**: the next song is no longer heard starting twice. Segue uses its head start before it
  repeats anything, repeats only drums and bass of an intro, and no longer leaves silence in the
  repeat when the next song is slower.
- **a0.5**: updates from GitHub, in Settings. *Mix to Next* no longer gets stuck when it is pressed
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
`docs/guide.html` is the source of the guide.
`CLAUDE.md` holds the state of the project and its pitfalls.
Beats: [Beat This!](https://github.com/CPJKU/beat_this). Stems:
[Demucs](https://github.com/adefossez/demucs).
