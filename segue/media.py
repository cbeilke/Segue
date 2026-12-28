"""Follows and controls the app that plays into the cable through the Windows media session, the same
system service that drives the volume flyout and the media keys. Apps that do not take part in it are
followed by ear."""
import asyncio
import ctypes
import logging
import re
import threading
import time

from . import cable, covers

log = logging.getLogger("segue")
PLAYING, PAUSED = 4, 5
PLAYERS = ("applemusic", "appleinc.apple", "itunes")
# Programs whose name is part of the name that Windows gives their player
KNOWN = PLAYERS + ("chrome", "msedge", "firefox", "brave", "opera", "vivaldi", "spotify", "tidal")
HASHES = {"308046b0af4a39cb": "firefox"}
# An app that was installed from Edge is called after its website, such as music.youtube.com-5929C7FA_a7c0dqx4dpjha!App
WEB_APP = re.compile(r"((?:[\w-]+\.)+[a-z]{2,})-\w+!app", re.I)
# What a browser shows as the artist until the page has said what is playing
PAGE = re.compile(r"(https?://)?([\w-]+\.)+(com|net|org|tv|fm|io|app)/?", re.I)
GAP, SHORTEST = 1.0, 45.0  # without titles: silence between two songs, and the least from one to the next

AWAY = 300        # seconds without mouse or keyboard after which a pause was not made by a person here
LOOKS = 1, 4, 12  # seconds into a song at which its cover is asked for: browsers show the one before at first
PRESSES = 3       # how often a player that paused by itself is asked to go on, five seconds apart
SETTLED = 60      # one that pauses again within this many seconds is left alone


def untouched():
    """Seconds since the mouse or the keyboard of this PC was last used, 0 when Windows does not say."""
    class Last(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint), ("at", ctypes.c_uint)]
    try:
        last = Last(ctypes.sizeof(Last))
        if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(last)):
            return 0.0
        return ((ctypes.windll.kernel32.GetTickCount() - last.at) & 0xFFFFFFFF) / 1000  # it wraps around
    except (AttributeError, OSError):
        return 0.0


def _plain(name):
    name = re.sub(r"[^a-z0-9]", "", name.lower())
    return next((v for k, v in HASHES.items() if k in name), name)


def plays_into(app, programs):
    """Whether the player with this name is one of the programs; None when its name does not tell."""
    name = _plain(app) + ("msedge" if WEB_APP.fullmatch(app) else "")
    if any(len(_plain(p)) > 2 and _plain(p) in name for p in programs):
        return True
    return False if any(_plain(k) in name for k in KNOWN) else None


def choose(players, programs, current=""):
    """Which player to follow. players: {name: status}. programs: {program: heard} for all that use
    the cable, None when that is not known. "" when no player fits."""
    old = current if current in players else ""
    music = next((a for a in players if any(p in a.lower() for p in PLAYERS)), "")
    if programs is None:
        going = [a for a in (old, music, *players) if a and players[a] == PLAYING]
        return (going or [old or music])[0]
    loud = [p for p, heard in programs.items() if heard]
    if loud:
        for sure in (True, None):
            fit = [a for a in (old, *players) if a and plays_into(a, loud) is sure and
                   (sure or players[a] == PLAYING)]
            if fit:
                return next((a for a in fit if players[a] == PLAYING), fit[0])
        return ""
    return old or ("" if current else music)  # nothing can be heard, such as between two songs


def name_of(app):
    """A player's name for people."""
    name = _plain(app)
    for key, text in (("youtubemusic", "YouTube Music"), ("cinhimbnkk", "YouTube Music"),
                      ("musicyoutubecom", "YouTube Music"),
                      ("chrome", "Chrome"), ("msedge", "Edge"), ("firefox", "Firefox"),
                      ("applemusic", "Apple Music"), ("spotify", "Spotify"), ("itunes", "iTunes")):
        if key in name:
            return text
    if WEB_APP.fullmatch(app):
        return WEB_APP.fullmatch(app)[1]
    return app.split("!")[0].split("_")[0].split(".")[-1].capitalize()


def split_artist(artist, album):
    """Apple Music reports "Artist — Album" in the artist field and leaves the album empty."""
    if not album and " — " in artist:
        artist, album = artist.rsplit(" — ", 1)
    return artist.strip(), album.strip()


class Follower:
    """Turns a stream of media-session snapshots into engine calls. No Windows code in here."""

    def __init__(self, engine, keep=False):
        self.e = engine
        self.keep = keep         # ask a player that pauses by itself to go on
        self.nobody = lambda: 0.0    # seconds since somebody has used the PC
        self.go_on = lambda: None    # presses play in the player
        self.asking = None       # (since when it is asked to go on, how often it was)
        self.again = None        # when it last did
        self.song = None
        self.playing = None
        self.left_at = None      # (seconds left in the song, when that was observed)
        self.pause_seen = None
        self.expect_until = 0    # ignore the echo of our own play/pause commands until then
        self.clock = None        # (position, length, when) as last seen
        self.before = None       # (seconds that were left when the clock jumped, when)
        self.page_at = None      # since when a browser shows only the name of the page
        self.count, self.gap, self.began = 0, True, None  # for apps that report nothing
        self.joining = False     # a recorded mix is about to end, and the next song is not known yet

    def expect(self, playing, now):
        self.playing, self.pause_seen, self.expect_until = playing, None, now + 2.0
        self.asking = None

    def join(self):
        """What plays from now on follows a recorded mix. The song is reported again, once it plays."""
        self.left_at = self.clock = self.before = self.page_at = self.pause_seen = self.asking = None
        self.song, self.joining = None, True
        self.gap, self.began = True, None

    def switch(self):
        """Another app is followed from now on. What was known about the time left is of no use."""
        self.left_at = self.clock = self.before = self.page_at = self.pause_seen = self.asking = None
        self.expect_until, self.gap = 0, True

    def _left(self, now):
        """Seconds that were left of the song. Browsers may set the clock of the next song before they
        give its title, so what counts is the time left before the clock jumped."""
        if self.before and now - self.before[1] < 5:
            return self.before[0]
        return self.left_at[0] - (now - self.left_at[1]) if self.left_at else None

    def _watch_clock(self, now, position, end):
        if self.clock:
            at, length, seen = self.clock
            jumped = position < min(5, at - 5) or abs(end - length) > 1
            if jumped and self.left_at:
                self.before = self.left_at[0] - (now - self.left_at[1]), now
        self.clock = position, end, now
        self.left_at = end - position, now
        if not self.before or now - self.before[1] > 5:  # else it may be the clock of the next song
            self.e.ends_in(max(0, end - position))

    def gone(self):
        """The player that is followed is not there. Browsers take theirs away for a moment between two
        songs, so nothing is made of that until it has been silent for a while."""
        quiet = self.e.quiet_for()
        self.gap = self.gap or quiet >= GAP
        if self.playing and (quiet >= 3 or self.asking):
            self.playing, self.asking = False, None
            log.info("the music app is gone")
            self.e.finish()

    def by_ear(self, now, program, loud):
        """An app plays into the cable that tells Windows nothing. A silence is taken for the end of
        a song."""
        quiet = self.e.quiet_for()
        if loud and self.playing is not True:
            self.playing = True
            self.e.resume()
        elif self.playing and not loud and quiet >= 3:
            self.playing = False
            self.e.finish()
        if quiet >= GAP:
            self.gap = True
        elif self.gap and self.playing and quiet < 0.5 and (loud or not self.joining):
            self.gap = self.joining = False
            if self.began is None or now - self.began >= SHORTEST:
                self.count, self.began = self.count + 1, now
                self.song = f"Song {self.count}", program
                self.e.track(*self.song)

    def _where(self):
        """For the log: where in the song the music stopped, and whether somebody was there."""
        text = ""
        if self.clock:
            at, length, seen = self.clock
            text = f", {min(length, at + max(0, (self.pause_seen or seen) - seen)):.0f} s into a song of {length:.0f} s"
        away = self.nobody()
        return text + (f", nobody at the PC for {away / 60:.0f} min" if away >= 60 else "")

    def _by_itself(self, now):
        """Music services pause when they have seen nobody for some hours. A pause that nobody at the PC
        can have made is taken for one of those, and the player is asked to go on."""
        if not self.keep or self.nobody() < AWAY:
            return False
        if self.again is not None and now - self.again < SETTLED:
            log.info("the music paused once more, so it is left alone")
            return False
        if not self.e.stall():
            return False
        log.info("the music paused by itself%s: asking it to go on", self._where())
        self.asking = now, 1
        self.go_on()
        return True

    def _wait_for_it(self, now, status):
        """The player was asked to go on after it had paused by itself."""
        since, times = self.asking
        if status == PLAYING:
            log.info("the music goes on after %.0f s", now - since)
            self.asking, self.again, self.pause_seen = None, now, None
        elif self.nobody() < AWAY or times >= PRESSES and now - since >= 5 * times:
            log.info("the music stays paused")
            self.asking, self.playing = None, False
            self.e.pause()
        elif now - since >= 5 * times:
            self.asking = since, times + 1
            self.go_on()

    def update(self, now, title, artist, album, status, position=0.0, end=0.0):
        """position is already extrapolated to `now`; end is 0 when the player does not report it."""
        artist, album = split_artist(artist, album)
        if not artist and end <= 0:
            title = ""  # Apple Music's "Not Playing", which is not a song
        if title and PAGE.fullmatch(artist):
            self.page_at = self.page_at or now
            if now - self.page_at < 3:
                title = ""  # the real title is about to follow
        else:
            self.page_at = None
        if (self.song or self.joining) and status != PLAYING:
            title = ""  # browsers show another, paused tab for a moment while the next song loads
        if title and (title, artist) != self.song:
            skipped = finished = False  # neither when the time left is not known
            left = self._left(now)
            if self.song and left is not None and self.playing:
                skipped = left > 8
                finished = not skipped
            self.song, self.left_at, self.before, self.clock = (title, artist), None, None, None
            more = dict(left=end - position if end > 0 else None) if self.joining else {}
            self.joining = False
            self.e.track(title, artist, album, skipped=skipped, finished=finished, **more)
        elif end > 0 and status == PLAYING:
            self._watch_clock(now, position, end)

        if now < self.expect_until:
            return
        if self.asking:
            self._wait_for_it(now, status)
        elif status == PLAYING:
            self.pause_seen = None
            if self.playing is not True:
                if self.playing is False:
                    log.info("the music plays again")
                self.playing = True
                self.e.resume()
        elif self.playing:
            # Players blink through "paused" while changing songs, so wait a moment.
            # Browsers stay there until the next song has loaded.
            left = self._left(self.pause_seen or now)
            over = left is not None and left < 3 and not self.e.asked_at
            if self.pause_seen is None:
                self.pause_seen = now
            elif now - self.pause_seen >= (5 if over else 0.5):
                heard = self.e.quiet_for() < 1.6
                if status == PAUSED and not over and (heard or (left or 0) > 10) and self._by_itself(now):
                    return
                self.playing = False
                if status == PAUSED and (self.e.asked_at or heard):
                    log.info("the music was paused%s", self._where())
                    self.e.pause()   # paused mid-song: stop straight away, keep what is stored
                else:
                    log.info("the music has stopped%s", self._where())
                    self.e.finish()  # the queue ran out: let the stored audio play to the end


class MediaSession(threading.Thread):
    """Polls Windows five times a second. Event callbacks exist but can be dropped or doubled."""

    def __init__(self, follower):
        super().__init__(daemon=True, name="media")
        self.f = follower
        self.f.nobody, self.f.go_on = untouched, lambda: self._command("try_play_async")
        self.loop = asyncio.new_event_loop()
        self.session = None
        self.running = True
        self.app = ""
        self.error = ""
        self.others = []
        self.elsewhere = ""    # an app that plays, but not into the cable
        self.wanted = None     # (another app to follow, since when)
        self.programs, self.asked = None, 0.0
        self.proven = ""       # the followed app, once it has been heard through the cable
        self.covers = {}       # (title, artist): picture, for the window
        self.looked = None, 0.0, 0     # the song whose cover is looked for, since when, and how often
        self.picture = b""     # the last one, as the player gave it

    def run(self):
        try:
            from winrt.runtime import ApartmentType, init_apartment
            init_apartment(ApartmentType.MULTI_THREADED)
        except Exception as e:
            self.error = f"Windows media controls are not available: {e}"
            log.warning(self.error)
            return
        try:
            self.loop.run_until_complete(self._poll())
        finally:
            self.loop.close()

    def stop(self):
        """Stop following. The thread ends at its next poll."""
        self.running = False

    async def _poll(self):
        from winrt.windows.media.control import \
            GlobalSystemMediaTransportControlsSessionManager as Manager
        manager = None
        while self.running:
            try:
                manager = manager or await Manager.request_async()
                sessions = list(manager.get_sessions())
                names = [s.source_app_user_model_id for s in sessions]
                self.others = names
                now = time.monotonic()
                players = {}  # one name can have several, so the one that plays counts
                for s, n in zip(sessions, names):
                    status = int(s.get_playback_info().playback_status)
                    if n not in players or status == PLAYING:
                        players[n] = status, s
                app = self._follow(now, {n: status for n, (status, _) in players.items()})
                self.session = players[app][1] if app in players else None
                if self.session:
                    await self._snapshot(self.session, now)
                elif app in (self.programs or {}):
                    self.f.by_ear(now, app, self.programs[app])
                elif app:
                    self.f.gone()
                else:
                    self.f.update(now, "", "", "", 0)
                self.error = ""
            except Exception as e:
                self.error = f"Lost contact with the music app: {e}"
                log.debug("media poll", exc_info=True)
                manager = None
                await asyncio.sleep(1)
            await asyncio.sleep(0.2)

    def _follow(self, now, players):
        """The app to follow: a player, or the name of a program that Windows has no player for."""
        if now - self.asked >= (0.15 if self.app and self.app not in players else 0.4):
            self.programs, self.asked = cable.programs(), now
        loud = [p for p, heard in (self.programs or {}).items() if heard]
        app = choose(players, self.programs, self.app)
        if not app:
            app = self.app if self.app in loud or not loud else loud[0]
        if app == self.app and loud:
            self.proven = app
        if app != self.app:
            # A player that says it plays gets time to be heard again: it may be between two songs.
            # So does one that is not there for a moment, before its sound is followed by ear. And so does one that
            # has paused, if its name does not tell whether what is still heard comes from it.
            if self.wanted is None or self.wanted[0] != app:
                self.wanted = app, now
            between = players.get(self.app) == PLAYING and self.app == self.proven
            lost = self.app and app not in players and \
                (self.app not in players or plays_into(self.app, loud) is None)
            if now - self.wanted[1] < (5 if lost else 2 if between else 0):
                return self.app
            log.info("following %s", name_of(app) if app else "nothing")
            if self.app:
                self.f.switch()
            self.app = app
        self.wanted = None
        away = [a for a, status in players.items() if status == PLAYING and a != app and
                plays_into(a, self.programs or {}) is False]
        self.elsewhere = name_of(away[0]) if away and self.programs is not None else ""
        return app

    async def _snapshot(self, s, now):
        props = await s.try_get_media_properties_async()
        status = int(s.get_playback_info().playback_status)
        t = s.get_timeline_properties()
        end = pos = 0.0
        if t is not None:
            end, pos = t.end_time.total_seconds(), t.position.total_seconds()
            if status == PLAYING and end > 0:
                age = time.time() - t.last_updated_time.timestamp()
                if 0 < age < end:
                    pos += age
        if props is not None:
            self.f.update(now, props.title or "", props.artist or "", props.album_title or "",
                          status, pos, end)
            if self.f.song and props.title == self.f.song[0]:
                await self._look(self.f.song, props, now)

    async def _look(self, song, props, now):
        """Get the cover of the song that plays."""
        if song != self.looked[0]:
            self.looked = song, now, 0
        _, since, times = self.looked
        if times >= len(LOOKS) or now - since < LOOKS[times]:
            return
        self.looked = song, since, times + 1
        try:
            data = await asyncio.wait_for(self._read(props.thumbnail), 2) if props.thumbnail else b""
        except Exception as e:
            log.debug("cover: %s", e)
            return
        if not data or data == self.picture and (times == 0 or song in self.covers):
            return                     # none, or still that of the song before
        picture = covers.decode(data)
        if picture is not None:
            self.picture = data
            self.covers.pop(song, None)
            self.covers[song] = picture
            while len(self.covers) > 400:
                self.covers.pop(next(iter(self.covers)))

    @staticmethod
    async def _read(thumbnail):
        from winrt.windows.storage.streams import Buffer, InputStreamOptions
        stream = await thumbnail.open_read_async()
        if not 0 < stream.size < 8_000_000:
            return b""
        buffer = Buffer(stream.size)
        await stream.read_async(buffer, stream.size, InputStreamOptions.READ_AHEAD)
        return bytes(memoryview(buffer)[:buffer.length])

    def cover(self, song):
        """The picture of a song by (title, artist), or None."""
        return self.covers.get(song)

    def _command(self, name):
        s = self.session
        if s is not None and self.loop.is_running():
            async def go():
                try:
                    if await getattr(s, name)() is False:
                        log.info("the music app did not follow %s", name)
                except Exception as e:
                    log.warning("%s failed: %s", name, e)
            asyncio.run_coroutine_threadsafe(go(), self.loop)
        else:
            log.info("no music app to ask for %s", name)

    def play(self):
        self.f.expect(True, time.monotonic())
        self._command("try_play_async")

    def listen(self):
        """Go on, so that live music follows a recorded mix."""
        self.f.join()
        self.play()

    def pause(self):
        self._command("try_pause_async")

    def next(self):
        self._command("try_skip_next_async")


