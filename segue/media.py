"""Follows and controls the Apple Music app through the Windows media session, the same system
service that drives the volume flyout and the media keys."""
import asyncio
import logging
import threading
import time


log = logging.getLogger("segue")
PLAYING, PAUSED = 4, 5
PLAYERS = ("applemusic", "appleinc.apple", "itunes")


def split_artist(artist, album):
    """Apple Music reports "Artist — Album" in the artist field and leaves the album empty."""
    if not album and " — " in artist:
        artist, album = artist.rsplit(" — ", 1)
    return artist.strip(), album.strip()


class Follower:
    """Turns a stream of media-session snapshots into engine calls. No Windows code in here."""

    def __init__(self, engine):
        self.e = engine
        self.song = None
        self.playing = None
        self.left_at = None      # (seconds left in the song, when that was observed)
        self.pause_seen = None
        self.expect_until = 0    # ignore the echo of our own play/pause commands until then

    def expect(self, playing, now):
        self.playing, self.pause_seen, self.expect_until = playing, None, now + 2.0

    def update(self, now, title, artist, album, status, position=0.0, end=0.0):
        """position is already extrapolated to `now`; end is 0 when the player does not report it."""
        artist, album = split_artist(artist, album)
        if not artist and end <= 0:
            title = ""  # Apple Music's "Not Playing", which is not a song
        if title and (title, artist) != self.song:
            skipped = finished = False  # neither when the time left is not known
            if self.song and self.left_at and self.playing:
                left = self.left_at[0] - (now - self.left_at[1])
                skipped = left > 8
                finished = not skipped
            self.song, self.left_at = (title, artist), None
            self.e.track(title, artist, album, skipped=skipped, finished=finished)
        elif end > 0 and status == PLAYING:
            self.left_at = end - position, now

        if now < self.expect_until:
            return
        if status == PLAYING:
            self.pause_seen = None
            if self.playing is not True:
                self.playing = True
                self.e.resume()
        elif self.playing:
            # Players blink through "paused" while changing songs, so wait a moment.
            if self.pause_seen is None:
                self.pause_seen = now
            elif now - self.pause_seen >= 0.5:
                self.playing = False
                if status == PAUSED and (self.e.asked_at or self.e.quiet_for() < 1.6):
                    self.e.pause()   # paused mid-song: stop straight away, keep what is stored
                else:
                    self.e.finish()  # the queue ran out: let the stored audio play to the end


class MediaSession(threading.Thread):
    """Polls Windows five times a second. Event callbacks exist but can be dropped or doubled."""

    def __init__(self, follower):
        super().__init__(daemon=True, name="media")
        self.f = follower
        self.loop = asyncio.new_event_loop()
        self.session = None
        self.running = True
        self.app = ""
        self.error = ""
        self.others = []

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
                pick = [s for s, n in zip(sessions, names)
                        if any(p in n.lower() for p in PLAYERS)]
                self.session = pick[0] if pick else None
                now = time.monotonic()
                if self.session:
                    self.app = self.session.source_app_user_model_id
                    await self._snapshot(self.session, now)
                else:
                    self.f.update(now, "", "", "", 0)
                self.error = ""
            except Exception as e:
                self.error = f"Lost contact with Apple Music: {e}"
                log.debug("media poll", exc_info=True)
                manager = None
                await asyncio.sleep(1)
            await asyncio.sleep(0.2)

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

    def _command(self, name):
        s = self.session
        if s is not None and self.loop.is_running():
            async def go():
                try:
                    await getattr(s, name)()
                except Exception as e:
                    log.warning("%s failed: %s", name, e)
            asyncio.run_coroutine_threadsafe(go(), self.loop)

    def play(self):
        self.f.expect(True, time.monotonic())
        self._command("try_play_async")

    def pause(self):
        self._command("try_pause_async")

    def next(self):
        self._command("try_skip_next_async")


