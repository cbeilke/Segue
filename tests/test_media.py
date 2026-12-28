import pytest

from segue.devices import is_cable, pick_devices
from segue import media
from segue.media import (PAUSED, PLAYING, Follower, MediaSession, choose, name_of, plays_into,
                         split_artist)


class Rec:
    def __init__(self):
        self.calls, self.quiet, self.asked_at, self.finished = [], 0.0, None, None
        self.left = None

    def track(self, title, artist="", album="", skipped=False, finished=False):
        self.finished = finished
        self.calls.append(("track", title, album, skipped))

    def quiet_for(self):
        return self.quiet

    def ends_in(self, seconds):
        self.left = seconds

    def __getattr__(self, name):
        if name in ("pause", "resume", "finish"):
            return lambda: self.calls.append((name,))
        raise AttributeError(name)


@pytest.fixture
def f():
    f = Follower(Rec())
    f.update(0, "A", "X — Album", "", PLAYING, 0, 200)
    f.e.calls.clear()
    return f


def play(f, start, end, title="A", status=PLAYING, length=200, begin=0):
    t = start
    while t < end:
        f.update(t, title, "X — Album", "", status, t - begin, length)
        t += 0.2


def test_artist_field_holds_album():
    assert split_artist("AC/DC — Back in Black", "") == ("AC/DC", "Back in Black")
    assert split_artist("A — B", "C") == ("A — B", "C")


def test_natural_song_change(f):
    play(f, 1, 199.5)
    play(f, 199.5, 202, "B", begin=199.5)
    assert f.e.calls == [("track", "B", "Album", False)] and f.e.finished


def test_song_change_by_the_listener(f):
    play(f, 1, 60)
    play(f, 60, 61, "B", begin=60)
    assert f.e.calls == [("track", "B", "Album", True)] and not f.e.finished


def test_time_left_is_passed_on(f):
    play(f, 1, 60)
    assert 140 < f.e.left < 141
    play(f, 60, 62, length=100, begin=60)      # a browser: the clock of the next song, before its title
    assert 140 < f.e.left < 141
    play(f, 62, 63, "B", length=100, begin=60)
    assert 97 < f.e.left < 98


def test_length_not_reported(f):
    play(f, 1, 60, length=0)
    play(f, 60, 61, "B", length=0)
    assert f.e.calls == [("track", "B", "Album", False)] and not f.e.finished


def test_blink_through_paused_is_ignored(f):
    play(f, 1, 50)
    f.update(50.0, "A", "X — Album", "", PAUSED)
    f.update(50.2, "A", "X — Album", "", PAUSED)
    play(f, 50.4, 52)
    assert f.e.calls == []


def test_pause_then_play(f):
    play(f, 1, 50)
    play(f, 50, 60, status=PAUSED)
    assert f.e.calls == [("pause",)]
    play(f, 60, 61)
    assert f.e.calls == [("pause",), ("resume",)]


def test_stop_requested_when_full_is_always_a_pause(f):
    play(f, 1, 50)
    f.e.quiet, f.e.asked_at = 3.0, 49.0    # stopped during a quiet passage
    play(f, 50, 52, status=PAUSED)
    assert f.e.calls == [("pause",)]


def test_end_of_queue_plays_out(f):
    play(f, 1, 50)
    f.e.quiet = 3.0
    play(f, 50, 52, status=PAUSED)
    assert f.e.calls == [("finish",)]


def test_player_closed(f):
    play(f, 1, 50)
    for i in range(10):
        f.update(50 + i * 0.2, "", "", "", 0)
    assert f.e.calls == [("finish",)]


def test_own_command_is_not_echoed(f):
    play(f, 1, 50)
    f.expect(False, 50)
    play(f, 50, 50.6)                      # still says playing for a moment
    play(f, 50.6, 60, status=PAUSED)
    assert f.e.calls == []
    f.expect(True, 60)
    play(f, 60, 60.6, status=PAUSED)
    play(f, 60.6, 65)
    assert f.e.calls == []


def test_never_plays_into_the_cable():
    ins = {"Microphone (USB)": 1, "CABLE Output (VB-Audio Virtual Cable)": 2}
    outs = {"CABLE Input (VB-Audio Virtual Cable)": 3, "Speakers (Realtek)": 4}
    cable = "CABLE Input (VB-Audio Virtual Cable)"
    want = ("CABLE Output (VB-Audio Virtual Cable)", "Speakers (Realtek)")
    assert pick_devices(ins, outs, default_out=cable) == want
    assert pick_devices(ins, outs, want_out=cable, default_out=cable) == want
    assert pick_devices({"Microphone (USB)": 1}, outs)[0] == ""
    assert not is_cable("Speakers (Realtek)")


def test_placeholder_is_not_a_song(f):
    """Apple Music calls itself "Not Playing", without artist or length, until something plays."""
    f.update(500, "Not Playing", "", "", PAUSED)
    f.update(500.2, "Not Playing", "", "", PLAYING)
    assert not [c for c in f.e.calls if c[0] == "track"]
    f.update(501, "Upload", "", "", PLAYING, 1, 200)  # a real song can lack an artist
    assert [c[1] for c in f.e.calls if c[0] == "track"] == ["Upload"]


# -- any app that plays into the cable ----------------------------------------------------------
APPLE = "AppleInc.AppleMusicWin_nzyj5cx40ttqa!App"
YT_APP = "com.squirrel.youtube_music_desktop_app.youtube-music-desktop-app"
YT_CHROME = "Chrome._crx_cinhimbnkkghhklpknlkffjgod"


@pytest.mark.parametrize("app,program,name", [
    (APPLE, "applemusic", "Apple Music"), ("Chrome", "chrome", "Chrome"),
    (YT_CHROME, "chrome", "YouTube Music"), (YT_APP, "youtube-music-desktop-app", "YouTube Music"),
    ("music.youtube.com-5929C7FA_a7c0dqx4dpjha!App", "msedge", "YouTube Music"),
    ("open.example.com-1A2B3C4D_a7c0dqx4dpjha!App", "msedge", "open.example.com"),
    ("MSEdge", "msedge", "Edge"), ("308046B0AF4A39CB", "firefox", "Firefox"),
    ("Spotify.exe", "spotify", "Spotify")])
def test_players_and_their_programs(app, program, name):
    assert plays_into(app, [program]) is True and name_of(app) == name
    assert plays_into(app, ["vlc"]) is (None if app == YT_APP else False)


def test_follows_what_the_cable_carries():
    both = {APPLE: PLAYING, "Chrome": PLAYING}
    assert choose(both, {"chrome": True}, APPLE) == "Chrome"      # Apple Music is stuck
    assert choose(both, {"applemusic": True}, APPLE) == APPLE     # a video plays on the speakers
    assert choose(both, {"applemusic": True, "chrome": True}, "Chrome") == "Chrome"
    assert choose(both, {"applemusic": True, "chrome": False}, "") == APPLE
    assert choose({"Chrome": PLAYING, YT_CHROME: PAUSED}, {"chrome": True}, "") == "Chrome"


def test_silence_keeps_the_player():
    both = {APPLE: PLAYING, "Chrome": PAUSED}
    assert choose(both, {}, "Chrome") == "Chrome"
    assert choose(both, {}, "") == APPLE
    assert choose({APPLE: PLAYING}, {}, "Chrome") == ""           # closed; not a reason to jump
    assert choose({"Chrome": PLAYING}, {}, "") == ""              # it plays on the speakers


def test_programs_without_a_player():
    assert choose({APPLE: PLAYING, "Chrome": PAUSED}, {"vlc": True}, APPLE) == ""
    assert choose({"Some.Player": PLAYING}, {"odd": True}, "") == "Some.Player"


def test_windows_does_not_say_who_uses_the_cable():
    assert choose({"Chrome": PLAYING, APPLE: PAUSED}, None, "") == "Chrome"
    assert choose({"Chrome": PLAYING, APPLE: PLAYING}, None, "") == APPLE
    assert choose({"Chrome": PAUSED, APPLE: PAUSED}, None, "Chrome") == "Chrome"
    assert choose({}, None, "Chrome") == ""


@pytest.fixture
def session(monkeypatch):
    m = MediaSession(Follower(Rec()))
    monkeypatch.setattr(media.cable, "programs", lambda: m.on_cable)
    m.on_cable = {}
    yield m
    m.loop.close()


def test_stuck_player_is_left_at_once(session):
    both = {APPLE: PLAYING, "Chrome": PLAYING}
    assert session._follow(1, both) == APPLE and session.elsewhere == "Chrome"
    session.on_cable = {"chrome": True}
    assert session._follow(2, both) == "Chrome" and session.elsewhere == "Apple Music"


def test_player_between_two_songs_is_kept(session):
    both = {APPLE: PLAYING, "Chrome": PLAYING}
    session.on_cable = {"applemusic": True}
    assert session._follow(1, both) == APPLE and session._follow(2, both) == APPLE
    session.on_cable = {"applemusic": False, "chrome": True}      # a short sound from the browser
    assert session._follow(3, both) == APPLE and session._follow(4, both) == APPLE
    session.on_cable = {"applemusic": True}
    assert session._follow(4.5, both) == APPLE
    session.on_cable = {"chrome": True}
    assert session._follow(5, both) == APPLE and session._follow(7.5, both) == "Chrome"


def test_program_without_a_player_is_followed(session):
    session.on_cable = {"vlc": True}
    assert session._follow(1, {APPLE: PAUSED}) == "vlc"
    session.on_cable = {}
    assert session._follow(2, {APPLE: PAUSED}) == "vlc"
    session.on_cable = {"applemusic": True}
    assert session._follow(3, {APPLE: PLAYING}) == APPLE


def test_browser_sets_the_clock_before_the_title(f):
    """Otherwise every change would look like a skip, and the old song would be cut short."""
    play(f, 1, 199.8)
    play(f, 199.8, 201, "A", begin=199.8, length=180)             # still the old title
    play(f, 201, 203, "B", begin=199.8, length=180)
    assert f.e.calls == [("track", "B", "Album", False)] and f.e.finished


def test_skip_in_a_browser_is_still_a_skip(f):
    play(f, 1, 60)
    play(f, 60, 61, "A", begin=60, length=180)
    play(f, 61, 63, "B", begin=60, length=180)
    assert f.e.calls == [("track", "B", "Album", True)]


def test_loading_the_next_song_is_not_a_pause(f):
    play(f, 1, 199.6)
    f.e.quiet = 1.0
    play(f, 199.6, 202.5, status=PAUSED, begin=2.5)
    play(f, 202.5, 204, "B", begin=202.5)
    assert f.e.calls == [("track", "B", "Album", False)]


def test_last_song_of_a_browser_plays_out(f):
    play(f, 1, 199.6)
    f.e.quiet = 3.0
    play(f, 199.6, 206, status=PAUSED)
    assert f.e.calls == [("finish",)]


def test_name_of_the_page_is_not_a_song(f):
    f.update(60, "YouTube Music", "music.youtube.com", "", PLAYING, 0, 100)
    f.update(61, "B", "will.i.am", "", PLAYING, 1, 100)
    assert [c[1] for c in f.e.calls] == ["B"]
    f.update(70, "Live stream", "www.example.com", "", PLAYING, 1, 100)
    f.update(74, "Live stream", "www.example.com", "", PLAYING, 5, 100)
    assert [c[1] for c in f.e.calls] == ["B", "Live stream"]      # a page that never says more


def test_songs_are_told_apart_by_ear():
    f = Follower(Rec())

    def hear(start, end, quiet=0.0, loud=True):
        t = start
        while t < end:
            f.e.quiet = quiet if quiet < 3 else 3.0
            f.by_ear(t, "vlc", loud)
            t += 0.2
    hear(0, 100)
    hear(100, 101, 1.4, False)
    hear(101, 120)
    hear(120, 121, 1.4, False)             # a break in the song: too soon for another one
    hear(121, 200)
    hear(200, 204, 3.0, False)
    assert f.e.calls == [("resume",), ("track", "Song 1", "", False), ("track", "Song 2", "", False),
                         ("finish",)]
    hear(300, 310)
    assert f.e.calls[4:] == [("resume",), ("track", "Song 3", "", False)]


def test_another_tab_that_shows_up_for_a_moment_is_not_the_next_song(f):
    """Seen live: Segue moved YouTube Music on, and Chrome named a paused video first."""
    play(f, 1, 60)
    f.update(60.0, "DJ set", "Someone", "", PAUSED, 1, 3646)
    f.update(60.2, "DJ set", "Someone", "", PAUSED, 1, 3646)
    play(f, 60.4, 62, "B", begin=60.3)
    assert f.e.calls == [("track", "B", "Album", True)]


def test_song_chosen_while_paused_counts_once_it_plays(f):
    play(f, 1, 60)
    play(f, 60, 65, status=PAUSED)
    play(f, 65, 68, "B", status=PAUSED, begin=65)
    assert f.e.calls == [("pause",)]
    play(f, 68, 70, "B", begin=68)
    assert [c[:2] for c in f.e.calls] == [("pause",), ("track", "B"), ("resume",)]


def test_player_that_vanishes_between_two_songs(session):
    """Seen live: Chrome took its player away for a second, and that second became a song."""
    session.on_cable = {"chrome": True}
    assert session._follow(1, {"Chrome": PLAYING}) == "Chrome"
    session.on_cable = {"chrome": False}
    assert session._follow(2, {}) == "Chrome"
    session.on_cable = {"chrome": True}
    assert session._follow(3, {}) == "Chrome" and session._follow(5, {}) == "Chrome"
    assert session._follow(5.5, {"Chrome": PLAYING}) == "Chrome"
    assert session._follow(6, {}) == "Chrome" and session._follow(12, {}) == "chrome"   # gone for good


def test_nothing_is_made_of_a_player_that_is_gone_for_a_moment(f):
    play(f, 1, 60)
    f.e.quiet = 1.0
    f.gone()
    assert f.e.calls == []
    play(f, 61, 62, "B", begin=61)
    assert f.e.calls == [("track", "B", "Album", True)]
    f.e.quiet = 3.0
    f.gone(), f.gone()
    assert f.e.calls[1:] == [("finish",)]
