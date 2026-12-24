import pytest

from segue.devices import is_cable, pick_devices
from segue.media import PAUSED, PLAYING, Follower, split_artist


class Rec:
    def __init__(self):
        self.calls, self.quiet, self.asked_at, self.finished = [], 0.0, None, None

    def track(self, title, artist="", album="", skipped=False, finished=False):
        self.finished = finished
        self.calls.append(("track", title, album, skipped))

    def quiet_for(self):
        return self.quiet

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
