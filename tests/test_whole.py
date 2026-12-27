"""Listening to everything first, and mixing it with every song known."""
from types import SimpleNamespace

import numpy as np
import pytest

from segue import SR, engine, whole
from segue.whole import Drop, Record, Song, route
from sim import Sim, ambient, edm, song
from test_engine import Drums


def test_record_keeps_everything_and_gives_it_back():
    rng, r = np.random.default_rng(1), Record()
    x = rng.uniform(-1, 1, (25 * SR + 7, 2)).astype(np.float32)
    for i in range(0, len(x), 4801):
        r.append(x[i:i + 4801])
    assert r.head == len(x) and r.tail == 0
    for a, b in ((0, 100), (9 * SR, 21 * SR), (len(x) - 50, len(x) + 50), (-20, 20)):
        y, lo, hi = r.get(a, b), max(a, 0), min(b, len(x))
        assert len(y) == b - a and np.abs(y[lo - a:hi - a] - x[lo:hi]).max() < 1e-4
        assert not y[:lo - a].any() and not y[hi - a:].any()
    r.forget(20 * SR + 5)
    assert r.tail == 20 * SR and len(r.blocks) == 1
    assert np.abs(r.get(21 * SR, 22 * SR) - x[21 * SR:22 * SR]).max() < 1e-4
    r.append(x[:SR])
    assert r.head == len(x) + SR and np.abs(r.get(len(x), r.head) - x[:SR]).max() < 1e-4


def test_record_drops_silence_and_fades():
    r = Record()
    r.append(np.full((12 * SR, 2), 0.5, np.float32))
    r.append(np.zeros((3 * SR, 2), np.float32))
    assert r.drop_trailing_silence(6, 0) == 3 * SR and r.head == 12 * SR
    r.fade_out(4)
    assert r.head == 12 * SR and np.abs(r.get(r.head - 10, r.head)).max() < 1e-3
    assert r.get(8 * SR - 9, 8 * SR).min() > 0.49


def drop(at, period=60 / 128, gain=15, power=(-10, -8), notes=None):
    return Drop(int(at * SR), gain, period, notes, power)


def songs(*drops, length=240):
    return [Song(i * length * SR, (i + 1) * length * SR,
                 [drop(i * length + d) for d in at]) for i, at in enumerate(drops)]


def test_route_hears_a_drop_of_each_song_before_it_leaves():
    s = songs((30, 90, 150, 210), (100, 200), (20, 60, 130))
    way = route(s, 0)
    assert None not in way
    at = 0
    for k, (old, new) in enumerate(way):
        assert old in s[k].drops and new in s[k + 1].drops
        assert (old.at - at) / SR >= whole.HEARD and old is not s[0].drops[0]
        at = new.at


def test_route_changes_ordinarily_where_drops_do_not_fit():
    s = songs((30, 90, 150), (100, 200), (60, 130))
    for d in s[1].drops:
        d.period = 60 / 95                                      # far from 128
    assert route(s, 0) == [None, None]
    s = songs((30, 90, 150), (), (60, 130))
    assert route(s, 0) == [None, None] and route([], 0) == []
    s = songs((30, 90, 150), (60, 150))
    for d in s[1].drops:
        d.power = (-19, -15)                                    # bass under a verse, not a drop
    assert route(s, 0) == [None]


def test_route_finds_another_way_when_a_pair_is_refused():
    s = songs((30, 90, 150), (60, 150))
    first = route(s, 0)[0]
    second = route(s, 0, refused={(first[0].at, first[1].at)})[0]
    assert second is not None and second != first
    late = route(s, 0, soonest=100 * SR)[0]
    assert late[0].at > 100 * SR


NOTES = 1 + np.cos(np.arange(12) * np.pi / 6)                   # no shift by two semitones makes up for six


def sure_pair(**new):
    """Two songs that go together drop to drop, after changes to the drops of the second one."""
    s = songs((50, 110, 200), (60, 180))
    for d in s[0].drops + s[1].drops:
        d.notes = NOTES
    for d in s[1].drops:
        for name, value in new.items():
            setattr(d, name, value)
    return s


def test_without_edm_mode_most_of_both_songs_is_heard():
    s = sure_pair()
    (old, new), = route(s, 0, sure=True)
    assert (old, new) == (s[0].drops[2], s[1].drops[0])         # past the middle, and before it
    assert route(sure_pair(), 130 * SR, sure=True) == [None]    # only 70 s of it would be heard
    s[0].drops.pop()
    assert route(s, 0, sure=True) == [None] and route(s, 0) != [None]


@pytest.mark.parametrize("new", [
    dict(period=60 / 145), dict(gain=9.5), dict(power=(-15.5, -8)), dict(power=(-10, -12.5)),
    dict(power=None), dict(notes=np.roll(NOTES, 6)), dict(notes=None)],
    ids=["tempo", "rise", "bass", "level", "unknown", "chords", "no notes"])
def test_without_edm_mode_drops_have_to_suit_both_songs(new):
    assert route(sure_pair(**new), 0, sure=True) == [None]
    assert route(sure_pair(**new), 0) != [None]                 # EDM mode takes what works


def test_without_edm_mode_an_album_without_gaps_is_left_alone():
    s = sure_pair()
    s[0].joined = True
    assert route(s, 0, sure=True) == [None] and route(s, 0) != [None]


class Whole(Sim):
    """Records the songs, then plays the mix."""

    def __init__(self, songs, **kw):
        super().__init__(Drums(), songs, lead=60, max_blend=40, whole=True, **kw)
        self.stopped = []
        self.e.on_filled = lambda: self.stopped.append(self.t)

    def record(self, until=None):
        while self.t < (until or len(self.src)):
            self.step()
        return self

    def mix(self, limit=3000):
        out = []
        for _ in range(limit * 10):
            out.append(self.e.read(self.block))
            self.e.tick()
            if self.e.over:
                break
        assert self.e.over
        return np.concatenate(out)


def test_playlist_is_recorded_in_silence_and_mixed_when_it_ends():
    made = [edm(bpm, times=2, seed=i, root=45) for i, bpm in enumerate((128, 126, 129))]
    s = Whole(made, edm=True, vary=False).record()
    assert not np.concatenate(s.out).any() and s.e.state == "recording" and not s.stopped
    while s.e.state == "recording":                             # nothing follows: it starts by itself
        s.e.feed(np.zeros((s.block, 2), np.float32))
        s.e.tick()
    assert s.stopped
    how = []
    tracks = list(s.e.tracks)
    y = s.mix()
    how = [t.how for t in tracks[1:]]
    assert all(h.startswith("Drop to drop") for h in how), how
    x = np.abs(y).max(1)
    quiet = x[:len(x) // SR * SR].reshape(-1, SR).max(1)
    assert (quiet[1:-3] > 0.01).all()                           # no holes
    assert len(y) < len(s.src)                                  # intros are left out


def test_mix_without_edm_mode_plays_whole_songs():
    s = Whole([song(120, bars=40), song(122, bars=40, seed=2), ambient(60)]).record()
    s.e.play_mix()
    tracks = list(s.e.tracks)
    y = s.mix()
    assert all(t.how and not t.dropped for t in tracks[1:]), [t.how for t in tracks]
    assert "straight" not in tracks[1].how
    assert len(y) > 0.6 * len(s.src)


def test_mix_without_edm_mode_throws_in_a_drop_where_it_fits():
    s = Whole([edm(128, times=3), edm(126, times=2, seed=1), song(100, bars=40, seed=2)]).record()
    s.e.play_mix()
    tracks = list(s.e.tracks)
    s.mix()
    assert tracks[1].how.startswith("Drop to drop") and tracks[1].dropped
    assert tracks[2].how and not tracks[2].dropped              # the next one has no drop


@pytest.mark.parametrize("other", [dict(bpm=145), dict(bpm=126, root=51)], ids=["tempo", "chords"])
def test_mix_without_edm_mode_leaves_other_drops_alone(other):
    s = Whole([edm(128, times=3), edm(times=2, seed=1, **other)]).record()
    s.e.play_mix()
    tracks = list(s.e.tracks)
    s.mix()
    assert tracks[0].drops and tracks[1].drops                  # both have some
    assert tracks[1].how and not tracks[1].dropped and "Drop" not in tracks[1].how


def test_mix_can_be_asked_for_in_the_middle_of_a_song():
    s = Whole([song(120, bars=40), song(122, bars=40, seed=2)])
    s.record(100 * SR)                                          # 19 s of the second song
    s.e.play_mix()
    assert len(s.e.tracks) == 1 and s.stopped and s.e.state == "planning"
    assert abs(len(s.mix()) - 80 * SR) < 3 * SR                 # the first one, to its own end
    s = Whole([song(120, bars=40), song(122, bars=40, seed=2)])
    s.record(150 * SR)
    s.e.play_mix()
    y = s.mix()
    assert np.abs(y[-SR:]).max() < 0.1 and s.e.status().songs == 2


def test_the_player_does_not_disturb_a_mix_that_plays():
    s = Whole([song(120, bars=40), song(122, bars=40, seed=2)]).record()
    s.e.play_mix()
    while s.e.state != "playing":
        s.e.tick()
    s.e.pause(), s.e.track("Another"), s.e.resume(), s.e.finish()
    s.e.feed(np.ones((SR, 2), np.float32))
    assert not s.e.paused and len(s.e.tracks) == 2
    assert s.e.read(SR * 5)[2 * SR:].any()
    s.e.hold()                                                  # the listener's own button
    assert s.e.paused and not s.e.read(SR).any()
    s.e.resume()
    assert s.e.paused                                           # that was the player
    s.e.resume(keep_ended=True)
    assert s.e.read(SR).any()


def test_mix_to_next_works_in_a_recorded_mix():
    s = Whole([edm(b, times=2, seed=b)[:2] for b in (128, 127, 126)], edm=True).record()
    s.e.play_mix()
    asked = []
    s.e.on_need_next = lambda: asked.append(1)
    for _ in range(300):
        s.e.read(s.block), s.e.tick()
    second = s.e.tracks[1]
    s.e.next()
    for _ in range(450):
        s.e.read(s.block), s.e.tick()
    assert s.e.status().now is second and not asked
    s.mix()


def test_song_that_was_skipped_at_once_is_left_out():
    s = Whole([song(120, bars=40), song(100, bars=4), song(122, bars=40, seed=2)])
    find = s.e.track
    s.e.track = lambda *a: find(*a, skipped=True)
    s.record().e.play_mix()
    s.e.tick()
    s.mix()
    assert s.e.status().songs == 2


def test_recording_ends_when_memory_runs_low(monkeypatch):
    s = Whole([song(120, bars=60)])
    s.record(10 * SR)
    monkeypatch.setattr(engine, "memory_left", lambda: 2e9)
    s.record(20 * SR)
    monkeypatch.setattr(engine, "memory_left", lambda: 9e9)     # another program needed it for a while only
    s.step()
    monkeypatch.setattr(engine, "memory_left", lambda: 2e9)
    s.record(80 * SR)
    assert s.e.state == "recording"
    s.record(82 * SR)
    assert s.e.state != "recording" and s.stopped               # but it has been low for a minute now
    s = Whole([song(120, bars=40)])
    s.record(30 * SR)
    monkeypatch.setattr(engine, "memory_left", lambda: 0.5e9)
    s.step()
    assert s.e.state != "recording" and s.stopped               # next to nothing is left
    assert whole.memory_left() is None or whole.memory_left() > 0
    assert whole.memory_to_give() is None or whole.memory_to_give() > 0


def test_recording_ends_when_windows_has_no_more_to_give(monkeypatch, caplog):
    """After a night there were 4.7 GB free, but Windows could promise only 2.2 GB more."""
    caplog.set_level("INFO")
    s = Whole([song(120, bars=60)])
    monkeypatch.setattr(engine, "memory_left", lambda: 5e9)
    monkeypatch.setattr(engine, "memory_to_give", lambda: 2.4e9)
    s.record(20 * SR)
    assert s.e.state == "recording" and "memory is low" not in caplog.text
    monkeypatch.setattr(engine, "memory_to_give", lambda: 1.2e9)
    s.record(75 * SR)
    assert s.e.state == "recording" and "1.2 GB that Windows can still give" in caplog.text
    s.record(82 * SR)
    assert s.e.state != "recording" and s.stopped
    s = Whole([song(120, bars=40)])
    monkeypatch.setattr(engine, "memory_to_give", lambda: 0.3e9)
    s.record(2 * SR)
    assert s.e.state != "recording"                             # the next request could fail
    s = Whole([song(120, bars=40)])
    monkeypatch.setattr(engine, "memory_left", lambda: None)    # Windows does not say
    monkeypatch.setattr(engine, "memory_to_give", lambda: None)
    s.record(70 * SR)
    assert s.e.state == "recording" and s.e.status().room > 11 * 3600


def test_room_that_is_left_is_known(monkeypatch):
    s = Whole([song(120, bars=40)])
    s.record(30 * SR)
    assert abs(s.e.status().room - (s.e.tl.cap / SR - 30 - 30)) < 2             # the limit of a recording
    monkeypatch.setattr(engine, "memory_left", lambda: 3e9 + 3600 * SR * 4)
    s.step()
    assert abs(s.e.status().room - 3600) < 2                                    # or what the PC has left
    s.e.play_mix()
    assert s.e.status().room is None


@pytest.mark.parametrize("away, asked, waits", [(engine.ALONE + 5, False, True), (60, False, False),
                                                 (engine.ALONE + 5, True, False)])
def test_mix_waits_for_play_when_nobody_is_there(away, asked, waits, caplog):
    """A recording was full after a night, and its mix started out loud in an empty home."""
    caplog.set_level("INFO")
    s = Whole([song(120, bars=40), song(122, bars=40, seed=2)], nobody=lambda: away).record()
    if asked:                                                   # by somebody with a remote control, say
        s.e.play_mix()
    while s.e.state != "playing":
        s.e.feed(np.zeros((s.block, 2), np.float32))
        s.e.tick()
    assert s.e.paused == s.e.status().ready == waits and ("waits for Play" in caplog.text) == waits
    if waits:
        s.e.resume()                                            # the player, not the listener
        s.e.pause()
        before = s.e.p
        for _ in range(100):
            assert not s.e.read(s.block).any()
            s.e.tick()
        assert s.e.p == before and s.e.status().state == "paused" and s.e.status().songs == 2
        s.e.resume(keep_ended=True)                             # this is what the Play button does
    assert not s.e.paused and not s.e.status().ready
    y = np.abs(s.mix()).max(1)
    assert (y[:len(y) // SR * SR].reshape(-1, SR).max(1)[1:-3] > 0.01).all()


def test_recording_has_room_for_a_night(monkeypatch):
    assert 11.5 * 3600 * SR < Record().cap <= 8e9 / 4
    monkeypatch.setattr(whole, "ROOM", 100 * SR * 4)
    s = Whole([song(120, bars=60)])
    s.record(69 * SR)
    assert s.e.state == "recording"
    s.record(72 * SR)
    assert s.e.state != "recording" and s.stopped               # full: the mix starts by itself


def test_mix_is_the_same_after_many_hours():
    made, out = [edm(bpm, times=2, seed=i, root=45) for i, bpm in enumerate((128, 126))], []
    for hours in (0, 12.4):
        s = Whole(made, edm=True)
        s.e.tl.first = int(hours * 3600 * SR) // Record.BLOCK
        s.e.tl.head = at = s.e.tl.first * Record.BLOCK
        s.e.tl.cap += at
        s.step()
        s.e.tracks[0].start = at
        s.record().e.play_mix()
        out.append((s.mix(), s.e.tracks[-1].how, s.e.tl.head))
    assert out[0][2] < 2 ** 31 < out[1][2]                      # more samples than 32 bits can count
    assert out[0][1] == out[1][1] and len(out[0][0]) == len(out[1][0])
    assert np.abs(out[0][0] - out[1][0]).max() < 1e-3


def test_pause_of_the_player_keeps_the_recording():
    s = Whole([song(120, bars=40)])
    s.record(30 * SR)
    s.e.pause()
    at = s.e.tl.head
    s.e.feed(np.zeros((40 * SR, 2), np.float32)), s.e.tick()
    assert s.e.state == "recording" and s.e.tl.head == at and s.e.status().state == "paused"
    s.e.resume()
    s.step()
    assert s.e.tl.head > at


def test_button_records_then_plays(monkeypatch):
    from test_ui import IO, Media
    from segue import devices, ui
    from segue.settings import Settings
    monkeypatch.setattr(devices, "list_devices", lambda: (
        {"CABLE Output (VB-Audio Virtual Cable)": 1}, {"Speakers": 2}))
    monkeypatch.setattr(devices, "default_output", lambda: "Speakers")
    monkeypatch.setattr(Media, "play", lambda self: did.append("play"), raising=False)
    monkeypatch.setattr(Media, "pause", lambda self: did.append("pause"), raising=False)
    did = []
    a = ui.App.__new__(ui.App)
    a.cfg, a.listener = Settings(vary=False), SimpleNamespace(stem_model=None)
    a.media_factory, a.io_factory, a.problem = Media, IO, ""
    a.engine = a.io = a.media = None
    a.listen_first()                                            # nothing runs yet
    a.start()
    assert not a.engine.whole and not a.engine.vary
    a.listen_first()
    assert a.engine.whole and a.engine.state == "recording" and did == ["play"]
    a.toggle()
    assert a.engine.paused and did == ["play", "pause"]
    a.toggle()
    assert not a.engine.paused
    a.engine.feed(np.full((SR, 2), 0.1, np.float32))
    a.listen_first()
    a.listen_first()                                            # too early to end it
    assert a.engine.state == "planning" and did[-1] == "pause"
    a.engine.state = "playing"
    a.listen_first()
    assert not a.engine.whole


@pytest.mark.parametrize("quiet", [True, False])
def test_verse_of_a_quiet_opening_is_not_taken_for_the_drop(quiet):
    """Heard live: "Heroes" came in where the bass joins its verse, 45 s before its drop, because only
    that much of it had been heard."""
    a = edm(126, times=2)[0]
    b, at = edm(126, intro=8, build=4, drop=8, times=3, seed=5)
    if quiet:
        b = b.copy()
        b[:int(at[1]) - 8 * SR] *= 0.3
    s = Sim(Drums(), [(a, None), (b, None)], lead=170, max_blend=40, edm=True)
    entered = []
    real = engine.mix_drops

    def spy(tl, listener, a_start, a_drop, a_end, b_start, b_drop, *rest):
        entered.append((b_drop - b_start) / SR)
        return real(tl, listener, a_start, a_drop, a_end, b_start, b_drop, *rest)
    engine.mix_drops = spy
    try:
        while s.t < len(s.src) and not entered:
            s.step()
    finally:
        engine.mix_drops = real
    assert entered and abs(entered[0] - at[1 if quiet else 0] / SR) < 1
