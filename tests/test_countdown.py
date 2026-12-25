"""The countdown: what is left of the song that is heard, and when the mix starts."""
import pytest

from segue import SR
from segue.engine import Status
from segue.ui import countdown
from sim import Sim, edm, song
from test_drops import hunt
from test_engine import Drums
from test_whole import Whole


class Clocked(Sim):
    """The player also says how much is left of its song, and what the window is told gets written down."""

    def __init__(self, listener, songs, **kw):
        super().__init__(listener, songs, **kw)
        self.ends = [at for at, *_ in self.events[1:]] + [len(self.src)]
        self.seen = []

    def step(self, feed=True):
        if feed and self.t < len(self.src) and self.ends and self.e.tracks:
            end = self.ends[-1 - len(self.events)]              # of the song whose title was last given
            self.e.ends_in(max(0, end - self.t) / SR)
        note(self)
        super().step(feed)


def note(s):
    st = s.e.status()
    s.seen.append((len(s.out) * s.block / SR, st.state, st.now.title if st.now else "", st.left, st.sure,
                   st.mix, s.e.splice is not None))


def changes(seen):
    """When another song was heard for the first time."""
    return [b[0] for a, b in zip(seen, seen[1:]) if a[2] and b[2] != a[2]]


def check(seen, most=60):
    """Compares what was announced with what came. Returns seconds of (certain, uncertain) countdown."""
    took, mixes = changes(seen), [b[0] for a, b in zip(seen, seen[1:]) if b[6] and not a[6]]
    certain = about = 0
    for t, state, _, left, sure, mix, mixing in seen:
        then = next((c for c in took if c > t), None)
        if state != "playing" or left is None or then is None:
            continue
        if sure:
            certain += 1
            assert abs(t + left - then) < 0.25, (t, left, then)
        else:
            about += 1
            assert abs(t + left - then) < most, (t, left, then)
        if mix:
            start = next(m for m in mixes if m > t - 0.2)
            assert abs(t + mix - start) < 0.25, (t, mix, start)
        assert mixing or mix != 0, t
    return certain / 10, about / 10


@pytest.mark.parametrize("listener,lead", [(Drums, 80), (Drums, 45), (lambda: None, 60)])
def test_what_is_announced_is_what_comes(listener, lead):
    from test_engine import L
    songs = [song(120, 90), song(124, 80, seed=4), song(92, 80, seed=9), song(140, 60, seed=2)]
    s = Clocked(listener() or L, songs, lead=lead, max_blend=40)
    s.run()
    assert len(changes(s.seen)) == 3
    certain, about = check(s.seen)
    assert certain > 40 and about > 40, (certain, about)
    playing = [x for x in s.seen if x[1] == "playing" and x[2] != "Song 3"]
    known = sum(x[3] is not None for x in playing) / len(playing)
    assert known > 0.97, known                                  # there is a countdown nearly always


def test_last_song_counts_down_to_its_end():
    s = Clocked(Drums(), [song(120, 90)], lead=30)
    y = s.run()
    end = len(y) / SR
    for t, state, _, left, *_ in s.seen:
        if state == "playing" and left is not None and left > 1:
            assert abs(t + left - end) < 7                      # up to 6 s of silence at the end are dropped
    assert s.seen[-20][4]                                       # nothing follows, so this is certain


def test_player_that_reports_no_time():
    s = Clocked(Drums(), [song(120, 90), song(124, 60, seed=4)], lead=60)
    s.ends = []
    s.run(75)
    assert s.e.status().state == "playing" and s.e.status().left is None
    while s.e.status().now.title == "Song 0":
        s.step()
    check(s.seen)
    assert any(x[4] for x in s.seen)                            # but the change is known once it is planned


def test_live_stream_has_no_countdown():
    s = Sim(Drums(), [song(120, 60)], lead=20)
    s.run(40)
    s.e.ends_in(9e9)
    assert s.e.status().left is None
    s.e.ends_in(100)
    assert 115 < s.e.status().left < 125 and not s.e.status().sure


def test_moving_on_hides_the_old_countdown():
    s = Clocked(Drums(), [song(120, 200)], lead=60)
    s.run(80)
    assert s.e.status().left > 60
    s.e.next()
    assert s.e.skip and s.e.status().left is None


def test_drop_to_drop_is_announced():
    seen = []

    def watch(s):
        step = s.step

        def noted(feed=True):
            note(s)
            step(feed)
        s.seen, s.step = seen, noted
    s, _ = hunt(edm(128, times=3)[0], edm(126, seed=5)[0], more=watch)
    while s.e.status().now.title != "B":
        s.step()
    note(s)
    assert s.e.tracks[-1].how.startswith("Drop to drop")
    assert len(changes(seen)) == 1 and check(seen)[0] > 5


def test_recorded_mix_has_a_countdown_for_every_song():
    s = Whole([song(120, bars=40), song(122, bars=40, seed=2), song(118, bars=40, seed=3)]).record()
    s.e.play_mix()
    s.seen, s.out = [], []
    while not s.e.over and len(s.out) < 5000:
        note(s)
        s.out.append(s.e.read(s.block))
        s.e.tick()
    assert len(changes(s.seen)) == 2 and check(s.seen)[0] > 60


def test_words():
    def text(**kw):
        return countdown(Status(**kw))
    assert text() == ""
    assert text(left=134.4) == "about 2:14 left"
    assert text(left=59.6, sure=True) == "1:00 left"
    assert text(left=48, sure=True, mix=20.2) == "0:48 left, mix starts in 0:20"
    assert text(left=9, sure=True, mix=0) == "0:09 left, mixing now"
    assert text(left=3725) == "about 62:05 left"


def test_window_says_when_it_is_still_listening_to_the_next_song():
    from segue.ui import working
    assert working(Status(wait=31.2)) == "Listening to the start of this song, 31 s more before it can be mixed in"
    assert working(Status(wait=0.4)) == working(Status()) == "Working out the transition"


def test_the_wait_for_the_next_song_counts_down_until_its_mix_is_planned():
    s = Clocked(Drums(), [song(120, 90), song(124, 80, seed=4)], lead=80, max_blend=40)
    waits = []
    while s.t < len(s.src):
        s.step()
        st = s.e.status()
        if st.next is not None:
            waits.append((st.wait, st.next.how))
    unplanned = [w for w, how in waits if not how]
    assert unplanned[0] > 40 and min(unplanned) < 1             # 46 s of it are needed for a long overlap
    assert all(a >= b for a, b in zip(unplanned, unplanned[1:]))
    assert all(w == 0 for w, how in waits if how)
