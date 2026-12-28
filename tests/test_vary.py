"""No kind of mix comes twice in a row, or gladly soon again, unless that is switched off in Settings."""
import pytest
from sim import Sim, ambient, edm, song
from test_engine import Drums, L, transition
from test_whole import Whole, songs

from segue import SR, engine, mixer
from segue.engine import Track
from segue.whole import route


def kinds(e, tracks=None):
    return [t.kind for t in tracks or e.tracks if t.kind]


def followed(s):
    """All songs that reach the engine, also those that it has forgotten by the end."""
    tracks, add = [], s.e._append
    s.e._append = lambda t: (tracks.append(t), add(t))
    return tracks


def in_a_row(k):
    return any(a == b for a, b in zip(k, k[1:]))


@pytest.mark.parametrize("bpm, listener", [(122, Drums()), (84, L)], ids=["one beat", "apart"])
def test_the_next_best_style_takes_the_place_of_the_last_one(bpm, listener):
    a, b = song(120, 40), song(bpm, 40, seed=5)
    kw = dict(budget=8, max_blend=40, listener=listener)
    first = transition(a, b, **kw)[1]
    scores = next(part for part in first.note.split("; ") if part.startswith(first.kind + " "))
    order = [s.split()[0] for s in scores.split(", ")]
    assert first.kind == order[0] and "in a row" not in first.note
    second = transition(a, b, near={first.kind: 1}, **kw)[1]
    assert second.kind == order[1]
    assert f"not {first.kind} " in second.note and "twice in a row" in second.note
    off = tuple(k for k in mixer.EFFECTS if k != first.kind)      # one that is switched off is not worth a word
    assert "in a row" not in transition(a, b, near={first.kind: 1}, effects=off, **kw)[1].note


def test_without_another_style_the_songs_are_still_mixed():
    a, b = song(120, 40), song(84, 40, seed=5)
    assert transition(a, b, effects=("echo",))[1].kind == "echo"
    assert transition(a, b, effects=("echo",), near={"echo": 1})[1].kind == "fade"


def test_songs_that_ask_for_one_style_get_others_in_between():
    made = [song(120 + i % 2, 40, seed=i + 1) for i in range(5)]
    for vary in (False, True):
        s = Sim(Drums(), made, lead=90, max_blend=30, vary=vary)
        tracks = followed(s)
        s.run()
        k = kinds(s.e, tracks)
        assert len(k) == 4 and in_a_row(k) != vary, k


def test_route_never_takes_two_drops_in_a_row():
    s = songs((30, 90, 150, 210), (60, 130, 200), (60, 130, 200), (60, 130, 200), (60, 130))
    assert None not in route(s, 0)
    way = [w is not None for w in route(s, 0, vary=True)]
    assert sum(way) == 2 and not any(a and b for a, b in zip(way, way[1:])), way
    assert route(s, 0, vary=True, ago=1)[0] is None and route(s, 0, ago=1)[0] is not None
    s[1].joined = True                                          # no mix there, so it does not count as another one
    way = route(s, 0, vary=True)
    assert not (way[0] and way[1] is None and way[2])


def test_edm_mode_takes_turns_in_a_recorded_mix():
    made = [edm(bpm, times=2, seed=i, root=45) for i, bpm in enumerate((128, 126, 127, 128))]
    s = Whole(made, edm=True).record()
    s.e.play_mix()
    tracks = list(s.e.tracks)
    s.mix()
    k = [t.kind for t in tracks[1:]]
    assert "drop" in k and all(k) and not in_a_row(k), k


def test_edm_mode_plays_a_song_on_that_came_in_on_its_drop(monkeypatch):
    s = Sim(Drums(), [(edm(b, times=3, seed=i)[0], None) for i, b in enumerate((128, 126, 127))], lead=230,
            max_blend=40, edm=True)
    s.e.on_need_next = lambda: pytest.fail("the player was sent on")
    hunted, real = [], engine.Hunt
    monkeypatch.setattr(engine, "Hunt", lambda song, **kw: (hunted.append(song.title), real(song, **kw))[1])
    tracks = followed(s)
    while not (s.e.status().now and s.e.status().now.title == "Song 2"):
        s.step()
    assert [t.kind == "drop" for t in tracks] == [False, True, False] and tracks[2].kind, kinds(s.e, tracks)
    assert "Song 1" not in hunted


def test_mix_to_next_heeds_the_mix_that_follows_as_well():
    s = Whole([song(120 + i % 2, bars=50, seed=i + 1) for i in range(5)]).record()
    s.e.play_mix()
    while len(kinds(s.e)) < 3:
        s.e.read(s.block), s.e.tick()
    tracks = list(s.e.tracks)
    planned = tracks[2].kind
    s.e.next()
    s.mix()
    k = kinds(s.e, tracks)
    assert len(k) == 4 and k[1] == planned and not in_a_row(k), k


def test_only_songs_that_were_mixed_count():
    e = engine.Engine(L)
    e.tracks = [Track(str(i), state="done", kind=k) for i, k in enumerate(("", "wash", "", "", "parts"))]
    assert e._near(1) == dict(parts=1)
    assert e._near(3) == dict(wash=1, parts=1) and e._near(4) == dict(wash=1)
    e.p = 200 * SR
    e._forget()                                                 # what has been played is forgotten, but not this
    assert len(e.tracks) == 1 and e._near(1) == dict(parts=1, wash=2)
    e.tracks.append(Track("not mixed", state="done"))
    assert e._near(2) == dict(parts=1, wash=2)
    e.vary = False
    assert e._near(2) == {}


def choose(near, short=False, **scores):
    p = mixer.Pair(None, None, 0, 0, 0, 0, near=near, short=short)
    order = p.pick(scores)
    return order[0], p.told(scores, order)


def test_a_style_counts_for_less_for_a_few_mixes():
    now = dict(parts=1.0, filter=0.95, jet=0.8)
    assert choose({}, **now) == ("parts", "parts 1.00, filter 0.95, jet 0.80")
    assert choose(dict(parts=1), **now) == ("filter", "filter 0.95, jet 0.80, not parts 1.00 twice in a row")
    assert choose(dict(parts=2), **now) == ("filter", "filter 0.95, parts 1.00 less 0.12 for 2 mixes ago, jet 0.80")
    assert choose(dict(parts=3), **now)[0] == "filter" and choose(dict(parts=4), **now)[0] == "parts"
    assert choose(dict(parts=5), **now) == choose({}, **now)
    assert choose(dict(parts=2), parts=1.1, filter=0.95)[0] == "parts"   # it still wins where it clearly suits best
    assert choose(dict(parts=2), short=True, **now) == choose({}, **now)  # winning head start back comes first
    assert choose(dict(parts=1), short=True, **now)[0] == "filter"        # but never twice in a row


def test_two_styles_do_not_take_turns():
    used, suits = [], dict(parts=1.0, filter=0.97, jet=0.93, dive=0.9)
    for _ in range(12):
        near = {}
        for n, k in enumerate(reversed(used), 1):
            near.setdefault(k, n)
        used.append(choose(near, **suits)[0])
    assert used[:3] == ["parts", "filter", "jet"] and set(used) == set(suits)
    assert not any(used[i:i + 2] == used[i + 2:i + 4] for i in range(9)), used


def test_drop_to_drop_is_worth_less_soon_after_another():
    weak = songs((30, 90, 150), (60, 150))
    for d in weak[1].drops:
        d.gain, d.kicks = 1, 0.05                                # possible, but not a good match
    for d in weak[0].drops:
        d.kicks, d.period = 0.5, 60 / 121
    fits = [route(weak, 0, vary=True, ago=n)[0] is not None for n in (1, 2, 5)]
    assert fits[0] is False and fits[2] is True, fits
    assert route(songs((30, 90, 150), (60, 150)), 0, vary=True, ago=2)[0] is not None   # a good one is still taken


def test_a_mix_that_is_taken_back_no_longer_counts():
    e = engine.Engine(L)
    t = Track("b", state="done", how="Echo Out", kind="echo")
    e._replan(t)
    assert (t.state, t.how, t.kind) == ("located", "", "")


def test_quiet_music_has_other_ways_too():
    s = Sim(L, [ambient(60, seed=i) for i in range(4)], lead=90, max_blend=30)
    tracks = followed(s)
    s.run()
    k = kinds(s.e, tracks)
    assert len(k) == 3 and not in_a_row(k), k
