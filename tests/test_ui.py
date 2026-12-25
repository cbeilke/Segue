import sys
import time
from types import ModuleType, SimpleNamespace

import pytest

from segue import devices, ui
from segue.media import MediaSession
from segue.settings import Settings


class Media:
    made = []

    def __init__(self, follower):
        self.running = True
        self.made.append(self)

    def start(self):
        pass

    def stop(self):
        self.running = False


class IO:
    broken = False

    def __init__(self, *a):
        self.running = True

    def start(self):
        if self.broken:
            raise RuntimeError("device is in use")

    def stop(self):
        self.running = False


@pytest.fixture
def app(monkeypatch):
    """The app without its window."""
    monkeypatch.setattr(devices, "list_devices", lambda: (
        {"CABLE Output (VB-Audio Virtual Cable)": 1}, {"Speakers": 2}))
    monkeypatch.setattr(devices, "default_output", lambda: "Speakers")
    monkeypatch.setattr(Media, "made", [])
    a = ui.App.__new__(ui.App)
    a.cfg, a.listener = Settings(), SimpleNamespace(stem_model=None)
    a.media_factory, a.io_factory = Media, IO
    a.engine = a.io = a.media = None
    a.problem = ""
    return a


def test_restarting_stops_the_old_media_session(app):
    for _ in range(3):
        app.start()
    assert [m.running for m in Media.made] == [False, False, True]


def test_stream_that_does_not_start_is_reported(app, monkeypatch):
    monkeypatch.setattr(IO, "broken", True)
    app.start()
    assert app.io is None and "device is in use" in app.problem
    assert not Media.made[-1].running
    monkeypatch.setattr(IO, "broken", False)
    app.start()                       # "Try again" works once the device is free
    assert app.io.running and not app.problem


def test_media_session_thread_ends(monkeypatch):
    """The real polling loop, with stand-ins for the Windows modules."""
    polls = []

    class Manager:
        @staticmethod
        async def request_async():
            return SimpleNamespace(get_sessions=lambda: [])
    fake = {"winrt": {}, "winrt.windows": {}, "winrt.windows.media": {},
            "winrt.runtime": {"ApartmentType": SimpleNamespace(MULTI_THREADED=1),
                              "init_apartment": lambda kind: None},
            "winrt.windows.media.control": {
                "GlobalSystemMediaTransportControlsSessionManager": Manager}}
    for name, content in fake.items():
        module = ModuleType(name)
        module.__path__ = []
        vars(module).update(content)
        monkeypatch.setitem(sys.modules, name, module)
    m = MediaSession(SimpleNamespace(update=lambda *a: polls.append(a)))
    m.start()
    for _ in range(100):
        if polls:
            break
        time.sleep(0.02)
    assert polls and m.is_alive() and not m.error
    m.stop()
    m.join(3)
    assert not m.is_alive() and m.loop.is_closed()


def test_edm_mode_is_kept_and_reaches_the_engine(app, monkeypatch):
    saved = []
    monkeypatch.setattr(Settings, "save", lambda self: saved.append(self.edm))
    app.edm = SimpleNamespace(configure=lambda **kw: shown.append(kw["text"]))
    shown = []
    app.start()
    assert not app.engine.edm
    app.edm_mode()
    assert app.engine.edm and saved == [True] and shown == ["EDM mode: on"]
    app.start()                       # a restart of the sound, as after a change of settings
    assert app.engine.edm
    app.edm_mode()
    assert not app.engine.edm and saved == [True, False]


def test_drop_button_reaches_the_engine(app):
    app.drop_mix()                    # nothing runs yet
    app.start()
    app.engine.state, app.engine.p = "playing", 0
    app.drop_mix()
    assert "head start" in app.engine.last_note
