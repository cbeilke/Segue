import hashlib
import json
import subprocess
from types import SimpleNamespace

import pytest

from segue import analysis, ui, update

DATA = b"the new version"
SHA = hashlib.sha256(DATA).hexdigest()


def release(version, **changes):
    name = f"Segue-{version}-Patch.exe"
    asset = {"name": name, "digest": "sha256:" + SHA,
             "browser_download_url": f"{update.FILES}{version}/{name}"}
    asset.update({k: v for k, v in changes.items() if k in asset})
    return {"tag_name": version, "draft": changes.get("draft", False), "assets": [asset]}


class GitHub:
    """Stands in for `fetch`, checksum included."""

    def __init__(self, *releases, data=DATA):
        self.releases, self.data, self.asked = list(releases), data, []

    def __call__(self, url, path, sha256_prefix):
        self.asked.append(url)
        body = json.dumps(self.releases).encode() if url == update.API else self.data
        if not hashlib.sha256(body).hexdigest().startswith(sha256_prefix):
            raise OSError("arrived damaged")
        path.write_bytes(body)


def updater(tmp_path, *releases, **k):
    return update.Updater(tmp_path / "updates", GitHub(*releases, **k))


def test_versions_are_ordered():
    names = ["a0.4", "a0.5", "a0.10", "a1.0", "b0.1", "0.1", "1.0"]
    assert sorted(names[::-1], key=update.order) == names
    assert [update.order(v) for v in ("", "v0.5", "a0.5 ", "a0", "a0.5.1", "latest")] == [None] * 6
    assert update.order(update.__version__)


def test_newest_is_the_highest_not_the_first():
    assert update.newest([release("a0.9"), release("a0.10"), release("a0.8")])[0] == "a0.10"
    assert update.newest([]) is None


@pytest.mark.parametrize("changes", [
    {"draft": True}, {"digest": None}, {"digest": "sha256:12"}, {"name": "Other.exe"},
    {"browser_download_url": "https://example.com/Segue-a9.0-Patch.exe"},
    {"browser_download_url": update.FILES + "a9.0/../../../../other/x/Segue-a9.0-Patch.exe"}])
def test_unusable_releases_are_passed_over(changes):
    assert update.newest([release("a9.0", **changes), release("a0.6")])[0] == "a0.6"


def test_update_is_found_downloaded_and_started(tmp_path, monkeypatch):
    u = updater(tmp_path, release("a99.0"))
    u.check().join()
    assert u.state == "available" and "a99.0" in u.text
    (u.folder / "Segue-a0.1-Patch.exe").write_bytes(b"left from last time")
    u.download().join()
    assert u.state == "ready" and u.patch.read_bytes() == DATA
    assert [p.name for p in u.folder.glob("*.exe")] == ["Segue-a99.0-Patch.exe"]
    started = []
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **k: started.append(cmd))
    assert u.install() and started == [[str(u.patch), "/UPDATE"]]


@pytest.mark.parametrize("version", ["a0.1", update.__version__])
def test_nothing_newer(tmp_path, version):
    u = updater(tmp_path, release(version))
    u.check().join()
    assert u.state == "current" and "latest" in u.text


def test_damaged_download_is_never_started(tmp_path):
    u = updater(tmp_path, release("a99.0"), data=b"something else")
    u.check().join()
    u.download().join()
    assert u.state == "failed" and u.patch is None


def test_no_connection_then_try_again(tmp_path):
    u = updater(tmp_path, release("a99.0"))
    works = u.fetch

    def broken(*a):
        raise OSError("no route")
    u.fetch = broken
    u.check().join()
    assert u.state == "failed" and "GitHub" in u.text
    u.fetch = works
    u.check().join()
    assert u.state == "available"


def test_a_patch_that_cannot_start_is_reported(tmp_path, monkeypatch):
    u = updater(tmp_path, release("a99.0"))
    u.check().join()
    u.download().join()

    def blocked(*a, **k):
        raise PermissionError("virus scanner")
    monkeypatch.setattr(subprocess, "Popen", blocked)
    assert not u.install() and u.state == "failed"


def test_a_second_click_does_not_start_twice(tmp_path):
    u = updater(tmp_path)
    u.state = "busy"
    assert u.check() is None and u.download() is None and not u.fetch.asked


def test_app_closes_for_the_patch_only_when_it_started():
    """The Patch waits for the app to close, so the app must do that, and only then."""
    for starts in (True, False):
        seen = []
        a = ui.App.__new__(ui.App)
        a.io = None
        a.updater = SimpleNamespace(state="ready", install=lambda: starts)
        a.ready = SimpleNamespace(is_set=lambda: False)
        a.close = lambda why: seen.append("closed " + why)
        a._show = lambda: seen.append("shown")
        a.root = SimpleNamespace(after=lambda *k: seen.append("again"))
        a._refresh()
        assert seen == (["closed for an update"] if starts else ["shown", "again"])


def test_fetch_without_a_checksum_and_with_a_wrong_one(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(DATA)
    out = tmp_path / "out"
    analysis.fetch(source.as_uri(), out, "")
    assert out.read_bytes() == DATA
    with pytest.raises(OSError):
        analysis.fetch(source.as_uri(), tmp_path / "bad", "0" * 64)
    assert not (tmp_path / "bad").exists()
