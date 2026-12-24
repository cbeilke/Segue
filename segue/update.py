"""Finds and installs newer versions from the project's releases on GitHub.

Nothing here runs by itself: Settings asks for a check, and the listener chooses to install.
"""
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import threading

from . import __version__
from .analysis import fetch
from .settings import DATA

log = logging.getLogger("segue")
REPO = "cbeilke/Segue"
API = f"https://api.github.com/repos/{REPO}/releases?per_page=30"
FILES = f"https://github.com/{REPO}/releases/download/"
PAGE = f"https://github.com/{REPO}/releases"
ROOT = Path(__file__).parents[1]
STAGES = {"a": 0, "b": 1, "": 2}  # alpha, beta, final


def order(version):
    """A sortable form of "a0.5", "b1.0" or "1.2"; None for anything else."""
    m = re.fullmatch(r"([ab]?)(\d+)\.(\d+)", version)
    return m and (STAGES[m[1]], int(m[2]), int(m[3]))


def newest(releases):
    """(version, address, SHA-256) of the highest version that has a complete Patch, or None."""
    found = []
    for r in releases:
        version = r.get("tag_name", "")
        if r.get("draft") or not order(version):
            continue
        name = f"Segue-{version}-Patch.exe"
        for a in r.get("assets", []):
            digest = re.fullmatch(r"sha256:([0-9a-f]{64})", a.get("digest") or "")
            url = a.get("browser_download_url", "")
            if a.get("name") == name and digest and url == f"{FILES}{version}/{name}":
                found.append((order(version), version, url, digest[1]))
    return max(found)[1:] if found else None


def installed():
    """False when running from the source, which a Patch would not change."""
    return os.name == "nt" and (ROOT / "Uninstall.exe").exists()


class Updater:
    """Works on a thread of its own. The window reads `state` and `text`."""

    def __init__(self, folder=DATA / "updates", fetch=fetch):
        self.folder, self.fetch = folder, fetch
        self.state = "idle"  # idle, busy, current, available, ready, failed
        self.text = ""
        self.found = self.patch = None

    def _run(self, text, work, failed):
        if self.state == "busy":
            return None
        self.text, self.state = text, "busy"

        def go():
            try:
                self.state = work()
            except Exception as e:
                log.warning("%s", failed, exc_info=e)
                self.text, self.state = failed, "failed"
        t = threading.Thread(target=go, daemon=True, name="update")
        t.start()
        return t

    def check(self):
        def work():
            self.folder.mkdir(parents=True, exist_ok=True)
            listing = self.folder / "releases.json"
            self.fetch(API, listing, "")
            self.found = newest(json.loads(listing.read_text("utf-8")))
            if self.found and order(self.found[0]) > order(__version__):
                self.text = f"Segue {self.found[0]} is available."
                log.info("version %s is available", self.found[0])
                return "available"
            self.text = f"Segue {__version__} is the latest version."
            return "current"
        return self._run("Checking GitHub", work,
                         "GitHub could not be reached. A work network may block it.")

    def download(self):
        def work():
            version, url, digest = self.found
            patch = self.folder / f"Segue-{version}-Patch.exe"
            for old in self.folder.glob("*.exe"):
                try:
                    old.unlink()
                except OSError:
                    pass  # still closing after the last update
            self.fetch(url, patch, digest)  # raises when the file is not the published one
            self.patch, self.text = patch, f"Installing Segue {version}"
            return "ready"
        return self._run("Downloading the update", work, "The update could not be downloaded.")

    def install(self):
        """Start the Patch and return True. It waits until this app has closed, then opens the new
        version."""
        log.info("installing %s", self.patch.name)
        try:
            if os.name == "nt":
                # Segue.exe adds its Python to the DLL search path, which programs it starts inherit.
                import ctypes
                ctypes.windll.kernel32.SetDllDirectoryW(None)
            subprocess.Popen([str(self.patch), "/UPDATE"], cwd=self.folder)
            return True
        except OSError as e:  # for example, stopped by a virus scanner
            log.warning("the update could not be started", exc_info=e)
            self.text, self.state = "The update could not be started.", "failed"
            return False
