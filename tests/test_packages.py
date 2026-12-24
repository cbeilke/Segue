import importlib.util
import pathlib
from types import SimpleNamespace

import pytest

SRC = pathlib.Path(__file__).parents[1] / "installer/packages.py"


@pytest.fixture
def mod(tmp_path):
    spec = importlib.util.spec_from_file_location("packages", SRC)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    (tmp_path / "setup").mkdir()
    (tmp_path / "python").mkdir()
    (tmp_path / "setup/requirements.txt").write_text("a==1\n")
    m.HERE = tmp_path / "setup"
    return m


def test_installs_once_then_skips(mod, tmp_path):
    calls = []

    def run(cmd, env):
        calls.append(cmd[-1])
        return SimpleNamespace(returncode=0)
    assert mod.main(run, tmp_path) == 0 and mod.main(run, tmp_path) == 0
    assert calls == ["--torch-backend=auto"]
    (tmp_path / "setup/requirements.txt").write_text("a==2\n")
    assert mod.main(run, tmp_path) == 0 and len(calls) == 2


def test_falls_back_to_cpu_and_reports_failure(mod, tmp_path):
    seen = []

    def run(cmd, env):
        seen.append(cmd[-1])
        return SimpleNamespace(returncode=1)
    assert mod.main(run, tmp_path) == 1
    assert seen[0] == "--torch-backend=auto" and seen[1].endswith("requirements.txt")
    assert not (tmp_path / "python/segue-packages.txt").exists()


def test_adds_graphics_support_later(mod, tmp_path):
    """Ready, but on the CPU build: try the NVIDIA build, and keep what works if that fails."""
    (tmp_path / "python/segue-packages.txt").write_text("a==1")
    calls = []

    def run(cmd, env, code=1):
        calls.append(cmd)
        return SimpleNamespace(returncode=code)
    assert mod.main(run, tmp_path, gpu_unused=lambda: True) == 0
    assert len(calls) == 1 and "--torch-backend=auto" in calls[0]
    assert calls[0][calls[0].index("--reinstall-package") + 1] == "torch"
    assert mod.main(run, tmp_path, gpu_unused=lambda: False) == 0 and len(calls) == 1
