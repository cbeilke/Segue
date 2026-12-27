import pathlib
import sys

import pytest

sys.path[:0] = [str(pathlib.Path(__file__).parent), str(pathlib.Path(__file__).parents[1])]


@pytest.fixture(autouse=True)
def enough_memory(monkeypatch):
    """A recording ends when memory runs low. The tests must not depend on what else the PC is doing."""
    from segue import engine
    monkeypatch.setattr(engine, "memory_left", lambda: 50e9)
    monkeypatch.setattr(engine, "memory_to_give", lambda: 50e9)
