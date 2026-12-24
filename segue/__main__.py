import logging
import logging.handlers
import os
import sys

from . import __version__
from .settings import HOME


def claim_instance():
    """Hold a named mutex while the app is open. The installer looks for it, and a second copy of
    the app would capture and play everything twice. False when another copy has it."""
    if os.name != "nt":
        return True
    import ctypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.restype = ctypes.c_void_p
    claim_instance.handle = kernel.CreateMutexW(None, False, "Local\\SegueApp")
    return ctypes.get_last_error() != 183  # ERROR_ALREADY_EXISTS


def show_other_window():
    import ctypes
    user = ctypes.windll.user32
    user.FindWindowW.restype = ctypes.c_void_p
    window = user.FindWindowW(None, f"Segue {__version__}")
    if window:
        user.ShowWindow(ctypes.c_void_p(window), 9)  # restore if minimised
        user.SetForegroundWindow(ctypes.c_void_p(window))


def main():
    if sys.stderr is None:  # started without a console; libraries still expect to print
        sys.stdout = sys.stderr = open(os.devnull, "w")
    HOME.mkdir(parents=True, exist_ok=True)
    handlers = [logging.handlers.RotatingFileHandler(HOME / "segue.log", maxBytes=500_000,
                                                     backupCount=1, encoding="utf-8")]
    handlers.append(logging.StreamHandler())
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=handlers)
    log = logging.getLogger("segue")
    checking = sys.argv[1:] == ["check"]
    if not checking and not claim_instance():
        show_other_window()
        return
    log.info("Segue %s started", __version__)
    try:
        if checking:
            from .check import main as run
        else:
            from .ui import main as run
        run()
    except Exception:
        log.exception("Segue stopped because of a problem")
        sys.exit(1)


main()
