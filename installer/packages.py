"""Run by the installer: put the packages from requirements.txt into Segue's private Python.

Does nothing when they are already there, so installing an update normally takes seconds. If an
earlier attempt had to settle for PyTorch without graphics card support, this tries again.
"""
import importlib.metadata
import os
import pathlib
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent


def gpu_unused():
    """An NVIDIA card is there, but the installed PyTorch cannot use it."""
    if not pathlib.Path(os.environ.get("SystemRoot", "/"), "System32", "nvcuda.dll").exists():
        return False
    try:
        return "+cu" not in importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        return False


def main(run=subprocess.run, root=ROOT, python=sys.executable, gpu_unused=gpu_unused):
    wanted = (HERE / "requirements.txt").read_text("utf-8").split()
    marker = root / "python" / "segue-packages.txt"
    ready = marker.exists() and marker.read_text("utf-8").split() == wanted
    retry = gpu_unused()
    if ready and not retry:
        print("Packages are up to date.")
        return 0
    cache = root / "cache"
    env = dict(os.environ, UV_CACHE_DIR=str(cache), UV_NO_PROGRESS="1", NO_COLOR="1")
    base = [str(root / "uv" / "uv.exe"), "pip", "install", "--python", python,
            "--break-system-packages", "-r", str(HERE / "requirements.txt")]
    try:
        # "auto" gets the PyTorch build for this graphics card from pytorch.org. The second try uses
        # only pypi.org, where the Windows build has no graphics support.
        gpu = ["--torch-backend=auto"]
        if retry:
            gpu += ["--reinstall-package", "torch", "--reinstall-package", "torchaudio"]
        for extra, text in ((gpu, "Adding support for the NVIDIA card. This is a few GB."
                             if ready else "Downloading packages. This can take several minutes."),
                            ([], "Trying again without graphics card support.")):
            if ready and not extra:
                print("The NVIDIA card cannot be used yet. Segue still works, on the processor.")
                return 0
            print(text, flush=True)
            if run(base + extra, env=env).returncode == 0:
                marker.write_text("\n".join(wanted), "utf-8")
                return 0
        print("The packages could not be installed. Check the internet connection.")
        return 1
    finally:
        shutil.rmtree(cache, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
