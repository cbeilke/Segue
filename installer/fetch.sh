#!/bin/bash
# Usage: installer/fetch.sh OUTPUT_DIR
# Downloads what build.sh needs: Python for Windows (OUTPUT_DIR/python) and OUTPUT_DIR/uv.exe.
set -euo pipefail
py=${PY:-python3}  # needs pip
mkdir -p "$1"; cd "$1"
base=https://github.com/astral-sh/python-build-standalone/releases/download/20261215
curl -fL --retry 3 -o python.tgz "$base/cpython-3.12.16%2B20261215-x86_64-pc-windows-msvc-install_only_stripped.tar.gz"
"$py" -m pip download -q --no-deps --only-binary=:all: --platform win_amd64 -d . uv==0.14.0
sha256sum -c - <<SUMS
51ce1061f62891598a63d3adefd55d4e6381ac82f2d2dbc7fe352511789831da  python.tgz
bf2aa77b0798ddc74520593c4a89f37deca603761eec08a792587a934f42ecb3  uv-0.14.0-py3-none-win_amd64.whl
SUMS
rm -rf python; tar xzf python.tgz
"$py" -c 'import sys, zipfile; z = zipfile.ZipFile(sys.argv[1])
open("uv.exe", "wb").write(z.read("uv-0.14.0.data/scripts/uv.exe"))' uv-0.14.0-py3-none-win_amd64.whl
ls -d "$PWD/python" "$PWD/uv.exe"
