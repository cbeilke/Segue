#!/bin/bash
# Usage: installer/build.sh PYTHON_DIR UV_EXE OUTPUT_DIR
# PYTHON_DIR: an unpacked windows-msvc "install_only_stripped" build from python-build-standalone.
# Needs nsis, gcc-mingw-w64-x86-64 and Pillow (PY selects the Python that has it). Runs on Linux and
# in Git Bash on Windows.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
python=$(realpath "$1"); uv=$(realpath "$2"); mkdir -p "$3"; out=$(realpath "$3")
version=$(sed -n 's/^__version__ = "\([^"]*\)".*/\1/p' "$root/segue/__init__.py")
numeric=$(echo "$version" | sed -E 's/^a0*([0-9]+)\.0*([0-9]+)$/\1.\2.0.0/')
stage=$(mktemp -d); trap 'rm -rf "$stage"' EXIT
if command -v cygpath > /dev/null; then  # Windows programs need Windows paths
  root=$(cygpath -m "$root"); out=$(cygpath -m "$out"); stage=$(cygpath -m "$stage")
fi
mkdir "$stage/segue" "$stage/setup" "$stage/models"
cp "$root"/segue/*.py "$stage/segue/"
cp "$root/Segue.pyw" "$stage/"
cp "$root/requirements.txt" "$root/installer/packages.py" "$stage/setup/"
cp "$root"/models/* "$stage/models/"
cp "$uv" "$stage/uv.exe"
cp -r "$python" "$stage/python"
find "$stage" -name __pycache__ -prune -exec rm -rf {} +
"${PY:-python3}" "$root/installer/icon.py" "$stage/Segue.ico" "$stage/side.bmp"
cat > "$stage/res.rc" <<RC
1 ICON "Segue.ico"
1 VERSIONINFO FILEVERSION ${numeric//./,} PRODUCTVERSION ${numeric//./,}
{ BLOCK "StringFileInfo" { BLOCK "040904b0" {
  VALUE "FileDescription", "Segue"  VALUE "ProductName", "Segue"
  VALUE "FileVersion", "$version"  VALUE "ProductVersion", "$version" } }
  BLOCK "VarFileInfo" { VALUE "Translation", 0x409, 1200 } }
RC
(cd "$stage" && x86_64-w64-mingw32-windres res.rc -O coff -o res.o)
x86_64-w64-mingw32-gcc -O2 -Wall -mwindows -o "$stage/Segue.exe" "$root/installer/launcher.c" "$stage/res.o" -lshell32
common=(-V2 -DVERSION="$version" -DNUMERIC="$numeric" -DSTAGE="$stage")
makensis "${common[@]}" -DPATCH -DOUT="$out/Segue-$version-Patch.exe" "$root/installer/segue.nsi" &
patch=$!
makensis "${common[@]}" -DOUT="$out/Segue-$version-Setup.exe" "$root/installer/segue.nsi"
wait $patch
ls -la "$out"
