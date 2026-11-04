#!/bin/sh
# Makes `import numpy` work for python3, by the first way the image allows: it is there already; pip (or the pip that
# ensurepip brings) installs it for the user; the image's package manager installs it (needs root). Sourced or run by the
# numpy parity and bench scripts. The golden files are NumPy-version specific, so an image that ships NumPy (or a pip with
# a pinned version, NUMPY_SPEC="numpy==2.5.4") is the dependable way; this is the fallback.
set -eu

python3 -c 'import numpy' 2>/dev/null && exit 0

spec="${NUMPY_SPEC:-numpy}"
if ! python3 -m pip --version >/dev/null 2>&1; then
  python3 -m ensurepip --user >/dev/null 2>&1 || true
fi
if python3 -m pip --version >/dev/null 2>&1; then
  python3 -m pip install --quiet --user "$spec" && exit 0
fi

if command -v apk >/dev/null 2>&1; then
  apk add --no-cache py3-numpy && exit 0
elif command -v apt-get >/dev/null 2>&1; then
  apt-get update -qq && apt-get install -y -qq python3-numpy && exit 0
fi

echo "ci-numpy-install: python3 has no NumPy and no way to install it here (no pip, ensurepip or package manager access)." >&2
echo "ci-numpy-install: put NumPy in the image (py3-numpy / python3-numpy / pip install numpy), or set up a pip." >&2
exit 1
