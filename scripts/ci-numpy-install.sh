#!/bin/sh
# Makes `import numpy` work for python3 with the NumPy the golden files were made with (the version in the first line of
# num-rs/tests/golden/ndarray_cases.tsv; NUMPY_VERSION overrides it). The golden cases are version-specific - NumPy 1.x and
# 2.x differ in what meshgrid returns, in matrix_transpose, in nonzero of a scalar - so the distribution's own package (Debian
# ships 1.24) is not an acceptable substitute, and is never installed here.
#
#   sh scripts/ci-numpy-install.sh        exactly that version, installed with pip if need be
#   sh scripts/ci-numpy-install.sh any    any NumPy will do (the bench: the times are compared, not the results)
#
# pip is looked for, then brought by ensurepip, then by the package manager (as root). A pip that cannot install the version
# (the Python is older than that NumPy supports) ends the job with the reason. The CI image (forge's images/rust-builder) ships
# a venv with Python 3.14 and the pinned NumPy first on PATH, so on it this script finds the version and does nothing.
set -eu

golden=num-rs/tests/golden/ndarray_cases.tsv
want="${NUMPY_VERSION:-$(sed -n '1s/.*NumPy \([0-9][0-9.]*\).*/\1/p' "$golden")}"
have=$(python3 -c 'import numpy; print(numpy.__version__)' 2>/dev/null || true)

if [ -n "$have" ] && { [ "${1:-}" = any ] || [ "$have" = "$want" ]; }; then
  exit 0
fi

pip_ok() { python3 -m pip --version >/dev/null 2>&1; }
if ! pip_ok; then
  python3 -m ensurepip --user >/dev/null 2>&1 || true
fi
if ! pip_ok && [ "$(id -u)" = 0 ]; then
  if command -v apt-get >/dev/null 2>&1; then
    apt-get update -qq && apt-get install -y -qq python3-pip >/dev/null || true
  elif command -v apk >/dev/null 2>&1; then
    apk add --no-cache py3-pip >/dev/null || true
  fi
fi
if ! pip_ok; then
  echo "ci-numpy-install: python3 has no pip and none could be installed" >&2
  exit 1
fi

spec="numpy==$want"
[ "${1:-}" = any ] && spec=numpy
# Debian and Ubuntu mark the system Python "externally managed": --break-system-packages with --user is the sanctioned override
python3 -m pip install --quiet --user "$spec" 2>/dev/null \
  || python3 -m pip install --quiet --user --break-system-packages "$spec" \
  || {
    echo "ci-numpy-install: pip could not install $spec for $(python3 -V) (system NumPy: ${have:-none})." >&2
    echo "ci-numpy-install: that NumPy needs a newer Python than the image has; use an image with one, or set NUMPY_VERSION." >&2
    exit 1
  }
