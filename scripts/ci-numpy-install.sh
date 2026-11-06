#!/bin/sh
# Makes `import numpy` work for python3 with the NumPy the golden files were made with (the version in the first line of
# num-rs/tests/golden/ndarray_cases.tsv; NUMPY_VERSION overrides it). The golden cases are version-specific - NumPy 1.x and
# 2.x differ in what meshgrid returns, in matrix_transpose, in nonzero of a scalar - so the distribution's own package (Debian
# ships 1.24) is not an acceptable substitute, and is never installed here.
#
#   sh scripts/ci-numpy-install.sh        exactly that version, installed with pip if need be
#   sh scripts/ci-numpy-install.sh any    any NumPy will do (the bench: the times are compared, not the results)
#
# pip comes from scripts/ci-pip.sh. A pip that cannot install the version
# (the Python is older than that NumPy supports) ends the job with the reason. The CI image (forge's images/rust-builder) ships
# a venv with Python 3.14 and the pinned NumPy first on PATH, so on it this script finds the version and does nothing.
set -eu

golden=num-rs/tests/golden/ndarray_cases.tsv
want="${NUMPY_VERSION:-$(sed -n '1s/.*NumPy \([0-9][0-9.]*\).*/\1/p' "$golden")}"
have=$(python3 -c 'import numpy; print(numpy.__version__)' 2>/dev/null || true)

if [ -n "$have" ] && { [ "${1:-}" = any ] || [ "$have" = "$want" ]; }; then
  exit 0
fi

sh scripts/ci-pip.sh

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
