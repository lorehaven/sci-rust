#!/bin/sh
# Makes `import scipy` work for python3 with the SciPy the golden file was made with (the version in the first line of
# sci-rs/tests/golden/scipy_cases.tsv; SCIPY_VERSION overrides it), on top of the NumPy of scripts/ci-numpy-install.sh. Like
# that script, it does nothing when the image already has the version and installs it with pip (scripts/ci-pip.sh) otherwise.
#
#   sh scripts/ci-scipy-install.sh        exactly that version
#   sh scripts/ci-scipy-install.sh any    any SciPy will do (the bench: the times are compared, not the results)
set -eu

sh scripts/ci-numpy-install.sh "${1:-}"
golden=sci-rs/tests/golden/scipy_cases.tsv
want="${SCIPY_VERSION:-$(sed -n '1s/.*SciPy \([0-9][0-9.]*\).*/\1/p' "$golden")}"
have=$(python3 -c 'import scipy; print(scipy.__version__)' 2>/dev/null || true)

if [ -n "$have" ] && { [ "${1:-}" = any ] || [ "$have" = "$want" ]; }; then
  exit 0
fi

sh scripts/ci-pip.sh
spec="scipy==$want"
[ "${1:-}" = any ] && spec=scipy
python3 -m pip install --quiet --user "$spec" 2>/dev/null \
  || python3 -m pip install --quiet --user --break-system-packages "$spec" \
  || {
    echo "ci-scipy-install: pip could not install $spec for $(python3 -V) (system SciPy: ${have:-none})." >&2
    exit 1
  }
