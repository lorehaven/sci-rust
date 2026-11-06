#!/bin/sh
# Makes `import scipy` work for python3 with the SciPy the golden file was made with (the version in the first line of
# sci-rs/tests/golden/scipy_cases.tsv; SCIPY_VERSION overrides it), on top of the NumPy of scripts/ci-numpy-install.sh. Like
# that script, it does nothing when python3 already has the version; otherwise scripts/ci-pip.sh installs it, with the golden
# NumPy pinned beside it so that SciPy does not pull in another (into target/ci/venv when python3 has no pip).
#
#   sh scripts/ci-scipy-install.sh        exactly that version
#   sh scripts/ci-scipy-install.sh any    any SciPy will do (the bench: the times are compared, not the results)
set -eu

sh scripts/ci-numpy-install.sh "${1:-}"
. scripts/ci-pyenv.sh
golden=sci-rs/tests/golden/scipy_cases.tsv
want="${SCIPY_VERSION:-$(sed -n '1s/.*SciPy \([0-9][0-9.]*\).*/\1/p' "$golden")}"
have=$(python3 -c 'import scipy; print(scipy.__version__)' 2>/dev/null || true)

if [ -n "$have" ] && { [ "${1:-}" = any ] || [ "$have" = "$want" ]; }; then
  exit 0
fi

np=$(python3 -c 'import numpy; print(numpy.__version__)' 2>/dev/null || true)
specs="scipy==$want"
[ "${1:-}" = any ] && specs=scipy
[ -n "$np" ] && specs="numpy==$np $specs"
# shellcheck disable=SC2086
sh scripts/ci-pip.sh install $specs \
  || {
    echo "ci-scipy-install: could not install $specs for $(python3 -V) (system SciPy: ${have:-none})." >&2
    exit 1
  }
