#!/bin/sh
# Makes a CI job fit to run the Fortran parity tests and the benchmark: the reference Fortran LAPACK checked out at the
# commit this code matches (lapack-rs/README.md, "Reference version"), in external/lapack where lapack-rs/build.rs looks
# for it, and gfortran and python3 on the PATH.
#
#   LAPACK_REFERENCE_URL  where to fetch the reference from, default https://github.com/Reference-LAPACK/lapack
#                         (a mirror, when the cluster cannot reach github)
#   REFERENCE_DIR         where the tree goes, default external/lapack
#   REFERENCE_OPTIONAL    1: if the tree or the compiler cannot be had, say so and carry on (the parity tests are then
#                         compiled out, as on any machine without them); unset: fail the job
#
# The checkout of a job has no external/ (it is not committed), so this runs first in every job that needs it.
set -eu

dir="${REFERENCE_DIR:-external/lapack}"
url="${LAPACK_REFERENCE_URL:-https://github.com/Reference-LAPACK/lapack}"
optional="${REFERENCE_OPTIONAL:-}"

give_up() {
  echo "ci-lapack-reference: $1" >&2
  if [ "$optional" = 1 ]; then
    echo "ci-lapack-reference: REFERENCE_OPTIONAL=1, going on without it" >&2
    exit 0
  fi
  exit 1
}

# The commit the port matches: the first 40-digit hash in backticks in the README ("Reference version").
commit=$(grep -o '`[0-9a-f]\{40\}`' lapack-rs/README.md | head -n1 | tr -d '`')
[ -n "$commit" ] || give_up "no reference commit found in lapack-rs/README.md"

# Compilers and interpreters, installed when the image lacks them (the rust-builder image has neither).
need() {
  command -v "$1" >/dev/null 2>&1 && return 0
  command -v apt-get >/dev/null 2>&1 || give_up "$1 is not installed and there is no apt-get to install it"
  echo "ci-lapack-reference: installing $2"
  { apt-get update -qq && apt-get install -y -qq --no-install-recommends "$2"; } >/dev/null 2>&1 \
    || give_up "could not install $2 (is the job running as root?)"
  command -v "$1" >/dev/null 2>&1 || give_up "$1 is still missing after installing $2"
}
need gfortran gfortran
need python3 python3

# The tree: already there (a developer's checkout, a cache), or fetched. A tree that is there is used as it is and never
# replaced - it may carry work of its own - but a different commit than the one the README names is said out loud.
if [ -f "$dir/SRC/dlarfg.f" ]; then
  have=$(git -C "$dir" rev-parse HEAD 2>/dev/null || echo unknown)
  if [ "$have" = "$commit" ]; then
    echo "ci-lapack-reference: $dir is at $commit"
  else
    echo "ci-lapack-reference: $dir is at $have, not at $commit (lapack-rs/README.md); using it as it is" >&2
  fi
else
  [ -z "$(ls -A "$dir" 2>/dev/null)" ] || give_up "$dir exists and is not a LAPACK tree; not touching it"
  echo "ci-lapack-reference: fetching $commit from $url into $dir"
  mkdir -p "$dir"
  git -C "$dir" init -q
  git -C "$dir" remote add origin "$url"
  git -C "$dir" fetch -q --depth 1 origin "$commit" || give_up "could not fetch $commit from $url"
  git -C "$dir" checkout -q FETCH_HEAD
fi

[ -f "$dir/SRC/dlarfg.f" ] || give_up "$dir is not a LAPACK tree"
gfortran --version | head -n1
echo "ci-lapack-reference: ready"
