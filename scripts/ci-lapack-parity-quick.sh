#!/bin/sh
# The Fortran parity of what a pull request changed in lapack-rs, bit for bit, in release mode: the quick counterpart of
# ci-lapack-parity.sh (every routine, nightly). A change that breaks a routine is found by the pull request that made it,
# not the next morning.
#
# The routines are named by the files the branch changed under lapack-rs/src (`getrf.rs` -> every parity test whose name
# contains `getrf`: sgetrf, dgetrf, cgetrf, zgetrf and the `*getrf2`, `*getrf_*` family). A change to a shared file
# (lapack-rs/src/helpers, lib.rs, types, the arrays under array/) runs a fixed sample that exercises the kernels most routines
# are built on instead. A branch that changed nothing in lapack-rs runs nothing and succeeds.
#
#   BASE_REF              what to compare with, default the merge base with origin/master (HEAD~1 without it)
#   PARITY_SAMPLE         the sample for shared changes, default the one below
#   PARITY_MAX_FILTERS    above this many changed routines run the sample too, default 60 (a very large change is what
#                         the nightly run is for)
#   DRY_RUN=1             print the filters and stop
#   REFERENCE_DIR, LAPACK_REFERENCE_URL   see scripts/ci-lapack-reference.sh
set -eu

base="${BASE_REF:-}"
if [ -z "$base" ]; then
  base=$(git merge-base HEAD origin/master 2>/dev/null || git rev-parse HEAD~1 2>/dev/null || true)
fi
[ -n "$base" ] || { echo "ci-lapack-parity-quick: no base to compare with" >&2; exit 1; }

changed=$(git diff --name-only "$base" HEAD -- lapack-rs array num-core Cargo.toml Cargo.lock .cargo | sort -u)
if [ -z "$changed" ]; then
  echo "ci-lapack-parity-quick: nothing changed under lapack-rs, array or num-core since $base"
  exit 0
fi

sample="${PARITY_SAMPLE:-gemm trsm syrk getrf potrf geqrf orgqr gebrd bdsqr sytrd steqr gesvd syev gees geev trtri larfg lassq lasr}"
shared=0
filters=""
for f in $changed; do
  case "$f" in
    lapack-rs/src/helpers/* | lapack-rs/src/lib.rs | lapack-rs/src/types* | lapack-rs/build.rs | lapack-rs/Cargo.toml | array/* | num-core/* | Cargo.toml | Cargo.lock | .cargo/*)
      shared=1 ;;
    lapack-rs/src/*/*.rs)
      # a routine split into a directory module (`csd/mod.rs`, `csd/orbdb.rs`): the directory names the routine
      dir=$(echo "$f" | cut -d/ -f3)
      filters="$filters $dir" ;;
    lapack-rs/src/*.rs)
      name=$(basename "$f" .rs)
      # the routine's file is named without the precision letter (`getrf.rs` holds sgetrf .. zgetrf)
      filters="$filters $name" ;;
    lapack-rs/tests/* | lapack-rs/benches/* | lapack-rs/tools/* | lapack-rs/perf/* | lapack-rs/*.md)
      ;; # a test, a benchmark or a document: the pull request's own test stage covers them
    *) ;;
  esac
done
filters=$(echo $filters | tr ' ' '\n' | sort -u | tr '\n' ' ')
count=$(echo $filters | wc -w)
if [ "$shared" = 1 ] || [ "$count" -gt "${PARITY_MAX_FILTERS:-60}" ]; then
  filters="$filters $sample"
fi
filters=$(echo $filters | tr ' ' '\n' | sort -u | tr '\n' ' ')
if [ -z "$(echo $filters)" ]; then
  echo "ci-lapack-parity-quick: no routine changed (only tests, benchmarks or documents), nothing to run"
  exit 0
fi
echo "ci-lapack-parity-quick: base $base, routines:$filters"
[ "${DRY_RUN:-}" = 1 ] && exit 0

sh scripts/ci-lapack-reference.sh
mkdir -p target/ci
log=target/ci/lapack-parity-quick.log

# One run over the filters (each is a substring of the test names, `parity_dpotrf`). Prints and returns how many tests passed.
run_filters() {
  rc_run=0
  # shellcheck disable=SC2086
  cargo test -p scirust-lapack --release --no-fail-fast --test fortran_parity --test matgen_parity -- $1 >"$log" 2>&1 || rc_run=1
  grep -E -A2 '^test result|^test .* FAILED|panicked at' "$log" | grep -v '^--$' || true
  ran=$(grep -E '^test result' "$log" | sed -E 's/.* ([0-9]+) passed.*/\1/' | awk '{ n += $1 } END { print n + 0 }')
}

run_filters "$filters"
rc=$rc_run
if grep -q 'skipping Fortran parity tests\|reference LAPACK sources not found' "$log"; then
  echo "ci-lapack-parity-quick: the Fortran parity tests were compiled out; see $log" >&2
  exit 1
fi
if [ "$ran" = 0 ] && [ "$rc" = 0 ]; then
  # a routine can be checked through the tests of others (getrf through the solvers, say) and have no test named after it:
  # run the sample of kernels instead of nothing
  echo "ci-lapack-parity-quick: no parity test is named after:$filters; running the sample: $sample"
  run_filters "$sample"
  rc=$rc_run
  if grep -q 'skipping Fortran parity tests\|reference LAPACK sources not found' "$log"; then
    echo "ci-lapack-parity-quick: the Fortran parity tests were compiled out; see $log" >&2
    exit 1
  fi
fi
if [ "$ran" = 0 ]; then
  echo "ci-lapack-parity-quick: no parity test ran; see $log" >&2
  rc=1
fi
exit $rc
