#!/bin/sh
# The full parity run: every routine against the reference Fortran LAPACK, bit for bit (lapack-rs/tests/fortran_parity.rs,
# matgen_parity.rs), plus the crate's own tests, in release mode - the reference is built unoptimised and without contraction by
# lapack-rs/build.rs, the Rust side is as shipped. The log and a summary of it are left in target/ci for the job's artifacts.
#
#   REFERENCE_DIR, LAPACK_REFERENCE_URL   see scripts/ci-lapack-reference.sh
#
# A run in which the parity tests were compiled out (no reference tree, no gfortran) is a failed run here, not a green one:
# build.rs only warns, and a green nightly that tested nothing is worse than a red one.
set -eu

sh scripts/ci-lapack-reference.sh

mkdir -p target/ci
rc=0
# Release mode is for lapack-rs only: some tests of the array crates check what a debug build checks (an index below a
# lower bound panics only with debug assertions on), and the plain `test` stage of the pipeline runs those.
cargo test -p scirust-lapack --release --no-fail-fast >target/ci/lapack-parity.log 2>&1 || rc=1

# A panic's message is on the line after it: that is what says which element, case and value.
grep -E -A2 '^test result|^test .* FAILED|panicked at' target/ci/lapack-parity.log | grep -v '^--$' >target/ci/lapack-parity-summary.txt || true
cat target/ci/lapack-parity-summary.txt

if grep -q 'skipping Fortran parity tests\|reference LAPACK sources not found' target/ci/lapack-parity.log; then
  echo "ci-lapack-parity: the Fortran parity tests were compiled out; see target/ci/lapack-parity.log" >&2
  rc=1
fi
# The tests that ran, by file: a parity file that ran no tests is as bad as one that was left out.
for suite in fortran_parity matgen_parity; do
  if ! grep -q "Running tests/$suite.rs" target/ci/lapack-parity.log; then
    echo "ci-lapack-parity: tests/$suite.rs did not run" >&2
    rc=1
  fi
done
exit $rc
