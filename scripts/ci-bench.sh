#!/bin/sh
# The full performance run: the catalog (every routine of lapack-rs, Rust against the reference Fortran built with
# gfortran -O3, benches/catalog.rs), its report, and a comparison with the committed baseline (lapack-rs/perf). All of it
# is left in target/perf for the job's artifacts:
#
#   catalog.tsv            the raw timings
#   report/report.md|html  the report, as lapack-rs/perf holds it
#   report/results.csv     one row per routine
#   perf-diff.md           this run against lapack-rs/perf/results.csv
#   machine.txt            the machine and compilers the numbers come from
#
#   PERF_FAIL_ABOVE   a factor, e.g. 1.10: fail the run if the geometric mean of Rust/Fortran is more than that much
#                     above the baseline's. Unset (the nightly default): report only - a shared runner's timings move by a
#                     few percent from night to night.
#   LAPACK_COUNTERS   1: also read the hardware counters (perf_event_open, user space) - needs a host that allows it
#   CATALOG_FILTER    only the routines whose name contains one of these (a/b/c), for a trial run
#   REFERENCE_DIR, LAPACK_REFERENCE_URL   see scripts/ci-reference.sh
#
# The full run is about 20 minutes for the catalog and as long again for the build.
set -eu

sh scripts/ci-reference.sh

out="$PWD/target/perf"
mkdir -p "$out"

{
  echo "date:      $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "commit:    $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "kernel:    $(uname -srm)"
  echo "cpu:       $(sed -n 's/^model name[[:space:]]*: //p' /proc/cpuinfo 2>/dev/null | head -n1)"
  echo "threads:   $(nproc 2>/dev/null || echo unknown)"
  echo "rustc:     $(rustc -V)"
  echo "gfortran:  $(gfortran --version | head -n1)"
} >"$out/machine.txt"
cat "$out/machine.txt"

# The benchmark binary runs in lapack-rs/, so the output path has to be absolute. LAPACK_BENCH=1 makes build.rs build the
# reference optimised (-O3 -funroll-loops, no -march=native) instead of bit-exact.
filter=""
[ -n "${CATALOG_FILTER:-}" ] && filter="--filter ${CATALOG_FILTER}"
# shellcheck disable=SC2086
LAPACK_BENCH=1 cargo bench --bench catalog -- $filter --out "$out/catalog.tsv"

python3 lapack-rs/tools/catalog_report.py "$out/catalog.tsv" --out-dir "$out/report" | tee "$out/report.log"

# "2284 compared of 2284": a routine that was timed but disagreed with the Fortran, or failed, is a failed run.
compared=$(sed -n 's/^\([0-9][0-9]*\) compared of \([0-9][0-9]*\).*/\1 \2/p' "$out/report.log" | head -n1)
set -- $compared
if [ "$#" -ne 2 ] || [ "$1" != "$2" ]; then
  echo "ci-bench: not every routine was compared (${compared:-no summary line}); see $out/catalog.tsv" >&2
  exit 1
fi

gate=""
[ -n "${PERF_FAIL_ABOVE:-}" ] && gate="--fail-above ${PERF_FAIL_ABOVE}"
# shellcheck disable=SC2086
python3 lapack-rs/tools/perf_compare.py "$out/report/results.csv" lapack-rs/perf/results.csv --out "$out/perf-diff.md" $gate
