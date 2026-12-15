#!/bin/sh
# The full performance run: the catalog (every routine of lapack-rs, Rust against the reference Fortran built with
# gfortran -O3, benches/catalog.rs), its report, and a comparison with the committed baseline (lapack-rs/perf). All of it
# is left in target/perf/lapack for the job's artifacts:
#
#   catalog.tsv            the raw timings
#   report/report.md|html  the report, as lapack-rs/perf holds it
#   report/results.csv     one row per routine
#   perf-diff.md           this run against lapack-rs/perf/results.csv
#   machine.txt            the machine and compilers the numbers come from
#   not-compared.txt       the routines that were timed but not compared, and why (also printed to the log)
#
#   PERF_MAX_NOT_COMPARED   how many routines may go uncompared before the run fails, default 25. A routine is not
#                     compared when the two sides' checksums differ or one side failed; across compilers (the CI image's
#                     gfortran is not the one the committed baseline was made with) a few differ in the last digits of
#                     a checksum, and that is no reason to lose the night's timings. 0 requires every routine.
#   PERF_FAIL_ABOVE   a factor, e.g. 1.10: fail the run if the geometric mean of Rust/Fortran is more than that much
#                     above the baseline's. Unset (the nightly default): report only - a shared runner's timings move by a
#                     few percent from night to night.
#   LAPACK_COUNTERS   1: also read the hardware counters (perf_event_open, user space) - needs a host that allows it
#   CATALOG_FILTER    only the routines whose name contains one of these (a/b/c), for a trial run
#   REFERENCE_DIR, LAPACK_REFERENCE_URL   see scripts/ci-lapack-reference.sh
#
# The full run is about 20 minutes for the catalog and as long again for the build.
set -eu

sh scripts/ci-lapack-reference.sh

out="$PWD/target/perf/lapack"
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

# `-p scirust-lapack`: num-rs has a bench of the same name, which would run too and overwrite this file with its own format.
# The benchmark binary runs in lapack-rs/, so the output path has to be absolute. LAPACK_BENCH=1 makes build.rs build the
# reference optimised (-O3 -funroll-loops, no -march=native) instead of bit-exact.
filter=""
[ -n "${CATALOG_FILTER:-}" ] && filter="--filter ${CATALOG_FILTER}"
# shellcheck disable=SC2086
LAPACK_BENCH=1 cargo bench -p scirust-lapack --bench catalog -- $filter --out "$out/catalog.tsv"

python3 lapack-rs/tools/catalog_report.py "$out/catalog.tsv" --out-dir "$out/report" | tee "$out/report.log"

# "2284 compared of 2284": the routines that were not compared (checksums differ, a side failed) are listed, in the log and
# in not-compared.txt; the run fails only if there are more of them than PERF_MAX_NOT_COMPARED.
sed -n '/^## Not compared/,$p' "$out/report/report.md" | tee "$out/not-compared.txt"
compared=$(sed -n 's/^\([0-9][0-9]*\) compared of \([0-9][0-9]*\).*/\1 \2/p' "$out/report.log" | head -n1)
set -- $compared
if [ "$#" -ne 2 ]; then
  echo "ci-lapack-bench: no summary line in $out/report.log" >&2
  exit 1
fi
missing=$(($2 - $1))
echo "ci-lapack-bench: $1 of $2 routines compared, $missing not (allowed: ${PERF_MAX_NOT_COMPARED:-25})"
if [ "$missing" -gt "${PERF_MAX_NOT_COMPARED:-25}" ]; then
  echo "ci-lapack-bench: too many routines were not compared; see $out/not-compared.txt and $out/catalog.tsv" >&2
  exit 1
fi

gate=""
[ -n "${PERF_FAIL_ABOVE:-}" ] && gate="--fail-above ${PERF_FAIL_ABOVE}"
# shellcheck disable=SC2086
python3 lapack-rs/tools/perf_compare.py "$out/report/results.csv" lapack-rs/perf/results.csv --out "$out/perf-diff.md" $gate
