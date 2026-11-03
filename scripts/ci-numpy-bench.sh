#!/bin/sh
# The performance run of num-rs: the catalog (num-rs/benches/catalog.rs against num-rs/benches/catalog.py, the same cases on
# the same inputs, timed the same way), its report, and a comparison with the committed baseline (num-rs/perf). All of it is
# left in target/perf/numpy for the job's artifacts:
#
#   catalog_rust.tsv, catalog_numpy.tsv   the raw timings of the two sides
#   report/report.md|html                 the report, as num-rs/perf holds it
#   report/results.csv                    one row per case
#   perf-diff.md                          this run against num-rs/perf/results.csv
#   machine.txt                           the machine and versions the numbers come from
#   not-compared.txt                      the cases that were timed on one side only, and why
#
#   PERF_MAX_NOT_COMPARED   how many cases may go uncompared before the run fails, default 0.
#   PERF_FAIL_BELOW         a fraction, e.g. 0.90: fail the run if the geometric mean of NumPy-over-num-rs is under that
#                           fraction of the baseline's. Unset (the nightly default): report only - a shared runner's
#                           timings move by a few percent from night to night.
#   NUMPY_BENCH_SIMD        1: build with the nightly compiler and the `simd` feature (explicit std::simd kernels)
#   CATALOG_FILTER          only the cases whose name or group contains one of these (a/b/c), for a trial run
#
# NumPy is installed with pip if the image has none. About ten minutes with the build.
set -eu

if ! python3 -c 'import numpy' 2>/dev/null; then
  python3 -m pip install --quiet --user numpy
fi

out="$PWD/target/perf/numpy"
mkdir -p "$out"

{
  echo "date:      $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "commit:    $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "kernel:    $(uname -srm)"
  echo "cpu:       $(sed -n 's/^model name[[:space:]]*: //p' /proc/cpuinfo 2>/dev/null | head -n1)"
  echo "threads:   $(nproc 2>/dev/null || echo unknown)"
  echo "rustc:     $(rustc -V)"
  echo "python:    $(python3 -V)"
  echo "numpy:     $(python3 -c 'import numpy; print(numpy.__version__)')"
} >"$out/machine.txt"
cat "$out/machine.txt"

filter=""
[ -n "${CATALOG_FILTER:-}" ] && filter="--filter ${CATALOG_FILTER}"
# shellcheck disable=SC2086
if [ "${NUMPY_BENCH_SIMD:-0}" = "1" ]; then
  cargo +nightly bench -p num-rs --features simd --bench catalog --target-dir target/nightly -- $filter --out "$out/catalog_rust.tsv"
else
  cargo bench -p num-rs --bench catalog -- $filter --out "$out/catalog_rust.tsv"
fi
# shellcheck disable=SC2086
python3 num-rs/benches/catalog.py $filter --out "$out/catalog_numpy.tsv"

python3 num-rs/tools/bench_report.py "$out/catalog_rust.tsv" "$out/catalog_numpy.tsv" --out-dir "$out/report" | tee "$out/report.log"

# "124 compared of 124": a case timed on one side only is listed, in the log and in not-compared.txt.
sed -n '/^## Not compared/,$p' "$out/report/report.md" | tee "$out/not-compared.txt"
compared=$(sed -n 's/^\([0-9][0-9]*\) compared of \([0-9][0-9]*\).*/\1 \2/p' "$out/report.log" | head -n1)
set -- $compared
if [ "$#" -ne 2 ]; then
  echo "ci-numpy-bench: no summary line in $out/report.log" >&2
  exit 1
fi
missing=$(($2 - $1))
echo "ci-numpy-bench: $1 of $2 cases compared, $missing not (allowed: ${PERF_MAX_NOT_COMPARED:-0})"
if [ "$missing" -gt "${PERF_MAX_NOT_COMPARED:-0}" ]; then
  echo "ci-numpy-bench: cases were not compared; see $out/not-compared.txt" >&2
  exit 1
fi

gate=""
[ -n "${PERF_FAIL_BELOW:-}" ] && gate="--fail-below ${PERF_FAIL_BELOW}"
# shellcheck disable=SC2086
python3 num-rs/tools/perf_compare.py "$out/report/results.csv" num-rs/perf/results.csv --out "$out/perf-diff.md" $gate
