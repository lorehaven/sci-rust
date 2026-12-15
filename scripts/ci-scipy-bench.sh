#!/bin/sh
# The performance run of sci-rs: the catalog (sci-rs/benches/catalog.rs against sci-rs/benches/catalog.py, the same cases on the
# same inputs, timed the same way) and its report. All of it is left in target/perf/scipy for the job's artifacts:
#
#   catalog_rust.tsv, catalog_scipy.tsv   the raw timings of the two sides
#   report.md                             the comparison (SciPy's time over sci-rs's, per case and as a geometric mean)
#   results.csv                           one row per case (the format of sci-rs/perf/results.csv)
#   machine.txt                           the machine and versions the numbers come from
#
#   CATALOG_FILTER   only the cases whose name contains one of these (space separated), for a trial run
set -eu

sh scripts/ci-scipy-install.sh any
. scripts/ci-pyenv.sh

out="$PWD/target/perf/scipy"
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
  echo "scipy:     $(python3 -c 'import scipy; print(scipy.__version__)')"
} >"$out/machine.txt"
cat "$out/machine.txt"

filter="${CATALOG_FILTER:-}"
cargo bench -p scirust-sci --bench catalog -- $filter >"$out/catalog_rust.tsv"
python3 sci-rs/benches/catalog.py $filter >"$out/catalog_scipy.tsv"
python3 sci-rs/tools/bench_report.py "$out/catalog_rust.tsv" "$out/catalog_scipy.tsv" --csv "$out/results.csv" | tee "$out/report.md"
