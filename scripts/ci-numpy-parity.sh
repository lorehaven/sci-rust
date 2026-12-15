#!/bin/sh
# num-rs against NumPy. The cases are regenerated with the python3 and NumPy on the image into a scratch copy and compared with
# the committed num-rs/tests/golden/ndarray_cases.tsv (the first line, which names the versions, is ignored): a difference means
# NumPy changed its behaviour, or the committed file is stale. Then the cases are run through num-rs.
set -eu

mkdir -p target/ci
golden=num-rs/tests/golden
work=target/ci/numpy-golden
rm -rf "$work"
mkdir -p "$work"

sh scripts/ci-numpy-install.sh
. scripts/ci-pyenv.sh

cp "$golden/generate.py" "$work/generate.py"
cp -r "$golden/cases" "$work/cases"
python3 "$work/generate.py"
tail -n +2 "$golden/ndarray_cases.tsv" >"$work/committed.tsv"
tail -n +2 "$work/ndarray_cases.tsv" >"$work/fresh.tsv"
# Exact in everything but the last digits of floating point results, which depend on the machine's BLAS and CPU (see the script)
if ! python3 scripts/golden_compare.py "$work/committed.tsv" "$work/fresh.tsv"; then
  echo "ci-numpy-parity: NumPy $(python3 -c 'import numpy; print(numpy.__version__)') gives other results than tests/golden/ndarray_cases.tsv" >&2
  exit 1
fi
cargo test -p scirust-num --no-fail-fast 2>&1 | tee target/ci/numpy-parity.log
