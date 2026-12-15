#!/bin/sh
# array/python against CPython. The cases are regenerated with the python3 on the image into a scratch copy and compared with
# the committed array/python/tests/golden/list_cases.tsv (the first line, which names the Python version, is ignored): a
# difference means CPython changed its behaviour, or the committed file is stale. Then the cases are run through PythonArray.
set -eu

mkdir -p target/ci
golden=array/python/tests/golden
work=target/ci/python-golden
rm -rf "$work"
mkdir -p "$work"
cp "$golden/generate.py" "$work/generate.py"
python3 "$work/generate.py"
tail -n +2 "$golden/list_cases.tsv" >"$work/committed.tsv"
tail -n +2 "$work/list_cases.tsv" >"$work/fresh.tsv"
if ! cmp -s "$work/committed.tsv" "$work/fresh.tsv"; then
  echo "ci-python-parity: python3 $(python3 -V) gives other results than tests/golden/list_cases.tsv" >&2
  exit 1
fi
cargo test -p scirust-python-array --no-fail-fast 2>&1 | tee target/ci/python-parity.log
