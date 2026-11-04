#!/bin/sh
# sci-rs against SciPy. As ci-numpy-parity.sh: the cases are regenerated with the python3, NumPy and SciPy on the image into a
# scratch copy and compared with the committed sci-rs/tests/golden/scipy_cases.tsv (the first line, which names the versions, is
# ignored); a difference means SciPy changed its behaviour, or the committed file is stale. Then the cases are run through sci-rs.
set -eu

mkdir -p target/ci
golden=sci-rs/tests/golden
work=target/ci/scipy-golden
rm -rf "$work"
mkdir -p "$work"

sh scripts/ci-numpy-install.sh
want=$(sed -n '1s/.*SciPy \([0-9][0-9.]*\).*/\1/p' "$golden/scipy_cases.tsv")
have=$(python3 -c 'import scipy; print(scipy.__version__)' 2>/dev/null || true)
if [ "$have" != "$want" ]; then
  python3 -m pip install --quiet --user "scipy==$want" 2>/dev/null \
    || python3 -m pip install --quiet --user --break-system-packages "scipy==$want" \
    || { echo "ci-scipy-parity: could not install scipy==$want (have: ${have:-none})" >&2; exit 1; }
fi

cp "$golden/generate.py" "$work/generate.py"
python3 "$work/generate.py"
tail -n +2 "$golden/scipy_cases.tsv" >"$work/committed.tsv"
tail -n +2 "$work/scipy_cases.tsv" >"$work/fresh.tsv"
if ! python3 scripts/golden_compare.py "$work/committed.tsv" "$work/fresh.tsv"; then
  echo "ci-scipy-parity: SciPy $(python3 -c 'import scipy; print(scipy.__version__)') gives other results than tests/golden/scipy_cases.tsv" >&2
  exit 1
fi
cargo test -p sci-rs --no-fail-fast 2>&1 | tee target/ci/scipy-parity.log
