---
title: Parity and testing
parent: Guides
nav_order: 4
---

# Parity and testing

Both big crates are ports, so the test that matters is agreement with the original.

## lapack-rs against Fortran

- **Unit tests** per routine in `lapack-rs/tests/test_suite/<routine>.rs`, with expected values taken from the reference routine.
- **Parity suite** (`scripts/ci-lapack-reference.sh`, `ci-lapack-parity.sh`): the reference Fortran LAPACK is built from sources under `external/` (ignored by git) and each routine is run on the same input from Rust and from Fortran. The outputs must be **identical to the last bit**, not close.
- **Bench catalog** (`ci-lapack-bench.sh`): before timing, the catalog checks that both sides agree; routines whose results differ are not timed. See [lapack-rs against Fortran](../performance/lapack-rs.md).

Bit-exactness is why the code keeps the reference's order of operations, why no FMA contraction is introduced (Rust never does it by itself) and why SIMD hand-tuning has not been applied: see [Rationale](../performance/rationale.md).

## num-rs against NumPy

- **Golden file.** `num-rs/tests/golden/generate.py` runs each case's statements with real NumPy and writes `tests/golden/ndarray_cases.tsv`: per case the result as Python prints it (arrays through `tolist()`, scalars through `item()`) or the name of the exception raised. The same case, by name, is written in Rust in `tests/test_suite/*_parity.rs`, and the test fails if the two disagree. Further case sets live in `tests/golden/cases/*.py`.
- **Unit and doc tests** for each module, and `tests/test_suite/fastpaths.rs`, which asserts that every optimised path (SIMD, radix sort, Stockham FFT, packed strings) returns what the plain path returns.
- **The tracker.** `external/numpy-tracker` lists every public NumPy name and which ones are applicable to a Rust port; the project's goal is 100% of the applicable ones, each with a parity test.

## python-array against Python

`array/python/tests/golden/list_cases.tsv` holds what CPython does in each case. `scripts/ci-python-parity.sh` regenerates it with the machine's `python3` and compares it with the committed file (a difference means CPython changed or the file is stale), then runs the cases through `PythonArray`, including exception names and messages.

## Running

```sh
cargo test --workspace                 # unit, doc and golden tests
scripts/ci-numpy-parity.sh             # regenerates the golden files (needs Python + NumPy)
scripts/ci-lapack-parity.sh            # needs the Fortran reference (ci-lapack-reference.sh first)
```
