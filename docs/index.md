---
title: Sci-rust
nav_order: 1
permalink: /
---

# Sci-rust

Scientific computing in pure, safe Rust: a port of reference LAPACK, a port of NumPy, and the array types they stand on. Six crates in one workspace, no C or Fortran at build time, and `#![forbid(unsafe_code)]` in the default build (an opt-in [`unsafe` feature](guides/workspace-and-features.md) trades that for speed).

| Crate | What it is | Public items |
|---|---|---:|
| [num-core](crates/num-core/index.md) | numeric traits and complex numbers, no dependencies | 13 |
| [base-array](crates/base-array/index.md) | the array trait the other array types implement | 20 |
| [fortran-array](crates/fortran-array/index.md) | 1-based, column-major arrays, the shape LAPACK expects | 16 |
| [python-array](crates/python-array/index.md) | a Python `list` in Rust | 40 |
| [lapack-rs](crates/lapack-rs/index.md) | LAPACK and BLAS, 2861 public functions, bit-for-bit with the Fortran reference | 2861 |
| [num-rs](crates/num-rs/index.md) | NumPy: `NdArray`, ufuncs, linalg, fft, random, strings, masked arrays | 1263 |

## Where to start

- What the workspace is, its features, vectorisation and the x86-64-v3 build: [Workspace and features](guides/workspace-and-features.md).
- How the arrays are built: [Arrays](guides/arrays.md).
- How each NumPy and LAPACK name maps to Rust: [Conventions](guides/conventions.md).
- How the ports are held to the originals: [Parity and testing](guides/parity-and-testing.md).
- Every function with its purpose, inputs and outputs: the **API reference** of [lapack-rs](crates/lapack-rs/api.md) and [num-rs](crates/num-rs/api.md).
- How fast it is, and why: [Performance](performance/index.md).

## About these pages

The API reference is generated from the code's own documentation (`python3 scripts/gen-docs.py`), so signatures are exact and cannot drift; see [Regenerating the docs](guides/regenerating.md). Everything else is written by hand against the code and checked by running it.
