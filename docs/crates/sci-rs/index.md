---
title: sci-rs
parent: Crates
nav_order: 7
has_children: true
---

# sci-rs

SciPy in Rust.

## What and why

The layout is SciPy's: `scipy.constants.c` is `sci_rs::constants::c`, `scipy.linalg.toeplitz` is `sci_rs::linalg::toeplitz`, so a SciPy name is found under the same name. The crate is built on `num-rs` (the arrays) and `lapack-rs` (the linear algebra), with no C and no Fortran. It is the newest crate and the smallest: the SciPy tracker lists 2404 names, and what is ported so far is `scipy.constants` and nearly all of `scipy.linalg` apart from the low-level `lapack`/`blas` wrappers, `cossin`, `qr_update` and its relatives, `interpolative` and the complex and generalised-eigenproblem forms (factorisations, solvers, banded and tridiagonal routines, decompositions, matrix functions and equations, Riccati solvers, special matrices); the order for the rest is `special`, `fft`, `integrate`, `optimize`, `interpolate`.

## Facts

| | |
|---|---|
| Version | 0.1.0, edition 2024, MIT |
| Dependencies | `lapack-rs`, `num-core`, `num-rs` (dev: `python-array`) |
| Unsafe | forbidden |
| Checked against | SciPy 1.18.1: 2983 cases; construction-only routines equal bit for bit (signed zeros included), LAPACK-backed ones to ten significant digits |

## Example

```rust
use sci_rs::constants;

assert_eq!(constants::c, 299_792_458.0);
assert_eq!(constants::value("elementary charge").unwrap(), 1.602176634e-19);
assert_eq!(constants::unit("proton mass").unwrap(), "kg");
```

## Where next

- [API reference](api.md): every function, grouped by module.
- [Parity and testing](../../guides/parity-and-testing.md): how agreement with the original is checked.
