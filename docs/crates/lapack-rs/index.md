---
title: lapack-rs
parent: Crates
nav_order: 5
has_children: true
---

# lapack-rs

LAPACK and BLAS in pure, safe Rust.

## What and why

Every routine of reference LAPACK (`SRC/`, `BLAS/SRC/`, `INSTALL/`) plus the test-matrix generators of `TESTING/MATGEN/`, in all four precisions (`s`, `d`, `c`, `z`): **2861 public functions in 472 modules**. No Fortran compiler, no C, no linking to a system LAPACK. Each routine is checked bit for bit against the reference Fortran, so results are the same numbers a system LAPACK built from the same sources would give.

## Facts

| | |
|---|---|
| Version | 0.1.0, edition 2024, MIT |
| Features | none |
| Dependencies | `fortran-array`, `num-core` (dev: `rstest`, `criterion`) |
| Unsafe | forbidden by default; opt-in `unsafe` feature |
| Reference | `Reference-LAPACK/lapack` commit `472b3a0fcbc5e90bf30a41b13ead24e40fff54ce` (2026-10-30, `v3.12.1-949-g472b3a0fc`) |
| Public functions | 2861, in 472 modules (BLAS under `lapack_rs::blas::`) |

## Usage

The routine `DGESV` is `lapack_rs::gesv::dgesv`. Arrays are `FortranArray` and the arguments follow the Fortran ones in order. This solves `[[3, 1], [1, 2]] · x = [9, 8]`:

```rust
use fortran_array::prelude::*;
use lapack_rs::gesv::dgesv;

// A, column by column: [[3, 1], [1, 2]]
let mut a = FortranArray::new(&[3.0, 1.0, 1.0, 2.0], &[2, 2]);
let mut ipiv = FortranArray::new(&[0_i32; 2], &[2]);
let mut b = FortranArray::new(&[9.0, 8.0], &[2, 1]);

let info = dgesv(2, 1, &mut a, 2, &mut ipiv, &mut b, 2).unwrap();
assert_eq!(info, 0);                     // U(k,k) = 0 would give info = k
assert_eq!(b.get_data(), &[2.0, 3.0]);   // the solution overwrote b
assert_eq!(ipiv.get_data(), &[1, 2]);
```

## Errors

An illegal argument (Fortran's negative `INFO`) is `Err(LapackError)` from `lapack_rs::error`, naming the argument's position and the reason. A numerical failure (Fortran's positive `INFO`, such as an exactly singular factor) is `Ok(info)`, as the Fortran routine returns it; each routine's page says what its `Ok(k)` means.

## Reading the API reference

[API reference](api.md) lists the routines by family (the same grouping as the performance page): each module has its Purpose, Arguments, Errors and Returns from the original LAPACK documentation, the signature of each of the four variants, and its time against Fortran. The LAPACK Users' Guide and netlib's documentation apply argument by argument.

## Where next

[Conventions](../../guides/conventions.md) · [Parity and testing](../../guides/parity-and-testing.md) · [Performance against Fortran](../../performance/lapack-rs.md) · [Rationale](../../performance/rationale.md)

## Moving the reference

The parity tests (`tests/fortran_parity.rs`) compare with whatever is checked out in `external/lapack`. A bump of the reference is a deliberate step: check out the new commit, run `cargo test --test fortran_parity`, port what changed and update the commit above. `*rfsx` and `*svxx` run against a quad-precision shim unless `XBLAS_DIR` names a directory with `libxblas.a` (netlib xblas-1.0.248); both pass bit for bit.
