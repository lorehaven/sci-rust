---
title: num-rs
parent: Crates
nav_order: 6
has_children: true
---

# num-rs

NumPy in Rust.

## What and why

The layout is NumPy's: `numpy.zeros` is `num_rs::zeros`, `numpy.ndarray` is `num_rs::ndarray::NdArray`, `numpy.concatenate` is `num_rs::concatenate`, so a NumPy name is found under the same name. 1263 public items cover the array object and its ufuncs, `linalg` (on `lapack-rs`), `fft`, `random`, `polynomial`, `ma` (masked arrays), `strings`, `datetime64`, `einsum`, `nanfuncs`, `sets`, I/O and the rest of the applicable NumPy API. The aim is NumPy's results, to the bit where NumPy's algorithm is reproduced, at NumPy's speed, with Rust's types.

## Facts

| | |
|---|---|
| Version | 0.1.0, edition 2024, MIT |
| Features | `simd` (off): explicit `std::simd` kernels, nightly only, a no-op on stable |
| Dependencies | `fortran-array`, `lapack-rs`, `num-core` (dev: `python-array`) |
| Unsafe | forbidden |
| Build | the workspace builds for x86-64-v3 ([details](../../guides/workspace-and-features.md)) |
| Public items | 1263 |

## Example

```rust
use num_rs::prelude::*;

let a = arange(0.0, 6.0, 1.0).unwrap().reshape(&[2, 3]).unwrap();
let t = a.t();                                    // a view
assert_eq!(t.shape(), [3, 2]);
a.slice(&[Idx::from(0), Idx::all()]).unwrap().fill(9.0).unwrap();   // a[0, :] = 9
assert_eq!(t.get(&[2, 0]).unwrap(), 9.0);        // seen through the view
assert_eq!(a.sum(None).unwrap().to_vec(), [9.0 + 9.0 + 9.0 + 3.0 + 4.0 + 5.0]);
```

This is the example in the crate's documentation, which `cargo test --doc` runs.

## Where next

- [API reference](api.md): every function, grouped by module.
- [Arrays](../../guides/arrays.md): views, strides, `StringArray`, `MaskedArray`.
- [Conventions](../../guides/conventions.md): names, dtypes, axes, errors.
- [Performance against NumPy](../../performance/num-rs.md) and [Rationale](../../performance/rationale.md).
- [Parity and testing](../../guides/parity-and-testing.md): how agreement with NumPy is checked.
