---
title: fortran-array
parent: Crates
nav_order: 3
has_children: true
---

# fortran-array

Fortran's arrays in Rust: one-based indexing, column-major storage.

## What and why

LAPACK's documentation, and the Fortran source `lapack-rs` is ported from, describe matrices as `A(LDA, *)` with indexes starting at 1 and columns contiguous. `FortranArray` stores exactly that, so the port can keep the reference's index arithmetic line for line. `MatRef` and `MatMut` are views with a leading dimension, the `lda` of a Fortran call.

## Facts

| | |
|---|---|
| Version | 0.1.0, edition 2024, BSD-3-Clause |
| Features | none |
| Dependencies | `base-array` (dev: `rstest`) |
| Unsafe | forbidden |
| Public items | 16 |

## Usage

```rust
use fortran_array::prelude::*;

// [[1, 3], [2, 4]]: the data is listed column by column
let a = FortranArray::new(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
assert_eq!(a.get_data(), &[1.0, 2.0, 3.0, 4.0]);
assert_eq!(a.get_shape(), [2, 2]);
```

`FortranArray::from_vec(data, &shape)` takes ownership of a `Vec`. Indexing macros `get!`, `slice!`, `slice_index!` read elements and ranges with Fortran's 1-based indexes.

## Where next

[API reference](api.md) · [Arrays](../../guides/arrays.md) · [lapack-rs](../lapack-rs/index.md), which takes `FortranArray` as the type of every array argument.
