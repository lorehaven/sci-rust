---
title: base-array
parent: Crates
nav_order: 2
has_children: true
---

# base-array

The trait the array crates implement, and the pieces they share.

## What and why

`BaseArray` states what an array is independently of its layout: a shape, a data store, indexing by element and by range, slicing, masking by logical condition, and the real and complex scalar capabilities of its elements. `fortran-array` implements it; having the trait separate keeps other layouts possible without touching the LAPACK port.

## Facts

| | |
|---|---|
| Version | 0.1.0, edition 2024, BSD-3-Clause |
| Features | none |
| Dependencies | `num-core` |
| Unsafe | forbidden |
| Lints | `clippy::all`, `pedantic`, `nursery`, `cargo` and more at `deny`; `missing_docs` |
| Public items | 20 |

## Modules

| Module | Holds |
|---|---|
| `array` | the `BaseArray` trait |
| `element` | the element type |
| `indexing` | element-wise and range-based indexing |
| `masking` | element masking using logical conditions |
| `scalar` | real and complex scalar capabilities |
| `slice` | the base slice type |
| `slicing` | extracting sub-arrays |
| `prelude` | the above, re-exported |

## Where next

[API reference](api.md) · the implementation: [fortran-array](../fortran-array/index.md) · [Arrays](../../guides/arrays.md).
