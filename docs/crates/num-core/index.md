---
title: num-core
parent: Crates
nav_order: 1
has_children: true
---

# num-core

The numeric traits and the complex number type the rest of the workspace is built on, with no dependencies.

## What and why

The surface follows the `num`, `num-traits` and `num-complex` crates closely enough that code written against those compiles after a rename, and the arithmetic is the same formula for formula. That second point is the reason the crate exists: the LAPACK parity tests compare results bit for bit, so `Complex` multiplication, division and `norm` are written exactly as those crates write them, and nothing outside the workspace can change them.

## Facts

| | |
|---|---|
| Version | 0.1.0, edition 2024, BSD-3-Clause |
| Features | none |
| Dependencies | none |
| Unsafe | forbidden (`#![forbid(unsafe_code)]`) |
| Public items | 13 |

## Exposed items

| Item | Is |
|---|---|
| `Zero`, `One` | additive and multiplicative identities |
| `Num`, `NumOps`, `NumAssignOps` | the arithmetic tower; `Num` is deliberately without `Rem` |
| `ToPrimitive`, `NumCast`, `cast` | checked numeric conversion |
| `Float` | floating-point operations, implemented for `f32` and `f64` |
| `complex::Complex`, `complex::ComplexFloat` | the complex type and the trait of things that behave like a complex float |

The reference with every method is in [API reference](api.md).

## Example

```rust
use num_core::complex::Complex;
use num_core::{Float, One, Zero};

let z = Complex::new(3.0_f64, 4.0);
assert_eq!(z.norm(), 5.0);
let w = z * Complex::new(0.0, 1.0);          // Complex { re: -4.0, im: 3.0 }
assert_eq!(f64::zero() + f64::one(), 1.0);
assert_eq!(Float::sqrt(2.0_f64), 2.0_f64.sqrt());
```

## Where next

[API reference](api.md) · [fortran-array](../fortran-array/index.md) and [lapack-rs](../lapack-rs/index.md) use `Complex` for the `c` and `z` routines.
