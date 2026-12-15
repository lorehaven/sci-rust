# scirust-core

The numeric traits and the complex number type that the other SciRust crates are built on, with no dependencies.

The surface follows the `num` / `num-traits` / `num-complex` crates closely enough that code written against those
compiles after a rename, and the arithmetic is the same formula for formula: the LAPACK parity tests of
`scirust-lapack` compare results bit for bit, so `Complex` multiplication, division and `norm` are written exactly as
those crates write them.

- `Zero`, `One`, `Num`, `NumOps`, `NumAssignOps`: the arithmetic tower.
- `ToPrimitive`, `NumCast`, `cast`: lossy-checked numeric conversion.
- `Float`: the floating-point operations, for `f32` and `f64`.
- `complex::Complex` and `complex::ComplexFloat`.

Safe, stable Rust (`#![forbid(unsafe_code)]`). The library is imported as `num_core`.

Part of [sci-rust](https://github.com/lorehaven/sci-rust); documentation: <https://lorehaven.github.io/sci-rust/>.
