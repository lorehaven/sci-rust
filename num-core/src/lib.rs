//! # `num-core`
//!
//! The numeric traits and the complex number type the rest of the workspace is
//! built on, with no dependencies.
//!
//! The surface follows the `num` / `num-traits` / `num-complex` crates it
//! replaces closely enough that code written against those compiles after a
//! rename, and the arithmetic is the same formula for formula: the LAPACK
//! parity tests compare results bit for bit, so `Complex` multiplication,
//! division and `norm` here are written exactly as those crates write them.
//!
//! - [`Zero`], [`One`], [`Num`], [`NumOps`], [`NumAssignOps`]: the arithmetic
//!   tower. [`Num`] is deliberately without `Rem`.
//! - [`ToPrimitive`], [`NumCast`], [`cast`]: lossy-checked numeric conversion.
//! - [`Float`]: the floating-point operations, implemented for `f32` and `f64`.
//! - [`complex::Complex`] and [`complex::ComplexFloat`].

#![cfg_attr(not(feature = "unsafe"), forbid(unsafe_code))]
#![cfg_attr(
    feature = "unsafe",
    deny(unsafe_op_in_unsafe_fn, clippy::undocumented_unsafe_blocks)
)]
#![deny(missing_docs)]
#![deny(missing_debug_implementations)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::suboptimal_flops,
    clippy::float_cmp,
    clippy::similar_names,
    clippy::many_single_char_names
)]

pub mod complex;
mod float;
mod identities;
mod primitive;
pub mod simd;

pub use complex::Complex;
pub use float::Float;
pub use identities::{Num, NumAssignOps, NumOps, One, Zero};
pub use primitive::{NumCast, ToPrimitive, cast};

/// Paths that mirror `num::traits`.
pub mod traits {
    pub use crate::float::Float;
    pub use crate::identities::{Num, NumAssignOps, NumOps, One, Zero};
    pub use crate::primitive::{NumCast, ToPrimitive, cast};
}
