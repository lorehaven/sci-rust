//! Forces `A + B` to be stored/rounded rather than folded away by the compiler.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lamc3` computes `A + B`. It exists because a handful of callers
//! (`*lals0`, `*lasd8`) rely on a genuine floating-point rounding of an
//! intermediate sum to avoid a specific cancellation, and a compiler is free
//! to fuse or reorder a bare `A + B` written inline in a larger expression in
//! ways that skip that rounding step (e.g. via FMA). Routing the addition
//! through an opaque function call — one the optimiser cannot see into and
//! fuse across — forces the intermediate result to actually be produced.
//!
//! # Arguments
//! - `a`: The first operand.
//! - `b`: The second operand.
//!
//! # Note
//! This crate has no equivalent optimizer-fusion concern to guard against at
//! this call boundary — `a + b` here is a plain, unfused addition regardless
//! — so `lamc3` is implemented directly rather than needing any special
//! `#[inline(never)]`-style suppression; it exists as its own function purely
//! to keep the reference's calling convention (and hence this crate's
//! dependency graph) intact for its callers, not because Rust needs the same
//! trick. This function is part of the LAPACK library.

/// Real Single Precision implementation of `lamc3`
#[must_use]
pub const fn slamc3(a: f32, b: f32) -> f32 {
    a + b
}

/// Real Double Precision implementation of `lamc3`
#[must_use]
pub const fn dlamc3(a: f64, b: f64) -> f64 {
    a + b
}
