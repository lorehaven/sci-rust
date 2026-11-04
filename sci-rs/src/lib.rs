//! # sci-rs
//!
//! SciPy in Rust, on [`num_rs`] (NumPy) and `lapack-rs` (LAPACK). The layout follows SciPy's: `scipy.constants` is
//! [`constants`], `scipy.linalg` is `linalg`, and so on, and a SciPy name is found under the same name here.

#![forbid(unsafe_code)]
#![deny(missing_docs, missing_debug_implementations)]
#![deny(clippy::all)]

pub mod constants;
pub mod linalg;

pub use num_rs::error::{ErrorKind, NumError, Result};
