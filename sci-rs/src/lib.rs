//! # sci-rs
//!
//! SciPy in Rust, on [`num_rs`] (NumPy) and `lapack-rs` (LAPACK). The layout follows SciPy's: `scipy.constants` is
//! [`constants`], `scipy.linalg` is `linalg`, and so on, and a SciPy name is found under the same name here.

#![forbid(unsafe_code)]
#![deny(missing_docs, missing_debug_implementations)]
#![deny(clippy::all)]

pub mod cluster;
pub mod constants;
pub mod differentiate;
pub mod fft;
pub mod fftpack;
pub mod integrate;
pub mod interpolate;
pub mod io;
pub mod linalg;
pub mod ndimage;
pub mod optimize;
pub mod signal;
pub mod sparse;
pub mod spatial;
pub mod special;
pub mod stats;

pub use num_rs::error::{ErrorKind, NumError, Result};
