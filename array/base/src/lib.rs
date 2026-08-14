//! # `BaseArray`

#![forbid(unsafe_code)]
#![deny(clippy::all)]
#![deny(clippy::cargo)]
#![deny(clippy::complexity)]
#![deny(clippy::correctness)]
#![deny(clippy::nursery)]
#![deny(clippy::pedantic)]
#![deny(clippy::perf)]
#![deny(clippy::style)]
#![deny(clippy::suspicious)]
#![deny(missing_docs)]
#![deny(missing_debug_implementations)]
#![deny(clippy::missing_panics_doc)]
#![cfg_attr(test, deny(rust_2018_idioms))]

/// `BaseArray` trait.
pub mod array;

/// Base array types.
pub mod element;

/// Element-wise and range-based indexing.
pub mod indexing;

/// Element masking capabilities using logical conditions.
pub mod masking;

/// Real and complex scalar capabilities.
pub mod scalar;

/// Base slice type.
pub mod slice;

/// Slicing operations for extracting subarrays.
pub mod slicing;

/// prelude module
pub mod prelude {
    pub use super::array::*;
    pub use super::element::*;
    pub use super::indexing::*;
    pub use super::masking::*;
    pub use super::scalar::*;
    pub use super::slice::*;
    pub use super::slicing::*;
}
