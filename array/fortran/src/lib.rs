//! # `FortranArray`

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

/// `FortranArray` implementation.
pub mod array;

/// Handling visualization and formatting of arrays.
pub mod display;

/// Element-wise and range-based indexing.
pub mod index;

/// Implementations of macros for `FortranArray`.
pub mod macros;

pub mod view;

/// prelude module
pub mod prelude {
    pub use crate::array::*;
    pub use crate::view::{AsMat, AsMatMut, MatMut, MatRef};
    pub use crate::{get, slice};
    pub use base_array::prelude::*;
}
