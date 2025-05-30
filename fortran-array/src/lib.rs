//! # `FortranArray`
//!
//! A representation of a 1D or 2D array similar to Fortran-style arrays for use in scientific computations.
//! The `FortranArray` structure focuses on shape-based multidimensional indexing and provides helper methods
//! for common array operations. Other logical modules can be built upon or extended with this foundational structure.
//!
//! ## Features
//! - Supports only 1D and 2D arrays.
//! - Implements `Clone`, `Debug`, and `Default` traits.
//! - Provides utility methods such as array creation, shape retrieval, flattening, and more.
//!
//! ## Panics
//! The `new` method will assert and panic if the provided `shape` has more than 2 dimensions.
//!
//! ## Crate-Level Lints
//! - Forbids unsafe code.
//! - Denies missing documentation, incorrect practices, and various code inefficiencies flagged by Clippy.
//!
//! ## Modules
//! The following modules are included in the crate and can extend `FortranArray` core functionality:
//! - `display`: Handles visualization and formatting of arrays.
//! - `indexing`: Utilities for element-wise and range-based indexing.
//! - `masking`: Provides element masking capabilities using logical conditions.
//! - `slicing`: Enables slicing operations for extracting subarrays.
//!
//! ## Structs
//! ### `FortranArray`
//! The primary struct provided by this crate. Keeps the array data and shape.
//!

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

/// Handling visualization and formatting of arrays.
pub mod display;
/// Element-wise and range-based indexing.
pub mod index;
/// Implementations of macros for `FortranArray`.
pub mod macros;
/// Element masking capabilities using logical conditions.
pub mod mask;
/// Base numeric type.
pub mod number;
/// Slicing operations for extracting subarrays.
pub mod slice;

/// A representation of a 1D or 2D array with Fortran-style memory layout.
///
/// The struct stores array data as a contiguous vector of f64 values and maintains
/// shape information for multidimensional indexing. Supports arrays of up to 2 dimensions.
///
/// # Fields
/// * `data` - Vector storing the array elements in column-major (Fortran) order
/// * `shape` - Vector containing the dimensions of the array (1 or 2 elements)
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct FortranArray<T: number::Number> {
    data: Vec<T>,
    shape: Vec<usize>,
}

impl <T: number::Number> Default for FortranArray<T> {
    fn default() -> Self {
        Self {
            data: vec![],
            shape: vec![0],
        }
    }
}

impl <T: number::Number> FortranArray<T> {
    /// Creates an empty array with shape `[0]`.
    ///
    /// # Returns
    /// A new empty `FortranArray` instance with no data and default shape.
    #[must_use]
    pub fn empty() -> Self {
        Self::default()
    }

    /// Creates a new array with the specified data and shape.
    ///
    /// # Arguments
    /// * `data` - Slice containing the array elements in column-major (Fortran) order
    /// * `shape` - Slice specifying the dimensions of the array (1 or 2 elements)
    ///
    /// # Panics
    /// Panics if `shape` has more than 2 dimensions.
    #[must_use]
    pub fn new(data: &[T], shape: &[usize]) -> Self {
        assert!(shape.len() <= 2, "Only 1D and 2D arrays are supported");        
        Self {
            data: data.to_vec(),
            shape: shape.to_vec(),
        }
    }

    /// Returns the total number of elements in the array.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns `true` if the array contains no elements.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
    
    /// Returns a vector containing all array elements in column-major order.
    #[must_use]
    pub fn data(&self) -> Vec<T> {
        self.clone().data
    }
    
    /// Returns a vector containing the dimensions of the array.
    #[must_use]
    pub fn shape(&self) -> Vec<usize> {
        self.clone().shape
    }
    
    /// Flattens the array into a 1D array while preserving the element order.
    #[must_use]
    pub fn flatten(&self) -> Self {
        Self::new(&self.data, &[self.data.len()])
    }
}
