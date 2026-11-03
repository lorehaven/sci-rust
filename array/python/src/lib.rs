//! # `PythonArray`
//!
//! A Python `list` in Rust: `append`, `insert`, `remove`, `pop`, `index`, `count`, `sort`, `reverse`, `copy`, `clear`,
//! `+`, `*`, `in`, negative indexes, slices (`a[1:3]`, `a[::-1]`, slice assignment and deletion), comparison, `repr`, and
//! the built-ins that take a list (`len`, `sorted`, `reversed`, `min`, `max`, `sum`, `any`, `all`, `zip`, `enumerate`, `map`,
//! `filter`, `reduce`, `range`).
//!
//! It is the list, not a `NumPy` array: one dimension, any element type, no shape. A list of lists is a
//! `PythonArray<PythonArray<T>>`. Where Python raises an exception the method returns a [`ListError`] with the exception's
//! name and message (`a[i]` panics, like `Vec`'s indexing); where Python would share an object the list holds a clone.
//!
//! ```
//! use python_array::prelude::*;
//!
//! let mut a = list![3, 1, 2];
//! a.append(5);
//! a.sort(false);
//! assert_eq!(a.to_string(), "[1, 2, 3, 5]");
//! assert_eq!(a.slice(Slice::all().by(-1)).unwrap().to_string(), "[5, 3, 2, 1]");
//! assert_eq!(a.pop().unwrap(), 5);
//! assert!(a.remove(&9).is_err());              // ValueError: list.remove(x): x not in list
//! ```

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
#![allow(clippy::module_name_repetitions, clippy::similar_names)]

/// `PythonArray` implementation.
pub mod array;

/// `repr` and `str`.
pub mod display;
mod printable;

/// The exceptions.
pub mod error;

/// Integer indexes.
pub mod index;

/// The list methods, operators and built-ins.
pub mod ops;

/// Slices.
pub mod slice;

pub use array::PythonArray;
pub use error::{ErrorKind, ListError, Result};
pub use slice::Slice;

/// prelude module
pub mod prelude {
    pub use super::array::PythonArray;
    pub use super::display::PyRepr;
    pub use super::error::{ErrorKind, ListError};
    pub use super::index::PyInt;
    pub use super::list;
    pub use super::ops::builtins::Truthy;
    pub use super::ops::prelude::*;
    pub use super::slice::Slice;
}
