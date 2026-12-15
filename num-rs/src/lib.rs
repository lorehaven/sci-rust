//! # num-rs
//!
//! NumPy in Rust. The layout follows NumPy's: `numpy.zeros` is [`zeros`], `numpy.ndarray` is [`ndarray::NdArray`],
//! `numpy.concatenate` is [`concatenate`], and so on, so that a NumPy name is found under the same name here.
//!
//! An [`ndarray::NdArray`] is what NumPy's is: a shape, strides and an offset over a shared buffer. Basic slicing,
//! `reshape` (of a contiguous array), `transpose`, `broadcast_to` and the like return *views* of the same buffer, and
//! writing through a view changes the array it came from. The element type is a Rust type (`f64`, `i32`, `bool`, ...) in
//! place of NumPy's runtime `dtype`.
//!
//! ```
//! use num_rs::prelude::*;
//!
//! let a = arange(0.0, 6.0, 1.0).unwrap().reshape(&[2, 3]).unwrap();
//! let t = a.t();                                    // a view
//! assert_eq!(t.shape(), [3, 2]);
//! a.slice(&[Idx::from(0), Idx::all()]).unwrap().fill(9.0).unwrap();   // a[0, :] = 9
//! assert_eq!(t.get(&[2, 0]).unwrap(), 9.0);        // seen through the view
//! assert_eq!(a.sum(None).unwrap().to_vec(), [9.0 + 9.0 + 9.0 + 3.0 + 4.0 + 5.0]);
//! ```

#![cfg_attr(not(feature = "unsafe"), forbid(unsafe_code))]
#![cfg_attr(
    feature = "unsafe",
    deny(unsafe_op_in_unsafe_fn, clippy::undocumented_unsafe_blocks)
)]
#![deny(missing_docs, missing_debug_implementations)]
#![deny(clippy::all)]

mod bitwise;
mod constants;
mod creation;
pub mod datetime;
pub mod deflate;
pub mod dtype;
pub mod dtypes;
mod einsum;
pub mod emath;
pub mod error;
mod errstate;
pub mod exceptions;
mod fastmath;
pub mod fft;
mod functional;
mod index_tricks;
mod indexing;
mod io;
mod iterators;
mod kwargs;
#[path = "numpy_lib.rs"]
pub mod lib;
pub mod linalg;
mod logic;
pub mod ma;
mod manipulation;
mod math;
pub mod matlib;
mod matrix;
mod nanfuncs;
pub mod ndarray;
mod npyio;
mod parallel;
mod pool;
mod vecmath;
mod vecmath32;
pub use parallel::{num_threads, set_num_threads};
mod poly;
pub mod polynomial;
pub mod printing;
mod products;
pub mod promotion;
mod radix;
mod radix_keys;
pub mod random;
pub mod regex;
mod scalars;
mod sets;
mod sorting;
mod statistics;
pub mod strings;
pub mod testing;
mod textio;
pub mod ufunc;
mod vector;
pub mod version;
mod widest;
mod windows;

// NumPy's functions live at the top level: `numpy.zeros` is `num_rs::zeros`.
#[doc(inline)]
pub use bitwise::*;
#[doc(inline)]
pub use constants::*;
#[doc(inline)]
pub use creation::*;
#[doc(inline)]
pub use datetime::*;
#[doc(inline)]
pub use dtype::{
    can_cast, common_type, finfo, iinfo, isdtype, issubdtype, min_scalar_type, mintypecode,
    promote_types, result_type, typename,
};
#[doc(inline)]
pub use einsum::*;
#[doc(inline)]
pub use errstate::*;
#[doc(inline)]
pub use functional::*;
#[doc(inline)]
pub use index_tricks::*;
#[doc(inline)]
pub use indexing::*;
#[doc(inline)]
pub use io::*;
#[doc(inline)]
pub use iterators::*;

pub use kwargs::*;
#[doc(inline)]
pub use logic::*;
#[doc(inline)]
pub use manipulation::*;
#[doc(inline)]
pub use math::*;
#[doc(inline)]
pub use matrix::*;
#[doc(inline)]
pub use nanfuncs::*;
#[doc(inline)]
pub use ndarray::ArrayData;
pub use ndarray::broadcast_shapes;
#[doc(inline)]
pub use npyio::*;
#[doc(inline)]
pub use poly::*;
#[doc(inline)]
pub use printing::*;
#[doc(inline)]
pub use products::*;
#[doc(inline)]
pub use scalars::*;
#[doc(inline)]
pub use sets::*;
#[doc(inline)]
pub use sorting::*;
#[doc(inline)]
pub use statistics::*;
#[doc(inline)]
pub use textio::*;
#[doc(inline)]
pub use windows::*;

/// The names most programs want.
pub mod prelude {
    pub use crate::bitwise::*;
    pub use crate::creation::*;
    pub use crate::dtype::{
        Bytes, DType, Promote, can_cast, common_type, finfo, iinfo, isdtype, issubdtype,
        min_scalar_type, min_scalar_type_bool, min_scalar_type_complex, min_scalar_type_float,
        min_scalar_type_int, mintypecode, promote_types, result_type, typename,
    };
    pub use crate::einsum::*;
    pub use crate::error::{ErrorKind, NumError, Result};
    pub use crate::errstate::*;
    pub use crate::functional::*;
    pub use crate::index_tricks::*;
    pub use crate::indexing::*;
    pub use crate::io::*;
    pub use crate::iterators::*;
    pub use crate::kwargs::*;
    pub use crate::logic::*;
    pub use crate::manipulation::*;
    pub use crate::math::*;
    pub use crate::matrix::*;
    pub use crate::nanfuncs::*;
    pub use crate::ndarray::broadcast_shapes;
    pub use crate::ndarray::{ArrayData, Flags, Idx, NdArray, Nested};
    pub use crate::npyio::*;
    pub use crate::poly::*;
    pub use crate::printing::*;
    pub use crate::products::*;
    pub use crate::promotion::{Cast, Number, ResultType};
    pub use crate::sets::*;
    pub use crate::sorting::*;
    pub use crate::statistics::*;
    pub use crate::textio::*;
    pub use crate::ufunc::Ufunc;
    pub use crate::windows::*;
}
