//! `numpy.matlib`: the array constructors that always give two-dimensional arrays (NumPy returns `matrix` objects).

use num_core::{One, Zero};

use crate::error::{NumError, Result};
use crate::ndarray::NdArray;

/// The shape of a `matlib` constructor: one number is a row of that length, two are rows and columns.
fn shape_2d(shape: &[usize]) -> Result<[usize; 2]> {
    match shape {
        [n] => Ok([1, *n]),
        [r, c] => Ok([*r, *c]),
        _ => Err(NumError::value("shape too large to be a matrix.")),
    }
}

/// `numpy.matlib.empty(shape)` (zeros, as everywhere here).
///
/// # Errors
/// `ValueError` for more than two dimensions.
pub fn empty<T: Zero + Clone>(shape: &[usize]) -> Result<NdArray<T>> {
    zeros(shape)
}

/// `numpy.matlib.zeros(shape)`.
///
/// # Errors
/// `ValueError` for more than two dimensions.
pub fn zeros<T: Zero + Clone>(shape: &[usize]) -> Result<NdArray<T>> {
    Ok(crate::zeros(&shape_2d(shape)?))
}

/// `numpy.matlib.ones(shape)`.
///
/// # Errors
/// `ValueError` for more than two dimensions.
pub fn ones<T: One + Clone>(shape: &[usize]) -> Result<NdArray<T>> {
    Ok(crate::ones(&shape_2d(shape)?))
}

/// `numpy.matlib.eye(n, M, k)`.
#[must_use]
pub fn eye<T: Zero + One + Clone>(n: usize, m: Option<usize>, k: isize) -> NdArray<T> {
    crate::eye(n, m, k)
}

/// `numpy.matlib.identity(n)`.
#[must_use]
pub fn identity<T: Zero + One + Clone>(n: usize) -> NdArray<T> {
    crate::identity(n)
}

/// `numpy.matlib.repmat(a, m, n)`: `a` (a vector is one row) repeated `m` times down and `n` times across.
///
/// # Errors
/// `ValueError` for more than two dimensions.
pub fn repmat<T: Clone>(a: &NdArray<T>, m: usize, n: usize) -> Result<NdArray<T>> {
    let a2 = match a.ndim() {
        0 => a.reshape(&[1, 1])?,
        1 => a.reshape(&[1, -1])?,
        2 => a.view(),
        _ => return Err(NumError::value("repmat: more than two dimensions")),
    };
    Ok(crate::tile(&a2, &[m, n]))
}

/// `numpy.matlib.rand(*args)`: uniform random numbers in `[0, 1)` as a matrix, from the given `RandomState`.
///
/// # Errors
/// `ValueError` for more than two dimensions.
pub fn rand(state: &mut crate::random::RandomState, shape: &[usize]) -> Result<NdArray<f64>> {
    Ok(state.random_sample(&shape_2d(shape)?))
}

/// `numpy.matlib.randn(*args)`: standard normal random numbers as a matrix, from the given `RandomState`.
///
/// # Errors
/// `ValueError` for more than two dimensions.
pub fn randn(state: &mut crate::random::RandomState, shape: &[usize]) -> Result<NdArray<f64>> {
    Ok(state.standard_normal(&shape_2d(shape)?))
}
