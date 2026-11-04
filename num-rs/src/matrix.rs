//! `numpy.matrix`: a two-dimensional array for which `*` is the matrix product, and for which reductions with an axis stay
//! two-dimensional. Also `asmatrix` and `bmat`.

#![allow(non_snake_case)]

use std::fmt;
use std::ops::{Add, Mul, Sub};

use num_core::{Complex, One, Zero};

use crate::error::{NumError, Result};
use crate::ndarray::NdArray;
use crate::promotion::Number;

/// `numpy.matrix`.
#[derive(Clone, Debug)]
pub struct Matrix<T> {
    a: NdArray<T>,
}

fn two_d<T: Clone>(a: &NdArray<T>) -> Result<NdArray<T>> {
    match a.ndim() {
        0 => a.reshape(&[1, 1]),
        1 => a.reshape(&[1, -1]),
        2 => Ok(a.view()),
        _ => Err(NumError::value("shape too large to be a matrix.")),
    }
}

/// `numpy.asmatrix(data)`: the data as a matrix, without copying when it already is two-dimensional.
///
/// # Errors
/// `ValueError` for more than two dimensions.
pub fn asmatrix<T: Clone>(data: &NdArray<T>) -> Result<Matrix<T>> {
    Ok(Matrix { a: two_d(data)? })
}

/// `numpy.bmat(obj)`: a matrix made of blocks, rows of blocks given as lists.
///
/// # Errors
/// `ValueError` if the blocks do not fit.
pub fn bmat<T: Clone>(blocks: &[&[&Matrix<T>]]) -> Result<Matrix<T>> {
    let rows: Vec<NdArray<T>> = blocks
        .iter()
        .map(|row| {
            let parts: Vec<&NdArray<T>> = row.iter().map(|m| &m.a).collect();
            crate::concatenate(&parts, -1)
        })
        .collect::<Result<_>>()?;
    let refs: Vec<&NdArray<T>> = rows.iter().collect();
    Ok(Matrix {
        a: crate::concatenate(&refs, 0)?,
    })
}

impl<T: Clone> Matrix<T> {
    /// `numpy.matrix(data)`: a copy of the data as a matrix (a vector is one row).
    ///
    /// # Errors
    /// `ValueError` for more than two dimensions.
    pub fn new(data: &NdArray<T>) -> Result<Self> {
        Ok(Self {
            a: two_d(&data.copy())?,
        })
    }

    /// `matrix.shape`.
    #[must_use]
    pub fn shape(&self) -> [usize; 2] {
        [self.a.shape()[0], self.a.shape()[1]]
    }

    /// `matrix.A`: the matrix as a (two-dimensional) array.
    #[must_use]
    pub fn A(&self) -> NdArray<T> {
        self.a.view()
    }

    /// `matrix.A1`: the elements as a one-dimensional array.
    #[must_use]
    pub fn A1(&self) -> NdArray<T> {
        NdArray::from_values(self.a.to_vec())
    }

    /// `matrix.getA()`.
    #[must_use]
    pub fn getA(&self) -> NdArray<T> {
        self.A()
    }

    /// `matrix.getA1()`.
    #[must_use]
    pub fn getA1(&self) -> NdArray<T> {
        self.A1()
    }

    /// `matrix.T`: the transpose.
    #[must_use]
    pub fn T(&self) -> Self {
        Self { a: self.a.t() }
    }

    /// `matrix.getT()`.
    #[must_use]
    pub fn getT(&self) -> Self {
        self.T()
    }

    /// `matrix.ravel()`: one row.
    #[must_use]
    pub fn ravel(&self) -> Self {
        Self {
            a: self
                .A1()
                .reshape(&[1, -1])
                .unwrap_or_else(|_| unreachable!("one row")),
        }
    }

    /// `matrix.flatten()`: one row (a copy).
    #[must_use]
    pub fn flatten(&self) -> Self {
        self.ravel()
    }

    /// `matrix.squeeze()`: the matrix, with axes of length one dropped when the result is still two-dimensional.
    #[must_use]
    pub fn squeeze(&self) -> Self {
        self.clone()
    }

    /// `matrix.tolist()`.
    #[must_use]
    pub fn tolist(&self) -> Vec<Vec<T>> {
        let [r, c] = self.shape();
        let v = self.a.to_vec();
        (0..r).map(|i| v[i * c..(i + 1) * c].to_vec()).collect()
    }

    /// `matrix[i, j]`.
    ///
    /// # Errors
    /// `IndexError` if out of bounds.
    pub fn get(&self, i: isize, j: isize) -> Result<T> {
        self.a.get(&[i, j])
    }

    /// `matrix[i]`: row `i` as a matrix of one row.
    ///
    /// # Errors
    /// `IndexError` if out of bounds.
    pub fn row(&self, i: isize) -> Result<Self> {
        Ok(Self {
            a: two_d(&self.a.slice(&[crate::ndarray::Idx::At(i)])?)?,
        })
    }

    /// The reduction of an array along an axis, back to two dimensions (`None`: the matrix of that one value).
    fn reduced<U: Clone>(&self, r: NdArray<U>, axis: Option<isize>) -> Result<NdArray<U>> {
        match axis {
            None => r.reshape(&[1, 1]),
            Some(ax) => {
                let ax = crate::ndarray::normalize_axis_public(ax, 2)?;
                r.expand_dims(isize::try_from(ax).unwrap_or(0))
            }
        }
    }
}

impl<T: Clone + Zero + Add<Output = T>> Matrix<T> {
    /// `matrix.sum(axis)`: a scalar for `None`, else a matrix.
    ///
    /// # Errors
    /// `AxisError` if the axis is out of range.
    pub fn sum(&self, axis: Option<isize>) -> Result<Reduced<T>> {
        let r = self.a.sum(axis)?;
        Reduced::new(self, r, axis)
    }
}

/// What a matrix reduction gives: a scalar over all elements, else a matrix.
#[derive(Clone, Debug)]
pub enum Reduced<T> {
    /// `axis=None`.
    Scalar(T),
    /// `axis=0` (one row) or `axis=1` (one column).
    Matrix(Matrix<T>),
}

impl<T: Clone> Reduced<T> {
    fn new(m: &Matrix<T>, r: NdArray<T>, axis: Option<isize>) -> Result<Self> {
        match axis {
            None => Ok(Self::Scalar(r.item()?)),
            Some(_) => Ok(Self::Matrix(Matrix {
                a: m.reduced(r, axis)?,
            })),
        }
    }
}

impl<T: Clone + PartialOrd + 'static> Matrix<T> {
    /// `matrix.max(axis)`.
    ///
    /// # Errors
    /// `AxisError` if the axis is out of range.
    pub fn max(&self, axis: Option<isize>) -> Result<Reduced<T>> {
        Reduced::new(self, self.a.max(axis)?, axis)
    }

    /// `matrix.min(axis)`.
    ///
    /// # Errors
    /// `AxisError` if the axis is out of range.
    pub fn min(&self, axis: Option<isize>) -> Result<Reduced<T>> {
        Reduced::new(self, self.a.min(axis)?, axis)
    }

    /// `matrix.argmax(axis)`: a matrix of positions, or the position in the flattened matrix.
    ///
    /// # Errors
    /// `AxisError` if the axis is out of range.
    pub fn argmax(&self, axis: Option<isize>) -> Result<Reduced<usize>> {
        let r = self.a.argmax(axis)?;
        let me = Matrix {
            a: self.a.map(|_| 0_usize),
        };
        Reduced::new(&me, r, axis)
    }

    /// `matrix.argmin(axis)`.
    ///
    /// # Errors
    /// `AxisError` if the axis is out of range.
    pub fn argmin(&self, axis: Option<isize>) -> Result<Reduced<usize>> {
        let r = self.a.argmin(axis)?;
        let me = Matrix {
            a: self.a.map(|_| 0_usize),
        };
        Reduced::new(&me, r, axis)
    }
}

impl<T: Clone + num_core::ToPrimitive + 'static> Matrix<T> {
    /// `matrix.mean(axis)`.
    ///
    /// # Errors
    /// `AxisError` if the axis is out of range.
    pub fn mean(&self, axis: Option<isize>) -> Result<Reduced<f64>> {
        let r = self.a.mean(axis)?;
        let me = Matrix {
            a: self.a.map(|_| 0.0_f64),
        };
        Reduced::new(&me, r, axis)
    }

    /// `matrix.var(axis)`.
    ///
    /// # Errors
    /// `AxisError` if the axis is out of range.
    pub fn var(&self, axis: Option<isize>) -> Result<Reduced<f64>> {
        let r = self.a.var(axis)?;
        let me = Matrix {
            a: self.a.map(|_| 0.0_f64),
        };
        Reduced::new(&me, r, axis)
    }

    /// `matrix.std(axis)`.
    ///
    /// # Errors
    /// `AxisError` if the axis is out of range.
    pub fn std(&self, axis: Option<isize>) -> Result<Reduced<f64>> {
        let r = self.a.std(axis)?;
        let me = Matrix {
            a: self.a.map(|_| 0.0_f64),
        };
        Reduced::new(&me, r, axis)
    }
}

impl<T: Clone + PartialEq> PartialEq for Matrix<T> {
    fn eq(&self, other: &Self) -> bool {
        self.a == other.a
    }
}

impl Matrix<f64> {
    /// `matrix.I`: the inverse (the pseudo-inverse of a matrix that is not square).
    ///
    /// # Errors
    /// `LinAlgError` for a singular matrix.
    pub fn I(&self) -> Result<Self> {
        let [r, c] = self.shape();
        let inv = if r == c {
            crate::linalg::inv(&self.a)?
        } else {
            crate::linalg::pinv(&self.a, None, false)?
        };
        Ok(Self { a: inv })
    }

    /// `matrix.getI()`.
    ///
    /// # Errors
    /// `LinAlgError` for a singular matrix.
    pub fn getI(&self) -> Result<Self> {
        self.I()
    }

    /// `matrix.H`: the conjugate transpose (the transpose, for real numbers).
    #[must_use]
    pub fn H(&self) -> Self {
        self.T()
    }

    /// `matrix.getH()`.
    #[must_use]
    pub fn getH(&self) -> Self {
        self.T()
    }

    /// `matrix ** n` (`numpy.linalg.matrix_power`).
    ///
    /// # Errors
    /// `LinAlgError` for a singular matrix and a negative power, `ValueError` if not square.
    pub fn pow(&self, n: i64) -> Result<Self> {
        Ok(Self {
            a: crate::linalg::matrix_power(&self.a, n)?,
        })
    }
}

impl Matrix<Complex<f64>> {
    /// `matrix.H`: the conjugate transpose.
    #[must_use]
    pub fn H(&self) -> Self {
        Self {
            a: self.a.t().conj(),
        }
    }

    /// `matrix.getH()`.
    #[must_use]
    pub fn getH(&self) -> Self {
        self.H()
    }
}

impl<T: Number + One> Mul<&Matrix<T>> for &Matrix<T> {
    type Output = Matrix<T>;

    /// The matrix product (not the elementwise one).
    ///
    /// # Panics
    /// If the shapes do not fit.
    fn mul(self, rhs: &Matrix<T>) -> Matrix<T> {
        let product = crate::matmul(&self.a, &rhs.a).unwrap_or_else(|e| panic!("{e}"));
        Matrix { a: product }
    }
}

impl<T: Number> Add<&Matrix<T>> for &Matrix<T> {
    type Output = Matrix<T>;

    fn add(self, rhs: &Matrix<T>) -> Matrix<T> {
        Matrix {
            a: &self.a + &rhs.a,
        }
    }
}

impl<T: Number> Sub<&Matrix<T>> for &Matrix<T> {
    type Output = Matrix<T>;

    fn sub(self, rhs: &Matrix<T>) -> Matrix<T> {
        Matrix {
            a: &self.a - &rhs.a,
        }
    }
}

impl<T: crate::printing::PrintElem> fmt::Display for Matrix<T> {
    /// `str(m)`: the elements as `str(array)` writes them.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&crate::printing::array_str(&self.a))
    }
}

impl<T: crate::printing::PrintElem> Matrix<T> {
    /// `repr(m)`: `matrix([[1., 2.],\n        [3., 4.]])`.
    #[must_use]
    pub fn repr(&self) -> String {
        let options = crate::printing::get_printoptions();
        let body = crate::printing::array2string(&self.a, Some(&options), ", ", "matrix(", ")");
        let name = <T as crate::dtype::HasDType>::dtype().name();
        let implied = matches!(name, "int64" | "float64" | "complex128" | "bool");
        if implied {
            format!("matrix({body})")
        } else {
            format!("matrix({body}, dtype={name})")
        }
    }
}
