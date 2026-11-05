//! `scipy.sparse.linalg.LinearOperator` and `aslinearoperator`: matrix-free operators.

use std::rc::Rc;

use super::matrix::CsrMatrix;
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

type VecFn = Rc<dyn Fn(&[f64]) -> Vec<f64>>;

/// A boxed action on vectors, for [`LinearOperator::new`].
pub type BoxedAction = Box<dyn Fn(&[f64]) -> Vec<f64>>;

/// A linear operator defined by its action on vectors (and, optionally, that of its transpose).
#[derive(Clone)]
pub struct LinearOperator {
    shape: (usize, usize),
    matvec: VecFn,
    rmatvec: Option<VecFn>,
}

impl LinearOperator {
    /// An operator of the given `shape` (rows, columns) from `matvec` and, optionally, `rmatvec` (the action of the transpose).
    #[must_use]
    pub fn new(
        shape: (usize, usize),
        matvec: impl Fn(&[f64]) -> Vec<f64> + 'static,
        rmatvec: Option<BoxedAction>,
    ) -> Self {
        Self {
            shape,
            matvec: Rc::new(matvec),
            rmatvec: rmatvec.map(|f| -> VecFn { Rc::from(f) }),
        }
    }

    /// The shape `(rows, columns)`.
    #[must_use]
    pub fn shape(&self) -> (usize, usize) {
        self.shape
    }

    /// `A x`.
    ///
    /// # Errors
    /// `ValueError` for a vector of the wrong length.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.shape.1 {
            return Err(value_error("dimension mismatch"));
        }
        Ok((self.matvec)(x))
    }

    /// `A^T x`.
    ///
    /// # Errors
    /// `ValueError` for a vector of the wrong length or an operator without `rmatvec`.
    pub fn rmatvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.shape.0 {
            return Err(value_error("dimension mismatch"));
        }
        let f = self
            .rmatvec
            .as_ref()
            .ok_or_else(|| value_error("rmatvec is not defined"))?;
        Ok(f(x))
    }

    /// `A X` for a matrix given by its columns.
    ///
    /// # Errors
    /// `ValueError` for a column of the wrong length.
    pub fn matmat(&self, columns: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
        columns.iter().map(|c| self.matvec(c)).collect()
    }

    /// The transpose (equal to the adjoint, the operators being real).
    ///
    /// # Errors
    /// `ValueError` for an operator without `rmatvec`.
    pub fn transpose(&self) -> Result<Self> {
        let r = self
            .rmatvec
            .clone()
            .ok_or_else(|| value_error("rmatvec is not defined"))?;
        Ok(Self {
            shape: (self.shape.1, self.shape.0),
            matvec: r,
            rmatvec: Some(self.matvec.clone()),
        })
    }

    /// The product `self * other`.
    ///
    /// # Errors
    /// `ValueError` unless the shapes are compatible.
    pub fn dot(&self, other: &Self) -> Result<Self> {
        if self.shape.1 != other.shape.0 {
            return Err(value_error("dimension mismatch"));
        }
        let (a, b) = (self.matvec.clone(), other.matvec.clone());
        let rmatvec: Option<VecFn> = match (&self.rmatvec, &other.rmatvec) {
            (Some(ra), Some(rb)) => {
                let (ra, rb) = (ra.clone(), rb.clone());
                Some(Rc::new(move |x: &[f64]| rb(&ra(x))))
            }
            _ => None,
        };
        Ok(Self {
            shape: (self.shape.0, other.shape.1),
            matvec: Rc::new(move |x: &[f64]| a(&b(x))),
            rmatvec,
        })
    }

    /// The sum `self + other`.
    ///
    /// # Errors
    /// `ValueError` unless the shapes agree.
    pub fn add(&self, other: &Self) -> Result<Self> {
        if self.shape != other.shape {
            return Err(value_error("cannot add operators of different shapes"));
        }
        let (a, b) = (self.matvec.clone(), other.matvec.clone());
        let rmatvec: Option<VecFn> = match (&self.rmatvec, &other.rmatvec) {
            (Some(ra), Some(rb)) => {
                let (ra, rb) = (ra.clone(), rb.clone());
                Some(Rc::new(move |x: &[f64]| {
                    ra(x).iter().zip(rb(x)).map(|(p, q)| p + q).collect()
                }))
            }
            _ => None,
        };
        Ok(Self {
            shape: self.shape,
            matvec: Rc::new(move |x: &[f64]| a(x).iter().zip(b(x)).map(|(p, q)| p + q).collect()),
            rmatvec,
        })
    }

    /// The operator times the scalar `c`.
    #[must_use]
    pub fn scale(&self, c: f64) -> Self {
        let a = self.matvec.clone();
        let rmatvec: Option<VecFn> = self.rmatvec.as_ref().map(|r| {
            let r = r.clone();
            Rc::new(move |x: &[f64]| r(x).iter().map(|v| c * v).collect()) as VecFn
        });
        Self {
            shape: self.shape,
            matvec: Rc::new(move |x: &[f64]| a(x).iter().map(|v| c * v).collect()),
            rmatvec,
        }
    }
}

impl std::fmt::Debug for LinearOperator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "<{}x{} LinearOperator>", self.shape.0, self.shape.1)
    }
}

/// `scipy.sparse.linalg.aslinearoperator(A)`: the operator of a sparse matrix.
#[must_use]
pub fn aslinearoperator(a: &CsrMatrix) -> LinearOperator {
    let (m, t) = (a.clone(), a.clone());
    LinearOperator {
        shape: (a.nrows, a.ncols),
        matvec: Rc::new(move |x: &[f64]| m.matvec(x).unwrap_or_default()),
        rmatvec: Some(Rc::new(move |x: &[f64]| t.rmatvec(x).unwrap_or_default())),
    }
}

/// `scipy.sparse.linalg.aslinearoperator(A)` for a dense matrix given by its rows.
///
/// # Errors
/// `ValueError` for a ragged matrix.
pub fn aslinearoperator_dense(rows: &[Vec<f64>]) -> Result<LinearOperator> {
    let n = rows.first().map_or(0, Vec::len);
    if rows.iter().any(|r| r.len() != n) {
        return Err(value_error("the matrix must be rectangular"));
    }
    let (a, b) = (rows.to_vec(), rows.to_vec());
    Ok(LinearOperator {
        shape: (rows.len(), n),
        matvec: Rc::new(move |x: &[f64]| {
            a.iter()
                .map(|r| r.iter().zip(x).map(|(p, q)| p * q).sum())
                .collect()
        }),
        rmatvec: Some(Rc::new(move |x: &[f64]| {
            (0..n)
                .map(|j| b.iter().zip(x).map(|(r, xi)| r[j] * xi).sum())
                .collect()
        })),
    })
}
