//! `scipy.linalg.qz` and `scipy.linalg.ordqz`: the generalised (real) Schur decomposition of a pair of matrices.

use lapack_rs::options::{EigJob, SortEig};
use num_core::Complex;
use num_rs::ndarray::NdArray;

use super::glue::{
    dim, finite, from_fortran, from_lapack, ints, lin_alg, square, to_fortran, value_error, work,
    zeros2,
};
use crate::Result;

/// What `qz` and `ordqz` return: `A = Q AA Z^T`, `B = Q BB Z^T`.
#[derive(Clone, Debug, PartialEq)]
pub struct Qz {
    /// The quasi-upper triangular form of `A`.
    pub aa: NdArray<f64>,
    /// The upper triangular form of `B`.
    pub bb: NdArray<f64>,
    /// The generalised eigenvalues are `alpha / beta`.
    pub alpha: Vec<Complex<f64>>,
    /// See `alpha`.
    pub beta: Vec<f64>,
    /// The left Schur vectors.
    pub q: NdArray<f64>,
    /// The right Schur vectors.
    pub z: NdArray<f64>,
}

fn pair(a: &NdArray<f64>, b: &NdArray<f64>) -> Result<usize> {
    let n = square(a).map_err(|_| value_error("Array dimensions must be square and agree"))?;
    if square(b).map_err(|_| value_error("Array dimensions must be square and agree"))? != n {
        return Err(value_error("Array dimensions must be square and agree"));
    }
    finite(a)?;
    finite(b)?;
    Ok(n)
}

/// `scipy.linalg.qz(A, B)` (real output): the generalised Schur form of the pair.
///
/// # Errors
/// `LinAlgError` if the QZ iteration fails; `ValueError` unless the matrices are square and of one order, or have infinities.
pub fn qz(a: &NdArray<f64>, b: &NdArray<f64>) -> Result<Qz> {
    use fortran_array::prelude::*;
    let n = pair(a, b)?;
    if n == 0 {
        return Ok(Qz {
            aa: a.copy(),
            bb: b.copy(),
            alpha: Vec::new(),
            beta: Vec::new(),
            q: a.copy(),
            z: a.copy(),
        });
    }
    let (mut fa, mut fb) = (to_fortran(a)?, to_fortran(b)?);
    let (mut ar, mut ai, mut be) = (work(n), work(n), work(n));
    let (mut vsl, mut vsr) = (zeros2(n, n), zeros2(n, n));
    let mut w = work(
        usize::try_from(lapack_rs::gges::dgges_work_size(dim(n), EigJob::Vectors))
            .unwrap_or(1)
            .max(8 * n + 16),
    );
    let mut bwork = vec![false; n];
    let (_, info) = lapack_rs::gges::dgges(
        EigJob::Vectors,
        EigJob::Vectors,
        SortEig::NotSorted,
        &mut |_, _, _| false,
        dim(n),
        &mut fa,
        dim(n),
        &mut fb,
        dim(n),
        &mut ar,
        &mut ai,
        &mut be,
        &mut vsl,
        dim(n),
        &mut vsr,
        dim(n),
        &mut w,
        &mut bwork,
    )
    .map_err(|e| from_lapack(&e))?;
    if info > 0 {
        return Err(lin_alg(
            "The QZ iteration failed or something other than QZ iteration failed",
        ));
    }
    let alpha = ar.get_data()[..n]
        .iter()
        .zip(&ai.get_data()[..n])
        .map(|(&r, &i)| Complex::new(r, i))
        .collect();
    Ok(Qz {
        aa: from_fortran(&fa, n, n, n)?,
        bb: from_fortran(&fb, n, n, n)?,
        alpha,
        beta: be.get_data()[..n].to_vec(),
        q: from_fortran(&vsl, n, n, n)?,
        z: from_fortran(&vsr, n, n, n)?,
    })
}

/// How `ordqz` selects the eigenvalues it moves to the top left.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QzSort {
    /// `'lhp'`: real part of `alpha / beta` negative.
    LeftHalfPlane,
    /// `'rhp'`: real part positive.
    RightHalfPlane,
    /// `'iuc'`: inside the unit circle.
    InsideUnitCircle,
    /// `'ouc'`: outside the unit circle (infinite eigenvalues included).
    OutsideUnitCircle,
}

impl QzSort {
    /// Parses SciPy's `sort`.
    ///
    /// # Errors
    /// `ValueError` for another name.
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "lhp" => Ok(Self::LeftHalfPlane),
            "rhp" => Ok(Self::RightHalfPlane),
            "iuc" => Ok(Self::InsideUnitCircle),
            "ouc" => Ok(Self::OutsideUnitCircle),
            _ => Err(value_error(
                "sort parameter must be None, a callable, or one of ('lhp','rhp','iuc','ouc')",
            )),
        }
    }

    fn selects(self, x: Complex<f64>, y: f64) -> bool {
        match self {
            Self::LeftHalfPlane => y != 0.0 && (x / Complex::new(y, 0.0)).re < 0.0,
            Self::RightHalfPlane => y != 0.0 && (x / Complex::new(y, 0.0)).re > 0.0,
            Self::InsideUnitCircle => y != 0.0 && (x / Complex::new(y, 0.0)).norm() < 1.0,
            Self::OutsideUnitCircle => {
                if y == 0.0 {
                    x != Complex::new(0.0, 0.0)
                } else {
                    (x / Complex::new(y, 0.0)).norm() > 1.0
                }
            }
        }
    }
}

/// `scipy.linalg.ordqz(A, B, sort)` (real output): the generalised Schur form with the selected eigenvalues in the leading block.
///
/// # Errors
/// As [`qz`]; `ValueError` if the reordering fails.
pub fn ordqz(a: &NdArray<f64>, b: &NdArray<f64>, sort: QzSort) -> Result<Qz> {
    use fortran_array::prelude::*;
    let f = qz(a, b)?;
    let n = f.aa.shape()[0];
    if n == 0 {
        return Ok(f);
    }
    let select: Vec<bool> = f
        .alpha
        .iter()
        .zip(&f.beta)
        .map(|(&x, &y)| sort.selects(x, y))
        .collect();
    let (mut fa, mut fb) = (to_fortran(&f.aa)?, to_fortran(&f.bb)?);
    let (mut fq, mut fz) = (to_fortran(&f.q)?, to_fortran(&f.z)?);
    let (mut ar, mut ai, mut be) = (work(n), work(n), work(n));
    let (mut pl, mut pr) = (0.0, 0.0);
    let mut dif = work(2);
    let mut w = work(4 * n + 16);
    let mut iw = ints(4 * n + 16);
    let (_, info) = lapack_rs::tgsen::dtgsen(
        0,
        true,
        true,
        &select,
        dim(n),
        &mut fa,
        dim(n),
        &mut fb,
        dim(n),
        &mut ar,
        &mut ai,
        &mut be,
        &mut fq,
        dim(n),
        &mut fz,
        dim(n),
        &mut pl,
        &mut pr,
        &mut dif,
        &mut w,
        &mut iw,
    )
    .map_err(|e| from_lapack(&e))?;
    if info == 1 {
        return Err(value_error(
            "Reordering of (A, B) failed because the transformed matrix pair (A, B) would be too far from generalized Schur form",
        ));
    }
    let alpha = ar.get_data()[..n]
        .iter()
        .zip(&ai.get_data()[..n])
        .map(|(&r, &i)| Complex::new(r, i))
        .collect();
    Ok(Qz {
        aa: from_fortran(&fa, n, n, n)?,
        bb: from_fortran(&fb, n, n, n)?,
        alpha,
        beta: be.get_data()[..n].to_vec(),
        q: from_fortran(&fq, n, n, n)?,
        z: from_fortran(&fz, n, n, n)?,
    })
}
