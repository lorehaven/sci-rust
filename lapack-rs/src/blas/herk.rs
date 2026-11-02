//! Hermitian rank-k update: `herk`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `herk` performs one of the Hermitian rank-k operations
//!
//! ```text
//! C := alpha * A * Aᴴ + beta * C,   or   C := alpha * Aᴴ * A + beta * C,
//! ```
//!
//! where `alpha` and `beta` are **real** scalars, `C` is an `n` by `n`
//! Hermitian matrix and `A` is `n` by `k` (first form) or `k` by `n` (second).
//! Only the triangle named by `uplo` is referenced, and the imaginary part of
//! the diagonal of `C` is kept zero throughout, as a Hermitian matrix requires.
//!
//! # Arguments
//! - `uplo`: Which triangle of `C` is written, [`Uplo::Upper`] or [`Uplo::Lower`].
//! - `trans`: [`Trans::NoTranspose`] for `A*Aᴴ`, [`Trans::ConjugateTranspose`]
//!   for `Aᴴ*A`. [`Trans::Transpose`] is rejected (`INFO = -2`).
//! - `n`: The order of `C`. Must be `>= 0`.
//! - `k`: The inner dimension. Must be `>= 0`.
//! - `alpha`, `beta`: The real scalars.
//! - `a`: The matrix `A`, column-major.
//! - `lda`: Leading dimension of `a`. At least `max(1, n)` for `N`, else
//!   `max(1, k)`.
//! - `c`: The `n` by `n` Hermitian matrix `C` (mutable); only the `uplo`
//!   triangle is referenced.
//! - `ldc`: Leading dimension of `c`. Must be at least `max(1, n)`.
//!
//! # Notes
//! This is a Level 3 BLAS routine.

use fortran_array::prelude::*;

use crate::blas::dots::for_each_dot;
use crate::error::{LapackError, Result};
use crate::options::{Trans, Uplo};

/// Complex Single Precision Hermitian rank-k update (real `alpha`/`beta`).
///
/// # Errors
///
/// This function validates its arguments. `trans = Transpose` is rejected.
pub fn cherk(
    uplo: Uplo,
    trans: Trans,
    n: i32,
    k: i32,
    alpha: f32,
    a: &impl AsMat<num_core::complex::Complex<f32>>,
    lda: i32,
    beta: f32,
    c: &mut impl AsMatMut<num_core::complex::Complex<f32>>,
    ldc: i32,
) -> Result<()> {
    let a = &a.as_mat();
    let c = &mut c.as_mat_mut();
    if trans == Trans::Transpose {
        return Err(LapackError::invalid_argument(
            2,
            "TRANS must be N or C for HERK",
        ));
    }
    herk(
        trans == Trans::NoTranspose,
        uplo == Uplo::Upper,
        n,
        k,
        alpha,
        a,
        lda,
        beta,
        c,
        ldc,
    )
}

/// Complex Double Precision Hermitian rank-k update (real `alpha`/`beta`).
///
/// # Errors
///
/// This function validates its arguments. `trans = Transpose` is rejected.
pub fn zherk(
    uplo: Uplo,
    trans: Trans,
    n: i32,
    k: i32,
    alpha: f64,
    a: &impl AsMat<num_core::complex::Complex<f64>>,
    lda: i32,
    beta: f64,
    c: &mut impl AsMatMut<num_core::complex::Complex<f64>>,
    ldc: i32,
) -> Result<()> {
    let a = &a.as_mat();
    let c = &mut c.as_mat_mut();
    if trans == Trans::Transpose {
        return Err(LapackError::invalid_argument(
            2,
            "TRANS must be N or C for HERK",
        ));
    }
    herk(
        trans == Trans::NoTranspose,
        uplo == Uplo::Upper,
        n,
        k,
        alpha,
        a,
        lda,
        beta,
        c,
        ldc,
    )
}

/// Forces the imaginary part of a diagonal entry to zero.
fn real_diag<N: Scalar>(v: N) -> N {
    N::from_real(v.real_part())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn herk<N: Number + Scalar>(
    nota: bool,
    upper: bool,
    n: i32,
    k: i32,
    alpha: N::Real,
    a: &impl AsMat<N>,
    lda: i32,
    beta: N::Real,
    c: &mut impl AsMatMut<N>,
    ldc: i32,
) -> Result<()> {
    let a = &a.as_mat();
    let c = &mut c.as_mat_mut();
    let nrowa = if nota { n } else { k };
    let zero_r = <N::Real as num_core::Zero>::zero();
    let one_r = <N::Real as num_core::One>::one();

    if n < 0 {
        return Err(LapackError::invalid_argument(3, "N must be non-negative"));
    }
    if k < 0 {
        return Err(LapackError::invalid_argument(4, "K must be non-negative"));
    }
    if lda < 1.max(nrowa) {
        return Err(LapackError::invalid_argument(7, "LDA is too small for A"));
    }
    if ldc < 1.max(n) {
        return Err(LapackError::invalid_argument(
            10,
            "LDC must be at least max(1, N)",
        ));
    }

    // Quick return if possible.
    if n == 0 || ((alpha == zero_r || k == 0) && beta == one_r) {
        return Ok(());
    }

    let alpha_c = N::from_real(alpha);
    let beta_c = N::from_real(beta);

    if alpha == zero_r {
        for j in 1..=n {
            if upper {
                if beta == zero_r {
                    for i in 1..=j {
                        c[(i, j)] = N::zero();
                    }
                } else {
                    for i in 1..j {
                        c[(i, j)] = beta_c * c[(i, j)];
                    }
                    c[(j, j)] = N::from_real(beta * c[(j, j)].real_part());
                }
            } else if beta == zero_r {
                for i in j..=n {
                    c[(i, j)] = N::zero();
                }
            } else {
                c[(j, j)] = N::from_real(beta * c[(j, j)].real_part());
                for i in j + 1..=n {
                    c[(i, j)] = beta_c * c[(i, j)];
                }
            }
        }
        return Ok(());
    }

    if nota {
        // C := alpha*A*Aᴴ + beta*C.
        for j in 1..=n {
            // Beta scaling, keeping the diagonal real.
            if upper {
                if beta == zero_r {
                    for i in 1..=j {
                        c[(i, j)] = N::zero();
                    }
                } else if beta != one_r {
                    for i in 1..j {
                        c[(i, j)] = beta_c * c[(i, j)];
                    }
                    c[(j, j)] = N::from_real(beta * c[(j, j)].real_part());
                } else {
                    c[(j, j)] = real_diag(c[(j, j)]);
                }
            } else if beta == zero_r {
                for i in j..=n {
                    c[(i, j)] = N::zero();
                }
            } else if beta != one_r {
                c[(j, j)] = N::from_real(beta * c[(j, j)].real_part());
                for i in j + 1..=n {
                    c[(i, j)] = beta_c * c[(i, j)];
                }
            } else {
                c[(j, j)] = real_diag(c[(j, j)]);
            }

            // Column j of C and column l of A are contiguous over the
            // referenced rows, so the inner update is an element-wise AXPY the
            // optimiser vectorises; the real-diagonal update stays scalar. Order
            // matches the reference, so the result is bit-for-bit identical.
            let ldau = lda.unsigned_abs() as usize;
            let ldcu = ldc.unsigned_abs() as usize;
            let nu = n.unsigned_abs() as usize;
            let jj = (j - 1).unsigned_abs() as usize;
            let jc = jj * ldcu;
            let a_data = a.get_data();
            let c_data = c.get_data_mut();
            for l in 1..=k {
                let la = (l - 1).unsigned_abs() as usize * ldau;
                let ajl = a_data[la + jj];
                if ajl != N::zero() {
                    let temp = alpha_c * ajl.conjugate();
                    let d = jc + jj;
                    if upper {
                        for (ci, &ai) in c_data[jc..jc + jj].iter_mut().zip(&a_data[la..la + jj]) {
                            *ci += temp * ai;
                        }
                        c_data[d] = N::from_real(c_data[d].real_part() + (temp * ajl).real_part());
                    } else {
                        c_data[d] = N::from_real(c_data[d].real_part() + (temp * ajl).real_part());
                        let cnt = nu - jj - 1;
                        for (ci, &ai) in c_data[d + 1..d + 1 + cnt]
                            .iter_mut()
                            .zip(&a_data[la + jj + 1..la + nu])
                        {
                            *ci += temp * ai;
                        }
                    }
                }
            }
        }
    } else {
        // C := alpha*Aᴴ*A + beta*C. The off-diagonal entries are dot products
        // of two columns of A (see `dots`).
        let (ku, ldau) = (k.unsigned_abs() as usize, lda.unsigned_abs() as usize);
        let a_data = a.get_data();
        for j in 1..=n {
            let bo = (j - 1).unsigned_abs() as usize * ldau;
            let off = |c: &mut MatMut<'_, N>, lo: i32, hi: i32| {
                for_each_dot(
                    a_data,
                    ldau,
                    ku,
                    true,
                    a_data,
                    bo,
                    1,
                    false,
                    (lo - 1).unsigned_abs() as usize,
                    hi.unsigned_abs() as usize,
                    |i, temp| {
                        let ij = (i + 1, j.unsigned_abs() as usize);
                        c[ij] = if beta == zero_r {
                            alpha_c * temp
                        } else {
                            alpha_c * temp + beta_c * c[ij]
                        };
                    },
                );
            };
            let diag = |c: &mut MatMut<'_, N>| {
                let mut rtemp = zero_r;
                for l in 1..=k {
                    rtemp += (a[(l, j)].conjugate() * a[(l, j)]).real_part();
                }
                c[(j, j)] = if beta == zero_r {
                    N::from_real(alpha * rtemp)
                } else {
                    N::from_real(alpha * rtemp + beta * c[(j, j)].real_part())
                };
            };
            if upper {
                off(c, 1, j - 1);
                diag(c);
            } else {
                diag(c);
                off(c, j + 1, n);
            }
        }
    }

    Ok(())
}
