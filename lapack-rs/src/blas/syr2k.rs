//! Symmetric / Hermitian rank-2k update: `syr2k` and `her2k`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `syr2k` performs one of the symmetric rank-2k operations
//!
//! ```text
//! C := alpha*A*Bᵀ + alpha*B*Aᵀ + beta*C,   or
//! C := alpha*Aᵀ*B + alpha*Bᵀ*A + beta*C,
//! ```
//!
//! and `her2k` the Hermitian rank-2k operations
//!
//! ```text
//! C := alpha*A*Bᴴ + conj(alpha)*B*Aᴴ + beta*C,   or
//! C := alpha*Aᴴ*B + conj(alpha)*Bᴴ*A + beta*C,
//! ```
//!
//! where `C` is `n` by `n` symmetric/Hermitian and `A`, `B` are `n` by `k`
//! (first form) or `k` by `n` (second). For `her2k`, `beta` is real and the
//! diagonal of `C` is kept real throughout.
//!
//! # Notes
//! This is a Level 3 BLAS routine. For the complex symmetric `syr2k`,
//! `trans = ConjugateTranspose` is rejected; for `her2k`, `trans = Transpose`
//! is rejected (`INFO = -2`).

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::options::{Trans, Uplo};

/// Real Single Precision symmetric rank-2k update.
///
/// # Errors
///
/// This function validates its arguments.
pub fn ssyr2k(
    uplo: Uplo,
    trans: Trans,
    n: i32,
    k: i32,
    alpha: f32,
    a: &impl AsMat<f32>,
    lda: i32,
    b: &impl AsMat<f32>,
    ldb: i32,
    beta: f32,
    c: &mut impl AsMatMut<f32>,
    ldc: i32,
) -> Result<()> {
    let a = &a.as_mat();
    let b = &b.as_mat();
    let c = &mut c.as_mat_mut();
    syr2k(
        trans == Trans::NoTranspose,
        uplo == Uplo::Upper,
        n,
        k,
        alpha,
        a,
        lda,
        b,
        ldb,
        beta,
        c,
        ldc,
    )
}

/// Real Double Precision symmetric rank-2k update.
///
/// # Errors
///
/// This function validates its arguments.
pub fn dsyr2k(
    uplo: Uplo,
    trans: Trans,
    n: i32,
    k: i32,
    alpha: f64,
    a: &impl AsMat<f64>,
    lda: i32,
    b: &impl AsMat<f64>,
    ldb: i32,
    beta: f64,
    c: &mut impl AsMatMut<f64>,
    ldc: i32,
) -> Result<()> {
    let a = &a.as_mat();
    let b = &b.as_mat();
    let c = &mut c.as_mat_mut();
    syr2k(
        trans == Trans::NoTranspose,
        uplo == Uplo::Upper,
        n,
        k,
        alpha,
        a,
        lda,
        b,
        ldb,
        beta,
        c,
        ldc,
    )
}

/// Complex Single Precision symmetric rank-2k update.
///
/// # Errors
///
/// This function validates its arguments. `trans = ConjugateTranspose` is
/// rejected (`INFO = -2`).
pub fn csyr2k(
    uplo: Uplo,
    trans: Trans,
    n: i32,
    k: i32,
    alpha: num_core::complex::Complex<f32>,
    a: &impl AsMat<num_core::complex::Complex<f32>>,
    lda: i32,
    b: &impl AsMat<num_core::complex::Complex<f32>>,
    ldb: i32,
    beta: num_core::complex::Complex<f32>,
    c: &mut impl AsMatMut<num_core::complex::Complex<f32>>,
    ldc: i32,
) -> Result<()> {
    let a = &a.as_mat();
    let b = &b.as_mat();
    let c = &mut c.as_mat_mut();
    if trans == Trans::ConjugateTranspose {
        return Err(LapackError::invalid_argument(
            2,
            "TRANS must be N or T for complex SYR2K",
        ));
    }
    syr2k(
        trans == Trans::NoTranspose,
        uplo == Uplo::Upper,
        n,
        k,
        alpha,
        a,
        lda,
        b,
        ldb,
        beta,
        c,
        ldc,
    )
}

/// Complex Double Precision symmetric rank-2k update.
///
/// # Errors
///
/// This function validates its arguments. `trans = ConjugateTranspose` is
/// rejected (`INFO = -2`).
pub fn zsyr2k(
    uplo: Uplo,
    trans: Trans,
    n: i32,
    k: i32,
    alpha: num_core::complex::Complex<f64>,
    a: &impl AsMat<num_core::complex::Complex<f64>>,
    lda: i32,
    b: &impl AsMat<num_core::complex::Complex<f64>>,
    ldb: i32,
    beta: num_core::complex::Complex<f64>,
    c: &mut impl AsMatMut<num_core::complex::Complex<f64>>,
    ldc: i32,
) -> Result<()> {
    let a = &a.as_mat();
    let b = &b.as_mat();
    let c = &mut c.as_mat_mut();
    if trans == Trans::ConjugateTranspose {
        return Err(LapackError::invalid_argument(
            2,
            "TRANS must be N or T for complex SYR2K",
        ));
    }
    syr2k(
        trans == Trans::NoTranspose,
        uplo == Uplo::Upper,
        n,
        k,
        alpha,
        a,
        lda,
        b,
        ldb,
        beta,
        c,
        ldc,
    )
}

/// Complex Single Precision Hermitian rank-2k update (real `beta`).
///
/// # Errors
///
/// This function validates its arguments. `trans = Transpose` is rejected.
pub fn cher2k(
    uplo: Uplo,
    trans: Trans,
    n: i32,
    k: i32,
    alpha: num_core::complex::Complex<f32>,
    a: &impl AsMat<num_core::complex::Complex<f32>>,
    lda: i32,
    b: &impl AsMat<num_core::complex::Complex<f32>>,
    ldb: i32,
    beta: f32,
    c: &mut impl AsMatMut<num_core::complex::Complex<f32>>,
    ldc: i32,
) -> Result<()> {
    let a = &a.as_mat();
    let b = &b.as_mat();
    let c = &mut c.as_mat_mut();
    if trans == Trans::Transpose {
        return Err(LapackError::invalid_argument(
            2,
            "TRANS must be N or C for HER2K",
        ));
    }
    her2k(
        trans == Trans::NoTranspose,
        uplo == Uplo::Upper,
        n,
        k,
        alpha,
        a,
        lda,
        b,
        ldb,
        beta,
        c,
        ldc,
    )
}

/// Complex Double Precision Hermitian rank-2k update (real `beta`).
///
/// # Errors
///
/// This function validates its arguments. `trans = Transpose` is rejected.
pub fn zher2k(
    uplo: Uplo,
    trans: Trans,
    n: i32,
    k: i32,
    alpha: num_core::complex::Complex<f64>,
    a: &impl AsMat<num_core::complex::Complex<f64>>,
    lda: i32,
    b: &impl AsMat<num_core::complex::Complex<f64>>,
    ldb: i32,
    beta: f64,
    c: &mut impl AsMatMut<num_core::complex::Complex<f64>>,
    ldc: i32,
) -> Result<()> {
    let a = &a.as_mat();
    let b = &b.as_mat();
    let c = &mut c.as_mat_mut();
    if trans == Trans::Transpose {
        return Err(LapackError::invalid_argument(
            2,
            "TRANS must be N or C for HER2K",
        ));
    }
    her2k(
        trans == Trans::NoTranspose,
        uplo == Uplo::Upper,
        n,
        k,
        alpha,
        a,
        lda,
        b,
        ldb,
        beta,
        c,
        ldc,
    )
}

/// Validates the shared `syr2k`/`her2k` dimensions, returning `nrowa`.
fn validate(nota: bool, n: i32, k: i32, lda: i32, ldb: i32, ldc: i32) -> Result<i32> {
    let nrowa = if nota { n } else { k };
    if n < 0 {
        return Err(LapackError::invalid_argument(3, "N must be non-negative"));
    }
    if k < 0 {
        return Err(LapackError::invalid_argument(4, "K must be non-negative"));
    }
    if lda < 1.max(nrowa) {
        return Err(LapackError::invalid_argument(7, "LDA is too small"));
    }
    if ldb < 1.max(nrowa) {
        return Err(LapackError::invalid_argument(9, "LDB is too small"));
    }
    if ldc < 1.max(n) {
        return Err(LapackError::invalid_argument(
            12,
            "LDC must be at least max(1, N)",
        ));
    }
    Ok(nrowa)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn syr2k<N: Number + Scalar>(
    nota: bool,
    upper: bool,
    n: i32,
    k: i32,
    alpha: N,
    a: &impl AsMat<N>,
    lda: i32,
    b: &impl AsMat<N>,
    ldb: i32,
    beta: N,
    c: &mut impl AsMatMut<N>,
    ldc: i32,
) -> Result<()> {
    let a = &a.as_mat();
    let b = &b.as_mat();
    let c = &mut c.as_mat_mut();
    validate(nota, n, k, lda, ldb, ldc)?;

    if n == 0 || ((alpha == N::zero() || k == 0) && beta == N::one()) {
        return Ok(());
    }

    let rng = |j: i32| if upper { (1, j) } else { (j, n) };

    if alpha == N::zero() {
        for j in 1..=n {
            let (lo, hi) = rng(j);
            for i in lo..=hi {
                c[(i, j)] = if beta == N::zero() {
                    N::zero()
                } else {
                    beta * c[(i, j)]
                };
            }
        }
        return Ok(());
    }

    if nota {
        // C := alpha*A*Bᵀ + alpha*B*Aᵀ + beta*C. The referenced part of column j
        // of C and the corresponding rows of columns l of A/B are contiguous, so
        // the inner update is two element-wise AXPYs the optimiser vectorises.
        // They are kept as two separate accumulations, matching the reference's
        // floating-point association, so the result stays bit-for-bit identical.
        let (ldau, ldbu, ldcu) = (
            lda.unsigned_abs() as usize,
            ldb.unsigned_abs() as usize,
            ldc.unsigned_abs() as usize,
        );
        let a_data = a.get_data();
        let b_data = b.get_data();
        let c_data = c.get_data_mut();
        for j in 1..=n {
            let (lo, hi) = rng(j);
            let j0 = (j - 1).unsigned_abs() as usize;
            let lo0 = (lo - 1).unsigned_abs() as usize;
            let hi0 = hi.unsigned_abs() as usize;
            let jc = j0 * ldcu;
            let c_col = &mut c_data[jc + lo0..jc + hi0];
            if beta == N::zero() {
                for ci in c_col.iter_mut() {
                    *ci = N::zero();
                }
            } else if beta != N::one() {
                for ci in c_col.iter_mut() {
                    *ci = beta * *ci;
                }
            }
            for l in 1..=k {
                let la = (l - 1).unsigned_abs() as usize * ldau;
                let lb = (l - 1).unsigned_abs() as usize * ldbu;
                let ajl = a_data[la + j0];
                let bjl = b_data[lb + j0];
                if ajl != N::zero() || bjl != N::zero() {
                    let temp1 = alpha * bjl;
                    let temp2 = alpha * ajl;
                    let a_col = &a_data[la + lo0..la + hi0];
                    let b_col = &b_data[lb + lo0..lb + hi0];
                    for ((ci, &ai), &bi) in c_col.iter_mut().zip(a_col).zip(b_col) {
                        *ci += ai * temp1;
                        *ci += bi * temp2;
                    }
                }
            }
        }
    } else {
        // C := alpha*Aᵀ*B + alpha*Bᵀ*A + beta*C.
        for j in 1..=n {
            let (lo, hi) = rng(j);
            for i in lo..=hi {
                let mut temp1 = N::zero();
                let mut temp2 = N::zero();
                for l in 1..=k {
                    temp1 += a[(l, i)] * b[(l, j)];
                    temp2 += b[(l, i)] * a[(l, j)];
                }
                c[(i, j)] = if beta == N::zero() {
                    alpha * temp1 + alpha * temp2
                } else {
                    beta * c[(i, j)] + alpha * temp1 + alpha * temp2
                };
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn her2k<N: Number + Scalar>(
    nota: bool,
    upper: bool,
    n: i32,
    k: i32,
    alpha: N,
    a: &impl AsMat<N>,
    lda: i32,
    b: &impl AsMat<N>,
    ldb: i32,
    beta: N::Real,
    c: &mut impl AsMatMut<N>,
    ldc: i32,
) -> Result<()> {
    let a = &a.as_mat();
    let b = &b.as_mat();
    let c = &mut c.as_mat_mut();
    validate(nota, n, k, lda, ldb, ldc)?;

    let zero_r = <N::Real as num_core::Zero>::zero();
    let one_r = <N::Real as num_core::One>::one();
    let beta_c = N::from_real(beta);
    let rdiag = |v: N| N::from_real(v.real_part());

    if n == 0 || ((alpha == N::zero() || k == 0) && beta == one_r) {
        return Ok(());
    }

    if alpha == N::zero() {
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
        // C := alpha*A*Bᴴ + conj(alpha)*B*Aᴴ + beta*C.
        for j in 1..=n {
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
                    c[(j, j)] = rdiag(c[(j, j)]);
                }
            } else if beta == zero_r {
                for i in j..=n {
                    c[(i, j)] = N::zero();
                }
            } else if beta != one_r {
                for i in j + 1..=n {
                    c[(i, j)] = beta_c * c[(i, j)];
                }
                c[(j, j)] = N::from_real(beta * c[(j, j)].real_part());
            } else {
                c[(j, j)] = rdiag(c[(j, j)]);
            }

            for l in 1..=k {
                if a[(j, l)] != N::zero() || b[(j, l)] != N::zero() {
                    let temp1 = alpha * b[(j, l)].conjugate();
                    let temp2 = (alpha * a[(j, l)]).conjugate();
                    let (lo, hi) = if upper { (1, j - 1) } else { (j + 1, n) };
                    {
                        // the rows lo..=hi of column j of C and of columns l of A and B lie side by side
                        let (lo0, hi0) =
                            ((lo - 1).unsigned_abs() as usize, hi.unsigned_abs() as usize);
                        let (la, lb) = (
                            (l - 1).unsigned_abs() as usize * lda.unsigned_abs() as usize,
                            (l - 1).unsigned_abs() as usize * ldb.unsigned_abs() as usize,
                        );
                        let jc = (j - 1).unsigned_abs() as usize * ldc.unsigned_abs() as usize;
                        let c_col = &mut c.get_data_mut()[jc + lo0..jc + hi0.max(lo0)];
                        let a_col = &a.get_data()[la + lo0..la + hi0.max(lo0)];
                        let b_col = &b.get_data()[lb + lo0..lb + hi0.max(lo0)];
                        for ((ci, &ai), &bi) in c_col.iter_mut().zip(a_col).zip(b_col) {
                            *ci += ai * temp1;
                            *ci += bi * temp2;
                        }
                    }
                    c[(j, j)] = N::from_real(
                        c[(j, j)].real_part() + (a[(j, l)] * temp1 + b[(j, l)] * temp2).real_part(),
                    );
                }
            }
        }
    } else {
        // C := alpha*Aᴴ*B + conj(alpha)*Bᴴ*A + beta*C.
        let alpha_conj = alpha.conjugate();
        for j in 1..=n {
            let (lo, hi) = if upper { (1, j) } else { (j, n) };
            for i in lo..=hi {
                let mut temp1 = N::zero();
                let mut temp2 = N::zero();
                for l in 1..=k {
                    temp1 += a[(l, i)].conjugate() * b[(l, j)];
                    temp2 += b[(l, i)].conjugate() * a[(l, j)];
                }
                let combined = alpha * temp1 + alpha_conj * temp2;
                if i == j {
                    c[(j, j)] = if beta == zero_r {
                        N::from_real(combined.real_part())
                    } else {
                        N::from_real(beta * c[(j, j)].real_part() + combined.real_part())
                    };
                } else if beta == zero_r {
                    c[(i, j)] = combined;
                } else {
                    // Left-associative to match the reference's operation order.
                    c[(i, j)] = beta_c * c[(i, j)] + alpha * temp1 + alpha_conj * temp2;
                }
            }
        }
    }

    Ok(())
}
