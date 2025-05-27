//! Performs a matrix-vector operation with a triangular band matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! tbmv performs one of the matrix-vector operations:
//! text //! x := A * x, or x := Aᵀ * x, //!
//! where x is an n-element vector and A is an n by n unit or non-unit,
//! upper or lower triangular band matrix with (k + 1) diagonals.
//!
//! # Arguments
//! - uplo: Specifies whether the matrix A is upper or lower triangular.
//! - 'U' or 'u': A is upper triangular.
//! - 'L' or 'l': A is lower triangular.
//!
//! - trans: Specifies the operation to perform.
//! - 'N' or 'n': x := A * x
//! - 'T' or 't': x := Aᵀ * x
//! - 'C' or 'c': x := Aᵀ * x (same as transpose for real matrices)
//!
//! - diag: Specifies whether A is unit triangular.
//! - 'U' or 'u': A is assumed unit triangular (diagonal elements are 1 and not referenced).
//! - 'N' or 'n': A is not unit triangular.
//!
//! - n: The order of the matrix A. Must be >= 0.
//!
//! - k: Number of super-diagonals (if upper triangular) or sub-diagonals (if lower triangular).
//! Must satisfy k >= 0.
//!
//! - a: The (k + 1) by n band matrix A, stored column-wise.
//! - If uplo = 'U', the leading diagonal is stored in row k (0-based index k), super-diagonals above it.
//! - If uplo = 'L', the leading diagonal is stored in row 0, sub-diagonals below it.
//! - When diag = 'U', diagonal elements are not referenced but assumed to be 1.
//!
//! - lda: Leading dimension of a. Must be at least k + 1.
//!
//! - x: On entry, the vector x of length at least 1 + (n - 1) * abs(incx).
//! On exit, overwritten by the transformed vector.
//!
//! - incx: Increment between elements of x. Must not be zero.
//!
//! # Notes
//! This is a Level 2 BLAS routine. Arguments are not referenced if n = 0.

use fortran_array::{FortranArray, number::Number};

/// Real Single Precision implementation of tbmv
///
/// # Errors
///
/// This function validates its arguments.
pub fn stbmv(
    uplo: char,
    trans: char,
    diag: char,
    n: i32,
    k: i32,
    a: &FortranArray<f32>,
    lda: i32,
    x: &mut FortranArray<f32>,
    incx: i32,
) -> Result<(), (i32, &'static str)> {
    tbmv(uplo, trans, diag, n, k, a, lda, x, incx)
}

/// Real Double Precision implementation of tbmv
///
/// # Errors
///
/// This function validates its arguments.
pub fn dtbmv(
    uplo: char,
    trans: char,
    diag: char,
    n: i32,
    k: i32,
    a: &FortranArray<f64>,
    lda: i32,
    x: &mut FortranArray<f64>,
    incx: i32,
) -> Result<(), (i32, &'static str)> {
    tbmv(uplo, trans, diag, n, k, a, lda, x, incx)
}

/// Complex Single Precision implementation of tbmv
///
/// # Errors
///
/// This function validates its arguments.
pub fn ctbmv(
    uplo: char,
    trans: char,
    diag: char,
    n: i32,
    k: i32,
    a: &FortranArray<num::complex::Complex<f32>>,
    lda: i32,
    x: &mut FortranArray<num::complex::Complex<f32>>,
    incx: i32,
) -> Result<(), (i32, &'static str)> {
    tbmv(uplo, trans, diag, n, k, a, lda, x, incx)
}

/// Complex Double Precision implementation of tbmv
///
/// # Errors
///
/// This function validates its arguments.
pub fn ztbmv(
    uplo: char,
    trans: char,
    diag: char,
    n: i32,
    k: i32,
    a: &FortranArray<num::complex::Complex<f64>>,
    lda: i32,
    x: &mut FortranArray<num::complex::Complex<f64>>,
    incx: i32,
) -> Result<(), (i32, &'static str)> {
    tbmv(uplo, trans, diag, n, k, a, lda, x, incx)
}

fn tbmv<T: Number>(
    uplo: char,
    trans: char,
    diag: char,
    n: i32,
    k: i32,
    a: &FortranArray<T>,
    lda: i32,
    x: &mut FortranArray<T>,
    incx: i32,
) -> Result<(), (i32, &'static str)> {
    // Test input parameters.
    if !matches!(uplo, 'U' | 'L') {
        return Err((1, "UPLO must be 'U' or 'L'"));
    }
    if !matches!(trans, 'N' | 'T' | 'C') {
        return Err((2, "TRANS must be 'N', 'T', or 'C'"));
    }
    if !matches!(diag, 'U' | 'N') {
        return Err((3, "DIAG must be 'U' or 'N'"));
    }
    if n < 0 {
        return Err((4, "N must be non-negative"));
    }
    if k < 0 {
        return Err((5, "K must be non-negative"));
    }
    if lda < k + 1 {
        return Err((7, "LDA must be at least K+1"));
    }
    if incx == 0 {
        return Err((9, "INCX must not be zero"));
    }

    // Quick return if possible.
    if n == 0 {
        return Ok(())
    }

    let nounit = diag == 'N';
    // Set up the start point in X if the increment is not unity. This
    // will be  ( N - 1 )*INCX   too small for descending loops.
    let mut kx =
        if incx <= 0 { 1 - (n - 1) * incx }
        else if incx != 1 { 1 }
        else { 0 };
    
    if trans == 'N' {
        if uplo == 'U' {
            let k_plus_1 = k + 1;
            if incx == 1 {
                println!("1");
                for j in 1..=n {
                    if x[j] != T::zero() {
                        let temp = x[j];
                        let l = k_plus_1 - j;
                        for i in 1.max(j - k)..j {
                            x[i] = x[i] + temp * a[(l + i, j)];
                        }
                        if nounit {
                            x[j] = x[j] * a[(k_plus_1, j)];
                        }
                    }
                }
            } else {
                println!("2");
                let mut jx = kx;
                for j in 1..=n {
                    if x[jx] != T::zero() {
                        let temp = x[jx];
                        let mut ix = kx;
                        let l = k_plus_1 - j;
                        for i in 1.max(j - k)..j {
                            x[ix] = x[ix] + temp * a[(l + i, j)];
                            ix += incx;
                        }
                        if nounit {
                            x[jx] = x[jx] * a[(k_plus_1, j)];
                        }
                    }
                    jx += incx;
                    if j > k {
                        kx += incx;
                    }
                }
            }
        } else {
            if incx == 1 {
                println!("3");
                for j in (1..=n).rev() {
                    if x[j] != T::zero() {
                        let temp = x[j];
                        let l = 1 - j;

                        let (upper, lower) = (n.min(j + k), j + 1);
                        if upper >= lower {
                            for i in (lower..=upper).rev() {
                                x[i] = x[i] + temp * a[(l + i, j)];
                            }
                        }
                        if nounit {
                            x[j] = x[j] * a[(1, j)];
                        }
                    }
                }
            } else {
                println!("4");
                kx += (n - 1) * incx;
                let mut jx = kx;
                for j in (1..=n).rev() {
                    if x[jx] != T::zero() {
                        let temp = x[jx];
                        let mut ix = kx;
                        let l = 1 - j;

                        let (upper, lower) = (n.min(j + k), j + 1);
                        if upper >= lower {
                            for i in (lower..=upper).rev() {
                                x[ix] = x[ix] + temp * a[(l + i, j)];
                                ix -= incx;
                            }
                        }
                        if nounit {
                            x[jx] = x[jx] * a[(1, j)];
                        }
                        jx -= incx;
                        if (n - j) >= k {
                            kx -= incx;
                        }
                    }
                }
            }
        }
    } else {
        if uplo == 'U' {
            let k_plus_1 = k + 1;
            if incx == 1 {
                println!("5");
                for j in (1..=n).rev() {
                    let mut temp = x[j];
                    let l = k_plus_1 - j;
                    if nounit {
                        temp = temp * a[(k_plus_1, j)];
                    }

                    for i in (1.max(j - k)..=j-1).rev() {
                        temp = temp + a[(l + i, j)] * x[i];
                    }
                    x[j] = temp;
                }
            } else {
                println!("6");
                kx += (n - 1) * incx;
                let mut jx = kx;
                for j in (1..=n).rev() {
                    let mut temp = x[jx];
                    kx -= incx;
                    let mut ix = kx;
                    let l = k_plus_1 - j;
                    if nounit {
                        temp = temp * a[(k_plus_1, j)];
                    }
                    for i in (1.max(j - k)..=j-1).rev() {
                        temp = temp + a[(l + i, j)] * x[ix];
                        ix -= incx;
                    }
                    x[jx] = temp;
                    jx -= incx;
                }
            }
        } else {
            if incx == 1 {
                println!("7");
                for j in 1..=n {
                    let mut temp = x[j];
                    let l = 1 - j;
                    if nounit {
                        temp = temp * a[(1, j)];
                    }
                    for i in j + 1..=n.min(j + k) {
                        temp = temp + a[(l + i, j)] * x[i];
                    }
                    x[j] = temp;
                }
            } else {
                println!("8");
                let mut jx = kx;
                for j in 1..=n {
                    let mut temp = x[jx];
                    kx += incx;
                    let mut ix = kx;
                    let l = 1 - j;
                    if nounit {
                        temp = temp * a[(1, j)];
                    }
                    for i in j + 1..=n.min(j + k) {
                        temp = temp + a[(l + i, j)] * x[ix];
                        ix += incx;
                    }
                    x[jx] = temp;
                    jx += incx;
                }
            }
        }
    }

    Ok(())
}
