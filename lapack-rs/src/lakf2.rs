//! Forms a matrix of Kronecker products for the generalized Sylvester test problems.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//!
//! Form the 2*M*N by 2*M*N matrix
//!
//! Z = [ kron(In, A)  -kron(B', Im) ]
//! [ kron(In, D)  -kron(E', Im) ],
//!
//! where In is the identity matrix of size n and X' is the transpose
//! of X. kron(X, Y) is the Kronecker product between the matrices X
//! and Y.
//!
//! # Arguments
//! - `m`: `[in]`
//!   Type: INTEGER
//!   Size of matrix, must be >= 1.
//! - `n`: `[in]`
//!   Type: INTEGER
//!   Size of matrix, must be >= 1.
//! - `a`: `[in]`
//!   Type: REAL, dimension ( LDA, M )
//!   The matrix A in the output matrix Z.
//! - `lda`: `[in]`
//!   Type: INTEGER
//!   The leading dimension of A, B, D, and E. ( LDA >= M+N )
//! - `b`: `[in]`
//!   Type: REAL, dimension ( LDA, N )
//! - `d`: `[in]`
//!   Type: REAL, dimension ( LDA, M )
//! - `e`: `[in]`
//!   Type: REAL, dimension ( LDA, N )
//!   The matrices used in forming the output matrix Z.
//! - `z`: `[out]`
//!   Type: REAL, dimension ( LDZ, 2*M*N )
//!   The resultant Kronecker M*N*2 by M*N*2 matrix (see above.)
//! - `ldz`: `[in]`
//!   Type: INTEGER
//!   The leading dimension of Z. ( LDZ >= 2*M*N )
//!
//! # Errors
//! An illegal argument is reported as `Err(LapackError::invalid_argument(i, ..))`, where `i` is the
//! position the reference reports through `INFO = -i` (and `XERBLA`).

#![allow(
    redundant_semicolons,
    non_snake_case,
    clippy::all,
    clippy::pedantic,
    clippy::nursery,
    unused_imports,
    dead_code,
    clippy::wildcard_imports,
    unreachable_code,
    clippy::assign_op_pattern,
    clippy::branches_sharing_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cognitive_complexity,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::if_same_then_else,
    clippy::many_single_char_names,
    clippy::missing_const_for_fn,
    clippy::needless_late_init,
    clippy::needless_range_loop,
    clippy::range_minus_one,
    clippy::range_plus_one,
    clippy::semicolon_if_nothing_returned,
    clippy::similar_names,
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_wraps,
    clippy::useless_let_if_seq
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;
use num_core::{One, Zero};

use crate::blas::lsame::lsame;
use crate::error::{LapackError, Result};
use crate::helpers::win::{mput_, mwin, orm_query, vput_, vwin};
use crate::ilaenv::ilaenv;
use crate::lamch::MachineParam;
use crate::laset::{claset, dlaset, slaset, zlaset};
use crate::options::*;

type Fa<T> = FortranArray<T>;

/// Fortran `MAX(a, b)`.
#[allow(dead_code)]
fn fmax<X: PartialOrd>(a: X, b: X) -> X {
    if b > a { b } else { a }
}

/// Fortran `MIN(a, b)`.
#[allow(dead_code)]
fn fmin<X: PartialOrd>(a: X, b: X) -> X {
    if b < a { b } else { a }
}

#[allow(dead_code)]
const fn imax(a: i32, b: i32) -> i32 {
    if b > a { b } else { a }
}

#[allow(dead_code)]
const fn imin(a: i32, b: i32) -> i32 {
    if b < a { b } else { a }
}

#[allow(dead_code)]
fn fsign<R: RealScalar>(a: R, b: R) -> R {
    a.abs().copysign(b)
}

/// Fortran `EXPONENT(x)`: `e` with `x = f * 2^e`, `0.5 <= |f| < 1` (0 for zero).
#[allow(dead_code)]
fn fexponent<R: RealScalar>(x: R) -> i32 {
    if x == R::zero() || !x.is_finite() {
        return 0;
    }
    let (m, e, _) = num_core::Float::integer_decode(x);
    i32::from(e) + (64 - m.leading_zeros() as i32)
}

/// Complex `SIN`, as glibc's `csin` evaluates it for finite arguments.
#[allow(dead_code)]
fn csin_<R: RealScalar>(z: Complex<R>) -> Complex<R> {
    Complex::new(z.im.cosh() * z.re.sin(), z.im.sinh() * z.re.cos())
}

/// Fortran `INT(x)` of a real.
#[allow(dead_code)]
fn toi<R: RealScalar>(x: R) -> i32 {
    num_core::ToPrimitive::to_i32(&x).unwrap_or(0)
}

#[allow(dead_code)]
fn neg<T: Scalar<Real = R> + Number, R: RealScalar>(x: T) -> T {
    x.scale_real(-R::one())
}

/// Real Single Precision implementation of `slakf2`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn slakf2(
    m: i32,
    n: i32,
    a: &Fa<f32>,
    lda: i32,
    b: &Fa<f32>,
    d: &Fa<f32>,
    e: &Fa<f32>,
    mut z: &mut Fa<f32>,
    ldz: i32,
) -> Result<()> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut i: i32 = 0;
    let mut ik: i32 = 0;
    let mut j: i32 = 0;
    let mut jk: i32 = 0;
    let mut l: i32 = 0;
    let mut mn: i32 = 0;
    let mut mn2: i32 = 0;
    mn = (m * n);
    mn2 = (2 * mn);
    {
        slaset(None, mn2, mn2, zero, zero, z, ldz);
    }
    ik = 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        l = lo_;
        while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            z[(((ik + i) - 1), ((ik + j) - 1))] = a[(i, j)];

                            j += st_;
                        }
                    }

                    i += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            z[((((ik + mn) + i) - 1), ((ik + j) - 1))] = d[(i, j)];

                            j += st_;
                        }
                    }

                    i += st_;
                }
            }
            ik = (ik + m);

            l += st_;
        }
    }
    ik = 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        l = lo_;
        while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
            jk = (mn + 1);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            z[(((ik + i) - 1), ((jk + i) - 1))] = -(b[(j, l)]);

                            i += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            z[((((ik + mn) + i) - 1), ((jk + i) - 1))] = -(e[(j, l)]);

                            i += st_;
                        }
                    }
                    jk = (jk + m);

                    j += st_;
                }
            }
            ik = (ik + m);

            l += st_;
        }
    }
    {
        return Ok(());
    }

    Ok(())
}

/// Real Double Precision implementation of `dlakf2`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn dlakf2(
    m: i32,
    n: i32,
    a: &Fa<f64>,
    lda: i32,
    b: &Fa<f64>,
    d: &Fa<f64>,
    e: &Fa<f64>,
    mut z: &mut Fa<f64>,
    ldz: i32,
) -> Result<()> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut i: i32 = 0;
    let mut ik: i32 = 0;
    let mut j: i32 = 0;
    let mut jk: i32 = 0;
    let mut l: i32 = 0;
    let mut mn: i32 = 0;
    let mut mn2: i32 = 0;
    mn = (m * n);
    mn2 = (2 * mn);
    {
        dlaset(None, mn2, mn2, zero, zero, z, ldz);
    }
    ik = 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        l = lo_;
        while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            z[(((ik + i) - 1), ((ik + j) - 1))] = a[(i, j)];

                            j += st_;
                        }
                    }

                    i += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            z[((((ik + mn) + i) - 1), ((ik + j) - 1))] = d[(i, j)];

                            j += st_;
                        }
                    }

                    i += st_;
                }
            }
            ik = (ik + m);

            l += st_;
        }
    }
    ik = 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        l = lo_;
        while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
            jk = (mn + 1);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            z[(((ik + i) - 1), ((jk + i) - 1))] = -(b[(j, l)]);

                            i += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            z[((((ik + mn) + i) - 1), ((jk + i) - 1))] = -(e[(j, l)]);

                            i += st_;
                        }
                    }
                    jk = (jk + m);

                    j += st_;
                }
            }
            ik = (ik + m);

            l += st_;
        }
    }
    {
        return Ok(());
    }

    Ok(())
}

/// Complex Single Precision implementation of `clakf2`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn clakf2(
    m: i32,
    n: i32,
    a: &Fa<Complex<f32>>,
    lda: i32,
    b: &Fa<Complex<f32>>,
    d: &Fa<Complex<f32>>,
    e: &Fa<Complex<f32>>,
    mut z: &mut Fa<Complex<f32>>,
    ldz: i32,
) -> Result<()> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut i: i32 = 0;
    let mut ik: i32 = 0;
    let mut j: i32 = 0;
    let mut jk: i32 = 0;
    let mut l: i32 = 0;
    let mut mn: i32 = 0;
    let mut mn2: i32 = 0;
    mn = (m * n);
    mn2 = (2 * mn);
    {
        claset(None, mn2, mn2, czero, czero, z, ldz);
    }
    ik = 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        l = lo_;
        while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            z[(((ik + i) - 1), ((ik + j) - 1))] = a[(i, j)];

                            j += st_;
                        }
                    }

                    i += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            z[((((ik + mn) + i) - 1), ((ik + j) - 1))] = d[(i, j)];

                            j += st_;
                        }
                    }

                    i += st_;
                }
            }
            ik = (ik + m);

            l += st_;
        }
    }
    ik = 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        l = lo_;
        while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
            jk = (mn + 1);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            z[(((ik + i) - 1), ((jk + i) - 1))] = neg(b[(j, l)]);

                            i += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            z[((((ik + mn) + i) - 1), ((jk + i) - 1))] = neg(e[(j, l)]);

                            i += st_;
                        }
                    }
                    jk = (jk + m);

                    j += st_;
                }
            }
            ik = (ik + m);

            l += st_;
        }
    }
    {
        return Ok(());
    }

    Ok(())
}

/// Complex Double Precision implementation of `zlakf2`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn zlakf2(
    m: i32,
    n: i32,
    a: &Fa<Complex<f64>>,
    lda: i32,
    b: &Fa<Complex<f64>>,
    d: &Fa<Complex<f64>>,
    e: &Fa<Complex<f64>>,
    mut z: &mut Fa<Complex<f64>>,
    ldz: i32,
) -> Result<()> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut i: i32 = 0;
    let mut ik: i32 = 0;
    let mut j: i32 = 0;
    let mut jk: i32 = 0;
    let mut l: i32 = 0;
    let mut mn: i32 = 0;
    let mut mn2: i32 = 0;
    mn = (m * n);
    mn2 = (2 * mn);
    {
        zlaset(None, mn2, mn2, czero, czero, z, ldz);
    }
    ik = 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        l = lo_;
        while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            z[(((ik + i) - 1), ((ik + j) - 1))] = a[(i, j)];

                            j += st_;
                        }
                    }

                    i += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            z[((((ik + mn) + i) - 1), ((ik + j) - 1))] = d[(i, j)];

                            j += st_;
                        }
                    }

                    i += st_;
                }
            }
            ik = (ik + m);

            l += st_;
        }
    }
    ik = 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        l = lo_;
        while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
            jk = (mn + 1);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            z[(((ik + i) - 1), ((jk + i) - 1))] = neg(b[(j, l)]);

                            i += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            z[((((ik + mn) + i) - 1), ((jk + i) - 1))] = neg(e[(j, l)]);

                            i += st_;
                        }
                    }
                    jk = (jk + m);

                    j += st_;
                }
            }
            ik = (ik + m);

            l += st_;
        }
    }
    {
        return Ok(());
    }

    Ok(())
}
