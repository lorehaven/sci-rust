//! Generates matrices for the generalized eigenvalue test problems (`(A, B)`, `(D, E)`, `(L, R)`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//!
//! SLATM5 generates matrices involved in the Generalized Sylvester
//! equation:
//!
//! A * R - L * B = C
//! D * R - L * E = F
//!
//! They also satisfy (the diagonalization condition)
//!
//! [ I -L ] ( [ A  -C ], [ D -F ] ) [ I  R ] = ( [ A    ], [ D    ] )
//! [    I ] ( [     B ]  [    E ] ) [    I ]   ( [    B ]  [    E ] )
//!
//! # Arguments
//! - `prtype`: `[in]`
//!   Type: INTEGER
//!   "Points" to a certain type of the matrices to generate
//!   (see further details).
//! - `m`: `[in]`
//!   Type: INTEGER
//!   Specifies the order of A and D and the number of rows in
//!   C, F,  R and L.
//! - `n`: `[in]`
//!   Type: INTEGER
//!   Specifies the order of B and E and the number of columns in
//!   C, F, R and L.
//! - `a`: `[out]`
//!   Type: REAL array, dimension (LDA, M).
//!   On exit A M-by-M is initialized according to PRTYPE.
//! - `lda`: `[in]`
//!   Type: INTEGER
//!   The leading dimension of A.
//! - `b`: `[out]`
//!   Type: REAL array, dimension (LDB, N).
//!   On exit B N-by-N is initialized according to PRTYPE.
//! - `ldb`: `[in]`
//!   Type: INTEGER
//!   The leading dimension of B.
//! - `c`: `[out]`
//!   Type: REAL array, dimension (LDC, N).
//!   On exit C M-by-N is initialized according to PRTYPE.
//! - `ldc`: `[in]`
//!   Type: INTEGER
//!   The leading dimension of C.
//! - `d`: `[out]`
//!   Type: REAL array, dimension (LDD, M).
//!   On exit D M-by-M is initialized according to PRTYPE.
//! - `ldd`: `[in]`
//!   Type: INTEGER
//!   The leading dimension of D.
//! - `e`: `[out]`
//!   Type: REAL array, dimension (LDE, N).
//!   On exit E N-by-N is initialized according to PRTYPE.
//! - `lde`: `[in]`
//!   Type: INTEGER
//!   The leading dimension of E.
//! - `f`: `[out]`
//!   Type: REAL array, dimension (LDF, N).
//!   On exit F M-by-N is initialized according to PRTYPE.
//! - `ldf`: `[in]`
//!   Type: INTEGER
//!   The leading dimension of F.
//! - `r_`: `[out]`
//!   Type: REAL array, dimension (LDR, N).
//!   On exit R M-by-N is initialized according to PRTYPE.
//! - `ldr`: `[in]`
//!   Type: INTEGER
//!   The leading dimension of R.
//! - `l`: `[out]`
//!   Type: REAL array, dimension (LDL, N).
//!   On exit L M-by-N is initialized according to PRTYPE.
//! - `ldl`: `[in]`
//!   Type: INTEGER
//!   The leading dimension of L.
//! - `alpha`: `[in]`
//!   Type: REAL
//!   Parameter used in generating PRTYPE = 1 and 5 matrices.
//! - `qblcka`: `[in]`
//!   Type: INTEGER
//!   When PRTYPE = 3, specifies the distance between 2-by-2
//!   blocks on the diagonal in A. Otherwise, QBLCKA is not
//!   referenced. QBLCKA > 1.
//! - `qblckb`: `[in]`
//!   Type: INTEGER
//!   When PRTYPE = 3, specifies the distance between 2-by-2
//!   blocks on the diagonal in B. Otherwise, QBLCKB is not
//!   referenced. QBLCKB > 1.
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

use crate::blas::gemm::{cgemm, dgemm, sgemm, zgemm};
use crate::blas::lsame::lsame;
use crate::error::{LapackError, Result};
use crate::helpers::win::{mput_, mwin, orm_query, vput_, vwin};
use crate::ilaenv::ilaenv;
use crate::lamch::MachineParam;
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

/// Real Single Precision implementation of `slatm5`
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
pub fn slatm5(
    prtype: i32,
    m: i32,
    n: i32,
    mut a: &mut Fa<f32>,
    lda: i32,
    mut b: &mut Fa<f32>,
    ldb: i32,
    mut c: &mut Fa<f32>,
    ldc: i32,
    mut d: &mut Fa<f32>,
    ldd: i32,
    mut e: &mut Fa<f32>,
    lde: i32,
    mut f: &mut Fa<f32>,
    ldf: i32,
    mut r_: &mut Fa<f32>,
    ldr: i32,
    mut l: &mut Fa<f32>,
    ldl: i32,
    alpha: f32,
    mut qblcka: i32,
    mut qblckb: i32,
) -> Result<()> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut k: i32 = 0;
    let mut imeps: f32 = zero;
    let mut reeps: f32 = zero;
    if (prtype == 1) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        if (i == j) {
                            a[(i, j)] = one;
                            d[(i, j)] = one;
                        } else if (i == (j - 1)) {
                            a[(i, j)] = -(one);
                            d[(i, j)] = zero;
                        } else {
                            a[(i, j)] = zero;
                            d[(i, j)] = zero;
                        }

                        j += st_;
                    }
                }

                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        if (i == j) {
                            b[(i, j)] = (one - alpha);
                            e[(i, j)] = one;
                        } else if (i == (j - 1)) {
                            b[(i, j)] = one;
                            e[(i, j)] = zero;
                        } else {
                            b[(i, j)] = zero;
                            e[(i, j)] = zero;
                        }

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
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        r_[(i, j)] = ((lit(0.5) - (fr((i / j))).sin()) * lit(20.0));
                        l[(i, j)] = r_[(i, j)];

                        j += st_;
                    }
                }

                i += st_;
            }
        }
    } else if ((prtype == 2) || (prtype == 3)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        if (i <= j) {
                            a[(i, j)] = ((lit(0.5) - (fr(i)).sin()) * lit(2.0));
                            d[(i, j)] = ((lit(0.5) - (fr((i * j))).sin()) * lit(2.0));
                        } else {
                            a[(i, j)] = zero;
                            d[(i, j)] = zero;
                        }

                        j += st_;
                    }
                }

                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        if (i <= j) {
                            b[(i, j)] = ((lit(0.5) - (fr((i + j))).sin()) * lit(2.0));
                            e[(i, j)] = ((lit(0.5) - (fr(j)).sin()) * lit(2.0));
                        } else {
                            b[(i, j)] = zero;
                            e[(i, j)] = zero;
                        }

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
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        r_[(i, j)] = ((lit(0.5) - (fr((i * j))).sin()) * lit(20.0));
                        l[(i, j)] = ((lit(0.5) - (fr((i + j))).sin()) * lit(20.0));

                        j += st_;
                    }
                }

                i += st_;
            }
        }
        if (prtype == 3) {
            if (qblcka <= 1) {
                qblcka = 2;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (m - 1), qblcka);
                k = lo_;
                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                    a[((k + 1), (k + 1))] = a[(k, k)];
                    a[((k + 1), k)] = -((a[(k, (k + 1))]).sin());

                    k += st_;
                }
            }
            if (qblckb <= 1) {
                qblckb = 2;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), qblckb);
                k = lo_;
                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                    b[((k + 1), (k + 1))] = b[(k, k)];
                    b[((k + 1), k)] = -((b[(k, (k + 1))]).sin());

                    k += st_;
                }
            }
        }
    } else if (prtype == 4) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        a[(i, j)] = ((lit(0.5) - (fr((i * j))).sin()) * lit(20.0));
                        d[(i, j)] = ((lit(0.5) - (fr((i + j))).sin()) * lit(2.0));

                        j += st_;
                    }
                }

                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        b[(i, j)] = ((lit(0.5) - (fr((i + j))).sin()) * lit(20.0));
                        e[(i, j)] = ((lit(0.5) - (fr((i * j))).sin()) * lit(2.0));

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
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        r_[(i, j)] = ((lit(0.5) - (fr((j / i))).sin()) * lit(20.0));
                        l[(i, j)] = ((lit(0.5) - (fr((i * j))).sin()) * lit(2.0));

                        j += st_;
                    }
                }

                i += st_;
            }
        }
    } else if (prtype >= 5) {
        reeps = (((lit(0.5) * lit(2.0)) * lit(20.0)) / alpha);
        imeps = ((lit(0.5) - lit(2.0)) / alpha);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        r_[(i, j)] = (((lit(0.5) - (fr((i * j))).sin()) * alpha) / lit(20.0));
                        l[(i, j)] = (((lit(0.5) - (fr((i + j))).sin()) * alpha) / lit(20.0));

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
                d[(i, i)] = one;

                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (i <= 4) {
                    a[(i, i)] = one;
                    if (i > 2) {
                        a[(i, i)] = (one + reeps);
                    }
                    if (((i % 2) != 0) && (i < m)) {
                        a[(i, (i + 1))] = imeps;
                    } else if (i > 1) {
                        a[(i, (i - 1))] = -(imeps);
                    }
                } else if (i <= 8) {
                    if (i <= 6) {
                        a[(i, i)] = reeps;
                    } else {
                        a[(i, i)] = -(reeps);
                    }
                    if (((i % 2) != 0) && (i < m)) {
                        a[(i, (i + 1))] = one;
                    } else if (i > 1) {
                        a[(i, (i - 1))] = -(one);
                    }
                } else {
                    a[(i, i)] = one;
                    if (((i % 2) != 0) && (i < m)) {
                        a[(i, (i + 1))] = (imeps * fr(2));
                    } else if (i > 1) {
                        a[(i, (i - 1))] = -(imeps * fr(2));
                    }
                }

                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                e[(i, i)] = one;
                if (i <= 4) {
                    b[(i, i)] = -(one);
                    if (i > 2) {
                        b[(i, i)] = (one - reeps);
                    }
                    if (((i % 2) != 0) && (i < n)) {
                        b[(i, (i + 1))] = imeps;
                    } else if (i > 1) {
                        b[(i, (i - 1))] = -(imeps);
                    }
                } else if (i <= 8) {
                    if (i <= 6) {
                        b[(i, i)] = reeps;
                    } else {
                        b[(i, i)] = -(reeps);
                    }
                    if (((i % 2) != 0) && (i < n)) {
                        b[(i, (i + 1))] = (one + imeps);
                    } else if (i > 1) {
                        b[(i, (i - 1))] = (-(one) - imeps);
                    }
                } else {
                    b[(i, i)] = (one - reeps);
                    if (((i % 2) != 0) && (i < n)) {
                        b[(i, (i + 1))] = (imeps * fr(2));
                    } else if (i > 1) {
                        b[(i, (i - 1))] = -(imeps * fr(2));
                    }
                }

                i += st_;
            }
        }
    }
    {
        sgemm(
            Trans::NoTranspose,
            Trans::NoTranspose,
            m,
            n,
            m,
            one,
            a,
            lda,
            r_,
            ldr,
            zero,
            c,
            ldc,
        )?;
    }
    {
        sgemm(
            Trans::NoTranspose,
            Trans::NoTranspose,
            m,
            n,
            n,
            -(one),
            l,
            ldl,
            b,
            ldb,
            one,
            c,
            ldc,
        )?;
    }
    {
        sgemm(
            Trans::NoTranspose,
            Trans::NoTranspose,
            m,
            n,
            m,
            one,
            d,
            ldd,
            r_,
            ldr,
            zero,
            f,
            ldf,
        )?;
    }
    {
        sgemm(
            Trans::NoTranspose,
            Trans::NoTranspose,
            m,
            n,
            n,
            -(one),
            l,
            ldl,
            e,
            lde,
            one,
            f,
            ldf,
        )?;
    }

    Ok(())
}

/// Real Double Precision implementation of `dlatm5`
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
pub fn dlatm5(
    prtype: i32,
    m: i32,
    n: i32,
    mut a: &mut Fa<f64>,
    lda: i32,
    mut b: &mut Fa<f64>,
    ldb: i32,
    mut c: &mut Fa<f64>,
    ldc: i32,
    mut d: &mut Fa<f64>,
    ldd: i32,
    mut e: &mut Fa<f64>,
    lde: i32,
    mut f: &mut Fa<f64>,
    ldf: i32,
    mut r_: &mut Fa<f64>,
    ldr: i32,
    mut l: &mut Fa<f64>,
    ldl: i32,
    alpha: f64,
    mut qblcka: i32,
    mut qblckb: i32,
) -> Result<()> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut k: i32 = 0;
    let mut imeps: f64 = zero;
    let mut reeps: f64 = zero;
    if (prtype == 1) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        if (i == j) {
                            a[(i, j)] = one;
                            d[(i, j)] = one;
                        } else if (i == (j - 1)) {
                            a[(i, j)] = -(one);
                            d[(i, j)] = zero;
                        } else {
                            a[(i, j)] = zero;
                            d[(i, j)] = zero;
                        }

                        j += st_;
                    }
                }

                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        if (i == j) {
                            b[(i, j)] = (one - alpha);
                            e[(i, j)] = one;
                        } else if (i == (j - 1)) {
                            b[(i, j)] = one;
                            e[(i, j)] = zero;
                        } else {
                            b[(i, j)] = zero;
                            e[(i, j)] = zero;
                        }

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
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        r_[(i, j)] = ((lit(0.5) - (fr((i / j))).sin()) * lit(20.0));
                        l[(i, j)] = r_[(i, j)];

                        j += st_;
                    }
                }

                i += st_;
            }
        }
    } else if ((prtype == 2) || (prtype == 3)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        if (i <= j) {
                            a[(i, j)] = ((lit(0.5) - (fr(i)).sin()) * lit(2.0));
                            d[(i, j)] = ((lit(0.5) - (fr((i * j))).sin()) * lit(2.0));
                        } else {
                            a[(i, j)] = zero;
                            d[(i, j)] = zero;
                        }

                        j += st_;
                    }
                }

                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        if (i <= j) {
                            b[(i, j)] = ((lit(0.5) - (fr((i + j))).sin()) * lit(2.0));
                            e[(i, j)] = ((lit(0.5) - (fr(j)).sin()) * lit(2.0));
                        } else {
                            b[(i, j)] = zero;
                            e[(i, j)] = zero;
                        }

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
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        r_[(i, j)] = ((lit(0.5) - (fr((i * j))).sin()) * lit(20.0));
                        l[(i, j)] = ((lit(0.5) - (fr((i + j))).sin()) * lit(20.0));

                        j += st_;
                    }
                }

                i += st_;
            }
        }
        if (prtype == 3) {
            if (qblcka <= 1) {
                qblcka = 2;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (m - 1), qblcka);
                k = lo_;
                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                    a[((k + 1), (k + 1))] = a[(k, k)];
                    a[((k + 1), k)] = -((a[(k, (k + 1))]).sin());

                    k += st_;
                }
            }
            if (qblckb <= 1) {
                qblckb = 2;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), qblckb);
                k = lo_;
                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                    b[((k + 1), (k + 1))] = b[(k, k)];
                    b[((k + 1), k)] = -((b[(k, (k + 1))]).sin());

                    k += st_;
                }
            }
        }
    } else if (prtype == 4) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        a[(i, j)] = ((lit(0.5) - (fr((i * j))).sin()) * lit(20.0));
                        d[(i, j)] = ((lit(0.5) - (fr((i + j))).sin()) * lit(2.0));

                        j += st_;
                    }
                }

                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        b[(i, j)] = ((lit(0.5) - (fr((i + j))).sin()) * lit(20.0));
                        e[(i, j)] = ((lit(0.5) - (fr((i * j))).sin()) * lit(2.0));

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
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        r_[(i, j)] = ((lit(0.5) - (fr((j / i))).sin()) * lit(20.0));
                        l[(i, j)] = ((lit(0.5) - (fr((i * j))).sin()) * lit(2.0));

                        j += st_;
                    }
                }

                i += st_;
            }
        }
    } else if (prtype >= 5) {
        reeps = (((lit(0.5) * lit(2.0)) * lit(20.0)) / alpha);
        imeps = ((lit(0.5) - lit(2.0)) / alpha);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        r_[(i, j)] = (((lit(0.5) - (fr((i * j))).sin()) * alpha) / lit(20.0));
                        l[(i, j)] = (((lit(0.5) - (fr((i + j))).sin()) * alpha) / lit(20.0));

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
                d[(i, i)] = one;

                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (i <= 4) {
                    a[(i, i)] = one;
                    if (i > 2) {
                        a[(i, i)] = (one + reeps);
                    }
                    if (((i % 2) != 0) && (i < m)) {
                        a[(i, (i + 1))] = imeps;
                    } else if (i > 1) {
                        a[(i, (i - 1))] = -(imeps);
                    }
                } else if (i <= 8) {
                    if (i <= 6) {
                        a[(i, i)] = reeps;
                    } else {
                        a[(i, i)] = -(reeps);
                    }
                    if (((i % 2) != 0) && (i < m)) {
                        a[(i, (i + 1))] = one;
                    } else if (i > 1) {
                        a[(i, (i - 1))] = -(one);
                    }
                } else {
                    a[(i, i)] = one;
                    if (((i % 2) != 0) && (i < m)) {
                        a[(i, (i + 1))] = (imeps * fr(2));
                    } else if (i > 1) {
                        a[(i, (i - 1))] = -(imeps * fr(2));
                    }
                }

                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                e[(i, i)] = one;
                if (i <= 4) {
                    b[(i, i)] = -(one);
                    if (i > 2) {
                        b[(i, i)] = (one - reeps);
                    }
                    if (((i % 2) != 0) && (i < n)) {
                        b[(i, (i + 1))] = imeps;
                    } else if (i > 1) {
                        b[(i, (i - 1))] = -(imeps);
                    }
                } else if (i <= 8) {
                    if (i <= 6) {
                        b[(i, i)] = reeps;
                    } else {
                        b[(i, i)] = -(reeps);
                    }
                    if (((i % 2) != 0) && (i < n)) {
                        b[(i, (i + 1))] = (one + imeps);
                    } else if (i > 1) {
                        b[(i, (i - 1))] = (-(one) - imeps);
                    }
                } else {
                    b[(i, i)] = (one - reeps);
                    if (((i % 2) != 0) && (i < n)) {
                        b[(i, (i + 1))] = (imeps * fr(2));
                    } else if (i > 1) {
                        b[(i, (i - 1))] = -(imeps * fr(2));
                    }
                }

                i += st_;
            }
        }
    }
    {
        dgemm(
            Trans::NoTranspose,
            Trans::NoTranspose,
            m,
            n,
            m,
            one,
            a,
            lda,
            r_,
            ldr,
            zero,
            c,
            ldc,
        )?;
    }
    {
        dgemm(
            Trans::NoTranspose,
            Trans::NoTranspose,
            m,
            n,
            n,
            -(one),
            l,
            ldl,
            b,
            ldb,
            one,
            c,
            ldc,
        )?;
    }
    {
        dgemm(
            Trans::NoTranspose,
            Trans::NoTranspose,
            m,
            n,
            m,
            one,
            d,
            ldd,
            r_,
            ldr,
            zero,
            f,
            ldf,
        )?;
    }
    {
        dgemm(
            Trans::NoTranspose,
            Trans::NoTranspose,
            m,
            n,
            n,
            -(one),
            l,
            ldl,
            e,
            lde,
            one,
            f,
            ldf,
        )?;
    }

    Ok(())
}

/// Complex Single Precision implementation of `clatm5`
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
pub fn clatm5(
    prtype: i32,
    m: i32,
    n: i32,
    mut a: &mut Fa<Complex<f32>>,
    lda: i32,
    mut b: &mut Fa<Complex<f32>>,
    ldb: i32,
    mut c: &mut Fa<Complex<f32>>,
    ldc: i32,
    mut d: &mut Fa<Complex<f32>>,
    ldd: i32,
    mut e: &mut Fa<Complex<f32>>,
    lde: i32,
    mut f: &mut Fa<Complex<f32>>,
    ldf: i32,
    mut r_: &mut Fa<Complex<f32>>,
    ldr: i32,
    mut l: &mut Fa<Complex<f32>>,
    ldl: i32,
    alpha: f32,
    mut qblcka: i32,
    mut qblckb: i32,
) -> Result<()> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut k: i32 = 0;
    let mut imeps: Complex<f32> = czero;
    let mut reeps: Complex<f32> = czero;
    if (prtype == 1) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        if (i == j) {
                            a[(i, j)] = cone;
                            d[(i, j)] = cone;
                        } else if (i == (j - 1)) {
                            a[(i, j)] = neg(cone);
                            d[(i, j)] = czero;
                        } else {
                            a[(i, j)] = czero;
                            d[(i, j)] = czero;
                        }

                        j += st_;
                    }
                }

                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        if (i == j) {
                            b[(i, j)] = (cone - T::from_real(alpha));
                            e[(i, j)] = cone;
                        } else if (i == (j - 1)) {
                            b[(i, j)] = cone;
                            e[(i, j)] = czero;
                        } else {
                            b[(i, j)] = czero;
                            e[(i, j)] = czero;
                        }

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
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        r_[(i, j)] = ((T::new(lit(0.5), lit(0.0))
                            - csin_(T::new(fr((i / j)), zero)))
                            * T::new(lit(20.0), lit(0.0)));
                        l[(i, j)] = r_[(i, j)];

                        j += st_;
                    }
                }

                i += st_;
            }
        }
    } else if ((prtype == 2) || (prtype == 3)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        if (i <= j) {
                            a[(i, j)] = ((T::new(lit(0.5), lit(0.0)) - csin_(T::new(fr(i), zero)))
                                * T::new(lit(2.0), lit(0.0)));
                            d[(i, j)] = ((T::new(lit(0.5), lit(0.0))
                                - csin_(T::new(fr((i * j)), zero)))
                                * T::new(lit(2.0), lit(0.0)));
                        } else {
                            a[(i, j)] = czero;
                            d[(i, j)] = czero;
                        }

                        j += st_;
                    }
                }

                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        if (i <= j) {
                            b[(i, j)] = ((T::new(lit(0.5), lit(0.0))
                                - csin_(T::new(fr((i + j)), zero)))
                                * T::new(lit(2.0), lit(0.0)));
                            e[(i, j)] = ((T::new(lit(0.5), lit(0.0)) - csin_(T::new(fr(j), zero)))
                                * T::new(lit(2.0), lit(0.0)));
                        } else {
                            b[(i, j)] = czero;
                            e[(i, j)] = czero;
                        }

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
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        r_[(i, j)] = ((T::new(lit(0.5), lit(0.0))
                            - csin_(T::new(fr((i * j)), zero)))
                            * T::new(lit(20.0), lit(0.0)));
                        l[(i, j)] = ((T::new(lit(0.5), lit(0.0))
                            - csin_(T::new(fr((i + j)), zero)))
                            * T::new(lit(20.0), lit(0.0)));

                        j += st_;
                    }
                }

                i += st_;
            }
        }
        if (prtype == 3) {
            if (qblcka <= 1) {
                qblcka = 2;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (m - 1), qblcka);
                k = lo_;
                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                    a[((k + 1), (k + 1))] = a[(k, k)];
                    a[((k + 1), k)] = neg(csin_(a[(k, (k + 1))]));

                    k += st_;
                }
            }
            if (qblckb <= 1) {
                qblckb = 2;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), qblckb);
                k = lo_;
                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                    b[((k + 1), (k + 1))] = b[(k, k)];
                    b[((k + 1), k)] = neg(csin_(b[(k, (k + 1))]));

                    k += st_;
                }
            }
        }
    } else if (prtype == 4) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        a[(i, j)] = ((T::new(lit(0.5), lit(0.0))
                            - csin_(T::new(fr((i * j)), zero)))
                            * T::new(lit(20.0), lit(0.0)));
                        d[(i, j)] = ((T::new(lit(0.5), lit(0.0))
                            - csin_(T::new(fr((i + j)), zero)))
                            * T::new(lit(2.0), lit(0.0)));

                        j += st_;
                    }
                }

                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        b[(i, j)] = ((T::new(lit(0.5), lit(0.0))
                            - csin_(T::new(fr((i + j)), zero)))
                            * T::new(lit(20.0), lit(0.0)));
                        e[(i, j)] = ((T::new(lit(0.5), lit(0.0))
                            - csin_(T::new(fr((i * j)), zero)))
                            * T::new(lit(2.0), lit(0.0)));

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
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        r_[(i, j)] = ((T::new(lit(0.5), lit(0.0))
                            - csin_(T::new(fr((j / i)), zero)))
                            * T::new(lit(20.0), lit(0.0)));
                        l[(i, j)] = ((T::new(lit(0.5), lit(0.0))
                            - csin_(T::new(fr((i * j)), zero)))
                            * T::new(lit(2.0), lit(0.0)));

                        j += st_;
                    }
                }

                i += st_;
            }
        }
    } else if (prtype >= 5) {
        reeps = ((T::new(lit(0.5), lit(0.0)) * T::new(lit(2.0), lit(0.0)))
            * T::new(lit(20.0), lit(0.0)))
        .fortran_div(T::from_real(alpha));
        imeps = (T::new(lit(0.5), lit(0.0)) - T::new(lit(2.0), lit(0.0)))
            .fortran_div(T::from_real(alpha));
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        r_[(i, j)] = ((T::new(lit(0.5), lit(0.0))
                            - csin_(T::new(fr((i * j)), zero)))
                            * T::from_real(alpha))
                        .fortran_div(T::new(lit(20.0), lit(0.0)));
                        l[(i, j)] = ((T::new(lit(0.5), lit(0.0))
                            - csin_(T::new(fr((i + j)), zero)))
                            * T::from_real(alpha))
                        .fortran_div(T::new(lit(20.0), lit(0.0)));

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
                d[(i, i)] = cone;

                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (i <= 4) {
                    a[(i, i)] = cone;
                    if (i > 2) {
                        a[(i, i)] = (cone + reeps);
                    }
                    if (((i % 2) != 0) && (i < m)) {
                        a[(i, (i + 1))] = imeps;
                    } else if (i > 1) {
                        a[(i, (i - 1))] = neg(imeps);
                    }
                } else if (i <= 8) {
                    if (i <= 6) {
                        a[(i, i)] = reeps;
                    } else {
                        a[(i, i)] = neg(reeps);
                    }
                    if (((i % 2) != 0) && (i < m)) {
                        a[(i, (i + 1))] = cone;
                    } else if (i > 1) {
                        a[(i, (i - 1))] = neg(cone);
                    }
                } else {
                    a[(i, i)] = cone;
                    if (((i % 2) != 0) && (i < m)) {
                        a[(i, (i + 1))] = (imeps * T::from_real(fr(2)));
                    } else if (i > 1) {
                        a[(i, (i - 1))] = neg((imeps * T::from_real(fr(2))));
                    }
                }

                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                e[(i, i)] = cone;
                if (i <= 4) {
                    b[(i, i)] = neg(cone);
                    if (i > 2) {
                        b[(i, i)] = (cone - reeps);
                    }
                    if (((i % 2) != 0) && (i < n)) {
                        b[(i, (i + 1))] = imeps;
                    } else if (i > 1) {
                        b[(i, (i - 1))] = neg(imeps);
                    }
                } else if (i <= 8) {
                    if (i <= 6) {
                        b[(i, i)] = reeps;
                    } else {
                        b[(i, i)] = neg(reeps);
                    }
                    if (((i % 2) != 0) && (i < n)) {
                        b[(i, (i + 1))] = (cone + imeps);
                    } else if (i > 1) {
                        b[(i, (i - 1))] = (neg(cone) - imeps);
                    }
                } else {
                    b[(i, i)] = (cone - reeps);
                    if (((i % 2) != 0) && (i < n)) {
                        b[(i, (i + 1))] = (imeps * T::from_real(fr(2)));
                    } else if (i > 1) {
                        b[(i, (i - 1))] = neg((imeps * T::from_real(fr(2))));
                    }
                }

                i += st_;
            }
        }
    }
    {
        cgemm(
            Trans::NoTranspose,
            Trans::NoTranspose,
            m,
            n,
            m,
            cone,
            a,
            lda,
            r_,
            ldr,
            czero,
            c,
            ldc,
        )?;
    }
    {
        cgemm(
            Trans::NoTranspose,
            Trans::NoTranspose,
            m,
            n,
            n,
            neg(cone),
            l,
            ldl,
            b,
            ldb,
            cone,
            c,
            ldc,
        )?;
    }
    {
        cgemm(
            Trans::NoTranspose,
            Trans::NoTranspose,
            m,
            n,
            m,
            cone,
            d,
            ldd,
            r_,
            ldr,
            czero,
            f,
            ldf,
        )?;
    }
    {
        cgemm(
            Trans::NoTranspose,
            Trans::NoTranspose,
            m,
            n,
            n,
            neg(cone),
            l,
            ldl,
            e,
            lde,
            cone,
            f,
            ldf,
        )?;
    }

    Ok(())
}

/// Complex Double Precision implementation of `zlatm5`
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
pub fn zlatm5(
    prtype: i32,
    m: i32,
    n: i32,
    mut a: &mut Fa<Complex<f64>>,
    lda: i32,
    mut b: &mut Fa<Complex<f64>>,
    ldb: i32,
    mut c: &mut Fa<Complex<f64>>,
    ldc: i32,
    mut d: &mut Fa<Complex<f64>>,
    ldd: i32,
    mut e: &mut Fa<Complex<f64>>,
    lde: i32,
    mut f: &mut Fa<Complex<f64>>,
    ldf: i32,
    mut r_: &mut Fa<Complex<f64>>,
    ldr: i32,
    mut l: &mut Fa<Complex<f64>>,
    ldl: i32,
    alpha: f64,
    mut qblcka: i32,
    mut qblckb: i32,
) -> Result<()> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut k: i32 = 0;
    let mut imeps: Complex<f64> = czero;
    let mut reeps: Complex<f64> = czero;
    if (prtype == 1) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        if (i == j) {
                            a[(i, j)] = cone;
                            d[(i, j)] = cone;
                        } else if (i == (j - 1)) {
                            a[(i, j)] = neg(cone);
                            d[(i, j)] = czero;
                        } else {
                            a[(i, j)] = czero;
                            d[(i, j)] = czero;
                        }

                        j += st_;
                    }
                }

                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        if (i == j) {
                            b[(i, j)] = (cone - T::from_real(alpha));
                            e[(i, j)] = cone;
                        } else if (i == (j - 1)) {
                            b[(i, j)] = cone;
                            e[(i, j)] = czero;
                        } else {
                            b[(i, j)] = czero;
                            e[(i, j)] = czero;
                        }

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
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        r_[(i, j)] = ((T::new(lit(0.5), lit(0.0))
                            - csin_(T::new(fr((i / j)), zero)))
                            * T::new(lit(20.0), lit(0.0)));
                        l[(i, j)] = r_[(i, j)];

                        j += st_;
                    }
                }

                i += st_;
            }
        }
    } else if ((prtype == 2) || (prtype == 3)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        if (i <= j) {
                            a[(i, j)] = ((T::new(lit(0.5), lit(0.0)) - csin_(T::new(fr(i), zero)))
                                * T::new(lit(2.0), lit(0.0)));
                            d[(i, j)] = ((T::new(lit(0.5), lit(0.0))
                                - csin_(T::new(fr((i * j)), zero)))
                                * T::new(lit(2.0), lit(0.0)));
                        } else {
                            a[(i, j)] = czero;
                            d[(i, j)] = czero;
                        }

                        j += st_;
                    }
                }

                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        if (i <= j) {
                            b[(i, j)] = ((T::new(lit(0.5), lit(0.0))
                                - csin_(T::new(fr((i + j)), zero)))
                                * T::new(lit(2.0), lit(0.0)));
                            e[(i, j)] = ((T::new(lit(0.5), lit(0.0)) - csin_(T::new(fr(j), zero)))
                                * T::new(lit(2.0), lit(0.0)));
                        } else {
                            b[(i, j)] = czero;
                            e[(i, j)] = czero;
                        }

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
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        r_[(i, j)] = ((T::new(lit(0.5), lit(0.0))
                            - csin_(T::new(fr((i * j)), zero)))
                            * T::new(lit(20.0), lit(0.0)));
                        l[(i, j)] = ((T::new(lit(0.5), lit(0.0))
                            - csin_(T::new(fr((i + j)), zero)))
                            * T::new(lit(20.0), lit(0.0)));

                        j += st_;
                    }
                }

                i += st_;
            }
        }
        if (prtype == 3) {
            if (qblcka <= 1) {
                qblcka = 2;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (m - 1), qblcka);
                k = lo_;
                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                    a[((k + 1), (k + 1))] = a[(k, k)];
                    a[((k + 1), k)] = neg(csin_(a[(k, (k + 1))]));

                    k += st_;
                }
            }
            if (qblckb <= 1) {
                qblckb = 2;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), qblckb);
                k = lo_;
                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                    b[((k + 1), (k + 1))] = b[(k, k)];
                    b[((k + 1), k)] = neg(csin_(b[(k, (k + 1))]));

                    k += st_;
                }
            }
        }
    } else if (prtype == 4) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        a[(i, j)] = ((T::new(lit(0.5), lit(0.0))
                            - csin_(T::new(fr((i * j)), zero)))
                            * T::new(lit(20.0), lit(0.0)));
                        d[(i, j)] = ((T::new(lit(0.5), lit(0.0))
                            - csin_(T::new(fr((i + j)), zero)))
                            * T::new(lit(2.0), lit(0.0)));

                        j += st_;
                    }
                }

                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        b[(i, j)] = ((T::new(lit(0.5), lit(0.0))
                            - csin_(T::new(fr((i + j)), zero)))
                            * T::new(lit(20.0), lit(0.0)));
                        e[(i, j)] = ((T::new(lit(0.5), lit(0.0))
                            - csin_(T::new(fr((i * j)), zero)))
                            * T::new(lit(2.0), lit(0.0)));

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
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        r_[(i, j)] = ((T::new(lit(0.5), lit(0.0))
                            - csin_(T::new(fr((j / i)), zero)))
                            * T::new(lit(20.0), lit(0.0)));
                        l[(i, j)] = ((T::new(lit(0.5), lit(0.0))
                            - csin_(T::new(fr((i * j)), zero)))
                            * T::new(lit(2.0), lit(0.0)));

                        j += st_;
                    }
                }

                i += st_;
            }
        }
    } else if (prtype >= 5) {
        reeps = ((T::new(lit(0.5), lit(0.0)) * T::new(lit(2.0), lit(0.0)))
            * T::new(lit(20.0), lit(0.0)))
        .fortran_div(T::from_real(alpha));
        imeps = (T::new(lit(0.5), lit(0.0)) - T::new(lit(2.0), lit(0.0)))
            .fortran_div(T::from_real(alpha));
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        r_[(i, j)] = ((T::new(lit(0.5), lit(0.0))
                            - csin_(T::new(fr((i * j)), zero)))
                            * T::from_real(alpha))
                        .fortran_div(T::new(lit(20.0), lit(0.0)));
                        l[(i, j)] = ((T::new(lit(0.5), lit(0.0))
                            - csin_(T::new(fr((i + j)), zero)))
                            * T::from_real(alpha))
                        .fortran_div(T::new(lit(20.0), lit(0.0)));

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
                d[(i, i)] = cone;

                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (i <= 4) {
                    a[(i, i)] = cone;
                    if (i > 2) {
                        a[(i, i)] = (cone + reeps);
                    }
                    if (((i % 2) != 0) && (i < m)) {
                        a[(i, (i + 1))] = imeps;
                    } else if (i > 1) {
                        a[(i, (i - 1))] = neg(imeps);
                    }
                } else if (i <= 8) {
                    if (i <= 6) {
                        a[(i, i)] = reeps;
                    } else {
                        a[(i, i)] = neg(reeps);
                    }
                    if (((i % 2) != 0) && (i < m)) {
                        a[(i, (i + 1))] = cone;
                    } else if (i > 1) {
                        a[(i, (i - 1))] = neg(cone);
                    }
                } else {
                    a[(i, i)] = cone;
                    if (((i % 2) != 0) && (i < m)) {
                        a[(i, (i + 1))] = (imeps * T::from_real(fr(2)));
                    } else if (i > 1) {
                        a[(i, (i - 1))] = neg((imeps * T::from_real(fr(2))));
                    }
                }

                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                e[(i, i)] = cone;
                if (i <= 4) {
                    b[(i, i)] = neg(cone);
                    if (i > 2) {
                        b[(i, i)] = (cone - reeps);
                    }
                    if (((i % 2) != 0) && (i < n)) {
                        b[(i, (i + 1))] = imeps;
                    } else if (i > 1) {
                        b[(i, (i - 1))] = neg(imeps);
                    }
                } else if (i <= 8) {
                    if (i <= 6) {
                        b[(i, i)] = reeps;
                    } else {
                        b[(i, i)] = neg(reeps);
                    }
                    if (((i % 2) != 0) && (i < n)) {
                        b[(i, (i + 1))] = (cone + imeps);
                    } else if (i > 1) {
                        b[(i, (i - 1))] = (neg(cone) - imeps);
                    }
                } else {
                    b[(i, i)] = (cone - reeps);
                    if (((i % 2) != 0) && (i < n)) {
                        b[(i, (i + 1))] = (imeps * T::from_real(fr(2)));
                    } else if (i > 1) {
                        b[(i, (i - 1))] = neg((imeps * T::from_real(fr(2))));
                    }
                }

                i += st_;
            }
        }
    }
    {
        zgemm(
            Trans::NoTranspose,
            Trans::NoTranspose,
            m,
            n,
            m,
            cone,
            a,
            lda,
            r_,
            ldr,
            czero,
            c,
            ldc,
        )?;
    }
    {
        zgemm(
            Trans::NoTranspose,
            Trans::NoTranspose,
            m,
            n,
            n,
            neg(cone),
            l,
            ldl,
            b,
            ldb,
            cone,
            c,
            ldc,
        )?;
    }
    {
        zgemm(
            Trans::NoTranspose,
            Trans::NoTranspose,
            m,
            n,
            m,
            cone,
            d,
            ldd,
            r_,
            ldr,
            czero,
            f,
            ldf,
        )?;
    }
    {
        zgemm(
            Trans::NoTranspose,
            Trans::NoTranspose,
            m,
            n,
            n,
            neg(cone),
            l,
            ldl,
            e,
            lde,
            cone,
            f,
            ldf,
        )?;
    }

    Ok(())
}
