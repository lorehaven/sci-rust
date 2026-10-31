//! Applies a (Givens) rotation to two adjacent rows or columns, with the corner elements held in separate variables.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//!
//! SLAROT applies a (Givens) rotation to two adjacent rows or
//! columns, where one element of the first and/or last column/row
//! for use on matrices stored in some format other than GE, so
//! that elements of the matrix may be used or modified for which
//! no array element is provided.
//!
//! One example is a symmetric matrix in SB format (bandwidth=4), for
//! which UPLO='L':  Two adjacent rows will have the format:
//!
//! row j:     C> C> C> C> C> .  .  .  .
//! row j+1:      C> C> C> C> C> .  .  .  .
//!
//! '*' indicates elements for which storage is provided,
//! '.' indicates elements for which no storage is provided, but
//! are not necessarily zero; their values are determined by
//! symmetry.  ' ' indicates elements which are necessarily zero,
//! and have no storage provided.
//!
//! Those columns which have two '*'s can be handled by SROT.
//! Those columns which have no '*'s can be ignored, since as long
//! as the Givens rotations are carefully applied to preserve
//! symmetry, their values are determined.
//! Those columns which have one '*' have to be handled separately,
//! by using separate variables "p" and "q":
//!
//! row j:     C> C> C> C> C> p  .  .  .
//! row j+1:   q  C> C> C> C> C> .  .  .  .
//!
//! The element p would have to be set correctly, then that column
//! is rotated, setting p to its new value.  The next call to
//! SLAROT would rotate columns j and j+1, using p, and restore
//! symmetry.  The element q would start out being zero, and be
//! made non-zero by the rotation.  Later, rotations would presumably
//! be chosen to zero q out.
//!
//! Typical Calling Sequences: rotating the i-th and (i+1)-st rows.
//! ------- ------- ---------
//!
//! General dense matrix:
//!
//! CALL SLAROT(.TRUE.,.FALSE.,.FALSE., N, C,S,
//! A(i,1),LDA, DUMMY, DUMMY)
//!
//! General banded matrix in GB format:
//!
//! j = MAX(1, i-KL )
//! NL = MIN( N, i+KU+1 ) + 1-j
//! CALL SLAROT( .TRUE., i-KL.GE.1, i+KU.LT.N, NL, C,S,
//! A(KU+i+1-j,j),LDA-1, XLEFT, XRIGHT )
//!
//! [ note that i+1-j is just MIN(i,KL+1) ]
//!
//! Symmetric banded matrix in SY format, bandwidth K,
//! lower triangle only:
//!
//! j = MAX(1, i-K )
//! NL = MIN( K+1, i ) + 1
//! CALL SLAROT( .TRUE., i-K.GE.1, .TRUE., NL, C,S,
//! A(i,j), LDA, XLEFT, XRIGHT )
//!
//! Same, but upper triangle only:
//!
//! NL = MIN( K+1, N-i ) + 1
//! CALL SLAROT( .TRUE., .TRUE., i+K.LT.N, NL, C,S,
//! A(i,i), LDA, XLEFT, XRIGHT )
//!
//! Symmetric banded matrix in SB format, bandwidth K,
//! lower triangle only:
//!
//! [ same as for SY, except:]
//! . . . .
//! A(i+1-j,j), LDA-1, XLEFT, XRIGHT )
//!
//! [ note that i+1-j is just MIN(i,K+1) ]
//!
//! Same, but upper triangle only:
//! . . .
//! A(K+1,i), LDA-1, XLEFT, XRIGHT )
//!
//! Rotating columns is just the transpose of rotating rows, except
//! for GB and SB: (rotating columns i and i+1)
//!
//! GB:
//! j = MAX(1, i-KU )
//! NL = MIN( N, i+KL+1 ) + 1-j
//! CALL SLAROT( .TRUE., i-KU.GE.1, i+KL.LT.N, NL, C,S,
//! A(KU+j+1-i,i),LDA-1, XTOP, XBOTTM )
//!
//! [note that KU+j+1-i is just MAX(1,KU+2-i)]
//!
//! SB: (upper triangle)
//!
//! . . . . . .
//! A(K+j+1-i,i),LDA-1, XTOP, XBOTTM )
//!
//! SB: (lower triangle)
//!
//! . . . . . .
//! A(1,i),LDA-1, XTOP, XBOTTM )
//! LROWS  - LOGICAL
//! If .TRUE., then SLAROT will rotate two rows.  If .FALSE.,
//! then it will rotate two columns.
//! Not modified.
//!
//! LLEFT  - LOGICAL
//! If .TRUE., then XLEFT will be used instead of the
//! corresponding element of A for the first element in the
//! second row (if LROWS=.FALSE.) or column (if LROWS=.TRUE.)
//! If .FALSE., then the corresponding element of A will be
//! used.
//! Not modified.
//!
//! LRIGHT - LOGICAL
//! If .TRUE., then XRIGHT will be used instead of the
//! corresponding element of A for the last element in the
//! first row (if LROWS=.FALSE.) or column (if LROWS=.TRUE.) If
//! .FALSE., then the corresponding element of A will be used.
//! Not modified.
//!
//! NL     - INTEGER
//! The length of the rows (if LROWS=.TRUE.) or columns (if
//! LROWS=.FALSE.) to be rotated.  If XLEFT and/or XRIGHT are
//! used, the columns/rows they are in should be included in
//! NL, e.g., if LLEFT = LRIGHT = .TRUE., then NL must be at
//! least 2.  The number of rows/columns to be rotated
//! exclusive of those involving XLEFT and/or XRIGHT may
//! not be negative, i.e., NL minus how many of LLEFT and
//! LRIGHT are .TRUE. must be at least zero; if not, XERBLA
//! will be called.
//! Not modified.
//!
//! C, S   - REAL
//! Specify the Givens rotation to be applied.  If LROWS is
//! true, then the matrix ( c  s )
//! (-s  c )  is applied from the left;
//! if false, then the transpose thereof is applied from the
//! right.  For a Givens rotation, C**2 + S**2 should be 1,
//! but this is not checked.
//! Not modified.
//!
//! A      - REAL array.
//! The array containing the rows/columns to be rotated.  The
//! first element of A should be the upper left element to
//! be rotated.
//! Read and modified.
//!
//! LDA    - INTEGER
//! The "effective" leading dimension of A.  If A contains
//! a matrix stored in GE or SY format, then this is just
//! the leading dimension of A as dimensioned in the calling
//! routine.  If A contains a matrix stored in band (GB or SB)
//! format, then this should be *one less* than the leading
//! dimension used in the calling routine.  Thus, if
//! A were dimensioned A(LDA,*) in SLAROT, then A(1,j) would
//! be the j-th element in the first of the two rows
//! to be rotated, and A(2,j) would be the j-th in the second,
//! regardless of how the array may be stored in the calling
//! routine.  [A cannot, however, actually be dimensioned thus,
//! since for band format, the row number may exceed LDA, which
//! is not legal FORTRAN.]
//! If LROWS=.TRUE., then LDA must be at least 1, otherwise
//! it must be at least NL minus the number of .TRUE. values
//! in XLEFT and XRIGHT.
//! Not modified.
//!
//! XLEFT  - REAL
//! If LLEFT is .TRUE., then XLEFT will be used and modified
//! instead of A(2,1) (if LROWS=.TRUE.) or A(1,2)
//! (if LROWS=.FALSE.).
//! Read and modified.
//!
//! XRIGHT - REAL
//! If LRIGHT is .TRUE., then XRIGHT will be used and modified
//! instead of A(1,NL) (if LROWS=.TRUE.) or A(NL,1)
//! (if LROWS=.FALSE.).
//! Read and modified.
//!
//! # Arguments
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
use num::complex::Complex;
use num::{One, Zero};

use crate::blas::lsame::lsame;
use crate::blas::rot::{drot, srot};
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
    let (m, e, _) = num::Float::integer_decode(x);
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
    num::ToPrimitive::to_i32(&x).unwrap_or(0)
}

#[allow(dead_code)]
fn neg<T: Scalar<Real = R> + Number, R: RealScalar>(x: T) -> T {
    x.scale_real(-R::one())
}

/// Real Single Precision implementation of `slarot`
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
pub fn slarot(
    lrows: bool,
    lleft: bool,
    lright: bool,
    nl: i32,
    c: f32,
    s: f32,
    mut a: &mut Fa<f32>,
    lda: i32,
    xleft_out: &mut f32,
    xright_out: &mut f32,
) -> Result<()> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num::NumCast>::from(v).unwrap_or(zero) };
    let mut xleft = *xleft_out;
    let mut xright = *xright_out;
    let mut iinc: i32 = 0;
    let mut inext: i32 = 0;
    let mut ix: i32 = 0;
    let mut iy: i32 = 0;
    let mut iyt: i32 = 0;
    let mut nt: i32 = 0;
    let mut xt_s: Fa<f32> = FortranArray::new(&vec![zero; (2) as usize], &[(2) as usize]);
    let xt = &mut xt_s;
    let mut yt_s: Fa<f32> = FortranArray::new(&vec![zero; (2) as usize], &[(2) as usize]);
    let yt = &mut yt_s;
    if lrows {
        iinc = lda;
        inext = 1;
    } else {
        iinc = 1;
        inext = lda;
    }
    if lleft {
        nt = 1;
        ix = (1 + iinc);
        iy = (2 + lda);
        xt[1_i32] = a[1_i32];
        yt[1_i32] = xleft;
    } else {
        nt = 0;
        ix = 1;
        iy = (1 + inext);
    }
    if lright {
        iyt = ((1 + inext) + ((nl - 1) * iinc));
        nt = (nt + 1);
        xt[nt] = xright;
        yt[nt] = a[iyt];
    }
    if (nl < nt) {
        return Err(LapackError::invalid_argument(4, "invalid argument"));
        {
            *xleft_out = xleft;
            *xright_out = xright;
            return Ok(());
        }
    }
    if ((lda <= 0) || (!(lrows) && (lda < (nl - nt)))) {
        return Err(LapackError::invalid_argument(8, "invalid argument"));
        {
            *xleft_out = xleft;
            *xright_out = xright;
            return Ok(());
        }
    }
    {
        let w2_n = (1 + (((nl - nt) - 1) * i32::abs((iinc)))).max(1);
        let mut w2_ = vwin(a, (ix - 1), w2_n);
        let w2_o = w2_.clone();
        let w4_n = (1 + (((nl - nt) - 1) * i32::abs((iinc)))).max(1);
        let mut w4_ = vwin(a, (iy - 1), w4_n);
        let w4_o = w4_.clone();
        srot((nl - nt), &mut w2_, iinc, &mut w4_, iinc, c, s);
        vput_(a, (ix - 1), w2_n, &w2_, &w2_o);
        vput_(a, (iy - 1), w4_n, &w4_, &w4_o);
    }
    {
        srot(nt, xt, 1, yt, 1, c, s);
    }
    if lleft {
        a[1_i32] = xt[1_i32];
        xleft = yt[1_i32];
    }
    if lright {
        xright = xt[nt];
        a[iyt] = yt[nt];
    }
    {
        *xleft_out = xleft;
        *xright_out = xright;
        return Ok(());
    }

    *xleft_out = xleft;
    *xright_out = xright;
    Ok(())
}

/// Real Double Precision implementation of `dlarot`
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
pub fn dlarot(
    lrows: bool,
    lleft: bool,
    lright: bool,
    nl: i32,
    c: f64,
    s: f64,
    mut a: &mut Fa<f64>,
    lda: i32,
    xleft_out: &mut f64,
    xright_out: &mut f64,
) -> Result<()> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num::NumCast>::from(v).unwrap_or(zero) };
    let mut xleft = *xleft_out;
    let mut xright = *xright_out;
    let mut iinc: i32 = 0;
    let mut inext: i32 = 0;
    let mut ix: i32 = 0;
    let mut iy: i32 = 0;
    let mut iyt: i32 = 0;
    let mut nt: i32 = 0;
    let mut xt_s: Fa<f64> = FortranArray::new(&vec![zero; (2) as usize], &[(2) as usize]);
    let xt = &mut xt_s;
    let mut yt_s: Fa<f64> = FortranArray::new(&vec![zero; (2) as usize], &[(2) as usize]);
    let yt = &mut yt_s;
    if lrows {
        iinc = lda;
        inext = 1;
    } else {
        iinc = 1;
        inext = lda;
    }
    if lleft {
        nt = 1;
        ix = (1 + iinc);
        iy = (2 + lda);
        xt[1_i32] = a[1_i32];
        yt[1_i32] = xleft;
    } else {
        nt = 0;
        ix = 1;
        iy = (1 + inext);
    }
    if lright {
        iyt = ((1 + inext) + ((nl - 1) * iinc));
        nt = (nt + 1);
        xt[nt] = xright;
        yt[nt] = a[iyt];
    }
    if (nl < nt) {
        return Err(LapackError::invalid_argument(4, "invalid argument"));
        {
            *xleft_out = xleft;
            *xright_out = xright;
            return Ok(());
        }
    }
    if ((lda <= 0) || (!(lrows) && (lda < (nl - nt)))) {
        return Err(LapackError::invalid_argument(8, "invalid argument"));
        {
            *xleft_out = xleft;
            *xright_out = xright;
            return Ok(());
        }
    }
    {
        let w2_n = (1 + (((nl - nt) - 1) * i32::abs((iinc)))).max(1);
        let mut w2_ = vwin(a, (ix - 1), w2_n);
        let w2_o = w2_.clone();
        let w4_n = (1 + (((nl - nt) - 1) * i32::abs((iinc)))).max(1);
        let mut w4_ = vwin(a, (iy - 1), w4_n);
        let w4_o = w4_.clone();
        drot((nl - nt), &mut w2_, iinc, &mut w4_, iinc, c, s);
        vput_(a, (ix - 1), w2_n, &w2_, &w2_o);
        vput_(a, (iy - 1), w4_n, &w4_, &w4_o);
    }
    {
        drot(nt, xt, 1, yt, 1, c, s);
    }
    if lleft {
        a[1_i32] = xt[1_i32];
        xleft = yt[1_i32];
    }
    if lright {
        xright = xt[nt];
        a[iyt] = yt[nt];
    }
    {
        *xleft_out = xleft;
        *xright_out = xright;
        return Ok(());
    }

    *xleft_out = xleft;
    *xright_out = xright;
    Ok(())
}

/// Complex Single Precision implementation of `clarot`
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
pub fn clarot(
    lrows: bool,
    lleft: bool,
    lright: bool,
    nl: i32,
    mut c: Complex<f32>,
    mut s: Complex<f32>,
    mut a: &mut Fa<Complex<f32>>,
    lda: i32,
    xleft_out: &mut Complex<f32>,
    xright_out: &mut Complex<f32>,
) -> Result<()> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num::NumCast>::from(v).unwrap_or(zero) };
    let mut xleft = *xleft_out;
    let mut xright = *xright_out;
    let mut iinc: i32 = 0;
    let mut inext: i32 = 0;
    let mut ix: i32 = 0;
    let mut iy: i32 = 0;
    let mut iyt: i32 = 0;
    let mut j: i32 = 0;
    let mut nt: i32 = 0;
    let mut tempx: Complex<f32> = czero;
    let mut xt_s: Fa<Complex<f32>> = FortranArray::new(&vec![czero; (2) as usize], &[(2) as usize]);
    let xt = &mut xt_s;
    let mut yt_s: Fa<Complex<f32>> = FortranArray::new(&vec![czero; (2) as usize], &[(2) as usize]);
    let yt = &mut yt_s;
    if lrows {
        iinc = lda;
        inext = 1;
    } else {
        iinc = 1;
        inext = lda;
    }
    if lleft {
        nt = 1;
        ix = (1 + iinc);
        iy = (2 + lda);
        xt[1_i32] = a[1_i32];
        yt[1_i32] = xleft;
    } else {
        nt = 0;
        ix = 1;
        iy = (1 + inext);
    }
    if lright {
        iyt = ((1 + inext) + ((nl - 1) * iinc));
        nt = (nt + 1);
        xt[nt] = xright;
        yt[nt] = a[iyt];
    }
    if (nl < nt) {
        return Err(LapackError::invalid_argument(4, "invalid argument"));
        {
            *xleft_out = xleft;
            *xright_out = xright;
            return Ok(());
        }
    }
    if ((lda <= 0) || (!(lrows) && (lda < (nl - nt)))) {
        return Err(LapackError::invalid_argument(8, "invalid argument"));
        {
            *xleft_out = xleft;
            *xright_out = xright;
            return Ok(());
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (0, ((nl - nt) - 1), 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            tempx = ((c * a[(ix + (j * iinc))]) + (s * a[(iy + (j * iinc))]));
            a[(iy + (j * iinc))] = (neg(((s).conjugate() * a[(ix + (j * iinc))]))
                + ((c).conjugate() * a[(iy + (j * iinc))]));
            a[(ix + (j * iinc))] = tempx;

            j += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nt, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            tempx = ((c * xt[j]) + (s * yt[j]));
            yt[j] = (neg(((s).conjugate() * xt[j])) + ((c).conjugate() * yt[j]));
            xt[j] = tempx;

            j += st_;
        }
    }
    if lleft {
        a[1_i32] = xt[1_i32];
        xleft = yt[1_i32];
    }
    if lright {
        xright = xt[nt];
        a[iyt] = yt[nt];
    }
    {
        *xleft_out = xleft;
        *xright_out = xright;
        return Ok(());
    }

    *xleft_out = xleft;
    *xright_out = xright;
    Ok(())
}

/// Complex Double Precision implementation of `zlarot`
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
pub fn zlarot(
    lrows: bool,
    lleft: bool,
    lright: bool,
    nl: i32,
    mut c: Complex<f64>,
    mut s: Complex<f64>,
    mut a: &mut Fa<Complex<f64>>,
    lda: i32,
    xleft_out: &mut Complex<f64>,
    xright_out: &mut Complex<f64>,
) -> Result<()> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num::NumCast>::from(v).unwrap_or(zero) };
    let mut xleft = *xleft_out;
    let mut xright = *xright_out;
    let mut iinc: i32 = 0;
    let mut inext: i32 = 0;
    let mut ix: i32 = 0;
    let mut iy: i32 = 0;
    let mut iyt: i32 = 0;
    let mut j: i32 = 0;
    let mut nt: i32 = 0;
    let mut tempx: Complex<f64> = czero;
    let mut xt_s: Fa<Complex<f64>> = FortranArray::new(&vec![czero; (2) as usize], &[(2) as usize]);
    let xt = &mut xt_s;
    let mut yt_s: Fa<Complex<f64>> = FortranArray::new(&vec![czero; (2) as usize], &[(2) as usize]);
    let yt = &mut yt_s;
    if lrows {
        iinc = lda;
        inext = 1;
    } else {
        iinc = 1;
        inext = lda;
    }
    if lleft {
        nt = 1;
        ix = (1 + iinc);
        iy = (2 + lda);
        xt[1_i32] = a[1_i32];
        yt[1_i32] = xleft;
    } else {
        nt = 0;
        ix = 1;
        iy = (1 + inext);
    }
    if lright {
        iyt = ((1 + inext) + ((nl - 1) * iinc));
        nt = (nt + 1);
        xt[nt] = xright;
        yt[nt] = a[iyt];
    }
    if (nl < nt) {
        return Err(LapackError::invalid_argument(4, "invalid argument"));
        {
            *xleft_out = xleft;
            *xright_out = xright;
            return Ok(());
        }
    }
    if ((lda <= 0) || (!(lrows) && (lda < (nl - nt)))) {
        return Err(LapackError::invalid_argument(8, "invalid argument"));
        {
            *xleft_out = xleft;
            *xright_out = xright;
            return Ok(());
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (0, ((nl - nt) - 1), 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            tempx = ((c * a[(ix + (j * iinc))]) + (s * a[(iy + (j * iinc))]));
            a[(iy + (j * iinc))] = (neg(((s).conjugate() * a[(ix + (j * iinc))]))
                + ((c).conjugate() * a[(iy + (j * iinc))]));
            a[(ix + (j * iinc))] = tempx;

            j += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nt, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            tempx = ((c * xt[j]) + (s * yt[j]));
            yt[j] = (neg(((s).conjugate() * xt[j])) + ((c).conjugate() * yt[j]));
            xt[j] = tempx;

            j += st_;
        }
    }
    if lleft {
        a[1_i32] = xt[1_i32];
        xleft = yt[1_i32];
    }
    if lright {
        xright = xt[nt];
        a[iyt] = yt[nt];
    }
    {
        *xleft_out = xleft;
        *xright_out = xright;
        return Ok(());
    }

    *xleft_out = xleft;
    *xright_out = xright;
    Ok(())
}
