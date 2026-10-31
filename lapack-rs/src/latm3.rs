//! Returns the `(i, j)` entry of a random matrix and its position in the packed storage (`latmr`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//!
//! SLATM3 returns the (ISUB,JSUB) entry of a random matrix of
//! dimension (M, N) described by the other parameters. (ISUB,JSUB)
//! is the final position of the (I,J) entry after pivoting
//! according to IPVTNG and IWORK. SLATM3 is called by the
//! SLATMR routine in order to build random test matrices. No error
//! checking on parameters is done, because this routine is called in
//! a tight loop by SLATMR which has already checked the parameters.
//!
//! Use of SLATM3 differs from SLATM2 in the order in which the random
//! number generator is called to fill in random matrix entries.
//! With SLATM2, the generator is called to fill in the pivoted matrix
//! columnwise. With SLATM3, the generator is called to fill in the
//! matrix columnwise, after which it is pivoted. Thus, SLATM3 can
//! be used to construct random matrices which differ only in their
//! order of rows and/or columns. SLATM2 is used to construct band
//! matrices while avoiding calling the random number generator for
//! entries outside the band (and therefore generating random numbers
//! in different orders for different pivot orders).
//!
//! The matrix whose (ISUB,JSUB) entry is returned is constructed as
//! follows (this routine only computes one entry):
//!
//! If ISUB is outside (1..M) or JSUB is outside (1..N), return zero
//! (this is convenient for generating matrices in band format).
//!
//! Generate a matrix A with random entries of distribution IDIST.
//!
//! Set the diagonal to D.
//!
//! Grade the matrix, if desired, from the left (by DL) and/or
//! from the right (by DR or DL) as specified by IGRADE.
//!
//! Permute, if desired, the rows and/or columns as specified by
//! IPVTNG and IWORK.
//!
//! Band the matrix to have lower bandwidth KL and upper
//! bandwidth KU.
//!
//! Set random entries to zero as specified by SPARSE.
//!
//! # Arguments
//! - `m`: `[in]`
//!   Type: INTEGER
//!   Number of rows of matrix. Not modified.
//! - `n`: `[in]`
//!   Type: INTEGER
//!   Number of columns of matrix. Not modified.
//! - `i`: `[in]`
//!   Type: INTEGER
//!   Row of unpivoted entry to be returned. Not modified.
//! - `j`: `[in]`
//!   Type: INTEGER
//!   Column of unpivoted entry to be returned. Not modified.
//! - `isub`: `[in,out]`
//!   Type: INTEGER
//!   Row of pivoted entry to be returned. Changed on exit.
//! - `jsub`: `[in,out]`
//!   Type: INTEGER
//!   Column of pivoted entry to be returned. Changed on exit.
//! - `kl`: `[in]`
//!   Type: INTEGER
//!   Lower bandwidth. Not modified.
//! - `ku`: `[in]`
//!   Type: INTEGER
//!   Upper bandwidth. Not modified.
//! - `idist`: `[in]`
//!   Type: INTEGER
//!   On entry, IDIST specifies the type of distribution to be
//!   used to generate a random matrix .
//!   1 => UNIFORM( 0, 1 )
//!   2 => UNIFORM( -1, 1 )
//!   3 => NORMAL( 0, 1 )
//!   Not modified.
//! - `iseed`: `[in,out]`
//!   Type: INTEGER array of dimension ( 4 )
//!   Seed for random number generator.
//!   Changed on exit.
//! - `d`: `[in]`
//!   Type: REAL array of dimension ( MIN( I , J ) )
//!   Diagonal entries of matrix. Not modified.
//! - `igrade`: `[in]`
//!   Type: INTEGER
//!   Specifies grading of matrix as follows:
//!   0  => no grading
//!   1  => matrix premultiplied by diag( DL )
//!   2  => matrix postmultiplied by diag( DR )
//!   3  => matrix premultiplied by diag( DL ) and
//!   postmultiplied by diag( DR )
//!   4  => matrix premultiplied by diag( DL ) and
//!   postmultiplied by inv( diag( DL ) )
//!   5  => matrix premultiplied by diag( DL ) and
//!   postmultiplied by diag( DL )
//!   Not modified.
//! - `dl`: `[in]`
//!   Type: REAL array ( I or J, as appropriate )
//!   Left scale factors for grading matrix.  Not modified.
//! - `dr`: `[in]`
//!   Type: REAL array ( I or J, as appropriate )
//!   Right scale factors for grading matrix.  Not modified.
//! - `ipvtng`: `[in]`
//!   Type: INTEGER
//!   On entry specifies pivoting permutations as follows:
//!   0 => none.
//!   1 => row pivoting.
//!   2 => column pivoting.
//!   3 => full pivoting, i.e., on both sides.
//!   Not modified.
//! - `iwork`: `[in]`
//!   Type: INTEGER array ( I or J, as appropriate )
//!   This array specifies the permutation used. The
//!   row (or column) originally in position K is in
//!   position IWORK( K ) after pivoting.
//!   This differs from IWORK for SLATM2. Not modified.
//! - `sparse`: `[in]`
//!   Type: REAL between 0. and 1.
//!   On entry specifies the sparsity of the matrix
//!   if sparse matrix is to be generated.
//!   SPARSE should lie between 0 and 1.
//!   A uniform ( 0, 1 ) random number x is generated and
//!   compared to SPARSE; if x is larger the matrix entry
//!   is unchanged and if x is smaller the entry is set
//!   to zero. Thus on the average a fraction SPARSE of the
//!   entries will be set to zero.
//!   Not modified.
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
use crate::laran::{dlaran, slaran};
use crate::larnd::{clarnd, dlarnd, slarnd, zlarnd};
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

/// Real Single Precision implementation of `slatm3`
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
pub fn slatm3(
    m: i32,
    n: i32,
    i: i32,
    j: i32,
    isub_out: &mut i32,
    jsub_out: &mut i32,
    kl: i32,
    ku: i32,
    idist: i32,
    mut iseed: &mut Fa<i32>,
    d: &Fa<f32>,
    igrade: i32,
    dl: &Fa<f32>,
    dr: &Fa<f32>,
    ipvtng: i32,
    iwork: &Fa<i32>,
    sparse: f32,
) -> Result<f32> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut isub = *isub_out;
    let mut jsub = *jsub_out;
    let mut temp: f32 = zero;
    let mut slatm3: f32 = zero;
    if ((((i < 1) || (i > m)) || (j < 1)) || (j > n)) {
        isub = i;
        jsub = j;
        slatm3 = zero;
        {
            *isub_out = isub;
            *jsub_out = jsub;
            return Ok(slatm3);
        }
    }
    if (ipvtng == 0) {
        isub = i;
        jsub = j;
    } else if (ipvtng == 1) {
        isub = iwork[i];
        jsub = j;
    } else if (ipvtng == 2) {
        isub = i;
        jsub = iwork[j];
    } else if (ipvtng == 3) {
        isub = iwork[i];
        jsub = iwork[j];
    }
    if ((jsub > (isub + ku)) || (jsub < (isub - kl))) {
        slatm3 = zero;
        {
            *isub_out = isub;
            *jsub_out = jsub;
            return Ok(slatm3);
        }
    }
    if (sparse > zero) {
        if ({
            let r_ = slaran(iseed);
            r_
        } < sparse)
        {
            slatm3 = zero;
            {
                *isub_out = isub;
                *jsub_out = jsub;
                return Ok(slatm3);
            }
        }
    }
    if (i == j) {
        temp = d[i];
    } else {
        temp = {
            let r_ = slarnd(idist, iseed);
            r_
        };
    }
    if (igrade == 1) {
        temp = (temp * dl[i]);
    } else if (igrade == 2) {
        temp = (temp * dr[j]);
    } else if (igrade == 3) {
        temp = ((temp * dl[i]) * dr[j]);
    } else if ((igrade == 4) && (i != j)) {
        temp = ((temp * dl[i]) / dl[j]);
    } else if (igrade == 5) {
        temp = ((temp * dl[i]) * dl[j]);
    }
    slatm3 = temp;
    {
        *isub_out = isub;
        *jsub_out = jsub;
        return Ok(slatm3);
    }

    *isub_out = isub;
    *jsub_out = jsub;
    Ok(slatm3)
}

/// Real Double Precision implementation of `dlatm3`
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
pub fn dlatm3(
    m: i32,
    n: i32,
    i: i32,
    j: i32,
    isub_out: &mut i32,
    jsub_out: &mut i32,
    kl: i32,
    ku: i32,
    idist: i32,
    mut iseed: &mut Fa<i32>,
    d: &Fa<f64>,
    igrade: i32,
    dl: &Fa<f64>,
    dr: &Fa<f64>,
    ipvtng: i32,
    iwork: &Fa<i32>,
    sparse: f64,
) -> Result<f64> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut isub = *isub_out;
    let mut jsub = *jsub_out;
    let mut temp: f64 = zero;
    let mut dlatm3: f64 = zero;
    if ((((i < 1) || (i > m)) || (j < 1)) || (j > n)) {
        isub = i;
        jsub = j;
        dlatm3 = zero;
        {
            *isub_out = isub;
            *jsub_out = jsub;
            return Ok(dlatm3);
        }
    }
    if (ipvtng == 0) {
        isub = i;
        jsub = j;
    } else if (ipvtng == 1) {
        isub = iwork[i];
        jsub = j;
    } else if (ipvtng == 2) {
        isub = i;
        jsub = iwork[j];
    } else if (ipvtng == 3) {
        isub = iwork[i];
        jsub = iwork[j];
    }
    if ((jsub > (isub + ku)) || (jsub < (isub - kl))) {
        dlatm3 = zero;
        {
            *isub_out = isub;
            *jsub_out = jsub;
            return Ok(dlatm3);
        }
    }
    if (sparse > zero) {
        if ({
            let r_ = dlaran(iseed);
            r_
        } < sparse)
        {
            dlatm3 = zero;
            {
                *isub_out = isub;
                *jsub_out = jsub;
                return Ok(dlatm3);
            }
        }
    }
    if (i == j) {
        temp = d[i];
    } else {
        temp = {
            let r_ = dlarnd(idist, iseed);
            r_
        };
    }
    if (igrade == 1) {
        temp = (temp * dl[i]);
    } else if (igrade == 2) {
        temp = (temp * dr[j]);
    } else if (igrade == 3) {
        temp = ((temp * dl[i]) * dr[j]);
    } else if ((igrade == 4) && (i != j)) {
        temp = ((temp * dl[i]) / dl[j]);
    } else if (igrade == 5) {
        temp = ((temp * dl[i]) * dl[j]);
    }
    dlatm3 = temp;
    {
        *isub_out = isub;
        *jsub_out = jsub;
        return Ok(dlatm3);
    }

    *isub_out = isub;
    *jsub_out = jsub;
    Ok(dlatm3)
}

/// Complex Single Precision implementation of `clatm3`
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
pub fn clatm3(
    m: i32,
    n: i32,
    i: i32,
    j: i32,
    isub_out: &mut i32,
    jsub_out: &mut i32,
    kl: i32,
    ku: i32,
    idist: i32,
    mut iseed: &mut Fa<i32>,
    d: &Fa<Complex<f32>>,
    igrade: i32,
    dl: &Fa<Complex<f32>>,
    dr: &Fa<Complex<f32>>,
    ipvtng: i32,
    iwork: &Fa<i32>,
    sparse: f32,
) -> Result<Complex<f32>> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut isub = *isub_out;
    let mut jsub = *jsub_out;
    let mut ctemp: Complex<f32> = czero;
    let mut clatm3: Complex<f32> = czero;
    if ((((i < 1) || (i > m)) || (j < 1)) || (j > n)) {
        isub = i;
        jsub = j;
        clatm3 = czero;
        {
            *isub_out = isub;
            *jsub_out = jsub;
            return Ok(clatm3);
        }
    }
    if (ipvtng == 0) {
        isub = i;
        jsub = j;
    } else if (ipvtng == 1) {
        isub = iwork[i];
        jsub = j;
    } else if (ipvtng == 2) {
        isub = i;
        jsub = iwork[j];
    } else if (ipvtng == 3) {
        isub = iwork[i];
        jsub = iwork[j];
    }
    if ((jsub > (isub + ku)) || (jsub < (isub - kl))) {
        clatm3 = czero;
        {
            *isub_out = isub;
            *jsub_out = jsub;
            return Ok(clatm3);
        }
    }
    if (sparse > zero) {
        if ({
            let r_ = slaran(iseed);
            r_
        } < sparse)
        {
            clatm3 = czero;
            {
                *isub_out = isub;
                *jsub_out = jsub;
                return Ok(clatm3);
            }
        }
    }
    if (i == j) {
        ctemp = d[i];
    } else {
        ctemp = {
            let r_ = clarnd(idist, iseed);
            r_
        };
    }
    if (igrade == 1) {
        ctemp = (ctemp * dl[i]);
    } else if (igrade == 2) {
        ctemp = (ctemp * dr[j]);
    } else if (igrade == 3) {
        ctemp = ((ctemp * dl[i]) * dr[j]);
    } else if ((igrade == 4) && (i != j)) {
        ctemp = (ctemp * dl[i]).fortran_div(dl[j]);
    } else if (igrade == 5) {
        ctemp = ((ctemp * dl[i]) * (dl[j]).conjugate());
    } else if (igrade == 6) {
        ctemp = ((ctemp * dl[i]) * dl[j]);
    }
    clatm3 = ctemp;
    {
        *isub_out = isub;
        *jsub_out = jsub;
        return Ok(clatm3);
    }

    *isub_out = isub;
    *jsub_out = jsub;
    Ok(clatm3)
}

/// Complex Double Precision implementation of `zlatm3`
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
pub fn zlatm3(
    m: i32,
    n: i32,
    i: i32,
    j: i32,
    isub_out: &mut i32,
    jsub_out: &mut i32,
    kl: i32,
    ku: i32,
    idist: i32,
    mut iseed: &mut Fa<i32>,
    d: &Fa<Complex<f64>>,
    igrade: i32,
    dl: &Fa<Complex<f64>>,
    dr: &Fa<Complex<f64>>,
    ipvtng: i32,
    iwork: &Fa<i32>,
    sparse: f64,
) -> Result<Complex<f64>> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut isub = *isub_out;
    let mut jsub = *jsub_out;
    let mut ctemp: Complex<f64> = czero;
    let mut zlatm3: Complex<f64> = czero;
    if ((((i < 1) || (i > m)) || (j < 1)) || (j > n)) {
        isub = i;
        jsub = j;
        zlatm3 = czero;
        {
            *isub_out = isub;
            *jsub_out = jsub;
            return Ok(zlatm3);
        }
    }
    if (ipvtng == 0) {
        isub = i;
        jsub = j;
    } else if (ipvtng == 1) {
        isub = iwork[i];
        jsub = j;
    } else if (ipvtng == 2) {
        isub = i;
        jsub = iwork[j];
    } else if (ipvtng == 3) {
        isub = iwork[i];
        jsub = iwork[j];
    }
    if ((jsub > (isub + ku)) || (jsub < (isub - kl))) {
        zlatm3 = czero;
        {
            *isub_out = isub;
            *jsub_out = jsub;
            return Ok(zlatm3);
        }
    }
    if (sparse > zero) {
        if ({
            let r_ = dlaran(iseed);
            r_
        } < sparse)
        {
            zlatm3 = czero;
            {
                *isub_out = isub;
                *jsub_out = jsub;
                return Ok(zlatm3);
            }
        }
    }
    if (i == j) {
        ctemp = d[i];
    } else {
        ctemp = {
            let r_ = zlarnd(idist, iseed);
            r_
        };
    }
    if (igrade == 1) {
        ctemp = (ctemp * dl[i]);
    } else if (igrade == 2) {
        ctemp = (ctemp * dr[j]);
    } else if (igrade == 3) {
        ctemp = ((ctemp * dl[i]) * dr[j]);
    } else if ((igrade == 4) && (i != j)) {
        ctemp = (ctemp * dl[i]).fortran_div(dl[j]);
    } else if (igrade == 5) {
        ctemp = ((ctemp * dl[i]) * (dl[j]).conjugate());
    } else if (igrade == 6) {
        ctemp = ((ctemp * dl[i]) * dl[j]);
    }
    zlatm3 = ctemp;
    {
        *isub_out = isub;
        *jsub_out = jsub;
        return Ok(zlatm3);
    }

    *isub_out = isub;
    *jsub_out = jsub;
    Ok(zlatm3)
}
