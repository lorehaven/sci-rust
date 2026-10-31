//! Generates a nonsymmetric (non-Hermitian) matrix with given eigenvalues.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//!
//! SLATME generates random non-symmetric square matrices with
//! specified eigenvalues for testing LAPACK programs.
//!
//! SLATME operates by applying the following sequence of
//! operations:
//!
//! 1. Set the diagonal to D, where D may be input or
//! computed according to MODE, COND, DMAX, and RSIGN
//! as described below.
//!
//! 2. If complex conjugate pairs are desired (MODE=0 and EI(1)='R',
//! or MODE=5), certain pairs of adjacent elements of D are
//! interpreted as the real and complex parts of a complex
//! conjugate pair; A thus becomes block diagonal, with 1x1
//! and 2x2 blocks.
//!
//! 3. If UPPER='T', the upper triangle of A is set to random values
//! out of distribution DIST.
//!
//! 4. If SIM='T', A is multiplied on the left by a random matrix
//! X, whose singular values are specified by DS, MODES, and
//! CONDS, and on the right by X inverse.
//!
//! 5. If KL < N-1, the lower bandwidth is reduced to KL using
//! Householder transformations.  If KU < N-1, the upper
//! bandwidth is reduced to KU.
//!
//! 6. If ANORM is not negative, the matrix is scaled to have
//! maximum-element-norm ANORM.
//!
//! (Note: since the matrix cannot be reduced beyond Hessenberg form,
//! no packing options are available.)
//!
//! # Arguments
//! - `n`: `[in]`
//!   Type: INTEGER
//!   The number of columns (or rows) of A. Not modified.
//! - `dist`: `[in]`
//!   Type: CHARACTER*1
//!   On entry, DIST specifies the type of distribution to be used
//!   to generate the random eigen-/singular values, and for the
//!   upper triangle (see UPPER).
//!   'U' => UNIFORM( 0, 1 )  ( 'U' for uniform )
//!   'S' => UNIFORM( -1, 1 ) ( 'S' for symmetric )
//!   'N' => NORMAL( 0, 1 )   ( 'N' for normal )
//!   Not modified.
//! - `iseed`: `[in,out]`
//!   Type: INTEGER array, dimension ( 4 )
//!   On entry ISEED specifies the seed of the random number
//!   generator. They should lie between 0 and 4095 inclusive,
//!   and ISEED(4) should be odd. The random number generator
//!   uses a linear congruential sequence limited to small
//!   integers, and so should produce machine independent
//!   random numbers. The values of ISEED are changed on
//!   exit, and can be used in the next call to SLATME
//!   to continue the same random number sequence.
//!   Changed on exit.
//! - `d`: `[in,out]`
//!   Type: REAL array, dimension ( N )
//!   This array is used to specify the eigenvalues of A.  If
//!   MODE=0, then D is assumed to contain the eigenvalues (but
//!   see the description of EI), otherwise they will be
//!   computed according to MODE, COND, DMAX, and RSIGN and
//!   placed in D.
//!   Modified if MODE is nonzero.
//! - `mode`: `[in]`
//!   Type: INTEGER
//!   On entry this describes how the eigenvalues are to
//!   be specified:
//!   MODE = 0 means use D (with EI) as input
//!   MODE = 1 sets D(1)=1 and D(2:N)=1.0/COND
//!   MODE = 2 sets D(1:N-1)=1 and D(N)=1.0/COND
//!   MODE = 3 sets D(I)=COND**(-(I-1)/(N-1))
//!   MODE = 4 sets D(i)=1 - (i-1)/(N-1)*(1 - 1/COND)
//!   MODE = 5 sets D to random numbers in the range
//!   ( 1/COND , 1 ) such that their logarithms
//!   are uniformly distributed.  Each odd-even pair
//!   of elements will be either used as two real
//!   eigenvalues or as the real and imaginary part
//!   of a complex conjugate pair of eigenvalues;
//!   the choice of which is done is random, with
//!   50-50 probability, for each pair.
//!   MODE = 6 set D to random numbers from same distribution
//!   as the rest of the matrix.
//!   MODE < 0 has the same meaning as ABS(MODE), except that
//!   the order of the elements of D is reversed.
//!   Thus if MODE is between 1 and 4, D has entries ranging
//!   from 1 to 1/COND, if between -1 and -4, D has entries
//!   ranging from 1/COND to 1,
//!   Not modified.
//! - `cond`: `[in]`
//!   Type: REAL
//!   On entry, this is used as described under MODE above.
//!   If used, it must be >= 1. Not modified.
//! - `dmax`: `[in]`
//!   Type: REAL
//!   If MODE is neither -6, 0 nor 6, the contents of D, as
//!   computed according to MODE and COND, will be scaled by
//!   DMAX / max(abs(D(i))).  Note that DMAX need not be
//!   positive: if DMAX is negative (or zero), D will be
//!   scaled by a negative number (or zero).
//!   Not modified.
//! - `ei`: `[in]`
//!   Type: CHARACTER*1 array, dimension ( N )
//!   If MODE is 0, and EI(1) is not ' ' (space character),
//!   this array specifies which elements of D (on input) are
//!   real eigenvalues and which are the real and imaginary parts
//!   of a complex conjugate pair of eigenvalues.  The elements
//!   of EI may then only have the values 'R' and 'I'.  If
//!   EI(j)='R' and EI(j+1)='I', then the j-th eigenvalue is
//!   CMPLX( D(j) , D(j+1) ), and the (j+1)-th is the complex
//!   conjugate thereof.  If EI(j)=EI(j+1)='R', then the j-th
//!   eigenvalue is D(j) (i.e., real).  EI(1) may not be 'I',
//!   nor may two adjacent elements of EI both have the value 'I'.
//!   If MODE is not 0, then EI is ignored.  If MODE is 0 and
//!   EI(1)=' ', then the eigenvalues will all be real.
//!   Not modified.
//! - `rsign`: `[in]`
//!   Type: CHARACTER*1
//!   If MODE is not 0, 6, or -6, and RSIGN='T', then the
//!   elements of D, as computed according to MODE and COND, will
//!   be multiplied by a random sign (+1 or -1).  If RSIGN='F',
//!   they will not be.  RSIGN may only have the values 'T' or
//!   'F'.
//!   Not modified.
//! - `upper`: `[in]`
//!   Type: CHARACTER*1
//!   If UPPER='T', then the elements of A above the diagonal
//!   (and above the 2x2 diagonal blocks, if A has complex
//!   eigenvalues) will be set to random numbers out of DIST.
//!   If UPPER='F', they will not.  UPPER may only have the
//!   values 'T' or 'F'.
//!   Not modified.
//! - `sim`: `[in]`
//!   Type: CHARACTER*1
//!   If SIM='T', then A will be operated on by a "similarity
//!   transform", i.e., multiplied on the left by a matrix X and
//!   on the right by X inverse.  X = U S V, where U and V are
//!   random unitary matrices and S is a (diagonal) matrix of
//!   singular values specified by DS, MODES, and CONDS.  If
//!   SIM='F', then A will not be transformed.
//!   Not modified.
//! - `ds`: `[in,out]`
//!   Type: REAL array, dimension ( N )
//!   This array is used to specify the singular values of X,
//!   in the same way that D specifies the eigenvalues of A.
//!   If MODE=0, the DS contains the singular values, which
//!   may not be zero.
//!   Modified if MODE is nonzero.
//! - `modes`: `[in]`
//!   Type: INTEGER
//! - `conds`: `[in]`
//!   Type: REAL
//!   Same as MODE and COND, but for specifying the diagonal
//!   of S.  MODES=-6 and +6 are not allowed (since they would
//!   result in randomly ill-conditioned eigenvalues.)
//! - `kl`: `[in]`
//!   Type: INTEGER
//!   This specifies the lower bandwidth of the  matrix.  KL=1
//!   specifies upper Hessenberg form.  If KL is at least N-1,
//!   then A will have full lower bandwidth.  KL must be at
//!   least 1.
//!   Not modified.
//! - `ku`: `[in]`
//!   Type: INTEGER
//!   This specifies the upper bandwidth of the  matrix.  KU=1
//!   specifies lower Hessenberg form.  If KU is at least N-1,
//!   then A will have full upper bandwidth; if KU and KL
//!   are both at least N-1, then A will be dense.  Only one of
//!   KU and KL may be less than N-1.  KU must be at least 1.
//!   Not modified.
//! - `anorm`: `[in]`
//!   Type: REAL
//!   If ANORM is not negative, then A will be scaled by a non-
//!   negative real number to make the maximum-element-norm of A
//!   to be ANORM.
//!   Not modified.
//! - `a`: `[out]`
//!   Type: REAL array, dimension ( LDA, N )
//!   On exit A is the desired test matrix.
//!   Modified.
//! - `lda`: `[in]`
//!   Type: INTEGER
//!   LDA specifies the first dimension of A as declared in the
//!   calling program.  LDA must be at least N.
//!   Not modified.
//! - `work`: `[out]`
//!   Type: REAL array, dimension ( 3*N )
//!   Workspace.
//!   Modified.
//!
//! # Errors
//! An illegal argument is reported as `Err(LapackError::invalid_argument(i, ..))`, where `i` is the
//! position the reference reports through `INFO = -i` (and `XERBLA`).
//!
//! # Returns
//! `Ok(info)`: `0` on success, otherwise the positive `INFO` the reference reports for a failure of one of the generators it calls.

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

use crate::blas::copy::{ccopy, dcopy, scopy, zcopy};
use crate::blas::gemv::{cgemv, dgemv, sgemv, zgemv};
use crate::blas::ger::{cgerc, dger, sger, zgerc};
use crate::blas::lsame::lsame;
use crate::blas::scal::{cscal, csscal, dscal, sscal, zdscal, zscal};
use crate::error::{LapackError, Result};
use crate::helpers::win::{mput_, mwin, orm_query, sput_, swin, vput_, vwin};
use crate::ilaenv::ilaenv;
use crate::lacgv::{clacgv, zlacgv};
use crate::lamch::MachineParam;
use crate::lange::{clange, dlange, slange, zlange};
use crate::laran::{dlaran, slaran};
use crate::larfg::{clarfg, dlarfg, slarfg, zlarfg};
use crate::large::{clarge, dlarge, slarge, zlarge};
use crate::larnd::{clarnd, zlarnd};
use crate::larnv::{clarnv, dlarnv, slarnv, zlarnv};
use crate::laset::{claset, dlaset, slaset, zlaset};
use crate::latm1::{clatm1, dlatm1, slatm1, zlatm1};
use crate::options::*;

use crate::helpers::seed::larnv_seed;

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

/// Real Single Precision implementation of `slatme`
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
pub fn slatme(
    n: i32,
    dist: char,
    mut iseed: &mut Fa<i32>,
    mut d: &mut Fa<f32>,
    mode: i32,
    cond: f32,
    dmax: f32,
    ei: &[char],
    rsign: char,
    upper: char,
    sim: char,
    mut ds: &mut Fa<f32>,
    modes: i32,
    conds: f32,
    kl: i32,
    ku: i32,
    anorm: f32,
    mut a: &mut Fa<f32>,
    lda: i32,
    mut work: &mut Fa<f32>,
) -> Result<i32> {
    let ei_codes: Vec<i32> = ei.iter().map(|&c| c as i32).collect();
    let ei = &FortranArray::new(&ei_codes, &[ei_codes.len()]);
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut badei: bool = false;
    let mut bads: bool = false;
    let mut useei: bool = false;
    let mut i: i32 = 0;
    let mut ic: i32 = 0;
    let mut icols: i32 = 0;
    let mut idist: i32 = 0;
    let mut iinfo: i32 = 0;
    let mut ir: i32 = 0;
    let mut irows: i32 = 0;
    let mut irsign: i32 = 0;
    let mut isim: i32 = 0;
    let mut iupper: i32 = 0;
    let mut j: i32 = 0;
    let mut jc: i32 = 0;
    let mut jcr: i32 = 0;
    let mut jr: i32 = 0;
    let mut alpha: f32 = zero;
    let mut tau: f32 = zero;
    let mut temp: f32 = zero;
    let mut xnorms: f32 = zero;
    let mut tempa_s: Fa<f32> = FortranArray::new(&vec![zero; (1) as usize], &[(1) as usize]);
    let tempa = &mut tempa_s;
    info = 0;
    if (n == 0) {
        {
            return Ok(info);
        }
    }
    if lsame(dist, 'U') {
        idist = 1;
    } else if lsame(dist, 'S') {
        idist = 2;
    } else if lsame(dist, 'N') {
        idist = 3;
    } else {
        idist = -(1);
    }
    useei = true;
    badei = false;
    if ((ei[1_i32] == 32) || (mode != 0)) {
        useei = false;
    } else {
        if ((ei[1_i32] == 82) || (ei[1_i32] == 114)) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    if ((ei[j] == 73) || (ei[j] == 105)) {
                        if ((ei[(j - 1)] == 73) || (ei[(j - 1)] == 105)) {
                            badei = true;
                        }
                    } else {
                        if !((ei[j] == 82) || (ei[j] == 114)) {
                            badei = true;
                        }
                    }

                    j += st_;
                }
            }
        } else {
            badei = true;
        }
    }
    if lsame(rsign, 'T') {
        irsign = 1;
    } else if lsame(rsign, 'F') {
        irsign = 0;
    } else {
        irsign = -(1);
    }
    if lsame(upper, 'T') {
        iupper = 1;
    } else if lsame(upper, 'F') {
        iupper = 0;
    } else {
        iupper = -(1);
    }
    if lsame(sim, 'T') {
        isim = 1;
    } else if lsame(sim, 'F') {
        isim = 0;
    } else {
        isim = -(1);
    }
    bads = false;
    if ((modes == 0) && (isim == 1)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if (ds[j] == zero) {
                    bads = true;
                }

                j += st_;
            }
        }
    }
    if (n < 0) {
        info = -(1);
    } else if (idist == -(1)) {
        info = -(2);
    } else if (i32::abs(mode) > 6) {
        info = -(5);
    } else if (((mode != 0) && (i32::abs(mode) != 6)) && (cond < one)) {
        info = -(6);
    } else if badei {
        info = -(8);
    } else if (irsign == -(1)) {
        info = -(9);
    } else if (iupper == -(1)) {
        info = -(10);
    } else if (isim == -(1)) {
        info = -(11);
    } else if bads {
        info = -(12);
    } else if ((isim == 1) && (i32::abs(modes) > 5)) {
        info = -(13);
    } else if (((isim == 1) && (modes != 0)) && (conds < one)) {
        info = -(14);
    } else if (kl < 1) {
        info = -(15);
    } else if ((ku < 1) || ((ku < (n - 1)) && (kl < (n - 1)))) {
        info = -(16);
    } else if (lda < imax(1, n)) {
        info = -(19);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(info);
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, 4, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            iseed[i] = (i32::abs(iseed[i]) % 4096);

            i += st_;
        }
    }
    if ((iseed[4_i32] % 2) != 1) {
        iseed[4_i32] = (iseed[4_i32] + 1);
    }
    {
        slatm1(mode, cond, irsign, idist, iseed, d, n)?;
        iinfo = 0;
    }
    if (iinfo != 0) {
        info = 1;
        {
            return Ok(info);
        }
    }
    if ((mode != 0) && (i32::abs(mode) != 6)) {
        temp = (d[1_i32]).abs();
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                temp = fmax(temp, (d[i]).abs());

                i += st_;
            }
        }
        if (temp > zero) {
            alpha = (dmax / temp);
        } else if (dmax != zero) {
            info = 2;
            {
                return Ok(info);
            }
        } else {
            alpha = zero;
        }
        {
            sscal(n, alpha, d, 1);
        }
    }
    {
        slaset(None, n, n, zero, zero, a, lda);
    }
    {
        let w2_n = (1 + (((n) - 1) * i32::abs((lda + 1)))).max(1);
        let mut w2_ = swin(a, 0, n, (lda + 1));
        let w2_o = w2_.clone();
        scopy(n, d, 1, &mut w2_, i32::signum((lda + 1)));
        sput_(a, 0, n, (lda + 1), &w2_, &w2_o);
    }
    if (mode == 0) {
        if useei {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    if ((ei[j] == 73) || (ei[j] == 105)) {
                        a[((j - 1), j)] = a[(j, j)];
                        a[(j, (j - 1))] = -(a[(j, j)]);
                        a[(j, j)] = a[((j - 1), (j - 1))];
                    }

                    j += st_;
                }
            }
        }
    } else if (i32::abs(mode) == 5) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 2);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if ({
                    let r_ = slaran(iseed);
                    r_
                } > lit(0.5))
                {
                    a[((j - 1), j)] = a[(j, j)];
                    a[(j, (j - 1))] = -(a[(j, j)]);
                    a[(j, j)] = a[((j - 1), (j - 1))];
                }

                j += st_;
            }
        }
    }
    if (iupper != 0) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
            jc = lo_;
            while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                if (a[((jc - 1), jc)] != zero) {
                    jr = (jc - 2);
                } else {
                    jr = (jc - 1);
                }
                {
                    let w2_n = (jr).max(1);
                    let mut w2_ = vwin(a, (1 - 1 + (jc - 1) * (a.get_shape()[0] as i32)), w2_n);
                    let w2_o = w2_.clone();
                    larnv_seed(slarnv, idist, iseed, jr, &mut w2_);
                    vput_(
                        a,
                        (1 - 1 + (jc - 1) * (a.get_shape()[0] as i32)),
                        w2_n,
                        &w2_,
                        &w2_o,
                    );
                }

                jc += st_;
            }
        }
    }
    if (isim != 0) {
        {
            slatm1(modes, conds, 0, 0, iseed, ds, n)?;
            iinfo = 0;
        }
        if (iinfo != 0) {
            info = 3;
            {
                return Ok(info);
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
            let w2_o = w2_.clone();
            slarge(n, a, lda, iseed, &mut w2_)?;
            iinfo = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
        }
        if (iinfo != 0) {
            info = 4;
            {
                return Ok(info);
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let w2_n = (1 + (((n) - 1) * i32::abs((lda)))).max(1);
                    let mut w2_ = swin(a, (j - 1 + (1 - 1) * (a.get_shape()[0] as i32)), n, lda);
                    let w2_o = w2_.clone();
                    sscal(n, ds[j], &mut w2_, i32::signum(lda));
                    sput_(
                        a,
                        (j - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        n,
                        lda,
                        &w2_,
                        &w2_o,
                    );
                }
                if (ds[j] != zero) {
                    {
                        let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            a,
                            (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        sscal(n, (one / ds[j]), &mut w2_, 1);
                        vput_(
                            a,
                            (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else {
                    info = 5;
                    {
                        return Ok(info);
                    }
                }

                j += st_;
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
            let w2_o = w2_.clone();
            slarge(n, a, lda, iseed, &mut w2_)?;
            iinfo = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
        }
        if (iinfo != 0) {
            info = 4;
            {
                return Ok(info);
            }
        }
    }
    if (kl < (n - 1)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((kl + 1), (n - 1), 1);
            jcr = lo_;
            while (st_ > 0 && jcr <= hi_) || (st_ < 0 && jcr >= hi_) {
                ic = (jcr - kl);
                irows = ((n + 1) - jcr);
                icols = ((n + kl) - jcr);
                {
                    let w2_ = vwin(
                        a,
                        (jcr - 1 + (ic - 1) * (a.get_shape()[0] as i32)),
                        i32::min(
                            a.len() as i32 - (jcr - 1 + (ic - 1) * (a.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((irows) - 1) * i32::abs((1))),
                        ),
                    );
                    scopy(irows, &w2_, 1, work, 1);
                }
                xnorms = work[1_i32];
                {
                    let w2_n = (1 + (((irows) - 2) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        work,
                        (2 - 1),
                        i32::min(w2_n, i32::max(1, 1 + ((irows) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    slarfg(irows, &mut xnorms, &mut w2_, 1, &mut tau);
                    vput_(
                        work,
                        (2 - 1),
                        i32::min(w2_n, i32::max(1, 1 + ((irows) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }
                work[1_i32] = one;
                {
                    let w2_ld = (lda).max(1);
                    let w2_ = mwin(
                        a,
                        (jcr - 1 + ((ic + 1) - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(
                            ((a.len() as i32
                                - (jcr - 1 + ((ic + 1) - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (icols)),
                        ),
                    );
                    let w4_n = (1 + ((imax((irows), (icols)) - 1) * i32::abs((1)))).max(1);
                    let mut w4_ = vwin(
                        work,
                        ((irows + 1) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((icols) - 1) * i32::abs((1)))),
                    );
                    let w4_o = w4_.clone();
                    sgemv(
                        Trans::Transpose,
                        irows,
                        icols,
                        one,
                        &w2_,
                        lda,
                        work,
                        1,
                        zero,
                        &mut w4_,
                        1,
                    )?;
                    vput_(
                        work,
                        ((irows + 1) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((icols) - 1) * i32::abs((1)))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ = vwin(
                        work,
                        ((irows + 1) - 1),
                        i32::min(
                            work.len() as i32 - ((irows + 1) - 1),
                            i32::max(1, 1 + ((icols) - 1) * i32::abs((1))),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (lda).max(1),
                        (((a.len() as i32
                            - (jcr - 1 + ((ic + 1) - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w4_ = mwin(
                        a,
                        (jcr - 1 + ((ic + 1) - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (icols))),
                    );
                    let w4_o = w4_.clone();
                    sger(irows, icols, -(tau), work, 1, &w2_, 1, &mut w4_, lda)?;
                    mput_(
                        a,
                        (jcr - 1 + ((ic + 1) - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (icols))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ld = (lda).max(1);
                    let w2_ = mwin(
                        a,
                        (1 - 1 + (jcr - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(
                            ((a.len() as i32 - (1 - 1 + (jcr - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (irows)),
                        ),
                    );
                    let w4_n = (1 + ((imax((n), (irows)) - 1) * i32::abs((1)))).max(1);
                    let mut w4_ = vwin(
                        work,
                        ((irows + 1) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                    );
                    let w4_o = w4_.clone();
                    sgemv(
                        Trans::NoTranspose,
                        n,
                        irows,
                        one,
                        &w2_,
                        lda,
                        work,
                        1,
                        zero,
                        &mut w4_,
                        1,
                    )?;
                    vput_(
                        work,
                        ((irows + 1) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ = vwin(
                        work,
                        ((irows + 1) - 1),
                        i32::min(
                            work.len() as i32 - ((irows + 1) - 1),
                            i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (lda).max(1),
                        (((a.len() as i32 - (1 - 1 + (jcr - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w4_ = mwin(
                        a,
                        (1 - 1 + (jcr - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (irows))),
                    );
                    let w4_o = w4_.clone();
                    sger(n, irows, -(tau), &w2_, 1, work, 1, &mut w4_, lda)?;
                    mput_(
                        a,
                        (1 - 1 + (jcr - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (irows))),
                        &w4_,
                        &w4_o,
                    );
                }
                a[(jcr, ic)] = xnorms;
                {
                    let (w2_ld, w2_c) = (
                        (lda).max(1),
                        (((a.len() as i32
                            - ((jcr + 1) - 1 + (ic - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w2_ = mwin(
                        a,
                        ((jcr + 1) - 1 + (ic - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (1))),
                    );
                    let w2_o = w2_.clone();
                    slaset(None, (irows - 1), 1, zero, zero, &mut w2_, lda);
                    mput_(
                        a,
                        ((jcr + 1) - 1 + (ic - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (1))),
                        &w2_,
                        &w2_o,
                    );
                }

                jcr += st_;
            }
        }
    } else if (ku < (n - 1)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((ku + 1), (n - 1), 1);
            jcr = lo_;
            while (st_ > 0 && jcr <= hi_) || (st_ < 0 && jcr >= hi_) {
                ir = (jcr - ku);
                irows = ((n + ku) - jcr);
                icols = ((n + 1) - jcr);
                {
                    let w2_ = swin(
                        a,
                        (ir - 1 + (jcr - 1) * (a.get_shape()[0] as i32)),
                        icols,
                        lda,
                    );
                    scopy(icols, &w2_, i32::signum(lda), work, 1);
                }
                xnorms = work[1_i32];
                {
                    let w2_n = (1 + (((icols) - 2) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        work,
                        (2 - 1),
                        i32::min(w2_n, i32::max(1, 1 + ((icols) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    slarfg(icols, &mut xnorms, &mut w2_, 1, &mut tau);
                    vput_(
                        work,
                        (2 - 1),
                        i32::min(w2_n, i32::max(1, 1 + ((icols) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }
                work[1_i32] = one;
                {
                    let w2_ld = (lda).max(1);
                    let w2_ = mwin(
                        a,
                        ((ir + 1) - 1 + (jcr - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(
                            ((a.len() as i32
                                - ((ir + 1) - 1 + (jcr - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (icols)),
                        ),
                    );
                    let w4_n = (1 + ((imax((irows), (icols)) - 1) * i32::abs((1)))).max(1);
                    let mut w4_ = vwin(
                        work,
                        ((icols + 1) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((irows) - 1) * i32::abs((1)))),
                    );
                    let w4_o = w4_.clone();
                    sgemv(
                        Trans::NoTranspose,
                        irows,
                        icols,
                        one,
                        &w2_,
                        lda,
                        work,
                        1,
                        zero,
                        &mut w4_,
                        1,
                    )?;
                    vput_(
                        work,
                        ((icols + 1) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((irows) - 1) * i32::abs((1)))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ = vwin(
                        work,
                        ((icols + 1) - 1),
                        i32::min(
                            work.len() as i32 - ((icols + 1) - 1),
                            i32::max(1, 1 + ((irows) - 1) * i32::abs((1))),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (lda).max(1),
                        (((a.len() as i32
                            - ((ir + 1) - 1 + (jcr - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w4_ = mwin(
                        a,
                        ((ir + 1) - 1 + (jcr - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (icols))),
                    );
                    let w4_o = w4_.clone();
                    sger(irows, icols, -(tau), &w2_, 1, work, 1, &mut w4_, lda)?;
                    mput_(
                        a,
                        ((ir + 1) - 1 + (jcr - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (icols))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ld = (lda).max(1);
                    let w2_ = mwin(
                        a,
                        (jcr - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(
                            ((a.len() as i32 - (jcr - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (n)),
                        ),
                    );
                    let w4_n = (1 + ((imax((icols), (n)) - 1) * i32::abs((1)))).max(1);
                    let mut w4_ = vwin(
                        work,
                        ((icols + 1) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                    );
                    let w4_o = w4_.clone();
                    sgemv(
                        Trans::ConjugateTranspose,
                        icols,
                        n,
                        one,
                        &w2_,
                        lda,
                        work,
                        1,
                        zero,
                        &mut w4_,
                        1,
                    )?;
                    vput_(
                        work,
                        ((icols + 1) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ = vwin(
                        work,
                        ((icols + 1) - 1),
                        i32::min(
                            work.len() as i32 - ((icols + 1) - 1),
                            i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (lda).max(1),
                        (((a.len() as i32 - (jcr - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w4_ = mwin(
                        a,
                        (jcr - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (n))),
                    );
                    let w4_o = w4_.clone();
                    sger(icols, n, -(tau), work, 1, &w2_, 1, &mut w4_, lda)?;
                    mput_(
                        a,
                        (jcr - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (n))),
                        &w4_,
                        &w4_o,
                    );
                }
                a[(ir, jcr)] = xnorms;
                {
                    let (w2_ld, w2_c) = (
                        (lda).max(1),
                        (((a.len() as i32
                            - (ir - 1 + ((jcr + 1) - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w2_ = mwin(
                        a,
                        (ir - 1 + ((jcr + 1) - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (icols - 1))),
                    );
                    let w2_o = w2_.clone();
                    slaset(None, 1, (icols - 1), zero, zero, &mut w2_, lda);
                    mput_(
                        a,
                        (ir - 1 + ((jcr + 1) - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (icols - 1))),
                        &w2_,
                        &w2_o,
                    );
                }

                jcr += st_;
            }
        }
    }
    if (anorm >= zero) {
        temp = {
            let w2_n = (tempa.len() as i32 - 0).max(1);
            let mut w2_ = vwin(tempa, 0, i32::min(w2_n, i32::max(1, i32::max((n), (n)))));
            let w2_o = w2_.clone();
            let r_ = slange(Norm::Max, n, n, a, lda, &mut w2_);
            vput_(
                tempa,
                0,
                i32::min(w2_n, i32::max(1, i32::max((n), (n)))),
                &w2_,
                &w2_o,
            );
            r_
        };
        if (temp > zero) {
            alpha = (anorm / temp);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            a,
                            (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        sscal(n, alpha, &mut w2_, 1);
                        vput_(
                            a,
                            (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                    }

                    j += st_;
                }
            }
        }
    }
    {
        return Ok(info);
    }

    Ok(info)
}

/// Real Double Precision implementation of `dlatme`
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
pub fn dlatme(
    n: i32,
    dist: char,
    mut iseed: &mut Fa<i32>,
    mut d: &mut Fa<f64>,
    mode: i32,
    cond: f64,
    dmax: f64,
    ei: &[char],
    rsign: char,
    upper: char,
    sim: char,
    mut ds: &mut Fa<f64>,
    modes: i32,
    conds: f64,
    kl: i32,
    ku: i32,
    anorm: f64,
    mut a: &mut Fa<f64>,
    lda: i32,
    mut work: &mut Fa<f64>,
) -> Result<i32> {
    let ei_codes: Vec<i32> = ei.iter().map(|&c| c as i32).collect();
    let ei = &FortranArray::new(&ei_codes, &[ei_codes.len()]);
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut badei: bool = false;
    let mut bads: bool = false;
    let mut useei: bool = false;
    let mut i: i32 = 0;
    let mut ic: i32 = 0;
    let mut icols: i32 = 0;
    let mut idist: i32 = 0;
    let mut iinfo: i32 = 0;
    let mut ir: i32 = 0;
    let mut irows: i32 = 0;
    let mut irsign: i32 = 0;
    let mut isim: i32 = 0;
    let mut iupper: i32 = 0;
    let mut j: i32 = 0;
    let mut jc: i32 = 0;
    let mut jcr: i32 = 0;
    let mut jr: i32 = 0;
    let mut alpha: f64 = zero;
    let mut tau: f64 = zero;
    let mut temp: f64 = zero;
    let mut xnorms: f64 = zero;
    let mut tempa_s: Fa<f64> = FortranArray::new(&vec![zero; (1) as usize], &[(1) as usize]);
    let tempa = &mut tempa_s;
    info = 0;
    if (n == 0) {
        {
            return Ok(info);
        }
    }
    if lsame(dist, 'U') {
        idist = 1;
    } else if lsame(dist, 'S') {
        idist = 2;
    } else if lsame(dist, 'N') {
        idist = 3;
    } else {
        idist = -(1);
    }
    useei = true;
    badei = false;
    if ((ei[1_i32] == 32) || (mode != 0)) {
        useei = false;
    } else {
        if ((ei[1_i32] == 82) || (ei[1_i32] == 114)) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    if ((ei[j] == 73) || (ei[j] == 105)) {
                        if ((ei[(j - 1)] == 73) || (ei[(j - 1)] == 105)) {
                            badei = true;
                        }
                    } else {
                        if !((ei[j] == 82) || (ei[j] == 114)) {
                            badei = true;
                        }
                    }

                    j += st_;
                }
            }
        } else {
            badei = true;
        }
    }
    if lsame(rsign, 'T') {
        irsign = 1;
    } else if lsame(rsign, 'F') {
        irsign = 0;
    } else {
        irsign = -(1);
    }
    if lsame(upper, 'T') {
        iupper = 1;
    } else if lsame(upper, 'F') {
        iupper = 0;
    } else {
        iupper = -(1);
    }
    if lsame(sim, 'T') {
        isim = 1;
    } else if lsame(sim, 'F') {
        isim = 0;
    } else {
        isim = -(1);
    }
    bads = false;
    if ((modes == 0) && (isim == 1)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if (ds[j] == zero) {
                    bads = true;
                }

                j += st_;
            }
        }
    }
    if (n < 0) {
        info = -(1);
    } else if (idist == -(1)) {
        info = -(2);
    } else if (i32::abs(mode) > 6) {
        info = -(5);
    } else if (((mode != 0) && (i32::abs(mode) != 6)) && (cond < one)) {
        info = -(6);
    } else if badei {
        info = -(8);
    } else if (irsign == -(1)) {
        info = -(9);
    } else if (iupper == -(1)) {
        info = -(10);
    } else if (isim == -(1)) {
        info = -(11);
    } else if bads {
        info = -(12);
    } else if ((isim == 1) && (i32::abs(modes) > 5)) {
        info = -(13);
    } else if (((isim == 1) && (modes != 0)) && (conds < one)) {
        info = -(14);
    } else if (kl < 1) {
        info = -(15);
    } else if ((ku < 1) || ((ku < (n - 1)) && (kl < (n - 1)))) {
        info = -(16);
    } else if (lda < imax(1, n)) {
        info = -(19);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(info);
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, 4, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            iseed[i] = (i32::abs(iseed[i]) % 4096);

            i += st_;
        }
    }
    if ((iseed[4_i32] % 2) != 1) {
        iseed[4_i32] = (iseed[4_i32] + 1);
    }
    {
        dlatm1(mode, cond, irsign, idist, iseed, d, n)?;
        iinfo = 0;
    }
    if (iinfo != 0) {
        info = 1;
        {
            return Ok(info);
        }
    }
    if ((mode != 0) && (i32::abs(mode) != 6)) {
        temp = (d[1_i32]).abs();
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                temp = fmax(temp, (d[i]).abs());

                i += st_;
            }
        }
        if (temp > zero) {
            alpha = (dmax / temp);
        } else if (dmax != zero) {
            info = 2;
            {
                return Ok(info);
            }
        } else {
            alpha = zero;
        }
        {
            dscal(n, alpha, d, 1);
        }
    }
    {
        dlaset(None, n, n, zero, zero, a, lda);
    }
    {
        let w2_n = (1 + (((n) - 1) * i32::abs((lda + 1)))).max(1);
        let mut w2_ = swin(a, 0, n, (lda + 1));
        let w2_o = w2_.clone();
        dcopy(n, d, 1, &mut w2_, i32::signum((lda + 1)));
        sput_(a, 0, n, (lda + 1), &w2_, &w2_o);
    }
    if (mode == 0) {
        if useei {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    if ((ei[j] == 73) || (ei[j] == 105)) {
                        a[((j - 1), j)] = a[(j, j)];
                        a[(j, (j - 1))] = -(a[(j, j)]);
                        a[(j, j)] = a[((j - 1), (j - 1))];
                    }

                    j += st_;
                }
            }
        }
    } else if (i32::abs(mode) == 5) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 2);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if ({
                    let r_ = dlaran(iseed);
                    r_
                } > lit(0.5))
                {
                    a[((j - 1), j)] = a[(j, j)];
                    a[(j, (j - 1))] = -(a[(j, j)]);
                    a[(j, j)] = a[((j - 1), (j - 1))];
                }

                j += st_;
            }
        }
    }
    if (iupper != 0) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
            jc = lo_;
            while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                if (a[((jc - 1), jc)] != zero) {
                    jr = (jc - 2);
                } else {
                    jr = (jc - 1);
                }
                {
                    let w2_n = (jr).max(1);
                    let mut w2_ = vwin(a, (1 - 1 + (jc - 1) * (a.get_shape()[0] as i32)), w2_n);
                    let w2_o = w2_.clone();
                    larnv_seed(dlarnv, idist, iseed, jr, &mut w2_);
                    vput_(
                        a,
                        (1 - 1 + (jc - 1) * (a.get_shape()[0] as i32)),
                        w2_n,
                        &w2_,
                        &w2_o,
                    );
                }

                jc += st_;
            }
        }
    }
    if (isim != 0) {
        {
            dlatm1(modes, conds, 0, 0, iseed, ds, n)?;
            iinfo = 0;
        }
        if (iinfo != 0) {
            info = 3;
            {
                return Ok(info);
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
            let w2_o = w2_.clone();
            dlarge(n, a, lda, iseed, &mut w2_)?;
            iinfo = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
        }
        if (iinfo != 0) {
            info = 4;
            {
                return Ok(info);
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let w2_n = (1 + (((n) - 1) * i32::abs((lda)))).max(1);
                    let mut w2_ = swin(a, (j - 1 + (1 - 1) * (a.get_shape()[0] as i32)), n, lda);
                    let w2_o = w2_.clone();
                    dscal(n, ds[j], &mut w2_, i32::signum(lda));
                    sput_(
                        a,
                        (j - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        n,
                        lda,
                        &w2_,
                        &w2_o,
                    );
                }
                if (ds[j] != zero) {
                    {
                        let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            a,
                            (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        dscal(n, (one / ds[j]), &mut w2_, 1);
                        vput_(
                            a,
                            (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else {
                    info = 5;
                    {
                        return Ok(info);
                    }
                }

                j += st_;
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
            let w2_o = w2_.clone();
            dlarge(n, a, lda, iseed, &mut w2_)?;
            iinfo = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
        }
        if (iinfo != 0) {
            info = 4;
            {
                return Ok(info);
            }
        }
    }
    if (kl < (n - 1)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((kl + 1), (n - 1), 1);
            jcr = lo_;
            while (st_ > 0 && jcr <= hi_) || (st_ < 0 && jcr >= hi_) {
                ic = (jcr - kl);
                irows = ((n + 1) - jcr);
                icols = ((n + kl) - jcr);
                {
                    let w2_ = vwin(
                        a,
                        (jcr - 1 + (ic - 1) * (a.get_shape()[0] as i32)),
                        i32::min(
                            a.len() as i32 - (jcr - 1 + (ic - 1) * (a.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((irows) - 1) * i32::abs((1))),
                        ),
                    );
                    dcopy(irows, &w2_, 1, work, 1);
                }
                xnorms = work[1_i32];
                {
                    let w2_n = (1 + (((irows) - 2) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        work,
                        (2 - 1),
                        i32::min(w2_n, i32::max(1, 1 + ((irows) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    dlarfg(irows, &mut xnorms, &mut w2_, 1, &mut tau);
                    vput_(
                        work,
                        (2 - 1),
                        i32::min(w2_n, i32::max(1, 1 + ((irows) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }
                work[1_i32] = one;
                {
                    let w2_ld = (lda).max(1);
                    let w2_ = mwin(
                        a,
                        (jcr - 1 + ((ic + 1) - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(
                            ((a.len() as i32
                                - (jcr - 1 + ((ic + 1) - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (icols)),
                        ),
                    );
                    let w4_n = (1 + ((imax((irows), (icols)) - 1) * i32::abs((1)))).max(1);
                    let mut w4_ = vwin(
                        work,
                        ((irows + 1) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((icols) - 1) * i32::abs((1)))),
                    );
                    let w4_o = w4_.clone();
                    dgemv(
                        Trans::Transpose,
                        irows,
                        icols,
                        one,
                        &w2_,
                        lda,
                        work,
                        1,
                        zero,
                        &mut w4_,
                        1,
                    )?;
                    vput_(
                        work,
                        ((irows + 1) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((icols) - 1) * i32::abs((1)))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ = vwin(
                        work,
                        ((irows + 1) - 1),
                        i32::min(
                            work.len() as i32 - ((irows + 1) - 1),
                            i32::max(1, 1 + ((icols) - 1) * i32::abs((1))),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (lda).max(1),
                        (((a.len() as i32
                            - (jcr - 1 + ((ic + 1) - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w4_ = mwin(
                        a,
                        (jcr - 1 + ((ic + 1) - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (icols))),
                    );
                    let w4_o = w4_.clone();
                    dger(irows, icols, -(tau), work, 1, &w2_, 1, &mut w4_, lda)?;
                    mput_(
                        a,
                        (jcr - 1 + ((ic + 1) - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (icols))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ld = (lda).max(1);
                    let w2_ = mwin(
                        a,
                        (1 - 1 + (jcr - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(
                            ((a.len() as i32 - (1 - 1 + (jcr - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (irows)),
                        ),
                    );
                    let w4_n = (1 + ((imax((n), (irows)) - 1) * i32::abs((1)))).max(1);
                    let mut w4_ = vwin(
                        work,
                        ((irows + 1) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                    );
                    let w4_o = w4_.clone();
                    dgemv(
                        Trans::NoTranspose,
                        n,
                        irows,
                        one,
                        &w2_,
                        lda,
                        work,
                        1,
                        zero,
                        &mut w4_,
                        1,
                    )?;
                    vput_(
                        work,
                        ((irows + 1) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ = vwin(
                        work,
                        ((irows + 1) - 1),
                        i32::min(
                            work.len() as i32 - ((irows + 1) - 1),
                            i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (lda).max(1),
                        (((a.len() as i32 - (1 - 1 + (jcr - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w4_ = mwin(
                        a,
                        (1 - 1 + (jcr - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (irows))),
                    );
                    let w4_o = w4_.clone();
                    dger(n, irows, -(tau), &w2_, 1, work, 1, &mut w4_, lda)?;
                    mput_(
                        a,
                        (1 - 1 + (jcr - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (irows))),
                        &w4_,
                        &w4_o,
                    );
                }
                a[(jcr, ic)] = xnorms;
                {
                    let (w2_ld, w2_c) = (
                        (lda).max(1),
                        (((a.len() as i32
                            - ((jcr + 1) - 1 + (ic - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w2_ = mwin(
                        a,
                        ((jcr + 1) - 1 + (ic - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (1))),
                    );
                    let w2_o = w2_.clone();
                    dlaset(None, (irows - 1), 1, zero, zero, &mut w2_, lda);
                    mput_(
                        a,
                        ((jcr + 1) - 1 + (ic - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (1))),
                        &w2_,
                        &w2_o,
                    );
                }

                jcr += st_;
            }
        }
    } else if (ku < (n - 1)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((ku + 1), (n - 1), 1);
            jcr = lo_;
            while (st_ > 0 && jcr <= hi_) || (st_ < 0 && jcr >= hi_) {
                ir = (jcr - ku);
                irows = ((n + ku) - jcr);
                icols = ((n + 1) - jcr);
                {
                    let w2_ = swin(
                        a,
                        (ir - 1 + (jcr - 1) * (a.get_shape()[0] as i32)),
                        icols,
                        lda,
                    );
                    dcopy(icols, &w2_, i32::signum(lda), work, 1);
                }
                xnorms = work[1_i32];
                {
                    let w2_n = (1 + (((icols) - 2) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        work,
                        (2 - 1),
                        i32::min(w2_n, i32::max(1, 1 + ((icols) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    dlarfg(icols, &mut xnorms, &mut w2_, 1, &mut tau);
                    vput_(
                        work,
                        (2 - 1),
                        i32::min(w2_n, i32::max(1, 1 + ((icols) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }
                work[1_i32] = one;
                {
                    let w2_ld = (lda).max(1);
                    let w2_ = mwin(
                        a,
                        ((ir + 1) - 1 + (jcr - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(
                            ((a.len() as i32
                                - ((ir + 1) - 1 + (jcr - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (icols)),
                        ),
                    );
                    let w4_n = (1 + ((imax((irows), (icols)) - 1) * i32::abs((1)))).max(1);
                    let mut w4_ = vwin(
                        work,
                        ((icols + 1) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((irows) - 1) * i32::abs((1)))),
                    );
                    let w4_o = w4_.clone();
                    dgemv(
                        Trans::NoTranspose,
                        irows,
                        icols,
                        one,
                        &w2_,
                        lda,
                        work,
                        1,
                        zero,
                        &mut w4_,
                        1,
                    )?;
                    vput_(
                        work,
                        ((icols + 1) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((irows) - 1) * i32::abs((1)))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ = vwin(
                        work,
                        ((icols + 1) - 1),
                        i32::min(
                            work.len() as i32 - ((icols + 1) - 1),
                            i32::max(1, 1 + ((irows) - 1) * i32::abs((1))),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (lda).max(1),
                        (((a.len() as i32
                            - ((ir + 1) - 1 + (jcr - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w4_ = mwin(
                        a,
                        ((ir + 1) - 1 + (jcr - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (icols))),
                    );
                    let w4_o = w4_.clone();
                    dger(irows, icols, -(tau), &w2_, 1, work, 1, &mut w4_, lda)?;
                    mput_(
                        a,
                        ((ir + 1) - 1 + (jcr - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (icols))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ld = (lda).max(1);
                    let w2_ = mwin(
                        a,
                        (jcr - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(
                            ((a.len() as i32 - (jcr - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (n)),
                        ),
                    );
                    let w4_n = (1 + ((imax((icols), (n)) - 1) * i32::abs((1)))).max(1);
                    let mut w4_ = vwin(
                        work,
                        ((icols + 1) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                    );
                    let w4_o = w4_.clone();
                    dgemv(
                        Trans::ConjugateTranspose,
                        icols,
                        n,
                        one,
                        &w2_,
                        lda,
                        work,
                        1,
                        zero,
                        &mut w4_,
                        1,
                    )?;
                    vput_(
                        work,
                        ((icols + 1) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ = vwin(
                        work,
                        ((icols + 1) - 1),
                        i32::min(
                            work.len() as i32 - ((icols + 1) - 1),
                            i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (lda).max(1),
                        (((a.len() as i32 - (jcr - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w4_ = mwin(
                        a,
                        (jcr - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (n))),
                    );
                    let w4_o = w4_.clone();
                    dger(icols, n, -(tau), work, 1, &w2_, 1, &mut w4_, lda)?;
                    mput_(
                        a,
                        (jcr - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (n))),
                        &w4_,
                        &w4_o,
                    );
                }
                a[(ir, jcr)] = xnorms;
                {
                    let (w2_ld, w2_c) = (
                        (lda).max(1),
                        (((a.len() as i32
                            - (ir - 1 + ((jcr + 1) - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w2_ = mwin(
                        a,
                        (ir - 1 + ((jcr + 1) - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (icols - 1))),
                    );
                    let w2_o = w2_.clone();
                    dlaset(None, 1, (icols - 1), zero, zero, &mut w2_, lda);
                    mput_(
                        a,
                        (ir - 1 + ((jcr + 1) - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (icols - 1))),
                        &w2_,
                        &w2_o,
                    );
                }

                jcr += st_;
            }
        }
    }
    if (anorm >= zero) {
        temp = {
            let w2_n = (tempa.len() as i32 - 0).max(1);
            let mut w2_ = vwin(tempa, 0, i32::min(w2_n, i32::max(1, i32::max((n), (n)))));
            let w2_o = w2_.clone();
            let r_ = dlange(Norm::Max, n, n, a, lda, &mut w2_);
            vput_(
                tempa,
                0,
                i32::min(w2_n, i32::max(1, i32::max((n), (n)))),
                &w2_,
                &w2_o,
            );
            r_
        };
        if (temp > zero) {
            alpha = (anorm / temp);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            a,
                            (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        dscal(n, alpha, &mut w2_, 1);
                        vput_(
                            a,
                            (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                    }

                    j += st_;
                }
            }
        }
    }
    {
        return Ok(info);
    }

    Ok(info)
}

/// Complex Single Precision implementation of `clatme`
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
pub fn clatme(
    n: i32,
    dist: char,
    mut iseed: &mut Fa<i32>,
    mut d: &mut Fa<Complex<f32>>,
    mode: i32,
    cond: f32,
    mut dmax: Complex<f32>,
    rsign: char,
    upper: char,
    sim: char,
    mut ds: &mut Fa<f32>,
    modes: i32,
    conds: f32,
    kl: i32,
    ku: i32,
    anorm: f32,
    mut a: &mut Fa<Complex<f32>>,
    lda: i32,
    mut work: &mut Fa<Complex<f32>>,
) -> Result<i32> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut bads: bool = false;
    let mut i: i32 = 0;
    let mut ic: i32 = 0;
    let mut icols: i32 = 0;
    let mut idist: i32 = 0;
    let mut iinfo: i32 = 0;
    let mut ir: i32 = 0;
    let mut irows: i32 = 0;
    let mut irsign: i32 = 0;
    let mut isim: i32 = 0;
    let mut iupper: i32 = 0;
    let mut j: i32 = 0;
    let mut jc: i32 = 0;
    let mut jcr: i32 = 0;
    let mut ralpha: f32 = zero;
    let mut temp: f32 = zero;
    let mut alpha: Complex<f32> = czero;
    let mut tau: Complex<f32> = czero;
    let mut xnorms: Complex<f32> = czero;
    let mut tempa_s: Fa<f32> = FortranArray::new(&vec![zero; (1) as usize], &[(1) as usize]);
    let tempa = &mut tempa_s;
    info = 0;
    if (n == 0) {
        {
            return Ok(info);
        }
    }
    if lsame(dist, 'U') {
        idist = 1;
    } else if lsame(dist, 'S') {
        idist = 2;
    } else if lsame(dist, 'N') {
        idist = 3;
    } else if lsame(dist, 'D') {
        idist = 4;
    } else {
        idist = -(1);
    }
    if lsame(rsign, 'T') {
        irsign = 1;
    } else if lsame(rsign, 'F') {
        irsign = 0;
    } else {
        irsign = -(1);
    }
    if lsame(upper, 'T') {
        iupper = 1;
    } else if lsame(upper, 'F') {
        iupper = 0;
    } else {
        iupper = -(1);
    }
    if lsame(sim, 'T') {
        isim = 1;
    } else if lsame(sim, 'F') {
        isim = 0;
    } else {
        isim = -(1);
    }
    bads = false;
    if ((modes == 0) && (isim == 1)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if (ds[j] == zero) {
                    bads = true;
                }

                j += st_;
            }
        }
    }
    if (n < 0) {
        info = -(1);
    } else if (idist == -(1)) {
        info = -(2);
    } else if (i32::abs(mode) > 6) {
        info = -(5);
    } else if (((mode != 0) && (i32::abs(mode) != 6)) && (cond < one)) {
        info = -(6);
    } else if (irsign == -(1)) {
        info = -(9);
    } else if (iupper == -(1)) {
        info = -(10);
    } else if (isim == -(1)) {
        info = -(11);
    } else if bads {
        info = -(12);
    } else if ((isim == 1) && (i32::abs(modes) > 5)) {
        info = -(13);
    } else if (((isim == 1) && (modes != 0)) && (conds < one)) {
        info = -(14);
    } else if (kl < 1) {
        info = -(15);
    } else if ((ku < 1) || ((ku < (n - 1)) && (kl < (n - 1)))) {
        info = -(16);
    } else if (lda < imax(1, n)) {
        info = -(19);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(info);
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, 4, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            iseed[i] = (i32::abs(iseed[i]) % 4096);

            i += st_;
        }
    }
    if ((iseed[4_i32] % 2) != 1) {
        iseed[4_i32] = (iseed[4_i32] + 1);
    }
    {
        clatm1(mode, cond, irsign, idist, iseed, d, n)?;
        iinfo = 0;
    }
    if (iinfo != 0) {
        info = 1;
        {
            return Ok(info);
        }
    }
    if ((mode != 0) && (i32::abs(mode) != 6)) {
        temp = d[1_i32].modulus();
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                temp = fmax(temp, d[i].modulus());

                i += st_;
            }
        }
        if (temp > zero) {
            alpha = dmax.fortran_div(T::from_real(temp));
        } else {
            info = 2;
            {
                return Ok(info);
            }
        }
        {
            cscal(n, alpha, d, 1);
        }
    }
    {
        claset(None, n, n, czero, czero, a, lda);
    }
    {
        let w2_n = (1 + (((n) - 1) * i32::abs((lda + 1)))).max(1);
        let mut w2_ = swin(a, 0, n, (lda + 1));
        let w2_o = w2_.clone();
        ccopy(n, d, 1, &mut w2_, i32::signum((lda + 1)));
        sput_(a, 0, n, (lda + 1), &w2_, &w2_o);
    }
    if (iupper != 0) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
            jc = lo_;
            while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                {
                    let w2_n = (jc - 1).max(1);
                    let mut w2_ = vwin(a, (1 - 1 + (jc - 1) * (a.get_shape()[0] as i32)), w2_n);
                    let w2_o = w2_.clone();
                    larnv_seed(clarnv, idist, iseed, (jc - 1), &mut w2_);
                    vput_(
                        a,
                        (1 - 1 + (jc - 1) * (a.get_shape()[0] as i32)),
                        w2_n,
                        &w2_,
                        &w2_o,
                    );
                }

                jc += st_;
            }
        }
    }
    if (isim != 0) {
        {
            slatm1(modes, conds, 0, 0, iseed, ds, n)?;
            iinfo = 0;
        }
        if (iinfo != 0) {
            info = 3;
            {
                return Ok(info);
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
            let w2_o = w2_.clone();
            clarge(n, a, lda, iseed, &mut w2_)?;
            iinfo = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
        }
        if (iinfo != 0) {
            info = 4;
            {
                return Ok(info);
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let w2_n = (1 + (((n) - 1) * i32::abs((lda)))).max(1);
                    let mut w2_ = vwin(
                        a,
                        (j - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((lda)))),
                    );
                    let w2_o = w2_.clone();
                    csscal(n, ds[j], &mut w2_, lda);
                    vput_(
                        a,
                        (j - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((lda)))),
                        &w2_,
                        &w2_o,
                    );
                }
                if (ds[j] != zero) {
                    {
                        let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            a,
                            (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        csscal(n, (one / ds[j]), &mut w2_, 1);
                        vput_(
                            a,
                            (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else {
                    info = 5;
                    {
                        return Ok(info);
                    }
                }

                j += st_;
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
            let w2_o = w2_.clone();
            clarge(n, a, lda, iseed, &mut w2_)?;
            iinfo = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
        }
        if (iinfo != 0) {
            info = 4;
            {
                return Ok(info);
            }
        }
    }
    if (kl < (n - 1)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((kl + 1), (n - 1), 1);
            jcr = lo_;
            while (st_ > 0 && jcr <= hi_) || (st_ < 0 && jcr >= hi_) {
                ic = (jcr - kl);
                irows = ((n + 1) - jcr);
                icols = ((n + kl) - jcr);
                {
                    let w2_ = vwin(
                        a,
                        (jcr - 1 + (ic - 1) * (a.get_shape()[0] as i32)),
                        i32::min(
                            a.len() as i32 - (jcr - 1 + (ic - 1) * (a.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((irows) - 1) * i32::abs((1))),
                        ),
                    );
                    ccopy(irows, &w2_, 1, work, 1);
                }
                xnorms = work[1_i32];
                {
                    let w2_n = (1 + (((irows) - 2) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        work,
                        (2 - 1),
                        i32::min(w2_n, i32::max(1, 1 + ((irows) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    clarfg(irows, &mut xnorms, &mut w2_, 1, &mut tau);
                    vput_(
                        work,
                        (2 - 1),
                        i32::min(w2_n, i32::max(1, 1 + ((irows) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }
                tau = (tau).conjugate();
                work[1_i32] = cone;
                alpha = {
                    let r_ = clarnd(5, iseed);
                    r_
                };
                {
                    let w2_ld = (lda).max(1);
                    let w2_ = mwin(
                        a,
                        (jcr - 1 + ((ic + 1) - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(
                            ((a.len() as i32
                                - (jcr - 1 + ((ic + 1) - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (icols)),
                        ),
                    );
                    let w4_n = (1 + ((imax((irows), (icols)) - 1) * i32::abs((1)))).max(1);
                    let mut w4_ = vwin(
                        work,
                        ((irows + 1) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((icols) - 1) * i32::abs((1)))),
                    );
                    let w4_o = w4_.clone();
                    cgemv(
                        Trans::ConjugateTranspose,
                        irows,
                        icols,
                        cone,
                        &w2_,
                        lda,
                        work,
                        1,
                        czero,
                        &mut w4_,
                        1,
                    )?;
                    vput_(
                        work,
                        ((irows + 1) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((icols) - 1) * i32::abs((1)))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ = vwin(
                        work,
                        ((irows + 1) - 1),
                        i32::min(
                            work.len() as i32 - ((irows + 1) - 1),
                            i32::max(1, 1 + ((icols) - 1) * i32::abs((1))),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (lda).max(1),
                        (((a.len() as i32
                            - (jcr - 1 + ((ic + 1) - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w4_ = mwin(
                        a,
                        (jcr - 1 + ((ic + 1) - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (icols))),
                    );
                    let w4_o = w4_.clone();
                    cgerc(irows, icols, neg(tau), work, 1, &w2_, 1, &mut w4_, lda)?;
                    mput_(
                        a,
                        (jcr - 1 + ((ic + 1) - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (icols))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ld = (lda).max(1);
                    let w2_ = mwin(
                        a,
                        (1 - 1 + (jcr - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(
                            ((a.len() as i32 - (1 - 1 + (jcr - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (irows)),
                        ),
                    );
                    let w4_n = (1 + ((imax((n), (irows)) - 1) * i32::abs((1)))).max(1);
                    let mut w4_ = vwin(
                        work,
                        ((irows + 1) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                    );
                    let w4_o = w4_.clone();
                    cgemv(
                        Trans::NoTranspose,
                        n,
                        irows,
                        cone,
                        &w2_,
                        lda,
                        work,
                        1,
                        czero,
                        &mut w4_,
                        1,
                    )?;
                    vput_(
                        work,
                        ((irows + 1) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ = vwin(
                        work,
                        ((irows + 1) - 1),
                        i32::min(
                            work.len() as i32 - ((irows + 1) - 1),
                            i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (lda).max(1),
                        (((a.len() as i32 - (1 - 1 + (jcr - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w4_ = mwin(
                        a,
                        (1 - 1 + (jcr - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (irows))),
                    );
                    let w4_o = w4_.clone();
                    cgerc(
                        n,
                        irows,
                        neg((tau).conjugate()),
                        &w2_,
                        1,
                        work,
                        1,
                        &mut w4_,
                        lda,
                    )?;
                    mput_(
                        a,
                        (1 - 1 + (jcr - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (irows))),
                        &w4_,
                        &w4_o,
                    );
                }
                a[(jcr, ic)] = xnorms;
                {
                    let (w2_ld, w2_c) = (
                        (lda).max(1),
                        (((a.len() as i32
                            - ((jcr + 1) - 1 + (ic - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w2_ = mwin(
                        a,
                        ((jcr + 1) - 1 + (ic - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (1))),
                    );
                    let w2_o = w2_.clone();
                    claset(None, (irows - 1), 1, czero, czero, &mut w2_, lda);
                    mput_(
                        a,
                        ((jcr + 1) - 1 + (ic - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (1))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_n = (1 + (((icols + 1) - 1) * i32::abs((lda)))).max(1);
                    let mut w2_ = swin(
                        a,
                        (jcr - 1 + (ic - 1) * (a.get_shape()[0] as i32)),
                        (icols + 1),
                        lda,
                    );
                    let w2_o = w2_.clone();
                    cscal((icols + 1), alpha, &mut w2_, i32::signum(lda));
                    sput_(
                        a,
                        (jcr - 1 + (ic - 1) * (a.get_shape()[0] as i32)),
                        (icols + 1),
                        lda,
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        a,
                        (1 - 1 + (jcr - 1) * (a.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    cscal(n, (alpha).conjugate(), &mut w2_, 1);
                    vput_(
                        a,
                        (1 - 1 + (jcr - 1) * (a.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }

                jcr += st_;
            }
        }
    } else if (ku < (n - 1)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((ku + 1), (n - 1), 1);
            jcr = lo_;
            while (st_ > 0 && jcr <= hi_) || (st_ < 0 && jcr >= hi_) {
                ir = (jcr - ku);
                irows = ((n + ku) - jcr);
                icols = ((n + 1) - jcr);
                {
                    let w2_ = swin(
                        a,
                        (ir - 1 + (jcr - 1) * (a.get_shape()[0] as i32)),
                        icols,
                        lda,
                    );
                    ccopy(icols, &w2_, i32::signum(lda), work, 1);
                }
                xnorms = work[1_i32];
                {
                    let w2_n = (1 + (((icols) - 2) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        work,
                        (2 - 1),
                        i32::min(w2_n, i32::max(1, 1 + ((icols) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    clarfg(icols, &mut xnorms, &mut w2_, 1, &mut tau);
                    vput_(
                        work,
                        (2 - 1),
                        i32::min(w2_n, i32::max(1, 1 + ((icols) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }
                tau = (tau).conjugate();
                work[1_i32] = cone;
                {
                    let w2_n = (1 + (((icols - 1) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        work,
                        (2 - 1),
                        i32::min(w2_n, i32::max(1, 1 + ((icols - 1) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    clacgv((icols - 1), &mut w2_, 1);
                    vput_(
                        work,
                        (2 - 1),
                        i32::min(w2_n, i32::max(1, 1 + ((icols - 1) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }
                alpha = {
                    let r_ = clarnd(5, iseed);
                    r_
                };
                {
                    let w2_ld = (lda).max(1);
                    let w2_ = mwin(
                        a,
                        ((ir + 1) - 1 + (jcr - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(
                            ((a.len() as i32
                                - ((ir + 1) - 1 + (jcr - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (icols)),
                        ),
                    );
                    let w4_n = (1 + ((imax((irows), (icols)) - 1) * i32::abs((1)))).max(1);
                    let mut w4_ = vwin(
                        work,
                        ((icols + 1) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((irows) - 1) * i32::abs((1)))),
                    );
                    let w4_o = w4_.clone();
                    cgemv(
                        Trans::NoTranspose,
                        irows,
                        icols,
                        cone,
                        &w2_,
                        lda,
                        work,
                        1,
                        czero,
                        &mut w4_,
                        1,
                    )?;
                    vput_(
                        work,
                        ((icols + 1) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((irows) - 1) * i32::abs((1)))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ = vwin(
                        work,
                        ((icols + 1) - 1),
                        i32::min(
                            work.len() as i32 - ((icols + 1) - 1),
                            i32::max(1, 1 + ((irows) - 1) * i32::abs((1))),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (lda).max(1),
                        (((a.len() as i32
                            - ((ir + 1) - 1 + (jcr - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w4_ = mwin(
                        a,
                        ((ir + 1) - 1 + (jcr - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (icols))),
                    );
                    let w4_o = w4_.clone();
                    cgerc(irows, icols, neg(tau), &w2_, 1, work, 1, &mut w4_, lda)?;
                    mput_(
                        a,
                        ((ir + 1) - 1 + (jcr - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (icols))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ld = (lda).max(1);
                    let w2_ = mwin(
                        a,
                        (jcr - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(
                            ((a.len() as i32 - (jcr - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (n)),
                        ),
                    );
                    let w4_n = (1 + ((imax((icols), (n)) - 1) * i32::abs((1)))).max(1);
                    let mut w4_ = vwin(
                        work,
                        ((icols + 1) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                    );
                    let w4_o = w4_.clone();
                    cgemv(
                        Trans::ConjugateTranspose,
                        icols,
                        n,
                        cone,
                        &w2_,
                        lda,
                        work,
                        1,
                        czero,
                        &mut w4_,
                        1,
                    )?;
                    vput_(
                        work,
                        ((icols + 1) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ = vwin(
                        work,
                        ((icols + 1) - 1),
                        i32::min(
                            work.len() as i32 - ((icols + 1) - 1),
                            i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (lda).max(1),
                        (((a.len() as i32 - (jcr - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w4_ = mwin(
                        a,
                        (jcr - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (n))),
                    );
                    let w4_o = w4_.clone();
                    cgerc(
                        icols,
                        n,
                        neg((tau).conjugate()),
                        work,
                        1,
                        &w2_,
                        1,
                        &mut w4_,
                        lda,
                    )?;
                    mput_(
                        a,
                        (jcr - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (n))),
                        &w4_,
                        &w4_o,
                    );
                }
                a[(ir, jcr)] = xnorms;
                {
                    let (w2_ld, w2_c) = (
                        (lda).max(1),
                        (((a.len() as i32
                            - (ir - 1 + ((jcr + 1) - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w2_ = mwin(
                        a,
                        (ir - 1 + ((jcr + 1) - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (icols - 1))),
                    );
                    let w2_o = w2_.clone();
                    claset(None, 1, (icols - 1), czero, czero, &mut w2_, lda);
                    mput_(
                        a,
                        (ir - 1 + ((jcr + 1) - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (icols - 1))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_n = (1 + (((irows + 1) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        a,
                        (ir - 1 + (jcr - 1) * (a.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((irows + 1) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    cscal((irows + 1), alpha, &mut w2_, 1);
                    vput_(
                        a,
                        (ir - 1 + (jcr - 1) * (a.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((irows + 1) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_n = (1 + (((n) - 1) * i32::abs((lda)))).max(1);
                    let mut w2_ = swin(a, (jcr - 1 + (1 - 1) * (a.get_shape()[0] as i32)), n, lda);
                    let w2_o = w2_.clone();
                    cscal(n, (alpha).conjugate(), &mut w2_, i32::signum(lda));
                    sput_(
                        a,
                        (jcr - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        n,
                        lda,
                        &w2_,
                        &w2_o,
                    );
                }

                jcr += st_;
            }
        }
    }
    if (anorm >= zero) {
        temp = {
            let w2_n = (tempa.len() as i32 - 0).max(1);
            let mut w2_ = vwin(tempa, 0, i32::min(w2_n, i32::max(1, i32::max((n), (n)))));
            let w2_o = w2_.clone();
            let r_ = clange(Norm::Max, n, n, a, lda, &mut w2_);
            vput_(
                tempa,
                0,
                i32::min(w2_n, i32::max(1, i32::max((n), (n)))),
                &w2_,
                &w2_o,
            );
            r_
        };
        if (temp > zero) {
            ralpha = (anorm / temp);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            a,
                            (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        csscal(n, ralpha, &mut w2_, 1);
                        vput_(
                            a,
                            (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                    }

                    j += st_;
                }
            }
        }
    }
    {
        return Ok(info);
    }

    Ok(info)
}

/// Complex Double Precision implementation of `zlatme`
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
pub fn zlatme(
    n: i32,
    dist: char,
    mut iseed: &mut Fa<i32>,
    mut d: &mut Fa<Complex<f64>>,
    mode: i32,
    cond: f64,
    mut dmax: Complex<f64>,
    rsign: char,
    upper: char,
    sim: char,
    mut ds: &mut Fa<f64>,
    modes: i32,
    conds: f64,
    kl: i32,
    ku: i32,
    anorm: f64,
    mut a: &mut Fa<Complex<f64>>,
    lda: i32,
    mut work: &mut Fa<Complex<f64>>,
) -> Result<i32> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut bads: bool = false;
    let mut i: i32 = 0;
    let mut ic: i32 = 0;
    let mut icols: i32 = 0;
    let mut idist: i32 = 0;
    let mut iinfo: i32 = 0;
    let mut ir: i32 = 0;
    let mut irows: i32 = 0;
    let mut irsign: i32 = 0;
    let mut isim: i32 = 0;
    let mut iupper: i32 = 0;
    let mut j: i32 = 0;
    let mut jc: i32 = 0;
    let mut jcr: i32 = 0;
    let mut ralpha: f64 = zero;
    let mut temp: f64 = zero;
    let mut alpha: Complex<f64> = czero;
    let mut tau: Complex<f64> = czero;
    let mut xnorms: Complex<f64> = czero;
    let mut tempa_s: Fa<f64> = FortranArray::new(&vec![zero; (1) as usize], &[(1) as usize]);
    let tempa = &mut tempa_s;
    info = 0;
    if (n == 0) {
        {
            return Ok(info);
        }
    }
    if lsame(dist, 'U') {
        idist = 1;
    } else if lsame(dist, 'S') {
        idist = 2;
    } else if lsame(dist, 'N') {
        idist = 3;
    } else if lsame(dist, 'D') {
        idist = 4;
    } else {
        idist = -(1);
    }
    if lsame(rsign, 'T') {
        irsign = 1;
    } else if lsame(rsign, 'F') {
        irsign = 0;
    } else {
        irsign = -(1);
    }
    if lsame(upper, 'T') {
        iupper = 1;
    } else if lsame(upper, 'F') {
        iupper = 0;
    } else {
        iupper = -(1);
    }
    if lsame(sim, 'T') {
        isim = 1;
    } else if lsame(sim, 'F') {
        isim = 0;
    } else {
        isim = -(1);
    }
    bads = false;
    if ((modes == 0) && (isim == 1)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if (ds[j] == zero) {
                    bads = true;
                }

                j += st_;
            }
        }
    }
    if (n < 0) {
        info = -(1);
    } else if (idist == -(1)) {
        info = -(2);
    } else if (i32::abs(mode) > 6) {
        info = -(5);
    } else if (((mode != 0) && (i32::abs(mode) != 6)) && (cond < one)) {
        info = -(6);
    } else if (irsign == -(1)) {
        info = -(9);
    } else if (iupper == -(1)) {
        info = -(10);
    } else if (isim == -(1)) {
        info = -(11);
    } else if bads {
        info = -(12);
    } else if ((isim == 1) && (i32::abs(modes) > 5)) {
        info = -(13);
    } else if (((isim == 1) && (modes != 0)) && (conds < one)) {
        info = -(14);
    } else if (kl < 1) {
        info = -(15);
    } else if ((ku < 1) || ((ku < (n - 1)) && (kl < (n - 1)))) {
        info = -(16);
    } else if (lda < imax(1, n)) {
        info = -(19);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(info);
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, 4, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            iseed[i] = (i32::abs(iseed[i]) % 4096);

            i += st_;
        }
    }
    if ((iseed[4_i32] % 2) != 1) {
        iseed[4_i32] = (iseed[4_i32] + 1);
    }
    {
        zlatm1(mode, cond, irsign, idist, iseed, d, n)?;
        iinfo = 0;
    }
    if (iinfo != 0) {
        info = 1;
        {
            return Ok(info);
        }
    }
    if ((mode != 0) && (i32::abs(mode) != 6)) {
        temp = d[1_i32].modulus();
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                temp = fmax(temp, d[i].modulus());

                i += st_;
            }
        }
        if (temp > zero) {
            alpha = dmax.fortran_div(T::from_real(temp));
        } else {
            info = 2;
            {
                return Ok(info);
            }
        }
        {
            zscal(n, alpha, d, 1);
        }
    }
    {
        zlaset(None, n, n, czero, czero, a, lda);
    }
    {
        let w2_n = (1 + (((n) - 1) * i32::abs((lda + 1)))).max(1);
        let mut w2_ = swin(a, 0, n, (lda + 1));
        let w2_o = w2_.clone();
        zcopy(n, d, 1, &mut w2_, i32::signum((lda + 1)));
        sput_(a, 0, n, (lda + 1), &w2_, &w2_o);
    }
    if (iupper != 0) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
            jc = lo_;
            while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                {
                    let w2_n = (jc - 1).max(1);
                    let mut w2_ = vwin(a, (1 - 1 + (jc - 1) * (a.get_shape()[0] as i32)), w2_n);
                    let w2_o = w2_.clone();
                    larnv_seed(zlarnv, idist, iseed, (jc - 1), &mut w2_);
                    vput_(
                        a,
                        (1 - 1 + (jc - 1) * (a.get_shape()[0] as i32)),
                        w2_n,
                        &w2_,
                        &w2_o,
                    );
                }

                jc += st_;
            }
        }
    }
    if (isim != 0) {
        {
            dlatm1(modes, conds, 0, 0, iseed, ds, n)?;
            iinfo = 0;
        }
        if (iinfo != 0) {
            info = 3;
            {
                return Ok(info);
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
            let w2_o = w2_.clone();
            zlarge(n, a, lda, iseed, &mut w2_)?;
            iinfo = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
        }
        if (iinfo != 0) {
            info = 4;
            {
                return Ok(info);
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let w2_n = (1 + (((n) - 1) * i32::abs((lda)))).max(1);
                    let mut w2_ = vwin(
                        a,
                        (j - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((lda)))),
                    );
                    let w2_o = w2_.clone();
                    zdscal(n, ds[j], &mut w2_, lda);
                    vput_(
                        a,
                        (j - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((lda)))),
                        &w2_,
                        &w2_o,
                    );
                }
                if (ds[j] != zero) {
                    {
                        let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            a,
                            (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        zdscal(n, (one / ds[j]), &mut w2_, 1);
                        vput_(
                            a,
                            (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else {
                    info = 5;
                    {
                        return Ok(info);
                    }
                }

                j += st_;
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
            let w2_o = w2_.clone();
            zlarge(n, a, lda, iseed, &mut w2_)?;
            iinfo = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
        }
        if (iinfo != 0) {
            info = 4;
            {
                return Ok(info);
            }
        }
    }
    if (kl < (n - 1)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((kl + 1), (n - 1), 1);
            jcr = lo_;
            while (st_ > 0 && jcr <= hi_) || (st_ < 0 && jcr >= hi_) {
                ic = (jcr - kl);
                irows = ((n + 1) - jcr);
                icols = ((n + kl) - jcr);
                {
                    let w2_ = vwin(
                        a,
                        (jcr - 1 + (ic - 1) * (a.get_shape()[0] as i32)),
                        i32::min(
                            a.len() as i32 - (jcr - 1 + (ic - 1) * (a.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((irows) - 1) * i32::abs((1))),
                        ),
                    );
                    zcopy(irows, &w2_, 1, work, 1);
                }
                xnorms = work[1_i32];
                {
                    let w2_n = (1 + (((irows) - 2) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        work,
                        (2 - 1),
                        i32::min(w2_n, i32::max(1, 1 + ((irows) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    zlarfg(irows, &mut xnorms, &mut w2_, 1, &mut tau);
                    vput_(
                        work,
                        (2 - 1),
                        i32::min(w2_n, i32::max(1, 1 + ((irows) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }
                tau = (tau).conjugate();
                work[1_i32] = cone;
                alpha = {
                    let r_ = zlarnd(5, iseed);
                    r_
                };
                {
                    let w2_ld = (lda).max(1);
                    let w2_ = mwin(
                        a,
                        (jcr - 1 + ((ic + 1) - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(
                            ((a.len() as i32
                                - (jcr - 1 + ((ic + 1) - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (icols)),
                        ),
                    );
                    let w4_n = (1 + ((imax((irows), (icols)) - 1) * i32::abs((1)))).max(1);
                    let mut w4_ = vwin(
                        work,
                        ((irows + 1) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((icols) - 1) * i32::abs((1)))),
                    );
                    let w4_o = w4_.clone();
                    zgemv(
                        Trans::ConjugateTranspose,
                        irows,
                        icols,
                        cone,
                        &w2_,
                        lda,
                        work,
                        1,
                        czero,
                        &mut w4_,
                        1,
                    )?;
                    vput_(
                        work,
                        ((irows + 1) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((icols) - 1) * i32::abs((1)))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ = vwin(
                        work,
                        ((irows + 1) - 1),
                        i32::min(
                            work.len() as i32 - ((irows + 1) - 1),
                            i32::max(1, 1 + ((icols) - 1) * i32::abs((1))),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (lda).max(1),
                        (((a.len() as i32
                            - (jcr - 1 + ((ic + 1) - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w4_ = mwin(
                        a,
                        (jcr - 1 + ((ic + 1) - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (icols))),
                    );
                    let w4_o = w4_.clone();
                    zgerc(irows, icols, neg(tau), work, 1, &w2_, 1, &mut w4_, lda)?;
                    mput_(
                        a,
                        (jcr - 1 + ((ic + 1) - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (icols))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ld = (lda).max(1);
                    let w2_ = mwin(
                        a,
                        (1 - 1 + (jcr - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(
                            ((a.len() as i32 - (1 - 1 + (jcr - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (irows)),
                        ),
                    );
                    let w4_n = (1 + ((imax((n), (irows)) - 1) * i32::abs((1)))).max(1);
                    let mut w4_ = vwin(
                        work,
                        ((irows + 1) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                    );
                    let w4_o = w4_.clone();
                    zgemv(
                        Trans::NoTranspose,
                        n,
                        irows,
                        cone,
                        &w2_,
                        lda,
                        work,
                        1,
                        czero,
                        &mut w4_,
                        1,
                    )?;
                    vput_(
                        work,
                        ((irows + 1) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ = vwin(
                        work,
                        ((irows + 1) - 1),
                        i32::min(
                            work.len() as i32 - ((irows + 1) - 1),
                            i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (lda).max(1),
                        (((a.len() as i32 - (1 - 1 + (jcr - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w4_ = mwin(
                        a,
                        (1 - 1 + (jcr - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (irows))),
                    );
                    let w4_o = w4_.clone();
                    zgerc(
                        n,
                        irows,
                        neg((tau).conjugate()),
                        &w2_,
                        1,
                        work,
                        1,
                        &mut w4_,
                        lda,
                    )?;
                    mput_(
                        a,
                        (1 - 1 + (jcr - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (irows))),
                        &w4_,
                        &w4_o,
                    );
                }
                a[(jcr, ic)] = xnorms;
                {
                    let (w2_ld, w2_c) = (
                        (lda).max(1),
                        (((a.len() as i32
                            - ((jcr + 1) - 1 + (ic - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w2_ = mwin(
                        a,
                        ((jcr + 1) - 1 + (ic - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (1))),
                    );
                    let w2_o = w2_.clone();
                    zlaset(None, (irows - 1), 1, czero, czero, &mut w2_, lda);
                    mput_(
                        a,
                        ((jcr + 1) - 1 + (ic - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (1))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_n = (1 + (((icols + 1) - 1) * i32::abs((lda)))).max(1);
                    let mut w2_ = swin(
                        a,
                        (jcr - 1 + (ic - 1) * (a.get_shape()[0] as i32)),
                        (icols + 1),
                        lda,
                    );
                    let w2_o = w2_.clone();
                    zscal((icols + 1), alpha, &mut w2_, i32::signum(lda));
                    sput_(
                        a,
                        (jcr - 1 + (ic - 1) * (a.get_shape()[0] as i32)),
                        (icols + 1),
                        lda,
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        a,
                        (1 - 1 + (jcr - 1) * (a.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    zscal(n, (alpha).conjugate(), &mut w2_, 1);
                    vput_(
                        a,
                        (1 - 1 + (jcr - 1) * (a.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }

                jcr += st_;
            }
        }
    } else if (ku < (n - 1)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((ku + 1), (n - 1), 1);
            jcr = lo_;
            while (st_ > 0 && jcr <= hi_) || (st_ < 0 && jcr >= hi_) {
                ir = (jcr - ku);
                irows = ((n + ku) - jcr);
                icols = ((n + 1) - jcr);
                {
                    let w2_ = swin(
                        a,
                        (ir - 1 + (jcr - 1) * (a.get_shape()[0] as i32)),
                        icols,
                        lda,
                    );
                    zcopy(icols, &w2_, i32::signum(lda), work, 1);
                }
                xnorms = work[1_i32];
                {
                    let w2_n = (1 + (((icols) - 2) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        work,
                        (2 - 1),
                        i32::min(w2_n, i32::max(1, 1 + ((icols) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    zlarfg(icols, &mut xnorms, &mut w2_, 1, &mut tau);
                    vput_(
                        work,
                        (2 - 1),
                        i32::min(w2_n, i32::max(1, 1 + ((icols) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }
                tau = (tau).conjugate();
                work[1_i32] = cone;
                {
                    let w2_n = (1 + (((icols - 1) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        work,
                        (2 - 1),
                        i32::min(w2_n, i32::max(1, 1 + ((icols - 1) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    zlacgv((icols - 1), &mut w2_, 1);
                    vput_(
                        work,
                        (2 - 1),
                        i32::min(w2_n, i32::max(1, 1 + ((icols - 1) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }
                alpha = {
                    let r_ = zlarnd(5, iseed);
                    r_
                };
                {
                    let w2_ld = (lda).max(1);
                    let w2_ = mwin(
                        a,
                        ((ir + 1) - 1 + (jcr - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(
                            ((a.len() as i32
                                - ((ir + 1) - 1 + (jcr - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (icols)),
                        ),
                    );
                    let w4_n = (1 + ((imax((irows), (icols)) - 1) * i32::abs((1)))).max(1);
                    let mut w4_ = vwin(
                        work,
                        ((icols + 1) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((irows) - 1) * i32::abs((1)))),
                    );
                    let w4_o = w4_.clone();
                    zgemv(
                        Trans::NoTranspose,
                        irows,
                        icols,
                        cone,
                        &w2_,
                        lda,
                        work,
                        1,
                        czero,
                        &mut w4_,
                        1,
                    )?;
                    vput_(
                        work,
                        ((icols + 1) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((irows) - 1) * i32::abs((1)))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ = vwin(
                        work,
                        ((icols + 1) - 1),
                        i32::min(
                            work.len() as i32 - ((icols + 1) - 1),
                            i32::max(1, 1 + ((irows) - 1) * i32::abs((1))),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (lda).max(1),
                        (((a.len() as i32
                            - ((ir + 1) - 1 + (jcr - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w4_ = mwin(
                        a,
                        ((ir + 1) - 1 + (jcr - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (icols))),
                    );
                    let w4_o = w4_.clone();
                    zgerc(irows, icols, neg(tau), &w2_, 1, work, 1, &mut w4_, lda)?;
                    mput_(
                        a,
                        ((ir + 1) - 1 + (jcr - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (icols))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ld = (lda).max(1);
                    let w2_ = mwin(
                        a,
                        (jcr - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(
                            ((a.len() as i32 - (jcr - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (n)),
                        ),
                    );
                    let w4_n = (1 + ((imax((icols), (n)) - 1) * i32::abs((1)))).max(1);
                    let mut w4_ = vwin(
                        work,
                        ((icols + 1) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                    );
                    let w4_o = w4_.clone();
                    zgemv(
                        Trans::ConjugateTranspose,
                        icols,
                        n,
                        cone,
                        &w2_,
                        lda,
                        work,
                        1,
                        czero,
                        &mut w4_,
                        1,
                    )?;
                    vput_(
                        work,
                        ((icols + 1) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ = vwin(
                        work,
                        ((icols + 1) - 1),
                        i32::min(
                            work.len() as i32 - ((icols + 1) - 1),
                            i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (lda).max(1),
                        (((a.len() as i32 - (jcr - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w4_ = mwin(
                        a,
                        (jcr - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (n))),
                    );
                    let w4_o = w4_.clone();
                    zgerc(
                        icols,
                        n,
                        neg((tau).conjugate()),
                        work,
                        1,
                        &w2_,
                        1,
                        &mut w4_,
                        lda,
                    )?;
                    mput_(
                        a,
                        (jcr - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (n))),
                        &w4_,
                        &w4_o,
                    );
                }
                a[(ir, jcr)] = xnorms;
                {
                    let (w2_ld, w2_c) = (
                        (lda).max(1),
                        (((a.len() as i32
                            - (ir - 1 + ((jcr + 1) - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w2_ = mwin(
                        a,
                        (ir - 1 + ((jcr + 1) - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (icols - 1))),
                    );
                    let w2_o = w2_.clone();
                    zlaset(None, 1, (icols - 1), czero, czero, &mut w2_, lda);
                    mput_(
                        a,
                        (ir - 1 + ((jcr + 1) - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (icols - 1))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_n = (1 + (((irows + 1) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        a,
                        (ir - 1 + (jcr - 1) * (a.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((irows + 1) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    zscal((irows + 1), alpha, &mut w2_, 1);
                    vput_(
                        a,
                        (ir - 1 + (jcr - 1) * (a.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((irows + 1) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_n = (1 + (((n) - 1) * i32::abs((lda)))).max(1);
                    let mut w2_ = swin(a, (jcr - 1 + (1 - 1) * (a.get_shape()[0] as i32)), n, lda);
                    let w2_o = w2_.clone();
                    zscal(n, (alpha).conjugate(), &mut w2_, i32::signum(lda));
                    sput_(
                        a,
                        (jcr - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        n,
                        lda,
                        &w2_,
                        &w2_o,
                    );
                }

                jcr += st_;
            }
        }
    }
    if (anorm >= zero) {
        temp = {
            let w2_n = (tempa.len() as i32 - 0).max(1);
            let mut w2_ = vwin(tempa, 0, i32::min(w2_n, i32::max(1, i32::max((n), (n)))));
            let w2_o = w2_.clone();
            let r_ = zlange(Norm::Max, n, n, a, lda, &mut w2_);
            vput_(
                tempa,
                0,
                i32::min(w2_n, i32::max(1, i32::max((n), (n)))),
                &w2_,
                &w2_o,
            );
            r_
        };
        if (temp > zero) {
            ralpha = (anorm / temp);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            a,
                            (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        zdscal(n, ralpha, &mut w2_, 1);
                        vput_(
                            a,
                            (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                    }

                    j += st_;
                }
            }
        }
    }
    {
        return Ok(info);
    }

    Ok(info)
}
