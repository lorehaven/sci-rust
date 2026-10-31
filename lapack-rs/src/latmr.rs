//! Generates a random matrix with specified structure, sparsity, scaling and storage.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//!
//! SLATMR generates random matrices of various types for testing
//! LAPACK programs.
//!
//! SLATMR operates by applying the following sequence of
//! operations:
//!
//! Generate a matrix A with random entries of distribution DIST
//! which is symmetric if SYM='S', and nonsymmetric
//! if SYM='N'.
//!
//! Set the diagonal to D, where D may be input or
//! computed according to MODE, COND, DMAX and RSIGN
//! as described below.
//!
//! Grade the matrix, if desired, from the left and/or right
//! as specified by GRADE. The inputs DL, MODEL, CONDL, DR,
//! MODER and CONDR also determine the grading as described
//! below.
//!
//! Permute, if desired, the rows and/or columns as specified by
//! PIVTNG and IPIVOT.
//!
//! Set random entries to zero, if desired, to get a random sparse
//! matrix as specified by SPARSE.
//!
//! Make A a band matrix, if desired, by zeroing out the matrix
//! outside a band of lower bandwidth KL and upper bandwidth KU.
//!
//! Scale A, if desired, to have maximum entry ANORM.
//!
//! Pack the matrix if desired. Options specified by PACK are:
//! no packing
//! zero out upper half (if symmetric)
//! zero out lower half (if symmetric)
//! store the upper half columnwise (if symmetric or
//! square upper triangular)
//! store the lower half columnwise (if symmetric or
//! square lower triangular)
//! same as upper half rowwise if symmetric
//! store the lower triangle in banded format (if symmetric)
//! store the upper triangle in banded format (if symmetric)
//! store the entire matrix in banded format
//!
//! Note: If two calls to SLATMR differ only in the PACK parameter,
//! they will generate mathematically equivalent matrices.
//!
//! If two calls to SLATMR both have full bandwidth (KL = M-1
//! and KU = N-1), and differ only in the PIVTNG and PACK
//! parameters, then the matrices generated will differ only
//! in the order of the rows and/or columns, and otherwise
//! contain the same data. This consistency cannot be and
//! is not maintained with less than full bandwidth.
//!
//! # Arguments
//! - `m`: `[in]`
//!   Type: INTEGER
//!   Number of rows of A. Not modified.
//! - `n`: `[in]`
//!   Type: INTEGER
//!   Number of columns of A. Not modified.
//! - `dist`: `[in]`
//!   Type: CHARACTER*1
//!   On entry, DIST specifies the type of distribution to be used
//!   to generate a random matrix .
//!   'U' => UNIFORM( 0, 1 )  ( 'U' for uniform )
//!   'S' => UNIFORM( -1, 1 ) ( 'S' for symmetric )
//!   'N' => NORMAL( 0, 1 )   ( 'N' for normal )
//!   Not modified.
//! - `iseed`: `[in,out]`
//!   Type: INTEGER array, dimension (4)
//!   On entry ISEED specifies the seed of the random number
//!   generator. They should lie between 0 and 4095 inclusive,
//!   and ISEED(4) should be odd. The random number generator
//!   uses a linear congruential sequence limited to small
//!   integers, and so should produce machine independent
//!   random numbers. The values of ISEED are changed on
//!   exit, and can be used in the next call to SLATMR
//!   to continue the same random number sequence.
//!   Changed on exit.
//! - `sym`: `[in]`
//!   Type: CHARACTER*1
//!   If SYM='S' or 'H', generated matrix is symmetric.
//!   If SYM='N', generated matrix is nonsymmetric.
//!   Not modified.
//! - `d`: `[in]`
//!   Type: REAL array, dimension (min(M,N))
//!   On entry this array specifies the diagonal entries
//!   of the diagonal of A.  D may either be specified
//!   on entry, or set according to MODE and COND as described
//!   below. May be changed on exit if MODE is nonzero.
//! - `mode`: `[in]`
//!   Type: INTEGER
//!   On entry describes how D is to be used:
//!   MODE = 0 means use D as input
//!   MODE = 1 sets D(1)=1 and D(2:N)=1.0/COND
//!   MODE = 2 sets D(1:N-1)=1 and D(N)=1.0/COND
//!   MODE = 3 sets D(I)=COND**(-(I-1)/(N-1))
//!   MODE = 4 sets D(i)=1 - (i-1)/(N-1)*(1 - 1/COND)
//!   MODE = 5 sets D to random numbers in the range
//!   ( 1/COND , 1 ) such that their logarithms
//!   are uniformly distributed.
//!   MODE = 6 set D to random numbers from same distribution
//!   as the rest of the matrix.
//!   MODE < 0 has the same meaning as ABS(MODE), except that
//!   the order of the elements of D is reversed.
//!   Thus if MODE is positive, D has entries ranging from
//!   1 to 1/COND, if negative, from 1/COND to 1,
//!   Not modified.
//! - `cond`: `[in]`
//!   Type: REAL
//!   On entry, used as described under MODE above.
//!   If used, it must be >= 1. Not modified.
//! - `dmax`: `[in]`
//!   Type: REAL
//!   If MODE neither -6, 0 nor 6, the diagonal is scaled by
//!   DMAX / max(abs(D(i))), so that maximum absolute entry
//!   of diagonal is abs(DMAX). If DMAX is negative (or zero),
//!   diagonal will be scaled by a negative number (or zero).
//! - `rsign`: `[in]`
//!   Type: CHARACTER*1
//!   If MODE neither -6, 0 nor 6, specifies sign of diagonal
//!   as follows:
//!   'T' => diagonal entries are multiplied by 1 or -1
//!   with probability .5
//!   'F' => diagonal unchanged
//!   Not modified.
//! - `grade`: `[in]`
//!   Type: CHARACTER*1
//!   Specifies grading of matrix as follows:
//!   'N'  => no grading
//!   'L'  => matrix premultiplied by diag( DL )
//!   (only if matrix nonsymmetric)
//!   'R'  => matrix postmultiplied by diag( DR )
//!   (only if matrix nonsymmetric)
//!   'B'  => matrix premultiplied by diag( DL ) and
//!   postmultiplied by diag( DR )
//!   (only if matrix nonsymmetric)
//!   'S' or 'H'  => matrix premultiplied by diag( DL ) and
//!   postmultiplied by diag( DL )
//!   ('S' for symmetric, or 'H' for Hermitian)
//!   'E'  => matrix premultiplied by diag( DL ) and
//!   postmultiplied by inv( diag( DL ) )
//!   ( 'E' for eigenvalue invariance)
//!   (only if matrix nonsymmetric)
//!   Note: if GRADE='E', then M must equal N.
//!   Not modified.
//! - `dl`: `[in,out]`
//!   Type: REAL array, dimension (M)
//!   If MODEL=0, then on entry this array specifies the diagonal
//!   entries of a diagonal matrix used as described under GRADE
//!   above. If MODEL is not zero, then DL will be set according
//!   to MODEL and CONDL, analogous to the way D is set according
//!   to MODE and COND (except there is no DMAX parameter for DL).
//!   If GRADE='E', then DL cannot have zero entries.
//!   Not referenced if GRADE = 'N' or 'R'. Changed on exit.
//! - `model`: `[in]`
//!   Type: INTEGER
//!   This specifies how the diagonal array DL is to be computed,
//!   just as MODE specifies how D is to be computed.
//!   Not modified.
//! - `condl`: `[in]`
//!   Type: REAL
//!   When MODEL is not zero, this specifies the condition number
//!   of the computed DL.  Not modified.
//! - `dr`: `[in,out]`
//!   Type: REAL array, dimension (N)
//!   If MODER=0, then on entry this array specifies the diagonal
//!   entries of a diagonal matrix used as described under GRADE
//!   above. If MODER is not zero, then DR will be set according
//!   to MODER and CONDR, analogous to the way D is set according
//!   to MODE and COND (except there is no DMAX parameter for DR).
//!   Not referenced if GRADE = 'N', 'L', 'H', 'S' or 'E'.
//!   Changed on exit.
//! - `moder`: `[in]`
//!   Type: INTEGER
//!   This specifies how the diagonal array DR is to be computed,
//!   just as MODE specifies how D is to be computed.
//!   Not modified.
//! - `condr`: `[in]`
//!   Type: REAL
//!   When MODER is not zero, this specifies the condition number
//!   of the computed DR.  Not modified.
//! - `pivtng`: `[in]`
//!   Type: CHARACTER*1
//!   On entry specifies pivoting permutations as follows:
//!   'N' or ' ' => none.
//!   'L' => left or row pivoting (matrix must be nonsymmetric).
//!   'R' => right or column pivoting (matrix must be
//!   nonsymmetric).
//!   'B' or 'F' => both or full pivoting, i.e., on both sides.
//!   In this case, M must equal N
//!   If two calls to SLATMR both have full bandwidth (KL = M-1
//!   and KU = N-1), and differ only in the PIVTNG and PACK
//!   parameters, then the matrices generated will differ only
//!   in the order of the rows and/or columns, and otherwise
//!   contain the same data. This consistency cannot be
//!   maintained with less than full bandwidth.
//! - `ipivot`: `[in]`
//!   Type: INTEGER array, dimension (N or M)
//!   This array specifies the permutation used.  After the
//!   basic matrix is generated, the rows, columns, or both
//!   are permuted.   If, say, row pivoting is selected, SLATMR
//!   starts with the *last* row and interchanges the M-th and
//!   IPIVOT(M)-th rows, then moves to the next-to-last row,
//!   interchanging the (M-1)-th and the IPIVOT(M-1)-th rows,
//!   and so on.  In terms of "2-cycles", the permutation is
//!   (1 IPIVOT(1)) (2 IPIVOT(2)) ... (M IPIVOT(M))
//!   where the rightmost cycle is applied first.  This is the
//!   *inverse* of the effect of pivoting in LINPACK.  The idea
//!   is that factoring (with pivoting) an identity matrix
//!   which has been inverse-pivoted in this way should
//!   result in a pivot vector identical to IPIVOT.
//!   Not referenced if PIVTNG = 'N'. Not modified.
//! - `kl`: `[in]`
//!   Type: INTEGER
//!   On entry specifies the lower bandwidth of the  matrix. For
//!   example, KL=0 implies upper triangular, KL=1 implies upper
//!   Hessenberg, and KL at least M-1 implies the matrix is not
//!   banded. Must equal KU if matrix is symmetric.
//!   Not modified.
//! - `ku`: `[in]`
//!   Type: INTEGER
//!   On entry specifies the upper bandwidth of the  matrix. For
//!   example, KU=0 implies lower triangular, KU=1 implies lower
//!   Hessenberg, and KU at least N-1 implies the matrix is not
//!   banded. Must equal KL if matrix is symmetric.
//!   Not modified.
//! - `sparse`: `[in]`
//!   Type: REAL
//!   On entry specifies the sparsity of the matrix if a sparse
//!   matrix is to be generated. SPARSE should lie between
//!   0 and 1. To generate a sparse matrix, for each matrix entry
//!   a uniform ( 0, 1 ) random number x is generated and
//!   compared to SPARSE; if x is larger the matrix entry
//!   is unchanged and if x is smaller the entry is set
//!   to zero. Thus on the average a fraction SPARSE of the
//!   entries will be set to zero.
//!   Not modified.
//! - `anorm`: `[in]`
//!   Type: REAL
//!   On entry specifies maximum entry of output matrix
//!   (output matrix will by multiplied by a constant so that
//!   its largest absolute entry equal ANORM)
//!   if ANORM is nonnegative. If ANORM is negative no scaling
//!   is done. Not modified.
//! - `pack`: `[in]`
//!   Type: CHARACTER*1
//!   On entry specifies packing of matrix as follows:
//!   'N' => no packing
//!   'U' => zero out all subdiagonal entries (if symmetric)
//!   'L' => zero out all superdiagonal entries (if symmetric)
//!   'C' => store the upper triangle columnwise
//!   (only if matrix symmetric or square upper triangular)
//!   'R' => store the lower triangle columnwise
//!   (only if matrix symmetric or square lower triangular)
//!   (same as upper half rowwise if symmetric)
//!   'B' => store the lower triangle in band storage scheme
//!   (only if matrix symmetric)
//!   'Q' => store the upper triangle in band storage scheme
//!   (only if matrix symmetric)
//!   'Z' => store the entire matrix in band storage scheme
//!   (pivoting can be provided for by using this
//!   option to store A in the trailing rows of
//!   the allocated storage)
//!   Using these options, the various LAPACK packed and banded
//!   storage schemes can be obtained:
//!   GB               - use 'Z'
//!   PB, SB or TB     - use 'B' or 'Q'
//!   PP, SP or TP     - use 'C' or 'R'
//!   If two calls to SLATMR differ only in the PACK parameter,
//!   they will generate mathematically equivalent matrices.
//!   Not modified.
//! - `a`: `[in,out]`
//!   Type: REAL array, dimension (LDA,N)
//!   On exit A is the desired test matrix. Only those
//!   entries of A which are significant on output
//!   will be referenced (even if A is in packed or band
//!   storage format). The 'unoccupied corners' of A in
//!   band format will be zeroed out.
//! - `lda`: `[in]`
//!   Type: INTEGER
//!   on entry LDA specifies the first dimension of A as
//!   declared in the calling program.
//!   If PACK='N', 'U' or 'L', LDA must be at least max ( 1, M ).
//!   If PACK='C' or 'R', LDA must be at least 1.
//!   If PACK='B', or 'Q', LDA must be MIN ( KU+1, N )
//!   If PACK='Z', LDA must be at least KUU+KLL+1, where
//!   KUU = MIN ( KU, N-1 ) and KLL = MIN ( KL, M-1 )
//!   Not modified.
//! - `iwork`: `[out]`
//!   Type: INTEGER array, dimension ( N or M)
//!   Workspace. Not referenced if PIVTNG = 'N'. Changed on exit.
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

use crate::blas::lsame::lsame;
use crate::blas::scal::{csscal, dscal, sscal, zdscal};
use crate::error::{LapackError, Result};
use crate::helpers::win::{mput_, mwin, orm_query, vput_, vwin};
use crate::ilaenv::ilaenv;
use crate::lamch::MachineParam;
use crate::langb::{clangb, dlangb, slangb, zlangb};
use crate::lange::{clange, dlange, slange, zlange};
use crate::lansb::{clansb, dlansb, slansb, zlansb};
use crate::lansp::{clansp, dlansp, slansp, zlansp};
use crate::lansy::{clansy, dlansy, slansy, zlansy};
use crate::latm1::{clatm1, dlatm1, slatm1, zlatm1};
use crate::latm2::{clatm2, dlatm2, slatm2, zlatm2};
use crate::latm3::{clatm3, dlatm3, slatm3, zlatm3};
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

/// Real Single Precision implementation of `slatmr`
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
pub fn slatmr(
    m: i32,
    n: i32,
    dist: char,
    mut iseed: &mut Fa<i32>,
    sym: char,
    mut d: &mut Fa<f32>,
    mode: i32,
    cond: f32,
    dmax: f32,
    rsign: char,
    grade: char,
    mut dl: &mut Fa<f32>,
    model: i32,
    condl: f32,
    mut dr: &mut Fa<f32>,
    moder: i32,
    condr: f32,
    pivtng: char,
    ipivot: &Fa<i32>,
    kl: i32,
    ku: i32,
    sparse: f32,
    anorm: f32,
    pack: char,
    mut a: &mut Fa<f32>,
    lda: i32,
    mut iwork: &mut Fa<i32>,
) -> Result<i32> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut badpvt: bool = false;
    let mut dzero: bool = false;
    let mut fulbnd: bool = false;
    let mut i: i32 = 0;
    let mut idist: i32 = 0;
    let mut igrade: i32 = 0;
    let mut iisub: i32 = 0;
    let mut ipack: i32 = 0;
    let mut ipvtng: i32 = 0;
    let mut irsign: i32 = 0;
    let mut isub: i32 = 0;
    let mut isym: i32 = 0;
    let mut j: i32 = 0;
    let mut jjsub: i32 = 0;
    let mut jsub: i32 = 0;
    let mut k: i32 = 0;
    let mut kll: i32 = 0;
    let mut kuu: i32 = 0;
    let mut mnmin: i32 = 0;
    let mut mnsub: i32 = 0;
    let mut mxsub: i32 = 0;
    let mut npvts: i32 = 0;
    let mut alpha: f32 = zero;
    let mut onorm: f32 = zero;
    let mut temp: f32 = zero;
    let mut tempa_s: Fa<f32> = FortranArray::new(&vec![zero; (1) as usize], &[(1) as usize]);
    let tempa = &mut tempa_s;
    info = 0;
    if ((m == 0) || (n == 0)) {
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
    if lsame(sym, 'S') {
        isym = 0;
    } else if lsame(sym, 'N') {
        isym = 1;
    } else if lsame(sym, 'H') {
        isym = 0;
    } else {
        isym = -(1);
    }
    if lsame(rsign, 'F') {
        irsign = 0;
    } else if lsame(rsign, 'T') {
        irsign = 1;
    } else {
        irsign = -(1);
    }
    if lsame(pivtng, 'N') {
        ipvtng = 0;
    } else if lsame(pivtng, ' ') {
        ipvtng = 0;
    } else if lsame(pivtng, 'L') {
        ipvtng = 1;
        npvts = m;
    } else if lsame(pivtng, 'R') {
        ipvtng = 2;
        npvts = n;
    } else if lsame(pivtng, 'B') {
        ipvtng = 3;
        npvts = imin(n, m);
    } else if lsame(pivtng, 'F') {
        ipvtng = 3;
        npvts = imin(n, m);
    } else {
        ipvtng = -(1);
    }
    if lsame(grade, 'N') {
        igrade = 0;
    } else if lsame(grade, 'L') {
        igrade = 1;
    } else if lsame(grade, 'R') {
        igrade = 2;
    } else if lsame(grade, 'B') {
        igrade = 3;
    } else if lsame(grade, 'E') {
        igrade = 4;
    } else if (lsame(grade, 'H') || lsame(grade, 'S')) {
        igrade = 5;
    } else {
        igrade = -(1);
    }
    if lsame(pack, 'N') {
        ipack = 0;
    } else if lsame(pack, 'U') {
        ipack = 1;
    } else if lsame(pack, 'L') {
        ipack = 2;
    } else if lsame(pack, 'C') {
        ipack = 3;
    } else if lsame(pack, 'R') {
        ipack = 4;
    } else if lsame(pack, 'B') {
        ipack = 5;
    } else if lsame(pack, 'Q') {
        ipack = 6;
    } else if lsame(pack, 'Z') {
        ipack = 7;
    } else {
        ipack = -(1);
    }
    mnmin = imin(m, n);
    kll = imin(kl, (m - 1));
    kuu = imin(ku, (n - 1));
    dzero = false;
    if ((igrade == 4) && (model == 0)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (dl[i] == zero) {
                    dzero = true;
                }

                i += st_;
            }
        }
    }
    badpvt = false;
    if (ipvtng > 0) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, npvts, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if ((ipivot[j] <= 0) || (ipivot[j] > npvts)) {
                    badpvt = true;
                }

                j += st_;
            }
        }
    }
    if (m < 0) {
        info = -(1);
    } else if ((m != n) && (isym == 0)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (idist == -(1)) {
        info = -(3);
    } else if (isym == -(1)) {
        info = -(5);
    } else if ((mode < -(6)) || (mode > 6)) {
        info = -(7);
    } else if ((((mode != -(6)) && (mode != 0)) && (mode != 6)) && (cond < one)) {
        info = -(8);
    } else if ((((mode != -(6)) && (mode != 0)) && (mode != 6)) && (irsign == -(1))) {
        info = -(10);
    } else if (((igrade == -(1)) || ((igrade == 4) && (m != n)))
        || (((igrade >= 1) && (igrade <= 4)) && (isym == 0)))
    {
        info = -(11);
    } else if ((igrade == 4) && dzero) {
        info = -(12);
    } else if (((((igrade == 1) || (igrade == 3)) || (igrade == 4)) || (igrade == 5))
        && ((model < -(6)) || (model > 6)))
    {
        info = -(13);
    } else if ((((((igrade == 1) || (igrade == 3)) || (igrade == 4)) || (igrade == 5))
        && (((model != -(6)) && (model != 0)) && (model != 6)))
        && (condl < one))
    {
        info = -(14);
    } else if (((igrade == 2) || (igrade == 3)) && ((moder < -(6)) || (moder > 6))) {
        info = -(16);
    } else if ((((igrade == 2) || (igrade == 3))
        && (((moder != -(6)) && (moder != 0)) && (moder != 6)))
        && (condr < one))
    {
        info = -(17);
    } else if (((ipvtng == -(1)) || ((ipvtng == 3) && (m != n)))
        || (((ipvtng == 1) || (ipvtng == 2)) && (isym == 0)))
    {
        info = -(18);
    } else if ((ipvtng != 0) && badpvt) {
        info = -(19);
    } else if (kl < 0) {
        info = -(20);
    } else if ((ku < 0) || ((isym == 0) && (kl != ku))) {
        info = -(21);
    } else if ((sparse < zero) || (sparse > one)) {
        info = -(22);
    } else if ((((ipack == -(1))
        || (((((ipack == 1) || (ipack == 2)) || (ipack == 5)) || (ipack == 6)) && (isym == 1)))
        || (((ipack == 3) && (isym == 1)) && ((kl != 0) || (m != n))))
        || (((ipack == 4) && (isym == 1)) && ((ku != 0) || (m != n))))
    {
        info = -(24);
    } else if (((((((ipack == 0) || (ipack == 1)) || (ipack == 2)) && (lda < imax(1, m)))
        || (((ipack == 3) || (ipack == 4)) && (lda < 1)))
        || (((ipack == 5) || (ipack == 6)) && (lda < (kuu + 1))))
        || ((ipack == 7) && (lda < ((kll + kuu) + 1))))
    {
        info = -(26);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(info);
        }
    }
    fulbnd = false;
    if ((kuu == (n - 1)) && (kll == (m - 1))) {
        fulbnd = true;
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, 4, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            iseed[i] = (i32::abs(iseed[i]) % 4096);

            i += st_;
        }
    }
    iseed[4_i32] = ((2 * (iseed[4_i32] / 2)) + 1);
    {
        slatm1(mode, cond, irsign, idist, iseed, d, mnmin)?;
        info = 0;
    }
    if (info != 0) {
        info = 1;
        {
            return Ok(info);
        }
    }
    if (((mode != 0) && (mode != -(6))) && (mode != 6)) {
        temp = (d[1_i32]).abs();
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, mnmin, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                temp = fmax(temp, (d[i]).abs());

                i += st_;
            }
        }
        if ((temp == zero) && (dmax != zero)) {
            info = 2;
            {
                return Ok(info);
            }
        }
        if (temp != zero) {
            alpha = (dmax / temp);
        } else {
            alpha = one;
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, mnmin, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                d[i] = (alpha * d[i]);

                i += st_;
            }
        }
    }
    if ((((igrade == 1) || (igrade == 3)) || (igrade == 4)) || (igrade == 5)) {
        {
            slatm1(model, condl, 0, idist, iseed, dl, m)?;
            info = 0;
        }
        if (info != 0) {
            info = 3;
            {
                return Ok(info);
            }
        }
    }
    if ((igrade == 2) || (igrade == 3)) {
        {
            slatm1(moder, condr, 0, idist, iseed, dr, n)?;
            info = 0;
        }
        if (info != 0) {
            info = 4;
            {
                return Ok(info);
            }
        }
    }
    if (ipvtng > 0) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, npvts, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                iwork[i] = i;

                i += st_;
            }
        }
        if fulbnd {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, npvts, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    k = ipivot[i];
                    j = iwork[i];
                    iwork[i] = iwork[k];
                    iwork[k] = j;

                    i += st_;
                }
            }
        } else {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (npvts, 1, -(1));
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    k = ipivot[i];
                    j = iwork[i];
                    iwork[i] = iwork[k];
                    iwork[k] = j;

                    i += st_;
                }
            }
        }
    }
    if fulbnd {
        if (ipack == 0) {
            if (isym == 0) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                temp = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = slatm3(
                                        m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                        igrade, dl, dr, ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };
                                a[(isub, jsub)] = temp;
                                a[(jsub, isub)] = temp;

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            } else if (isym == 1) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                temp = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = slatm3(
                                        m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                        igrade, dl, dr, ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };
                                a[(isub, jsub)] = temp;

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            }
        } else if (ipack == 1) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            temp = {
                                let w2_ = vwin(
                                    iwork,
                                    0,
                                    i32::min(
                                        iwork.len() as i32 - 0,
                                        i32::max(1, i32::max((m), (n))),
                                    ),
                                );
                                let r_ = slatm3(
                                    m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                    igrade, dl, dr, ipvtng, &w2_, sparse,
                                )?;
                                r_
                            };
                            mnsub = imin(isub, jsub);
                            mxsub = imax(isub, jsub);
                            a[(mnsub, mxsub)] = temp;
                            if (mnsub != mxsub) {
                                a[(mxsub, mnsub)] = zero;
                            }

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 2) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            temp = {
                                let w2_ = vwin(
                                    iwork,
                                    0,
                                    i32::min(
                                        iwork.len() as i32 - 0,
                                        i32::max(1, i32::max((m), (n))),
                                    ),
                                );
                                let r_ = slatm3(
                                    m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                    igrade, dl, dr, ipvtng, &w2_, sparse,
                                )?;
                                r_
                            };
                            mnsub = imin(isub, jsub);
                            mxsub = imax(isub, jsub);
                            a[(mxsub, mnsub)] = temp;
                            if (mnsub != mxsub) {
                                a[(mnsub, mxsub)] = zero;
                            }

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 3) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            temp = {
                                let w2_ = vwin(
                                    iwork,
                                    0,
                                    i32::min(
                                        iwork.len() as i32 - 0,
                                        i32::max(1, i32::max((m), (n))),
                                    ),
                                );
                                let r_ = slatm3(
                                    m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                    igrade, dl, dr, ipvtng, &w2_, sparse,
                                )?;
                                r_
                            };
                            mnsub = imin(isub, jsub);
                            mxsub = imax(isub, jsub);
                            k = (((mxsub * (mxsub - 1)) / 2) + mnsub);
                            jjsub = (((k - 1) / lda) + 1);
                            iisub = (k - (lda * (jjsub - 1)));
                            a[(iisub, jjsub)] = temp;

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 4) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            temp = {
                                let w2_ = vwin(
                                    iwork,
                                    0,
                                    i32::min(
                                        iwork.len() as i32 - 0,
                                        i32::max(1, i32::max((m), (n))),
                                    ),
                                );
                                let r_ = slatm3(
                                    m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                    igrade, dl, dr, ipvtng, &w2_, sparse,
                                )?;
                                r_
                            };
                            mnsub = imin(isub, jsub);
                            mxsub = imax(isub, jsub);
                            if (mnsub == 1) {
                                k = mxsub;
                            } else {
                                k = ((((((n * (n + 1)) / 2)
                                    - ((((n - mnsub) + 1) * ((n - mnsub) + 2)) / 2))
                                    + mxsub)
                                    - mnsub)
                                    + 1);
                            }
                            jjsub = (((k - 1) / lda) + 1);
                            iisub = (k - (lda * (jjsub - 1)));
                            a[(iisub, jjsub)] = temp;

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 5) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((j - kuu), j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            if (i < 1) {
                                a[(((j - i) + 1), (i + n))] = zero;
                            } else {
                                temp = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = slatm3(
                                        m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                        igrade, dl, dr, ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };
                                mnsub = imin(isub, jsub);
                                mxsub = imax(isub, jsub);
                                a[(((mxsub - mnsub) + 1), mnsub)] = temp;
                            }

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 6) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((j - kuu), j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            temp = {
                                let w2_ = vwin(
                                    iwork,
                                    0,
                                    i32::min(
                                        iwork.len() as i32 - 0,
                                        i32::max(1, i32::max((m), (n))),
                                    ),
                                );
                                let r_ = slatm3(
                                    m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                    igrade, dl, dr, ipvtng, &w2_, sparse,
                                )?;
                                r_
                            };
                            mnsub = imin(isub, jsub);
                            mxsub = imax(isub, jsub);
                            a[((((mnsub - mxsub) + kuu) + 1), mxsub)] = temp;

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 7) {
            if (isym == 0) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((j - kuu), j, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                temp = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = slatm3(
                                        m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                        igrade, dl, dr, ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };
                                mnsub = imin(isub, jsub);
                                mxsub = imax(isub, jsub);
                                a[((((mnsub - mxsub) + kuu) + 1), mxsub)] = temp;
                                if (i < 1) {
                                    a[((((j - i) + 1) + kuu), (i + n))] = zero;
                                }
                                if ((i >= 1) && (mnsub != mxsub)) {
                                    a[((((mxsub - mnsub) + 1) + kuu), mnsub)] = temp;
                                }

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            } else if (isym == 1) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((j - kuu), (j + kll), 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                temp = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = slatm3(
                                        m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                        igrade, dl, dr, ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };
                                a[((((isub - jsub) + kuu) + 1), jsub)] = temp;

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            }
        }
    } else {
        if (ipack == 0) {
            if (isym == 0) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                a[(i, j)] = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = slatm2(
                                        m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr,
                                        ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };
                                a[(j, i)] = a[(i, j)];

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            } else if (isym == 1) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                a[(i, j)] = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = slatm2(
                                        m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr,
                                        ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            }
        } else if (ipack == 1) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            a[(i, j)] = {
                                let w2_ = vwin(
                                    iwork,
                                    0,
                                    i32::min(
                                        iwork.len() as i32 - 0,
                                        i32::max(1, i32::max((m), (n))),
                                    ),
                                );
                                let r_ = slatm2(
                                    m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr, ipvtng,
                                    &w2_, sparse,
                                )?;
                                r_
                            };
                            if (i != j) {
                                a[(j, i)] = zero;
                            }

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 2) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            a[(j, i)] = {
                                let w2_ = vwin(
                                    iwork,
                                    0,
                                    i32::min(
                                        iwork.len() as i32 - 0,
                                        i32::max(1, i32::max((m), (n))),
                                    ),
                                );
                                let r_ = slatm2(
                                    m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr, ipvtng,
                                    &w2_, sparse,
                                )?;
                                r_
                            };
                            if (i != j) {
                                a[(i, j)] = zero;
                            }

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 3) {
            isub = 0;
            jsub = 1;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            isub = (isub + 1);
                            if (isub > lda) {
                                isub = 1;
                                jsub = (jsub + 1);
                            }
                            a[(isub, jsub)] = {
                                let w2_ = vwin(
                                    iwork,
                                    0,
                                    i32::min(
                                        iwork.len() as i32 - 0,
                                        i32::max(1, i32::max((m), (n))),
                                    ),
                                );
                                let r_ = slatm2(
                                    m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr, ipvtng,
                                    &w2_, sparse,
                                )?;
                                r_
                            };

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 4) {
            if (isym == 0) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                if (i == 1) {
                                    k = j;
                                } else {
                                    k = ((((((n * (n + 1)) / 2)
                                        - ((((n - i) + 1) * ((n - i) + 2)) / 2))
                                        + j)
                                        - i)
                                        + 1);
                                }
                                jsub = (((k - 1) / lda) + 1);
                                isub = (k - (lda * (jsub - 1)));
                                a[(isub, jsub)] = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = slatm2(
                                        m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr,
                                        ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            } else {
                isub = 0;
                jsub = 1;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (j, m, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                isub = (isub + 1);
                                if (isub > lda) {
                                    isub = 1;
                                    jsub = (jsub + 1);
                                }
                                a[(isub, jsub)] = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = slatm2(
                                        m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr,
                                        ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            }
        } else if (ipack == 5) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((j - kuu), j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            if (i < 1) {
                                a[(((j - i) + 1), (i + n))] = zero;
                            } else {
                                a[(((j - i) + 1), i)] = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = slatm2(
                                        m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr,
                                        ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };
                            }

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 6) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((j - kuu), j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            a[((((i - j) + kuu) + 1), j)] = {
                                let w2_ = vwin(
                                    iwork,
                                    0,
                                    i32::min(
                                        iwork.len() as i32 - 0,
                                        i32::max(1, i32::max((m), (n))),
                                    ),
                                );
                                let r_ = slatm2(
                                    m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr, ipvtng,
                                    &w2_, sparse,
                                )?;
                                r_
                            };

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 7) {
            if (isym == 0) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((j - kuu), j, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                a[((((i - j) + kuu) + 1), j)] = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = slatm2(
                                        m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr,
                                        ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };
                                if (i < 1) {
                                    a[((((j - i) + 1) + kuu), (i + n))] = zero;
                                }
                                if ((i >= 1) && (i != j)) {
                                    a[((((j - i) + 1) + kuu), i)] = a[((((i - j) + kuu) + 1), j)];
                                }

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            } else if (isym == 1) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((j - kuu), (j + kll), 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                a[((((i - j) + kuu) + 1), j)] = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = slatm2(
                                        m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr,
                                        ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            }
        }
    }
    if (ipack == 0) {
        onorm = {
            let w2_n = (tempa.len() as i32 - 0).max(1);
            let mut w2_ = vwin(tempa, 0, i32::min(w2_n, i32::max(1, i32::max((m), (n)))));
            let w2_o = w2_.clone();
            let r_ = slange(Norm::Max, m, n, a, lda, &mut w2_);
            vput_(
                tempa,
                0,
                i32::min(w2_n, i32::max(1, i32::max((m), (n)))),
                &w2_,
                &w2_o,
            );
            r_
        };
    } else if (ipack == 1) {
        onorm = {
            let w2_n = (tempa.len() as i32 - 0).max(1);
            let mut w2_ = vwin(tempa, 0, i32::min(w2_n, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let r_ = slansy(Norm::Max, Uplo::Upper, n, a, lda, &mut w2_);
            vput_(tempa, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
            r_
        };
    } else if (ipack == 2) {
        onorm = {
            let w2_n = (tempa.len() as i32 - 0).max(1);
            let mut w2_ = vwin(tempa, 0, i32::min(w2_n, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let r_ = slansy(Norm::Max, Uplo::Lower, n, a, lda, &mut w2_);
            vput_(tempa, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
            r_
        };
    } else if (ipack == 3) {
        onorm = {
            let w2_ = vwin(
                a,
                0,
                i32::min(a.len() as i32 - 0, i32::max(1, (n) * ((n) + 1) / 2)),
            );
            let w4_n = (tempa.len() as i32 - 0).max(1);
            let mut w4_ = vwin(tempa, 0, i32::min(w4_n, i32::max(1, (n))));
            let w4_o = w4_.clone();
            let r_ = slansp(Norm::Max, Uplo::Upper, n, &w2_, &mut w4_);
            vput_(tempa, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
            r_
        };
    } else if (ipack == 4) {
        onorm = {
            let w2_ = vwin(
                a,
                0,
                i32::min(a.len() as i32 - 0, i32::max(1, (n) * ((n) + 1) / 2)),
            );
            let w4_n = (tempa.len() as i32 - 0).max(1);
            let mut w4_ = vwin(tempa, 0, i32::min(w4_n, i32::max(1, (n))));
            let w4_o = w4_.clone();
            let r_ = slansp(Norm::Max, Uplo::Lower, n, &w2_, &mut w4_);
            vput_(tempa, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
            r_
        };
    } else if (ipack == 5) {
        onorm = {
            let w2_n = (tempa.len() as i32 - 0).max(1);
            let mut w2_ = vwin(tempa, 0, i32::min(w2_n, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let r_ = slansb(Norm::Max, Uplo::Lower, n, kll, a, lda, &mut w2_);
            vput_(tempa, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
            r_
        };
    } else if (ipack == 6) {
        onorm = {
            let w2_n = (tempa.len() as i32 - 0).max(1);
            let mut w2_ = vwin(tempa, 0, i32::min(w2_n, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let r_ = slansb(Norm::Max, Uplo::Upper, n, kuu, a, lda, &mut w2_);
            vput_(tempa, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
            r_
        };
    } else if (ipack == 7) {
        onorm = {
            let w2_n = (tempa.len() as i32 - 0).max(1);
            let mut w2_ = vwin(tempa, 0, i32::min(w2_n, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let r_ = slangb(Norm::Max, n, kll, kuu, a, lda, &mut w2_);
            vput_(tempa, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
            r_
        };
    }
    if (anorm >= zero) {
        if ((anorm > zero) && (onorm == zero)) {
            info = 5;
            {
                return Ok(info);
            }
        } else if (((anorm > one) && (onorm < one)) || ((anorm < one) && (onorm > one))) {
            if (ipack <= 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            );
                            let w2_o = w2_.clone();
                            sscal(m, (one / onorm), &mut w2_, 1);
                            vput_(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                                &w2_,
                                &w2_o,
                            );
                        }
                        {
                            let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            );
                            let w2_o = w2_.clone();
                            sscal(m, anorm, &mut w2_, 1);
                            vput_(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                                &w2_,
                                &w2_o,
                            );
                        }

                        j += st_;
                    }
                }
            } else if ((ipack == 3) || (ipack == 4)) {
                {
                    let w2_n = (1 + ((((n * (n + 1)) / 2) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        a,
                        0,
                        i32::min(
                            w2_n,
                            i32::max(1, 1 + (((n * (n + 1)) / 2) - 1) * i32::abs((1))),
                        ),
                    );
                    let w2_o = w2_.clone();
                    sscal(((n * (n + 1)) / 2), (one / onorm), &mut w2_, 1);
                    vput_(
                        a,
                        0,
                        i32::min(
                            w2_n,
                            i32::max(1, 1 + (((n * (n + 1)) / 2) - 1) * i32::abs((1))),
                        ),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_n = (1 + ((((n * (n + 1)) / 2) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        a,
                        0,
                        i32::min(
                            w2_n,
                            i32::max(1, 1 + (((n * (n + 1)) / 2) - 1) * i32::abs((1))),
                        ),
                    );
                    let w2_o = w2_.clone();
                    sscal(((n * (n + 1)) / 2), anorm, &mut w2_, 1);
                    vput_(
                        a,
                        0,
                        i32::min(
                            w2_n,
                            i32::max(1, 1 + (((n * (n + 1)) / 2) - 1) * i32::abs((1))),
                        ),
                        &w2_,
                        &w2_o,
                    );
                }
            } else if (ipack >= 5) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let w2_n = (1 + ((((kll + kuu) + 1) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((kll + kuu) + 1) - 1) * i32::abs((1))),
                                ),
                            );
                            let w2_o = w2_.clone();
                            sscal(((kll + kuu) + 1), (one / onorm), &mut w2_, 1);
                            vput_(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((kll + kuu) + 1) - 1) * i32::abs((1))),
                                ),
                                &w2_,
                                &w2_o,
                            );
                        }
                        {
                            let w2_n = (1 + ((((kll + kuu) + 1) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((kll + kuu) + 1) - 1) * i32::abs((1))),
                                ),
                            );
                            let w2_o = w2_.clone();
                            sscal(((kll + kuu) + 1), anorm, &mut w2_, 1);
                            vput_(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((kll + kuu) + 1) - 1) * i32::abs((1))),
                                ),
                                &w2_,
                                &w2_o,
                            );
                        }

                        j += st_;
                    }
                }
            }
        } else {
            if (ipack <= 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            );
                            let w2_o = w2_.clone();
                            sscal(m, (anorm / onorm), &mut w2_, 1);
                            vput_(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                                &w2_,
                                &w2_o,
                            );
                        }

                        j += st_;
                    }
                }
            } else if ((ipack == 3) || (ipack == 4)) {
                {
                    let w2_n = (1 + ((((n * (n + 1)) / 2) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        a,
                        0,
                        i32::min(
                            w2_n,
                            i32::max(1, 1 + (((n * (n + 1)) / 2) - 1) * i32::abs((1))),
                        ),
                    );
                    let w2_o = w2_.clone();
                    sscal(((n * (n + 1)) / 2), (anorm / onorm), &mut w2_, 1);
                    vput_(
                        a,
                        0,
                        i32::min(
                            w2_n,
                            i32::max(1, 1 + (((n * (n + 1)) / 2) - 1) * i32::abs((1))),
                        ),
                        &w2_,
                        &w2_o,
                    );
                }
            } else if (ipack >= 5) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let w2_n = (1 + ((((kll + kuu) + 1) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((kll + kuu) + 1) - 1) * i32::abs((1))),
                                ),
                            );
                            let w2_o = w2_.clone();
                            sscal(((kll + kuu) + 1), (anorm / onorm), &mut w2_, 1);
                            vput_(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((kll + kuu) + 1) - 1) * i32::abs((1))),
                                ),
                                &w2_,
                                &w2_o,
                            );
                        }

                        j += st_;
                    }
                }
            }
        }
    }

    Ok(info)
}

/// Real Double Precision implementation of `dlatmr`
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
pub fn dlatmr(
    m: i32,
    n: i32,
    dist: char,
    mut iseed: &mut Fa<i32>,
    sym: char,
    mut d: &mut Fa<f64>,
    mode: i32,
    cond: f64,
    dmax: f64,
    rsign: char,
    grade: char,
    mut dl: &mut Fa<f64>,
    model: i32,
    condl: f64,
    mut dr: &mut Fa<f64>,
    moder: i32,
    condr: f64,
    pivtng: char,
    ipivot: &Fa<i32>,
    kl: i32,
    ku: i32,
    sparse: f64,
    anorm: f64,
    pack: char,
    mut a: &mut Fa<f64>,
    lda: i32,
    mut iwork: &mut Fa<i32>,
) -> Result<i32> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut badpvt: bool = false;
    let mut dzero: bool = false;
    let mut fulbnd: bool = false;
    let mut i: i32 = 0;
    let mut idist: i32 = 0;
    let mut igrade: i32 = 0;
    let mut iisub: i32 = 0;
    let mut ipack: i32 = 0;
    let mut ipvtng: i32 = 0;
    let mut irsign: i32 = 0;
    let mut isub: i32 = 0;
    let mut isym: i32 = 0;
    let mut j: i32 = 0;
    let mut jjsub: i32 = 0;
    let mut jsub: i32 = 0;
    let mut k: i32 = 0;
    let mut kll: i32 = 0;
    let mut kuu: i32 = 0;
    let mut mnmin: i32 = 0;
    let mut mnsub: i32 = 0;
    let mut mxsub: i32 = 0;
    let mut npvts: i32 = 0;
    let mut alpha: f64 = zero;
    let mut onorm: f64 = zero;
    let mut temp: f64 = zero;
    let mut tempa_s: Fa<f64> = FortranArray::new(&vec![zero; (1) as usize], &[(1) as usize]);
    let tempa = &mut tempa_s;
    info = 0;
    if ((m == 0) || (n == 0)) {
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
    if lsame(sym, 'S') {
        isym = 0;
    } else if lsame(sym, 'N') {
        isym = 1;
    } else if lsame(sym, 'H') {
        isym = 0;
    } else {
        isym = -(1);
    }
    if lsame(rsign, 'F') {
        irsign = 0;
    } else if lsame(rsign, 'T') {
        irsign = 1;
    } else {
        irsign = -(1);
    }
    if lsame(pivtng, 'N') {
        ipvtng = 0;
    } else if lsame(pivtng, ' ') {
        ipvtng = 0;
    } else if lsame(pivtng, 'L') {
        ipvtng = 1;
        npvts = m;
    } else if lsame(pivtng, 'R') {
        ipvtng = 2;
        npvts = n;
    } else if lsame(pivtng, 'B') {
        ipvtng = 3;
        npvts = imin(n, m);
    } else if lsame(pivtng, 'F') {
        ipvtng = 3;
        npvts = imin(n, m);
    } else {
        ipvtng = -(1);
    }
    if lsame(grade, 'N') {
        igrade = 0;
    } else if lsame(grade, 'L') {
        igrade = 1;
    } else if lsame(grade, 'R') {
        igrade = 2;
    } else if lsame(grade, 'B') {
        igrade = 3;
    } else if lsame(grade, 'E') {
        igrade = 4;
    } else if (lsame(grade, 'H') || lsame(grade, 'S')) {
        igrade = 5;
    } else {
        igrade = -(1);
    }
    if lsame(pack, 'N') {
        ipack = 0;
    } else if lsame(pack, 'U') {
        ipack = 1;
    } else if lsame(pack, 'L') {
        ipack = 2;
    } else if lsame(pack, 'C') {
        ipack = 3;
    } else if lsame(pack, 'R') {
        ipack = 4;
    } else if lsame(pack, 'B') {
        ipack = 5;
    } else if lsame(pack, 'Q') {
        ipack = 6;
    } else if lsame(pack, 'Z') {
        ipack = 7;
    } else {
        ipack = -(1);
    }
    mnmin = imin(m, n);
    kll = imin(kl, (m - 1));
    kuu = imin(ku, (n - 1));
    dzero = false;
    if ((igrade == 4) && (model == 0)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (dl[i] == zero) {
                    dzero = true;
                }

                i += st_;
            }
        }
    }
    badpvt = false;
    if (ipvtng > 0) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, npvts, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if ((ipivot[j] <= 0) || (ipivot[j] > npvts)) {
                    badpvt = true;
                }

                j += st_;
            }
        }
    }
    if (m < 0) {
        info = -(1);
    } else if ((m != n) && (isym == 0)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (idist == -(1)) {
        info = -(3);
    } else if (isym == -(1)) {
        info = -(5);
    } else if ((mode < -(6)) || (mode > 6)) {
        info = -(7);
    } else if ((((mode != -(6)) && (mode != 0)) && (mode != 6)) && (cond < one)) {
        info = -(8);
    } else if ((((mode != -(6)) && (mode != 0)) && (mode != 6)) && (irsign == -(1))) {
        info = -(10);
    } else if (((igrade == -(1)) || ((igrade == 4) && (m != n)))
        || (((igrade >= 1) && (igrade <= 4)) && (isym == 0)))
    {
        info = -(11);
    } else if ((igrade == 4) && dzero) {
        info = -(12);
    } else if (((((igrade == 1) || (igrade == 3)) || (igrade == 4)) || (igrade == 5))
        && ((model < -(6)) || (model > 6)))
    {
        info = -(13);
    } else if ((((((igrade == 1) || (igrade == 3)) || (igrade == 4)) || (igrade == 5))
        && (((model != -(6)) && (model != 0)) && (model != 6)))
        && (condl < one))
    {
        info = -(14);
    } else if (((igrade == 2) || (igrade == 3)) && ((moder < -(6)) || (moder > 6))) {
        info = -(16);
    } else if ((((igrade == 2) || (igrade == 3))
        && (((moder != -(6)) && (moder != 0)) && (moder != 6)))
        && (condr < one))
    {
        info = -(17);
    } else if (((ipvtng == -(1)) || ((ipvtng == 3) && (m != n)))
        || (((ipvtng == 1) || (ipvtng == 2)) && (isym == 0)))
    {
        info = -(18);
    } else if ((ipvtng != 0) && badpvt) {
        info = -(19);
    } else if (kl < 0) {
        info = -(20);
    } else if ((ku < 0) || ((isym == 0) && (kl != ku))) {
        info = -(21);
    } else if ((sparse < zero) || (sparse > one)) {
        info = -(22);
    } else if ((((ipack == -(1))
        || (((((ipack == 1) || (ipack == 2)) || (ipack == 5)) || (ipack == 6)) && (isym == 1)))
        || (((ipack == 3) && (isym == 1)) && ((kl != 0) || (m != n))))
        || (((ipack == 4) && (isym == 1)) && ((ku != 0) || (m != n))))
    {
        info = -(24);
    } else if (((((((ipack == 0) || (ipack == 1)) || (ipack == 2)) && (lda < imax(1, m)))
        || (((ipack == 3) || (ipack == 4)) && (lda < 1)))
        || (((ipack == 5) || (ipack == 6)) && (lda < (kuu + 1))))
        || ((ipack == 7) && (lda < ((kll + kuu) + 1))))
    {
        info = -(26);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(info);
        }
    }
    fulbnd = false;
    if ((kuu == (n - 1)) && (kll == (m - 1))) {
        fulbnd = true;
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, 4, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            iseed[i] = (i32::abs(iseed[i]) % 4096);

            i += st_;
        }
    }
    iseed[4_i32] = ((2 * (iseed[4_i32] / 2)) + 1);
    {
        dlatm1(mode, cond, irsign, idist, iseed, d, mnmin)?;
        info = 0;
    }
    if (info != 0) {
        info = 1;
        {
            return Ok(info);
        }
    }
    if (((mode != 0) && (mode != -(6))) && (mode != 6)) {
        temp = (d[1_i32]).abs();
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, mnmin, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                temp = fmax(temp, (d[i]).abs());

                i += st_;
            }
        }
        if ((temp == zero) && (dmax != zero)) {
            info = 2;
            {
                return Ok(info);
            }
        }
        if (temp != zero) {
            alpha = (dmax / temp);
        } else {
            alpha = one;
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, mnmin, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                d[i] = (alpha * d[i]);

                i += st_;
            }
        }
    }
    if ((((igrade == 1) || (igrade == 3)) || (igrade == 4)) || (igrade == 5)) {
        {
            dlatm1(model, condl, 0, idist, iseed, dl, m)?;
            info = 0;
        }
        if (info != 0) {
            info = 3;
            {
                return Ok(info);
            }
        }
    }
    if ((igrade == 2) || (igrade == 3)) {
        {
            dlatm1(moder, condr, 0, idist, iseed, dr, n)?;
            info = 0;
        }
        if (info != 0) {
            info = 4;
            {
                return Ok(info);
            }
        }
    }
    if (ipvtng > 0) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, npvts, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                iwork[i] = i;

                i += st_;
            }
        }
        if fulbnd {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, npvts, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    k = ipivot[i];
                    j = iwork[i];
                    iwork[i] = iwork[k];
                    iwork[k] = j;

                    i += st_;
                }
            }
        } else {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (npvts, 1, -(1));
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    k = ipivot[i];
                    j = iwork[i];
                    iwork[i] = iwork[k];
                    iwork[k] = j;

                    i += st_;
                }
            }
        }
    }
    if fulbnd {
        if (ipack == 0) {
            if (isym == 0) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                temp = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = dlatm3(
                                        m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                        igrade, dl, dr, ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };
                                a[(isub, jsub)] = temp;
                                a[(jsub, isub)] = temp;

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            } else if (isym == 1) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                temp = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = dlatm3(
                                        m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                        igrade, dl, dr, ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };
                                a[(isub, jsub)] = temp;

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            }
        } else if (ipack == 1) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            temp = {
                                let w2_ = vwin(
                                    iwork,
                                    0,
                                    i32::min(
                                        iwork.len() as i32 - 0,
                                        i32::max(1, i32::max((m), (n))),
                                    ),
                                );
                                let r_ = dlatm3(
                                    m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                    igrade, dl, dr, ipvtng, &w2_, sparse,
                                )?;
                                r_
                            };
                            mnsub = imin(isub, jsub);
                            mxsub = imax(isub, jsub);
                            a[(mnsub, mxsub)] = temp;
                            if (mnsub != mxsub) {
                                a[(mxsub, mnsub)] = zero;
                            }

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 2) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            temp = {
                                let w2_ = vwin(
                                    iwork,
                                    0,
                                    i32::min(
                                        iwork.len() as i32 - 0,
                                        i32::max(1, i32::max((m), (n))),
                                    ),
                                );
                                let r_ = dlatm3(
                                    m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                    igrade, dl, dr, ipvtng, &w2_, sparse,
                                )?;
                                r_
                            };
                            mnsub = imin(isub, jsub);
                            mxsub = imax(isub, jsub);
                            a[(mxsub, mnsub)] = temp;
                            if (mnsub != mxsub) {
                                a[(mnsub, mxsub)] = zero;
                            }

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 3) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            temp = {
                                let w2_ = vwin(
                                    iwork,
                                    0,
                                    i32::min(
                                        iwork.len() as i32 - 0,
                                        i32::max(1, i32::max((m), (n))),
                                    ),
                                );
                                let r_ = dlatm3(
                                    m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                    igrade, dl, dr, ipvtng, &w2_, sparse,
                                )?;
                                r_
                            };
                            mnsub = imin(isub, jsub);
                            mxsub = imax(isub, jsub);
                            k = (((mxsub * (mxsub - 1)) / 2) + mnsub);
                            jjsub = (((k - 1) / lda) + 1);
                            iisub = (k - (lda * (jjsub - 1)));
                            a[(iisub, jjsub)] = temp;

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 4) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            temp = {
                                let w2_ = vwin(
                                    iwork,
                                    0,
                                    i32::min(
                                        iwork.len() as i32 - 0,
                                        i32::max(1, i32::max((m), (n))),
                                    ),
                                );
                                let r_ = dlatm3(
                                    m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                    igrade, dl, dr, ipvtng, &w2_, sparse,
                                )?;
                                r_
                            };
                            mnsub = imin(isub, jsub);
                            mxsub = imax(isub, jsub);
                            if (mnsub == 1) {
                                k = mxsub;
                            } else {
                                k = ((((((n * (n + 1)) / 2)
                                    - ((((n - mnsub) + 1) * ((n - mnsub) + 2)) / 2))
                                    + mxsub)
                                    - mnsub)
                                    + 1);
                            }
                            jjsub = (((k - 1) / lda) + 1);
                            iisub = (k - (lda * (jjsub - 1)));
                            a[(iisub, jjsub)] = temp;

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 5) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((j - kuu), j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            if (i < 1) {
                                a[(((j - i) + 1), (i + n))] = zero;
                            } else {
                                temp = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = dlatm3(
                                        m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                        igrade, dl, dr, ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };
                                mnsub = imin(isub, jsub);
                                mxsub = imax(isub, jsub);
                                a[(((mxsub - mnsub) + 1), mnsub)] = temp;
                            }

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 6) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((j - kuu), j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            temp = {
                                let w2_ = vwin(
                                    iwork,
                                    0,
                                    i32::min(
                                        iwork.len() as i32 - 0,
                                        i32::max(1, i32::max((m), (n))),
                                    ),
                                );
                                let r_ = dlatm3(
                                    m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                    igrade, dl, dr, ipvtng, &w2_, sparse,
                                )?;
                                r_
                            };
                            mnsub = imin(isub, jsub);
                            mxsub = imax(isub, jsub);
                            a[((((mnsub - mxsub) + kuu) + 1), mxsub)] = temp;

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 7) {
            if (isym == 0) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((j - kuu), j, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                temp = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = dlatm3(
                                        m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                        igrade, dl, dr, ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };
                                mnsub = imin(isub, jsub);
                                mxsub = imax(isub, jsub);
                                a[((((mnsub - mxsub) + kuu) + 1), mxsub)] = temp;
                                if (i < 1) {
                                    a[((((j - i) + 1) + kuu), (i + n))] = zero;
                                }
                                if ((i >= 1) && (mnsub != mxsub)) {
                                    a[((((mxsub - mnsub) + 1) + kuu), mnsub)] = temp;
                                }

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            } else if (isym == 1) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((j - kuu), (j + kll), 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                temp = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = dlatm3(
                                        m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                        igrade, dl, dr, ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };
                                a[((((isub - jsub) + kuu) + 1), jsub)] = temp;

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            }
        }
    } else {
        if (ipack == 0) {
            if (isym == 0) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                a[(i, j)] = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = dlatm2(
                                        m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr,
                                        ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };
                                a[(j, i)] = a[(i, j)];

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            } else if (isym == 1) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                a[(i, j)] = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = dlatm2(
                                        m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr,
                                        ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            }
        } else if (ipack == 1) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            a[(i, j)] = {
                                let w2_ = vwin(
                                    iwork,
                                    0,
                                    i32::min(
                                        iwork.len() as i32 - 0,
                                        i32::max(1, i32::max((m), (n))),
                                    ),
                                );
                                let r_ = dlatm2(
                                    m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr, ipvtng,
                                    &w2_, sparse,
                                )?;
                                r_
                            };
                            if (i != j) {
                                a[(j, i)] = zero;
                            }

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 2) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            a[(j, i)] = {
                                let w2_ = vwin(
                                    iwork,
                                    0,
                                    i32::min(
                                        iwork.len() as i32 - 0,
                                        i32::max(1, i32::max((m), (n))),
                                    ),
                                );
                                let r_ = dlatm2(
                                    m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr, ipvtng,
                                    &w2_, sparse,
                                )?;
                                r_
                            };
                            if (i != j) {
                                a[(i, j)] = zero;
                            }

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 3) {
            isub = 0;
            jsub = 1;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            isub = (isub + 1);
                            if (isub > lda) {
                                isub = 1;
                                jsub = (jsub + 1);
                            }
                            a[(isub, jsub)] = {
                                let w2_ = vwin(
                                    iwork,
                                    0,
                                    i32::min(
                                        iwork.len() as i32 - 0,
                                        i32::max(1, i32::max((m), (n))),
                                    ),
                                );
                                let r_ = dlatm2(
                                    m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr, ipvtng,
                                    &w2_, sparse,
                                )?;
                                r_
                            };

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 4) {
            if (isym == 0) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                if (i == 1) {
                                    k = j;
                                } else {
                                    k = ((((((n * (n + 1)) / 2)
                                        - ((((n - i) + 1) * ((n - i) + 2)) / 2))
                                        + j)
                                        - i)
                                        + 1);
                                }
                                jsub = (((k - 1) / lda) + 1);
                                isub = (k - (lda * (jsub - 1)));
                                a[(isub, jsub)] = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = dlatm2(
                                        m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr,
                                        ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            } else {
                isub = 0;
                jsub = 1;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (j, m, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                isub = (isub + 1);
                                if (isub > lda) {
                                    isub = 1;
                                    jsub = (jsub + 1);
                                }
                                a[(isub, jsub)] = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = dlatm2(
                                        m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr,
                                        ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            }
        } else if (ipack == 5) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((j - kuu), j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            if (i < 1) {
                                a[(((j - i) + 1), (i + n))] = zero;
                            } else {
                                a[(((j - i) + 1), i)] = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = dlatm2(
                                        m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr,
                                        ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };
                            }

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 6) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((j - kuu), j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            a[((((i - j) + kuu) + 1), j)] = {
                                let w2_ = vwin(
                                    iwork,
                                    0,
                                    i32::min(
                                        iwork.len() as i32 - 0,
                                        i32::max(1, i32::max((m), (n))),
                                    ),
                                );
                                let r_ = dlatm2(
                                    m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr, ipvtng,
                                    &w2_, sparse,
                                )?;
                                r_
                            };

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 7) {
            if (isym == 0) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((j - kuu), j, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                a[((((i - j) + kuu) + 1), j)] = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = dlatm2(
                                        m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr,
                                        ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };
                                if (i < 1) {
                                    a[((((j - i) + 1) + kuu), (i + n))] = zero;
                                }
                                if ((i >= 1) && (i != j)) {
                                    a[((((j - i) + 1) + kuu), i)] = a[((((i - j) + kuu) + 1), j)];
                                }

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            } else if (isym == 1) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((j - kuu), (j + kll), 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                a[((((i - j) + kuu) + 1), j)] = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = dlatm2(
                                        m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr,
                                        ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            }
        }
    }
    if (ipack == 0) {
        onorm = {
            let w2_n = (tempa.len() as i32 - 0).max(1);
            let mut w2_ = vwin(tempa, 0, i32::min(w2_n, i32::max(1, i32::max((m), (n)))));
            let w2_o = w2_.clone();
            let r_ = dlange(Norm::Max, m, n, a, lda, &mut w2_);
            vput_(
                tempa,
                0,
                i32::min(w2_n, i32::max(1, i32::max((m), (n)))),
                &w2_,
                &w2_o,
            );
            r_
        };
    } else if (ipack == 1) {
        onorm = {
            let w2_n = (tempa.len() as i32 - 0).max(1);
            let mut w2_ = vwin(tempa, 0, i32::min(w2_n, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let r_ = dlansy(Norm::Max, Uplo::Upper, n, a, lda, &mut w2_);
            vput_(tempa, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
            r_
        };
    } else if (ipack == 2) {
        onorm = {
            let w2_n = (tempa.len() as i32 - 0).max(1);
            let mut w2_ = vwin(tempa, 0, i32::min(w2_n, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let r_ = dlansy(Norm::Max, Uplo::Lower, n, a, lda, &mut w2_);
            vput_(tempa, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
            r_
        };
    } else if (ipack == 3) {
        onorm = {
            let w2_ = vwin(
                a,
                0,
                i32::min(a.len() as i32 - 0, i32::max(1, (n) * ((n) + 1) / 2)),
            );
            let w4_n = (tempa.len() as i32 - 0).max(1);
            let mut w4_ = vwin(tempa, 0, i32::min(w4_n, i32::max(1, (n))));
            let w4_o = w4_.clone();
            let r_ = dlansp(Norm::Max, Uplo::Upper, n, &w2_, &mut w4_);
            vput_(tempa, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
            r_
        };
    } else if (ipack == 4) {
        onorm = {
            let w2_ = vwin(
                a,
                0,
                i32::min(a.len() as i32 - 0, i32::max(1, (n) * ((n) + 1) / 2)),
            );
            let w4_n = (tempa.len() as i32 - 0).max(1);
            let mut w4_ = vwin(tempa, 0, i32::min(w4_n, i32::max(1, (n))));
            let w4_o = w4_.clone();
            let r_ = dlansp(Norm::Max, Uplo::Lower, n, &w2_, &mut w4_);
            vput_(tempa, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
            r_
        };
    } else if (ipack == 5) {
        onorm = {
            let w2_n = (tempa.len() as i32 - 0).max(1);
            let mut w2_ = vwin(tempa, 0, i32::min(w2_n, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let r_ = dlansb(Norm::Max, Uplo::Lower, n, kll, a, lda, &mut w2_);
            vput_(tempa, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
            r_
        };
    } else if (ipack == 6) {
        onorm = {
            let w2_n = (tempa.len() as i32 - 0).max(1);
            let mut w2_ = vwin(tempa, 0, i32::min(w2_n, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let r_ = dlansb(Norm::Max, Uplo::Upper, n, kuu, a, lda, &mut w2_);
            vput_(tempa, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
            r_
        };
    } else if (ipack == 7) {
        onorm = {
            let w2_n = (tempa.len() as i32 - 0).max(1);
            let mut w2_ = vwin(tempa, 0, i32::min(w2_n, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let r_ = dlangb(Norm::Max, n, kll, kuu, a, lda, &mut w2_);
            vput_(tempa, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
            r_
        };
    }
    if (anorm >= zero) {
        if ((anorm > zero) && (onorm == zero)) {
            info = 5;
            {
                return Ok(info);
            }
        } else if (((anorm > one) && (onorm < one)) || ((anorm < one) && (onorm > one))) {
            if (ipack <= 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            );
                            let w2_o = w2_.clone();
                            dscal(m, (one / onorm), &mut w2_, 1);
                            vput_(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                                &w2_,
                                &w2_o,
                            );
                        }
                        {
                            let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            );
                            let w2_o = w2_.clone();
                            dscal(m, anorm, &mut w2_, 1);
                            vput_(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                                &w2_,
                                &w2_o,
                            );
                        }

                        j += st_;
                    }
                }
            } else if ((ipack == 3) || (ipack == 4)) {
                {
                    let w2_n = (1 + ((((n * (n + 1)) / 2) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        a,
                        0,
                        i32::min(
                            w2_n,
                            i32::max(1, 1 + (((n * (n + 1)) / 2) - 1) * i32::abs((1))),
                        ),
                    );
                    let w2_o = w2_.clone();
                    dscal(((n * (n + 1)) / 2), (one / onorm), &mut w2_, 1);
                    vput_(
                        a,
                        0,
                        i32::min(
                            w2_n,
                            i32::max(1, 1 + (((n * (n + 1)) / 2) - 1) * i32::abs((1))),
                        ),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_n = (1 + ((((n * (n + 1)) / 2) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        a,
                        0,
                        i32::min(
                            w2_n,
                            i32::max(1, 1 + (((n * (n + 1)) / 2) - 1) * i32::abs((1))),
                        ),
                    );
                    let w2_o = w2_.clone();
                    dscal(((n * (n + 1)) / 2), anorm, &mut w2_, 1);
                    vput_(
                        a,
                        0,
                        i32::min(
                            w2_n,
                            i32::max(1, 1 + (((n * (n + 1)) / 2) - 1) * i32::abs((1))),
                        ),
                        &w2_,
                        &w2_o,
                    );
                }
            } else if (ipack >= 5) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let w2_n = (1 + ((((kll + kuu) + 1) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((kll + kuu) + 1) - 1) * i32::abs((1))),
                                ),
                            );
                            let w2_o = w2_.clone();
                            dscal(((kll + kuu) + 1), (one / onorm), &mut w2_, 1);
                            vput_(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((kll + kuu) + 1) - 1) * i32::abs((1))),
                                ),
                                &w2_,
                                &w2_o,
                            );
                        }
                        {
                            let w2_n = (1 + ((((kll + kuu) + 1) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((kll + kuu) + 1) - 1) * i32::abs((1))),
                                ),
                            );
                            let w2_o = w2_.clone();
                            dscal(((kll + kuu) + 1), anorm, &mut w2_, 1);
                            vput_(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((kll + kuu) + 1) - 1) * i32::abs((1))),
                                ),
                                &w2_,
                                &w2_o,
                            );
                        }

                        j += st_;
                    }
                }
            }
        } else {
            if (ipack <= 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            );
                            let w2_o = w2_.clone();
                            dscal(m, (anorm / onorm), &mut w2_, 1);
                            vput_(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                                &w2_,
                                &w2_o,
                            );
                        }

                        j += st_;
                    }
                }
            } else if ((ipack == 3) || (ipack == 4)) {
                {
                    let w2_n = (1 + ((((n * (n + 1)) / 2) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        a,
                        0,
                        i32::min(
                            w2_n,
                            i32::max(1, 1 + (((n * (n + 1)) / 2) - 1) * i32::abs((1))),
                        ),
                    );
                    let w2_o = w2_.clone();
                    dscal(((n * (n + 1)) / 2), (anorm / onorm), &mut w2_, 1);
                    vput_(
                        a,
                        0,
                        i32::min(
                            w2_n,
                            i32::max(1, 1 + (((n * (n + 1)) / 2) - 1) * i32::abs((1))),
                        ),
                        &w2_,
                        &w2_o,
                    );
                }
            } else if (ipack >= 5) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let w2_n = (1 + ((((kll + kuu) + 1) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((kll + kuu) + 1) - 1) * i32::abs((1))),
                                ),
                            );
                            let w2_o = w2_.clone();
                            dscal(((kll + kuu) + 1), (anorm / onorm), &mut w2_, 1);
                            vput_(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((kll + kuu) + 1) - 1) * i32::abs((1))),
                                ),
                                &w2_,
                                &w2_o,
                            );
                        }

                        j += st_;
                    }
                }
            }
        }
    }

    Ok(info)
}

/// Complex Single Precision implementation of `clatmr`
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
pub fn clatmr(
    m: i32,
    n: i32,
    dist: char,
    mut iseed: &mut Fa<i32>,
    sym: char,
    mut d: &mut Fa<Complex<f32>>,
    mode: i32,
    cond: f32,
    mut dmax: Complex<f32>,
    rsign: char,
    grade: char,
    mut dl: &mut Fa<Complex<f32>>,
    model: i32,
    condl: f32,
    mut dr: &mut Fa<Complex<f32>>,
    moder: i32,
    condr: f32,
    pivtng: char,
    ipivot: &Fa<i32>,
    kl: i32,
    ku: i32,
    sparse: f32,
    anorm: f32,
    pack: char,
    mut a: &mut Fa<Complex<f32>>,
    lda: i32,
    mut iwork: &mut Fa<i32>,
) -> Result<i32> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut badpvt: bool = false;
    let mut dzero: bool = false;
    let mut fulbnd: bool = false;
    let mut i: i32 = 0;
    let mut idist: i32 = 0;
    let mut igrade: i32 = 0;
    let mut iisub: i32 = 0;
    let mut ipack: i32 = 0;
    let mut ipvtng: i32 = 0;
    let mut irsign: i32 = 0;
    let mut isub: i32 = 0;
    let mut isym: i32 = 0;
    let mut j: i32 = 0;
    let mut jjsub: i32 = 0;
    let mut jsub: i32 = 0;
    let mut k: i32 = 0;
    let mut kll: i32 = 0;
    let mut kuu: i32 = 0;
    let mut mnmin: i32 = 0;
    let mut mnsub: i32 = 0;
    let mut mxsub: i32 = 0;
    let mut npvts: i32 = 0;
    let mut onorm: f32 = zero;
    let mut temp: f32 = zero;
    let mut calpha: Complex<f32> = czero;
    let mut ctemp: Complex<f32> = czero;
    let mut tempa_s: Fa<f32> = FortranArray::new(&vec![zero; (1) as usize], &[(1) as usize]);
    let tempa = &mut tempa_s;
    info = 0;
    if ((m == 0) || (n == 0)) {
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
    if lsame(sym, 'H') {
        isym = 0;
    } else if lsame(sym, 'N') {
        isym = 1;
    } else if lsame(sym, 'S') {
        isym = 2;
    } else {
        isym = -(1);
    }
    if lsame(rsign, 'F') {
        irsign = 0;
    } else if lsame(rsign, 'T') {
        irsign = 1;
    } else {
        irsign = -(1);
    }
    if lsame(pivtng, 'N') {
        ipvtng = 0;
    } else if lsame(pivtng, ' ') {
        ipvtng = 0;
    } else if lsame(pivtng, 'L') {
        ipvtng = 1;
        npvts = m;
    } else if lsame(pivtng, 'R') {
        ipvtng = 2;
        npvts = n;
    } else if lsame(pivtng, 'B') {
        ipvtng = 3;
        npvts = imin(n, m);
    } else if lsame(pivtng, 'F') {
        ipvtng = 3;
        npvts = imin(n, m);
    } else {
        ipvtng = -(1);
    }
    if lsame(grade, 'N') {
        igrade = 0;
    } else if lsame(grade, 'L') {
        igrade = 1;
    } else if lsame(grade, 'R') {
        igrade = 2;
    } else if lsame(grade, 'B') {
        igrade = 3;
    } else if lsame(grade, 'E') {
        igrade = 4;
    } else if lsame(grade, 'H') {
        igrade = 5;
    } else if lsame(grade, 'S') {
        igrade = 6;
    } else {
        igrade = -(1);
    }
    if lsame(pack, 'N') {
        ipack = 0;
    } else if lsame(pack, 'U') {
        ipack = 1;
    } else if lsame(pack, 'L') {
        ipack = 2;
    } else if lsame(pack, 'C') {
        ipack = 3;
    } else if lsame(pack, 'R') {
        ipack = 4;
    } else if lsame(pack, 'B') {
        ipack = 5;
    } else if lsame(pack, 'Q') {
        ipack = 6;
    } else if lsame(pack, 'Z') {
        ipack = 7;
    } else {
        ipack = -(1);
    }
    mnmin = imin(m, n);
    kll = imin(kl, (m - 1));
    kuu = imin(ku, (n - 1));
    dzero = false;
    if ((igrade == 4) && (model == 0)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (dl[i] == czero) {
                    dzero = true;
                }

                i += st_;
            }
        }
    }
    badpvt = false;
    if (ipvtng > 0) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, npvts, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if ((ipivot[j] <= 0) || (ipivot[j] > npvts)) {
                    badpvt = true;
                }

                j += st_;
            }
        }
    }
    if (m < 0) {
        info = -(1);
    } else if ((m != n) && ((isym == 0) || (isym == 2))) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (idist == -(1)) {
        info = -(3);
    } else if (isym == -(1)) {
        info = -(5);
    } else if ((mode < -(6)) || (mode > 6)) {
        info = -(7);
    } else if ((((mode != -(6)) && (mode != 0)) && (mode != 6)) && (cond < one)) {
        info = -(8);
    } else if ((((mode != -(6)) && (mode != 0)) && (mode != 6)) && (irsign == -(1))) {
        info = -(10);
    } else if ((((igrade == -(1)) || ((igrade == 4) && (m != n)))
        || ((((((igrade == 1) || (igrade == 2)) || (igrade == 3)) || (igrade == 4))
            || (igrade == 6))
            && (isym == 0)))
        || ((((((igrade == 1) || (igrade == 2)) || (igrade == 3)) || (igrade == 4))
            || (igrade == 5))
            && (isym == 2)))
    {
        info = -(11);
    } else if ((igrade == 4) && dzero) {
        info = -(12);
    } else if ((((((igrade == 1) || (igrade == 3)) || (igrade == 4)) || (igrade == 5))
        || (igrade == 6))
        && ((model < -(6)) || (model > 6)))
    {
        info = -(13);
    } else if (((((((igrade == 1) || (igrade == 3)) || (igrade == 4)) || (igrade == 5))
        || (igrade == 6))
        && (((model != -(6)) && (model != 0)) && (model != 6)))
        && (condl < one))
    {
        info = -(14);
    } else if (((igrade == 2) || (igrade == 3)) && ((moder < -(6)) || (moder > 6))) {
        info = -(16);
    } else if ((((igrade == 2) || (igrade == 3))
        && (((moder != -(6)) && (moder != 0)) && (moder != 6)))
        && (condr < one))
    {
        info = -(17);
    } else if (((ipvtng == -(1)) || ((ipvtng == 3) && (m != n)))
        || (((ipvtng == 1) || (ipvtng == 2)) && ((isym == 0) || (isym == 2))))
    {
        info = -(18);
    } else if ((ipvtng != 0) && badpvt) {
        info = -(19);
    } else if (kl < 0) {
        info = -(20);
    } else if ((ku < 0) || (((isym == 0) || (isym == 2)) && (kl != ku))) {
        info = -(21);
    } else if ((sparse < zero) || (sparse > one)) {
        info = -(22);
    } else if ((((ipack == -(1))
        || (((((ipack == 1) || (ipack == 2)) || (ipack == 5)) || (ipack == 6)) && (isym == 1)))
        || (((ipack == 3) && (isym == 1)) && ((kl != 0) || (m != n))))
        || (((ipack == 4) && (isym == 1)) && ((ku != 0) || (m != n))))
    {
        info = -(24);
    } else if (((((((ipack == 0) || (ipack == 1)) || (ipack == 2)) && (lda < imax(1, m)))
        || (((ipack == 3) || (ipack == 4)) && (lda < 1)))
        || (((ipack == 5) || (ipack == 6)) && (lda < (kuu + 1))))
        || ((ipack == 7) && (lda < ((kll + kuu) + 1))))
    {
        info = -(26);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(info);
        }
    }
    fulbnd = false;
    if ((kuu == (n - 1)) && (kll == (m - 1))) {
        fulbnd = true;
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, 4, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            iseed[i] = (i32::abs(iseed[i]) % 4096);

            i += st_;
        }
    }
    iseed[4_i32] = ((2 * (iseed[4_i32] / 2)) + 1);
    {
        clatm1(mode, cond, irsign, idist, iseed, d, mnmin)?;
        info = 0;
    }
    if (info != 0) {
        info = 1;
        {
            return Ok(info);
        }
    }
    if (((mode != 0) && (mode != -(6))) && (mode != 6)) {
        temp = d[1_i32].modulus();
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, mnmin, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                temp = fmax(temp, d[i].modulus());

                i += st_;
            }
        }
        if ((temp == zero) && (dmax != czero)) {
            info = 2;
            {
                return Ok(info);
            }
        }
        if (temp != zero) {
            calpha = dmax.fortran_div(T::from_real(temp));
        } else {
            calpha = cone;
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, mnmin, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                d[i] = (calpha * d[i]);

                i += st_;
            }
        }
    }
    if (isym == 0) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, mnmin, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                d[i] = T::from_real((d[i]).real_part());

                i += st_;
            }
        }
    }
    if (((((igrade == 1) || (igrade == 3)) || (igrade == 4)) || (igrade == 5)) || (igrade == 6)) {
        {
            clatm1(model, condl, 0, idist, iseed, dl, m)?;
            info = 0;
        }
        if (info != 0) {
            info = 3;
            {
                return Ok(info);
            }
        }
    }
    if ((igrade == 2) || (igrade == 3)) {
        {
            clatm1(moder, condr, 0, idist, iseed, dr, n)?;
            info = 0;
        }
        if (info != 0) {
            info = 4;
            {
                return Ok(info);
            }
        }
    }
    if (ipvtng > 0) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, npvts, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                iwork[i] = i;

                i += st_;
            }
        }
        if fulbnd {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, npvts, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    k = ipivot[i];
                    j = iwork[i];
                    iwork[i] = iwork[k];
                    iwork[k] = j;

                    i += st_;
                }
            }
        } else {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (npvts, 1, -(1));
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    k = ipivot[i];
                    j = iwork[i];
                    iwork[i] = iwork[k];
                    iwork[k] = j;

                    i += st_;
                }
            }
        }
    }
    if fulbnd {
        if (ipack == 0) {
            if (isym == 0) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                ctemp = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = clatm3(
                                        m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                        igrade, dl, dr, ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };
                                a[(isub, jsub)] = ctemp;
                                a[(jsub, isub)] = (ctemp).conjugate();

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            } else if (isym == 1) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                ctemp = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = clatm3(
                                        m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                        igrade, dl, dr, ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };
                                a[(isub, jsub)] = ctemp;

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            } else if (isym == 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                ctemp = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = clatm3(
                                        m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                        igrade, dl, dr, ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };
                                a[(isub, jsub)] = ctemp;
                                a[(jsub, isub)] = ctemp;

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            }
        } else if (ipack == 1) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            ctemp = {
                                let w2_ = vwin(
                                    iwork,
                                    0,
                                    i32::min(
                                        iwork.len() as i32 - 0,
                                        i32::max(1, i32::max((m), (n))),
                                    ),
                                );
                                let r_ = clatm3(
                                    m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                    igrade, dl, dr, ipvtng, &w2_, sparse,
                                )?;
                                r_
                            };
                            mnsub = imin(isub, jsub);
                            mxsub = imax(isub, jsub);
                            if ((mxsub == isub) && (isym == 0)) {
                                a[(mnsub, mxsub)] = (ctemp).conjugate();
                            } else {
                                a[(mnsub, mxsub)] = ctemp;
                            }
                            if (mnsub != mxsub) {
                                a[(mxsub, mnsub)] = czero;
                            }

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 2) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            ctemp = {
                                let w2_ = vwin(
                                    iwork,
                                    0,
                                    i32::min(
                                        iwork.len() as i32 - 0,
                                        i32::max(1, i32::max((m), (n))),
                                    ),
                                );
                                let r_ = clatm3(
                                    m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                    igrade, dl, dr, ipvtng, &w2_, sparse,
                                )?;
                                r_
                            };
                            mnsub = imin(isub, jsub);
                            mxsub = imax(isub, jsub);
                            if ((mxsub == jsub) && (isym == 0)) {
                                a[(mxsub, mnsub)] = (ctemp).conjugate();
                            } else {
                                a[(mxsub, mnsub)] = ctemp;
                            }
                            if (mnsub != mxsub) {
                                a[(mnsub, mxsub)] = czero;
                            }

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 3) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            ctemp = {
                                let w2_ = vwin(
                                    iwork,
                                    0,
                                    i32::min(
                                        iwork.len() as i32 - 0,
                                        i32::max(1, i32::max((m), (n))),
                                    ),
                                );
                                let r_ = clatm3(
                                    m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                    igrade, dl, dr, ipvtng, &w2_, sparse,
                                )?;
                                r_
                            };
                            mnsub = imin(isub, jsub);
                            mxsub = imax(isub, jsub);
                            k = (((mxsub * (mxsub - 1)) / 2) + mnsub);
                            jjsub = (((k - 1) / lda) + 1);
                            iisub = (k - (lda * (jjsub - 1)));
                            if ((mxsub == isub) && (isym == 0)) {
                                a[(iisub, jjsub)] = (ctemp).conjugate();
                            } else {
                                a[(iisub, jjsub)] = ctemp;
                            }

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 4) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            ctemp = {
                                let w2_ = vwin(
                                    iwork,
                                    0,
                                    i32::min(
                                        iwork.len() as i32 - 0,
                                        i32::max(1, i32::max((m), (n))),
                                    ),
                                );
                                let r_ = clatm3(
                                    m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                    igrade, dl, dr, ipvtng, &w2_, sparse,
                                )?;
                                r_
                            };
                            mnsub = imin(isub, jsub);
                            mxsub = imax(isub, jsub);
                            if (mnsub == 1) {
                                k = mxsub;
                            } else {
                                k = ((((((n * (n + 1)) / 2)
                                    - ((((n - mnsub) + 1) * ((n - mnsub) + 2)) / 2))
                                    + mxsub)
                                    - mnsub)
                                    + 1);
                            }
                            jjsub = (((k - 1) / lda) + 1);
                            iisub = (k - (lda * (jjsub - 1)));
                            if ((mxsub == jsub) && (isym == 0)) {
                                a[(iisub, jjsub)] = (ctemp).conjugate();
                            } else {
                                a[(iisub, jjsub)] = ctemp;
                            }

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 5) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((j - kuu), j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            if (i < 1) {
                                a[(((j - i) + 1), (i + n))] = czero;
                            } else {
                                ctemp = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = clatm3(
                                        m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                        igrade, dl, dr, ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };
                                mnsub = imin(isub, jsub);
                                mxsub = imax(isub, jsub);
                                if ((mxsub == jsub) && (isym == 0)) {
                                    a[(((mxsub - mnsub) + 1), mnsub)] = (ctemp).conjugate();
                                } else {
                                    a[(((mxsub - mnsub) + 1), mnsub)] = ctemp;
                                }
                            }

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 6) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((j - kuu), j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            ctemp = {
                                let w2_ = vwin(
                                    iwork,
                                    0,
                                    i32::min(
                                        iwork.len() as i32 - 0,
                                        i32::max(1, i32::max((m), (n))),
                                    ),
                                );
                                let r_ = clatm3(
                                    m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                    igrade, dl, dr, ipvtng, &w2_, sparse,
                                )?;
                                r_
                            };
                            mnsub = imin(isub, jsub);
                            mxsub = imax(isub, jsub);
                            if ((mxsub == isub) && (isym == 0)) {
                                a[((((mnsub - mxsub) + kuu) + 1), mxsub)] = (ctemp).conjugate();
                            } else {
                                a[((((mnsub - mxsub) + kuu) + 1), mxsub)] = ctemp;
                            }

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 7) {
            if (isym != 1) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((j - kuu), j, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                ctemp = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = clatm3(
                                        m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                        igrade, dl, dr, ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };
                                mnsub = imin(isub, jsub);
                                mxsub = imax(isub, jsub);
                                if (i < 1) {
                                    a[((((j - i) + 1) + kuu), (i + n))] = czero;
                                }
                                if ((mxsub == isub) && (isym == 0)) {
                                    a[((((mnsub - mxsub) + kuu) + 1), mxsub)] = (ctemp).conjugate();
                                } else {
                                    a[((((mnsub - mxsub) + kuu) + 1), mxsub)] = ctemp;
                                }
                                if ((i >= 1) && (mnsub != mxsub)) {
                                    if ((mnsub == isub) && (isym == 0)) {
                                        a[((((mxsub - mnsub) + 1) + kuu), mnsub)] =
                                            (ctemp).conjugate();
                                    } else {
                                        a[((((mxsub - mnsub) + 1) + kuu), mnsub)] = ctemp;
                                    }
                                }

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            } else if (isym == 1) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((j - kuu), (j + kll), 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                ctemp = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = clatm3(
                                        m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                        igrade, dl, dr, ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };
                                a[((((isub - jsub) + kuu) + 1), jsub)] = ctemp;

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            }
        }
    } else {
        if (ipack == 0) {
            if (isym == 0) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                a[(i, j)] = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = clatm2(
                                        m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr,
                                        ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };
                                a[(j, i)] = (a[(i, j)]).conjugate();

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            } else if (isym == 1) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                a[(i, j)] = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = clatm2(
                                        m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr,
                                        ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            } else if (isym == 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                a[(i, j)] = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = clatm2(
                                        m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr,
                                        ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };
                                a[(j, i)] = a[(i, j)];

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            }
        } else if (ipack == 1) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            a[(i, j)] = {
                                let w2_ = vwin(
                                    iwork,
                                    0,
                                    i32::min(
                                        iwork.len() as i32 - 0,
                                        i32::max(1, i32::max((m), (n))),
                                    ),
                                );
                                let r_ = clatm2(
                                    m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr, ipvtng,
                                    &w2_, sparse,
                                )?;
                                r_
                            };
                            if (i != j) {
                                a[(j, i)] = czero;
                            }

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 2) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            if (isym == 0) {
                                a[(j, i)] = ({
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = clatm2(
                                        m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr,
                                        ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                })
                                .conjugate();
                            } else {
                                a[(j, i)] = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = clatm2(
                                        m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr,
                                        ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };
                            }
                            if (i != j) {
                                a[(i, j)] = czero;
                            }

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 3) {
            isub = 0;
            jsub = 1;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            isub = (isub + 1);
                            if (isub > lda) {
                                isub = 1;
                                jsub = (jsub + 1);
                            }
                            a[(isub, jsub)] = {
                                let w2_ = vwin(
                                    iwork,
                                    0,
                                    i32::min(
                                        iwork.len() as i32 - 0,
                                        i32::max(1, i32::max((m), (n))),
                                    ),
                                );
                                let r_ = clatm2(
                                    m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr, ipvtng,
                                    &w2_, sparse,
                                )?;
                                r_
                            };

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 4) {
            if ((isym == 0) || (isym == 2)) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                if (i == 1) {
                                    k = j;
                                } else {
                                    k = ((((((n * (n + 1)) / 2)
                                        - ((((n - i) + 1) * ((n - i) + 2)) / 2))
                                        + j)
                                        - i)
                                        + 1);
                                }
                                jsub = (((k - 1) / lda) + 1);
                                isub = (k - (lda * (jsub - 1)));
                                a[(isub, jsub)] = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = clatm2(
                                        m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr,
                                        ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };
                                if (isym == 0) {
                                    a[(isub, jsub)] = (a[(isub, jsub)]).conjugate();
                                }

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            } else {
                isub = 0;
                jsub = 1;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (j, m, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                isub = (isub + 1);
                                if (isub > lda) {
                                    isub = 1;
                                    jsub = (jsub + 1);
                                }
                                a[(isub, jsub)] = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = clatm2(
                                        m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr,
                                        ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            }
        } else if (ipack == 5) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((j - kuu), j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            if (i < 1) {
                                a[(((j - i) + 1), (i + n))] = czero;
                            } else {
                                if (isym == 0) {
                                    a[(((j - i) + 1), i)] = ({
                                        let w2_ = vwin(
                                            iwork,
                                            0,
                                            i32::min(
                                                iwork.len() as i32 - 0,
                                                i32::max(1, i32::max((m), (n))),
                                            ),
                                        );
                                        let r_ = clatm2(
                                            m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr,
                                            ipvtng, &w2_, sparse,
                                        )?;
                                        r_
                                    })
                                    .conjugate();
                                } else {
                                    a[(((j - i) + 1), i)] = {
                                        let w2_ = vwin(
                                            iwork,
                                            0,
                                            i32::min(
                                                iwork.len() as i32 - 0,
                                                i32::max(1, i32::max((m), (n))),
                                            ),
                                        );
                                        let r_ = clatm2(
                                            m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr,
                                            ipvtng, &w2_, sparse,
                                        )?;
                                        r_
                                    };
                                }
                            }

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 6) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((j - kuu), j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            a[((((i - j) + kuu) + 1), j)] = {
                                let w2_ = vwin(
                                    iwork,
                                    0,
                                    i32::min(
                                        iwork.len() as i32 - 0,
                                        i32::max(1, i32::max((m), (n))),
                                    ),
                                );
                                let r_ = clatm2(
                                    m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr, ipvtng,
                                    &w2_, sparse,
                                )?;
                                r_
                            };

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 7) {
            if (isym != 1) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((j - kuu), j, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                a[((((i - j) + kuu) + 1), j)] = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = clatm2(
                                        m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr,
                                        ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };
                                if (i < 1) {
                                    a[((((j - i) + 1) + kuu), (i + n))] = czero;
                                }
                                if ((i >= 1) && (i != j)) {
                                    if (isym == 0) {
                                        a[((((j - i) + 1) + kuu), i)] =
                                            (a[((((i - j) + kuu) + 1), j)]).conjugate();
                                    } else {
                                        a[((((j - i) + 1) + kuu), i)] =
                                            a[((((i - j) + kuu) + 1), j)];
                                    }
                                }

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            } else if (isym == 1) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((j - kuu), (j + kll), 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                a[((((i - j) + kuu) + 1), j)] = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = clatm2(
                                        m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr,
                                        ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            }
        }
    }
    if (ipack == 0) {
        onorm = {
            let w2_n = (tempa.len() as i32 - 0).max(1);
            let mut w2_ = vwin(tempa, 0, i32::min(w2_n, i32::max(1, i32::max((m), (n)))));
            let w2_o = w2_.clone();
            let r_ = clange(Norm::Max, m, n, a, lda, &mut w2_);
            vput_(
                tempa,
                0,
                i32::min(w2_n, i32::max(1, i32::max((m), (n)))),
                &w2_,
                &w2_o,
            );
            r_
        };
    } else if (ipack == 1) {
        onorm = {
            let w2_n = (tempa.len() as i32 - 0).max(1);
            let mut w2_ = vwin(tempa, 0, i32::min(w2_n, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let r_ = clansy(Norm::Max, Uplo::Upper, n, a, lda, &mut w2_);
            vput_(tempa, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
            r_
        };
    } else if (ipack == 2) {
        onorm = {
            let w2_n = (tempa.len() as i32 - 0).max(1);
            let mut w2_ = vwin(tempa, 0, i32::min(w2_n, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let r_ = clansy(Norm::Max, Uplo::Lower, n, a, lda, &mut w2_);
            vput_(tempa, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
            r_
        };
    } else if (ipack == 3) {
        onorm = {
            let w2_ = vwin(
                a,
                0,
                i32::min(a.len() as i32 - 0, i32::max(1, (n) * ((n) + 1) / 2)),
            );
            let w4_n = (tempa.len() as i32 - 0).max(1);
            let mut w4_ = vwin(tempa, 0, i32::min(w4_n, i32::max(1, (n))));
            let w4_o = w4_.clone();
            let r_ = clansp(Norm::Max, Uplo::Upper, n, &w2_, &mut w4_);
            vput_(tempa, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
            r_
        };
    } else if (ipack == 4) {
        onorm = {
            let w2_ = vwin(
                a,
                0,
                i32::min(a.len() as i32 - 0, i32::max(1, (n) * ((n) + 1) / 2)),
            );
            let w4_n = (tempa.len() as i32 - 0).max(1);
            let mut w4_ = vwin(tempa, 0, i32::min(w4_n, i32::max(1, (n))));
            let w4_o = w4_.clone();
            let r_ = clansp(Norm::Max, Uplo::Lower, n, &w2_, &mut w4_);
            vput_(tempa, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
            r_
        };
    } else if (ipack == 5) {
        onorm = {
            let w2_n = (tempa.len() as i32 - 0).max(1);
            let mut w2_ = vwin(tempa, 0, i32::min(w2_n, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let r_ = clansb(Norm::Max, Uplo::Lower, n, kll, a, lda, &mut w2_);
            vput_(tempa, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
            r_
        };
    } else if (ipack == 6) {
        onorm = {
            let w2_n = (tempa.len() as i32 - 0).max(1);
            let mut w2_ = vwin(tempa, 0, i32::min(w2_n, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let r_ = clansb(Norm::Max, Uplo::Upper, n, kuu, a, lda, &mut w2_);
            vput_(tempa, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
            r_
        };
    } else if (ipack == 7) {
        onorm = {
            let w2_n = (tempa.len() as i32 - 0).max(1);
            let mut w2_ = vwin(tempa, 0, i32::min(w2_n, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let r_ = clangb(Norm::Max, n, kll, kuu, a, lda, &mut w2_);
            vput_(tempa, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
            r_
        };
    }
    if (anorm >= zero) {
        if ((anorm > zero) && (onorm == zero)) {
            info = 5;
            {
                return Ok(info);
            }
        } else if (((anorm > one) && (onorm < one)) || ((anorm < one) && (onorm > one))) {
            if (ipack <= 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            );
                            let w2_o = w2_.clone();
                            csscal(m, (one / onorm), &mut w2_, 1);
                            vput_(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                                &w2_,
                                &w2_o,
                            );
                        }
                        {
                            let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            );
                            let w2_o = w2_.clone();
                            csscal(m, anorm, &mut w2_, 1);
                            vput_(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                                &w2_,
                                &w2_o,
                            );
                        }

                        j += st_;
                    }
                }
            } else if ((ipack == 3) || (ipack == 4)) {
                {
                    let w2_n = (1 + ((((n * (n + 1)) / 2) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        a,
                        0,
                        i32::min(
                            w2_n,
                            i32::max(1, 1 + (((n * (n + 1)) / 2) - 1) * i32::abs((1))),
                        ),
                    );
                    let w2_o = w2_.clone();
                    csscal(((n * (n + 1)) / 2), (one / onorm), &mut w2_, 1);
                    vput_(
                        a,
                        0,
                        i32::min(
                            w2_n,
                            i32::max(1, 1 + (((n * (n + 1)) / 2) - 1) * i32::abs((1))),
                        ),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_n = (1 + ((((n * (n + 1)) / 2) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        a,
                        0,
                        i32::min(
                            w2_n,
                            i32::max(1, 1 + (((n * (n + 1)) / 2) - 1) * i32::abs((1))),
                        ),
                    );
                    let w2_o = w2_.clone();
                    csscal(((n * (n + 1)) / 2), anorm, &mut w2_, 1);
                    vput_(
                        a,
                        0,
                        i32::min(
                            w2_n,
                            i32::max(1, 1 + (((n * (n + 1)) / 2) - 1) * i32::abs((1))),
                        ),
                        &w2_,
                        &w2_o,
                    );
                }
            } else if (ipack >= 5) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let w2_n = (1 + ((((kll + kuu) + 1) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((kll + kuu) + 1) - 1) * i32::abs((1))),
                                ),
                            );
                            let w2_o = w2_.clone();
                            csscal(((kll + kuu) + 1), (one / onorm), &mut w2_, 1);
                            vput_(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((kll + kuu) + 1) - 1) * i32::abs((1))),
                                ),
                                &w2_,
                                &w2_o,
                            );
                        }
                        {
                            let w2_n = (1 + ((((kll + kuu) + 1) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((kll + kuu) + 1) - 1) * i32::abs((1))),
                                ),
                            );
                            let w2_o = w2_.clone();
                            csscal(((kll + kuu) + 1), anorm, &mut w2_, 1);
                            vput_(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((kll + kuu) + 1) - 1) * i32::abs((1))),
                                ),
                                &w2_,
                                &w2_o,
                            );
                        }

                        j += st_;
                    }
                }
            }
        } else {
            if (ipack <= 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            );
                            let w2_o = w2_.clone();
                            csscal(m, (anorm / onorm), &mut w2_, 1);
                            vput_(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                                &w2_,
                                &w2_o,
                            );
                        }

                        j += st_;
                    }
                }
            } else if ((ipack == 3) || (ipack == 4)) {
                {
                    let w2_n = (1 + ((((n * (n + 1)) / 2) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        a,
                        0,
                        i32::min(
                            w2_n,
                            i32::max(1, 1 + (((n * (n + 1)) / 2) - 1) * i32::abs((1))),
                        ),
                    );
                    let w2_o = w2_.clone();
                    csscal(((n * (n + 1)) / 2), (anorm / onorm), &mut w2_, 1);
                    vput_(
                        a,
                        0,
                        i32::min(
                            w2_n,
                            i32::max(1, 1 + (((n * (n + 1)) / 2) - 1) * i32::abs((1))),
                        ),
                        &w2_,
                        &w2_o,
                    );
                }
            } else if (ipack >= 5) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let w2_n = (1 + ((((kll + kuu) + 1) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((kll + kuu) + 1) - 1) * i32::abs((1))),
                                ),
                            );
                            let w2_o = w2_.clone();
                            csscal(((kll + kuu) + 1), (anorm / onorm), &mut w2_, 1);
                            vput_(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((kll + kuu) + 1) - 1) * i32::abs((1))),
                                ),
                                &w2_,
                                &w2_o,
                            );
                        }

                        j += st_;
                    }
                }
            }
        }
    }

    Ok(info)
}

/// Complex Double Precision implementation of `zlatmr`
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
pub fn zlatmr(
    m: i32,
    n: i32,
    dist: char,
    mut iseed: &mut Fa<i32>,
    sym: char,
    mut d: &mut Fa<Complex<f64>>,
    mode: i32,
    cond: f64,
    mut dmax: Complex<f64>,
    rsign: char,
    grade: char,
    mut dl: &mut Fa<Complex<f64>>,
    model: i32,
    condl: f64,
    mut dr: &mut Fa<Complex<f64>>,
    moder: i32,
    condr: f64,
    pivtng: char,
    ipivot: &Fa<i32>,
    kl: i32,
    ku: i32,
    sparse: f64,
    anorm: f64,
    pack: char,
    mut a: &mut Fa<Complex<f64>>,
    lda: i32,
    mut iwork: &mut Fa<i32>,
) -> Result<i32> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut badpvt: bool = false;
    let mut dzero: bool = false;
    let mut fulbnd: bool = false;
    let mut i: i32 = 0;
    let mut idist: i32 = 0;
    let mut igrade: i32 = 0;
    let mut iisub: i32 = 0;
    let mut ipack: i32 = 0;
    let mut ipvtng: i32 = 0;
    let mut irsign: i32 = 0;
    let mut isub: i32 = 0;
    let mut isym: i32 = 0;
    let mut j: i32 = 0;
    let mut jjsub: i32 = 0;
    let mut jsub: i32 = 0;
    let mut k: i32 = 0;
    let mut kll: i32 = 0;
    let mut kuu: i32 = 0;
    let mut mnmin: i32 = 0;
    let mut mnsub: i32 = 0;
    let mut mxsub: i32 = 0;
    let mut npvts: i32 = 0;
    let mut onorm: f64 = zero;
    let mut temp: f64 = zero;
    let mut calpha: Complex<f64> = czero;
    let mut ctemp: Complex<f64> = czero;
    let mut tempa_s: Fa<f64> = FortranArray::new(&vec![zero; (1) as usize], &[(1) as usize]);
    let tempa = &mut tempa_s;
    info = 0;
    if ((m == 0) || (n == 0)) {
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
    if lsame(sym, 'H') {
        isym = 0;
    } else if lsame(sym, 'N') {
        isym = 1;
    } else if lsame(sym, 'S') {
        isym = 2;
    } else {
        isym = -(1);
    }
    if lsame(rsign, 'F') {
        irsign = 0;
    } else if lsame(rsign, 'T') {
        irsign = 1;
    } else {
        irsign = -(1);
    }
    if lsame(pivtng, 'N') {
        ipvtng = 0;
    } else if lsame(pivtng, ' ') {
        ipvtng = 0;
    } else if lsame(pivtng, 'L') {
        ipvtng = 1;
        npvts = m;
    } else if lsame(pivtng, 'R') {
        ipvtng = 2;
        npvts = n;
    } else if lsame(pivtng, 'B') {
        ipvtng = 3;
        npvts = imin(n, m);
    } else if lsame(pivtng, 'F') {
        ipvtng = 3;
        npvts = imin(n, m);
    } else {
        ipvtng = -(1);
    }
    if lsame(grade, 'N') {
        igrade = 0;
    } else if lsame(grade, 'L') {
        igrade = 1;
    } else if lsame(grade, 'R') {
        igrade = 2;
    } else if lsame(grade, 'B') {
        igrade = 3;
    } else if lsame(grade, 'E') {
        igrade = 4;
    } else if lsame(grade, 'H') {
        igrade = 5;
    } else if lsame(grade, 'S') {
        igrade = 6;
    } else {
        igrade = -(1);
    }
    if lsame(pack, 'N') {
        ipack = 0;
    } else if lsame(pack, 'U') {
        ipack = 1;
    } else if lsame(pack, 'L') {
        ipack = 2;
    } else if lsame(pack, 'C') {
        ipack = 3;
    } else if lsame(pack, 'R') {
        ipack = 4;
    } else if lsame(pack, 'B') {
        ipack = 5;
    } else if lsame(pack, 'Q') {
        ipack = 6;
    } else if lsame(pack, 'Z') {
        ipack = 7;
    } else {
        ipack = -(1);
    }
    mnmin = imin(m, n);
    kll = imin(kl, (m - 1));
    kuu = imin(ku, (n - 1));
    dzero = false;
    if ((igrade == 4) && (model == 0)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (dl[i] == czero) {
                    dzero = true;
                }

                i += st_;
            }
        }
    }
    badpvt = false;
    if (ipvtng > 0) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, npvts, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if ((ipivot[j] <= 0) || (ipivot[j] > npvts)) {
                    badpvt = true;
                }

                j += st_;
            }
        }
    }
    if (m < 0) {
        info = -(1);
    } else if ((m != n) && ((isym == 0) || (isym == 2))) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (idist == -(1)) {
        info = -(3);
    } else if (isym == -(1)) {
        info = -(5);
    } else if ((mode < -(6)) || (mode > 6)) {
        info = -(7);
    } else if ((((mode != -(6)) && (mode != 0)) && (mode != 6)) && (cond < one)) {
        info = -(8);
    } else if ((((mode != -(6)) && (mode != 0)) && (mode != 6)) && (irsign == -(1))) {
        info = -(10);
    } else if ((((igrade == -(1)) || ((igrade == 4) && (m != n)))
        || ((((((igrade == 1) || (igrade == 2)) || (igrade == 3)) || (igrade == 4))
            || (igrade == 6))
            && (isym == 0)))
        || ((((((igrade == 1) || (igrade == 2)) || (igrade == 3)) || (igrade == 4))
            || (igrade == 5))
            && (isym == 2)))
    {
        info = -(11);
    } else if ((igrade == 4) && dzero) {
        info = -(12);
    } else if ((((((igrade == 1) || (igrade == 3)) || (igrade == 4)) || (igrade == 5))
        || (igrade == 6))
        && ((model < -(6)) || (model > 6)))
    {
        info = -(13);
    } else if (((((((igrade == 1) || (igrade == 3)) || (igrade == 4)) || (igrade == 5))
        || (igrade == 6))
        && (((model != -(6)) && (model != 0)) && (model != 6)))
        && (condl < one))
    {
        info = -(14);
    } else if (((igrade == 2) || (igrade == 3)) && ((moder < -(6)) || (moder > 6))) {
        info = -(16);
    } else if ((((igrade == 2) || (igrade == 3))
        && (((moder != -(6)) && (moder != 0)) && (moder != 6)))
        && (condr < one))
    {
        info = -(17);
    } else if (((ipvtng == -(1)) || ((ipvtng == 3) && (m != n)))
        || (((ipvtng == 1) || (ipvtng == 2)) && ((isym == 0) || (isym == 2))))
    {
        info = -(18);
    } else if ((ipvtng != 0) && badpvt) {
        info = -(19);
    } else if (kl < 0) {
        info = -(20);
    } else if ((ku < 0) || (((isym == 0) || (isym == 2)) && (kl != ku))) {
        info = -(21);
    } else if ((sparse < zero) || (sparse > one)) {
        info = -(22);
    } else if ((((ipack == -(1))
        || (((((ipack == 1) || (ipack == 2)) || (ipack == 5)) || (ipack == 6)) && (isym == 1)))
        || (((ipack == 3) && (isym == 1)) && ((kl != 0) || (m != n))))
        || (((ipack == 4) && (isym == 1)) && ((ku != 0) || (m != n))))
    {
        info = -(24);
    } else if (((((((ipack == 0) || (ipack == 1)) || (ipack == 2)) && (lda < imax(1, m)))
        || (((ipack == 3) || (ipack == 4)) && (lda < 1)))
        || (((ipack == 5) || (ipack == 6)) && (lda < (kuu + 1))))
        || ((ipack == 7) && (lda < ((kll + kuu) + 1))))
    {
        info = -(26);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(info);
        }
    }
    fulbnd = false;
    if ((kuu == (n - 1)) && (kll == (m - 1))) {
        fulbnd = true;
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, 4, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            iseed[i] = (i32::abs(iseed[i]) % 4096);

            i += st_;
        }
    }
    iseed[4_i32] = ((2 * (iseed[4_i32] / 2)) + 1);
    {
        zlatm1(mode, cond, irsign, idist, iseed, d, mnmin)?;
        info = 0;
    }
    if (info != 0) {
        info = 1;
        {
            return Ok(info);
        }
    }
    if (((mode != 0) && (mode != -(6))) && (mode != 6)) {
        temp = d[1_i32].modulus();
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, mnmin, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                temp = fmax(temp, d[i].modulus());

                i += st_;
            }
        }
        if ((temp == zero) && (dmax != czero)) {
            info = 2;
            {
                return Ok(info);
            }
        }
        if (temp != zero) {
            calpha = dmax.fortran_div(T::from_real(temp));
        } else {
            calpha = cone;
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, mnmin, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                d[i] = (calpha * d[i]);

                i += st_;
            }
        }
    }
    if (isym == 0) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, mnmin, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                d[i] = T::from_real((d[i]).real_part());

                i += st_;
            }
        }
    }
    if (((((igrade == 1) || (igrade == 3)) || (igrade == 4)) || (igrade == 5)) || (igrade == 6)) {
        {
            zlatm1(model, condl, 0, idist, iseed, dl, m)?;
            info = 0;
        }
        if (info != 0) {
            info = 3;
            {
                return Ok(info);
            }
        }
    }
    if ((igrade == 2) || (igrade == 3)) {
        {
            zlatm1(moder, condr, 0, idist, iseed, dr, n)?;
            info = 0;
        }
        if (info != 0) {
            info = 4;
            {
                return Ok(info);
            }
        }
    }
    if (ipvtng > 0) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, npvts, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                iwork[i] = i;

                i += st_;
            }
        }
        if fulbnd {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, npvts, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    k = ipivot[i];
                    j = iwork[i];
                    iwork[i] = iwork[k];
                    iwork[k] = j;

                    i += st_;
                }
            }
        } else {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (npvts, 1, -(1));
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    k = ipivot[i];
                    j = iwork[i];
                    iwork[i] = iwork[k];
                    iwork[k] = j;

                    i += st_;
                }
            }
        }
    }
    if fulbnd {
        if (ipack == 0) {
            if (isym == 0) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                ctemp = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = zlatm3(
                                        m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                        igrade, dl, dr, ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };
                                a[(isub, jsub)] = ctemp;
                                a[(jsub, isub)] = (ctemp).conjugate();

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            } else if (isym == 1) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                ctemp = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = zlatm3(
                                        m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                        igrade, dl, dr, ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };
                                a[(isub, jsub)] = ctemp;

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            } else if (isym == 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                ctemp = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = zlatm3(
                                        m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                        igrade, dl, dr, ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };
                                a[(isub, jsub)] = ctemp;
                                a[(jsub, isub)] = ctemp;

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            }
        } else if (ipack == 1) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            ctemp = {
                                let w2_ = vwin(
                                    iwork,
                                    0,
                                    i32::min(
                                        iwork.len() as i32 - 0,
                                        i32::max(1, i32::max((m), (n))),
                                    ),
                                );
                                let r_ = zlatm3(
                                    m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                    igrade, dl, dr, ipvtng, &w2_, sparse,
                                )?;
                                r_
                            };
                            mnsub = imin(isub, jsub);
                            mxsub = imax(isub, jsub);
                            if ((mxsub == isub) && (isym == 0)) {
                                a[(mnsub, mxsub)] = (ctemp).conjugate();
                            } else {
                                a[(mnsub, mxsub)] = ctemp;
                            }
                            if (mnsub != mxsub) {
                                a[(mxsub, mnsub)] = czero;
                            }

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 2) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            ctemp = {
                                let w2_ = vwin(
                                    iwork,
                                    0,
                                    i32::min(
                                        iwork.len() as i32 - 0,
                                        i32::max(1, i32::max((m), (n))),
                                    ),
                                );
                                let r_ = zlatm3(
                                    m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                    igrade, dl, dr, ipvtng, &w2_, sparse,
                                )?;
                                r_
                            };
                            mnsub = imin(isub, jsub);
                            mxsub = imax(isub, jsub);
                            if ((mxsub == jsub) && (isym == 0)) {
                                a[(mxsub, mnsub)] = (ctemp).conjugate();
                            } else {
                                a[(mxsub, mnsub)] = ctemp;
                            }
                            if (mnsub != mxsub) {
                                a[(mnsub, mxsub)] = czero;
                            }

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 3) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            ctemp = {
                                let w2_ = vwin(
                                    iwork,
                                    0,
                                    i32::min(
                                        iwork.len() as i32 - 0,
                                        i32::max(1, i32::max((m), (n))),
                                    ),
                                );
                                let r_ = zlatm3(
                                    m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                    igrade, dl, dr, ipvtng, &w2_, sparse,
                                )?;
                                r_
                            };
                            mnsub = imin(isub, jsub);
                            mxsub = imax(isub, jsub);
                            k = (((mxsub * (mxsub - 1)) / 2) + mnsub);
                            jjsub = (((k - 1) / lda) + 1);
                            iisub = (k - (lda * (jjsub - 1)));
                            if ((mxsub == isub) && (isym == 0)) {
                                a[(iisub, jjsub)] = (ctemp).conjugate();
                            } else {
                                a[(iisub, jjsub)] = ctemp;
                            }

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 4) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            ctemp = {
                                let w2_ = vwin(
                                    iwork,
                                    0,
                                    i32::min(
                                        iwork.len() as i32 - 0,
                                        i32::max(1, i32::max((m), (n))),
                                    ),
                                );
                                let r_ = zlatm3(
                                    m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                    igrade, dl, dr, ipvtng, &w2_, sparse,
                                )?;
                                r_
                            };
                            mnsub = imin(isub, jsub);
                            mxsub = imax(isub, jsub);
                            if (mnsub == 1) {
                                k = mxsub;
                            } else {
                                k = ((((((n * (n + 1)) / 2)
                                    - ((((n - mnsub) + 1) * ((n - mnsub) + 2)) / 2))
                                    + mxsub)
                                    - mnsub)
                                    + 1);
                            }
                            jjsub = (((k - 1) / lda) + 1);
                            iisub = (k - (lda * (jjsub - 1)));
                            if ((mxsub == jsub) && (isym == 0)) {
                                a[(iisub, jjsub)] = (ctemp).conjugate();
                            } else {
                                a[(iisub, jjsub)] = ctemp;
                            }

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 5) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((j - kuu), j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            if (i < 1) {
                                a[(((j - i) + 1), (i + n))] = czero;
                            } else {
                                ctemp = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = zlatm3(
                                        m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                        igrade, dl, dr, ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };
                                mnsub = imin(isub, jsub);
                                mxsub = imax(isub, jsub);
                                if ((mxsub == jsub) && (isym == 0)) {
                                    a[(((mxsub - mnsub) + 1), mnsub)] = (ctemp).conjugate();
                                } else {
                                    a[(((mxsub - mnsub) + 1), mnsub)] = ctemp;
                                }
                            }

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 6) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((j - kuu), j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            ctemp = {
                                let w2_ = vwin(
                                    iwork,
                                    0,
                                    i32::min(
                                        iwork.len() as i32 - 0,
                                        i32::max(1, i32::max((m), (n))),
                                    ),
                                );
                                let r_ = zlatm3(
                                    m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                    igrade, dl, dr, ipvtng, &w2_, sparse,
                                )?;
                                r_
                            };
                            mnsub = imin(isub, jsub);
                            mxsub = imax(isub, jsub);
                            if ((mxsub == isub) && (isym == 0)) {
                                a[((((mnsub - mxsub) + kuu) + 1), mxsub)] = (ctemp).conjugate();
                            } else {
                                a[((((mnsub - mxsub) + kuu) + 1), mxsub)] = ctemp;
                            }

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 7) {
            if (isym != 1) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((j - kuu), j, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                ctemp = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = zlatm3(
                                        m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                        igrade, dl, dr, ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };
                                mnsub = imin(isub, jsub);
                                mxsub = imax(isub, jsub);
                                if (i < 1) {
                                    a[((((j - i) + 1) + kuu), (i + n))] = czero;
                                }
                                if ((mxsub == isub) && (isym == 0)) {
                                    a[((((mnsub - mxsub) + kuu) + 1), mxsub)] = (ctemp).conjugate();
                                } else {
                                    a[((((mnsub - mxsub) + kuu) + 1), mxsub)] = ctemp;
                                }
                                if ((i >= 1) && (mnsub != mxsub)) {
                                    if ((mnsub == isub) && (isym == 0)) {
                                        a[((((mxsub - mnsub) + 1) + kuu), mnsub)] =
                                            (ctemp).conjugate();
                                    } else {
                                        a[((((mxsub - mnsub) + 1) + kuu), mnsub)] = ctemp;
                                    }
                                }

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            } else if (isym == 1) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((j - kuu), (j + kll), 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                ctemp = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = zlatm3(
                                        m, n, i, j, &mut isub, &mut jsub, kl, ku, idist, iseed, d,
                                        igrade, dl, dr, ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };
                                a[((((isub - jsub) + kuu) + 1), jsub)] = ctemp;

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            }
        }
    } else {
        if (ipack == 0) {
            if (isym == 0) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                a[(i, j)] = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = zlatm2(
                                        m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr,
                                        ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };
                                a[(j, i)] = (a[(i, j)]).conjugate();

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            } else if (isym == 1) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                a[(i, j)] = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = zlatm2(
                                        m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr,
                                        ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            } else if (isym == 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                a[(i, j)] = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = zlatm2(
                                        m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr,
                                        ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };
                                a[(j, i)] = a[(i, j)];

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            }
        } else if (ipack == 1) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            a[(i, j)] = {
                                let w2_ = vwin(
                                    iwork,
                                    0,
                                    i32::min(
                                        iwork.len() as i32 - 0,
                                        i32::max(1, i32::max((m), (n))),
                                    ),
                                );
                                let r_ = zlatm2(
                                    m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr, ipvtng,
                                    &w2_, sparse,
                                )?;
                                r_
                            };
                            if (i != j) {
                                a[(j, i)] = czero;
                            }

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 2) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            if (isym == 0) {
                                a[(j, i)] = ({
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = zlatm2(
                                        m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr,
                                        ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                })
                                .conjugate();
                            } else {
                                a[(j, i)] = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = zlatm2(
                                        m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr,
                                        ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };
                            }
                            if (i != j) {
                                a[(i, j)] = czero;
                            }

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 3) {
            isub = 0;
            jsub = 1;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            isub = (isub + 1);
                            if (isub > lda) {
                                isub = 1;
                                jsub = (jsub + 1);
                            }
                            a[(isub, jsub)] = {
                                let w2_ = vwin(
                                    iwork,
                                    0,
                                    i32::min(
                                        iwork.len() as i32 - 0,
                                        i32::max(1, i32::max((m), (n))),
                                    ),
                                );
                                let r_ = zlatm2(
                                    m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr, ipvtng,
                                    &w2_, sparse,
                                )?;
                                r_
                            };

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 4) {
            if ((isym == 0) || (isym == 2)) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                if (i == 1) {
                                    k = j;
                                } else {
                                    k = ((((((n * (n + 1)) / 2)
                                        - ((((n - i) + 1) * ((n - i) + 2)) / 2))
                                        + j)
                                        - i)
                                        + 1);
                                }
                                jsub = (((k - 1) / lda) + 1);
                                isub = (k - (lda * (jsub - 1)));
                                a[(isub, jsub)] = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = zlatm2(
                                        m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr,
                                        ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };
                                if (isym == 0) {
                                    a[(isub, jsub)] = (a[(isub, jsub)]).conjugate();
                                }

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            } else {
                isub = 0;
                jsub = 1;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (j, m, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                isub = (isub + 1);
                                if (isub > lda) {
                                    isub = 1;
                                    jsub = (jsub + 1);
                                }
                                a[(isub, jsub)] = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = zlatm2(
                                        m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr,
                                        ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            }
        } else if (ipack == 5) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((j - kuu), j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            if (i < 1) {
                                a[(((j - i) + 1), (i + n))] = czero;
                            } else {
                                if (isym == 0) {
                                    a[(((j - i) + 1), i)] = ({
                                        let w2_ = vwin(
                                            iwork,
                                            0,
                                            i32::min(
                                                iwork.len() as i32 - 0,
                                                i32::max(1, i32::max((m), (n))),
                                            ),
                                        );
                                        let r_ = zlatm2(
                                            m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr,
                                            ipvtng, &w2_, sparse,
                                        )?;
                                        r_
                                    })
                                    .conjugate();
                                } else {
                                    a[(((j - i) + 1), i)] = {
                                        let w2_ = vwin(
                                            iwork,
                                            0,
                                            i32::min(
                                                iwork.len() as i32 - 0,
                                                i32::max(1, i32::max((m), (n))),
                                            ),
                                        );
                                        let r_ = zlatm2(
                                            m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr,
                                            ipvtng, &w2_, sparse,
                                        )?;
                                        r_
                                    };
                                }
                            }

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 6) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((j - kuu), j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            a[((((i - j) + kuu) + 1), j)] = {
                                let w2_ = vwin(
                                    iwork,
                                    0,
                                    i32::min(
                                        iwork.len() as i32 - 0,
                                        i32::max(1, i32::max((m), (n))),
                                    ),
                                );
                                let r_ = zlatm2(
                                    m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr, ipvtng,
                                    &w2_, sparse,
                                )?;
                                r_
                            };

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 7) {
            if (isym != 1) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((j - kuu), j, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                a[((((i - j) + kuu) + 1), j)] = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = zlatm2(
                                        m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr,
                                        ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };
                                if (i < 1) {
                                    a[((((j - i) + 1) + kuu), (i + n))] = czero;
                                }
                                if ((i >= 1) && (i != j)) {
                                    if (isym == 0) {
                                        a[((((j - i) + 1) + kuu), i)] =
                                            (a[((((i - j) + kuu) + 1), j)]).conjugate();
                                    } else {
                                        a[((((j - i) + 1) + kuu), i)] =
                                            a[((((i - j) + kuu) + 1), j)];
                                    }
                                }

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            } else if (isym == 1) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((j - kuu), (j + kll), 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                a[((((i - j) + kuu) + 1), j)] = {
                                    let w2_ = vwin(
                                        iwork,
                                        0,
                                        i32::min(
                                            iwork.len() as i32 - 0,
                                            i32::max(1, i32::max((m), (n))),
                                        ),
                                    );
                                    let r_ = zlatm2(
                                        m, n, i, j, kl, ku, idist, iseed, d, igrade, dl, dr,
                                        ipvtng, &w2_, sparse,
                                    )?;
                                    r_
                                };

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            }
        }
    }
    if (ipack == 0) {
        onorm = {
            let w2_n = (tempa.len() as i32 - 0).max(1);
            let mut w2_ = vwin(tempa, 0, i32::min(w2_n, i32::max(1, i32::max((m), (n)))));
            let w2_o = w2_.clone();
            let r_ = zlange(Norm::Max, m, n, a, lda, &mut w2_);
            vput_(
                tempa,
                0,
                i32::min(w2_n, i32::max(1, i32::max((m), (n)))),
                &w2_,
                &w2_o,
            );
            r_
        };
    } else if (ipack == 1) {
        onorm = {
            let w2_n = (tempa.len() as i32 - 0).max(1);
            let mut w2_ = vwin(tempa, 0, i32::min(w2_n, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let r_ = zlansy(Norm::Max, Uplo::Upper, n, a, lda, &mut w2_);
            vput_(tempa, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
            r_
        };
    } else if (ipack == 2) {
        onorm = {
            let w2_n = (tempa.len() as i32 - 0).max(1);
            let mut w2_ = vwin(tempa, 0, i32::min(w2_n, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let r_ = zlansy(Norm::Max, Uplo::Lower, n, a, lda, &mut w2_);
            vput_(tempa, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
            r_
        };
    } else if (ipack == 3) {
        onorm = {
            let w2_ = vwin(
                a,
                0,
                i32::min(a.len() as i32 - 0, i32::max(1, (n) * ((n) + 1) / 2)),
            );
            let w4_n = (tempa.len() as i32 - 0).max(1);
            let mut w4_ = vwin(tempa, 0, i32::min(w4_n, i32::max(1, (n))));
            let w4_o = w4_.clone();
            let r_ = zlansp(Norm::Max, Uplo::Upper, n, &w2_, &mut w4_);
            vput_(tempa, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
            r_
        };
    } else if (ipack == 4) {
        onorm = {
            let w2_ = vwin(
                a,
                0,
                i32::min(a.len() as i32 - 0, i32::max(1, (n) * ((n) + 1) / 2)),
            );
            let w4_n = (tempa.len() as i32 - 0).max(1);
            let mut w4_ = vwin(tempa, 0, i32::min(w4_n, i32::max(1, (n))));
            let w4_o = w4_.clone();
            let r_ = zlansp(Norm::Max, Uplo::Lower, n, &w2_, &mut w4_);
            vput_(tempa, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
            r_
        };
    } else if (ipack == 5) {
        onorm = {
            let w2_n = (tempa.len() as i32 - 0).max(1);
            let mut w2_ = vwin(tempa, 0, i32::min(w2_n, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let r_ = zlansb(Norm::Max, Uplo::Lower, n, kll, a, lda, &mut w2_);
            vput_(tempa, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
            r_
        };
    } else if (ipack == 6) {
        onorm = {
            let w2_n = (tempa.len() as i32 - 0).max(1);
            let mut w2_ = vwin(tempa, 0, i32::min(w2_n, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let r_ = zlansb(Norm::Max, Uplo::Upper, n, kuu, a, lda, &mut w2_);
            vput_(tempa, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
            r_
        };
    } else if (ipack == 7) {
        onorm = {
            let w2_n = (tempa.len() as i32 - 0).max(1);
            let mut w2_ = vwin(tempa, 0, i32::min(w2_n, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let r_ = zlangb(Norm::Max, n, kll, kuu, a, lda, &mut w2_);
            vput_(tempa, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
            r_
        };
    }
    if (anorm >= zero) {
        if ((anorm > zero) && (onorm == zero)) {
            info = 5;
            {
                return Ok(info);
            }
        } else if (((anorm > one) && (onorm < one)) || ((anorm < one) && (onorm > one))) {
            if (ipack <= 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            );
                            let w2_o = w2_.clone();
                            zdscal(m, (one / onorm), &mut w2_, 1);
                            vput_(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                                &w2_,
                                &w2_o,
                            );
                        }
                        {
                            let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            );
                            let w2_o = w2_.clone();
                            zdscal(m, anorm, &mut w2_, 1);
                            vput_(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                                &w2_,
                                &w2_o,
                            );
                        }

                        j += st_;
                    }
                }
            } else if ((ipack == 3) || (ipack == 4)) {
                {
                    let w2_n = (1 + ((((n * (n + 1)) / 2) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        a,
                        0,
                        i32::min(
                            w2_n,
                            i32::max(1, 1 + (((n * (n + 1)) / 2) - 1) * i32::abs((1))),
                        ),
                    );
                    let w2_o = w2_.clone();
                    zdscal(((n * (n + 1)) / 2), (one / onorm), &mut w2_, 1);
                    vput_(
                        a,
                        0,
                        i32::min(
                            w2_n,
                            i32::max(1, 1 + (((n * (n + 1)) / 2) - 1) * i32::abs((1))),
                        ),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_n = (1 + ((((n * (n + 1)) / 2) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        a,
                        0,
                        i32::min(
                            w2_n,
                            i32::max(1, 1 + (((n * (n + 1)) / 2) - 1) * i32::abs((1))),
                        ),
                    );
                    let w2_o = w2_.clone();
                    zdscal(((n * (n + 1)) / 2), anorm, &mut w2_, 1);
                    vput_(
                        a,
                        0,
                        i32::min(
                            w2_n,
                            i32::max(1, 1 + (((n * (n + 1)) / 2) - 1) * i32::abs((1))),
                        ),
                        &w2_,
                        &w2_o,
                    );
                }
            } else if (ipack >= 5) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let w2_n = (1 + ((((kll + kuu) + 1) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((kll + kuu) + 1) - 1) * i32::abs((1))),
                                ),
                            );
                            let w2_o = w2_.clone();
                            zdscal(((kll + kuu) + 1), (one / onorm), &mut w2_, 1);
                            vput_(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((kll + kuu) + 1) - 1) * i32::abs((1))),
                                ),
                                &w2_,
                                &w2_o,
                            );
                        }
                        {
                            let w2_n = (1 + ((((kll + kuu) + 1) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((kll + kuu) + 1) - 1) * i32::abs((1))),
                                ),
                            );
                            let w2_o = w2_.clone();
                            zdscal(((kll + kuu) + 1), anorm, &mut w2_, 1);
                            vput_(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((kll + kuu) + 1) - 1) * i32::abs((1))),
                                ),
                                &w2_,
                                &w2_o,
                            );
                        }

                        j += st_;
                    }
                }
            }
        } else {
            if (ipack <= 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            );
                            let w2_o = w2_.clone();
                            zdscal(m, (anorm / onorm), &mut w2_, 1);
                            vput_(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                                &w2_,
                                &w2_o,
                            );
                        }

                        j += st_;
                    }
                }
            } else if ((ipack == 3) || (ipack == 4)) {
                {
                    let w2_n = (1 + ((((n * (n + 1)) / 2) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        a,
                        0,
                        i32::min(
                            w2_n,
                            i32::max(1, 1 + (((n * (n + 1)) / 2) - 1) * i32::abs((1))),
                        ),
                    );
                    let w2_o = w2_.clone();
                    zdscal(((n * (n + 1)) / 2), (anorm / onorm), &mut w2_, 1);
                    vput_(
                        a,
                        0,
                        i32::min(
                            w2_n,
                            i32::max(1, 1 + (((n * (n + 1)) / 2) - 1) * i32::abs((1))),
                        ),
                        &w2_,
                        &w2_o,
                    );
                }
            } else if (ipack >= 5) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let w2_n = (1 + ((((kll + kuu) + 1) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((kll + kuu) + 1) - 1) * i32::abs((1))),
                                ),
                            );
                            let w2_o = w2_.clone();
                            zdscal(((kll + kuu) + 1), (anorm / onorm), &mut w2_, 1);
                            vput_(
                                a,
                                (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((kll + kuu) + 1) - 1) * i32::abs((1))),
                                ),
                                &w2_,
                                &w2_o,
                            );
                        }

                        j += st_;
                    }
                }
            }
        }
    }

    Ok(info)
}
