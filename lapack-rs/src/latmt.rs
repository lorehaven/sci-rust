//! Generates a random matrix with given singular values, rank and storage.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//!
//! SLATMT generates random matrices with specified singular values
//! (or symmetric/hermitian with specified eigenvalues)
//! for testing LAPACK programs.
//!
//! SLATMT operates by applying the following sequence of
//! operations:
//!
//! Set the diagonal to D, where D may be input or
//! computed according to MODE, COND, DMAX, and SYM
//! as described below.
//!
//! Generate a matrix with the appropriate band structure, by one
//! of two methods:
//!
//! Method A:
//! Generate a dense M x N matrix by multiplying D on the left
//! and the right by random unitary matrices, then:
//!
//! Reduce the bandwidth according to KL and KU, using
//! Householder transformations.
//!
//! Method B:
//! Convert the bandwidth-0 (i.e., diagonal) matrix to a
//! bandwidth-1 matrix using Givens rotations, "chasing"
//! out-of-band elements back, much as in QR; then
//! convert the bandwidth-1 to a bandwidth-2 matrix, etc.
//! Note that for reasonably small bandwidths (relative to
//! M and N) this requires less storage, as a dense matrix
//! is not generated.  Also, for symmetric matrices, only
//! one triangle is generated.
//!
//! Method A is chosen if the bandwidth is a large fraction of the
//! order of the matrix, and LDA is at least M (so a dense
//! matrix can be stored.)  Method B is chosen if the bandwidth
//! is small (< 1/2 N for symmetric, < .3 N+M for
//! non-symmetric), or LDA is less than M and not less than the
//! bandwidth.
//!
//! Pack the matrix if desired. Options specified by PACK are:
//! no packing
//! zero out upper half (if symmetric)
//! zero out lower half (if symmetric)
//! store the upper half columnwise (if symmetric or upper
//! triangular)
//! store the lower half columnwise (if symmetric or lower
//! triangular)
//! store the lower triangle in banded format (if symmetric
//! or lower triangular)
//! store the upper triangle in banded format (if symmetric
//! or upper triangular)
//! store the entire matrix in banded format
//! If Method B is chosen, and band format is specified, then the
//! matrix will be generated in the band format, so no repacking
//! will be necessary.
//!
//! # Arguments
//! - `m`: `[in]`
//!   Type: INTEGER
//!   The number of rows of A. Not modified.
//! - `n`: `[in]`
//!   Type: INTEGER
//!   The number of columns of A. Not modified.
//! - `dist`: `[in]`
//!   Type: CHARACTER*1
//!   On entry, DIST specifies the type of distribution to be used
//!   to generate the random eigen-/singular values.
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
//!   exit, and can be used in the next call to SLATMT
//!   to continue the same random number sequence.
//!   Changed on exit.
//! - `sym`: `[in]`
//!   Type: CHARACTER*1
//!   If SYM='S' or 'H', the generated matrix is symmetric, with
//!   eigenvalues specified by D, COND, MODE, and DMAX; they
//!   may be positive, negative, or zero.
//!   If SYM='P', the generated matrix is symmetric, with
//!   eigenvalues (= singular values) specified by D, COND,
//!   MODE, and DMAX; they will not be negative.
//!   If SYM='N', the generated matrix is nonsymmetric, with
//!   singular values specified by D, COND, MODE, and DMAX;
//!   they will not be negative.
//!   Not modified.
//! - `d`: `[in,out]`
//!   Type: REAL array, dimension ( MIN( M , N ) )
//!   This array is used to specify the singular values or
//!   eigenvalues of A (see SYM, above.)  If MODE=0, then D is
//!   assumed to contain the singular/eigenvalues, otherwise
//!   they will be computed according to MODE, COND, and DMAX,
//!   and placed in D.
//!   Modified if MODE is nonzero.
//! - `mode`: `[in]`
//!   Type: INTEGER
//!   On entry this describes how the singular/eigenvalues are to
//!   be specified:
//!   MODE = 0 means use D as input
//!   MODE = 1 sets D(1)=1 and D(2:RANK)=1.0/COND
//!   MODE = 2 sets D(1:RANK-1)=1 and D(RANK)=1.0/COND
//!   MODE = 3 sets D(I)=COND**(-(I-1)/(RANK-1))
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
//!   If SYM='S' or 'H', and MODE is neither 0, 6, nor -6, then
//!   the elements of D will also be multiplied by a random
//!   sign (i.e., +1 or -1.)
//!   Not modified.
//! - `cond`: `[in]`
//!   Type: REAL
//!   On entry, this is used as described under MODE above.
//!   If used, it must be >= 1. Not modified.
//! - `dmax`: `[in]`
//!   Type: REAL
//!   If MODE is neither -6, 0 nor 6, the contents of D, as
//!   computed according to MODE and COND, will be scaled by
//!   DMAX / max(abs(D(i))); thus, the maximum absolute eigen- or
//!   singular value (which is to say the norm) will be abs(DMAX).
//!   Note that DMAX need not be positive: if DMAX is negative
//!   (or zero), D will be scaled by a negative number (or zero).
//!   Not modified.
//! - `rank`: `[in]`
//!   Type: INTEGER
//!   The rank of matrix to be generated for modes 1,2,3 only.
//!   D( RANK+1:N ) = 0.
//!   Not modified.
//! - `kl`: `[in]`
//!   Type: INTEGER
//!   This specifies the lower bandwidth of the  matrix. For
//!   example, KL=0 implies upper triangular, KL=1 implies upper
//!   Hessenberg, and KL being at least M-1 means that the matrix
//!   has full lower bandwidth.  KL must equal KU if the matrix
//!   is symmetric.
//!   Not modified.
//! - `ku`: `[in]`
//!   Type: INTEGER
//!   This specifies the upper bandwidth of the  matrix. For
//!   example, KU=0 implies lower triangular, KU=1 implies lower
//!   Hessenberg, and KU being at least N-1 means that the matrix
//!   has full upper bandwidth.  KL must equal KU if the matrix
//!   is symmetric.
//!   Not modified.
//! - `pack`: `[in]`
//!   Type: CHARACTER*1
//!   This specifies packing of matrix as follows:
//!   'N' => no packing
//!   'U' => zero out all subdiagonal entries (if symmetric)
//!   'L' => zero out all superdiagonal entries (if symmetric)
//!   'C' => store the upper triangle columnwise
//!   (only if the matrix is symmetric or upper triangular)
//!   'R' => store the lower triangle columnwise
//!   (only if the matrix is symmetric or lower triangular)
//!   'B' => store the lower triangle in band storage scheme
//!   (only if matrix symmetric or lower triangular)
//!   'Q' => store the upper triangle in band storage scheme
//!   (only if matrix symmetric or upper triangular)
//!   'Z' => store the entire matrix in band storage scheme
//!   (pivoting can be provided for by using this
//!   option to store A in the trailing rows of
//!   the allocated storage)
//!   Using these options, the various LAPACK packed and banded
//!   storage schemes can be obtained:
//!   GB               - use 'Z'
//!   PB, SB or TB     - use 'B' or 'Q'
//!   PP, SP or TP     - use 'C' or 'R'
//!   If two calls to SLATMT differ only in the PACK parameter,
//!   they will generate mathematically equivalent matrices.
//!   Not modified.
//! - `a`: `[in,out]`
//!   Type: REAL array, dimension ( LDA, N )
//!   On exit A is the desired test matrix.  A is first generated
//!   in full (unpacked) form, and then packed, if so specified
//!   by PACK.  Thus, the first M elements of the first N
//!   columns will always be modified.  If PACK specifies a
//!   packed or banded storage scheme, all LDA elements of the
//!   first N columns will be modified; the elements of the
//!   array which do not correspond to elements of the generated
//!   matrix are set to zero.
//!   Modified.
//! - `lda`: `[in]`
//!   Type: INTEGER
//!   LDA specifies the first dimension of A as declared in the
//!   calling program.  If PACK='N', 'U', 'L', 'C', or 'R', then
//!   LDA must be at least M.  If PACK='B' or 'Q', then LDA must
//!   be at least MIN( KL, M-1) (which is equal to MIN(KU,N-1)).
//!   If PACK='Z', LDA must be large enough to hold the packed
//!   array: MIN( KU, N-1) + MIN( KL, M-1) + 1.
//!   Not modified.
//! - `work`: `[out]`
//!   Type: REAL array, dimension ( 3*MAX( N , M ) )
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
use num::complex::Complex;
use num::{One, Zero};

use crate::blas::copy::{dcopy, scopy};
use crate::blas::lsame::lsame;
use crate::blas::scal::{dscal, sscal};
use crate::error::{LapackError, Result};
use crate::helpers::win::{mput_, mwin, orm_query, vput_, vwin};
use crate::ilaenv::ilaenv;
use crate::lagge::{clagge, dlagge, slagge, zlagge};
use crate::laghe::{claghe, zlaghe};
use crate::lagsy::{clagsy, dlagsy, slagsy, zlagsy};
use crate::lamch::MachineParam;
use crate::larnd::{clarnd, dlarnd, slarnd, zlarnd};
use crate::larot::{clarot, dlarot, slarot, zlarot};
use crate::lartg::{clartg, dlartg, slartg, zlartg};
use crate::laset::{claset, dlaset, slaset, zlaset};
use crate::latm7::{dlatm7, slatm7};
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

/// Real Single Precision implementation of `slatmt`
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
pub fn slatmt(
    m: i32,
    n: i32,
    dist: char,
    mut iseed: &mut Fa<i32>,
    sym: char,
    mut d: &mut Fa<f32>,
    mode: i32,
    cond: f32,
    dmax: f32,
    rank: i32,
    kl: i32,
    ku: i32,
    pack: char,
    mut a: &mut Fa<f32>,
    lda: i32,
    mut work: &mut Fa<f32>,
) -> Result<i32> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut alpha: f32 = zero;
    let mut angle: f32 = zero;
    let mut c: f32 = zero;
    let mut dummy: f32 = zero;
    let mut extra: f32 = zero;
    let mut s: f32 = zero;
    let mut temp: f32 = zero;
    let mut i: i32 = 0;
    let mut ic: i32 = 0;
    let mut icol: i32 = 0;
    let mut idist: i32 = 0;
    let mut iendch: i32 = 0;
    let mut iinfo: i32 = 0;
    let mut il: i32 = 0;
    let mut ilda: i32 = 0;
    let mut ioffg: i32 = 0;
    let mut ioffst: i32 = 0;
    let mut ipack: i32 = 0;
    let mut ipackg: i32 = 0;
    let mut ir: i32 = 0;
    let mut ir1: i32 = 0;
    let mut ir2: i32 = 0;
    let mut irow: i32 = 0;
    let mut irsign: i32 = 0;
    let mut iskew: i32 = 0;
    let mut isym: i32 = 0;
    let mut isympk: i32 = 0;
    let mut j: i32 = 0;
    let mut jc: i32 = 0;
    let mut jch: i32 = 0;
    let mut jkl: i32 = 0;
    let mut jku: i32 = 0;
    let mut jr: i32 = 0;
    let mut k: i32 = 0;
    let mut llb: i32 = 0;
    let mut minlda: i32 = 0;
    let mut mnmin: i32 = 0;
    let mut mr: i32 = 0;
    let mut nc: i32 = 0;
    let mut uub: i32 = 0;
    let mut givens: bool = false;
    let mut ilextr: bool = false;
    let mut iltemp: bool = false;
    let mut topdwn: bool = false;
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
    if lsame(sym, 'N') {
        isym = 1;
        irsign = 0;
    } else if lsame(sym, 'P') {
        isym = 2;
        irsign = 0;
    } else if lsame(sym, 'S') {
        isym = 2;
        irsign = 1;
    } else if lsame(sym, 'H') {
        isym = 2;
        irsign = 1;
    } else {
        isym = -(1);
    }
    isympk = 0;
    if lsame(pack, 'N') {
        ipack = 0;
    } else if lsame(pack, 'U') {
        ipack = 1;
        isympk = 1;
    } else if lsame(pack, 'L') {
        ipack = 2;
        isympk = 1;
    } else if lsame(pack, 'C') {
        ipack = 3;
        isympk = 2;
    } else if lsame(pack, 'R') {
        ipack = 4;
        isympk = 3;
    } else if lsame(pack, 'B') {
        ipack = 5;
        isympk = 3;
    } else if lsame(pack, 'Q') {
        ipack = 6;
        isympk = 2;
    } else if lsame(pack, 'Z') {
        ipack = 7;
    } else {
        ipack = -(1);
    }
    mnmin = imin(m, n);
    llb = imin(kl, (m - 1));
    uub = imin(ku, (n - 1));
    mr = imin(m, (n + llb));
    nc = imin(n, (m + uub));
    if ((ipack == 5) || (ipack == 6)) {
        minlda = (uub + 1);
    } else if (ipack == 7) {
        minlda = ((llb + uub) + 1);
    } else {
        minlda = m;
    }
    givens = false;
    if (isym == 1) {
        if (fr((llb + uub)) < (lit(0.3) * fr(imax(1, (mr + nc))))) {
            givens = true;
        }
    } else {
        if ((2 * llb) < m) {
            givens = true;
        }
    }
    if ((lda < m) && (lda >= minlda)) {
        givens = true;
    }
    if (m < 0) {
        info = -(1);
    } else if ((m != n) && (isym != 1)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (idist == -(1)) {
        info = -(3);
    } else if (isym == -(1)) {
        info = -(5);
    } else if (i32::abs(mode) > 6) {
        info = -(7);
    } else if (((mode != 0) && (i32::abs(mode) != 6)) && (cond < one)) {
        info = -(8);
    } else if (kl < 0) {
        info = -(10);
    } else if ((ku < 0) || ((isym != 1) && (kl != ku))) {
        info = -(11);
    } else if (((((ipack == -(1)) || ((isympk == 1) && (isym == 1)))
        || (((isympk == 2) && (isym == 1)) && (kl > 0)))
        || (((isympk == 3) && (isym == 1)) && (ku > 0)))
        || ((isympk != 0) && (m != n)))
    {
        info = -(12);
    } else if (lda < imax(1, minlda)) {
        info = -(14);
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
        slatm7(mode, cond, irsign, idist, iseed, d, mnmin, rank)?;
        iinfo = 0;
    }
    if (iinfo != 0) {
        info = 1;
        {
            return Ok(info);
        }
    }
    if ((d[1_i32]).abs() <= (d[rank]).abs()) {
        topdwn = true;
    } else {
        topdwn = false;
    }
    if ((mode != 0) && (i32::abs(mode) != 6)) {
        temp = (d[1_i32]).abs();
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, rank, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                temp = fmax(temp, (d[i]).abs());

                i += st_;
            }
        }
        if (temp > zero) {
            alpha = (dmax / temp);
        } else {
            info = 2;
            {
                return Ok(info);
            }
        }
        {
            sscal(rank, alpha, d, 1);
        }
    }
    if (ipack > 4) {
        ilda = (lda - 1);
        iskew = 1;
        if (ipack > 5) {
            ioffst = (uub + 1);
        } else {
            ioffst = 1;
        }
    } else {
        ilda = lda;
        iskew = 0;
        ioffst = 0;
    }
    ipackg = 0;
    {
        slaset(None, lda, n, zero, zero, a, lda);
    }
    if ((llb == 0) && (uub == 0)) {
        {
            let w2_n = (1 + (((mnmin) - 1) * i32::abs((ilda + 1)))).max(1);
            let mut w2_ = vwin(
                a,
                (((1 - iskew) + ioffst) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                w2_n,
            );
            let w2_o = w2_.clone();
            scopy(mnmin, d, 1, &mut w2_, (ilda + 1));
            vput_(
                a,
                (((1 - iskew) + ioffst) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                w2_n,
                &w2_,
                &w2_o,
            );
        }
        if ((ipack <= 2) || (ipack >= 5)) {
            ipackg = ipack;
        }
    } else if givens {
        if (isym == 1) {
            if (ipack > 4) {
                ipackg = ipack;
            } else {
                ipackg = 0;
            }
            {
                let w2_n = (1 + (((mnmin) - 1) * i32::abs((ilda + 1)))).max(1);
                let mut w2_ = vwin(
                    a,
                    (((1 - iskew) + ioffst) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                    w2_n,
                );
                let w2_o = w2_.clone();
                scopy(mnmin, d, 1, &mut w2_, (ilda + 1));
                vput_(
                    a,
                    (((1 - iskew) + ioffst) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                    w2_n,
                    &w2_,
                    &w2_o,
                );
            }
            if topdwn {
                jkl = 0;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, uub, 1);
                    jku = lo_;
                    while (st_ > 0 && jku <= hi_) || (st_ < 0 && jku >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) =
                                (1, ((imin((m + jku), n) + jkl) - 1), 1);
                            jr = lo_;
                            while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                                extra = zero;
                                angle = (lit(6.283185307179586) * {
                                    let r_ = slarnd(1, iseed);
                                    r_
                                });
                                c = (angle).cos();
                                s = (angle).sin();
                                icol = imax(1, (jr - jkl));
                                if (jr < m) {
                                    il = ((imin(n, (jr + jku)) + 1) - icol);
                                    {
                                        let w2_n = (a.len() as i32
                                            - (((jr - (iskew * icol)) + ioffst) - 1
                                                + (icol - 1) * (a.get_shape()[0] as i32)))
                                            .max(1);
                                        let mut w2_ = vwin(
                                            a,
                                            (((jr - (iskew * icol)) + ioffst) - 1
                                                + (icol - 1) * (a.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        slarot(
                                            true,
                                            (jr > jkl),
                                            false,
                                            il,
                                            c,
                                            s,
                                            &mut w2_,
                                            ilda,
                                            &mut extra,
                                            &mut dummy,
                                        )?;
                                        vput_(
                                            a,
                                            (((jr - (iskew * icol)) + ioffst) - 1
                                                + (icol - 1) * (a.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                    }
                                }
                                ir = jr;
                                ic = icol;
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) =
                                        ((jr - jkl), 1, (-(jkl) - jku));
                                    jch = lo_;
                                    while (st_ > 0 && jch <= hi_) || (st_ < 0 && jch >= hi_) {
                                        if (ir < m) {
                                            {
                                                slartg(
                                                    a[(
                                                        (((ir + 1) - (iskew * (ic + 1))) + ioffst),
                                                        (ic + 1),
                                                    )],
                                                    extra,
                                                    &mut c,
                                                    &mut s,
                                                    &mut dummy,
                                                );
                                            }
                                        }
                                        irow = imax(1, (jch - jku));
                                        il = ((ir + 2) - irow);
                                        temp = zero;
                                        iltemp = (jch > jku);
                                        {
                                            let w2_n = (a.len() as i32
                                                - (((irow - (iskew * ic)) + ioffst) - 1
                                                    + (ic - 1) * (a.get_shape()[0] as i32)))
                                                .max(1);
                                            let mut w2_ = vwin(
                                                a,
                                                (((irow - (iskew * ic)) + ioffst) - 1
                                                    + (ic - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                            );
                                            let w2_o = w2_.clone();
                                            slarot(
                                                false,
                                                iltemp,
                                                true,
                                                il,
                                                c,
                                                -(s),
                                                &mut w2_,
                                                ilda,
                                                &mut temp,
                                                &mut extra,
                                            )?;
                                            vput_(
                                                a,
                                                (((irow - (iskew * ic)) + ioffst) - 1
                                                    + (ic - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        if iltemp {
                                            {
                                                slartg(
                                                    a[(
                                                        (((irow + 1) - (iskew * (ic + 1)))
                                                            + ioffst),
                                                        (ic + 1),
                                                    )],
                                                    temp,
                                                    &mut c,
                                                    &mut s,
                                                    &mut dummy,
                                                );
                                            }
                                            icol = imax(1, ((jch - jku) - jkl));
                                            il = ((ic + 2) - icol);
                                            extra = zero;
                                            {
                                                let w2_n = (a.len() as i32
                                                    - (((irow - (iskew * icol)) + ioffst) - 1
                                                        + (icol - 1) * (a.get_shape()[0] as i32)))
                                                    .max(1);
                                                let mut w2_ = vwin(
                                                    a,
                                                    (((irow - (iskew * icol)) + ioffst) - 1
                                                        + (icol - 1) * (a.get_shape()[0] as i32)),
                                                    w2_n,
                                                );
                                                let w2_o = w2_.clone();
                                                slarot(
                                                    true,
                                                    (jch > (jku + jkl)),
                                                    true,
                                                    il,
                                                    c,
                                                    -(s),
                                                    &mut w2_,
                                                    ilda,
                                                    &mut extra,
                                                    &mut temp,
                                                )?;
                                                vput_(
                                                    a,
                                                    (((irow - (iskew * icol)) + ioffst) - 1
                                                        + (icol - 1) * (a.get_shape()[0] as i32)),
                                                    w2_n,
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ic = icol;
                                            ir = irow;
                                        }

                                        jch += st_;
                                    }
                                }

                                jr += st_;
                            }
                        }

                        jku += st_;
                    }
                }
                jku = uub;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, llb, 1);
                    jkl = lo_;
                    while (st_ > 0 && jkl <= hi_) || (st_ < 0 && jkl >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) =
                                (1, ((imin((n + jkl), m) + jku) - 1), 1);
                            jc = lo_;
                            while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                                extra = zero;
                                angle = (lit(6.283185307179586) * {
                                    let r_ = slarnd(1, iseed);
                                    r_
                                });
                                c = (angle).cos();
                                s = (angle).sin();
                                irow = imax(1, (jc - jku));
                                if (jc < n) {
                                    il = ((imin(m, (jc + jkl)) + 1) - irow);
                                    {
                                        let w2_n = (a.len() as i32
                                            - (((irow - (iskew * jc)) + ioffst) - 1
                                                + (jc - 1) * (a.get_shape()[0] as i32)))
                                            .max(1);
                                        let mut w2_ = vwin(
                                            a,
                                            (((irow - (iskew * jc)) + ioffst) - 1
                                                + (jc - 1) * (a.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        slarot(
                                            false,
                                            (jc > jku),
                                            false,
                                            il,
                                            c,
                                            s,
                                            &mut w2_,
                                            ilda,
                                            &mut extra,
                                            &mut dummy,
                                        )?;
                                        vput_(
                                            a,
                                            (((irow - (iskew * jc)) + ioffst) - 1
                                                + (jc - 1) * (a.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                    }
                                }
                                ic = jc;
                                ir = irow;
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) =
                                        ((jc - jku), 1, (-(jkl) - jku));
                                    jch = lo_;
                                    while (st_ > 0 && jch <= hi_) || (st_ < 0 && jch >= hi_) {
                                        if (ic < n) {
                                            {
                                                slartg(
                                                    a[(
                                                        (((ir + 1) - (iskew * (ic + 1))) + ioffst),
                                                        (ic + 1),
                                                    )],
                                                    extra,
                                                    &mut c,
                                                    &mut s,
                                                    &mut dummy,
                                                );
                                            }
                                        }
                                        icol = imax(1, (jch - jkl));
                                        il = ((ic + 2) - icol);
                                        temp = zero;
                                        iltemp = (jch > jkl);
                                        {
                                            let w2_n = (a.len() as i32
                                                - (((ir - (iskew * icol)) + ioffst) - 1
                                                    + (icol - 1) * (a.get_shape()[0] as i32)))
                                                .max(1);
                                            let mut w2_ = vwin(
                                                a,
                                                (((ir - (iskew * icol)) + ioffst) - 1
                                                    + (icol - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                            );
                                            let w2_o = w2_.clone();
                                            slarot(
                                                true,
                                                iltemp,
                                                true,
                                                il,
                                                c,
                                                -(s),
                                                &mut w2_,
                                                ilda,
                                                &mut temp,
                                                &mut extra,
                                            )?;
                                            vput_(
                                                a,
                                                (((ir - (iskew * icol)) + ioffst) - 1
                                                    + (icol - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        if iltemp {
                                            {
                                                slartg(
                                                    a[(
                                                        (((ir + 1) - (iskew * (icol + 1)))
                                                            + ioffst),
                                                        (icol + 1),
                                                    )],
                                                    temp,
                                                    &mut c,
                                                    &mut s,
                                                    &mut dummy,
                                                );
                                            }
                                            irow = imax(1, ((jch - jkl) - jku));
                                            il = ((ir + 2) - irow);
                                            extra = zero;
                                            {
                                                let w2_n = (a.len() as i32
                                                    - (((irow - (iskew * icol)) + ioffst) - 1
                                                        + (icol - 1) * (a.get_shape()[0] as i32)))
                                                    .max(1);
                                                let mut w2_ = vwin(
                                                    a,
                                                    (((irow - (iskew * icol)) + ioffst) - 1
                                                        + (icol - 1) * (a.get_shape()[0] as i32)),
                                                    w2_n,
                                                );
                                                let w2_o = w2_.clone();
                                                slarot(
                                                    false,
                                                    (jch > (jkl + jku)),
                                                    true,
                                                    il,
                                                    c,
                                                    -(s),
                                                    &mut w2_,
                                                    ilda,
                                                    &mut extra,
                                                    &mut temp,
                                                )?;
                                                vput_(
                                                    a,
                                                    (((irow - (iskew * icol)) + ioffst) - 1
                                                        + (icol - 1) * (a.get_shape()[0] as i32)),
                                                    w2_n,
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ic = icol;
                                            ir = irow;
                                        }

                                        jch += st_;
                                    }
                                }

                                jc += st_;
                            }
                        }

                        jkl += st_;
                    }
                }
            } else {
                jkl = 0;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, uub, 1);
                    jku = lo_;
                    while (st_ > 0 && jku <= hi_) || (st_ < 0 && jku >= hi_) {
                        iendch = (imin(m, (n + jkl)) - 1);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) =
                                ((imin((m + jku), n) - 1), (1 - jkl), -(1));
                            jc = lo_;
                            while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                                extra = zero;
                                angle = (lit(6.283185307179586) * {
                                    let r_ = slarnd(1, iseed);
                                    r_
                                });
                                c = (angle).cos();
                                s = (angle).sin();
                                irow = imax(1, ((jc - jku) + 1));
                                if (jc > 0) {
                                    il = ((imin(m, ((jc + jkl) + 1)) + 1) - irow);
                                    {
                                        let w2_n = (a.len() as i32
                                            - (((irow - (iskew * jc)) + ioffst) - 1
                                                + (jc - 1) * (a.get_shape()[0] as i32)))
                                            .max(1);
                                        let mut w2_ = vwin(
                                            a,
                                            (((irow - (iskew * jc)) + ioffst) - 1
                                                + (jc - 1) * (a.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        slarot(
                                            false,
                                            false,
                                            ((jc + jkl) < m),
                                            il,
                                            c,
                                            s,
                                            &mut w2_,
                                            ilda,
                                            &mut dummy,
                                            &mut extra,
                                        )?;
                                        vput_(
                                            a,
                                            (((irow - (iskew * jc)) + ioffst) - 1
                                                + (jc - 1) * (a.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                    }
                                }
                                ic = jc;
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) =
                                        ((jc + jkl), iendch, (jkl + jku));
                                    jch = lo_;
                                    while (st_ > 0 && jch <= hi_) || (st_ < 0 && jch >= hi_) {
                                        ilextr = (ic > 0);
                                        if ilextr {
                                            {
                                                slartg(
                                                    a[(((jch - (iskew * ic)) + ioffst), ic)],
                                                    extra,
                                                    &mut c,
                                                    &mut s,
                                                    &mut dummy,
                                                );
                                            }
                                        }
                                        ic = imax(1, ic);
                                        icol = imin((n - 1), (jch + jku));
                                        iltemp = ((jch + jku) < n);
                                        temp = zero;
                                        {
                                            let w2_n = (a.len() as i32
                                                - (((jch - (iskew * ic)) + ioffst) - 1
                                                    + (ic - 1) * (a.get_shape()[0] as i32)))
                                                .max(1);
                                            let mut w2_ = vwin(
                                                a,
                                                (((jch - (iskew * ic)) + ioffst) - 1
                                                    + (ic - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                            );
                                            let w2_o = w2_.clone();
                                            slarot(
                                                true,
                                                ilextr,
                                                iltemp,
                                                ((icol + 2) - ic),
                                                c,
                                                s,
                                                &mut w2_,
                                                ilda,
                                                &mut extra,
                                                &mut temp,
                                            )?;
                                            vput_(
                                                a,
                                                (((jch - (iskew * ic)) + ioffst) - 1
                                                    + (ic - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        if iltemp {
                                            {
                                                slartg(
                                                    a[(((jch - (iskew * icol)) + ioffst), icol)],
                                                    temp,
                                                    &mut c,
                                                    &mut s,
                                                    &mut dummy,
                                                );
                                            }
                                            il = ((imin(iendch, ((jch + jkl) + jku)) + 2) - jch);
                                            extra = zero;
                                            {
                                                let w2_n = (a.len() as i32
                                                    - (((jch - (iskew * icol)) + ioffst) - 1
                                                        + (icol - 1) * (a.get_shape()[0] as i32)))
                                                    .max(1);
                                                let mut w2_ = vwin(
                                                    a,
                                                    (((jch - (iskew * icol)) + ioffst) - 1
                                                        + (icol - 1) * (a.get_shape()[0] as i32)),
                                                    w2_n,
                                                );
                                                let w2_o = w2_.clone();
                                                slarot(
                                                    false,
                                                    true,
                                                    (((jch + jkl) + jku) <= iendch),
                                                    il,
                                                    c,
                                                    s,
                                                    &mut w2_,
                                                    ilda,
                                                    &mut temp,
                                                    &mut extra,
                                                )?;
                                                vput_(
                                                    a,
                                                    (((jch - (iskew * icol)) + ioffst) - 1
                                                        + (icol - 1) * (a.get_shape()[0] as i32)),
                                                    w2_n,
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ic = icol;
                                        }

                                        jch += st_;
                                    }
                                }

                                jc += st_;
                            }
                        }

                        jku += st_;
                    }
                }
                jku = uub;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, llb, 1);
                    jkl = lo_;
                    while (st_ > 0 && jkl <= hi_) || (st_ < 0 && jkl >= hi_) {
                        iendch = (imin(n, (m + jku)) - 1);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) =
                                ((imin((n + jkl), m) - 1), (1 - jku), -(1));
                            jr = lo_;
                            while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                                extra = zero;
                                angle = (lit(6.283185307179586) * {
                                    let r_ = slarnd(1, iseed);
                                    r_
                                });
                                c = (angle).cos();
                                s = (angle).sin();
                                icol = imax(1, ((jr - jkl) + 1));
                                if (jr > 0) {
                                    il = ((imin(n, ((jr + jku) + 1)) + 1) - icol);
                                    {
                                        let w2_n = (a.len() as i32
                                            - (((jr - (iskew * icol)) + ioffst) - 1
                                                + (icol - 1) * (a.get_shape()[0] as i32)))
                                            .max(1);
                                        let mut w2_ = vwin(
                                            a,
                                            (((jr - (iskew * icol)) + ioffst) - 1
                                                + (icol - 1) * (a.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        slarot(
                                            true,
                                            false,
                                            ((jr + jku) < n),
                                            il,
                                            c,
                                            s,
                                            &mut w2_,
                                            ilda,
                                            &mut dummy,
                                            &mut extra,
                                        )?;
                                        vput_(
                                            a,
                                            (((jr - (iskew * icol)) + ioffst) - 1
                                                + (icol - 1) * (a.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                    }
                                }
                                ir = jr;
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) =
                                        ((jr + jku), iendch, (jkl + jku));
                                    jch = lo_;
                                    while (st_ > 0 && jch <= hi_) || (st_ < 0 && jch >= hi_) {
                                        ilextr = (ir > 0);
                                        if ilextr {
                                            {
                                                slartg(
                                                    a[(((ir - (iskew * jch)) + ioffst), jch)],
                                                    extra,
                                                    &mut c,
                                                    &mut s,
                                                    &mut dummy,
                                                );
                                            }
                                        }
                                        ir = imax(1, ir);
                                        irow = imin((m - 1), (jch + jkl));
                                        iltemp = ((jch + jkl) < m);
                                        temp = zero;
                                        {
                                            let w2_n = (a.len() as i32
                                                - (((ir - (iskew * jch)) + ioffst) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)))
                                                .max(1);
                                            let mut w2_ = vwin(
                                                a,
                                                (((ir - (iskew * jch)) + ioffst) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                            );
                                            let w2_o = w2_.clone();
                                            slarot(
                                                false,
                                                ilextr,
                                                iltemp,
                                                ((irow + 2) - ir),
                                                c,
                                                s,
                                                &mut w2_,
                                                ilda,
                                                &mut extra,
                                                &mut temp,
                                            )?;
                                            vput_(
                                                a,
                                                (((ir - (iskew * jch)) + ioffst) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        if iltemp {
                                            {
                                                slartg(
                                                    a[(((irow - (iskew * jch)) + ioffst), jch)],
                                                    temp,
                                                    &mut c,
                                                    &mut s,
                                                    &mut dummy,
                                                );
                                            }
                                            il = ((imin(iendch, ((jch + jkl) + jku)) + 2) - jch);
                                            extra = zero;
                                            {
                                                let w2_n = (a.len() as i32
                                                    - (((irow - (iskew * jch)) + ioffst) - 1
                                                        + (jch - 1) * (a.get_shape()[0] as i32)))
                                                    .max(1);
                                                let mut w2_ = vwin(
                                                    a,
                                                    (((irow - (iskew * jch)) + ioffst) - 1
                                                        + (jch - 1) * (a.get_shape()[0] as i32)),
                                                    w2_n,
                                                );
                                                let w2_o = w2_.clone();
                                                slarot(
                                                    true,
                                                    true,
                                                    (((jch + jkl) + jku) <= iendch),
                                                    il,
                                                    c,
                                                    s,
                                                    &mut w2_,
                                                    ilda,
                                                    &mut temp,
                                                    &mut extra,
                                                )?;
                                                vput_(
                                                    a,
                                                    (((irow - (iskew * jch)) + ioffst) - 1
                                                        + (jch - 1) * (a.get_shape()[0] as i32)),
                                                    w2_n,
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ir = irow;
                                        }

                                        jch += st_;
                                    }
                                }

                                jr += st_;
                            }
                        }

                        jkl += st_;
                    }
                }
            }
        } else {
            ipackg = ipack;
            ioffg = ioffst;
            if topdwn {
                if (ipack >= 5) {
                    ipackg = 6;
                    ioffg = (uub + 1);
                } else {
                    ipackg = 1;
                }
                {
                    let w2_n = (1 + (((mnmin) - 1) * i32::abs((ilda + 1)))).max(1);
                    let mut w2_ = vwin(
                        a,
                        (((1 - iskew) + ioffg) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        w2_n,
                    );
                    let w2_o = w2_.clone();
                    scopy(mnmin, d, 1, &mut w2_, (ilda + 1));
                    vput_(
                        a,
                        (((1 - iskew) + ioffg) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        w2_n,
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, uub, 1);
                    k = lo_;
                    while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
                            jc = lo_;
                            while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                                irow = imax(1, (jc - k));
                                il = imin((jc + 1), (k + 2));
                                extra = zero;
                                temp = a[(((jc - (iskew * (jc + 1))) + ioffg), (jc + 1))];
                                angle = (lit(6.283185307179586) * {
                                    let r_ = slarnd(1, iseed);
                                    r_
                                });
                                c = (angle).cos();
                                s = (angle).sin();
                                {
                                    let w2_n = (a.len() as i32
                                        - (((irow - (iskew * jc)) + ioffg) - 1
                                            + (jc - 1) * (a.get_shape()[0] as i32)))
                                        .max(1);
                                    let mut w2_ = vwin(
                                        a,
                                        (((irow - (iskew * jc)) + ioffg) - 1
                                            + (jc - 1) * (a.get_shape()[0] as i32)),
                                        w2_n,
                                    );
                                    let w2_o = w2_.clone();
                                    slarot(
                                        false,
                                        (jc > k),
                                        true,
                                        il,
                                        c,
                                        s,
                                        &mut w2_,
                                        ilda,
                                        &mut extra,
                                        &mut temp,
                                    )?;
                                    vput_(
                                        a,
                                        (((irow - (iskew * jc)) + ioffg) - 1
                                            + (jc - 1) * (a.get_shape()[0] as i32)),
                                        w2_n,
                                        &w2_,
                                        &w2_o,
                                    );
                                }
                                {
                                    let w2_n = (a.len() as i32
                                        - ((((1 - iskew) * jc) + ioffg) - 1
                                            + (jc - 1) * (a.get_shape()[0] as i32)))
                                        .max(1);
                                    let mut w2_ = vwin(
                                        a,
                                        ((((1 - iskew) * jc) + ioffg) - 1
                                            + (jc - 1) * (a.get_shape()[0] as i32)),
                                        w2_n,
                                    );
                                    let w2_o = w2_.clone();
                                    slarot(
                                        true,
                                        true,
                                        false,
                                        (imin(k, (n - jc)) + 1),
                                        c,
                                        s,
                                        &mut w2_,
                                        ilda,
                                        &mut temp,
                                        &mut dummy,
                                    )?;
                                    vput_(
                                        a,
                                        ((((1 - iskew) * jc) + ioffg) - 1
                                            + (jc - 1) * (a.get_shape()[0] as i32)),
                                        w2_n,
                                        &w2_,
                                        &w2_o,
                                    );
                                }
                                icol = jc;
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = ((jc - k), 1, -(k));
                                    jch = lo_;
                                    while (st_ > 0 && jch <= hi_) || (st_ < 0 && jch >= hi_) {
                                        {
                                            slartg(
                                                a[(
                                                    (((jch + 1) - (iskew * (icol + 1))) + ioffg),
                                                    (icol + 1),
                                                )],
                                                extra,
                                                &mut c,
                                                &mut s,
                                                &mut dummy,
                                            );
                                        }
                                        temp =
                                            a[(((jch - (iskew * (jch + 1))) + ioffg), (jch + 1))];
                                        {
                                            let w2_n = (a.len() as i32
                                                - ((((1 - iskew) * jch) + ioffg) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)))
                                                .max(1);
                                            let mut w2_ = vwin(
                                                a,
                                                ((((1 - iskew) * jch) + ioffg) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                            );
                                            let w2_o = w2_.clone();
                                            slarot(
                                                true,
                                                true,
                                                true,
                                                (k + 2),
                                                c,
                                                -(s),
                                                &mut w2_,
                                                ilda,
                                                &mut temp,
                                                &mut extra,
                                            )?;
                                            vput_(
                                                a,
                                                ((((1 - iskew) * jch) + ioffg) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        irow = imax(1, (jch - k));
                                        il = imin((jch + 1), (k + 2));
                                        extra = zero;
                                        {
                                            let w2_n = (a.len() as i32
                                                - (((irow - (iskew * jch)) + ioffg) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)))
                                                .max(1);
                                            let mut w2_ = vwin(
                                                a,
                                                (((irow - (iskew * jch)) + ioffg) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                            );
                                            let w2_o = w2_.clone();
                                            slarot(
                                                false,
                                                (jch > k),
                                                true,
                                                il,
                                                c,
                                                -(s),
                                                &mut w2_,
                                                ilda,
                                                &mut extra,
                                                &mut temp,
                                            )?;
                                            vput_(
                                                a,
                                                (((irow - (iskew * jch)) + ioffg) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        icol = jch;

                                        jch += st_;
                                    }
                                }

                                jc += st_;
                            }
                        }

                        k += st_;
                    }
                }
                if ((ipack != ipackg) && (ipack != 3)) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        jc = lo_;
                        while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                            irow = (ioffst - (iskew * jc));
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (jc, imin(n, (jc + uub)), 1);
                                jr = lo_;
                                while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                                    a[((jr + irow), jc)] = a[(((jc - (iskew * jr)) + ioffg), jr)];

                                    jr += st_;
                                }
                            }

                            jc += st_;
                        }
                    }
                    if (ipack == 5) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (((n - uub) + 1), n, 1);
                            jc = lo_;
                            while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) =
                                        (((n + 2) - jc), (uub + 1), 1);
                                    jr = lo_;
                                    while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                                        a[(jr, jc)] = zero;

                                        jr += st_;
                                    }
                                }

                                jc += st_;
                            }
                        }
                    }
                    if (ipackg == 6) {
                        ipackg = ipack;
                    } else {
                        ipackg = 0;
                    }
                }
            } else {
                if (ipack >= 5) {
                    ipackg = 5;
                    if (ipack == 6) {
                        ioffg = 1;
                    }
                } else {
                    ipackg = 2;
                }
                {
                    let w2_n = (1 + (((mnmin) - 1) * i32::abs((ilda + 1)))).max(1);
                    let mut w2_ = vwin(
                        a,
                        (((1 - iskew) + ioffg) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        w2_n,
                    );
                    let w2_o = w2_.clone();
                    scopy(mnmin, d, 1, &mut w2_, (ilda + 1));
                    vput_(
                        a,
                        (((1 - iskew) + ioffg) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        w2_n,
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, uub, 1);
                    k = lo_;
                    while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((n - 1), 1, -(1));
                            jc = lo_;
                            while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                                il = imin(((n + 1) - jc), (k + 2));
                                extra = zero;
                                temp = a[(((1 + ((1 - iskew) * jc)) + ioffg), jc)];
                                angle = (lit(6.283185307179586) * {
                                    let r_ = slarnd(1, iseed);
                                    r_
                                });
                                c = (angle).cos();
                                s = -((angle).sin());
                                {
                                    let w2_n = (a.len() as i32
                                        - ((((1 - iskew) * jc) + ioffg) - 1
                                            + (jc - 1) * (a.get_shape()[0] as i32)))
                                        .max(1);
                                    let mut w2_ = vwin(
                                        a,
                                        ((((1 - iskew) * jc) + ioffg) - 1
                                            + (jc - 1) * (a.get_shape()[0] as i32)),
                                        w2_n,
                                    );
                                    let w2_o = w2_.clone();
                                    slarot(
                                        false,
                                        true,
                                        ((n - jc) > k),
                                        il,
                                        c,
                                        s,
                                        &mut w2_,
                                        ilda,
                                        &mut temp,
                                        &mut extra,
                                    )?;
                                    vput_(
                                        a,
                                        ((((1 - iskew) * jc) + ioffg) - 1
                                            + (jc - 1) * (a.get_shape()[0] as i32)),
                                        w2_n,
                                        &w2_,
                                        &w2_o,
                                    );
                                }
                                icol = imax(1, ((jc - k) + 1));
                                {
                                    let w2_n = (a.len() as i32
                                        - (((jc - (iskew * icol)) + ioffg) - 1
                                            + (icol - 1) * (a.get_shape()[0] as i32)))
                                        .max(1);
                                    let mut w2_ = vwin(
                                        a,
                                        (((jc - (iskew * icol)) + ioffg) - 1
                                            + (icol - 1) * (a.get_shape()[0] as i32)),
                                        w2_n,
                                    );
                                    let w2_o = w2_.clone();
                                    slarot(
                                        true,
                                        false,
                                        true,
                                        ((jc + 2) - icol),
                                        c,
                                        s,
                                        &mut w2_,
                                        ilda,
                                        &mut dummy,
                                        &mut temp,
                                    )?;
                                    vput_(
                                        a,
                                        (((jc - (iskew * icol)) + ioffg) - 1
                                            + (icol - 1) * (a.get_shape()[0] as i32)),
                                        w2_n,
                                        &w2_,
                                        &w2_o,
                                    );
                                }
                                icol = jc;
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = ((jc + k), (n - 1), k);
                                    jch = lo_;
                                    while (st_ > 0 && jch <= hi_) || (st_ < 0 && jch >= hi_) {
                                        {
                                            slartg(
                                                a[(((jch - (iskew * icol)) + ioffg), icol)],
                                                extra,
                                                &mut c,
                                                &mut s,
                                                &mut dummy,
                                            );
                                        }
                                        temp = a[(((1 + ((1 - iskew) * jch)) + ioffg), jch)];
                                        {
                                            let w2_n = (a.len() as i32
                                                - (((jch - (iskew * icol)) + ioffg) - 1
                                                    + (icol - 1) * (a.get_shape()[0] as i32)))
                                                .max(1);
                                            let mut w2_ = vwin(
                                                a,
                                                (((jch - (iskew * icol)) + ioffg) - 1
                                                    + (icol - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                            );
                                            let w2_o = w2_.clone();
                                            slarot(
                                                true,
                                                true,
                                                true,
                                                (k + 2),
                                                c,
                                                s,
                                                &mut w2_,
                                                ilda,
                                                &mut extra,
                                                &mut temp,
                                            )?;
                                            vput_(
                                                a,
                                                (((jch - (iskew * icol)) + ioffg) - 1
                                                    + (icol - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        il = imin(((n + 1) - jch), (k + 2));
                                        extra = zero;
                                        {
                                            let w2_n = (a.len() as i32
                                                - ((((1 - iskew) * jch) + ioffg) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)))
                                                .max(1);
                                            let mut w2_ = vwin(
                                                a,
                                                ((((1 - iskew) * jch) + ioffg) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                            );
                                            let w2_o = w2_.clone();
                                            slarot(
                                                false,
                                                true,
                                                ((n - jch) > k),
                                                il,
                                                c,
                                                s,
                                                &mut w2_,
                                                ilda,
                                                &mut temp,
                                                &mut extra,
                                            )?;
                                            vput_(
                                                a,
                                                ((((1 - iskew) * jch) + ioffg) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        icol = jch;

                                        jch += st_;
                                    }
                                }

                                jc += st_;
                            }
                        }

                        k += st_;
                    }
                }
                if ((ipack != ipackg) && (ipack != 4)) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (n, 1, -(1));
                        jc = lo_;
                        while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                            irow = (ioffst - (iskew * jc));
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) =
                                    (jc, imax(1, (jc - uub)), -(1));
                                jr = lo_;
                                while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                                    a[((jr + irow), jc)] = a[(((jc - (iskew * jr)) + ioffg), jr)];

                                    jr += st_;
                                }
                            }

                            jc += st_;
                        }
                    }
                    if (ipack == 6) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, uub, 1);
                            jc = lo_;
                            while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ((uub + 1) - jc), 1);
                                    jr = lo_;
                                    while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                                        a[(jr, jc)] = zero;

                                        jr += st_;
                                    }
                                }

                                jc += st_;
                            }
                        }
                    }
                    if (ipackg == 5) {
                        ipackg = ipack;
                    } else {
                        ipackg = 0;
                    }
                }
            }
        }
    } else {
        if (isym == 1) {
            {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, w2_n);
                let w2_o = w2_.clone();
                slagge(mr, nc, llb, uub, d, a, lda, iseed, &mut w2_)?;
                iinfo = 0;
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        } else {
            {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, w2_n);
                let w2_o = w2_.clone();
                slagsy(m, llb, d, a, lda, iseed, &mut w2_)?;
                iinfo = 0;
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        }
        if (iinfo != 0) {
            info = 3;
            {
                return Ok(info);
            }
        }
    }
    if (ipack != ipackg) {
        if (ipack == 1) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((j + 1), m, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            a[(i, j)] = zero;

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 2) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, m, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (j - 1), 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            a[(i, j)] = zero;

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 3) {
            icol = 1;
            irow = 0;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            irow = (irow + 1);
                            if (irow > lda) {
                                irow = 1;
                                icol = (icol + 1);
                            }
                            a[(irow, icol)] = a[(i, j)];

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 4) {
            icol = 1;
            irow = 0;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (j, m, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            irow = (irow + 1);
                            if (irow > lda) {
                                irow = 1;
                                icol = (icol + 1);
                            }
                            a[(irow, icol)] = a[(i, j)];

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack >= 5) {
            if (ipack == 5) {
                uub = 0;
            }
            if (ipack == 6) {
                llb = 0;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, uub, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (imin((j + llb), m), 1, -(1));
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            a[((((i - j) + uub) + 1), j)] = a[(i, j)];

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((uub + 2), n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((j - uub), imin((j + llb), m), 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            a[((((i - j) + uub) + 1), j)] = a[(i, j)];

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        }
        if ((ipack == 3) || (ipack == 4)) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (icol, m, 1);
                jc = lo_;
                while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((irow + 1), lda, 1);
                        jr = lo_;
                        while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                            a[(jr, jc)] = zero;

                            jr += st_;
                        }
                    }
                    irow = 0;

                    jc += st_;
                }
            }
        } else if (ipack >= 5) {
            ir1 = ((uub + llb) + 2);
            ir2 = ((uub + m) + 2);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                jc = lo_;
                while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, ((uub + 1) - jc), 1);
                        jr = lo_;
                        while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                            a[(jr, jc)] = zero;

                            jr += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) =
                            (imax(1, imin(ir1, (ir2 - jc))), lda, 1);
                        jr = lo_;
                        while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                            a[(jr, jc)] = zero;

                            jr += st_;
                        }
                    }

                    jc += st_;
                }
            }
        }
    }
    {
        return Ok(info);
    }

    Ok(info)
}

/// Real Double Precision implementation of `dlatmt`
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
pub fn dlatmt(
    m: i32,
    n: i32,
    dist: char,
    mut iseed: &mut Fa<i32>,
    sym: char,
    mut d: &mut Fa<f64>,
    mode: i32,
    cond: f64,
    dmax: f64,
    rank: i32,
    kl: i32,
    ku: i32,
    pack: char,
    mut a: &mut Fa<f64>,
    lda: i32,
    mut work: &mut Fa<f64>,
) -> Result<i32> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut alpha: f64 = zero;
    let mut angle: f64 = zero;
    let mut c: f64 = zero;
    let mut dummy: f64 = zero;
    let mut extra: f64 = zero;
    let mut s: f64 = zero;
    let mut temp: f64 = zero;
    let mut i: i32 = 0;
    let mut ic: i32 = 0;
    let mut icol: i32 = 0;
    let mut idist: i32 = 0;
    let mut iendch: i32 = 0;
    let mut iinfo: i32 = 0;
    let mut il: i32 = 0;
    let mut ilda: i32 = 0;
    let mut ioffg: i32 = 0;
    let mut ioffst: i32 = 0;
    let mut ipack: i32 = 0;
    let mut ipackg: i32 = 0;
    let mut ir: i32 = 0;
    let mut ir1: i32 = 0;
    let mut ir2: i32 = 0;
    let mut irow: i32 = 0;
    let mut irsign: i32 = 0;
    let mut iskew: i32 = 0;
    let mut isym: i32 = 0;
    let mut isympk: i32 = 0;
    let mut j: i32 = 0;
    let mut jc: i32 = 0;
    let mut jch: i32 = 0;
    let mut jkl: i32 = 0;
    let mut jku: i32 = 0;
    let mut jr: i32 = 0;
    let mut k: i32 = 0;
    let mut llb: i32 = 0;
    let mut minlda: i32 = 0;
    let mut mnmin: i32 = 0;
    let mut mr: i32 = 0;
    let mut nc: i32 = 0;
    let mut uub: i32 = 0;
    let mut givens: bool = false;
    let mut ilextr: bool = false;
    let mut iltemp: bool = false;
    let mut topdwn: bool = false;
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
    if lsame(sym, 'N') {
        isym = 1;
        irsign = 0;
    } else if lsame(sym, 'P') {
        isym = 2;
        irsign = 0;
    } else if lsame(sym, 'S') {
        isym = 2;
        irsign = 1;
    } else if lsame(sym, 'H') {
        isym = 2;
        irsign = 1;
    } else {
        isym = -(1);
    }
    isympk = 0;
    if lsame(pack, 'N') {
        ipack = 0;
    } else if lsame(pack, 'U') {
        ipack = 1;
        isympk = 1;
    } else if lsame(pack, 'L') {
        ipack = 2;
        isympk = 1;
    } else if lsame(pack, 'C') {
        ipack = 3;
        isympk = 2;
    } else if lsame(pack, 'R') {
        ipack = 4;
        isympk = 3;
    } else if lsame(pack, 'B') {
        ipack = 5;
        isympk = 3;
    } else if lsame(pack, 'Q') {
        ipack = 6;
        isympk = 2;
    } else if lsame(pack, 'Z') {
        ipack = 7;
    } else {
        ipack = -(1);
    }
    mnmin = imin(m, n);
    llb = imin(kl, (m - 1));
    uub = imin(ku, (n - 1));
    mr = imin(m, (n + llb));
    nc = imin(n, (m + uub));
    if ((ipack == 5) || (ipack == 6)) {
        minlda = (uub + 1);
    } else if (ipack == 7) {
        minlda = ((llb + uub) + 1);
    } else {
        minlda = m;
    }
    givens = false;
    if (isym == 1) {
        if (fr((llb + uub)) < (lit(0.3) * fr(imax(1, (mr + nc))))) {
            givens = true;
        }
    } else {
        if ((2 * llb) < m) {
            givens = true;
        }
    }
    if ((lda < m) && (lda >= minlda)) {
        givens = true;
    }
    if (m < 0) {
        info = -(1);
    } else if ((m != n) && (isym != 1)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (idist == -(1)) {
        info = -(3);
    } else if (isym == -(1)) {
        info = -(5);
    } else if (i32::abs(mode) > 6) {
        info = -(7);
    } else if (((mode != 0) && (i32::abs(mode) != 6)) && (cond < one)) {
        info = -(8);
    } else if (kl < 0) {
        info = -(10);
    } else if ((ku < 0) || ((isym != 1) && (kl != ku))) {
        info = -(11);
    } else if (((((ipack == -(1)) || ((isympk == 1) && (isym == 1)))
        || (((isympk == 2) && (isym == 1)) && (kl > 0)))
        || (((isympk == 3) && (isym == 1)) && (ku > 0)))
        || ((isympk != 0) && (m != n)))
    {
        info = -(12);
    } else if (lda < imax(1, minlda)) {
        info = -(14);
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
        dlatm7(mode, cond, irsign, idist, iseed, d, mnmin, rank)?;
        iinfo = 0;
    }
    if (iinfo != 0) {
        info = 1;
        {
            return Ok(info);
        }
    }
    if ((d[1_i32]).abs() <= (d[rank]).abs()) {
        topdwn = true;
    } else {
        topdwn = false;
    }
    if ((mode != 0) && (i32::abs(mode) != 6)) {
        temp = (d[1_i32]).abs();
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, rank, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                temp = fmax(temp, (d[i]).abs());

                i += st_;
            }
        }
        if (temp > zero) {
            alpha = (dmax / temp);
        } else {
            info = 2;
            {
                return Ok(info);
            }
        }
        {
            dscal(rank, alpha, d, 1);
        }
    }
    if (ipack > 4) {
        ilda = (lda - 1);
        iskew = 1;
        if (ipack > 5) {
            ioffst = (uub + 1);
        } else {
            ioffst = 1;
        }
    } else {
        ilda = lda;
        iskew = 0;
        ioffst = 0;
    }
    ipackg = 0;
    {
        dlaset(None, lda, n, zero, zero, a, lda);
    }
    if ((llb == 0) && (uub == 0)) {
        {
            let w2_n = (1 + (((mnmin) - 1) * i32::abs((ilda + 1)))).max(1);
            let mut w2_ = vwin(
                a,
                (((1 - iskew) + ioffst) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                w2_n,
            );
            let w2_o = w2_.clone();
            dcopy(mnmin, d, 1, &mut w2_, (ilda + 1));
            vput_(
                a,
                (((1 - iskew) + ioffst) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                w2_n,
                &w2_,
                &w2_o,
            );
        }
        if ((ipack <= 2) || (ipack >= 5)) {
            ipackg = ipack;
        }
    } else if givens {
        if (isym == 1) {
            if (ipack > 4) {
                ipackg = ipack;
            } else {
                ipackg = 0;
            }
            {
                let w2_n = (1 + (((mnmin) - 1) * i32::abs((ilda + 1)))).max(1);
                let mut w2_ = vwin(
                    a,
                    (((1 - iskew) + ioffst) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                    w2_n,
                );
                let w2_o = w2_.clone();
                dcopy(mnmin, d, 1, &mut w2_, (ilda + 1));
                vput_(
                    a,
                    (((1 - iskew) + ioffst) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                    w2_n,
                    &w2_,
                    &w2_o,
                );
            }
            if topdwn {
                jkl = 0;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, uub, 1);
                    jku = lo_;
                    while (st_ > 0 && jku <= hi_) || (st_ < 0 && jku >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) =
                                (1, ((imin((m + jku), n) + jkl) - 1), 1);
                            jr = lo_;
                            while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                                extra = zero;
                                angle = (lit(6.283185307179586) * {
                                    let r_ = dlarnd(1, iseed);
                                    r_
                                });
                                c = (angle).cos();
                                s = (angle).sin();
                                icol = imax(1, (jr - jkl));
                                if (jr < m) {
                                    il = ((imin(n, (jr + jku)) + 1) - icol);
                                    {
                                        let w2_n = (a.len() as i32
                                            - (((jr - (iskew * icol)) + ioffst) - 1
                                                + (icol - 1) * (a.get_shape()[0] as i32)))
                                            .max(1);
                                        let mut w2_ = vwin(
                                            a,
                                            (((jr - (iskew * icol)) + ioffst) - 1
                                                + (icol - 1) * (a.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        dlarot(
                                            true,
                                            (jr > jkl),
                                            false,
                                            il,
                                            c,
                                            s,
                                            &mut w2_,
                                            ilda,
                                            &mut extra,
                                            &mut dummy,
                                        )?;
                                        vput_(
                                            a,
                                            (((jr - (iskew * icol)) + ioffst) - 1
                                                + (icol - 1) * (a.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                    }
                                }
                                ir = jr;
                                ic = icol;
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) =
                                        ((jr - jkl), 1, (-(jkl) - jku));
                                    jch = lo_;
                                    while (st_ > 0 && jch <= hi_) || (st_ < 0 && jch >= hi_) {
                                        if (ir < m) {
                                            {
                                                dlartg(
                                                    a[(
                                                        (((ir + 1) - (iskew * (ic + 1))) + ioffst),
                                                        (ic + 1),
                                                    )],
                                                    extra,
                                                    &mut c,
                                                    &mut s,
                                                    &mut dummy,
                                                );
                                            }
                                        }
                                        irow = imax(1, (jch - jku));
                                        il = ((ir + 2) - irow);
                                        temp = zero;
                                        iltemp = (jch > jku);
                                        {
                                            let w2_n = (a.len() as i32
                                                - (((irow - (iskew * ic)) + ioffst) - 1
                                                    + (ic - 1) * (a.get_shape()[0] as i32)))
                                                .max(1);
                                            let mut w2_ = vwin(
                                                a,
                                                (((irow - (iskew * ic)) + ioffst) - 1
                                                    + (ic - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                            );
                                            let w2_o = w2_.clone();
                                            dlarot(
                                                false,
                                                iltemp,
                                                true,
                                                il,
                                                c,
                                                -(s),
                                                &mut w2_,
                                                ilda,
                                                &mut temp,
                                                &mut extra,
                                            )?;
                                            vput_(
                                                a,
                                                (((irow - (iskew * ic)) + ioffst) - 1
                                                    + (ic - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        if iltemp {
                                            {
                                                dlartg(
                                                    a[(
                                                        (((irow + 1) - (iskew * (ic + 1)))
                                                            + ioffst),
                                                        (ic + 1),
                                                    )],
                                                    temp,
                                                    &mut c,
                                                    &mut s,
                                                    &mut dummy,
                                                );
                                            }
                                            icol = imax(1, ((jch - jku) - jkl));
                                            il = ((ic + 2) - icol);
                                            extra = zero;
                                            {
                                                let w2_n = (a.len() as i32
                                                    - (((irow - (iskew * icol)) + ioffst) - 1
                                                        + (icol - 1) * (a.get_shape()[0] as i32)))
                                                    .max(1);
                                                let mut w2_ = vwin(
                                                    a,
                                                    (((irow - (iskew * icol)) + ioffst) - 1
                                                        + (icol - 1) * (a.get_shape()[0] as i32)),
                                                    w2_n,
                                                );
                                                let w2_o = w2_.clone();
                                                dlarot(
                                                    true,
                                                    (jch > (jku + jkl)),
                                                    true,
                                                    il,
                                                    c,
                                                    -(s),
                                                    &mut w2_,
                                                    ilda,
                                                    &mut extra,
                                                    &mut temp,
                                                )?;
                                                vput_(
                                                    a,
                                                    (((irow - (iskew * icol)) + ioffst) - 1
                                                        + (icol - 1) * (a.get_shape()[0] as i32)),
                                                    w2_n,
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ic = icol;
                                            ir = irow;
                                        }

                                        jch += st_;
                                    }
                                }

                                jr += st_;
                            }
                        }

                        jku += st_;
                    }
                }
                jku = uub;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, llb, 1);
                    jkl = lo_;
                    while (st_ > 0 && jkl <= hi_) || (st_ < 0 && jkl >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) =
                                (1, ((imin((n + jkl), m) + jku) - 1), 1);
                            jc = lo_;
                            while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                                extra = zero;
                                angle = (lit(6.283185307179586) * {
                                    let r_ = dlarnd(1, iseed);
                                    r_
                                });
                                c = (angle).cos();
                                s = (angle).sin();
                                irow = imax(1, (jc - jku));
                                if (jc < n) {
                                    il = ((imin(m, (jc + jkl)) + 1) - irow);
                                    {
                                        let w2_n = (a.len() as i32
                                            - (((irow - (iskew * jc)) + ioffst) - 1
                                                + (jc - 1) * (a.get_shape()[0] as i32)))
                                            .max(1);
                                        let mut w2_ = vwin(
                                            a,
                                            (((irow - (iskew * jc)) + ioffst) - 1
                                                + (jc - 1) * (a.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        dlarot(
                                            false,
                                            (jc > jku),
                                            false,
                                            il,
                                            c,
                                            s,
                                            &mut w2_,
                                            ilda,
                                            &mut extra,
                                            &mut dummy,
                                        )?;
                                        vput_(
                                            a,
                                            (((irow - (iskew * jc)) + ioffst) - 1
                                                + (jc - 1) * (a.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                    }
                                }
                                ic = jc;
                                ir = irow;
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) =
                                        ((jc - jku), 1, (-(jkl) - jku));
                                    jch = lo_;
                                    while (st_ > 0 && jch <= hi_) || (st_ < 0 && jch >= hi_) {
                                        if (ic < n) {
                                            {
                                                dlartg(
                                                    a[(
                                                        (((ir + 1) - (iskew * (ic + 1))) + ioffst),
                                                        (ic + 1),
                                                    )],
                                                    extra,
                                                    &mut c,
                                                    &mut s,
                                                    &mut dummy,
                                                );
                                            }
                                        }
                                        icol = imax(1, (jch - jkl));
                                        il = ((ic + 2) - icol);
                                        temp = zero;
                                        iltemp = (jch > jkl);
                                        {
                                            let w2_n = (a.len() as i32
                                                - (((ir - (iskew * icol)) + ioffst) - 1
                                                    + (icol - 1) * (a.get_shape()[0] as i32)))
                                                .max(1);
                                            let mut w2_ = vwin(
                                                a,
                                                (((ir - (iskew * icol)) + ioffst) - 1
                                                    + (icol - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                            );
                                            let w2_o = w2_.clone();
                                            dlarot(
                                                true,
                                                iltemp,
                                                true,
                                                il,
                                                c,
                                                -(s),
                                                &mut w2_,
                                                ilda,
                                                &mut temp,
                                                &mut extra,
                                            )?;
                                            vput_(
                                                a,
                                                (((ir - (iskew * icol)) + ioffst) - 1
                                                    + (icol - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        if iltemp {
                                            {
                                                dlartg(
                                                    a[(
                                                        (((ir + 1) - (iskew * (icol + 1)))
                                                            + ioffst),
                                                        (icol + 1),
                                                    )],
                                                    temp,
                                                    &mut c,
                                                    &mut s,
                                                    &mut dummy,
                                                );
                                            }
                                            irow = imax(1, ((jch - jkl) - jku));
                                            il = ((ir + 2) - irow);
                                            extra = zero;
                                            {
                                                let w2_n = (a.len() as i32
                                                    - (((irow - (iskew * icol)) + ioffst) - 1
                                                        + (icol - 1) * (a.get_shape()[0] as i32)))
                                                    .max(1);
                                                let mut w2_ = vwin(
                                                    a,
                                                    (((irow - (iskew * icol)) + ioffst) - 1
                                                        + (icol - 1) * (a.get_shape()[0] as i32)),
                                                    w2_n,
                                                );
                                                let w2_o = w2_.clone();
                                                dlarot(
                                                    false,
                                                    (jch > (jkl + jku)),
                                                    true,
                                                    il,
                                                    c,
                                                    -(s),
                                                    &mut w2_,
                                                    ilda,
                                                    &mut extra,
                                                    &mut temp,
                                                )?;
                                                vput_(
                                                    a,
                                                    (((irow - (iskew * icol)) + ioffst) - 1
                                                        + (icol - 1) * (a.get_shape()[0] as i32)),
                                                    w2_n,
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ic = icol;
                                            ir = irow;
                                        }

                                        jch += st_;
                                    }
                                }

                                jc += st_;
                            }
                        }

                        jkl += st_;
                    }
                }
            } else {
                jkl = 0;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, uub, 1);
                    jku = lo_;
                    while (st_ > 0 && jku <= hi_) || (st_ < 0 && jku >= hi_) {
                        iendch = (imin(m, (n + jkl)) - 1);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) =
                                ((imin((m + jku), n) - 1), (1 - jkl), -(1));
                            jc = lo_;
                            while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                                extra = zero;
                                angle = (lit(6.283185307179586) * {
                                    let r_ = dlarnd(1, iseed);
                                    r_
                                });
                                c = (angle).cos();
                                s = (angle).sin();
                                irow = imax(1, ((jc - jku) + 1));
                                if (jc > 0) {
                                    il = ((imin(m, ((jc + jkl) + 1)) + 1) - irow);
                                    {
                                        let w2_n = (a.len() as i32
                                            - (((irow - (iskew * jc)) + ioffst) - 1
                                                + (jc - 1) * (a.get_shape()[0] as i32)))
                                            .max(1);
                                        let mut w2_ = vwin(
                                            a,
                                            (((irow - (iskew * jc)) + ioffst) - 1
                                                + (jc - 1) * (a.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        dlarot(
                                            false,
                                            false,
                                            ((jc + jkl) < m),
                                            il,
                                            c,
                                            s,
                                            &mut w2_,
                                            ilda,
                                            &mut dummy,
                                            &mut extra,
                                        )?;
                                        vput_(
                                            a,
                                            (((irow - (iskew * jc)) + ioffst) - 1
                                                + (jc - 1) * (a.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                    }
                                }
                                ic = jc;
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) =
                                        ((jc + jkl), iendch, (jkl + jku));
                                    jch = lo_;
                                    while (st_ > 0 && jch <= hi_) || (st_ < 0 && jch >= hi_) {
                                        ilextr = (ic > 0);
                                        if ilextr {
                                            {
                                                dlartg(
                                                    a[(((jch - (iskew * ic)) + ioffst), ic)],
                                                    extra,
                                                    &mut c,
                                                    &mut s,
                                                    &mut dummy,
                                                );
                                            }
                                        }
                                        ic = imax(1, ic);
                                        icol = imin((n - 1), (jch + jku));
                                        iltemp = ((jch + jku) < n);
                                        temp = zero;
                                        {
                                            let w2_n = (a.len() as i32
                                                - (((jch - (iskew * ic)) + ioffst) - 1
                                                    + (ic - 1) * (a.get_shape()[0] as i32)))
                                                .max(1);
                                            let mut w2_ = vwin(
                                                a,
                                                (((jch - (iskew * ic)) + ioffst) - 1
                                                    + (ic - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                            );
                                            let w2_o = w2_.clone();
                                            dlarot(
                                                true,
                                                ilextr,
                                                iltemp,
                                                ((icol + 2) - ic),
                                                c,
                                                s,
                                                &mut w2_,
                                                ilda,
                                                &mut extra,
                                                &mut temp,
                                            )?;
                                            vput_(
                                                a,
                                                (((jch - (iskew * ic)) + ioffst) - 1
                                                    + (ic - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        if iltemp {
                                            {
                                                dlartg(
                                                    a[(((jch - (iskew * icol)) + ioffst), icol)],
                                                    temp,
                                                    &mut c,
                                                    &mut s,
                                                    &mut dummy,
                                                );
                                            }
                                            il = ((imin(iendch, ((jch + jkl) + jku)) + 2) - jch);
                                            extra = zero;
                                            {
                                                let w2_n = (a.len() as i32
                                                    - (((jch - (iskew * icol)) + ioffst) - 1
                                                        + (icol - 1) * (a.get_shape()[0] as i32)))
                                                    .max(1);
                                                let mut w2_ = vwin(
                                                    a,
                                                    (((jch - (iskew * icol)) + ioffst) - 1
                                                        + (icol - 1) * (a.get_shape()[0] as i32)),
                                                    w2_n,
                                                );
                                                let w2_o = w2_.clone();
                                                dlarot(
                                                    false,
                                                    true,
                                                    (((jch + jkl) + jku) <= iendch),
                                                    il,
                                                    c,
                                                    s,
                                                    &mut w2_,
                                                    ilda,
                                                    &mut temp,
                                                    &mut extra,
                                                )?;
                                                vput_(
                                                    a,
                                                    (((jch - (iskew * icol)) + ioffst) - 1
                                                        + (icol - 1) * (a.get_shape()[0] as i32)),
                                                    w2_n,
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ic = icol;
                                        }

                                        jch += st_;
                                    }
                                }

                                jc += st_;
                            }
                        }

                        jku += st_;
                    }
                }
                jku = uub;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, llb, 1);
                    jkl = lo_;
                    while (st_ > 0 && jkl <= hi_) || (st_ < 0 && jkl >= hi_) {
                        iendch = (imin(n, (m + jku)) - 1);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) =
                                ((imin((n + jkl), m) - 1), (1 - jku), -(1));
                            jr = lo_;
                            while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                                extra = zero;
                                angle = (lit(6.283185307179586) * {
                                    let r_ = dlarnd(1, iseed);
                                    r_
                                });
                                c = (angle).cos();
                                s = (angle).sin();
                                icol = imax(1, ((jr - jkl) + 1));
                                if (jr > 0) {
                                    il = ((imin(n, ((jr + jku) + 1)) + 1) - icol);
                                    {
                                        let w2_n = (a.len() as i32
                                            - (((jr - (iskew * icol)) + ioffst) - 1
                                                + (icol - 1) * (a.get_shape()[0] as i32)))
                                            .max(1);
                                        let mut w2_ = vwin(
                                            a,
                                            (((jr - (iskew * icol)) + ioffst) - 1
                                                + (icol - 1) * (a.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        dlarot(
                                            true,
                                            false,
                                            ((jr + jku) < n),
                                            il,
                                            c,
                                            s,
                                            &mut w2_,
                                            ilda,
                                            &mut dummy,
                                            &mut extra,
                                        )?;
                                        vput_(
                                            a,
                                            (((jr - (iskew * icol)) + ioffst) - 1
                                                + (icol - 1) * (a.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                    }
                                }
                                ir = jr;
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) =
                                        ((jr + jku), iendch, (jkl + jku));
                                    jch = lo_;
                                    while (st_ > 0 && jch <= hi_) || (st_ < 0 && jch >= hi_) {
                                        ilextr = (ir > 0);
                                        if ilextr {
                                            {
                                                dlartg(
                                                    a[(((ir - (iskew * jch)) + ioffst), jch)],
                                                    extra,
                                                    &mut c,
                                                    &mut s,
                                                    &mut dummy,
                                                );
                                            }
                                        }
                                        ir = imax(1, ir);
                                        irow = imin((m - 1), (jch + jkl));
                                        iltemp = ((jch + jkl) < m);
                                        temp = zero;
                                        {
                                            let w2_n = (a.len() as i32
                                                - (((ir - (iskew * jch)) + ioffst) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)))
                                                .max(1);
                                            let mut w2_ = vwin(
                                                a,
                                                (((ir - (iskew * jch)) + ioffst) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                            );
                                            let w2_o = w2_.clone();
                                            dlarot(
                                                false,
                                                ilextr,
                                                iltemp,
                                                ((irow + 2) - ir),
                                                c,
                                                s,
                                                &mut w2_,
                                                ilda,
                                                &mut extra,
                                                &mut temp,
                                            )?;
                                            vput_(
                                                a,
                                                (((ir - (iskew * jch)) + ioffst) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        if iltemp {
                                            {
                                                dlartg(
                                                    a[(((irow - (iskew * jch)) + ioffst), jch)],
                                                    temp,
                                                    &mut c,
                                                    &mut s,
                                                    &mut dummy,
                                                );
                                            }
                                            il = ((imin(iendch, ((jch + jkl) + jku)) + 2) - jch);
                                            extra = zero;
                                            {
                                                let w2_n = (a.len() as i32
                                                    - (((irow - (iskew * jch)) + ioffst) - 1
                                                        + (jch - 1) * (a.get_shape()[0] as i32)))
                                                    .max(1);
                                                let mut w2_ = vwin(
                                                    a,
                                                    (((irow - (iskew * jch)) + ioffst) - 1
                                                        + (jch - 1) * (a.get_shape()[0] as i32)),
                                                    w2_n,
                                                );
                                                let w2_o = w2_.clone();
                                                dlarot(
                                                    true,
                                                    true,
                                                    (((jch + jkl) + jku) <= iendch),
                                                    il,
                                                    c,
                                                    s,
                                                    &mut w2_,
                                                    ilda,
                                                    &mut temp,
                                                    &mut extra,
                                                )?;
                                                vput_(
                                                    a,
                                                    (((irow - (iskew * jch)) + ioffst) - 1
                                                        + (jch - 1) * (a.get_shape()[0] as i32)),
                                                    w2_n,
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ir = irow;
                                        }

                                        jch += st_;
                                    }
                                }

                                jr += st_;
                            }
                        }

                        jkl += st_;
                    }
                }
            }
        } else {
            ipackg = ipack;
            ioffg = ioffst;
            if topdwn {
                if (ipack >= 5) {
                    ipackg = 6;
                    ioffg = (uub + 1);
                } else {
                    ipackg = 1;
                }
                {
                    let w2_n = (1 + (((mnmin) - 1) * i32::abs((ilda + 1)))).max(1);
                    let mut w2_ = vwin(
                        a,
                        (((1 - iskew) + ioffg) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        w2_n,
                    );
                    let w2_o = w2_.clone();
                    dcopy(mnmin, d, 1, &mut w2_, (ilda + 1));
                    vput_(
                        a,
                        (((1 - iskew) + ioffg) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        w2_n,
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, uub, 1);
                    k = lo_;
                    while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
                            jc = lo_;
                            while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                                irow = imax(1, (jc - k));
                                il = imin((jc + 1), (k + 2));
                                extra = zero;
                                temp = a[(((jc - (iskew * (jc + 1))) + ioffg), (jc + 1))];
                                angle = (lit(6.283185307179586) * {
                                    let r_ = dlarnd(1, iseed);
                                    r_
                                });
                                c = (angle).cos();
                                s = (angle).sin();
                                {
                                    let w2_n = (a.len() as i32
                                        - (((irow - (iskew * jc)) + ioffg) - 1
                                            + (jc - 1) * (a.get_shape()[0] as i32)))
                                        .max(1);
                                    let mut w2_ = vwin(
                                        a,
                                        (((irow - (iskew * jc)) + ioffg) - 1
                                            + (jc - 1) * (a.get_shape()[0] as i32)),
                                        w2_n,
                                    );
                                    let w2_o = w2_.clone();
                                    dlarot(
                                        false,
                                        (jc > k),
                                        true,
                                        il,
                                        c,
                                        s,
                                        &mut w2_,
                                        ilda,
                                        &mut extra,
                                        &mut temp,
                                    )?;
                                    vput_(
                                        a,
                                        (((irow - (iskew * jc)) + ioffg) - 1
                                            + (jc - 1) * (a.get_shape()[0] as i32)),
                                        w2_n,
                                        &w2_,
                                        &w2_o,
                                    );
                                }
                                {
                                    let w2_n = (a.len() as i32
                                        - ((((1 - iskew) * jc) + ioffg) - 1
                                            + (jc - 1) * (a.get_shape()[0] as i32)))
                                        .max(1);
                                    let mut w2_ = vwin(
                                        a,
                                        ((((1 - iskew) * jc) + ioffg) - 1
                                            + (jc - 1) * (a.get_shape()[0] as i32)),
                                        w2_n,
                                    );
                                    let w2_o = w2_.clone();
                                    dlarot(
                                        true,
                                        true,
                                        false,
                                        (imin(k, (n - jc)) + 1),
                                        c,
                                        s,
                                        &mut w2_,
                                        ilda,
                                        &mut temp,
                                        &mut dummy,
                                    )?;
                                    vput_(
                                        a,
                                        ((((1 - iskew) * jc) + ioffg) - 1
                                            + (jc - 1) * (a.get_shape()[0] as i32)),
                                        w2_n,
                                        &w2_,
                                        &w2_o,
                                    );
                                }
                                icol = jc;
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = ((jc - k), 1, -(k));
                                    jch = lo_;
                                    while (st_ > 0 && jch <= hi_) || (st_ < 0 && jch >= hi_) {
                                        {
                                            dlartg(
                                                a[(
                                                    (((jch + 1) - (iskew * (icol + 1))) + ioffg),
                                                    (icol + 1),
                                                )],
                                                extra,
                                                &mut c,
                                                &mut s,
                                                &mut dummy,
                                            );
                                        }
                                        temp =
                                            a[(((jch - (iskew * (jch + 1))) + ioffg), (jch + 1))];
                                        {
                                            let w2_n = (a.len() as i32
                                                - ((((1 - iskew) * jch) + ioffg) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)))
                                                .max(1);
                                            let mut w2_ = vwin(
                                                a,
                                                ((((1 - iskew) * jch) + ioffg) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                            );
                                            let w2_o = w2_.clone();
                                            dlarot(
                                                true,
                                                true,
                                                true,
                                                (k + 2),
                                                c,
                                                -(s),
                                                &mut w2_,
                                                ilda,
                                                &mut temp,
                                                &mut extra,
                                            )?;
                                            vput_(
                                                a,
                                                ((((1 - iskew) * jch) + ioffg) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        irow = imax(1, (jch - k));
                                        il = imin((jch + 1), (k + 2));
                                        extra = zero;
                                        {
                                            let w2_n = (a.len() as i32
                                                - (((irow - (iskew * jch)) + ioffg) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)))
                                                .max(1);
                                            let mut w2_ = vwin(
                                                a,
                                                (((irow - (iskew * jch)) + ioffg) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                            );
                                            let w2_o = w2_.clone();
                                            dlarot(
                                                false,
                                                (jch > k),
                                                true,
                                                il,
                                                c,
                                                -(s),
                                                &mut w2_,
                                                ilda,
                                                &mut extra,
                                                &mut temp,
                                            )?;
                                            vput_(
                                                a,
                                                (((irow - (iskew * jch)) + ioffg) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        icol = jch;

                                        jch += st_;
                                    }
                                }

                                jc += st_;
                            }
                        }

                        k += st_;
                    }
                }
                if ((ipack != ipackg) && (ipack != 3)) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        jc = lo_;
                        while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                            irow = (ioffst - (iskew * jc));
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (jc, imin(n, (jc + uub)), 1);
                                jr = lo_;
                                while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                                    a[((jr + irow), jc)] = a[(((jc - (iskew * jr)) + ioffg), jr)];

                                    jr += st_;
                                }
                            }

                            jc += st_;
                        }
                    }
                    if (ipack == 5) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (((n - uub) + 1), n, 1);
                            jc = lo_;
                            while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) =
                                        (((n + 2) - jc), (uub + 1), 1);
                                    jr = lo_;
                                    while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                                        a[(jr, jc)] = zero;

                                        jr += st_;
                                    }
                                }

                                jc += st_;
                            }
                        }
                    }
                    if (ipackg == 6) {
                        ipackg = ipack;
                    } else {
                        ipackg = 0;
                    }
                }
            } else {
                if (ipack >= 5) {
                    ipackg = 5;
                    if (ipack == 6) {
                        ioffg = 1;
                    }
                } else {
                    ipackg = 2;
                }
                {
                    let w2_n = (1 + (((mnmin) - 1) * i32::abs((ilda + 1)))).max(1);
                    let mut w2_ = vwin(
                        a,
                        (((1 - iskew) + ioffg) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        w2_n,
                    );
                    let w2_o = w2_.clone();
                    dcopy(mnmin, d, 1, &mut w2_, (ilda + 1));
                    vput_(
                        a,
                        (((1 - iskew) + ioffg) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        w2_n,
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, uub, 1);
                    k = lo_;
                    while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((n - 1), 1, -(1));
                            jc = lo_;
                            while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                                il = imin(((n + 1) - jc), (k + 2));
                                extra = zero;
                                temp = a[(((1 + ((1 - iskew) * jc)) + ioffg), jc)];
                                angle = (lit(6.283185307179586) * {
                                    let r_ = dlarnd(1, iseed);
                                    r_
                                });
                                c = (angle).cos();
                                s = -((angle).sin());
                                {
                                    let w2_n = (a.len() as i32
                                        - ((((1 - iskew) * jc) + ioffg) - 1
                                            + (jc - 1) * (a.get_shape()[0] as i32)))
                                        .max(1);
                                    let mut w2_ = vwin(
                                        a,
                                        ((((1 - iskew) * jc) + ioffg) - 1
                                            + (jc - 1) * (a.get_shape()[0] as i32)),
                                        w2_n,
                                    );
                                    let w2_o = w2_.clone();
                                    dlarot(
                                        false,
                                        true,
                                        ((n - jc) > k),
                                        il,
                                        c,
                                        s,
                                        &mut w2_,
                                        ilda,
                                        &mut temp,
                                        &mut extra,
                                    )?;
                                    vput_(
                                        a,
                                        ((((1 - iskew) * jc) + ioffg) - 1
                                            + (jc - 1) * (a.get_shape()[0] as i32)),
                                        w2_n,
                                        &w2_,
                                        &w2_o,
                                    );
                                }
                                icol = imax(1, ((jc - k) + 1));
                                {
                                    let w2_n = (a.len() as i32
                                        - (((jc - (iskew * icol)) + ioffg) - 1
                                            + (icol - 1) * (a.get_shape()[0] as i32)))
                                        .max(1);
                                    let mut w2_ = vwin(
                                        a,
                                        (((jc - (iskew * icol)) + ioffg) - 1
                                            + (icol - 1) * (a.get_shape()[0] as i32)),
                                        w2_n,
                                    );
                                    let w2_o = w2_.clone();
                                    dlarot(
                                        true,
                                        false,
                                        true,
                                        ((jc + 2) - icol),
                                        c,
                                        s,
                                        &mut w2_,
                                        ilda,
                                        &mut dummy,
                                        &mut temp,
                                    )?;
                                    vput_(
                                        a,
                                        (((jc - (iskew * icol)) + ioffg) - 1
                                            + (icol - 1) * (a.get_shape()[0] as i32)),
                                        w2_n,
                                        &w2_,
                                        &w2_o,
                                    );
                                }
                                icol = jc;
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = ((jc + k), (n - 1), k);
                                    jch = lo_;
                                    while (st_ > 0 && jch <= hi_) || (st_ < 0 && jch >= hi_) {
                                        {
                                            dlartg(
                                                a[(((jch - (iskew * icol)) + ioffg), icol)],
                                                extra,
                                                &mut c,
                                                &mut s,
                                                &mut dummy,
                                            );
                                        }
                                        temp = a[(((1 + ((1 - iskew) * jch)) + ioffg), jch)];
                                        {
                                            let w2_n = (a.len() as i32
                                                - (((jch - (iskew * icol)) + ioffg) - 1
                                                    + (icol - 1) * (a.get_shape()[0] as i32)))
                                                .max(1);
                                            let mut w2_ = vwin(
                                                a,
                                                (((jch - (iskew * icol)) + ioffg) - 1
                                                    + (icol - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                            );
                                            let w2_o = w2_.clone();
                                            dlarot(
                                                true,
                                                true,
                                                true,
                                                (k + 2),
                                                c,
                                                s,
                                                &mut w2_,
                                                ilda,
                                                &mut extra,
                                                &mut temp,
                                            )?;
                                            vput_(
                                                a,
                                                (((jch - (iskew * icol)) + ioffg) - 1
                                                    + (icol - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        il = imin(((n + 1) - jch), (k + 2));
                                        extra = zero;
                                        {
                                            let w2_n = (a.len() as i32
                                                - ((((1 - iskew) * jch) + ioffg) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)))
                                                .max(1);
                                            let mut w2_ = vwin(
                                                a,
                                                ((((1 - iskew) * jch) + ioffg) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                            );
                                            let w2_o = w2_.clone();
                                            dlarot(
                                                false,
                                                true,
                                                ((n - jch) > k),
                                                il,
                                                c,
                                                s,
                                                &mut w2_,
                                                ilda,
                                                &mut temp,
                                                &mut extra,
                                            )?;
                                            vput_(
                                                a,
                                                ((((1 - iskew) * jch) + ioffg) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        icol = jch;

                                        jch += st_;
                                    }
                                }

                                jc += st_;
                            }
                        }

                        k += st_;
                    }
                }
                if ((ipack != ipackg) && (ipack != 4)) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (n, 1, -(1));
                        jc = lo_;
                        while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                            irow = (ioffst - (iskew * jc));
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) =
                                    (jc, imax(1, (jc - uub)), -(1));
                                jr = lo_;
                                while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                                    a[((jr + irow), jc)] = a[(((jc - (iskew * jr)) + ioffg), jr)];

                                    jr += st_;
                                }
                            }

                            jc += st_;
                        }
                    }
                    if (ipack == 6) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, uub, 1);
                            jc = lo_;
                            while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ((uub + 1) - jc), 1);
                                    jr = lo_;
                                    while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                                        a[(jr, jc)] = zero;

                                        jr += st_;
                                    }
                                }

                                jc += st_;
                            }
                        }
                    }
                    if (ipackg == 5) {
                        ipackg = ipack;
                    } else {
                        ipackg = 0;
                    }
                }
            }
        }
    } else {
        if (isym == 1) {
            {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, w2_n);
                let w2_o = w2_.clone();
                dlagge(mr, nc, llb, uub, d, a, lda, iseed, &mut w2_)?;
                iinfo = 0;
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        } else {
            {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, w2_n);
                let w2_o = w2_.clone();
                dlagsy(m, llb, d, a, lda, iseed, &mut w2_)?;
                iinfo = 0;
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        }
        if (iinfo != 0) {
            info = 3;
            {
                return Ok(info);
            }
        }
    }
    if (ipack != ipackg) {
        if (ipack == 1) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((j + 1), m, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            a[(i, j)] = zero;

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 2) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, m, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (j - 1), 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            a[(i, j)] = zero;

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 3) {
            icol = 1;
            irow = 0;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            irow = (irow + 1);
                            if (irow > lda) {
                                irow = 1;
                                icol = (icol + 1);
                            }
                            a[(irow, icol)] = a[(i, j)];

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 4) {
            icol = 1;
            irow = 0;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (j, m, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            irow = (irow + 1);
                            if (irow > lda) {
                                irow = 1;
                                icol = (icol + 1);
                            }
                            a[(irow, icol)] = a[(i, j)];

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack >= 5) {
            if (ipack == 5) {
                uub = 0;
            }
            if (ipack == 6) {
                llb = 0;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, uub, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (imin((j + llb), m), 1, -(1));
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            a[((((i - j) + uub) + 1), j)] = a[(i, j)];

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((uub + 2), n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((j - uub), imin((j + llb), m), 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            a[((((i - j) + uub) + 1), j)] = a[(i, j)];

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        }
        if ((ipack == 3) || (ipack == 4)) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (icol, m, 1);
                jc = lo_;
                while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((irow + 1), lda, 1);
                        jr = lo_;
                        while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                            a[(jr, jc)] = zero;

                            jr += st_;
                        }
                    }
                    irow = 0;

                    jc += st_;
                }
            }
        } else if (ipack >= 5) {
            ir1 = ((uub + llb) + 2);
            ir2 = ((uub + m) + 2);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                jc = lo_;
                while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, ((uub + 1) - jc), 1);
                        jr = lo_;
                        while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                            a[(jr, jc)] = zero;

                            jr += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) =
                            (imax(1, imin(ir1, (ir2 - jc))), lda, 1);
                        jr = lo_;
                        while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                            a[(jr, jc)] = zero;

                            jr += st_;
                        }
                    }

                    jc += st_;
                }
            }
        }
    }
    {
        return Ok(info);
    }

    Ok(info)
}

/// Complex Single Precision implementation of `clatmt`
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
pub fn clatmt(
    m: i32,
    n: i32,
    dist: char,
    mut iseed: &mut Fa<i32>,
    sym: char,
    mut d: &mut Fa<f32>,
    mode: i32,
    cond: f32,
    dmax: f32,
    rank: i32,
    kl: i32,
    ku: i32,
    pack: char,
    mut a: &mut Fa<Complex<f32>>,
    lda: i32,
    mut work: &mut Fa<Complex<f32>>,
) -> Result<i32> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut c: Complex<f32> = czero;
    let mut ct: Complex<f32> = czero;
    let mut ctemp: Complex<f32> = czero;
    let mut dummy: Complex<f32> = czero;
    let mut extra: Complex<f32> = czero;
    let mut s: Complex<f32> = czero;
    let mut st: Complex<f32> = czero;
    let mut alpha: f32 = zero;
    let mut angle: f32 = zero;
    let mut realc: f32 = zero;
    let mut temp: f32 = zero;
    let mut i: i32 = 0;
    let mut ic: i32 = 0;
    let mut icol: i32 = 0;
    let mut idist: i32 = 0;
    let mut iendch: i32 = 0;
    let mut iinfo: i32 = 0;
    let mut il: i32 = 0;
    let mut ilda: i32 = 0;
    let mut ioffg: i32 = 0;
    let mut ioffst: i32 = 0;
    let mut ipack: i32 = 0;
    let mut ipackg: i32 = 0;
    let mut ir: i32 = 0;
    let mut ir1: i32 = 0;
    let mut ir2: i32 = 0;
    let mut irow: i32 = 0;
    let mut irsign: i32 = 0;
    let mut iskew: i32 = 0;
    let mut isym: i32 = 0;
    let mut isympk: i32 = 0;
    let mut j: i32 = 0;
    let mut jc: i32 = 0;
    let mut jch: i32 = 0;
    let mut jkl: i32 = 0;
    let mut jku: i32 = 0;
    let mut jr: i32 = 0;
    let mut k: i32 = 0;
    let mut llb: i32 = 0;
    let mut minlda: i32 = 0;
    let mut mnmin: i32 = 0;
    let mut mr: i32 = 0;
    let mut nc: i32 = 0;
    let mut uub: i32 = 0;
    let mut csym: bool = false;
    let mut givens: bool = false;
    let mut ilextr: bool = false;
    let mut iltemp: bool = false;
    let mut topdwn: bool = false;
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
    if lsame(sym, 'N') {
        isym = 1;
        irsign = 0;
        csym = false;
    } else if lsame(sym, 'P') {
        isym = 2;
        irsign = 0;
        csym = false;
    } else if lsame(sym, 'S') {
        isym = 2;
        irsign = 0;
        csym = true;
    } else if lsame(sym, 'H') {
        isym = 2;
        irsign = 1;
        csym = false;
    } else {
        isym = -(1);
    }
    isympk = 0;
    if lsame(pack, 'N') {
        ipack = 0;
    } else if lsame(pack, 'U') {
        ipack = 1;
        isympk = 1;
    } else if lsame(pack, 'L') {
        ipack = 2;
        isympk = 1;
    } else if lsame(pack, 'C') {
        ipack = 3;
        isympk = 2;
    } else if lsame(pack, 'R') {
        ipack = 4;
        isympk = 3;
    } else if lsame(pack, 'B') {
        ipack = 5;
        isympk = 3;
    } else if lsame(pack, 'Q') {
        ipack = 6;
        isympk = 2;
    } else if lsame(pack, 'Z') {
        ipack = 7;
    } else {
        ipack = -(1);
    }
    mnmin = imin(m, n);
    llb = imin(kl, (m - 1));
    uub = imin(ku, (n - 1));
    mr = imin(m, (n + llb));
    nc = imin(n, (m + uub));
    if ((ipack == 5) || (ipack == 6)) {
        minlda = (uub + 1);
    } else if (ipack == 7) {
        minlda = ((llb + uub) + 1);
    } else {
        minlda = m;
    }
    givens = false;
    if (isym == 1) {
        if (fr((llb + uub)) < (lit(0.3) * fr(imax(1, (mr + nc))))) {
            givens = true;
        }
    } else {
        if ((2 * llb) < m) {
            givens = true;
        }
    }
    if ((lda < m) && (lda >= minlda)) {
        givens = true;
    }
    if (m < 0) {
        info = -(1);
    } else if ((m != n) && (isym != 1)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (idist == -(1)) {
        info = -(3);
    } else if (isym == -(1)) {
        info = -(5);
    } else if (i32::abs(mode) > 6) {
        info = -(7);
    } else if (((mode != 0) && (i32::abs(mode) != 6)) && (cond < one)) {
        info = -(8);
    } else if (kl < 0) {
        info = -(10);
    } else if ((ku < 0) || ((isym != 1) && (kl != ku))) {
        info = -(11);
    } else if (((((ipack == -(1)) || ((isympk == 1) && (isym == 1)))
        || (((isympk == 2) && (isym == 1)) && (kl > 0)))
        || (((isympk == 3) && (isym == 1)) && (ku > 0)))
        || ((isympk != 0) && (m != n)))
    {
        info = -(12);
    } else if (lda < imax(1, minlda)) {
        info = -(14);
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
        slatm7(mode, cond, irsign, idist, iseed, d, mnmin, rank)?;
        iinfo = 0;
    }
    if (iinfo != 0) {
        info = 1;
        {
            return Ok(info);
        }
    }
    if ((d[1_i32]).abs() <= (d[rank]).abs()) {
        topdwn = true;
    } else {
        topdwn = false;
    }
    if ((mode != 0) && (i32::abs(mode) != 6)) {
        temp = (d[1_i32]).abs();
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, rank, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                temp = fmax(temp, (d[i]).abs());

                i += st_;
            }
        }
        if (temp > zero) {
            alpha = (dmax / temp);
        } else {
            info = 2;
            {
                return Ok(info);
            }
        }
        {
            sscal(rank, alpha, d, 1);
        }
    }
    {
        claset(None, lda, n, czero, czero, a, lda);
    }
    if (ipack > 4) {
        ilda = (lda - 1);
        iskew = 1;
        if (ipack > 5) {
            ioffst = (uub + 1);
        } else {
            ioffst = 1;
        }
    } else {
        ilda = lda;
        iskew = 0;
        ioffst = 0;
    }
    ipackg = 0;
    if ((llb == 0) && (uub == 0)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, mnmin, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                a[((((1 - iskew) * j) + ioffst), j)] = T::new(d[j], zero);

                j += st_;
            }
        }
        if ((ipack <= 2) || (ipack >= 5)) {
            ipackg = ipack;
        }
    } else if givens {
        if (isym == 1) {
            if (ipack > 4) {
                ipackg = ipack;
            } else {
                ipackg = 0;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, mnmin, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    a[((((1 - iskew) * j) + ioffst), j)] = T::new(d[j], zero);

                    j += st_;
                }
            }
            if topdwn {
                jkl = 0;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, uub, 1);
                    jku = lo_;
                    while (st_ > 0 && jku <= hi_) || (st_ < 0 && jku >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) =
                                (1, ((imin((m + jku), n) + jkl) - 1), 1);
                            jr = lo_;
                            while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                                extra = czero;
                                angle = (lit(6.283185307179586) * {
                                    let r_ = slarnd(1, iseed);
                                    r_
                                });
                                c = (T::from_real((angle).cos()) * {
                                    let r_ = clarnd(5, iseed);
                                    r_
                                });
                                s = (T::from_real((angle).sin()) * {
                                    let r_ = clarnd(5, iseed);
                                    r_
                                });
                                icol = imax(1, (jr - jkl));
                                if (jr < m) {
                                    il = ((imin(n, (jr + jku)) + 1) - icol);
                                    {
                                        let w2_n = (a.len() as i32
                                            - (((jr - (iskew * icol)) + ioffst) - 1
                                                + (icol - 1) * (a.get_shape()[0] as i32)))
                                            .max(1);
                                        let mut w2_ = vwin(
                                            a,
                                            (((jr - (iskew * icol)) + ioffst) - 1
                                                + (icol - 1) * (a.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        clarot(
                                            true,
                                            (jr > jkl),
                                            false,
                                            il,
                                            c,
                                            s,
                                            &mut w2_,
                                            ilda,
                                            &mut extra,
                                            &mut dummy,
                                        )?;
                                        vput_(
                                            a,
                                            (((jr - (iskew * icol)) + ioffst) - 1
                                                + (icol - 1) * (a.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                    }
                                }
                                ir = jr;
                                ic = icol;
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) =
                                        ((jr - jkl), 1, (-(jkl) - jku));
                                    jch = lo_;
                                    while (st_ > 0 && jch <= hi_) || (st_ < 0 && jch >= hi_) {
                                        if (ir < m) {
                                            {
                                                clartg(
                                                    a[(
                                                        (((ir + 1) - (iskew * (ic + 1))) + ioffst),
                                                        (ic + 1),
                                                    )],
                                                    extra,
                                                    &mut realc,
                                                    &mut s,
                                                    &mut dummy,
                                                );
                                            }
                                            dummy = {
                                                let r_ = clarnd(5, iseed);
                                                r_
                                            };
                                            c = (T::from_real(realc) * dummy).conjugate();
                                            s = (neg((s * dummy))).conjugate();
                                        }
                                        irow = imax(1, (jch - jku));
                                        il = ((ir + 2) - irow);
                                        ctemp = czero;
                                        iltemp = (jch > jku);
                                        {
                                            let w2_n = (a.len() as i32
                                                - (((irow - (iskew * ic)) + ioffst) - 1
                                                    + (ic - 1) * (a.get_shape()[0] as i32)))
                                                .max(1);
                                            let mut w2_ = vwin(
                                                a,
                                                (((irow - (iskew * ic)) + ioffst) - 1
                                                    + (ic - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                            );
                                            let w2_o = w2_.clone();
                                            clarot(
                                                false, iltemp, true, il, c, s, &mut w2_, ilda,
                                                &mut ctemp, &mut extra,
                                            )?;
                                            vput_(
                                                a,
                                                (((irow - (iskew * ic)) + ioffst) - 1
                                                    + (ic - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        if iltemp {
                                            {
                                                clartg(
                                                    a[(
                                                        (((irow + 1) - (iskew * (ic + 1)))
                                                            + ioffst),
                                                        (ic + 1),
                                                    )],
                                                    ctemp,
                                                    &mut realc,
                                                    &mut s,
                                                    &mut dummy,
                                                );
                                            }
                                            dummy = {
                                                let r_ = clarnd(5, iseed);
                                                r_
                                            };
                                            c = (T::from_real(realc) * dummy).conjugate();
                                            s = (neg((s * dummy))).conjugate();
                                            icol = imax(1, ((jch - jku) - jkl));
                                            il = ((ic + 2) - icol);
                                            extra = czero;
                                            {
                                                let w2_n = (a.len() as i32
                                                    - (((irow - (iskew * icol)) + ioffst) - 1
                                                        + (icol - 1) * (a.get_shape()[0] as i32)))
                                                    .max(1);
                                                let mut w2_ = vwin(
                                                    a,
                                                    (((irow - (iskew * icol)) + ioffst) - 1
                                                        + (icol - 1) * (a.get_shape()[0] as i32)),
                                                    w2_n,
                                                );
                                                let w2_o = w2_.clone();
                                                clarot(
                                                    true,
                                                    (jch > (jku + jkl)),
                                                    true,
                                                    il,
                                                    c,
                                                    s,
                                                    &mut w2_,
                                                    ilda,
                                                    &mut extra,
                                                    &mut ctemp,
                                                )?;
                                                vput_(
                                                    a,
                                                    (((irow - (iskew * icol)) + ioffst) - 1
                                                        + (icol - 1) * (a.get_shape()[0] as i32)),
                                                    w2_n,
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ic = icol;
                                            ir = irow;
                                        }

                                        jch += st_;
                                    }
                                }

                                jr += st_;
                            }
                        }

                        jku += st_;
                    }
                }
                jku = uub;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, llb, 1);
                    jkl = lo_;
                    while (st_ > 0 && jkl <= hi_) || (st_ < 0 && jkl >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) =
                                (1, ((imin((n + jkl), m) + jku) - 1), 1);
                            jc = lo_;
                            while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                                extra = czero;
                                angle = (lit(6.283185307179586) * {
                                    let r_ = slarnd(1, iseed);
                                    r_
                                });
                                c = (T::from_real((angle).cos()) * {
                                    let r_ = clarnd(5, iseed);
                                    r_
                                });
                                s = (T::from_real((angle).sin()) * {
                                    let r_ = clarnd(5, iseed);
                                    r_
                                });
                                irow = imax(1, (jc - jku));
                                if (jc < n) {
                                    il = ((imin(m, (jc + jkl)) + 1) - irow);
                                    {
                                        let w2_n = (a.len() as i32
                                            - (((irow - (iskew * jc)) + ioffst) - 1
                                                + (jc - 1) * (a.get_shape()[0] as i32)))
                                            .max(1);
                                        let mut w2_ = vwin(
                                            a,
                                            (((irow - (iskew * jc)) + ioffst) - 1
                                                + (jc - 1) * (a.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        clarot(
                                            false,
                                            (jc > jku),
                                            false,
                                            il,
                                            c,
                                            s,
                                            &mut w2_,
                                            ilda,
                                            &mut extra,
                                            &mut dummy,
                                        )?;
                                        vput_(
                                            a,
                                            (((irow - (iskew * jc)) + ioffst) - 1
                                                + (jc - 1) * (a.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                    }
                                }
                                ic = jc;
                                ir = irow;
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) =
                                        ((jc - jku), 1, (-(jkl) - jku));
                                    jch = lo_;
                                    while (st_ > 0 && jch <= hi_) || (st_ < 0 && jch >= hi_) {
                                        if (ic < n) {
                                            {
                                                clartg(
                                                    a[(
                                                        (((ir + 1) - (iskew * (ic + 1))) + ioffst),
                                                        (ic + 1),
                                                    )],
                                                    extra,
                                                    &mut realc,
                                                    &mut s,
                                                    &mut dummy,
                                                );
                                            }
                                            dummy = {
                                                let r_ = clarnd(5, iseed);
                                                r_
                                            };
                                            c = (T::from_real(realc) * dummy).conjugate();
                                            s = (neg((s * dummy))).conjugate();
                                        }
                                        icol = imax(1, (jch - jkl));
                                        il = ((ic + 2) - icol);
                                        ctemp = czero;
                                        iltemp = (jch > jkl);
                                        {
                                            let w2_n = (a.len() as i32
                                                - (((ir - (iskew * icol)) + ioffst) - 1
                                                    + (icol - 1) * (a.get_shape()[0] as i32)))
                                                .max(1);
                                            let mut w2_ = vwin(
                                                a,
                                                (((ir - (iskew * icol)) + ioffst) - 1
                                                    + (icol - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                            );
                                            let w2_o = w2_.clone();
                                            clarot(
                                                true, iltemp, true, il, c, s, &mut w2_, ilda,
                                                &mut ctemp, &mut extra,
                                            )?;
                                            vput_(
                                                a,
                                                (((ir - (iskew * icol)) + ioffst) - 1
                                                    + (icol - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        if iltemp {
                                            {
                                                clartg(
                                                    a[(
                                                        (((ir + 1) - (iskew * (icol + 1)))
                                                            + ioffst),
                                                        (icol + 1),
                                                    )],
                                                    ctemp,
                                                    &mut realc,
                                                    &mut s,
                                                    &mut dummy,
                                                );
                                            }
                                            dummy = {
                                                let r_ = clarnd(5, iseed);
                                                r_
                                            };
                                            c = (T::from_real(realc) * dummy).conjugate();
                                            s = (neg((s * dummy))).conjugate();
                                            irow = imax(1, ((jch - jkl) - jku));
                                            il = ((ir + 2) - irow);
                                            extra = czero;
                                            {
                                                let w2_n = (a.len() as i32
                                                    - (((irow - (iskew * icol)) + ioffst) - 1
                                                        + (icol - 1) * (a.get_shape()[0] as i32)))
                                                    .max(1);
                                                let mut w2_ = vwin(
                                                    a,
                                                    (((irow - (iskew * icol)) + ioffst) - 1
                                                        + (icol - 1) * (a.get_shape()[0] as i32)),
                                                    w2_n,
                                                );
                                                let w2_o = w2_.clone();
                                                clarot(
                                                    false,
                                                    (jch > (jkl + jku)),
                                                    true,
                                                    il,
                                                    c,
                                                    s,
                                                    &mut w2_,
                                                    ilda,
                                                    &mut extra,
                                                    &mut ctemp,
                                                )?;
                                                vput_(
                                                    a,
                                                    (((irow - (iskew * icol)) + ioffst) - 1
                                                        + (icol - 1) * (a.get_shape()[0] as i32)),
                                                    w2_n,
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ic = icol;
                                            ir = irow;
                                        }

                                        jch += st_;
                                    }
                                }

                                jc += st_;
                            }
                        }

                        jkl += st_;
                    }
                }
            } else {
                jkl = 0;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, uub, 1);
                    jku = lo_;
                    while (st_ > 0 && jku <= hi_) || (st_ < 0 && jku >= hi_) {
                        iendch = (imin(m, (n + jkl)) - 1);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) =
                                ((imin((m + jku), n) - 1), (1 - jkl), -(1));
                            jc = lo_;
                            while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                                extra = czero;
                                angle = (lit(6.283185307179586) * {
                                    let r_ = slarnd(1, iseed);
                                    r_
                                });
                                c = (T::from_real((angle).cos()) * {
                                    let r_ = clarnd(5, iseed);
                                    r_
                                });
                                s = (T::from_real((angle).sin()) * {
                                    let r_ = clarnd(5, iseed);
                                    r_
                                });
                                irow = imax(1, ((jc - jku) + 1));
                                if (jc > 0) {
                                    il = ((imin(m, ((jc + jkl) + 1)) + 1) - irow);
                                    {
                                        let w2_n = (a.len() as i32
                                            - (((irow - (iskew * jc)) + ioffst) - 1
                                                + (jc - 1) * (a.get_shape()[0] as i32)))
                                            .max(1);
                                        let mut w2_ = vwin(
                                            a,
                                            (((irow - (iskew * jc)) + ioffst) - 1
                                                + (jc - 1) * (a.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        clarot(
                                            false,
                                            false,
                                            ((jc + jkl) < m),
                                            il,
                                            c,
                                            s,
                                            &mut w2_,
                                            ilda,
                                            &mut dummy,
                                            &mut extra,
                                        )?;
                                        vput_(
                                            a,
                                            (((irow - (iskew * jc)) + ioffst) - 1
                                                + (jc - 1) * (a.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                    }
                                }
                                ic = jc;
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) =
                                        ((jc + jkl), iendch, (jkl + jku));
                                    jch = lo_;
                                    while (st_ > 0 && jch <= hi_) || (st_ < 0 && jch >= hi_) {
                                        ilextr = (ic > 0);
                                        if ilextr {
                                            {
                                                clartg(
                                                    a[(((jch - (iskew * ic)) + ioffst), ic)],
                                                    extra,
                                                    &mut realc,
                                                    &mut s,
                                                    &mut dummy,
                                                );
                                            }
                                            dummy = {
                                                let r_ = clarnd(5, iseed);
                                                r_
                                            };
                                            c = (T::from_real(realc) * dummy);
                                            s = (s * dummy);
                                        }
                                        ic = imax(1, ic);
                                        icol = imin((n - 1), (jch + jku));
                                        iltemp = ((jch + jku) < n);
                                        ctemp = czero;
                                        {
                                            let w2_n = (a.len() as i32
                                                - (((jch - (iskew * ic)) + ioffst) - 1
                                                    + (ic - 1) * (a.get_shape()[0] as i32)))
                                                .max(1);
                                            let mut w2_ = vwin(
                                                a,
                                                (((jch - (iskew * ic)) + ioffst) - 1
                                                    + (ic - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                            );
                                            let w2_o = w2_.clone();
                                            clarot(
                                                true,
                                                ilextr,
                                                iltemp,
                                                ((icol + 2) - ic),
                                                c,
                                                s,
                                                &mut w2_,
                                                ilda,
                                                &mut extra,
                                                &mut ctemp,
                                            )?;
                                            vput_(
                                                a,
                                                (((jch - (iskew * ic)) + ioffst) - 1
                                                    + (ic - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        if iltemp {
                                            {
                                                clartg(
                                                    a[(((jch - (iskew * icol)) + ioffst), icol)],
                                                    ctemp,
                                                    &mut realc,
                                                    &mut s,
                                                    &mut dummy,
                                                );
                                            }
                                            dummy = {
                                                let r_ = clarnd(5, iseed);
                                                r_
                                            };
                                            c = (T::from_real(realc) * dummy);
                                            s = (s * dummy);
                                            il = ((imin(iendch, ((jch + jkl) + jku)) + 2) - jch);
                                            extra = czero;
                                            {
                                                let w2_n = (a.len() as i32
                                                    - (((jch - (iskew * icol)) + ioffst) - 1
                                                        + (icol - 1) * (a.get_shape()[0] as i32)))
                                                    .max(1);
                                                let mut w2_ = vwin(
                                                    a,
                                                    (((jch - (iskew * icol)) + ioffst) - 1
                                                        + (icol - 1) * (a.get_shape()[0] as i32)),
                                                    w2_n,
                                                );
                                                let w2_o = w2_.clone();
                                                clarot(
                                                    false,
                                                    true,
                                                    (((jch + jkl) + jku) <= iendch),
                                                    il,
                                                    c,
                                                    s,
                                                    &mut w2_,
                                                    ilda,
                                                    &mut ctemp,
                                                    &mut extra,
                                                )?;
                                                vput_(
                                                    a,
                                                    (((jch - (iskew * icol)) + ioffst) - 1
                                                        + (icol - 1) * (a.get_shape()[0] as i32)),
                                                    w2_n,
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ic = icol;
                                        }

                                        jch += st_;
                                    }
                                }

                                jc += st_;
                            }
                        }

                        jku += st_;
                    }
                }
                jku = uub;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, llb, 1);
                    jkl = lo_;
                    while (st_ > 0 && jkl <= hi_) || (st_ < 0 && jkl >= hi_) {
                        iendch = (imin(n, (m + jku)) - 1);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) =
                                ((imin((n + jkl), m) - 1), (1 - jku), -(1));
                            jr = lo_;
                            while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                                extra = czero;
                                angle = (lit(6.283185307179586) * {
                                    let r_ = slarnd(1, iseed);
                                    r_
                                });
                                c = (T::from_real((angle).cos()) * {
                                    let r_ = clarnd(5, iseed);
                                    r_
                                });
                                s = (T::from_real((angle).sin()) * {
                                    let r_ = clarnd(5, iseed);
                                    r_
                                });
                                icol = imax(1, ((jr - jkl) + 1));
                                if (jr > 0) {
                                    il = ((imin(n, ((jr + jku) + 1)) + 1) - icol);
                                    {
                                        let w2_n = (a.len() as i32
                                            - (((jr - (iskew * icol)) + ioffst) - 1
                                                + (icol - 1) * (a.get_shape()[0] as i32)))
                                            .max(1);
                                        let mut w2_ = vwin(
                                            a,
                                            (((jr - (iskew * icol)) + ioffst) - 1
                                                + (icol - 1) * (a.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        clarot(
                                            true,
                                            false,
                                            ((jr + jku) < n),
                                            il,
                                            c,
                                            s,
                                            &mut w2_,
                                            ilda,
                                            &mut dummy,
                                            &mut extra,
                                        )?;
                                        vput_(
                                            a,
                                            (((jr - (iskew * icol)) + ioffst) - 1
                                                + (icol - 1) * (a.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                    }
                                }
                                ir = jr;
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) =
                                        ((jr + jku), iendch, (jkl + jku));
                                    jch = lo_;
                                    while (st_ > 0 && jch <= hi_) || (st_ < 0 && jch >= hi_) {
                                        ilextr = (ir > 0);
                                        if ilextr {
                                            {
                                                clartg(
                                                    a[(((ir - (iskew * jch)) + ioffst), jch)],
                                                    extra,
                                                    &mut realc,
                                                    &mut s,
                                                    &mut dummy,
                                                );
                                            }
                                            dummy = {
                                                let r_ = clarnd(5, iseed);
                                                r_
                                            };
                                            c = (T::from_real(realc) * dummy);
                                            s = (s * dummy);
                                        }
                                        ir = imax(1, ir);
                                        irow = imin((m - 1), (jch + jkl));
                                        iltemp = ((jch + jkl) < m);
                                        ctemp = czero;
                                        {
                                            let w2_n = (a.len() as i32
                                                - (((ir - (iskew * jch)) + ioffst) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)))
                                                .max(1);
                                            let mut w2_ = vwin(
                                                a,
                                                (((ir - (iskew * jch)) + ioffst) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                            );
                                            let w2_o = w2_.clone();
                                            clarot(
                                                false,
                                                ilextr,
                                                iltemp,
                                                ((irow + 2) - ir),
                                                c,
                                                s,
                                                &mut w2_,
                                                ilda,
                                                &mut extra,
                                                &mut ctemp,
                                            )?;
                                            vput_(
                                                a,
                                                (((ir - (iskew * jch)) + ioffst) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        if iltemp {
                                            {
                                                clartg(
                                                    a[(((irow - (iskew * jch)) + ioffst), jch)],
                                                    ctemp,
                                                    &mut realc,
                                                    &mut s,
                                                    &mut dummy,
                                                );
                                            }
                                            dummy = {
                                                let r_ = clarnd(5, iseed);
                                                r_
                                            };
                                            c = (T::from_real(realc) * dummy);
                                            s = (s * dummy);
                                            il = ((imin(iendch, ((jch + jkl) + jku)) + 2) - jch);
                                            extra = czero;
                                            {
                                                let w2_n = (a.len() as i32
                                                    - (((irow - (iskew * jch)) + ioffst) - 1
                                                        + (jch - 1) * (a.get_shape()[0] as i32)))
                                                    .max(1);
                                                let mut w2_ = vwin(
                                                    a,
                                                    (((irow - (iskew * jch)) + ioffst) - 1
                                                        + (jch - 1) * (a.get_shape()[0] as i32)),
                                                    w2_n,
                                                );
                                                let w2_o = w2_.clone();
                                                clarot(
                                                    true,
                                                    true,
                                                    (((jch + jkl) + jku) <= iendch),
                                                    il,
                                                    c,
                                                    s,
                                                    &mut w2_,
                                                    ilda,
                                                    &mut ctemp,
                                                    &mut extra,
                                                )?;
                                                vput_(
                                                    a,
                                                    (((irow - (iskew * jch)) + ioffst) - 1
                                                        + (jch - 1) * (a.get_shape()[0] as i32)),
                                                    w2_n,
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ir = irow;
                                        }

                                        jch += st_;
                                    }
                                }

                                jr += st_;
                            }
                        }

                        jkl += st_;
                    }
                }
            }
        } else {
            ipackg = ipack;
            ioffg = ioffst;
            if topdwn {
                if (ipack >= 5) {
                    ipackg = 6;
                    ioffg = (uub + 1);
                } else {
                    ipackg = 1;
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, mnmin, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        a[((((1 - iskew) * j) + ioffg), j)] = T::new(d[j], zero);

                        j += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, uub, 1);
                    k = lo_;
                    while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
                            jc = lo_;
                            while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                                irow = imax(1, (jc - k));
                                il = imin((jc + 1), (k + 2));
                                extra = czero;
                                ctemp = a[(((jc - (iskew * (jc + 1))) + ioffg), (jc + 1))];
                                angle = (lit(6.283185307179586) * {
                                    let r_ = slarnd(1, iseed);
                                    r_
                                });
                                c = (T::from_real((angle).cos()) * {
                                    let r_ = clarnd(5, iseed);
                                    r_
                                });
                                s = (T::from_real((angle).sin()) * {
                                    let r_ = clarnd(5, iseed);
                                    r_
                                });
                                if csym {
                                    ct = c;
                                    st = s;
                                } else {
                                    ctemp = (ctemp).conjugate();
                                    ct = (c).conjugate();
                                    st = (s).conjugate();
                                }
                                {
                                    let w2_n = (a.len() as i32
                                        - (((irow - (iskew * jc)) + ioffg) - 1
                                            + (jc - 1) * (a.get_shape()[0] as i32)))
                                        .max(1);
                                    let mut w2_ = vwin(
                                        a,
                                        (((irow - (iskew * jc)) + ioffg) - 1
                                            + (jc - 1) * (a.get_shape()[0] as i32)),
                                        w2_n,
                                    );
                                    let w2_o = w2_.clone();
                                    clarot(
                                        false,
                                        (jc > k),
                                        true,
                                        il,
                                        c,
                                        s,
                                        &mut w2_,
                                        ilda,
                                        &mut extra,
                                        &mut ctemp,
                                    )?;
                                    vput_(
                                        a,
                                        (((irow - (iskew * jc)) + ioffg) - 1
                                            + (jc - 1) * (a.get_shape()[0] as i32)),
                                        w2_n,
                                        &w2_,
                                        &w2_o,
                                    );
                                }
                                {
                                    let w2_n = (a.len() as i32
                                        - ((((1 - iskew) * jc) + ioffg) - 1
                                            + (jc - 1) * (a.get_shape()[0] as i32)))
                                        .max(1);
                                    let mut w2_ = vwin(
                                        a,
                                        ((((1 - iskew) * jc) + ioffg) - 1
                                            + (jc - 1) * (a.get_shape()[0] as i32)),
                                        w2_n,
                                    );
                                    let w2_o = w2_.clone();
                                    clarot(
                                        true,
                                        true,
                                        false,
                                        (imin(k, (n - jc)) + 1),
                                        ct,
                                        st,
                                        &mut w2_,
                                        ilda,
                                        &mut ctemp,
                                        &mut dummy,
                                    )?;
                                    vput_(
                                        a,
                                        ((((1 - iskew) * jc) + ioffg) - 1
                                            + (jc - 1) * (a.get_shape()[0] as i32)),
                                        w2_n,
                                        &w2_,
                                        &w2_o,
                                    );
                                }
                                icol = jc;
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = ((jc - k), 1, -(k));
                                    jch = lo_;
                                    while (st_ > 0 && jch <= hi_) || (st_ < 0 && jch >= hi_) {
                                        {
                                            clartg(
                                                a[(
                                                    (((jch + 1) - (iskew * (icol + 1))) + ioffg),
                                                    (icol + 1),
                                                )],
                                                extra,
                                                &mut realc,
                                                &mut s,
                                                &mut dummy,
                                            );
                                        }
                                        dummy = {
                                            let r_ = clarnd(5, iseed);
                                            r_
                                        };
                                        c = (T::from_real(realc) * dummy).conjugate();
                                        s = (neg((s * dummy))).conjugate();
                                        ctemp =
                                            a[(((jch - (iskew * (jch + 1))) + ioffg), (jch + 1))];
                                        if csym {
                                            ct = c;
                                            st = s;
                                        } else {
                                            ctemp = (ctemp).conjugate();
                                            ct = (c).conjugate();
                                            st = (s).conjugate();
                                        }
                                        {
                                            let w2_n = (a.len() as i32
                                                - ((((1 - iskew) * jch) + ioffg) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)))
                                                .max(1);
                                            let mut w2_ = vwin(
                                                a,
                                                ((((1 - iskew) * jch) + ioffg) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                            );
                                            let w2_o = w2_.clone();
                                            clarot(
                                                true,
                                                true,
                                                true,
                                                (k + 2),
                                                c,
                                                s,
                                                &mut w2_,
                                                ilda,
                                                &mut ctemp,
                                                &mut extra,
                                            )?;
                                            vput_(
                                                a,
                                                ((((1 - iskew) * jch) + ioffg) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        irow = imax(1, (jch - k));
                                        il = imin((jch + 1), (k + 2));
                                        extra = czero;
                                        {
                                            let w2_n = (a.len() as i32
                                                - (((irow - (iskew * jch)) + ioffg) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)))
                                                .max(1);
                                            let mut w2_ = vwin(
                                                a,
                                                (((irow - (iskew * jch)) + ioffg) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                            );
                                            let w2_o = w2_.clone();
                                            clarot(
                                                false,
                                                (jch > k),
                                                true,
                                                il,
                                                ct,
                                                st,
                                                &mut w2_,
                                                ilda,
                                                &mut extra,
                                                &mut ctemp,
                                            )?;
                                            vput_(
                                                a,
                                                (((irow - (iskew * jch)) + ioffg) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        icol = jch;

                                        jch += st_;
                                    }
                                }

                                jc += st_;
                            }
                        }

                        k += st_;
                    }
                }
                if ((ipack != ipackg) && (ipack != 3)) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        jc = lo_;
                        while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                            irow = (ioffst - (iskew * jc));
                            if csym {
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) =
                                        (jc, imin(n, (jc + uub)), 1);
                                    jr = lo_;
                                    while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                                        a[((jr + irow), jc)] =
                                            a[(((jc - (iskew * jr)) + ioffg), jr)];

                                        jr += st_;
                                    }
                                }
                            } else {
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) =
                                        (jc, imin(n, (jc + uub)), 1);
                                    jr = lo_;
                                    while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                                        a[((jr + irow), jc)] =
                                            (a[(((jc - (iskew * jr)) + ioffg), jr)]).conjugate();

                                        jr += st_;
                                    }
                                }
                            }

                            jc += st_;
                        }
                    }
                    if (ipack == 5) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (((n - uub) + 1), n, 1);
                            jc = lo_;
                            while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) =
                                        (((n + 2) - jc), (uub + 1), 1);
                                    jr = lo_;
                                    while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                                        a[(jr, jc)] = czero;

                                        jr += st_;
                                    }
                                }

                                jc += st_;
                            }
                        }
                    }
                    if (ipackg == 6) {
                        ipackg = ipack;
                    } else {
                        ipackg = 0;
                    }
                }
            } else {
                if (ipack >= 5) {
                    ipackg = 5;
                    if (ipack == 6) {
                        ioffg = 1;
                    }
                } else {
                    ipackg = 2;
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, mnmin, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        a[((((1 - iskew) * j) + ioffg), j)] = T::new(d[j], zero);

                        j += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, uub, 1);
                    k = lo_;
                    while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((n - 1), 1, -(1));
                            jc = lo_;
                            while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                                il = imin(((n + 1) - jc), (k + 2));
                                extra = czero;
                                ctemp = a[(((1 + ((1 - iskew) * jc)) + ioffg), jc)];
                                angle = (lit(6.283185307179586) * {
                                    let r_ = slarnd(1, iseed);
                                    r_
                                });
                                c = (T::from_real((angle).cos()) * {
                                    let r_ = clarnd(5, iseed);
                                    r_
                                });
                                s = (T::from_real((angle).sin()) * {
                                    let r_ = clarnd(5, iseed);
                                    r_
                                });
                                if csym {
                                    ct = c;
                                    st = s;
                                } else {
                                    ctemp = (ctemp).conjugate();
                                    ct = (c).conjugate();
                                    st = (s).conjugate();
                                }
                                {
                                    let w2_n = (a.len() as i32
                                        - ((((1 - iskew) * jc) + ioffg) - 1
                                            + (jc - 1) * (a.get_shape()[0] as i32)))
                                        .max(1);
                                    let mut w2_ = vwin(
                                        a,
                                        ((((1 - iskew) * jc) + ioffg) - 1
                                            + (jc - 1) * (a.get_shape()[0] as i32)),
                                        w2_n,
                                    );
                                    let w2_o = w2_.clone();
                                    clarot(
                                        false,
                                        true,
                                        ((n - jc) > k),
                                        il,
                                        c,
                                        s,
                                        &mut w2_,
                                        ilda,
                                        &mut ctemp,
                                        &mut extra,
                                    )?;
                                    vput_(
                                        a,
                                        ((((1 - iskew) * jc) + ioffg) - 1
                                            + (jc - 1) * (a.get_shape()[0] as i32)),
                                        w2_n,
                                        &w2_,
                                        &w2_o,
                                    );
                                }
                                icol = imax(1, ((jc - k) + 1));
                                {
                                    let w2_n = (a.len() as i32
                                        - (((jc - (iskew * icol)) + ioffg) - 1
                                            + (icol - 1) * (a.get_shape()[0] as i32)))
                                        .max(1);
                                    let mut w2_ = vwin(
                                        a,
                                        (((jc - (iskew * icol)) + ioffg) - 1
                                            + (icol - 1) * (a.get_shape()[0] as i32)),
                                        w2_n,
                                    );
                                    let w2_o = w2_.clone();
                                    clarot(
                                        true,
                                        false,
                                        true,
                                        ((jc + 2) - icol),
                                        ct,
                                        st,
                                        &mut w2_,
                                        ilda,
                                        &mut dummy,
                                        &mut ctemp,
                                    )?;
                                    vput_(
                                        a,
                                        (((jc - (iskew * icol)) + ioffg) - 1
                                            + (icol - 1) * (a.get_shape()[0] as i32)),
                                        w2_n,
                                        &w2_,
                                        &w2_o,
                                    );
                                }
                                icol = jc;
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = ((jc + k), (n - 1), k);
                                    jch = lo_;
                                    while (st_ > 0 && jch <= hi_) || (st_ < 0 && jch >= hi_) {
                                        {
                                            clartg(
                                                a[(((jch - (iskew * icol)) + ioffg), icol)],
                                                extra,
                                                &mut realc,
                                                &mut s,
                                                &mut dummy,
                                            );
                                        }
                                        dummy = {
                                            let r_ = clarnd(5, iseed);
                                            r_
                                        };
                                        c = (T::from_real(realc) * dummy);
                                        s = (s * dummy);
                                        ctemp = a[(((1 + ((1 - iskew) * jch)) + ioffg), jch)];
                                        if csym {
                                            ct = c;
                                            st = s;
                                        } else {
                                            ctemp = (ctemp).conjugate();
                                            ct = (c).conjugate();
                                            st = (s).conjugate();
                                        }
                                        {
                                            let w2_n = (a.len() as i32
                                                - (((jch - (iskew * icol)) + ioffg) - 1
                                                    + (icol - 1) * (a.get_shape()[0] as i32)))
                                                .max(1);
                                            let mut w2_ = vwin(
                                                a,
                                                (((jch - (iskew * icol)) + ioffg) - 1
                                                    + (icol - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                            );
                                            let w2_o = w2_.clone();
                                            clarot(
                                                true,
                                                true,
                                                true,
                                                (k + 2),
                                                c,
                                                s,
                                                &mut w2_,
                                                ilda,
                                                &mut extra,
                                                &mut ctemp,
                                            )?;
                                            vput_(
                                                a,
                                                (((jch - (iskew * icol)) + ioffg) - 1
                                                    + (icol - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        il = imin(((n + 1) - jch), (k + 2));
                                        extra = czero;
                                        {
                                            let w2_n = (a.len() as i32
                                                - ((((1 - iskew) * jch) + ioffg) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)))
                                                .max(1);
                                            let mut w2_ = vwin(
                                                a,
                                                ((((1 - iskew) * jch) + ioffg) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                            );
                                            let w2_o = w2_.clone();
                                            clarot(
                                                false,
                                                true,
                                                ((n - jch) > k),
                                                il,
                                                ct,
                                                st,
                                                &mut w2_,
                                                ilda,
                                                &mut ctemp,
                                                &mut extra,
                                            )?;
                                            vput_(
                                                a,
                                                ((((1 - iskew) * jch) + ioffg) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        icol = jch;

                                        jch += st_;
                                    }
                                }

                                jc += st_;
                            }
                        }

                        k += st_;
                    }
                }
                if ((ipack != ipackg) && (ipack != 4)) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (n, 1, -(1));
                        jc = lo_;
                        while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                            irow = (ioffst - (iskew * jc));
                            if csym {
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) =
                                        (jc, imax(1, (jc - uub)), -(1));
                                    jr = lo_;
                                    while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                                        a[((jr + irow), jc)] =
                                            a[(((jc - (iskew * jr)) + ioffg), jr)];

                                        jr += st_;
                                    }
                                }
                            } else {
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) =
                                        (jc, imax(1, (jc - uub)), -(1));
                                    jr = lo_;
                                    while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                                        a[((jr + irow), jc)] =
                                            (a[(((jc - (iskew * jr)) + ioffg), jr)]).conjugate();

                                        jr += st_;
                                    }
                                }
                            }

                            jc += st_;
                        }
                    }
                    if (ipack == 6) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, uub, 1);
                            jc = lo_;
                            while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ((uub + 1) - jc), 1);
                                    jr = lo_;
                                    while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                                        a[(jr, jc)] = czero;

                                        jr += st_;
                                    }
                                }

                                jc += st_;
                            }
                        }
                    }
                    if (ipackg == 5) {
                        ipackg = ipack;
                    } else {
                        ipackg = 0;
                    }
                }
            }
            if !(csym) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    jc = lo_;
                    while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                        irow = (ioffst + ((1 - iskew) * jc));
                        a[(irow, jc)] = T::new((a[(irow, jc)]).real_part(), zero);

                        jc += st_;
                    }
                }
            }
        }
    } else {
        if (isym == 1) {
            {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, w2_n);
                let w2_o = w2_.clone();
                clagge(mr, nc, llb, uub, d, a, lda, iseed, &mut w2_)?;
                iinfo = 0;
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        } else {
            if csym {
                {
                    let w2_n = (work.len() as i32 - 0).max(1);
                    let mut w2_ = vwin(work, 0, w2_n);
                    let w2_o = w2_.clone();
                    clagsy(m, llb, d, a, lda, iseed, &mut w2_)?;
                    iinfo = 0;
                    vput_(work, 0, w2_n, &w2_, &w2_o);
                }
            } else {
                {
                    let w2_n = (work.len() as i32 - 0).max(1);
                    let mut w2_ = vwin(work, 0, w2_n);
                    let w2_o = w2_.clone();
                    claghe(m, llb, d, a, lda, iseed, &mut w2_)?;
                    iinfo = 0;
                    vput_(work, 0, w2_n, &w2_, &w2_o);
                }
            }
        }
        if (iinfo != 0) {
            info = 3;
            {
                return Ok(info);
            }
        }
    }
    if (ipack != ipackg) {
        if (ipack == 1) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((j + 1), m, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            a[(i, j)] = czero;

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 2) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, m, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (j - 1), 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            a[(i, j)] = czero;

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 3) {
            icol = 1;
            irow = 0;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            irow = (irow + 1);
                            if (irow > lda) {
                                irow = 1;
                                icol = (icol + 1);
                            }
                            a[(irow, icol)] = a[(i, j)];

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 4) {
            icol = 1;
            irow = 0;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (j, m, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            irow = (irow + 1);
                            if (irow > lda) {
                                irow = 1;
                                icol = (icol + 1);
                            }
                            a[(irow, icol)] = a[(i, j)];

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack >= 5) {
            if (ipack == 5) {
                uub = 0;
            }
            if (ipack == 6) {
                llb = 0;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, uub, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (imin((j + llb), m), 1, -(1));
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            a[((((i - j) + uub) + 1), j)] = a[(i, j)];

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((uub + 2), n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((j - uub), imin((j + llb), m), 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            a[((((i - j) + uub) + 1), j)] = a[(i, j)];

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        }
        if ((ipack == 3) || (ipack == 4)) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (icol, m, 1);
                jc = lo_;
                while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((irow + 1), lda, 1);
                        jr = lo_;
                        while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                            a[(jr, jc)] = czero;

                            jr += st_;
                        }
                    }
                    irow = 0;

                    jc += st_;
                }
            }
        } else if (ipack >= 5) {
            ir1 = ((uub + llb) + 2);
            ir2 = ((uub + m) + 2);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                jc = lo_;
                while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, ((uub + 1) - jc), 1);
                        jr = lo_;
                        while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                            a[(jr, jc)] = czero;

                            jr += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) =
                            (imax(1, imin(ir1, (ir2 - jc))), lda, 1);
                        jr = lo_;
                        while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                            a[(jr, jc)] = czero;

                            jr += st_;
                        }
                    }

                    jc += st_;
                }
            }
        }
    }
    {
        return Ok(info);
    }

    Ok(info)
}

/// Complex Double Precision implementation of `zlatmt`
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
pub fn zlatmt(
    m: i32,
    n: i32,
    dist: char,
    mut iseed: &mut Fa<i32>,
    sym: char,
    mut d: &mut Fa<f64>,
    mode: i32,
    cond: f64,
    dmax: f64,
    rank: i32,
    kl: i32,
    ku: i32,
    pack: char,
    mut a: &mut Fa<Complex<f64>>,
    lda: i32,
    mut work: &mut Fa<Complex<f64>>,
) -> Result<i32> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut c: Complex<f64> = czero;
    let mut ct: Complex<f64> = czero;
    let mut dummy: Complex<f64> = czero;
    let mut extra: Complex<f64> = czero;
    let mut s: Complex<f64> = czero;
    let mut st: Complex<f64> = czero;
    let mut ztemp: Complex<f64> = czero;
    let mut alpha: f64 = zero;
    let mut angle: f64 = zero;
    let mut realc: f64 = zero;
    let mut temp: f64 = zero;
    let mut i: i32 = 0;
    let mut ic: i32 = 0;
    let mut icol: i32 = 0;
    let mut idist: i32 = 0;
    let mut iendch: i32 = 0;
    let mut iinfo: i32 = 0;
    let mut il: i32 = 0;
    let mut ilda: i32 = 0;
    let mut ioffg: i32 = 0;
    let mut ioffst: i32 = 0;
    let mut ipack: i32 = 0;
    let mut ipackg: i32 = 0;
    let mut ir: i32 = 0;
    let mut ir1: i32 = 0;
    let mut ir2: i32 = 0;
    let mut irow: i32 = 0;
    let mut irsign: i32 = 0;
    let mut iskew: i32 = 0;
    let mut isym: i32 = 0;
    let mut isympk: i32 = 0;
    let mut j: i32 = 0;
    let mut jc: i32 = 0;
    let mut jch: i32 = 0;
    let mut jkl: i32 = 0;
    let mut jku: i32 = 0;
    let mut jr: i32 = 0;
    let mut k: i32 = 0;
    let mut llb: i32 = 0;
    let mut minlda: i32 = 0;
    let mut mnmin: i32 = 0;
    let mut mr: i32 = 0;
    let mut nc: i32 = 0;
    let mut uub: i32 = 0;
    let mut csym: bool = false;
    let mut givens: bool = false;
    let mut ilextr: bool = false;
    let mut iltemp: bool = false;
    let mut topdwn: bool = false;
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
    if lsame(sym, 'N') {
        isym = 1;
        irsign = 0;
        csym = false;
    } else if lsame(sym, 'P') {
        isym = 2;
        irsign = 0;
        csym = false;
    } else if lsame(sym, 'S') {
        isym = 2;
        irsign = 0;
        csym = true;
    } else if lsame(sym, 'H') {
        isym = 2;
        irsign = 1;
        csym = false;
    } else {
        isym = -(1);
    }
    isympk = 0;
    if lsame(pack, 'N') {
        ipack = 0;
    } else if lsame(pack, 'U') {
        ipack = 1;
        isympk = 1;
    } else if lsame(pack, 'L') {
        ipack = 2;
        isympk = 1;
    } else if lsame(pack, 'C') {
        ipack = 3;
        isympk = 2;
    } else if lsame(pack, 'R') {
        ipack = 4;
        isympk = 3;
    } else if lsame(pack, 'B') {
        ipack = 5;
        isympk = 3;
    } else if lsame(pack, 'Q') {
        ipack = 6;
        isympk = 2;
    } else if lsame(pack, 'Z') {
        ipack = 7;
    } else {
        ipack = -(1);
    }
    mnmin = imin(m, n);
    llb = imin(kl, (m - 1));
    uub = imin(ku, (n - 1));
    mr = imin(m, (n + llb));
    nc = imin(n, (m + uub));
    if ((ipack == 5) || (ipack == 6)) {
        minlda = (uub + 1);
    } else if (ipack == 7) {
        minlda = ((llb + uub) + 1);
    } else {
        minlda = m;
    }
    givens = false;
    if (isym == 1) {
        if (fr((llb + uub)) < (lit(0.3) * fr(imax(1, (mr + nc))))) {
            givens = true;
        }
    } else {
        if ((2 * llb) < m) {
            givens = true;
        }
    }
    if ((lda < m) && (lda >= minlda)) {
        givens = true;
    }
    if (m < 0) {
        info = -(1);
    } else if ((m != n) && (isym != 1)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (idist == -(1)) {
        info = -(3);
    } else if (isym == -(1)) {
        info = -(5);
    } else if (i32::abs(mode) > 6) {
        info = -(7);
    } else if (((mode != 0) && (i32::abs(mode) != 6)) && (cond < one)) {
        info = -(8);
    } else if (kl < 0) {
        info = -(10);
    } else if ((ku < 0) || ((isym != 1) && (kl != ku))) {
        info = -(11);
    } else if (((((ipack == -(1)) || ((isympk == 1) && (isym == 1)))
        || (((isympk == 2) && (isym == 1)) && (kl > 0)))
        || (((isympk == 3) && (isym == 1)) && (ku > 0)))
        || ((isympk != 0) && (m != n)))
    {
        info = -(12);
    } else if (lda < imax(1, minlda)) {
        info = -(14);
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
        dlatm7(mode, cond, irsign, idist, iseed, d, mnmin, rank)?;
        iinfo = 0;
    }
    if (iinfo != 0) {
        info = 1;
        {
            return Ok(info);
        }
    }
    if ((d[1_i32]).abs() <= (d[rank]).abs()) {
        topdwn = true;
    } else {
        topdwn = false;
    }
    if ((mode != 0) && (i32::abs(mode) != 6)) {
        temp = (d[1_i32]).abs();
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, rank, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                temp = fmax(temp, (d[i]).abs());

                i += st_;
            }
        }
        if (temp > zero) {
            alpha = (dmax / temp);
        } else {
            info = 2;
            {
                return Ok(info);
            }
        }
        {
            dscal(rank, alpha, d, 1);
        }
    }
    {
        zlaset(None, lda, n, czero, czero, a, lda);
    }
    if (ipack > 4) {
        ilda = (lda - 1);
        iskew = 1;
        if (ipack > 5) {
            ioffst = (uub + 1);
        } else {
            ioffst = 1;
        }
    } else {
        ilda = lda;
        iskew = 0;
        ioffst = 0;
    }
    ipackg = 0;
    if ((llb == 0) && (uub == 0)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, mnmin, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                a[((((1 - iskew) * j) + ioffst), j)] = T::new(d[j], zero);

                j += st_;
            }
        }
        if ((ipack <= 2) || (ipack >= 5)) {
            ipackg = ipack;
        }
    } else if givens {
        if (isym == 1) {
            if (ipack > 4) {
                ipackg = ipack;
            } else {
                ipackg = 0;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, mnmin, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    a[((((1 - iskew) * j) + ioffst), j)] = T::new(d[j], zero);

                    j += st_;
                }
            }
            if topdwn {
                jkl = 0;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, uub, 1);
                    jku = lo_;
                    while (st_ > 0 && jku <= hi_) || (st_ < 0 && jku >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) =
                                (1, ((imin((m + jku), n) + jkl) - 1), 1);
                            jr = lo_;
                            while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                                extra = czero;
                                angle = (lit(6.283185307179586) * {
                                    let r_ = dlarnd(1, iseed);
                                    r_
                                });
                                c = (T::from_real((angle).cos()) * {
                                    let r_ = zlarnd(5, iseed);
                                    r_
                                });
                                s = (T::from_real((angle).sin()) * {
                                    let r_ = zlarnd(5, iseed);
                                    r_
                                });
                                icol = imax(1, (jr - jkl));
                                if (jr < m) {
                                    il = ((imin(n, (jr + jku)) + 1) - icol);
                                    {
                                        let w2_n = (a.len() as i32
                                            - (((jr - (iskew * icol)) + ioffst) - 1
                                                + (icol - 1) * (a.get_shape()[0] as i32)))
                                            .max(1);
                                        let mut w2_ = vwin(
                                            a,
                                            (((jr - (iskew * icol)) + ioffst) - 1
                                                + (icol - 1) * (a.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        zlarot(
                                            true,
                                            (jr > jkl),
                                            false,
                                            il,
                                            c,
                                            s,
                                            &mut w2_,
                                            ilda,
                                            &mut extra,
                                            &mut dummy,
                                        )?;
                                        vput_(
                                            a,
                                            (((jr - (iskew * icol)) + ioffst) - 1
                                                + (icol - 1) * (a.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                    }
                                }
                                ir = jr;
                                ic = icol;
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) =
                                        ((jr - jkl), 1, (-(jkl) - jku));
                                    jch = lo_;
                                    while (st_ > 0 && jch <= hi_) || (st_ < 0 && jch >= hi_) {
                                        if (ir < m) {
                                            {
                                                zlartg(
                                                    a[(
                                                        (((ir + 1) - (iskew * (ic + 1))) + ioffst),
                                                        (ic + 1),
                                                    )],
                                                    extra,
                                                    &mut realc,
                                                    &mut s,
                                                    &mut dummy,
                                                );
                                            }
                                            dummy = T::from_real({
                                                let r_ = dlarnd(5, iseed);
                                                r_
                                            });
                                            c = (T::from_real(realc) * dummy).conjugate();
                                            s = (neg((s * dummy))).conjugate();
                                        }
                                        irow = imax(1, (jch - jku));
                                        il = ((ir + 2) - irow);
                                        ztemp = czero;
                                        iltemp = (jch > jku);
                                        {
                                            let w2_n = (a.len() as i32
                                                - (((irow - (iskew * ic)) + ioffst) - 1
                                                    + (ic - 1) * (a.get_shape()[0] as i32)))
                                                .max(1);
                                            let mut w2_ = vwin(
                                                a,
                                                (((irow - (iskew * ic)) + ioffst) - 1
                                                    + (ic - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                            );
                                            let w2_o = w2_.clone();
                                            zlarot(
                                                false, iltemp, true, il, c, s, &mut w2_, ilda,
                                                &mut ztemp, &mut extra,
                                            )?;
                                            vput_(
                                                a,
                                                (((irow - (iskew * ic)) + ioffst) - 1
                                                    + (ic - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        if iltemp {
                                            {
                                                zlartg(
                                                    a[(
                                                        (((irow + 1) - (iskew * (ic + 1)))
                                                            + ioffst),
                                                        (ic + 1),
                                                    )],
                                                    ztemp,
                                                    &mut realc,
                                                    &mut s,
                                                    &mut dummy,
                                                );
                                            }
                                            dummy = {
                                                let r_ = zlarnd(5, iseed);
                                                r_
                                            };
                                            c = (T::from_real(realc) * dummy).conjugate();
                                            s = (neg((s * dummy))).conjugate();
                                            icol = imax(1, ((jch - jku) - jkl));
                                            il = ((ic + 2) - icol);
                                            extra = czero;
                                            {
                                                let w2_n = (a.len() as i32
                                                    - (((irow - (iskew * icol)) + ioffst) - 1
                                                        + (icol - 1) * (a.get_shape()[0] as i32)))
                                                    .max(1);
                                                let mut w2_ = vwin(
                                                    a,
                                                    (((irow - (iskew * icol)) + ioffst) - 1
                                                        + (icol - 1) * (a.get_shape()[0] as i32)),
                                                    w2_n,
                                                );
                                                let w2_o = w2_.clone();
                                                zlarot(
                                                    true,
                                                    (jch > (jku + jkl)),
                                                    true,
                                                    il,
                                                    c,
                                                    s,
                                                    &mut w2_,
                                                    ilda,
                                                    &mut extra,
                                                    &mut ztemp,
                                                )?;
                                                vput_(
                                                    a,
                                                    (((irow - (iskew * icol)) + ioffst) - 1
                                                        + (icol - 1) * (a.get_shape()[0] as i32)),
                                                    w2_n,
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ic = icol;
                                            ir = irow;
                                        }

                                        jch += st_;
                                    }
                                }

                                jr += st_;
                            }
                        }

                        jku += st_;
                    }
                }
                jku = uub;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, llb, 1);
                    jkl = lo_;
                    while (st_ > 0 && jkl <= hi_) || (st_ < 0 && jkl >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) =
                                (1, ((imin((n + jkl), m) + jku) - 1), 1);
                            jc = lo_;
                            while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                                extra = czero;
                                angle = (lit(6.283185307179586) * {
                                    let r_ = dlarnd(1, iseed);
                                    r_
                                });
                                c = (T::from_real((angle).cos()) * {
                                    let r_ = zlarnd(5, iseed);
                                    r_
                                });
                                s = (T::from_real((angle).sin()) * {
                                    let r_ = zlarnd(5, iseed);
                                    r_
                                });
                                irow = imax(1, (jc - jku));
                                if (jc < n) {
                                    il = ((imin(m, (jc + jkl)) + 1) - irow);
                                    {
                                        let w2_n = (a.len() as i32
                                            - (((irow - (iskew * jc)) + ioffst) - 1
                                                + (jc - 1) * (a.get_shape()[0] as i32)))
                                            .max(1);
                                        let mut w2_ = vwin(
                                            a,
                                            (((irow - (iskew * jc)) + ioffst) - 1
                                                + (jc - 1) * (a.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        zlarot(
                                            false,
                                            (jc > jku),
                                            false,
                                            il,
                                            c,
                                            s,
                                            &mut w2_,
                                            ilda,
                                            &mut extra,
                                            &mut dummy,
                                        )?;
                                        vput_(
                                            a,
                                            (((irow - (iskew * jc)) + ioffst) - 1
                                                + (jc - 1) * (a.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                    }
                                }
                                ic = jc;
                                ir = irow;
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) =
                                        ((jc - jku), 1, (-(jkl) - jku));
                                    jch = lo_;
                                    while (st_ > 0 && jch <= hi_) || (st_ < 0 && jch >= hi_) {
                                        if (ic < n) {
                                            {
                                                zlartg(
                                                    a[(
                                                        (((ir + 1) - (iskew * (ic + 1))) + ioffst),
                                                        (ic + 1),
                                                    )],
                                                    extra,
                                                    &mut realc,
                                                    &mut s,
                                                    &mut dummy,
                                                );
                                            }
                                            dummy = {
                                                let r_ = zlarnd(5, iseed);
                                                r_
                                            };
                                            c = (T::from_real(realc) * dummy).conjugate();
                                            s = (neg((s * dummy))).conjugate();
                                        }
                                        icol = imax(1, (jch - jkl));
                                        il = ((ic + 2) - icol);
                                        ztemp = czero;
                                        iltemp = (jch > jkl);
                                        {
                                            let w2_n = (a.len() as i32
                                                - (((ir - (iskew * icol)) + ioffst) - 1
                                                    + (icol - 1) * (a.get_shape()[0] as i32)))
                                                .max(1);
                                            let mut w2_ = vwin(
                                                a,
                                                (((ir - (iskew * icol)) + ioffst) - 1
                                                    + (icol - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                            );
                                            let w2_o = w2_.clone();
                                            zlarot(
                                                true, iltemp, true, il, c, s, &mut w2_, ilda,
                                                &mut ztemp, &mut extra,
                                            )?;
                                            vput_(
                                                a,
                                                (((ir - (iskew * icol)) + ioffst) - 1
                                                    + (icol - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        if iltemp {
                                            {
                                                zlartg(
                                                    a[(
                                                        (((ir + 1) - (iskew * (icol + 1)))
                                                            + ioffst),
                                                        (icol + 1),
                                                    )],
                                                    ztemp,
                                                    &mut realc,
                                                    &mut s,
                                                    &mut dummy,
                                                );
                                            }
                                            dummy = {
                                                let r_ = zlarnd(5, iseed);
                                                r_
                                            };
                                            c = (T::from_real(realc) * dummy).conjugate();
                                            s = (neg((s * dummy))).conjugate();
                                            irow = imax(1, ((jch - jkl) - jku));
                                            il = ((ir + 2) - irow);
                                            extra = czero;
                                            {
                                                let w2_n = (a.len() as i32
                                                    - (((irow - (iskew * icol)) + ioffst) - 1
                                                        + (icol - 1) * (a.get_shape()[0] as i32)))
                                                    .max(1);
                                                let mut w2_ = vwin(
                                                    a,
                                                    (((irow - (iskew * icol)) + ioffst) - 1
                                                        + (icol - 1) * (a.get_shape()[0] as i32)),
                                                    w2_n,
                                                );
                                                let w2_o = w2_.clone();
                                                zlarot(
                                                    false,
                                                    (jch > (jkl + jku)),
                                                    true,
                                                    il,
                                                    c,
                                                    s,
                                                    &mut w2_,
                                                    ilda,
                                                    &mut extra,
                                                    &mut ztemp,
                                                )?;
                                                vput_(
                                                    a,
                                                    (((irow - (iskew * icol)) + ioffst) - 1
                                                        + (icol - 1) * (a.get_shape()[0] as i32)),
                                                    w2_n,
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ic = icol;
                                            ir = irow;
                                        }

                                        jch += st_;
                                    }
                                }

                                jc += st_;
                            }
                        }

                        jkl += st_;
                    }
                }
            } else {
                jkl = 0;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, uub, 1);
                    jku = lo_;
                    while (st_ > 0 && jku <= hi_) || (st_ < 0 && jku >= hi_) {
                        iendch = (imin(m, (n + jkl)) - 1);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) =
                                ((imin((m + jku), n) - 1), (1 - jkl), -(1));
                            jc = lo_;
                            while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                                extra = czero;
                                angle = (lit(6.283185307179586) * {
                                    let r_ = dlarnd(1, iseed);
                                    r_
                                });
                                c = (T::from_real((angle).cos()) * {
                                    let r_ = zlarnd(5, iseed);
                                    r_
                                });
                                s = (T::from_real((angle).sin()) * {
                                    let r_ = zlarnd(5, iseed);
                                    r_
                                });
                                irow = imax(1, ((jc - jku) + 1));
                                if (jc > 0) {
                                    il = ((imin(m, ((jc + jkl) + 1)) + 1) - irow);
                                    {
                                        let w2_n = (a.len() as i32
                                            - (((irow - (iskew * jc)) + ioffst) - 1
                                                + (jc - 1) * (a.get_shape()[0] as i32)))
                                            .max(1);
                                        let mut w2_ = vwin(
                                            a,
                                            (((irow - (iskew * jc)) + ioffst) - 1
                                                + (jc - 1) * (a.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        zlarot(
                                            false,
                                            false,
                                            ((jc + jkl) < m),
                                            il,
                                            c,
                                            s,
                                            &mut w2_,
                                            ilda,
                                            &mut dummy,
                                            &mut extra,
                                        )?;
                                        vput_(
                                            a,
                                            (((irow - (iskew * jc)) + ioffst) - 1
                                                + (jc - 1) * (a.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                    }
                                }
                                ic = jc;
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) =
                                        ((jc + jkl), iendch, (jkl + jku));
                                    jch = lo_;
                                    while (st_ > 0 && jch <= hi_) || (st_ < 0 && jch >= hi_) {
                                        ilextr = (ic > 0);
                                        if ilextr {
                                            {
                                                zlartg(
                                                    a[(((jch - (iskew * ic)) + ioffst), ic)],
                                                    extra,
                                                    &mut realc,
                                                    &mut s,
                                                    &mut dummy,
                                                );
                                            }
                                            dummy = {
                                                let r_ = zlarnd(5, iseed);
                                                r_
                                            };
                                            c = (T::from_real(realc) * dummy);
                                            s = (s * dummy);
                                        }
                                        ic = imax(1, ic);
                                        icol = imin((n - 1), (jch + jku));
                                        iltemp = ((jch + jku) < n);
                                        ztemp = czero;
                                        {
                                            let w2_n = (a.len() as i32
                                                - (((jch - (iskew * ic)) + ioffst) - 1
                                                    + (ic - 1) * (a.get_shape()[0] as i32)))
                                                .max(1);
                                            let mut w2_ = vwin(
                                                a,
                                                (((jch - (iskew * ic)) + ioffst) - 1
                                                    + (ic - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                            );
                                            let w2_o = w2_.clone();
                                            zlarot(
                                                true,
                                                ilextr,
                                                iltemp,
                                                ((icol + 2) - ic),
                                                c,
                                                s,
                                                &mut w2_,
                                                ilda,
                                                &mut extra,
                                                &mut ztemp,
                                            )?;
                                            vput_(
                                                a,
                                                (((jch - (iskew * ic)) + ioffst) - 1
                                                    + (ic - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        if iltemp {
                                            {
                                                zlartg(
                                                    a[(((jch - (iskew * icol)) + ioffst), icol)],
                                                    ztemp,
                                                    &mut realc,
                                                    &mut s,
                                                    &mut dummy,
                                                );
                                            }
                                            dummy = {
                                                let r_ = zlarnd(5, iseed);
                                                r_
                                            };
                                            c = (T::from_real(realc) * dummy);
                                            s = (s * dummy);
                                            il = ((imin(iendch, ((jch + jkl) + jku)) + 2) - jch);
                                            extra = czero;
                                            {
                                                let w2_n = (a.len() as i32
                                                    - (((jch - (iskew * icol)) + ioffst) - 1
                                                        + (icol - 1) * (a.get_shape()[0] as i32)))
                                                    .max(1);
                                                let mut w2_ = vwin(
                                                    a,
                                                    (((jch - (iskew * icol)) + ioffst) - 1
                                                        + (icol - 1) * (a.get_shape()[0] as i32)),
                                                    w2_n,
                                                );
                                                let w2_o = w2_.clone();
                                                zlarot(
                                                    false,
                                                    true,
                                                    (((jch + jkl) + jku) <= iendch),
                                                    il,
                                                    c,
                                                    s,
                                                    &mut w2_,
                                                    ilda,
                                                    &mut ztemp,
                                                    &mut extra,
                                                )?;
                                                vput_(
                                                    a,
                                                    (((jch - (iskew * icol)) + ioffst) - 1
                                                        + (icol - 1) * (a.get_shape()[0] as i32)),
                                                    w2_n,
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ic = icol;
                                        }

                                        jch += st_;
                                    }
                                }

                                jc += st_;
                            }
                        }

                        jku += st_;
                    }
                }
                jku = uub;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, llb, 1);
                    jkl = lo_;
                    while (st_ > 0 && jkl <= hi_) || (st_ < 0 && jkl >= hi_) {
                        iendch = (imin(n, (m + jku)) - 1);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) =
                                ((imin((n + jkl), m) - 1), (1 - jku), -(1));
                            jr = lo_;
                            while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                                extra = czero;
                                angle = (lit(6.283185307179586) * {
                                    let r_ = dlarnd(1, iseed);
                                    r_
                                });
                                c = (T::from_real((angle).cos()) * {
                                    let r_ = zlarnd(5, iseed);
                                    r_
                                });
                                s = (T::from_real((angle).sin()) * {
                                    let r_ = zlarnd(5, iseed);
                                    r_
                                });
                                icol = imax(1, ((jr - jkl) + 1));
                                if (jr > 0) {
                                    il = ((imin(n, ((jr + jku) + 1)) + 1) - icol);
                                    {
                                        let w2_n = (a.len() as i32
                                            - (((jr - (iskew * icol)) + ioffst) - 1
                                                + (icol - 1) * (a.get_shape()[0] as i32)))
                                            .max(1);
                                        let mut w2_ = vwin(
                                            a,
                                            (((jr - (iskew * icol)) + ioffst) - 1
                                                + (icol - 1) * (a.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        zlarot(
                                            true,
                                            false,
                                            ((jr + jku) < n),
                                            il,
                                            c,
                                            s,
                                            &mut w2_,
                                            ilda,
                                            &mut dummy,
                                            &mut extra,
                                        )?;
                                        vput_(
                                            a,
                                            (((jr - (iskew * icol)) + ioffst) - 1
                                                + (icol - 1) * (a.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                    }
                                }
                                ir = jr;
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) =
                                        ((jr + jku), iendch, (jkl + jku));
                                    jch = lo_;
                                    while (st_ > 0 && jch <= hi_) || (st_ < 0 && jch >= hi_) {
                                        ilextr = (ir > 0);
                                        if ilextr {
                                            {
                                                zlartg(
                                                    a[(((ir - (iskew * jch)) + ioffst), jch)],
                                                    extra,
                                                    &mut realc,
                                                    &mut s,
                                                    &mut dummy,
                                                );
                                            }
                                            dummy = {
                                                let r_ = zlarnd(5, iseed);
                                                r_
                                            };
                                            c = (T::from_real(realc) * dummy);
                                            s = (s * dummy);
                                        }
                                        ir = imax(1, ir);
                                        irow = imin((m - 1), (jch + jkl));
                                        iltemp = ((jch + jkl) < m);
                                        ztemp = czero;
                                        {
                                            let w2_n = (a.len() as i32
                                                - (((ir - (iskew * jch)) + ioffst) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)))
                                                .max(1);
                                            let mut w2_ = vwin(
                                                a,
                                                (((ir - (iskew * jch)) + ioffst) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                            );
                                            let w2_o = w2_.clone();
                                            zlarot(
                                                false,
                                                ilextr,
                                                iltemp,
                                                ((irow + 2) - ir),
                                                c,
                                                s,
                                                &mut w2_,
                                                ilda,
                                                &mut extra,
                                                &mut ztemp,
                                            )?;
                                            vput_(
                                                a,
                                                (((ir - (iskew * jch)) + ioffst) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        if iltemp {
                                            {
                                                zlartg(
                                                    a[(((irow - (iskew * jch)) + ioffst), jch)],
                                                    ztemp,
                                                    &mut realc,
                                                    &mut s,
                                                    &mut dummy,
                                                );
                                            }
                                            dummy = {
                                                let r_ = zlarnd(5, iseed);
                                                r_
                                            };
                                            c = (T::from_real(realc) * dummy);
                                            s = (s * dummy);
                                            il = ((imin(iendch, ((jch + jkl) + jku)) + 2) - jch);
                                            extra = czero;
                                            {
                                                let w2_n = (a.len() as i32
                                                    - (((irow - (iskew * jch)) + ioffst) - 1
                                                        + (jch - 1) * (a.get_shape()[0] as i32)))
                                                    .max(1);
                                                let mut w2_ = vwin(
                                                    a,
                                                    (((irow - (iskew * jch)) + ioffst) - 1
                                                        + (jch - 1) * (a.get_shape()[0] as i32)),
                                                    w2_n,
                                                );
                                                let w2_o = w2_.clone();
                                                zlarot(
                                                    true,
                                                    true,
                                                    (((jch + jkl) + jku) <= iendch),
                                                    il,
                                                    c,
                                                    s,
                                                    &mut w2_,
                                                    ilda,
                                                    &mut ztemp,
                                                    &mut extra,
                                                )?;
                                                vput_(
                                                    a,
                                                    (((irow - (iskew * jch)) + ioffst) - 1
                                                        + (jch - 1) * (a.get_shape()[0] as i32)),
                                                    w2_n,
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ir = irow;
                                        }

                                        jch += st_;
                                    }
                                }

                                jr += st_;
                            }
                        }

                        jkl += st_;
                    }
                }
            }
        } else {
            ipackg = ipack;
            ioffg = ioffst;
            if topdwn {
                if (ipack >= 5) {
                    ipackg = 6;
                    ioffg = (uub + 1);
                } else {
                    ipackg = 1;
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, mnmin, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        a[((((1 - iskew) * j) + ioffg), j)] = T::new(d[j], zero);

                        j += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, uub, 1);
                    k = lo_;
                    while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
                            jc = lo_;
                            while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                                irow = imax(1, (jc - k));
                                il = imin((jc + 1), (k + 2));
                                extra = czero;
                                ztemp = a[(((jc - (iskew * (jc + 1))) + ioffg), (jc + 1))];
                                angle = (lit(6.283185307179586) * {
                                    let r_ = dlarnd(1, iseed);
                                    r_
                                });
                                c = (T::from_real((angle).cos()) * {
                                    let r_ = zlarnd(5, iseed);
                                    r_
                                });
                                s = (T::from_real((angle).sin()) * {
                                    let r_ = zlarnd(5, iseed);
                                    r_
                                });
                                if csym {
                                    ct = c;
                                    st = s;
                                } else {
                                    ztemp = (ztemp).conjugate();
                                    ct = (c).conjugate();
                                    st = (s).conjugate();
                                }
                                {
                                    let w2_n = (a.len() as i32
                                        - (((irow - (iskew * jc)) + ioffg) - 1
                                            + (jc - 1) * (a.get_shape()[0] as i32)))
                                        .max(1);
                                    let mut w2_ = vwin(
                                        a,
                                        (((irow - (iskew * jc)) + ioffg) - 1
                                            + (jc - 1) * (a.get_shape()[0] as i32)),
                                        w2_n,
                                    );
                                    let w2_o = w2_.clone();
                                    zlarot(
                                        false,
                                        (jc > k),
                                        true,
                                        il,
                                        c,
                                        s,
                                        &mut w2_,
                                        ilda,
                                        &mut extra,
                                        &mut ztemp,
                                    )?;
                                    vput_(
                                        a,
                                        (((irow - (iskew * jc)) + ioffg) - 1
                                            + (jc - 1) * (a.get_shape()[0] as i32)),
                                        w2_n,
                                        &w2_,
                                        &w2_o,
                                    );
                                }
                                {
                                    let w2_n = (a.len() as i32
                                        - ((((1 - iskew) * jc) + ioffg) - 1
                                            + (jc - 1) * (a.get_shape()[0] as i32)))
                                        .max(1);
                                    let mut w2_ = vwin(
                                        a,
                                        ((((1 - iskew) * jc) + ioffg) - 1
                                            + (jc - 1) * (a.get_shape()[0] as i32)),
                                        w2_n,
                                    );
                                    let w2_o = w2_.clone();
                                    zlarot(
                                        true,
                                        true,
                                        false,
                                        (imin(k, (n - jc)) + 1),
                                        ct,
                                        st,
                                        &mut w2_,
                                        ilda,
                                        &mut ztemp,
                                        &mut dummy,
                                    )?;
                                    vput_(
                                        a,
                                        ((((1 - iskew) * jc) + ioffg) - 1
                                            + (jc - 1) * (a.get_shape()[0] as i32)),
                                        w2_n,
                                        &w2_,
                                        &w2_o,
                                    );
                                }
                                icol = jc;
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = ((jc - k), 1, -(k));
                                    jch = lo_;
                                    while (st_ > 0 && jch <= hi_) || (st_ < 0 && jch >= hi_) {
                                        {
                                            zlartg(
                                                a[(
                                                    (((jch + 1) - (iskew * (icol + 1))) + ioffg),
                                                    (icol + 1),
                                                )],
                                                extra,
                                                &mut realc,
                                                &mut s,
                                                &mut dummy,
                                            );
                                        }
                                        dummy = {
                                            let r_ = zlarnd(5, iseed);
                                            r_
                                        };
                                        c = (T::from_real(realc) * dummy).conjugate();
                                        s = (neg((s * dummy))).conjugate();
                                        ztemp =
                                            a[(((jch - (iskew * (jch + 1))) + ioffg), (jch + 1))];
                                        if csym {
                                            ct = c;
                                            st = s;
                                        } else {
                                            ztemp = (ztemp).conjugate();
                                            ct = (c).conjugate();
                                            st = (s).conjugate();
                                        }
                                        {
                                            let w2_n = (a.len() as i32
                                                - ((((1 - iskew) * jch) + ioffg) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)))
                                                .max(1);
                                            let mut w2_ = vwin(
                                                a,
                                                ((((1 - iskew) * jch) + ioffg) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                            );
                                            let w2_o = w2_.clone();
                                            zlarot(
                                                true,
                                                true,
                                                true,
                                                (k + 2),
                                                c,
                                                s,
                                                &mut w2_,
                                                ilda,
                                                &mut ztemp,
                                                &mut extra,
                                            )?;
                                            vput_(
                                                a,
                                                ((((1 - iskew) * jch) + ioffg) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        irow = imax(1, (jch - k));
                                        il = imin((jch + 1), (k + 2));
                                        extra = czero;
                                        {
                                            let w2_n = (a.len() as i32
                                                - (((irow - (iskew * jch)) + ioffg) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)))
                                                .max(1);
                                            let mut w2_ = vwin(
                                                a,
                                                (((irow - (iskew * jch)) + ioffg) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                            );
                                            let w2_o = w2_.clone();
                                            zlarot(
                                                false,
                                                (jch > k),
                                                true,
                                                il,
                                                ct,
                                                st,
                                                &mut w2_,
                                                ilda,
                                                &mut extra,
                                                &mut ztemp,
                                            )?;
                                            vput_(
                                                a,
                                                (((irow - (iskew * jch)) + ioffg) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        icol = jch;

                                        jch += st_;
                                    }
                                }

                                jc += st_;
                            }
                        }

                        k += st_;
                    }
                }
                if ((ipack != ipackg) && (ipack != 3)) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        jc = lo_;
                        while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                            irow = (ioffst - (iskew * jc));
                            if csym {
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) =
                                        (jc, imin(n, (jc + uub)), 1);
                                    jr = lo_;
                                    while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                                        a[((jr + irow), jc)] =
                                            a[(((jc - (iskew * jr)) + ioffg), jr)];

                                        jr += st_;
                                    }
                                }
                            } else {
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) =
                                        (jc, imin(n, (jc + uub)), 1);
                                    jr = lo_;
                                    while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                                        a[((jr + irow), jc)] =
                                            (a[(((jc - (iskew * jr)) + ioffg), jr)]).conjugate();

                                        jr += st_;
                                    }
                                }
                            }

                            jc += st_;
                        }
                    }
                    if (ipack == 5) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (((n - uub) + 1), n, 1);
                            jc = lo_;
                            while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) =
                                        (((n + 2) - jc), (uub + 1), 1);
                                    jr = lo_;
                                    while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                                        a[(jr, jc)] = czero;

                                        jr += st_;
                                    }
                                }

                                jc += st_;
                            }
                        }
                    }
                    if (ipackg == 6) {
                        ipackg = ipack;
                    } else {
                        ipackg = 0;
                    }
                }
            } else {
                if (ipack >= 5) {
                    ipackg = 5;
                    if (ipack == 6) {
                        ioffg = 1;
                    }
                } else {
                    ipackg = 2;
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, mnmin, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        a[((((1 - iskew) * j) + ioffg), j)] = T::new(d[j], zero);

                        j += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, uub, 1);
                    k = lo_;
                    while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((n - 1), 1, -(1));
                            jc = lo_;
                            while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                                il = imin(((n + 1) - jc), (k + 2));
                                extra = czero;
                                ztemp = a[(((1 + ((1 - iskew) * jc)) + ioffg), jc)];
                                angle = (lit(6.283185307179586) * {
                                    let r_ = dlarnd(1, iseed);
                                    r_
                                });
                                c = (T::from_real((angle).cos()) * {
                                    let r_ = zlarnd(5, iseed);
                                    r_
                                });
                                s = (T::from_real((angle).sin()) * {
                                    let r_ = zlarnd(5, iseed);
                                    r_
                                });
                                if csym {
                                    ct = c;
                                    st = s;
                                } else {
                                    ztemp = (ztemp).conjugate();
                                    ct = (c).conjugate();
                                    st = (s).conjugate();
                                }
                                {
                                    let w2_n = (a.len() as i32
                                        - ((((1 - iskew) * jc) + ioffg) - 1
                                            + (jc - 1) * (a.get_shape()[0] as i32)))
                                        .max(1);
                                    let mut w2_ = vwin(
                                        a,
                                        ((((1 - iskew) * jc) + ioffg) - 1
                                            + (jc - 1) * (a.get_shape()[0] as i32)),
                                        w2_n,
                                    );
                                    let w2_o = w2_.clone();
                                    zlarot(
                                        false,
                                        true,
                                        ((n - jc) > k),
                                        il,
                                        c,
                                        s,
                                        &mut w2_,
                                        ilda,
                                        &mut ztemp,
                                        &mut extra,
                                    )?;
                                    vput_(
                                        a,
                                        ((((1 - iskew) * jc) + ioffg) - 1
                                            + (jc - 1) * (a.get_shape()[0] as i32)),
                                        w2_n,
                                        &w2_,
                                        &w2_o,
                                    );
                                }
                                icol = imax(1, ((jc - k) + 1));
                                {
                                    let w2_n = (a.len() as i32
                                        - (((jc - (iskew * icol)) + ioffg) - 1
                                            + (icol - 1) * (a.get_shape()[0] as i32)))
                                        .max(1);
                                    let mut w2_ = vwin(
                                        a,
                                        (((jc - (iskew * icol)) + ioffg) - 1
                                            + (icol - 1) * (a.get_shape()[0] as i32)),
                                        w2_n,
                                    );
                                    let w2_o = w2_.clone();
                                    zlarot(
                                        true,
                                        false,
                                        true,
                                        ((jc + 2) - icol),
                                        ct,
                                        st,
                                        &mut w2_,
                                        ilda,
                                        &mut dummy,
                                        &mut ztemp,
                                    )?;
                                    vput_(
                                        a,
                                        (((jc - (iskew * icol)) + ioffg) - 1
                                            + (icol - 1) * (a.get_shape()[0] as i32)),
                                        w2_n,
                                        &w2_,
                                        &w2_o,
                                    );
                                }
                                icol = jc;
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = ((jc + k), (n - 1), k);
                                    jch = lo_;
                                    while (st_ > 0 && jch <= hi_) || (st_ < 0 && jch >= hi_) {
                                        {
                                            zlartg(
                                                a[(((jch - (iskew * icol)) + ioffg), icol)],
                                                extra,
                                                &mut realc,
                                                &mut s,
                                                &mut dummy,
                                            );
                                        }
                                        dummy = {
                                            let r_ = zlarnd(5, iseed);
                                            r_
                                        };
                                        c = (T::from_real(realc) * dummy);
                                        s = (s * dummy);
                                        ztemp = a[(((1 + ((1 - iskew) * jch)) + ioffg), jch)];
                                        if csym {
                                            ct = c;
                                            st = s;
                                        } else {
                                            ztemp = (ztemp).conjugate();
                                            ct = (c).conjugate();
                                            st = (s).conjugate();
                                        }
                                        {
                                            let w2_n = (a.len() as i32
                                                - (((jch - (iskew * icol)) + ioffg) - 1
                                                    + (icol - 1) * (a.get_shape()[0] as i32)))
                                                .max(1);
                                            let mut w2_ = vwin(
                                                a,
                                                (((jch - (iskew * icol)) + ioffg) - 1
                                                    + (icol - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                            );
                                            let w2_o = w2_.clone();
                                            zlarot(
                                                true,
                                                true,
                                                true,
                                                (k + 2),
                                                c,
                                                s,
                                                &mut w2_,
                                                ilda,
                                                &mut extra,
                                                &mut ztemp,
                                            )?;
                                            vput_(
                                                a,
                                                (((jch - (iskew * icol)) + ioffg) - 1
                                                    + (icol - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        il = imin(((n + 1) - jch), (k + 2));
                                        extra = czero;
                                        {
                                            let w2_n = (a.len() as i32
                                                - ((((1 - iskew) * jch) + ioffg) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)))
                                                .max(1);
                                            let mut w2_ = vwin(
                                                a,
                                                ((((1 - iskew) * jch) + ioffg) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                            );
                                            let w2_o = w2_.clone();
                                            zlarot(
                                                false,
                                                true,
                                                ((n - jch) > k),
                                                il,
                                                ct,
                                                st,
                                                &mut w2_,
                                                ilda,
                                                &mut ztemp,
                                                &mut extra,
                                            )?;
                                            vput_(
                                                a,
                                                ((((1 - iskew) * jch) + ioffg) - 1
                                                    + (jch - 1) * (a.get_shape()[0] as i32)),
                                                w2_n,
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        icol = jch;

                                        jch += st_;
                                    }
                                }

                                jc += st_;
                            }
                        }

                        k += st_;
                    }
                }
                if ((ipack != ipackg) && (ipack != 4)) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (n, 1, -(1));
                        jc = lo_;
                        while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                            irow = (ioffst - (iskew * jc));
                            if csym {
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) =
                                        (jc, imax(1, (jc - uub)), -(1));
                                    jr = lo_;
                                    while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                                        a[((jr + irow), jc)] =
                                            a[(((jc - (iskew * jr)) + ioffg), jr)];

                                        jr += st_;
                                    }
                                }
                            } else {
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) =
                                        (jc, imax(1, (jc - uub)), -(1));
                                    jr = lo_;
                                    while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                                        a[((jr + irow), jc)] =
                                            (a[(((jc - (iskew * jr)) + ioffg), jr)]).conjugate();

                                        jr += st_;
                                    }
                                }
                            }

                            jc += st_;
                        }
                    }
                    if (ipack == 6) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, uub, 1);
                            jc = lo_;
                            while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ((uub + 1) - jc), 1);
                                    jr = lo_;
                                    while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                                        a[(jr, jc)] = czero;

                                        jr += st_;
                                    }
                                }

                                jc += st_;
                            }
                        }
                    }
                    if (ipackg == 5) {
                        ipackg = ipack;
                    } else {
                        ipackg = 0;
                    }
                }
            }
            if !(csym) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    jc = lo_;
                    while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                        irow = (ioffst + ((1 - iskew) * jc));
                        a[(irow, jc)] = T::new((a[(irow, jc)]).real_part(), zero);

                        jc += st_;
                    }
                }
            }
        }
    } else {
        if (isym == 1) {
            {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, w2_n);
                let w2_o = w2_.clone();
                zlagge(mr, nc, llb, uub, d, a, lda, iseed, &mut w2_)?;
                iinfo = 0;
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        } else {
            if csym {
                {
                    let w2_n = (work.len() as i32 - 0).max(1);
                    let mut w2_ = vwin(work, 0, w2_n);
                    let w2_o = w2_.clone();
                    zlagsy(m, llb, d, a, lda, iseed, &mut w2_)?;
                    iinfo = 0;
                    vput_(work, 0, w2_n, &w2_, &w2_o);
                }
            } else {
                {
                    let w2_n = (work.len() as i32 - 0).max(1);
                    let mut w2_ = vwin(work, 0, w2_n);
                    let w2_o = w2_.clone();
                    zlaghe(m, llb, d, a, lda, iseed, &mut w2_)?;
                    iinfo = 0;
                    vput_(work, 0, w2_n, &w2_, &w2_o);
                }
            }
        }
        if (iinfo != 0) {
            info = 3;
            {
                return Ok(info);
            }
        }
    }
    if (ipack != ipackg) {
        if (ipack == 1) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((j + 1), m, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            a[(i, j)] = czero;

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 2) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, m, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (j - 1), 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            a[(i, j)] = czero;

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 3) {
            icol = 1;
            irow = 0;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, j, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            irow = (irow + 1);
                            if (irow > lda) {
                                irow = 1;
                                icol = (icol + 1);
                            }
                            a[(irow, icol)] = a[(i, j)];

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack == 4) {
            icol = 1;
            irow = 0;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (j, m, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            irow = (irow + 1);
                            if (irow > lda) {
                                irow = 1;
                                icol = (icol + 1);
                            }
                            a[(irow, icol)] = a[(i, j)];

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        } else if (ipack >= 5) {
            if (ipack == 5) {
                uub = 0;
            }
            if (ipack == 6) {
                llb = 0;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, uub, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (imin((j + llb), m), 1, -(1));
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            a[((((i - j) + uub) + 1), j)] = a[(i, j)];

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((uub + 2), n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((j - uub), imin((j + llb), m), 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            a[((((i - j) + uub) + 1), j)] = a[(i, j)];

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        }
        if ((ipack == 3) || (ipack == 4)) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (icol, m, 1);
                jc = lo_;
                while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((irow + 1), lda, 1);
                        jr = lo_;
                        while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                            a[(jr, jc)] = czero;

                            jr += st_;
                        }
                    }
                    irow = 0;

                    jc += st_;
                }
            }
        } else if (ipack >= 5) {
            ir1 = ((uub + llb) + 2);
            ir2 = ((uub + m) + 2);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                jc = lo_;
                while (st_ > 0 && jc <= hi_) || (st_ < 0 && jc >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, ((uub + 1) - jc), 1);
                        jr = lo_;
                        while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                            a[(jr, jc)] = czero;

                            jr += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) =
                            (imax(1, imin(ir1, (ir2 - jc))), lda, 1);
                        jr = lo_;
                        while (st_ > 0 && jr <= hi_) || (st_ < 0 && jr >= hi_) {
                            a[(jr, jc)] = czero;

                            jr += st_;
                        }
                    }

                    jc += st_;
                }
            }
        }
    }
    {
        return Ok(info);
    }

    Ok(info)
}
