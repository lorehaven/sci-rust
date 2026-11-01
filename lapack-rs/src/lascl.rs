//! Multiplies a matrix by `cto/cfrom`, without over- or underflow.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lascl` multiplies the `m` by `n` real or complex matrix `A` by the real
//! scalar `cto/cfrom`. The multiplication is done carefully to avoid
//! overflow or underflow: it is applied in as many safe-sized steps as
//! needed (each step a multiplication by `smlnum`, `bignum`, or the final
//! quotient) rather than forming `cto/cfrom` directly.
//!
//! # Arguments
//! - `kind`: The storage structure of `A` ([`MatrixType`]).
//! - `kl`, `ku`: The lower / upper bandwidth. Only referenced for the band
//!   types ([`MatrixType::SymmetricBandLower`],
//!   [`MatrixType::SymmetricBandUpper`], [`MatrixType::Band`]).
//! - `cfrom`, `cto`: `A` is multiplied by `cto/cfrom`. `cfrom` must be
//!   nonzero and neither may be NaN.
//! - `m`, `n`: The dimensions of `A`.
//! - `a`: `[in,out]` - the matrix. For the band types it holds the band
//!   storage of the matrix, with `n` columns.
//! - `lda`: The leading dimension of `A`.
//!
//! # Errors
//! Returns [`LapackError`] with the position the reference would report as
//! `INFO = -k`: `cfrom` zero or NaN (4), `cto` NaN (5), `m < 0` (6), `n < 0`
//! or a band type with `n != m` where square is required (7), `lda` too small
//! (9), and for the band types an invalid `kl` (2) or `ku` (3). The
//! reference's `TYPE` check (1) cannot occur: [`MatrixType`] has no invalid
//! value.
//!
//! # Note
//! For the complex forms the real factor is applied as a complex number with
//! zero imaginary part - the reference's mixed-mode `A(I,J)*MUL` promotes the
//! real to complex, and the sign of a zero result depends on it. This function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::options::MatrixType;

/// Real Single Precision implementation of lascl
///
/// # Errors
///
/// This function validates its arguments.
pub fn slascl(
    kind: MatrixType,
    kl: i32,
    ku: i32,
    cfrom: f32,
    cto: f32,
    m: i32,
    n: i32,
    a: &mut impl AsMatMut<f32>,
    lda: i32,
) -> Result<()> {
    lascl(
        kind,
        kl,
        ku,
        cfrom,
        cto,
        m,
        n,
        a,
        lda,
        slamch(MachineParam::SafeMin),
    )
}

/// Real Double Precision implementation of lascl
///
/// # Errors
///
/// This function validates its arguments.
pub fn dlascl(
    kind: MatrixType,
    kl: i32,
    ku: i32,
    cfrom: f64,
    cto: f64,
    m: i32,
    n: i32,
    a: &mut impl AsMatMut<f64>,
    lda: i32,
) -> Result<()> {
    lascl(
        kind,
        kl,
        ku,
        cfrom,
        cto,
        m,
        n,
        a,
        lda,
        dlamch(MachineParam::SafeMin),
    )
}

/// Complex Single Precision implementation of lascl
///
/// # Errors
///
/// This function validates its arguments.
pub fn clascl(
    kind: MatrixType,
    kl: i32,
    ku: i32,
    cfrom: f32,
    cto: f32,
    m: i32,
    n: i32,
    a: &mut impl AsMatMut<num_core::complex::Complex<f32>>,
    lda: i32,
) -> Result<()> {
    lascl(
        kind,
        kl,
        ku,
        cfrom,
        cto,
        m,
        n,
        a,
        lda,
        slamch(MachineParam::SafeMin),
    )
}

/// Complex Double Precision implementation of lascl
///
/// # Errors
///
/// This function validates its arguments.
pub fn zlascl(
    kind: MatrixType,
    kl: i32,
    ku: i32,
    cfrom: f64,
    cto: f64,
    m: i32,
    n: i32,
    a: &mut impl AsMatMut<num_core::complex::Complex<f64>>,
    lda: i32,
) -> Result<()> {
    lascl(
        kind,
        kl,
        ku,
        cfrom,
        cto,
        m,
        n,
        a,
        lda,
        dlamch(MachineParam::SafeMin),
    )
}

#[allow(clippy::float_cmp)]
pub(crate) fn lascl<T, R>(
    kind: MatrixType,
    kl: i32,
    ku: i32,
    cfrom: R,
    cto: R,
    m: i32,
    n: i32,
    a: &mut impl AsMatMut<T>,
    lda: i32,
    smlnum: R,
) -> Result<()>
where
    T: Scalar<Real = R> + Number,
    R: RealScalar,
{
    use MatrixType::{
        Band, General, LowerTriangular, SymmetricBandLower, SymmetricBandUpper, UpperHessenberg,
        UpperTriangular,
    };
    let a = &mut a.as_mat_mut();
    let zero = R::zero();
    let one = R::one();
    let is_nan = |x: R| x.is_nan();

    let bad = |pos, reason| Err(LapackError::invalid_argument(pos, reason));
    if cfrom == zero || is_nan(cfrom) {
        return bad(4, "CFROM must be nonzero and not NaN");
    } else if is_nan(cto) {
        return bad(5, "CTO must not be NaN");
    } else if m < 0 {
        return bad(6, "M must be non-negative");
    } else if n < 0 || (matches!(kind, SymmetricBandLower | SymmetricBandUpper) && n != m) {
        return bad(
            7,
            "N must be non-negative (and equal to M for symmetric band types)",
        );
    } else if matches!(
        kind,
        General | LowerTriangular | UpperTriangular | UpperHessenberg
    ) && lda < 1.max(m)
    {
        return bad(9, "LDA must be at least max(1, M)");
    } else if matches!(kind, SymmetricBandLower | SymmetricBandUpper | Band) {
        if kl < 0 || kl > 0.max(m - 1) {
            return bad(2, "KL must be in 0..=max(M-1, 0)");
        } else if ku < 0
            || ku > 0.max(n - 1)
            || (matches!(kind, SymmetricBandLower | SymmetricBandUpper) && kl != ku)
        {
            return bad(
                3,
                "KU must be in 0..=max(N-1, 0) (and equal KL for symmetric band types)",
            );
        } else if (kind == SymmetricBandLower && lda < kl + 1)
            || (kind == SymmetricBandUpper && lda < ku + 1)
            || (kind == Band && lda < 2 * kl + ku + 1)
        {
            return bad(9, "LDA too small for the band storage");
        }
    }

    if n == 0 || m == 0 {
        return Ok(());
    }

    let bignum = one / smlnum;
    let mut cfromc = cfrom;
    let mut ctoc = cto;

    loop {
        let cfrom1 = cfromc * smlnum;
        let mul;
        let done;
        if cfrom1 == cfromc {
            // CFROMC is an inf: multiply by a correctly signed zero for
            // finite CTOC, or a NaN if CTOC is infinite.
            mul = ctoc / cfromc;
            done = true;
        } else {
            let cto1 = ctoc / bignum;
            if cto1 == ctoc {
                // CTOC is either 0 or an inf; it is itself the factor.
                mul = ctoc;
                done = true;
                cfromc = one;
            } else if cfrom1.abs() > ctoc.abs() && ctoc != zero {
                mul = smlnum;
                done = false;
                cfromc = cfrom1;
            } else if cto1.abs() > cfromc.abs() {
                mul = bignum;
                done = false;
                ctoc = cto1;
            } else {
                mul = ctoc / cfromc;
                done = true;
                if mul == one {
                    return Ok(());
                }
            }
        }

        // Mixed-mode `A(I,J)*MUL` promotes MUL to complex in the reference.
        let f = T::from_real(mul);
        match kind {
            General => {
                for j in 1..=n {
                    for i in 1..=m {
                        a[(i, j)] *= f;
                    }
                }
            }
            LowerTriangular => {
                for j in 1..=m.min(n) {
                    for i in j..=m {
                        a[(i, j)] *= f;
                    }
                }
            }
            UpperTriangular => {
                for j in 1..=n {
                    for i in 1..=j.min(m) {
                        a[(i, j)] *= f;
                    }
                }
            }
            UpperHessenberg => {
                for j in 1..=n {
                    for i in 1..=(j + 1).min(m) {
                        a[(i, j)] *= f;
                    }
                }
            }
            SymmetricBandLower => {
                let k3 = kl + 1;
                let k4 = n + 1;
                for j in 1..=n {
                    for i in 1..=k3.min(k4 - j) {
                        a[(i, j)] *= f;
                    }
                }
            }
            SymmetricBandUpper => {
                let k1 = ku + 2;
                let k3 = ku + 1;
                for j in 1..=n {
                    for i in (k1 - j).max(1)..=k3 {
                        a[(i, j)] *= f;
                    }
                }
            }
            Band => {
                let k1 = kl + ku + 2;
                let k2 = kl + 1;
                let k3 = 2 * kl + ku + 1;
                let k4 = kl + ku + 1 + m;
                for j in 1..=n {
                    for i in (k1 - j).max(k2)..=k3.min(k4 - j) {
                        a[(i, j)] *= f;
                    }
                }
            }
        }

        if done {
            return Ok(());
        }
    }
}

/// `LASCL( 'G', 0, 0, cfrom, cto, len, 1, X( first ), ... )` on a 1-D array:
/// scales `len` entries starting at the 1-based position `first`.
///
/// The reference's tridiagonal eigenvalue iterations (`sterf`, `steqr`, ...)
/// scale sub-ranges of `D` and `E` this way. `smlnum` is the safe minimum of
/// the precision.
pub(crate) fn scale_range<T, R>(
    x: &mut FortranArray<T>,
    first: i32,
    len: i32,
    cfrom: R,
    cto: R,
    smlnum: R,
) where
    T: Scalar<Real = R> + Number,
    R: RealScalar,
{
    if len <= 0 {
        return;
    }
    let (start, l) = (
        usize::try_from(first - 1).unwrap_or(0),
        usize::try_from(len).unwrap_or(0),
    );
    let mut v = FortranArray::new(&x.get_data()[start..start + l], &[l, 1]);
    lascl(
        MatrixType::General,
        0,
        0,
        cfrom,
        cto,
        len,
        1,
        &mut v,
        len,
        smlnum,
    )
    .expect("a general scaling of a valid range cannot fail");
    x.get_data_mut()[start..start + l].copy_from_slice(v.get_data());
}
