//! Applies the orthogonal (unitary) matrix of `sptrd`/`hptrd`: `opmtr`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Overwrites the general `m` by `n` matrix `C` with `Q·C`, `Qᴴ·C`, `C·Q` or
//! `C·Qᴴ`, where `Q` is the orthogonal (unitary, `upmtr`) matrix that
//! `sptrd` (`hptrd`) determined as a product of `nq-1` reflectors in packed
//! form.
//!
//! # Arguments
//! - `side`, `uplo`, `trans`: Which product, the packed triangle used by
//!   `sptrd`, and `Q` or its transpose (conjugate transpose for the complex
//!   routine; the other transpose is rejected as in the reference).
//! - `m`, `n`, `ap`, `tau`, `c`, `ldc`: The data.
//! - `work`: `n` entries for `Left`, `m` for `Right`.
//!
//! # Errors
//! Validates `trans` (3), `m` (4), `n` (5) and `ldc` (9).

#![allow(
    clippy::range_plus_one,
    clippy::range_minus_one,
    clippy::type_complexity,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::if_not_else,
    clippy::semicolon_if_nothing_returned,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::float_cmp
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::helpers::blocks::{block, put_block, vget};
use crate::larf::{clarf, dlarf, slarf, zlarf};
use crate::larf1f::{clarf1f, dlarf1f, slarf1f, zlarf1f};
use crate::larf1l::{clarf1l, dlarf1l, slarf1l, zlarf1l};
use crate::options::{Side, Trans, Uplo};

type Larf<T> = fn(
    Side,
    i32,
    i32,
    &FortranArray<T>,
    i32,
    T,
    &mut FortranArray<T>,
    i32,
    &mut FortranArray<T>,
) -> Result<()>;

macro_rules! opmtr_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $cplx:expr, $use1f:expr, $larf:ident, $larf1f:ident, $larf1l:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            side: Side, uplo: Uplo, trans: Trans, m: i32, n: i32, ap: &mut FortranArray<$t>,
            tau: &FortranArray<$t>, c: &mut FortranArray<$t>, ldc: i32,
            work: &mut FortranArray<$t>,
        ) -> Result<()> {
            opmtr::<$t>(side, uplo, trans, m, n, ap, tau, c, ldc, work, $cplx, $use1f, $larf, $larf1f, $larf1l)
        }
    };
}

opmtr_wrapper!(
    /// Real Single Precision implementation of `opmtr`
    sopmtr,
    f32,
    false,
    true,
    slarf,
    slarf1f,
    slarf1l
);
opmtr_wrapper!(
    /// Real Double Precision implementation of `opmtr`
    dopmtr,
    f64,
    false,
    false,
    dlarf,
    dlarf1f,
    dlarf1l
);
opmtr_wrapper!(
    /// Complex Single Precision implementation of `upmtr`
    cupmtr,
    Complex<f32>,
    true,
    true,
    clarf,
    clarf1f,
    clarf1l
);
opmtr_wrapper!(
    /// Complex Double Precision implementation of `upmtr`
    zupmtr,
    Complex<f64>,
    true,
    true,
    zlarf,
    zlarf1f,
    zlarf1l
);

#[allow(
    clippy::too_many_arguments,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::too_many_lines
)]
fn opmtr<T: Scalar + Number>(
    side: Side,
    uplo: Uplo,
    trans: Trans,
    m: i32,
    n: i32,
    ap: &mut FortranArray<T>,
    tau: &FortranArray<T>,
    c: &mut FortranArray<T>,
    ldc: i32,
    work: &mut FortranArray<T>,
    cplx: bool,
    use1f: bool,
    larf: Larf<T>,
    larf1f: Larf<T>,
    larf1l: Larf<T>,
) -> Result<()> {
    let left = side == Side::Left;
    let notran = trans == Trans::NoTranspose;
    let upper = uplo == Uplo::Upper;
    let nq = if left { m } else { n };
    let bad_trans = if cplx {
        trans == Trans::Transpose
    } else {
        trans == Trans::ConjugateTranspose
    };
    if bad_trans {
        return Err(LapackError::invalid_argument(
            3,
            "TRANS is not valid for this type",
        ));
    } else if m < 0 {
        return Err(LapackError::invalid_argument(4, "M must be non-negative"));
    } else if n < 0 {
        return Err(LapackError::invalid_argument(5, "N must be non-negative"));
    } else if ldc < 1.max(m) {
        return Err(LapackError::invalid_argument(
            9,
            "LDC must be at least max(1, M)",
        ));
    }
    if m == 0 || n == 0 {
        return Ok(());
    }
    let (one, ldcu) = (T::one(), ldc as usize);
    let tau_d = tau.get_data();
    let taui_of = |i: i32| {
        let t = tau_d[(i - 1) as usize];
        if notran || !cplx { t } else { t.conjugate() }
    };
    let forwrd = if upper {
        (left && notran) || (!left && !notran)
    } else {
        (left && !notran) || (!left && notran)
    };
    let (i1, i2, i3, mut ii) = if forwrd {
        (1, nq - 1, 1, 2)
    } else {
        (nq - 1, 1, -1, nq * (nq + 1) / 2 - 1)
    };
    let (mut mi, mut ni) = if left { (0, n) } else { (m, 0) };
    let (mut ic, mut jc) = (1, 1);
    let mut i = i1;
    while (i3 > 0 && i <= i2) || (i3 < 0 && i >= i2) {
        if upper {
            if left {
                mi = i;
            } else {
                ni = i;
            }
            let v = vget(ap.get_data(), (ii - i) as usize, 1, i as usize);
            larf1l(side, mi, ni, &v, 1, taui_of(i), c, ldc, work)?;
            if forwrd {
                ii += i + 2;
            } else {
                ii -= i + 1;
            }
        } else {
            if left {
                mi = m - i;
                ic = i + 1;
            } else {
                ni = n - i;
                jc = i + 1;
            }
            let len = if left { mi } else { ni } as usize;
            let (rows, cols) = (mi as usize, ni as usize);
            let off = (ic - 1) as usize + (jc - 1) as usize * ldcu;
            let mut sub = block(c.get_data(), off, ldcu, rows, cols);
            // the single-precision reference calls `slarf1f` like the complex ones;
            // the double-precision file still sets `AP(II) = 1` and calls `dlarf`
            if use1f {
                let v = vget(ap.get_data(), (ii - 1) as usize, 1, len);
                larf1f(
                    side,
                    mi,
                    ni,
                    &v,
                    1,
                    taui_of(i),
                    &mut sub,
                    rows.max(1) as i32,
                    work,
                )?;
            } else {
                let aii = ap.get_data()[(ii - 1) as usize];
                ap.get_data_mut()[(ii - 1) as usize] = one;
                let v = vget(ap.get_data(), (ii - 1) as usize, 1, len);
                let r = larf(
                    side,
                    mi,
                    ni,
                    &v,
                    1,
                    taui_of(i),
                    &mut sub,
                    rows.max(1) as i32,
                    work,
                );
                ap.get_data_mut()[(ii - 1) as usize] = aii;
                r?;
            }
            put_block(c.get_data_mut(), off, ldcu, rows, cols, &sub);
            if forwrd {
                ii += nq - i + 1;
            } else {
                ii -= nq - i + 2;
            }
        }
        i += i3;
    }
    Ok(())
}
