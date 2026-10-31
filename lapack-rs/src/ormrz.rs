//! Multiplies a matrix by the orthogonal (unitary) matrix of an RZ
//! factorization (`ormr3`/`unmr3` unblocked, `ormrz`/`unmrz` blocked).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Overwrites `C` with `Q·C`, `Qᴴ·C`, `C·Q` or `C·Qᴴ` where `Q` is the
//! product of `k` reflectors from [`crate::tzrzf`].
//!
//! # Arguments
//! - `side`, `trans`, `m`, `n`, `k`, `l`: Which product, the shapes and the
//!   number of columns of the reflector tails.
//! - `a`, `lda`, `tau`: The reflectors.
//! - `c`, `ldc`: `[in,out]` the matrix.
//! - `work`: Scratch.
//!
//! # Errors
//! Validates `trans` (2), `m` (3), `n` (4), `k` (5), `l` (6), `lda` (8),
//! `ldc` (11) and, for `ormrz`, `work` (13).

#![allow(
    clippy::useless_let_if_seq,
    clippy::assign_op_pattern,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::manual_memcpy,
    clippy::needless_range_loop,
    clippy::ptr_arg,
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_cast,
    clippy::similar_names,
    clippy::many_single_char_names
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::helpers::blocks::{block, put_block};
use crate::ilaenv::ilaenv;
use crate::larz::{conj_trans, larz, larzb, larzt};
use crate::options::{Side, Trans};

fn check(side: Side, m: i32, n: i32, k: i32, l: i32, lda: i32, ldc: i32) -> Result<i32> {
    let nq = if side == Side::Left { m } else { n };
    let left = side == Side::Left;
    if m < 0 {
        return Err(LapackError::invalid_argument(3, "M must be non-negative"));
    } else if n < 0 {
        return Err(LapackError::invalid_argument(4, "N must be non-negative"));
    } else if k < 0 || k > nq {
        return Err(LapackError::invalid_argument(5, "K must be in 0..=NQ"));
    } else if l < 0 || (left && l > m) || (!left && l > n) {
        return Err(LapackError::invalid_argument(6, "L is out of range"));
    } else if lda < 1.max(k) {
        return Err(LapackError::invalid_argument(
            8,
            "LDA must be at least max(1, K)",
        ));
    } else if ldc < 1.max(m) {
        return Err(LapackError::invalid_argument(
            11,
            "LDC must be at least max(1, M)",
        ));
    }
    Ok(nq)
}

macro_rules! ormrz_wrapper {
    ($(#[$doc:meta])* $name:ident, $name3:ident, $size:ident, $t:ty, $bad:expr, $nm:literal) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            side: Side, trans: Trans, m: i32, n: i32, k: i32, l: i32, a: &FortranArray<$t>, lda: i32,
            tau: &FortranArray<$t>, c: &mut FortranArray<$t>, ldc: i32, work: &mut FortranArray<$t>,
        ) -> Result<()> {
            if trans == $bad {
                return Err(LapackError::invalid_argument(2, "wrong TRANS for this precision"));
            }
            ormrz(side, trans, m, n, k, l, a, lda, tau, c, ldc, work, $nm)
        }

        /// Unblocked kernel (`ormr3`).
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name3(
            side: Side, trans: Trans, m: i32, n: i32, k: i32, l: i32, a: &FortranArray<$t>, lda: i32,
            tau: &FortranArray<$t>, c: &mut FortranArray<$t>, ldc: i32, work: &mut FortranArray<$t>,
        ) -> Result<()> {
            if trans == $bad {
                return Err(LapackError::invalid_argument(2, "wrong TRANS for this precision"));
            }
            check(side, m, n, k, l, lda, ldc)?;
            ormr3(side, trans, m, n, k, l, a, lda, tau, c, ldc, work);
            Ok(())
        }

        /// The `work` length of the reference's workspace query.
        #[must_use]
        pub fn $size(side: Side, trans: Trans, m: i32, n: i32, k: i32) -> i32 {
            if m == 0 || n == 0 {
                return 1;
            }
            let nw = if side == Side::Left { n.max(1) } else { m.max(1) };
            let nb = 64.min(ilaenv(1, $nm, &format!("{}{}", side.to_char(), trans.to_char()), m, n, k, -1));
            nw * nb + 65 * 64
        }
    };
}

ormrz_wrapper!(
    /// Real Single Precision implementation of ormrz
    sormrz,
    sormr3,
    sormrz_work_size,
    f32,
    Trans::ConjugateTranspose,
    "SORMRQ"
);
ormrz_wrapper!(
    /// Real Double Precision implementation of ormrz
    dormrz,
    dormr3,
    dormrz_work_size,
    f64,
    Trans::ConjugateTranspose,
    "DORMRQ"
);
ormrz_wrapper!(
    /// Complex Single Precision implementation of unmrz
    cunmrz,
    cunmr3,
    cunmrz_work_size,
    Complex<f32>,
    Trans::Transpose,
    "CUNMRQ"
);
ormrz_wrapper!(
    /// Complex Double Precision implementation of unmrz
    zunmrz,
    zunmr3,
    zunmrz_work_size,
    Complex<f64>,
    Trans::Transpose,
    "ZUNMRQ"
);

#[allow(clippy::too_many_arguments)]
fn ormr3<T: Scalar + Number>(
    side: Side,
    trans: Trans,
    m: i32,
    n: i32,
    k: i32,
    l: i32,
    a: &FortranArray<T>,
    lda: i32,
    tau: &FortranArray<T>,
    c: &mut FortranArray<T>,
    ldc: i32,
    work: &mut FortranArray<T>,
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    let left = side == Side::Left;
    let notran = trans == Trans::NoTranspose;
    let (ld, ldcu, ku, lu) = (lda as usize, ldc as usize, k as usize, l as usize);
    let forward = (left && !notran) || (!left && notran);
    let order: Vec<usize> = if forward {
        (1..=ku).collect()
    } else {
        (1..=ku).rev().collect()
    };
    let ja = if left {
        (m - l + 1) as usize
    } else {
        (n - l + 1) as usize
    };
    for i in order {
        let (mi, ni, ic, jc) = if left {
            ((m as usize - i + 1), n as usize, i, 1usize)
        } else {
            (m as usize, (n as usize - i + 1), 1usize, i)
        };
        let taui = if notran {
            tau.get_data()[i - 1]
        } else {
            tau.get_data()[i - 1].conjugate()
        };
        let taui = if complex_t::<T>() {
            taui
        } else {
            tau.get_data()[i - 1]
        };
        let v: Vec<T> = (0..lu)
            .map(|t| a.get_data()[(i - 1) + (ja - 1 + t) * ld])
            .collect();
        let off = (ic - 1) + (jc - 1) * ldcu;
        larz(
            side,
            mi,
            ni,
            lu,
            &v,
            1,
            taui,
            &mut c.get_data_mut()[off..],
            ldcu,
            work.get_data_mut(),
        );
    }
}

const fn complex_t<T: Scalar>() -> bool {
    std::mem::size_of::<T>() != std::mem::size_of::<T::Real>()
}

#[allow(clippy::too_many_arguments)]
fn ormrz<T: Scalar + Number>(
    side: Side,
    trans: Trans,
    m: i32,
    n: i32,
    k: i32,
    l: i32,
    a: &FortranArray<T>,
    lda: i32,
    tau: &FortranArray<T>,
    c: &mut FortranArray<T>,
    ldc: i32,
    work: &mut FortranArray<T>,
    name: &str,
) -> Result<()> {
    let _ = check(side, m, n, k, l, lda, ldc)?;
    let left = side == Side::Left;
    let notran = trans == Trans::NoTranspose;
    let nw = if left { n.max(1) } else { m.max(1) };
    let lwork = work.get_data().len() as i32;
    if lwork < nw {
        return Err(LapackError::invalid_argument(13, "LWORK is too small"));
    }
    if m == 0 || n == 0 {
        work.get_data_mut()[0] = T::one();
        return Ok(());
    }
    let opts = format!("{}{}", side.to_char(), trans.to_char());
    let tsize = 65 * 64;
    let mut nb = 64.min(ilaenv(1, name, &opts, m, n, k, -1));
    let lwkopt = nw * nb + tsize;
    let mut nbmin = 2;
    if nb > 1 && nb < k && lwork < lwkopt {
        nb = (lwork - tsize) / nw;
        nbmin = 2.max(ilaenv(2, name, &opts, m, n, k, -1));
    }
    if nb < nbmin || nb >= k {
        ormr3(side, trans, m, n, k, l, a, lda, tau, c, ldc, work);
    } else {
        let ct = conj_trans::<T>();
        let (ld, ldcu) = (lda as usize, ldc as usize);
        let forward = (left && !notran) || (!left && notran);
        let (i1, i2, i3) = if forward {
            (1, k, nb)
        } else {
            (((k - 1) / nb) * nb + 1, 1, -nb)
        };
        let transt = if notran { ct } else { Trans::NoTranspose };
        let ja = if left {
            (m - l + 1) as usize
        } else {
            (n - l + 1) as usize
        };
        let mut i = i1;
        while (i3 > 0 && i <= i2) || (i3 < 0 && i >= i2) {
            let ib = nb.min(k - i + 1);
            let ibu = ib as usize;
            let vo = (i - 1) as usize + (ja - 1) * ld;
            let mut vcopy: Vec<T> = a.get_data()[vo..].to_vec();
            let mut t = vec![T::zero(); ibu * ibu + 1];
            larzt::<T>(
                l as usize,
                ibu,
                &mut vcopy,
                ld,
                &tau.get_data()[(i - 1) as usize..],
                &mut t,
                ibu,
            );
            let (mi, ni, ic, jc) = if left {
                (m - i + 1, n, i, 1)
            } else {
                (m, n - i + 1, 1, i)
            };
            let off = (ic - 1) as usize + (jc - 1) as usize * ldcu;
            let ldw = nw as usize;
            let mut w = vec![T::zero(); ldw * ibu + 1];
            larzb::<T>(
                side,
                transt,
                mi as usize,
                ni as usize,
                ibu,
                l as usize,
                &mut vcopy,
                ld,
                &mut t,
                ibu,
                &mut c.get_data_mut()[off..],
                ldcu,
                &mut w,
                ldw,
            );
            i += i3;
        }
    }
    let _ = (block::<T>, put_block::<T>);
    work.get_data_mut()[0] = T::from_real(<T::Real as num_core::NumCast>::from(lwkopt).unwrap());
    Ok(())
}
