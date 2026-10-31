//! Multiplies a matrix by the orthogonal (unitary) matrix of an RQ
//! factorization (`ormr2`/`unmr2` unblocked, `ormrq`/`unmrq` blocked).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Overwrites `C` with `Q·C`, `Qᴴ·C`, `C·Q` or `C·Qᴴ` where `Q` is the
//! product of `k` reflectors `H(1)ᴴ … H(k)ᴴ` from [`crate::gerqf`].
//!
//! # Arguments
//! - `side`, `trans`, `m`, `n`, `k`: Which product and the shapes.
//! - `a`, `lda`, `tau`: The reflectors (row `i` of `A` holds `v(i)`).
//! - `c`, `ldc`: `[in,out]` the matrix.
//! - `work`: Scratch (see the module notes of `ormql`).
//!
//! # Errors
//! Validates `trans` (2), `m` (3), `n` (4), `k` (5), `lda` (7), `ldc` (10).

#![allow(
    clippy::needless_late_init,
    clippy::useless_let_if_seq,
    clippy::missing_const_for_fn,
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
use crate::larf::{dlarf, slarf};
use crate::larf1l::{clarf1l, zlarf1l};
use crate::larfb::{clarfb, dlarfb, slarfb, zlarfb};
use crate::larft::{clarft, dlarft, slarft, zlarft};
use crate::options::{Direct, Side, Storev, Trans};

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
type Larft<T> = fn(
    Direct,
    Storev,
    i32,
    i32,
    &FortranArray<T>,
    i32,
    &FortranArray<T>,
    &mut FortranArray<T>,
    i32,
) -> Result<()>;
#[allow(clippy::type_complexity)]
type Larfb<T> = fn(
    Side,
    Trans,
    Direct,
    Storev,
    i32,
    i32,
    i32,
    &FortranArray<T>,
    i32,
    &FortranArray<T>,
    i32,
    &mut FortranArray<T>,
    i32,
    &mut FortranArray<T>,
    i32,
) -> Result<()>;

macro_rules! ormr2_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $cx:expr, $bad:expr, $larf:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            side: Side, trans: Trans, m: i32, n: i32, k: i32, a: &FortranArray<$t>, lda: i32,
            tau: &FortranArray<$t>, c: &mut FortranArray<$t>, ldc: i32, work: &mut FortranArray<$t>,
        ) -> Result<()> {
            if trans == $bad {
                return Err(LapackError::invalid_argument(2, "wrong TRANS for this precision"));
            }
            ormr2($cx, side, trans, m, n, k, a, lda, tau, c, ldc, work, $larf)
        }
    };
}

ormr2_wrapper!(
    /// Real Single Precision implementation of ormr2
    sormr2,
    f32,
    false,
    Trans::ConjugateTranspose,
    slarf
);
ormr2_wrapper!(
    /// Real Double Precision implementation of ormr2
    dormr2,
    f64,
    false,
    Trans::ConjugateTranspose,
    dlarf
);
ormr2_wrapper!(
    /// Complex Single Precision implementation of unmr2
    cunmr2,
    Complex<f32>,
    true,
    Trans::Transpose,
    clarf1l
);
ormr2_wrapper!(
    /// Complex Double Precision implementation of unmr2
    zunmr2,
    Complex<f64>,
    true,
    Trans::Transpose,
    zlarf1l
);

macro_rules! ormrq_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $cx:expr, $bad:expr, $nm:literal, $orm2:ident,
     $larft:ident, $larfb:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            side: Side, trans: Trans, m: i32, n: i32, k: i32, a: &FortranArray<$t>, lda: i32,
            tau: &FortranArray<$t>, c: &mut FortranArray<$t>, ldc: i32, work: &mut FortranArray<$t>,
        ) -> Result<()> {
            if trans == $bad {
                return Err(LapackError::invalid_argument(2, "wrong TRANS for this precision"));
            }
            ormrq(side, trans, m, n, k, a, lda, tau, c, ldc, work, $nm, $orm2, $larft, $larfb)
        }

        /// The `work` length of the reference's workspace query.
        #[must_use]
        pub fn $size(side: Side, trans: Trans, m: i32, n: i32, k: i32) -> i32 {
            if m == 0 || n == 0 {
                return 1;
            }
            let nw = if side == Side::Left { n.max(1) } else { m.max(1) };
            let nb = 64.min(ilaenv(1, $nm, &format!("{}{}", side.to_char(), trans.to_char()), m, n, k, -1));
            nw * nb + 65 * nb
        }
    };
}

ormrq_wrapper!(
    /// Real Single Precision implementation of ormrq
    sormrq,
    sormrq_work_size,
    f32,
    false,
    Trans::ConjugateTranspose,
    "SORMRQ",
    sormr2,
    slarft,
    slarfb
);
ormrq_wrapper!(
    /// Real Double Precision implementation of ormrq
    dormrq,
    dormrq_work_size,
    f64,
    false,
    Trans::ConjugateTranspose,
    "DORMRQ",
    dormr2,
    dlarft,
    dlarfb
);
ormrq_wrapper!(
    /// Complex Single Precision implementation of unmrq
    cunmrq,
    cunmrq_work_size,
    Complex<f32>,
    true,
    Trans::Transpose,
    "CUNMRQ",
    cunmr2,
    clarft,
    clarfb
);
ormrq_wrapper!(
    /// Complex Double Precision implementation of unmrq
    zunmrq,
    zunmrq_work_size,
    Complex<f64>,
    true,
    Trans::Transpose,
    "ZUNMRQ",
    zunmr2,
    zlarft,
    zlarfb
);

type Orm2<T> = fn(
    Side,
    Trans,
    i32,
    i32,
    i32,
    &FortranArray<T>,
    i32,
    &FortranArray<T>,
    &mut FortranArray<T>,
    i32,
    &mut FortranArray<T>,
) -> Result<()>;

fn check(side: Side, m: i32, n: i32, k: i32, lda: i32, ldc: i32) -> Result<i32> {
    let nq = if side == Side::Left { m } else { n };
    if m < 0 {
        return Err(LapackError::invalid_argument(3, "M must be non-negative"));
    } else if n < 0 {
        return Err(LapackError::invalid_argument(4, "N must be non-negative"));
    } else if k < 0 || k > nq {
        return Err(LapackError::invalid_argument(5, "K must be in 0..=NQ"));
    } else if lda < 1.max(k) {
        return Err(LapackError::invalid_argument(
            7,
            "LDA must be at least max(1, K)",
        ));
    } else if ldc < 1.max(m) {
        return Err(LapackError::invalid_argument(
            10,
            "LDC must be at least max(1, M)",
        ));
    }
    Ok(nq)
}

#[allow(clippy::too_many_arguments)]
fn ormr2<T: Scalar + Number>(
    cx: bool,
    side: Side,
    trans: Trans,
    m: i32,
    n: i32,
    k: i32,
    a: &FortranArray<T>,
    lda: i32,
    tau: &FortranArray<T>,
    c: &mut FortranArray<T>,
    ldc: i32,
    work: &mut FortranArray<T>,
    larf: Larf<T>,
) -> Result<()> {
    let nq = check(side, m, n, k, lda, ldc)? as usize;
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let left = side == Side::Left;
    let notran = trans == Trans::NoTranspose;
    let (ku, ld, ldcu) = (k as usize, lda as usize, ldc as usize);
    let forward = (left && !notran) || (!left && notran);
    let order: Vec<usize> = if forward {
        (1..=ku).collect()
    } else {
        (1..=ku).rev().collect()
    };
    let ad = a.get_data();
    for i in order {
        let (mi, ni) = if left {
            (m - k + i as i32, n)
        } else {
            (m, n - k + i as i32)
        };
        let len = nq - ku + i; // NQ-K+I
        let mut vv: Vec<T> = (0..len).map(|t| ad[(i - 1) + t * ld]).collect();
        let taui;
        if cx {
            taui = if notran {
                tau.get_data()[i - 1].conjugate()
            } else {
                tau.get_data()[i - 1]
            };
            for v in vv.iter_mut().take(len - 1) {
                *v = v.conjugate();
            }
        } else {
            taui = tau.get_data()[i - 1];
            vv[len - 1] = T::one();
        }
        let v = FortranArray::new(&vv, &[len]);
        let mut cblk = FortranArray::new(c.get_data(), &[ldcu, c.get_data().len() / ldcu]);
        larf(side, mi, ni, &v, 1, taui, &mut cblk, ldc, work)?;
        let l = cblk.get_data().len();
        c.get_data_mut()[..l].copy_from_slice(cblk.get_data());
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn ormrq<T: Scalar + Number>(
    side: Side,
    trans: Trans,
    m: i32,
    n: i32,
    k: i32,
    a: &FortranArray<T>,
    lda: i32,
    tau: &FortranArray<T>,
    c: &mut FortranArray<T>,
    ldc: i32,
    work: &mut FortranArray<T>,
    name: &str,
    orm2: Orm2<T>,
    larft: Larft<T>,
    larfb: Larfb<T>,
) -> Result<()> {
    let nq = check(side, m, n, k, lda, ldc)?;
    let left = side == Side::Left;
    let notran = trans == Trans::NoTranspose;
    let nw = if left { n.max(1) } else { m.max(1) };
    let lwork = work.get_data().len() as i32;
    if lwork < nw {
        return Err(LapackError::invalid_argument(12, "LWORK is too small"));
    }
    if m == 0 || n == 0 {
        work.get_data_mut()[0] = T::one();
        return Ok(());
    }
    let opts = format!("{}{}", side.to_char(), trans.to_char());
    let mut nb = 64.min(ilaenv(1, name, &opts, m, n, k, -1));
    let ldt = 65;
    let lwkopt = nw * nb + ldt * nb;
    let mut nbmin = 2;
    if nb > 1 && nb < k && lwork < lwkopt {
        nb = lwork / (nw + ldt);
        nbmin = 2.max(ilaenv(2, name, &opts, m, n, k, -1));
    }
    if nb < nbmin || nb >= k {
        orm2(side, trans, m, n, k, a, lda, tau, c, ldc, work)?;
    } else {
        let (ld, ldcu) = (lda as usize, ldc as usize);
        let forward = (left && !notran) || (!left && notran);
        let (i1, i2, i3) = if forward {
            (1, k, nb)
        } else {
            (((k - 1) / nb) * nb + 1, 1, -nb)
        };
        let transt = if notran {
            ct_of::<T>(trans)
        } else {
            Trans::NoTranspose
        };
        let mut i = i1;
        while (i3 > 0 && i <= i2) || (i3 < 0 && i >= i2) {
            let ib = nb.min(k - i + 1);
            let vcols = (nq - k + i + ib - 1) as usize;
            let ibu = ib as usize;
            let v = block(a.get_data(), (i - 1) as usize, ld, ibu, vcols);
            let tvec = FortranArray::new(
                &tau.get_data()[(i - 1) as usize..(i - 1) as usize + ibu],
                &[ibu],
            );
            let mut t = FortranArray::new(&vec![T::zero(); ibu * ibu], &[ibu, ibu]);
            larft(
                Direct::Backward,
                Storev::Rowwise,
                vcols as i32,
                ib,
                &v,
                ib,
                &tvec,
                &mut t,
                ib,
            )?;
            let (mi, ni) = if left {
                (m - k + i + ib - 1, n)
            } else {
                (m, n - k + i + ib - 1)
            };
            let ldwork = nw as usize;
            let mut w = FortranArray::new(&vec![T::zero(); ldwork * ibu], &[ldwork, ibu]);
            let mut cb = block(c.get_data(), 0, ldcu, mi as usize, ni as usize);
            larfb(
                side,
                transt,
                Direct::Backward,
                Storev::Rowwise,
                mi,
                ni,
                ib,
                &v,
                ib,
                &t,
                ib,
                &mut cb,
                mi.max(1),
                &mut w,
                ldwork as i32,
            )?;
            put_block(c.get_data_mut(), 0, ldcu, mi as usize, ni as usize, &cb);
            i += i3;
        }
    }
    work.get_data_mut()[0] = T::from_real(<T::Real as num_core::NumCast>::from(lwkopt).unwrap());
    Ok(())
}

/// The reference's `TRANST` for `NOTRAN`: `'T'` (real) or `'C'` (complex);
/// the real routines never reach here with the complex marker.
fn ct_of<T: Scalar>(trans: Trans) -> Trans {
    let _ = trans;
    if std::mem::size_of::<T>() == std::mem::size_of::<T::Real>() {
        Trans::Transpose
    } else {
        Trans::ConjugateTranspose
    }
}
