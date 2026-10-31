//! Applies the orthogonal/unitary `Q` from a QL factorization to a general
//! matrix, unblocked (`orm2l`) and blocked (`ormql`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Overwrites the `m` by `n` matrix `C` with `Q*C`, `Qᵀ*C`/`Qᴴ*C`, `C*Q` or
//! `C*Qᵀ`/`C*Qᴴ`, where `Q = H(k) . . . H(2) H(1)` is the product of `k`
//! elementary reflectors of order `m` (`side = Left`) or `n` (`Right`), as
//! returned by a QL factorization (or by [`crate::sytrd`] with `uplo =
//! Upper`).
//!
//! The real forms are `sorm2l`/`dorm2l` and `sormql`/`dormql`; the complex
//! ones `cunm2l`/`zunm2l` and `cunmql`/`zunmql`.
//!
//! # Arguments
//! - `side`, `trans`: Which product to form. Real forms accept
//!   `NoTranspose`/`Transpose`; complex `NoTranspose`/`ConjugateTranspose`.
//! - `m`, `n`: The dimensions of `C`.
//! - `k`: The number of reflectors, `k <= nq`.
//! - `a`, `lda`: Columns `1..=k` hold the reflector vectors (`lda >= max(1,
//!   nq)`).
//! - `tau`: The scalar factors.
//! - `c`, `ldc`: `[in,out]` the matrix `C`.
//! - `work`: Scratch. For `orm2l` dimension `n` (`Left`) or `m` (`Right`);
//!   for `ormql` only its length matters (the reference's `LWORK`).
//!
//! # Errors
//! Validates `trans` (2), `m` (3), `n` (4), `k` (5), `lda` (7), `ldc` (10).

#![allow(
    clippy::assign_op_pattern,
    clippy::branches_sharing_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cognitive_complexity,
    clippy::explicit_counter_loop,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::if_same_then_else,
    clippy::items_after_statements,
    clippy::manual_memcpy,
    clippy::missing_const_for_fn,
    clippy::mut_range_bound,
    clippy::needless_late_init,
    clippy::needless_pass_by_ref_mut,
    clippy::needless_range_loop,
    clippy::suboptimal_flops,
    clippy::suspicious_operation_groupings,
    clippy::too_long_first_doc_paragraph,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_wraps,
    clippy::useless_let_if_seq
)]

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::helpers::set_work1;
use crate::ilaenv::ilaenv;
use crate::larf1l::{clarf1l, dlarf1l, slarf1l, zlarf1l};
use crate::larfb::{clarfb, dlarfb, slarfb, zlarfb};
use crate::larft::{clarft, dlarft, slarft, zlarft};
use crate::larft_lvl2::{view, view2d};
use crate::options::{Direct, Side, Storev, Trans};

type Larf1l<T> = fn(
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
type Orm2l<T> = fn(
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

macro_rules! orm2l_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $bad:expr, $larf1l:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            side: Side,
            trans: Trans,
            m: i32,
            n: i32,
            k: i32,
            a: &FortranArray<$t>,
            lda: i32,
            tau: &FortranArray<$t>,
            c: &mut FortranArray<$t>,
            ldc: i32,
            work: &mut FortranArray<$t>,
        ) -> Result<()> {
            if trans == $bad {
                return Err(LapackError::invalid_argument(2, "wrong TRANS for this precision"));
            }
            orm2l(side, trans, m, n, k, a, lda, tau, c, ldc, work, $larf1l)
        }
    };
}
macro_rules! ormql_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $bad:expr, $nm:literal, $orm2l:ident, $larft:ident,
     $larfb:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            side: Side,
            trans: Trans,
            m: i32,
            n: i32,
            k: i32,
            a: &FortranArray<$t>,
            lda: i32,
            tau: &FortranArray<$t>,
            c: &mut FortranArray<$t>,
            ldc: i32,
            work: &mut FortranArray<$t>,
        ) -> Result<()> {
            if trans == $bad {
                return Err(LapackError::invalid_argument(2, "wrong TRANS for this precision"));
            }
            ormql(side, trans, m, n, k, a, lda, tau, c, ldc, work, $nm, $orm2l, $larft, $larfb)
        }
    };
}

orm2l_wrapper!(
    /// Real Single Precision implementation of `orm2l`
    sorm2l,
    f32,
    Trans::ConjugateTranspose,
    slarf1l
);
orm2l_wrapper!(
    /// Real Double Precision implementation of `orm2l`
    dorm2l,
    f64,
    Trans::ConjugateTranspose,
    dlarf1l
);
orm2l_wrapper!(
    /// Complex Single Precision implementation of `unm2l`
    cunm2l,
    num_core::complex::Complex<f32>,
    Trans::Transpose,
    clarf1l
);
orm2l_wrapper!(
    /// Complex Double Precision implementation of `unm2l`
    zunm2l,
    num_core::complex::Complex<f64>,
    Trans::Transpose,
    zlarf1l
);
ormql_wrapper!(
    /// Real Single Precision implementation of `ormql`
    sormql,
    f32,
    Trans::ConjugateTranspose,
    "SORMQL",
    sorm2l,
    slarft,
    slarfb
);
ormql_wrapper!(
    /// Real Double Precision implementation of `ormql`
    dormql,
    f64,
    Trans::ConjugateTranspose,
    "DORMQL",
    dorm2l,
    dlarft,
    dlarfb
);
ormql_wrapper!(
    /// Complex Single Precision implementation of `unmql`
    cunmql,
    num_core::complex::Complex<f32>,
    Trans::Transpose,
    "CUNMQL",
    cunm2l,
    clarft,
    clarfb
);
ormql_wrapper!(
    /// Complex Double Precision implementation of `unmql`
    zunmql,
    num_core::complex::Complex<f64>,
    Trans::Transpose,
    "ZUNMQL",
    zunm2l,
    zlarft,
    zlarfb
);

fn check(side: Side, m: i32, n: i32, k: i32, lda: i32, ldc: i32) -> Result<i32> {
    let nq = if side == Side::Left { m } else { n };
    if m < 0 {
        return Err(LapackError::invalid_argument(3, "M must be non-negative"));
    }
    if n < 0 {
        return Err(LapackError::invalid_argument(4, "N must be non-negative"));
    }
    if k < 0 || k > nq {
        return Err(LapackError::invalid_argument(5, "K must be in 0..=NQ"));
    }
    if lda < 1.max(nq) {
        return Err(LapackError::invalid_argument(
            7,
            "LDA must be at least max(1, NQ)",
        ));
    }
    if ldc < 1.max(m) {
        return Err(LapackError::invalid_argument(
            10,
            "LDC must be at least max(1, M)",
        ));
    }
    Ok(nq)
}

fn orm2l<T: Scalar<Real = R> + Number, R: RealScalar>(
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
    larf1l: Larf1l<T>,
) -> Result<()> {
    check(side, m, n, k, lda, ldc)?;
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let left = side == Side::Left;
    let notran = trans == Trans::NoTranspose;
    let (ku, ldau, ldcu) = (k as usize, lda as usize, ldc as usize);
    let forward = (left && notran) || (!left && !notran);
    let order: Vec<usize> = if forward {
        (1..=ku).collect()
    } else {
        (1..=ku).rev().collect()
    };
    for i in order {
        let (mi, ni) = if left {
            (m - k + i as i32, n)
        } else {
            (m, n - k + i as i32)
        };
        let taui = if notran {
            tau.get_data()[i - 1]
        } else {
            tau.get_data()[i - 1].conjugate()
        };
        let vlen = if left { mi } else { ni } as usize;
        let v = view(a.get_data(), (i - 1) * ldau, vlen);
        let mut cblk = view2d(c.get_data(), 0, ldcu, ni);
        larf1l(side, mi, ni, &v, 1, taui, &mut cblk, ldc, work)?;
        let len = cblk.get_data().len();
        c.get_data_mut()[..len].copy_from_slice(cblk.get_data());
    }
    Ok(())
}

fn ormql<T: Scalar<Real = R> + Number, R: RealScalar>(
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
    orm2l: Orm2l<T>,
    larft: Larft<T>,
    larfb: Larfb<T>,
) -> Result<()> {
    let nq = check(side, m, n, k, lda, ldc)?;
    if m == 0 || n == 0 {
        set_work1(work, 1);
        return Ok(());
    }
    let left = side == Side::Left;
    let notran = trans == Trans::NoTranspose;
    let (ldau, ldcu) = (lda as usize, ldc as usize);
    let opts = format!("{}{}", side.to_char(), trans.to_char());
    let mut nb = 64.min(ilaenv(1, name, &opts, m, n, k, -1));
    let nw = if left { n.max(1) } else { m.max(1) };
    let ldt = 65;
    let lwkopt = nw * nb + ldt * nb;
    let lwork = work.get_data().len() as i32;
    let mut nbmin = 2;
    if nb > 1 && nb < k && lwork < lwkopt {
        nb = lwork / (nw + ldt);
        nbmin = 2.max(ilaenv(2, name, &opts, m, n, k, -1));
    }
    if nb < nbmin || nb >= k {
        orm2l(side, trans, m, n, k, a, lda, tau, c, ldc, work)?;
        set_work1(work, lwkopt);
        return Ok(());
    }
    let forward = (left && notran) || (!left && !notran);
    let (i1, i2, i3) = if forward {
        (1, k, nb)
    } else {
        (((k - 1) / nb) * nb + 1, 1, -nb)
    };
    let mut i = i1;
    while (i3 > 0 && i <= i2) || (i3 < 0 && i >= i2) {
        let ib = nb.min(k - i + 1);
        let rows = nq - k + i + ib - 1;
        let v = view2d(a.get_data(), (i as usize - 1) * ldau, ldau, ib);
        let tau_panel = view(tau.get_data(), (i - 1) as usize, ib as usize);
        let mut t = FortranArray::new(
            &vec![T::zero(); (ib * ib) as usize],
            &[ib as usize, ib as usize],
        );
        larft(
            Direct::Backward,
            Storev::Columnwise,
            rows,
            ib,
            &v,
            lda,
            &tau_panel,
            &mut t,
            ib,
        )?;
        let (mi, ni) = if left {
            (m - k + i + ib - 1, n)
        } else {
            (m, n - k + i + ib - 1)
        };
        let ldwork = nw as usize;
        let mut fb_work = FortranArray::new(
            &vec![T::zero(); ldwork * ib as usize],
            &[ldwork, ib as usize],
        );
        let mut cblk = view2d(c.get_data(), 0, ldcu, ni);
        larfb(
            side,
            trans,
            Direct::Backward,
            Storev::Columnwise,
            mi,
            ni,
            ib,
            &v,
            lda,
            &t,
            ib,
            &mut cblk,
            ldc,
            &mut fb_work,
            ldwork as i32,
        )?;
        let len = cblk.get_data().len();
        c.get_data_mut()[..len].copy_from_slice(cblk.get_data());
        i += i3;
    }
    set_work1(work, lwkopt);
    Ok(())
}
