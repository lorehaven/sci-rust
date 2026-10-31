//! Computes the singular value decomposition of a general matrix by the
//! one-sided Jacobi method with preconditioning (`sgesvj`, `dgesvj`).
//!
//! # Purpose
//! `gesvj` computes the SVD `A = U·Σ·Vᵀ` of an `m`-by-`n` matrix (`m >= n`)
//! with high relative accuracy. The matrix is first scaled to avoid
//! overflow, then block Jacobi rotations ([`crate::gsvj0`], [`crate::gsvj1`])
//! are applied until convergence.
//!
//! # Arguments
//! - `joba`: [`MatrixType`] of `A`: `LowerTriangular`, `UpperTriangular` or
//!   `General`.
//! - `jobu`: [`JacobiU`]: compute `U` (in `A`), compute it using the
//!   threshold `ctol = work[0]`, or not at all.
//! - `jobv`: [`JacobiV`]: accumulate `V`, apply the rotations to `V`, or not.
//! - `m`, `n`, `a`, `lda`: The matrix, `m >= n >= 0`.
//! - `sva`: `[out]` the singular values (scaled by `work[0]`).
//! - `mv`, `v`, `ldv`: The rows of `V` and the matrix itself.
//! - `work`: `[in,out]` workspace of at least `max(6, m + n)` entries (see
//!   [`sgesvj_work_size`]); `work[0..6]` return scaling and statistics.
//!
//! # Errors
//! Argument positions follow the reference's `INFO = -k`. The reference
//! returns `INFO = -12` silently for `jobu = C` with `work[0] <= 1`, and
//! `INFO = -4`/`-6` for an overflowing matrix; all are errors here.
//!
//! # Returns
//! `Ok(0)` on success, `Ok(29)` if the sweeps did not converge.

#![allow(
    clippy::assign_op_pattern,
    clippy::bool_to_int_with_if,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cognitive_complexity,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::missing_const_for_fn,
    clippy::needless_late_init,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::suboptimal_flops,
    clippy::too_long_first_doc_paragraph,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::useless_let_if_seq,
    unused_assignments
)]

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::gsvj0::{SweepParams, gsvj0, gsvj0_c, sweeps, sweeps_c};
use crate::gsvj1::{gsvj1, gsvj1_c};
use crate::helpers::jacobi::{
    Ops, lascl_block, lascl_g, lascl_g_col, nrm2_col, scal_col, swap_cols,
};
use crate::helpers::jacobi_c::{CJ, dscal_col_c, nrm2_col_c, swap_cols_c};
use crate::lassq::lassq_slice;
use crate::options::{JacobiU, JacobiV, MatrixType};

/// Minimal workspace length for [`sgesvj`] / [`dgesvj`].
#[must_use]
pub const fn sgesvj_work_size(m: i32, n: i32) -> usize {
    gesvj_lwmin(m, n)
}

/// Minimal workspace length for [`dgesvj`].
#[must_use]
pub const fn dgesvj_work_size(m: i32, n: i32) -> usize {
    gesvj_lwmin(m, n)
}

const fn gesvj_lwmin(m: i32, n: i32) -> usize {
    let minmn = if m < n { m } else { n };
    if minmn <= 0 {
        1
    } else if m + n > 6 {
        (m + n) as usize
    } else {
        6
    }
}

macro_rules! gesvj_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            joba: MatrixType,
            jobu: JacobiU,
            jobv: JacobiV,
            m: i32,
            n: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            sva: &mut FortranArray<$t>,
            mv: i32,
            v: &mut FortranArray<$t>,
            ldv: i32,
            work: &mut FortranArray<$t>,
        ) -> Result<i32> {
            gesvj(
                joba, jobu, jobv, m, n, a.get_data_mut(), lda, sva.get_data_mut(), mv,
                v.get_data_mut(), ldv, work.get_data_mut(),
            )
        }
    };
}

gesvj_wrapper!(
    /// Real Single Precision implementation of gesvj
    sgesvj,
    f32
);
gesvj_wrapper!(
    /// Real Double Precision implementation of gesvj
    dgesvj,
    f64
);

/// The part of `x` from `off` on (empty when `off` is past the end, as for
/// an unreferenced `V`).
fn tail<R>(x: &mut [R], off: usize) -> &mut [R] {
    if off <= x.len() {
        &mut x[off..]
    } else {
        &mut []
    }
}

/// The kernel on flat slices.
pub(crate) fn gesvj<R: Ops>(
    joba: MatrixType,
    jobu: JacobiU,
    jobv: JacobiV,
    m: i32,
    n: i32,
    a: &mut [R],
    lda: i32,
    sva: &mut [R],
    mv: i32,
    v: &mut [R],
    ldv: i32,
    work: &mut [R],
) -> Result<i32> {
    let lsvec = jobu == JacobiU::Compute;
    let uctol = jobu == JacobiU::Control;
    let mut rsvec = jobv == JacobiV::Accumulate;
    let applv = jobv == JacobiV::Apply;
    let upper = joba == MatrixType::UpperTriangular;
    let lower = joba == MatrixType::LowerTriangular;
    let general = joba == MatrixType::General;
    let lwmin = gesvj_lwmin(m, n);
    let bad = |pos, reason| Err(LapackError::invalid_argument(pos, reason));
    if !(upper || lower || general) {
        return bad(1, "JOBA must be lower, upper or general");
    } else if m < 0 {
        return bad(4, "M must be non-negative");
    } else if n < 0 || n > m {
        return bad(5, "N must satisfy 0 <= N <= M");
    } else if lda < m {
        return bad(7, "LDA must be at least M");
    } else if mv < 0 {
        return bad(9, "MV must be non-negative");
    } else if (rsvec && ldv < n) || (applv && ldv < mv) {
        return bad(11, "LDV is too small");
    } else if work.len() < lwmin {
        return bad(13, "WORK is too short");
    }
    if m.min(n) == 0 {
        return Ok(0);
    }
    let (zero, one) = (R::zero(), R::one());
    let (dm, dn) = (R::from(m).unwrap(), R::from(n).unwrap());
    let ctol;
    if uctol {
        if work[0] <= one {
            return bad(12, "WORK(1) must exceed one for JOBU = C");
        }
        ctol = work[0];
    } else if lsvec || rsvec || applv {
        ctol = dm.sqrt();
    } else {
        ctol = dm;
    }
    let epsln = R::eps();
    let sfmin = R::safe_min();
    let big = R::overflow();
    let tol = ctol * epsln;
    if dm * epsln >= one {
        return bad(4, "M is too large for the machine precision");
    }
    let (lduz, ldvz, mu, nu) = (lda as usize, ldv as usize, m as usize, n as usize);
    let mut mvl = 0;
    if rsvec {
        mvl = n;
        // DLASET('A', MVL, N, ZERO, ONE, V, LDV)
        for j in 0..nu {
            for i in 0..mvl as usize {
                v[i + j * ldvz] = if i == j { one } else { zero };
            }
        }
    } else if applv {
        mvl = mv;
    }
    rsvec = rsvec || applv;
    let mvlu = mvl as usize;
    let ac = |c: usize| (c - 1) * lduz;
    let vc = |c: usize| (c - 1) * ldvz;

    // Scale A to avoid overflow, computing the initial column norms.
    let mut skl = one / (dm * dn).sqrt();
    let mut noscale = true;
    let mut goscale = true;
    for p in 1..=nu {
        let (mut aapp, mut aaqq) = (zero, one);
        let (off, len) = if lower {
            ((p - 1) + (p - 1) * lduz, mu - p + 1)
        } else if upper {
            (ac(p), p)
        } else {
            (ac(p), mu)
        };
        lassq_slice(&a[off..off + len], &mut aapp, &mut aaqq);
        if aapp > big {
            return bad(6, "A has an overflowing column norm");
        }
        aaqq = aaqq.sqrt();
        let mut tbig = big;
        if aaqq > one {
            tbig = big / aaqq;
        }
        if aapp < tbig && noscale {
            sva[p - 1] = aapp * aaqq;
        } else {
            noscale = false;
            sva[p - 1] = aapp * (aaqq * skl);
            if goscale {
                goscale = false;
                for q in 1..p {
                    sva[q - 1] = sva[q - 1] * skl;
                }
            }
        }
    }
    if noscale {
        skl = one;
    }
    let mut aapp = zero;
    let mut aaqq = big;
    for p in 0..nu {
        if sva[p] != zero {
            aaqq = aaqq.min(sva[p]);
        }
        aapp = aapp.max(sva[p]);
    }
    let set_stats = |work: &mut [R], w1: R, w2: R| {
        work[0] = w1;
        work[1] = w2;
        for x in &mut work[2..6] {
            *x = zero;
        }
    };
    // Quick return: A is the zero matrix.
    if aapp == zero {
        if lsvec {
            // DLASET('G', M, N, ZERO, ONE, A, LDA)
            for j in 0..nu {
                for i in 0..mu {
                    a[i + j * lduz] = if i == j { one } else { zero };
                }
            }
        }
        set_stats(work, one, zero);
        return Ok(0);
    }
    // Quick return: a column vector.
    if n == 1 {
        if lsvec {
            lascl_g_col(sva[0], skl, mu, a, 0, lda);
        }
        let w2 = if sva[0] >= sfmin { one } else { zero };
        set_stats(work, one / skl, w2);
        return Ok(0);
    }
    // Protect against overflow in the singular values.
    let sn = (sfmin / epsln).sqrt();
    let mut temp1 = (big / dn).sqrt();
    if aapp <= sn || aaqq >= temp1 || (sn <= aaqq && aapp <= temp1) {
        temp1 = big.min(temp1 / aapp);
    } else if aaqq <= sn && aapp <= temp1 {
        temp1 = (sn / aaqq).min(big / (aapp * dn.sqrt()));
    } else if aaqq >= sn && aapp >= temp1 {
        temp1 = (sn / aaqq).max(temp1 / aapp);
    } else if aaqq <= sn && aapp >= temp1 {
        temp1 = (sn / aaqq).min(big / (dn.sqrt() * aapp));
    } else {
        temp1 = one;
    }
    if temp1 != one {
        lascl_g(one, temp1, nu, sva, n);
    }
    skl = temp1 * skl;
    if skl != one {
        lascl_block(joba, one, skl, mu, nu, a, lduz);
        skl = one / skl;
    }

    // Initialise the column scalings and the block parameters.
    let emptsw = (n / 2) * (n - 1 + n % 2);
    for q in 0..nu {
        work[q] = one;
    }
    let kbl = 8.min(n);
    let blskip = kbl * kbl;
    // Preprocessing for a triangular input: rotate the leading blocks first.
    if (lower || upper) && n > 64.max(4 * kbl) {
        let n4 = n / 4;
        let n2 = n / 2;
        let n34 = 3 * n4;
        let q = if applv { 0usize } else { 1 };
        let (wl, ws) = work.split_at_mut(nu);
        let (n4u, n2u, n34u) = (n4 as usize, n2 as usize, n34 as usize);
        let a_at = |r: usize, c: usize| (r - 1) + (c - 1) * lduz;
        let v_at = |r: usize, c: usize| (r - 1) + (c - 1) * ldvz;
        if lower {
            gsvj0(
                jobv,
                m - n34,
                n - n34,
                tail(a, a_at(n34u + 1, n34u + 1)),
                lda,
                &mut wl[n34u..],
                &mut sva[n34u..],
                mvl,
                tail(v, v_at(n34u * q + 1, n34u + 1)),
                ldv,
                epsln,
                sfmin,
                tol,
                2,
                ws,
            )?;
            gsvj0(
                jobv,
                m - n2,
                n34 - n2,
                tail(a, a_at(n2u + 1, n2u + 1)),
                lda,
                &mut wl[n2u..],
                &mut sva[n2u..],
                mvl,
                tail(v, v_at(n2u * q + 1, n2u + 1)),
                ldv,
                epsln,
                sfmin,
                tol,
                2,
                ws,
            )?;
            gsvj1(
                jobv,
                m - n2,
                n - n2,
                n4,
                tail(a, a_at(n2u + 1, n2u + 1)),
                lda,
                &mut wl[n2u..],
                &mut sva[n2u..],
                mvl,
                tail(v, v_at(n2u * q + 1, n2u + 1)),
                ldv,
                epsln,
                sfmin,
                tol,
                1,
                ws,
            )?;
            gsvj0(
                jobv,
                m - n4,
                n2 - n4,
                tail(a, a_at(n4u + 1, n4u + 1)),
                lda,
                &mut wl[n4u..],
                &mut sva[n4u..],
                mvl,
                tail(v, v_at(n4u * q + 1, n4u + 1)),
                ldv,
                epsln,
                sfmin,
                tol,
                1,
                ws,
            )?;
            gsvj0(
                jobv, m, n4, a, lda, wl, sva, mvl, v, ldv, epsln, sfmin, tol, 1, ws,
            )?;
            gsvj1(
                jobv, m, n2, n4, a, lda, wl, sva, mvl, v, ldv, epsln, sfmin, tol, 1, ws,
            )?;
        } else {
            gsvj0(
                jobv, n4, n4, a, lda, wl, sva, mvl, v, ldv, epsln, sfmin, tol, 2, ws,
            )?;
            gsvj0(
                jobv,
                n2,
                n4,
                tail(a, a_at(1, n4u + 1)),
                lda,
                &mut wl[n4u..],
                &mut sva[n4u..],
                mvl,
                tail(v, v_at(n4u * q + 1, n4u + 1)),
                ldv,
                epsln,
                sfmin,
                tol,
                1,
                ws,
            )?;
            gsvj1(
                jobv, n2, n2, n4, a, lda, wl, sva, mvl, v, ldv, epsln, sfmin, tol, 1, ws,
            )?;
            gsvj0(
                jobv,
                n2 + n4,
                n4,
                tail(a, a_at(1, n2u + 1)),
                lda,
                &mut wl[n2u..],
                &mut sva[n2u..],
                mvl,
                tail(v, v_at(n2u * q + 1, n2u + 1)),
                ldv,
                epsln,
                sfmin,
                tol,
                1,
                ws,
            )?;
        }
    }

    // The main Jacobi sweeps.
    let outcome = {
        let (wd, ws) = work.split_at_mut(nu);
        sweeps(
            &SweepParams {
                m,
                n,
                lda,
                ldv,
                mvl,
                rsvec,
                eps: epsln,
                sfmin,
                tol,
                big,
                nsweep: 30,
                emptsw,
                swband: 3,
                blskip,
                conv: dn.sqrt(),
            },
            a,
            wd,
            sva,
            v,
            ws,
        )
    };
    let info = if outcome.converged { 0 } else { 30 - 1 };
    let (mxaapq, mxsinj, sweep) = (outcome.mxaapq, outcome.mxsinj, outcome.sweep);

    // Sort the singular values and count the nonzero ones.
    let mut n2 = 0i32;
    let mut n4 = 0i32;
    for p in 1..nu {
        let q = crate::gsvj0::idamax_slice(&sva[(p - 1)..nu]) as usize + p - 1;
        if p != q {
            sva.swap(p - 1, q - 1);
            work.swap(p - 1, q - 1);
            swap_cols(a, mu, ac(p), ac(q));
            if rsvec {
                swap_cols(v, mvlu, vc(p), vc(q));
            }
        }
        if sva[p - 1] != zero {
            n4 += 1;
            if sva[p - 1] * skl > sfmin {
                n2 += 1;
            }
        }
    }
    if sva[nu - 1] != zero {
        n4 += 1;
        if sva[nu - 1] * skl > sfmin {
            n2 += 1;
        }
    }
    // Normalise the left singular vectors.
    if lsvec || uctol {
        for p in 1..=n2 as usize {
            let mut t = one;
            if sva[p - 1] > zero {
                t = one / sva[p - 1];
            }
            scal_col(a, mu, work[p - 1] * t, ac(p));
        }
    }
    // Scale or normalise the right singular vectors.
    if rsvec {
        if applv {
            for p in 1..=nu {
                scal_col(v, mvlu, work[p - 1], vc(p));
            }
        } else {
            for p in 1..=nu {
                let t = one / nrm2_col(v, mvlu, vc(p));
                scal_col(v, mvlu, t, vc(p));
            }
        }
    }
    // Undo scaling, if necessary (and possible).
    noscale = false;
    if skl > one {
        if sva[0] < big / skl {
            noscale = true;
        }
    } else if skl < one && sva[(n2.max(1) - 1) as usize] > sfmin / skl {
        noscale = true;
    }
    if noscale {
        for p in 0..nu {
            sva[p] = skl * sva[p];
        }
        skl = one;
    }
    work[0] = skl;
    work[1] = R::from(n4).unwrap();
    work[2] = R::from(n2).unwrap();
    work[3] = R::from(sweep).unwrap();
    work[4] = mxaapq;
    work[5] = mxsinj;
    Ok(info)
}

/// Minimal complex and real workspace lengths for [`cgesvj`] / [`zgesvj`].
#[must_use]
pub const fn cgesvj_work_size(m: i32, n: i32) -> (usize, usize) {
    gesvj_c_lwmin(m, n)
}

/// Minimal complex and real workspace lengths for [`zgesvj`].
#[must_use]
pub const fn zgesvj_work_size(m: i32, n: i32) -> (usize, usize) {
    gesvj_c_lwmin(m, n)
}

const fn gesvj_c_lwmin(m: i32, n: i32) -> (usize, usize) {
    let minmn = if m < n { m } else { n };
    if minmn <= 0 {
        (1, 1)
    } else {
        ((m + n) as usize, if n > 6 { n as usize } else { 6 })
    }
}

macro_rules! gesvj_complex_wrapper {
    ($(#[$doc:meta])* $name:ident, $r:ty, $inv:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            joba: MatrixType,
            jobu: JacobiU,
            jobv: JacobiV,
            m: i32,
            n: i32,
            a: &mut FortranArray<num_core::complex::Complex<$r>>,
            lda: i32,
            sva: &mut FortranArray<$r>,
            mv: i32,
            v: &mut FortranArray<num_core::complex::Complex<$r>>,
            ldv: i32,
            cwork: &mut FortranArray<num_core::complex::Complex<$r>>,
            rwork: &mut FortranArray<$r>,
        ) -> Result<i32> {
            gesvj_c(
                joba, jobu, jobv, m, n, a.get_data_mut(), lda, sva.get_data_mut(), mv,
                v.get_data_mut(), ldv, cwork.get_data_mut(), rwork.get_data_mut(), $inv,
            )
        }
    };
}

gesvj_complex_wrapper!(
    /// Complex Single Precision implementation of gesvj
    cgesvj,
    f32,
    true
);
gesvj_complex_wrapper!(
    /// Complex Double Precision implementation of gesvj
    zgesvj,
    f64,
    false
);

/// The complex kernel on flat slices.
pub(crate) fn gesvj_c<R: Ops, T: CJ + Scalar<Real = R>>(
    joba: MatrixType,
    jobu: JacobiU,
    jobv: JacobiV,
    m: i32,
    n: i32,
    a: &mut [T],
    lda: i32,
    sva: &mut [R],
    mv: i32,
    v: &mut [T],
    ldv: i32,
    cwork: &mut [T],
    rwork: &mut [R],
    big_from_sfmin: bool,
) -> Result<i32> {
    let lsvec = jobu == JacobiU::Compute;
    let uctol = jobu == JacobiU::Control;
    let mut rsvec = jobv == JacobiV::Accumulate;
    let applv = jobv == JacobiV::Apply;
    let upper = joba == MatrixType::UpperTriangular;
    let lower = joba == MatrixType::LowerTriangular;
    let general = joba == MatrixType::General;
    let (lwmin, lrwmin) = gesvj_c_lwmin(m, n);
    let bad = |pos, reason| Err(LapackError::invalid_argument(pos, reason));
    if !(upper || lower || general) {
        return bad(1, "JOBA must be lower, upper or general");
    } else if m < 0 {
        return bad(4, "M must be non-negative");
    } else if n < 0 || n > m {
        return bad(5, "N must satisfy 0 <= N <= M");
    } else if lda < m {
        return bad(7, "LDA must be at least M");
    } else if mv < 0 {
        return bad(9, "MV must be non-negative");
    } else if (rsvec && ldv < n) || (applv && ldv < mv) {
        return bad(11, "LDV is too small");
    } else if cwork.len() < lwmin {
        return bad(13, "CWORK is too short (INFO -13)");
    } else if rwork.len() < lrwmin {
        return bad(15, "RWORK is too short (INFO -15)");
    }
    if m.min(n) == 0 {
        return Ok(0);
    }
    let (zero, one) = (R::zero(), R::one());
    let (dm, dn) = (R::from(m).unwrap(), R::from(n).unwrap());
    let ctol;
    if uctol {
        if rwork[0] <= one {
            return bad(12, "RWORK(1) must exceed one for JOBU = C");
        }
        ctol = rwork[0];
    } else if lsvec || rsvec || applv {
        ctol = dm.sqrt();
    } else {
        ctol = dm;
    }
    let epsln = R::eps();
    let sfmin = R::safe_min();
    // `cgesvj` takes BIG = 1/SFMIN; `zgesvj` takes DLAMCH('Overflow').
    let big = if big_from_sfmin {
        one / sfmin
    } else {
        R::overflow()
    };
    let tol = ctol * epsln;
    if dm * epsln >= one {
        return bad(4, "M is too large for the machine precision");
    }
    let (lduz, ldvz, mu, nu) = (lda as usize, ldv as usize, m as usize, n as usize);
    let (cone, czero) = (T::one(), T::zero());
    let mut mvl = 0;
    if rsvec {
        mvl = n;
        for j in 0..nu {
            for i in 0..mvl as usize {
                v[i + j * ldvz] = if i == j { cone } else { czero };
            }
        }
    } else if applv {
        mvl = mv;
    }
    rsvec = rsvec || applv;
    let mvlu = mvl as usize;
    let ac = |c: usize| (c - 1) * lduz;
    let vc = |c: usize| (c - 1) * ldvz;

    // Scale A to avoid overflow, computing the initial column norms.
    let mut skl = one / (dm * dn).sqrt();
    let mut noscale = true;
    let mut goscale = true;
    for p in 1..=nu {
        let (mut aapp, mut aaqq) = (zero, one);
        let (off, len) = if lower {
            ((p - 1) + (p - 1) * lduz, mu - p + 1)
        } else if upper {
            (ac(p), p)
        } else {
            (ac(p), mu)
        };
        T::lassq(&a[off..off + len], &mut aapp, &mut aaqq);
        if aapp > big {
            return bad(6, "A has an overflowing column norm");
        }
        aaqq = aaqq.sqrt();
        let mut tbig = big;
        if aaqq > one {
            tbig = big / aaqq;
        }
        if aapp < tbig && noscale {
            sva[p - 1] = aapp * aaqq;
        } else {
            noscale = false;
            sva[p - 1] = aapp * (aaqq * skl);
            if goscale {
                goscale = false;
                for q in 1..p {
                    sva[q - 1] = sva[q - 1] * skl;
                }
            }
        }
    }
    if noscale {
        skl = one;
    }
    let mut aapp = zero;
    let mut aaqq = big;
    for p in 0..nu {
        if sva[p] != zero {
            aaqq = aaqq.min(sva[p]);
        }
        aapp = aapp.max(sva[p]);
    }
    let set_stats = |rwork: &mut [R], w1: R, w2: R| {
        rwork[0] = w1;
        rwork[1] = w2;
        for x in &mut rwork[2..6] {
            *x = zero;
        }
    };
    if aapp == zero {
        if lsvec {
            for j in 0..nu {
                for i in 0..mu {
                    a[i + j * lduz] = if i == j { cone } else { czero };
                }
            }
        }
        set_stats(rwork, one, zero);
        return Ok(0);
    }
    if n == 1 {
        if lsvec {
            T::lascl_g(sva[0], skl, mu, 1, &mut a[..mu]);
        }
        let w2 = if sva[0] >= sfmin { one } else { zero };
        set_stats(rwork, one / skl, w2);
        return Ok(0);
    }
    let sn = (sfmin / epsln).sqrt();
    let mut temp1 = (big / dn).sqrt();
    if aapp <= sn || aaqq >= temp1 || (sn <= aaqq && aapp <= temp1) {
        temp1 = big.min(temp1 / aapp);
    } else if aaqq <= sn && aapp <= temp1 {
        temp1 = (sn / aaqq).min(big / (aapp * dn.sqrt()));
    } else if aaqq >= sn && aapp >= temp1 {
        temp1 = (sn / aaqq).max(temp1 / aapp);
    } else if aaqq <= sn && aapp >= temp1 {
        temp1 = (sn / aaqq).min(big / (dn.sqrt() * aapp));
    } else {
        temp1 = one;
    }
    if temp1 != one {
        lascl_g(one, temp1, nu, sva, n);
    }
    skl = temp1 * skl;
    if skl != one {
        T::lascl_kind(joba, one, skl, mu, nu, a, lduz);
        skl = one / skl;
    }

    let emptsw = (n / 2) * (n - 1 + n % 2);
    for q in 0..nu {
        cwork[q] = cone;
    }
    let kbl = 8.min(n);
    let blskip = kbl * kbl;
    if (lower || upper) && n > 64.max(4 * kbl) {
        let n4 = n / 4;
        let n2 = n / 2;
        let n34 = 3 * n4;
        let q = if applv { 0usize } else { 1 };
        let (wl, ws) = cwork.split_at_mut(nu);
        let (n4u, n2u, n34u) = (n4 as usize, n2 as usize, n34 as usize);
        let a_at = |r: usize, c: usize| (r - 1) + (c - 1) * lduz;
        let v_at = |r: usize, c: usize| (r - 1) + (c - 1) * ldvz;
        if lower {
            gsvj0_c(
                jobv,
                m - n34,
                n - n34,
                tail(a, a_at(n34u + 1, n34u + 1)),
                lda,
                &mut wl[n34u..],
                &mut sva[n34u..],
                mvl,
                tail(v, v_at(n34u * q + 1, n34u + 1)),
                ldv,
                epsln,
                sfmin,
                tol,
                2,
                ws,
            )?;
            gsvj0_c(
                jobv,
                m - n2,
                n34 - n2,
                tail(a, a_at(n2u + 1, n2u + 1)),
                lda,
                &mut wl[n2u..],
                &mut sva[n2u..],
                mvl,
                tail(v, v_at(n2u * q + 1, n2u + 1)),
                ldv,
                epsln,
                sfmin,
                tol,
                2,
                ws,
            )?;
            gsvj1_c(
                jobv,
                m - n2,
                n - n2,
                n4,
                tail(a, a_at(n2u + 1, n2u + 1)),
                lda,
                &mut wl[n2u..],
                &mut sva[n2u..],
                mvl,
                tail(v, v_at(n2u * q + 1, n2u + 1)),
                ldv,
                epsln,
                sfmin,
                tol,
                1,
                ws,
            )?;
            gsvj0_c(
                jobv,
                m - n4,
                n2 - n4,
                tail(a, a_at(n4u + 1, n4u + 1)),
                lda,
                &mut wl[n4u..],
                &mut sva[n4u..],
                mvl,
                tail(v, v_at(n4u * q + 1, n4u + 1)),
                ldv,
                epsln,
                sfmin,
                tol,
                1,
                ws,
            )?;
            gsvj0_c(
                jobv, m, n4, a, lda, wl, sva, mvl, v, ldv, epsln, sfmin, tol, 1, ws,
            )?;
            gsvj1_c(
                jobv, m, n2, n4, a, lda, wl, sva, mvl, v, ldv, epsln, sfmin, tol, 1, ws,
            )?;
        } else {
            gsvj0_c(
                jobv, n4, n4, a, lda, wl, sva, mvl, v, ldv, epsln, sfmin, tol, 2, ws,
            )?;
            gsvj0_c(
                jobv,
                n2,
                n4,
                tail(a, a_at(1, n4u + 1)),
                lda,
                &mut wl[n4u..],
                &mut sva[n4u..],
                mvl,
                tail(v, v_at(n4u * q + 1, n4u + 1)),
                ldv,
                epsln,
                sfmin,
                tol,
                1,
                ws,
            )?;
            gsvj1_c(
                jobv, n2, n2, n4, a, lda, wl, sva, mvl, v, ldv, epsln, sfmin, tol, 1, ws,
            )?;
            gsvj0_c(
                jobv,
                n2 + n4,
                n4,
                tail(a, a_at(1, n2u + 1)),
                lda,
                &mut wl[n2u..],
                &mut sva[n2u..],
                mvl,
                tail(v, v_at(n2u * q + 1, n2u + 1)),
                ldv,
                epsln,
                sfmin,
                tol,
                1,
                ws,
            )?;
        }
    }

    let outcome = {
        let (wd, ws) = cwork.split_at_mut(nu);
        sweeps_c(
            &SweepParams {
                m,
                n,
                lda,
                ldv,
                mvl,
                rsvec,
                eps: epsln,
                sfmin,
                tol,
                big,
                nsweep: 30,
                emptsw,
                swband: 3,
                blskip,
                conv: dn.sqrt(),
            },
            a,
            wd,
            sva,
            v,
            ws,
        )
    };
    let info = if outcome.converged { 0 } else { 30 - 1 };
    let (mxaapq, mxsinj, sweep) = (outcome.mxaapq, outcome.mxsinj, outcome.sweep);

    // Sort the singular values and count the nonzero ones (D is not permuted).
    let mut n2 = 0i32;
    let mut n4 = 0i32;
    for p in 1..nu {
        let q = crate::gsvj0::idamax_slice(&sva[(p - 1)..nu]) as usize + p - 1;
        if p != q {
            sva.swap(p - 1, q - 1);
            swap_cols_c(a, mu, ac(p), ac(q));
            if rsvec {
                swap_cols_c(v, mvlu, vc(p), vc(q));
            }
        }
        if sva[p - 1] != zero {
            n4 += 1;
            if sva[p - 1] * skl > sfmin {
                n2 += 1;
            }
        }
    }
    if sva[nu - 1] != zero {
        n4 += 1;
        if sva[nu - 1] * skl > sfmin {
            n2 += 1;
        }
    }
    // Normalise the left singular vectors.
    if lsvec || uctol {
        for p in 1..=n4 as usize {
            let mut t = one;
            if sva[p - 1] > zero {
                t = sva[p - 1];
            }
            T::lascl_g(t, one, mu, 1, &mut a[ac(p)..ac(p) + mu]);
        }
    }
    // Normalise the right singular vectors.
    if rsvec {
        for p in 1..=nu {
            let t = one / nrm2_col_c(v, mvlu, vc(p));
            dscal_col_c(v, mvlu, t, vc(p));
        }
    }
    noscale = false;
    if skl > one {
        if sva[0] < big / skl {
            noscale = true;
        }
    } else if skl < one && sva[(n2.max(1) - 1) as usize] > sfmin / skl {
        noscale = true;
    }
    if noscale {
        for p in 0..nu {
            sva[p] = skl * sva[p];
        }
        skl = one;
    }
    rwork[0] = skl;
    rwork[1] = R::from(n4).unwrap();
    rwork[2] = R::from(n2).unwrap();
    rwork[3] = R::from(sweep).unwrap();
    rwork[4] = mxaapq;
    rwork[5] = mxsinj;
    Ok(info)
}
