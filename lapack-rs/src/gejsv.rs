//! Computes the singular value decomposition of a general matrix with
//! high relative accuracy, preconditioned Jacobi (`sgejsv`, `dgejsv`).
//!
//! # Purpose
//! `gejsv` computes the SVD `A = U·Σ·Vᵀ` of an `m`-by-`n` matrix (`m >= n`).
//! It preconditions with a rank revealing QR factorization with column
//! pivoting ([`crate::geqp3`]) and, optionally, a second QR/LQ step, then runs
//! the one-sided Jacobi SVD ([`crate::gesvj`]) on a triangular factor. With the
//! right options the computed singular values and vectors are accurate to
//! high relative precision.
//!
//! # Arguments
//! - `joba`: [`JsvAccuracy`]; `jobu`: [`JsvLeft`]; `jobv`: [`JsvRight`];
//!   `jobr`: [`JsvRange`]; `transpose`: allow `gejsv` to factor `Aᵀ` instead
//!   when that is more accurate (square `A` only); `perturb`: allow a small
//!   perturbation of the triangular factor to avoid (de)normalized numbers.
//! - `m`, `n`, `a`, `lda`: The matrix, `m >= n >= 0`; destroyed.
//! - `sva`: `[out]` the singular values (scaled by `work(1)/work(2)`).
//! - `u`, `ldu`, `v`, `ldv`: The singular vectors, as requested.
//! - `work`: Workspace; its length is `LWORK` (see [`sgejsv_work_size`]).
//!   `work(1..7)` return the scaling, condition and entropy information.
//! - `iwork`: Integer workspace of at least `max(3, m + 3n)`;
//!   `iwork(1..3)` return the numerical rank, the rank by singular values and
//!   a warning flag.
//!
//! # Errors
//! Positions follow the reference's `INFO = -k` numbering (`-9` when `A`
//! contains a non-finite column, `-17` for a short `work`).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(k)` with `k > 0` if the Jacobi iteration inside did
//! not converge (`k - 1` is then the sweep limit).

#![allow(
    clippy::assign_op_pattern,
    clippy::branches_sharing_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cognitive_complexity,
    clippy::collapsible_else_if,
    clippy::float_cmp,
    clippy::fn_params_excessive_bools,
    clippy::if_not_else,
    clippy::if_same_then_else,
    clippy::items_after_statements,
    clippy::manual_swap,
    clippy::many_single_char_names,
    clippy::missing_const_for_fn,
    clippy::needless_range_loop,
    clippy::nonminimal_bool,
    clippy::similar_names,
    clippy::suboptimal_flops,
    clippy::too_long_first_doc_paragraph,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::useless_let_if_seq,
    unused_assignments
)]

use crate::helpers::GfMaxMin;
use fortran_array::prelude::*;

use crate::blas::trsm::trsm;
use crate::error::{LapackError, Result};
use crate::gesvj::gesvj;
use crate::helpers::blocks::{block, put_block};
use crate::helpers::jacobi::{Ops, lascl_block, lascl_g};
use crate::helpers::jacobi_c::CJ;
use crate::helpers::jsv::{
    Jsv, copy_inplace, copy_strided, dscal_strided, idamax_strided, lacpy, laset, lassq_strided,
    nrm2_strided, scal_strided,
};
use crate::options::{
    Diag, JacobiU, JacobiV, JsvAccuracy, JsvLeft, JsvRange, JsvRight, MatrixType, Side, Trans, Uplo,
};

/// Minimal `work` and `iwork` lengths for [`sgejsv`] / [`dgejsv`] with the
/// given options.
#[must_use]
pub fn sgejsv_work_size(
    joba: JsvAccuracy,
    jobu: JsvLeft,
    jobv: JsvRight,
    m: i32,
    n: i32,
) -> (usize, usize) {
    work_size(joba, jobu, jobv, m, n)
}

/// See [`sgejsv_work_size`].
#[must_use]
pub fn dgejsv_work_size(
    joba: JsvAccuracy,
    jobu: JsvLeft,
    jobv: JsvRight,
    m: i32,
    n: i32,
) -> (usize, usize) {
    work_size(joba, jobu, jobv, m, n)
}

fn flags(joba: JsvAccuracy, jobu: JsvLeft, jobv: JsvRight) -> (bool, bool, bool, bool) {
    let lsvec = matches!(jobu, JsvLeft::Thin | JsvLeft::Full);
    let jracc = jobv == JsvRight::Jacobi;
    let rsvec = matches!(jobv, JsvRight::Vectors | JsvRight::Jacobi);
    let errest = matches!(joba, JsvAccuracy::Estimate | JsvAccuracy::EstimatePivot);
    (lsvec, jracc, rsvec, errest)
}

fn min_lwork(lsvec: bool, rsvec: bool, jracc: bool, errest: bool, m: i32, n: i32) -> i32 {
    if !(lsvec || rsvec || errest) {
        7.max(4 * n + 1).max(2 * m + n)
    } else if !(lsvec || rsvec) && errest {
        7.max(4 * n + n * n).max(2 * m + n)
    } else if lsvec && !rsvec {
        7.max(2 * m + n).max(4 * n + 1)
    } else if rsvec && !lsvec {
        7.max(2 * m + n).max(4 * n + 1)
    } else if !jracc {
        (2 * m + n).max(6 * n + 2 * n * n)
    } else {
        (2 * m + n).max(4 * n + n * n).max(2 * n + n * n + 6)
    }
}

fn work_size(joba: JsvAccuracy, jobu: JsvLeft, jobv: JsvRight, m: i32, n: i32) -> (usize, usize) {
    let (lsvec, jracc, rsvec, errest) = flags(joba, jobu, jobv);
    (
        min_lwork(lsvec, rsvec, jracc, errest, m, n) as usize,
        3.max(m + 3 * n) as usize,
    )
}

macro_rules! gejsv_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            joba: JsvAccuracy,
            jobu: JsvLeft,
            jobv: JsvRight,
            jobr: JsvRange,
            transpose: bool,
            perturb: bool,
            m: i32,
            n: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            sva: &mut FortranArray<$t>,
            u: &mut FortranArray<$t>,
            ldu: i32,
            v: &mut FortranArray<$t>,
            ldv: i32,
            work: &mut FortranArray<$t>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            gejsv(
                joba, jobu, jobv, jobr, transpose, perturb, m, n, a.get_data_mut(), lda,
                sva.get_data_mut(), u.get_data_mut(), ldu, v.get_data_mut(), ldv,
                work.get_data_mut(), iwork.get_data_mut(),
            )
        }
    };
}

gejsv_wrapper!(
    /// Real Single Precision implementation of gejsv
    sgejsv,
    f32
);
gejsv_wrapper!(
    /// Real Double Precision implementation of gejsv
    dgejsv,
    f64
);

fn invalid(pos: i32, reason: &'static str) -> LapackError {
    LapackError::invalid_argument(pos, reason)
}

/// `DLASWP(n, A, lda, 1, m-1, IPIV, incx)` on a window of `a`.
fn laswp_w<R: Copy>(n: usize, a: &mut [R], lda: usize, m: usize, ipiv: &[i32], forward: bool) {
    // Rows 1..m-1 exchanged with IPIV(i) in order (forward) or reverse order.
    let k2 = m - 1;
    let order: Vec<usize> = if forward {
        (1..=k2).collect()
    } else {
        (1..=k2).rev().collect()
    };
    for i in order {
        let ip = ipiv[i - 1] as usize;
        if ip != i {
            for c in 0..n {
                a.swap((i - 1) + c * lda, (ip - 1) + c * lda);
            }
        }
    }
}

#[allow(clippy::float_cmp)]
pub(crate) fn gejsv<R>(
    joba: JsvAccuracy,
    jobu: JsvLeft,
    jobv: JsvRight,
    jobr: JsvRange,
    transpose: bool,
    perturb: bool,
    m: i32,
    n: i32,
    a: &mut [R],
    lda: i32,
    sva: &mut [R],
    u: &mut [R],
    ldu: i32,
    v: &mut [R],
    ldv: i32,
    work: &mut [R],
    iwork: &mut [i32],
) -> Result<i32>
where
    R: Ops + Jsv + Scalar<Real = R>,
{
    let lwork = work.len() as i32;
    let (lsvec0, jracc0, rsvec0, errest) = flags(joba, jobu, jobv);
    let mut lsvec = lsvec0;
    let mut jracc = jracc0;
    let mut rsvec = rsvec0;
    let mut rowpiv = matches!(joba, JsvAccuracy::RowPivot | JsvAccuracy::EstimatePivot);
    let mut l2rank = joba == JsvAccuracy::RankRevealing;
    let l2aber = joba == JsvAccuracy::Aggressive;
    let mut l2tran = transpose;
    let mut l2kill = jobr == JsvRange::Kill;
    let mut l2pert = perturb;

    if jracc && !lsvec {
        return Err(invalid(3, "JOBV = J requires JOBU = U or F"));
    } else if m < 0 {
        return Err(invalid(7, "M must be non-negative"));
    } else if n < 0 || n > m {
        return Err(invalid(8, "N must satisfy 0 <= N <= M"));
    } else if lda < m {
        return Err(invalid(10, "LDA must be at least M"));
    } else if lsvec && ldu < m {
        return Err(invalid(13, "LDU must be at least M"));
    } else if rsvec && ldv < n {
        return Err(invalid(15, "LDV must be at least N"));
    } else if lwork < min_lwork(lsvec, rsvec, jracc, errest, m, n) {
        return Err(invalid(17, "WORK is too short"));
    }
    let (zero, one) = (R::zero(), R::one());
    if m == 0 || n == 0 {
        for x in &mut iwork[..3] {
            *x = 0;
        }
        for x in &mut work[..7] {
            *x = zero;
        }
        return Ok(0);
    }
    let (mu, nu) = (m as usize, n as usize);
    let (lda_u, ldu_u, ldv_u) = (lda as usize, ldu as usize, ldv as usize);
    let ai = |i: usize, j: usize| (i - 1) + (j - 1) * lda_u;
    let ui = |i: usize, j: usize| (i - 1) + (j - 1) * ldu_u;
    let vi = |i: usize, j: usize| (i - 1) + (j - 1) * ldv_u;
    let mut n1 = 0usize;
    if lsvec {
        n1 = nu;
        if jobu == JsvLeft::Full {
            n1 = mu;
        }
    }
    let epsln = R::eps();
    let sfmin = R::safe_min();
    let small = sfmin / epsln;
    let big = R::overflow();
    let mut scalem = one / (R::from(m).unwrap() * R::from(n).unwrap()).sqrt();
    let mut noscal = true;
    let mut goscal = true;
    for p in 1..=nu {
        let (mut aapp, mut aaqq) = (zero, one);
        lassq_strided::<R>(mu, a, ai(1, p), 1, &mut aapp, &mut aaqq);
        if aapp > big {
            return Err(invalid(9, "A contains a column with overflowing norm"));
        }
        aaqq = aaqq.sqrt();
        let mut tbig = big;
        if aaqq > one {
            tbig = big / aaqq;
        }
        if aapp < tbig && noscal {
            sva[p - 1] = aapp * aaqq;
        } else {
            noscal = false;
            sva[p - 1] = aapp * (aaqq * scalem);
            if goscal {
                goscal = false;
                scal_strided(p - 1, scalem, sva, 0, 1);
            }
        }
    }
    if noscal {
        scalem = one;
    }
    let mut aapp = zero;
    let mut aaqq = big;
    for p in 0..nu {
        aapp = aapp.max(sva[p]);
        if sva[p] != zero {
            aaqq = aaqq.min(sva[p]);
        }
    }
    // Quick return: A is the zero matrix.
    if aapp == zero {
        if lsvec {
            laset('G', mu, n1, zero, one, u, 0, ldu_u);
        }
        if rsvec {
            laset('G', nu, nu, zero, one, v, 0, ldv_u);
        }
        work[0] = one;
        work[1] = one;
        if errest {
            work[2] = one;
        }
        if lsvec && rsvec {
            work[3] = one;
            work[4] = one;
        }
        if l2tran {
            work[5] = zero;
            work[6] = zero;
        }
        iwork[0] = 0;
        iwork[1] = 0;
        iwork[2] = 0;
        return Ok(0);
    }
    let mut warning = 0;
    if aaqq <= sfmin {
        l2rank = true;
        l2kill = true;
        warning = 1;
    }
    // Quick return for n = 1.
    if nu == 1 {
        if lsvec {
            lascl_g(sva[0], scalem, mu, &mut a[..mu], lda);
            lacpy('A', mu, 1, a, 0, lda_u, u, 0, ldu_u);
            if n1 != nu {
                {
                    let (tau, wk) = work.split_at_mut(nu);
                    R::geqrf(m, n, u, ldu, tau, wk)?;
                    let tau_c = tau.to_vec();
                    R::orgqr(m, n1 as i32, 1, u, ldu, &tau_c, wk)?;
                }
                copy_strided(mu, a, 0, 1, u, 0, 1);
            }
        }
        if rsvec {
            v[0] = one;
        }
        let mut tbig = big;
        if scalem == zero {
            scalem = one;
        }
        if scalem < one {
            tbig = big * scalem;
        }
        if sva[0] < tbig {
            sva[0] = sva[0] / scalem;
            scalem = one;
        }
        work[0] = one / scalem;
        work[1] = one;
        if sva[0] != zero {
            iwork[0] = 1;
            iwork[1] = i32::from((sva[0] / scalem) >= sfmin);
        } else {
            iwork[0] = 0;
            iwork[1] = 0;
        }
        iwork[2] = 0;
        if errest {
            work[2] = one;
        }
        if lsvec && rsvec {
            work[3] = one;
            work[4] = one;
        }
        if l2tran {
            work[5] = zero;
            work[6] = zero;
        }
        return Ok(0);
    }
    let mut transp = false;
    l2tran = l2tran && (m == n);
    let mut aatmax = -one;
    let mut aatmin = big;
    if rowpiv || l2tran {
        // Compute the row norms, needed to determine row pivoting sequence
        // (in the case of heavily row weighted A, row pivoting is strongly
        // advised) and to collect information needed to compare the
        // structures of A and A^t.
        if l2tran {
            for p in 1..=mu {
                let (mut xsc, mut temp1) = (zero, one);
                lassq_strided::<R>(nu, a, ai(p, 1), lda_u, &mut xsc, &mut temp1);
                work[mu + nu + p - 1] = xsc * scalem;
                work[nu + p - 1] = xsc * (scalem * temp1.sqrt());
                aatmax = aatmax.max(work[nu + p - 1]);
                if work[nu + p - 1] != zero {
                    aatmin = aatmin.min(work[nu + p - 1]);
                }
            }
        } else {
            for p in 1..=mu {
                let ix = idamax_strided::<R>(nu, a, ai(p, 1), lda_u);
                work[mu + nu + p - 1] = scalem * a[ai(p, ix)].abs();
                aatmax = aatmax.max(work[mu + nu + p - 1]);
                aatmin = aatmin.min(work[mu + nu + p - 1]);
            }
        }
    }
    let mut entra = zero;
    let mut entrat = zero;
    if l2tran {
        // Decide whether to work on A or A^t from the entropy of the squared
        // singular value and row norm distributions.
        let (mut xsc, mut temp1) = (zero, one);
        lassq_strided::<R>(nu, sva, 0, 1, &mut xsc, &mut temp1);
        temp1 = one / temp1;
        entra = zero;
        for p in 1..=nu {
            let q = sva[p - 1] / xsc;
            let big1 = (q * q) * temp1;
            if big1 != zero {
                entra = entra + big1 * big1.ln();
            }
        }
        entra = -entra / R::from(n).unwrap().ln();
        entrat = zero;
        for p in (nu + 1)..=(nu + mu) {
            let q = work[p - 1] / xsc;
            let big1 = (q * q) * temp1;
            if big1 != zero {
                entrat = entrat + big1 * big1.ln();
            }
        }
        entrat = -entrat / R::from(m).unwrap().ln();
        transp = entrat < entra;
        if transp {
            for p in 1..nu {
                for q in (p + 1)..=nu {
                    let t = a[ai(q, p)];
                    a[ai(q, p)] = a[ai(p, q)];
                    a[ai(p, q)] = t;
                }
            }
            for p in 1..=nu {
                work[mu + nu + p - 1] = sva[p - 1];
                sva[p - 1] = work[nu + p - 1];
            }
            let t = aapp;
            aapp = aatmax;
            aatmax = t;
            let t = aaqq;
            aaqq = aatmin;
            aatmin = t;
            let kill = lsvec;
            lsvec = rsvec;
            rsvec = kill;
            if lsvec {
                n1 = nu;
            }
            rowpiv = true;
        }
    }
    // Scale the matrix to avoid overflow in the QR factorization.
    let big1 = big.sqrt();
    let mut temp1 = (big / R::from(n).unwrap()).sqrt();
    lascl_g(aapp, temp1, nu, sva, n);
    if aaqq > (aapp * sfmin) {
        aaqq = (aaqq / aapp) * temp1;
    } else {
        aaqq = (aaqq * temp1) / aapp;
    }
    temp1 = temp1 * scalem;
    lascl_block(MatrixType::General, aapp, temp1, mu, nu, a, lda_u);
    // To undo scaling at the end of the run.
    let mut uscal1 = temp1;
    let mut uscal2 = aapp;
    let mut xsc;
    if l2kill {
        xsc = sfmin.sqrt();
    } else {
        xsc = small;
        if aaqq < sfmin.sqrt() && lsvec && rsvec {
            jracc = true;
        }
    }
    if aaqq < xsc {
        for p in 1..=nu {
            if sva[p - 1] < xsc {
                laset('A', mu, 1, zero, zero, a, ai(1, p), lda_u);
                sva[p - 1] = zero;
            }
        }
    }
    // Preconditioning using QR factorization with pivoting.
    if rowpiv {
        // Optional row permutation (Bjoerck row pivoting).
        for p in 1..mu {
            let q = idamax_strided::<R>(mu - p + 1, work, mu + nu + p - 1, 1) + p - 1;
            iwork[2 * nu + p - 1] = q as i32;
            if p != q {
                work.swap(mu + nu + p - 1, mu + nu + q - 1);
            }
        }
        let ip: Vec<i32> = iwork[2 * nu..2 * nu + mu - 1].to_vec();
        laswp_w(nu, a, lda_u, mu, &ip, true);
    }
    // End of the preparation phase (scaling, optional sorting and
    // transposing, optional flushing of small columns).
    //
    // Preconditioning: QR factorization with pivoting.
    for p in 0..nu {
        iwork[p] = 0;
    }
    {
        let (tau, wk) = work.split_at_mut(nu);
        R::geqp3(m, n, a, lda, &mut iwork[..nu], tau, wk, &mut [])?;
    }
    // The upper triangular matrix R of the factorization is analysed to
    // determine the numerical rank NR.
    let mut nr = 1usize;
    if l2aber {
        // Aggressive: stop at the first small diagonal entry.
        let temp1 = R::from(n).unwrap().sqrt() * epsln;
        for p in 2..=nu {
            if a[ai(p, p)].abs() >= (temp1 * a[ai(1, 1)].abs()) {
                nr += 1;
            } else {
                break;
            }
        }
    } else if l2rank {
        // Rank revealing: sharp drop in the diagonal.
        let temp1 = sfmin.sqrt();
        for p in 2..=nu {
            if a[ai(p, p)].abs() < (epsln * a[ai(p - 1, p - 1)].abs())
                || a[ai(p, p)].abs() < small
                || (l2kill && a[ai(p, p)].abs() < temp1)
            {
                break;
            }
            nr += 1;
        }
    } else {
        // Conservative.
        let temp1 = sfmin.sqrt();
        for p in 2..=nu {
            if a[ai(p, p)].abs() < small || (l2kill && a[ai(p, p)].abs() < temp1) {
                break;
            }
            nr += 1;
        }
    }
    let mut almort = false;
    if nr == nu {
        let mut maxprj = one;
        for p in 2..=nu {
            let temp1 = a[ai(p, p)].abs() / sva[iwork[p - 1] as usize - 1];
            maxprj = maxprj.min(temp1);
        }
        if maxprj * maxprj >= one - R::from(n).unwrap() * epsln {
            almort = true;
        }
    }
    let mut sconda = -one;
    let mut condr1 = -one;
    let mut condr2 = -one;
    let mut temp1 = zero;
    if errest {
        if nu == nr {
            if rsvec {
                // V is available as workspace.
                lacpy('U', nu, nu, a, 0, lda_u, v, 0, ldv_u);
                for p in 1..=nu {
                    let t = sva[iwork[p - 1] as usize - 1];
                    scal_strided(p, one / t, v, vi(1, p), 1);
                }
                let (w0, w1) = work.split_at_mut(nu);
                let _ = w0;
                let rc = R::pocon(
                    Uplo::Upper,
                    n,
                    v,
                    ldv,
                    w1,
                    &mut [],
                    &mut iwork[2 * nu + mu..],
                )?;
                temp1 = rc;
            } else if lsvec {
                // U is available as workspace.
                lacpy('U', nu, nu, a, 0, lda_u, u, 0, ldu_u);
                for p in 1..=nu {
                    let t = sva[iwork[p - 1] as usize - 1];
                    scal_strided(p, one / t, u, ui(1, p), 1);
                }
                let (_w0, w1) = work.split_at_mut(nu);
                temp1 = R::pocon(
                    Uplo::Upper,
                    n,
                    u,
                    ldu,
                    w1,
                    &mut [],
                    &mut iwork[2 * nu + mu..],
                )?;
            } else {
                lacpy('U', nu, nu, a, 0, lda_u, work, nu, nu);
                for p in 1..=nu {
                    let t = sva[iwork[p - 1] as usize - 1];
                    scal_strided(p, one / t, work, nu + (p - 1) * nu, 1);
                }
                // Here nu*nu+... workspace is used for the condition estimate.
                let wmat: Vec<R> = work[nu..nu + nu * nu].to_vec();
                let (_w0, w1) = work.split_at_mut(nu + nu * nu);
                temp1 = R::pocon(
                    Uplo::Upper,
                    n,
                    &wmat,
                    n,
                    w1,
                    &mut [],
                    &mut iwork[2 * nu + mu..],
                )?;
            }
            sconda = one / temp1.sqrt();
        } else {
            sconda = -one;
        }
    }
    let _ = (&mut temp1, &mut xsc);
    l2pert = l2pert && (a[ai(1, 1)] / a[ai(nr, nr)]).abs() > big1.sqrt();
    // Phase 3: the final SVD of the triangular factor(s).
    let mut scalem_out = scalem;
    let mut numrank = 0i32;
    let mut info_out = 0i32;
    let nr_i = nr as i32;
    let rsq = |x: usize| R::from(x as i32).unwrap().sqrt();
    // `SIGN(temp1, x)` for temp1 >= 0.
    let sgn = |t: R, x: R| t.copysign(x);

    if !(rsvec || lsvec) {
        // Singular values only.
        for p in 1..=nu.saturating_sub(1).min(nr) {
            copy_inplace(nu - p, a, ai(p, p + 1), lda_u, ai(p + 1, p), 1);
        }
        if !almort {
            if l2pert {
                let xsc = epsln / R::from(n).unwrap();
                for q in 1..=nr {
                    let temp1 = xsc * a[ai(q, q)].abs();
                    for p in 1..=nu {
                        if (p > q && a[ai(p, q)].abs() <= temp1) || p < q {
                            a[ai(p, q)] = sgn(temp1, a[ai(p, q)]);
                        }
                    }
                }
            } else {
                laset('U', nr - 1, nr - 1, zero, zero, a, ai(1, 2), lda_u);
            }
            {
                let (tau, wk) = work.split_at_mut(nu);
                R::geqrf(n, nr_i, a, lda, tau, wk)?;
            }
            for p in 1..nr {
                copy_inplace(nr - p, a, ai(p, p + 1), lda_u, ai(p + 1, p), 1);
            }
        }
        if l2pert {
            let xsc = epsln / R::from(n).unwrap();
            for q in 1..=nr {
                let temp1 = xsc * a[ai(q, q)].abs();
                for p in 1..=nr {
                    if (p > q && a[ai(p, q)].abs() <= temp1) || p < q {
                        a[ai(p, q)] = sgn(temp1, a[ai(p, q)]);
                    }
                }
            }
        } else {
            laset('U', nr - 1, nr - 1, zero, zero, a, ai(1, 2), lda_u);
        }
        info_out = gesvj(
            MatrixType::LowerTriangular,
            JacobiU::NoVectors,
            JacobiV::NoVectors,
            nr_i,
            nr_i,
            a,
            lda,
            sva,
            n,
            v,
            ldv,
            work,
        )?;
        scalem_out = work[0];
        numrank = work[1].round().to_i32().unwrap();
    } else if rsvec && !lsvec {
        // Right singular vectors only.
        if almort {
            for p in 1..=nr {
                copy_strided(nu - p + 1, a, ai(p, p), lda_u, v, vi(p, p), 1);
            }
            laset('U', nr - 1, nr - 1, zero, zero, v, vi(1, 2), ldv_u);
            info_out = gesvj(
                MatrixType::LowerTriangular,
                JacobiU::Compute,
                JacobiV::NoVectors,
                n,
                nr_i,
                v,
                ldv,
                sva,
                nr_i,
                a,
                lda,
                work,
            )?;
            scalem_out = work[0];
            numrank = work[1].round().to_i32().unwrap();
        } else {
            laset('L', nr - 1, nr - 1, zero, zero, a, ai(2, 1), lda_u);
            {
                let (tau, wk) = work.split_at_mut(nu);
                R::gelqf(nr_i, n, a, lda, tau, wk)?;
            }
            lacpy('L', nr, nr, a, 0, lda_u, v, 0, ldv_u);
            laset('U', nr - 1, nr - 1, zero, zero, v, vi(1, 2), ldv_u);
            {
                let (left, wk) = work.split_at_mut(2 * nu);
                R::geqrf(nr_i, nr_i, v, ldv, &mut left[nu..], wk)?;
            }
            for p in 1..=nr {
                copy_inplace(nr - p + 1, v, vi(p, p), ldv_u, vi(p, p), 1);
            }
            laset('U', nr - 1, nr - 1, zero, zero, v, vi(1, 2), ldv_u);
            info_out = gesvj(
                MatrixType::LowerTriangular,
                JacobiU::Compute,
                JacobiV::NoVectors,
                nr_i,
                nr_i,
                v,
                ldv,
                sva,
                nr_i,
                u,
                ldu,
                &mut work[nu..],
            )?;
            scalem_out = work[nu];
            numrank = work[nu + 1].round().to_i32().unwrap();
            if nr < nu {
                laset('A', nu - nr, nr, zero, zero, v, vi(nr + 1, 1), ldv_u);
                laset('A', nr, nu - nr, zero, zero, v, vi(1, nr + 1), ldv_u);
                laset(
                    'A',
                    nu - nr,
                    nu - nr,
                    zero,
                    one,
                    v,
                    vi(nr + 1, nr + 1),
                    ldv_u,
                );
            }
            {
                let tau = work[..nu].to_vec();
                R::ormlq(
                    Side::Left,
                    Trans::Transpose,
                    n,
                    n,
                    nr_i,
                    a,
                    lda,
                    &tau,
                    v,
                    ldv,
                    &mut work[nu..],
                )?;
            }
        }
        for p in 1..=nu {
            let ip = iwork[p - 1] as usize;
            copy_strided(nu, v, vi(p, 1), ldv_u, a, ai(ip, 1), lda_u);
        }
        lacpy('A', nu, nu, a, 0, lda_u, v, 0, ldv_u);
        if transp {
            lacpy('A', nu, nu, v, 0, ldv_u, u, 0, ldu_u);
        }
    } else if lsvec && !rsvec {
        // Left singular vectors only.
        for p in 1..=nr {
            copy_strided(nu - p + 1, a, ai(p, p), lda_u, u, ui(p, p), 1);
        }
        laset('U', nr - 1, nr - 1, zero, zero, u, ui(1, 2), ldu_u);
        {
            let (left, wk) = work.split_at_mut(2 * nu);
            R::geqrf(n, nr_i, u, ldu, &mut left[nu..], wk)?;
        }
        for p in 1..nr {
            copy_inplace(nr - p, u, ui(p, p + 1), ldu_u, ui(p + 1, p), 1);
        }
        laset('U', nr - 1, nr - 1, zero, zero, u, ui(1, 2), ldu_u);
        info_out = gesvj(
            MatrixType::LowerTriangular,
            JacobiU::Compute,
            JacobiV::NoVectors,
            nr_i,
            nr_i,
            u,
            ldu,
            sva,
            nr_i,
            a,
            lda,
            &mut work[nu..],
        )?;
        scalem_out = work[nu];
        numrank = work[nu + 1].round().to_i32().unwrap();
        if nr < mu {
            laset('A', mu - nr, nr, zero, zero, u, ui(nr + 1, 1), ldu_u);
            if nr < n1 {
                laset('A', nr, n1 - nr, zero, zero, u, ui(1, nr + 1), ldu_u);
                laset(
                    'A',
                    mu - nr,
                    n1 - nr,
                    zero,
                    one,
                    u,
                    ui(nr + 1, nr + 1),
                    ldu_u,
                );
            }
        }
        {
            let tau = work[..nu].to_vec();
            R::ormqr(
                Side::Left,
                Trans::NoTranspose,
                m,
                n1 as i32,
                n,
                a,
                lda,
                &tau,
                u,
                ldu,
                &mut work[nu..],
            )?;
        }
        if rowpiv {
            let ip: Vec<i32> = iwork[2 * nu..2 * nu + mu - 1].to_vec();
            laswp_w(n1, u, ldu_u, mu, &ip, false);
        }
        for p in 1..=n1 {
            let xsc = one / nrm2_strided::<R>(mu, u, ui(1, p), 1);
            scal_strided(mu, xsc, u, ui(1, p), 1);
        }
        if transp {
            lacpy('A', nu, nu, u, 0, ldu_u, v, 0, ldv_u);
        }
    } else {
        // Both singular vector sets.
        let wb = 2 * nu + nu * nr + nr; // WORK(2N+N*NR+NR+1) is work[wb]
        let permute_v = |v: &mut [R], work: &mut [R], iwork: &[i32], temp1: R| {
            for q in 1..=nu {
                for p in 1..=nu {
                    work[wb + iwork[p - 1] as usize - 1] = v[vi(p, q)];
                }
                for p in 1..=nu {
                    v[vi(p, q)] = work[wb + p - 1];
                }
                let xsc = one / nrm2_strided::<R>(nu, v, vi(1, q), 1);
                if xsc < (one - temp1) || xsc > (one + temp1) {
                    scal_strided(nu, xsc, v, vi(1, q), 1);
                }
            }
        };
        if !jracc {
            if !almort {
                for p in 1..=nr {
                    copy_strided(nu - p + 1, a, ai(p, p), lda_u, v, vi(p, p), 1);
                }
                if l2pert {
                    let xsc = small.sqrt();
                    for q in 1..=nr {
                        let temp1 = xsc * v[vi(q, q)].abs();
                        for p in 1..=nu {
                            if (p > q && v[vi(p, q)].abs() <= temp1) || p < q {
                                v[vi(p, q)] = sgn(temp1, v[vi(p, q)]);
                            }
                            if p < q {
                                v[vi(p, q)] = -v[vi(p, q)];
                            }
                        }
                    }
                } else {
                    laset('U', nr - 1, nr - 1, zero, zero, v, vi(1, 2), ldv_u);
                }
                lacpy('L', nr, nr, v, 0, ldv_u, work, 2 * nu, nr);
                for p in 1..=nr {
                    let off = 2 * nu + (p - 1) * nr + p - 1;
                    let temp1 = nrm2_strided::<R>(nr - p + 1, work, off, 1);
                    scal_strided(nr - p + 1, one / temp1, work, off, 1);
                }
                let mat: Vec<R> = work[2 * nu..2 * nu + nr * nr].to_vec();
                let t1 = R::pocon(
                    Uplo::Lower,
                    nr_i,
                    &mat,
                    nr_i,
                    &mut work[2 * nu + nr * nr..],
                    &mut [],
                    &mut iwork[mu + 2 * nu..],
                )?;
                condr1 = one / t1.sqrt();
                let cond_ok = rsq(nr);
                if condr1 < cond_ok {
                    {
                        let (left, wk) = work.split_at_mut(2 * nu);
                        R::geqrf(n, nr_i, v, ldv, &mut left[nu..], wk)?;
                    }
                    if l2pert {
                        let xsc = small.sqrt() / epsln;
                        for p in 2..=nr {
                            for q in 1..p {
                                let temp1 = xsc * v[vi(p, p)].abs().gmin(v[vi(q, q)].abs());
                                if v[vi(q, p)].abs() <= temp1 {
                                    v[vi(q, p)] = sgn(temp1, v[vi(q, p)]);
                                }
                            }
                        }
                    }
                    if nr != nu {
                        lacpy('A', nu, nr, v, 0, ldv_u, work, 2 * nu, nu);
                    }
                    for p in 1..nr {
                        copy_inplace(nr - p, v, vi(p, p + 1), ldv_u, vi(p + 1, p), 1);
                    }
                    condr2 = condr1;
                } else {
                    for p in 1..=nr {
                        iwork[nu + p - 1] = 0;
                    }
                    {
                        let (left, wk) = work.split_at_mut(2 * nu);
                        R::geqp3(
                            n,
                            nr_i,
                            v,
                            ldv,
                            &mut iwork[nu..nu + nr],
                            &mut left[nu..],
                            wk,
                            &mut [],
                        )?;
                    }
                    if l2pert {
                        let xsc = small.sqrt();
                        for p in 2..=nr {
                            for q in 1..p {
                                let temp1 = xsc * v[vi(p, p)].abs().gmin(v[vi(q, q)].abs());
                                if v[vi(q, p)].abs() <= temp1 {
                                    v[vi(q, p)] = sgn(temp1, v[vi(q, p)]);
                                }
                            }
                        }
                    }
                    lacpy('A', nu, nr, v, 0, ldv_u, work, 2 * nu, nu);
                    if l2pert {
                        let xsc = small.sqrt();
                        for p in 2..=nr {
                            for q in 1..p {
                                let temp1 = xsc * v[vi(p, p)].abs().gmin(v[vi(q, q)].abs());
                                v[vi(p, q)] = -sgn(temp1, v[vi(q, p)]);
                            }
                        }
                    } else {
                        laset('L', nr - 1, nr - 1, zero, zero, v, vi(2, 1), ldv_u);
                    }
                    {
                        let split = 2 * nu + nu * nr;
                        let (left, wk) = work.split_at_mut(split + nr);
                        R::gelqf(nr_i, nr_i, v, ldv, &mut left[split..], wk)?;
                    }
                    lacpy('L', nr, nr, v, 0, ldv_u, work, wb, nr);
                    for p in 1..=nr {
                        let off = wb + p - 1;
                        let temp1 = nrm2_strided::<R>(p, work, off, nr);
                        scal_strided(p, one / temp1, work, off, nr);
                    }
                    let mat: Vec<R> = work[wb..wb + nr * nr].to_vec();
                    let t2 = R::pocon(
                        Uplo::Lower,
                        nr_i,
                        &mat,
                        nr_i,
                        &mut work[wb + nr * nr..],
                        &mut [],
                        &mut iwork[mu + 2 * nu..],
                    )?;
                    condr2 = one / t2.sqrt();
                    if condr2 >= cond_ok {
                        lacpy('U', nr, nr, v, 0, ldv_u, work, 2 * nu, nu);
                    }
                }
                if l2pert {
                    let xsc = small.sqrt();
                    for q in 2..=nr {
                        let temp1 = xsc * v[vi(q, q)];
                        for p in 1..q {
                            v[vi(p, q)] = -sgn(temp1, v[vi(p, q)]);
                        }
                    }
                } else {
                    laset('U', nr - 1, nr - 1, zero, zero, v, vi(1, 2), ldv_u);
                }
                // Second preconditioning finished; continue with the SVD of
                // the n x r factor.
                if condr1 < cond_ok {
                    info_out = gesvj(
                        MatrixType::LowerTriangular,
                        JacobiU::Compute,
                        JacobiV::NoVectors,
                        nr_i,
                        nr_i,
                        v,
                        ldv,
                        sva,
                        nr_i,
                        u,
                        ldu,
                        &mut work[wb..],
                    )?;
                    scalem_out = work[wb];
                    numrank = work[wb + 1].round().to_i32().unwrap();
                    for p in 1..=nr {
                        copy_strided(nr, v, vi(1, p), 1, u, ui(1, p), 1);
                        scal_strided(nr, sva[p - 1], v, vi(1, p), 1);
                    }
                    if nr == nu {
                        trsm_w(
                            Uplo::Upper,
                            Trans::NoTranspose,
                            nr,
                            nr,
                            a,
                            0,
                            lda_u,
                            v,
                            0,
                            ldv_u,
                        );
                    } else {
                        let mat: Vec<R> = work[2 * nu..].to_vec();
                        trsm_w(
                            Uplo::Upper,
                            Trans::Transpose,
                            nr,
                            nr,
                            &mat,
                            0,
                            nu,
                            v,
                            0,
                            ldv_u,
                        );
                        if nr < nu {
                            laset('A', nu - nr, nr, zero, zero, v, vi(nr + 1, 1), ldv_u);
                            laset('A', nr, nu - nr, zero, zero, v, vi(1, nr + 1), ldv_u);
                            laset(
                                'A',
                                nu - nr,
                                nu - nr,
                                zero,
                                one,
                                v,
                                vi(nr + 1, nr + 1),
                                ldv_u,
                            );
                        }
                        let mat: Vec<R> = work[2 * nu..2 * nu + nu * nr].to_vec();
                        let tau: Vec<R> = work[nu..nu + nr].to_vec();
                        R::ormqr(
                            Side::Left,
                            Trans::NoTranspose,
                            n,
                            n,
                            nr_i,
                            &mat,
                            n,
                            &tau,
                            v,
                            ldv,
                            &mut work[wb..],
                        )?;
                    }
                } else if condr2 < cond_ok {
                    info_out = gesvj(
                        MatrixType::LowerTriangular,
                        JacobiU::Compute,
                        JacobiV::NoVectors,
                        nr_i,
                        nr_i,
                        v,
                        ldv,
                        sva,
                        nr_i,
                        u,
                        ldu,
                        &mut work[wb..],
                    )?;
                    scalem_out = work[wb];
                    numrank = work[wb + 1].round().to_i32().unwrap();
                    for p in 1..=nr {
                        copy_strided(nr, v, vi(1, p), 1, u, ui(1, p), 1);
                        scal_strided(nr, sva[p - 1], u, ui(1, p), 1);
                    }
                    {
                        let mat: Vec<R> = work[2 * nu..].to_vec();
                        trsm_w(
                            Uplo::Upper,
                            Trans::NoTranspose,
                            nr,
                            nr,
                            &mat,
                            0,
                            nu,
                            u,
                            0,
                            ldu_u,
                        );
                    }
                    for q in 1..=nr {
                        for p in 1..=nr {
                            work[wb + iwork[nu + p - 1] as usize - 1] = u[ui(p, q)];
                        }
                        for p in 1..=nr {
                            u[ui(p, q)] = work[wb + p - 1];
                        }
                    }
                    if nr < nu {
                        laset('A', nu - nr, nr, zero, zero, v, vi(nr + 1, 1), ldv_u);
                        laset('A', nr, nu - nr, zero, zero, v, vi(1, nr + 1), ldv_u);
                        laset(
                            'A',
                            nu - nr,
                            nu - nr,
                            zero,
                            one,
                            v,
                            vi(nr + 1, nr + 1),
                            ldv_u,
                        );
                    }
                    let mat: Vec<R> = work[2 * nu..2 * nu + nu * nr].to_vec();
                    let tau: Vec<R> = work[nu..nu + nr].to_vec();
                    R::ormqr(
                        Side::Left,
                        Trans::NoTranspose,
                        n,
                        n,
                        nr_i,
                        &mat,
                        n,
                        &tau,
                        v,
                        ldv,
                        &mut work[wb..],
                    )?;
                } else {
                    info_out = gesvj(
                        MatrixType::LowerTriangular,
                        JacobiU::Compute,
                        JacobiV::Accumulate,
                        nr_i,
                        nr_i,
                        v,
                        ldv,
                        sva,
                        nr_i,
                        u,
                        ldu,
                        &mut work[wb..],
                    )?;
                    scalem_out = work[wb];
                    numrank = work[wb + 1].round().to_i32().unwrap();
                    if nr < nu {
                        laset('A', nu - nr, nr, zero, zero, v, vi(nr + 1, 1), ldv_u);
                        laset('A', nr, nu - nr, zero, zero, v, vi(1, nr + 1), ldv_u);
                        laset(
                            'A',
                            nu - nr,
                            nu - nr,
                            zero,
                            one,
                            v,
                            vi(nr + 1, nr + 1),
                            ldv_u,
                        );
                    }
                    {
                        let mat: Vec<R> = work[2 * nu..2 * nu + nu * nr].to_vec();
                        let tau: Vec<R> = work[nu..nu + nr].to_vec();
                        R::ormqr(
                            Side::Left,
                            Trans::NoTranspose,
                            n,
                            n,
                            nr_i,
                            &mat,
                            n,
                            &tau,
                            v,
                            ldv,
                            &mut work[wb..],
                        )?;
                    }
                    {
                        let mat: Vec<R> = work[2 * nu..2 * nu + nu * nr].to_vec();
                        let tau: Vec<R> = work[2 * nu + nu * nr..2 * nu + nu * nr + nr].to_vec();
                        R::ormlq(
                            Side::Left,
                            Trans::Transpose,
                            nr_i,
                            nr_i,
                            nr_i,
                            &mat,
                            n,
                            &tau,
                            u,
                            ldu,
                            &mut work[wb..],
                        )?;
                    }
                    for q in 1..=nr {
                        for p in 1..=nr {
                            work[wb + iwork[nu + p - 1] as usize - 1] = u[ui(p, q)];
                        }
                        for p in 1..=nr {
                            u[ui(p, q)] = work[wb + p - 1];
                        }
                    }
                }
                let temp1 = R::from(n).unwrap().sqrt() * epsln;
                permute_v(v, work, iwork, temp1);
                if nr < mu {
                    laset('A', mu - nr, nr, zero, zero, u, ui(nr + 1, 1), ldu_u);
                    if nr < n1 {
                        laset('A', nr, n1 - nr, zero, zero, u, ui(1, nr + 1), ldu_u);
                        laset(
                            'A',
                            mu - nr,
                            n1 - nr,
                            zero,
                            one,
                            u,
                            ui(nr + 1, nr + 1),
                            ldu_u,
                        );
                    }
                }
                {
                    let tau = work[..nu].to_vec();
                    R::ormqr(
                        Side::Left,
                        Trans::NoTranspose,
                        m,
                        n1 as i32,
                        n,
                        a,
                        lda,
                        &tau,
                        u,
                        ldu,
                        &mut work[nu..],
                    )?;
                }
                let temp1 = R::from(m).unwrap().sqrt() * epsln;
                for p in 1..=nr {
                    let xsc = one / nrm2_strided::<R>(mu, u, ui(1, p), 1);
                    if xsc < (one - temp1) || xsc > (one + temp1) {
                        scal_strided(mu, xsc, u, ui(1, p), 1);
                    }
                }
                if rowpiv {
                    let ip: Vec<i32> = iwork[2 * nu..2 * nu + mu - 1].to_vec();
                    laswp_w(n1, u, ldu_u, mu, &ip, false);
                }
            } else {
                // Almost orthogonal projection: the triangular factor is
                // already well conditioned.
                lacpy('U', nu, nu, a, 0, lda_u, work, nu, nu);
                if l2pert {
                    let xsc = small.sqrt();
                    for p in 2..=nu {
                        let temp1 = xsc * work[nu + (p - 1) * nu + p - 1];
                        for q in 1..p {
                            work[nu + (q - 1) * nu + p - 1] =
                                -sgn(temp1, work[nu + (p - 1) * nu + q - 1]);
                        }
                    }
                } else {
                    laset('L', nu - 1, nu - 1, zero, zero, work, nu + 1, nu);
                }
                {
                    let (left, wk) = work.split_at_mut(nu + nu * nu);
                    info_out = gesvj(
                        MatrixType::UpperTriangular,
                        JacobiU::Compute,
                        JacobiV::NoVectors,
                        n,
                        n,
                        &mut left[nu..],
                        n,
                        sva,
                        n,
                        u,
                        ldu,
                        wk,
                    )?;
                }
                scalem_out = work[nu + nu * nu];
                numrank = work[nu + nu * nu + 1].round().to_i32().unwrap();
                for p in 1..=nu {
                    let src: Vec<R> = work[nu + (p - 1) * nu..nu + (p - 1) * nu + nu].to_vec();
                    copy_strided(nu, &src, 0, 1, u, ui(1, p), 1);
                    scal_strided(nu, sva[p - 1], work, nu + (p - 1) * nu, 1);
                }
                {
                    let mut b: Vec<R> = work[nu..nu + nu * nu].to_vec();
                    trsm_w(
                        Uplo::Upper,
                        Trans::NoTranspose,
                        nu,
                        nu,
                        a,
                        0,
                        lda_u,
                        &mut b,
                        0,
                        nu,
                    );
                    work[nu..nu + nu * nu].copy_from_slice(&b);
                }
                for p in 1..=nu {
                    let ip = iwork[p - 1] as usize;
                    let src: Vec<R> = work.to_vec();
                    copy_strided(nu, &src, nu + p - 1, nu, v, vi(ip, 1), ldv_u);
                }
                let temp1 = R::from(n).unwrap().sqrt() * epsln;
                for p in 1..=nu {
                    let xsc = one / nrm2_strided::<R>(nu, v, vi(1, p), 1);
                    if xsc < (one - temp1) || xsc > (one + temp1) {
                        scal_strided(nu, xsc, v, vi(1, p), 1);
                    }
                }
                if nu < mu {
                    laset('A', mu - nu, nu, zero, zero, u, ui(nu + 1, 1), ldu_u);
                    if nu < n1 {
                        laset('A', nu, n1 - nu, zero, zero, u, ui(1, nu + 1), ldu_u);
                        laset(
                            'A',
                            mu - nu,
                            n1 - nu,
                            zero,
                            one,
                            u,
                            ui(nu + 1, nu + 1),
                            ldu_u,
                        );
                    }
                }
                {
                    let tau = work[..nu].to_vec();
                    R::ormqr(
                        Side::Left,
                        Trans::NoTranspose,
                        m,
                        n1 as i32,
                        n,
                        a,
                        lda,
                        &tau,
                        u,
                        ldu,
                        &mut work[nu..],
                    )?;
                }
                let temp1 = R::from(m).unwrap().sqrt() * epsln;
                for p in 1..=n1 {
                    let xsc = one / nrm2_strided::<R>(mu, u, ui(1, p), 1);
                    if xsc < (one - temp1) || xsc > (one + temp1) {
                        scal_strided(mu, xsc, u, ui(1, p), 1);
                    }
                }
                if rowpiv {
                    let ip: Vec<i32> = iwork[2 * nu..2 * nu + mu - 1].to_vec();
                    laswp_w(n1, u, ldu_u, mu, &ip, false);
                }
            }
        } else {
            // Jacobi on the full n x r factor (JOBV = J).
            for p in 1..=nr {
                copy_strided(nu - p + 1, a, ai(p, p), lda_u, v, vi(p, p), 1);
            }
            if l2pert {
                let xsc = (small / epsln).sqrt();
                for q in 1..=nr {
                    let temp1 = xsc * v[vi(q, q)].abs();
                    for p in 1..=nu {
                        if (p > q && v[vi(p, q)].abs() <= temp1) || p < q {
                            v[vi(p, q)] = sgn(temp1, v[vi(p, q)]);
                        }
                        if p < q {
                            v[vi(p, q)] = -v[vi(p, q)];
                        }
                    }
                }
            } else {
                laset('U', nr - 1, nr - 1, zero, zero, v, vi(1, 2), ldv_u);
            }
            {
                let (left, wk) = work.split_at_mut(2 * nu);
                R::geqrf(n, nr_i, v, ldv, &mut left[nu..], wk)?;
            }
            lacpy('L', nu, nr, v, 0, ldv_u, work, 2 * nu, nu);
            for p in 1..=nr {
                copy_strided(nr - p + 1, v, vi(p, p), ldv_u, u, ui(p, p), 1);
            }
            if l2pert {
                let xsc = (small / epsln).sqrt();
                for q in 2..=nr {
                    for p in 1..q {
                        let temp1 = xsc * u[ui(p, p)].abs().gmin(u[ui(q, q)].abs());
                        u[ui(p, q)] = -sgn(temp1, u[ui(q, p)]);
                    }
                }
            } else {
                laset('U', nr - 1, nr - 1, zero, zero, u, ui(1, 2), ldu_u);
            }
            {
                let wj = 2 * nu + nu * nr;
                info_out = gesvj(
                    MatrixType::General,
                    JacobiU::Compute,
                    JacobiV::Accumulate,
                    nr_i,
                    nr_i,
                    u,
                    ldu,
                    sva,
                    n,
                    v,
                    ldv,
                    &mut work[wj..],
                )?;
                scalem_out = work[wj];
                numrank = work[wj + 1].round().to_i32().unwrap();
            }
            if nr < nu {
                laset('A', nu - nr, nr, zero, zero, v, vi(nr + 1, 1), ldv_u);
                laset('A', nr, nu - nr, zero, zero, v, vi(1, nr + 1), ldv_u);
                laset(
                    'A',
                    nu - nr,
                    nu - nr,
                    zero,
                    one,
                    v,
                    vi(nr + 1, nr + 1),
                    ldv_u,
                );
            }
            {
                let mat: Vec<R> = work[2 * nu..2 * nu + nu * nr].to_vec();
                let tau: Vec<R> = work[nu..nu + nr].to_vec();
                R::ormqr(
                    Side::Left,
                    Trans::NoTranspose,
                    n,
                    n,
                    nr_i,
                    &mat,
                    n,
                    &tau,
                    v,
                    ldv,
                    &mut work[wb..],
                )?;
            }
            let temp1 = R::from(n).unwrap().sqrt() * epsln;
            permute_v(v, work, iwork, temp1);
            if nr < mu {
                laset('A', mu - nr, nr, zero, zero, u, ui(nr + 1, 1), ldu_u);
                if nr < n1 {
                    laset('A', nr, n1 - nr, zero, zero, u, ui(1, nr + 1), ldu_u);
                    laset(
                        'A',
                        mu - nr,
                        n1 - nr,
                        zero,
                        one,
                        u,
                        ui(nr + 1, nr + 1),
                        ldu_u,
                    );
                }
            }
            {
                let tau = work[..nu].to_vec();
                R::ormqr(
                    Side::Left,
                    Trans::NoTranspose,
                    m,
                    n1 as i32,
                    n,
                    a,
                    lda,
                    &tau,
                    u,
                    ldu,
                    &mut work[nu..],
                )?;
            }
            if rowpiv {
                let ip: Vec<i32> = iwork[2 * nu..2 * nu + mu - 1].to_vec();
                laswp_w(n1, u, ldu_u, mu, &ip, false);
            }
        }
        if transp {
            for p in 1..=nu {
                for i in 0..nu {
                    std::mem::swap(&mut u[ui(1, p) + i], &mut v[vi(1, p) + i]);
                }
            }
        }
    }
    // Undo scaling, if necessary (and possible).
    if uscal2 <= (big / sva[0]) * uscal1 {
        lascl_g(uscal1, uscal2, nr, sva, n);
        uscal1 = one;
        uscal2 = one;
    }
    if nr < nu {
        for p in (nr + 1)..=nu {
            sva[p - 1] = zero;
        }
    }
    work[0] = uscal2 * scalem_out;
    work[1] = uscal1;
    if errest {
        work[2] = sconda;
    }
    if lsvec && rsvec {
        work[3] = condr1;
        work[4] = condr2;
    }
    if l2tran {
        work[5] = entra;
        work[6] = entrat;
    }
    iwork[0] = nr_i;
    iwork[1] = numrank;
    iwork[2] = warning;
    Ok(info_out)
}

/// `DTRSM('L', uplo, trans, 'N', m, n, 1, A, lda, B, ldb)` on windows.
fn trsm_w<R: Scalar + Number>(
    uplo: Uplo,
    trans: Trans,
    m: usize,
    n: usize,
    a: &[R],
    ao: usize,
    lda: usize,
    b: &mut [R],
    bo: usize,
    ldb: usize,
) {
    let am = block(a, ao, lda, m, m);
    let mut bm = block(b, bo, ldb, m, n);
    let _ = trsm(
        Side::Left,
        uplo,
        trans,
        Diag::NonUnit,
        m as i32,
        n as i32,
        R::one(),
        &am,
        m.max(1) as i32,
        &mut bm,
        m.max(1) as i32,
    );
    put_block(b, bo, ldb, m, n, &bm);
}

// ---------------------------------------------------------------------------
// Complex single and double precision (`cgejsv`, `zgejsv`)
// ---------------------------------------------------------------------------

/// Minimal `cwork`, `rwork` and `iwork` lengths for [`cgejsv`] / [`zgejsv`].
#[must_use]
pub fn cgejsv_work_size(
    joba: JsvAccuracy,
    jobu: JsvLeft,
    jobv: JsvRight,
    transpose: bool,
    m: i32,
    n: i32,
) -> (usize, usize, usize) {
    complex_sizes(joba, jobu, jobv, transpose && m == n, m, n)
}

/// See [`cgejsv_work_size`].
#[must_use]
pub fn zgejsv_work_size(
    joba: JsvAccuracy,
    jobu: JsvLeft,
    jobv: JsvRight,
    transpose: bool,
    m: i32,
    n: i32,
) -> (usize, usize, usize) {
    complex_sizes(joba, jobu, jobv, transpose && m == n, m, n)
}

/// `(MINWRK, MINRWRK, MAX(4, MINIWRK))` of the reference.
fn complex_sizes(
    joba: JsvAccuracy,
    jobu: JsvLeft,
    jobv: JsvRight,
    l2tran: bool,
    m: i32,
    n: i32,
) -> (usize, usize, usize) {
    let (lsvec, jracc, rsvec, errest) = flags(joba, jobu, jobv);
    let rowpiv = matches!(joba, JsvAccuracy::RowPivot | JsvAccuracy::EstimatePivot);
    let lwqp3 = n + 1;
    let lwqrf = 1.max(n);
    let lwlqf = 1.max(n);
    let lwunmlq = 1.max(n);
    let lwunmqr = 1.max(n);
    let lwunmqrm = 1.max(m);
    let lwcon = 2 * n;
    let lwsvdj = (2 * n).max(1);
    let lwsvdjv = (2 * n).max(1);
    let lrwqp3 = 2 * n;
    let lrwcon = n;
    let lrwsvdj = n;
    let mut miniwrk = n;
    let n2 = n * n;
    let maxl = |v: &[i32]| v.iter().copied().max().unwrap();
    let minwrk;
    let minrwrk;
    if !(lsvec || rsvec) {
        minwrk = if errest {
            maxl(&[n + lwqp3, n2 + lwcon, n + lwqrf, lwsvdj])
        } else {
            maxl(&[n + lwqp3, n + lwqrf, lwsvdj])
        };
        minrwrk = if l2tran || rowpiv {
            if errest {
                maxl(&[7, 2 * m, lrwqp3, lrwcon, lrwsvdj])
            } else {
                maxl(&[7, 2 * m, lrwqp3, lrwsvdj])
            }
        } else if errest {
            maxl(&[7, lrwqp3, lrwcon, lrwsvdj])
        } else {
            maxl(&[7, lrwqp3, lrwsvdj])
        };
        if rowpiv || l2tran {
            miniwrk += m;
        }
    } else if rsvec && !lsvec {
        minwrk = if errest {
            maxl(&[
                n + lwqp3,
                lwcon,
                lwsvdj,
                n + lwlqf,
                2 * n + lwqrf,
                n + lwsvdj,
                n + lwunmlq,
            ])
        } else {
            maxl(&[
                n + lwqp3,
                lwsvdj,
                n + lwlqf,
                2 * n + lwqrf,
                n + lwsvdj,
                n + lwunmlq,
            ])
        };
        minrwrk = if l2tran || rowpiv {
            if errest {
                maxl(&[7, 2 * m, lrwqp3, lrwsvdj, lrwcon])
            } else {
                maxl(&[7, 2 * m, lrwqp3, lrwsvdj])
            }
        } else if errest {
            maxl(&[7, lrwqp3, lrwsvdj, lrwcon])
        } else {
            maxl(&[7, lrwqp3, lrwsvdj])
        };
        if rowpiv || l2tran {
            miniwrk += m;
        }
    } else if lsvec && !rsvec {
        minwrk = if errest {
            n + maxl(&[lwqp3, lwcon, n + lwqrf, lwsvdj, lwunmqrm])
        } else {
            n + maxl(&[lwqp3, n + lwqrf, lwsvdj, lwunmqrm])
        };
        minrwrk = if l2tran || rowpiv {
            if errest {
                maxl(&[7, 2 * m, lrwqp3, lrwsvdj, lrwcon])
            } else {
                maxl(&[7, 2 * m, lrwqp3, lrwsvdj])
            }
        } else if errest {
            maxl(&[7, lrwqp3, lrwsvdj, lrwcon])
        } else {
            maxl(&[7, lrwqp3, lrwsvdj])
        };
        if rowpiv || l2tran {
            miniwrk += m;
        }
    } else {
        if !jracc {
            minwrk = if errest {
                maxl(&[
                    n + lwqp3,
                    n + lwcon,
                    2 * n + n2 + lwcon,
                    2 * n + lwqrf,
                    2 * n + lwqp3,
                    2 * n + n2 + n + lwlqf,
                    2 * n + n2 + n + n2 + lwcon,
                    2 * n + n2 + n + lwsvdj,
                    2 * n + n2 + n + lwsvdjv,
                    2 * n + n2 + n + lwunmqr,
                    2 * n + n2 + n + lwunmlq,
                    n + n2 + lwsvdj,
                    n + lwunmqrm,
                ])
            } else {
                maxl(&[
                    n + lwqp3,
                    2 * n + n2 + lwcon,
                    2 * n + lwqrf,
                    2 * n + lwqp3,
                    2 * n + n2 + n + lwlqf,
                    2 * n + n2 + n + n2 + lwcon,
                    2 * n + n2 + n + lwsvdj,
                    2 * n + n2 + n + lwsvdjv,
                    2 * n + n2 + n + lwunmqr,
                    2 * n + n2 + n + lwunmlq,
                    n + n2 + lwsvdj,
                    n + lwunmqrm,
                ])
            };
            miniwrk += n;
            if rowpiv || l2tran {
                miniwrk += m;
            }
        } else {
            minwrk = if errest {
                maxl(&[
                    n + lwqp3,
                    n + lwcon,
                    2 * n + lwqrf,
                    2 * n + n2 + lwsvdjv,
                    2 * n + n2 + n + lwunmqr,
                    n + lwunmqrm,
                ])
            } else {
                maxl(&[
                    n + lwqp3,
                    2 * n + lwqrf,
                    2 * n + n2 + lwsvdjv,
                    2 * n + n2 + n + lwunmqr,
                    n + lwunmqrm,
                ])
            };
            if rowpiv || l2tran {
                miniwrk += m;
            }
        }
        minrwrk = if l2tran || rowpiv {
            maxl(&[7, 2 * m, lrwqp3, lrwsvdj, lrwcon])
        } else {
            maxl(&[7, lrwqp3, lrwsvdj, lrwcon])
        };
    }
    (
        2.max(minwrk) as usize,
        minrwrk as usize,
        4.max(miniwrk) as usize,
    )
}

macro_rules! gejsv_complex_wrapper {
    ($(#[$doc:meta])* $name:ident, $r:ty) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            joba: JsvAccuracy,
            jobu: JsvLeft,
            jobv: JsvRight,
            jobr: JsvRange,
            transpose: bool,
            perturb: bool,
            m: i32,
            n: i32,
            a: &mut FortranArray<num_core::complex::Complex<$r>>,
            lda: i32,
            sva: &mut FortranArray<$r>,
            u: &mut FortranArray<num_core::complex::Complex<$r>>,
            ldu: i32,
            v: &mut FortranArray<num_core::complex::Complex<$r>>,
            ldv: i32,
            cwork: &mut FortranArray<num_core::complex::Complex<$r>>,
            rwork: &mut FortranArray<$r>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            gejsv_c(
                joba, jobu, jobv, jobr, transpose, perturb, m, n, a.get_data_mut(), lda,
                sva.get_data_mut(), u.get_data_mut(), ldu, v.get_data_mut(), ldv,
                cwork.get_data_mut(), rwork.get_data_mut(), iwork.get_data_mut(),
            )
        }
    };
}

gejsv_complex_wrapper!(
    /// Complex Single Precision implementation of gejsv
    cgejsv,
    f32
);
gejsv_complex_wrapper!(
    /// Complex Double Precision implementation of gejsv
    zgejsv,
    f64
);

/// `ZLACGV(n, X(xo), 1)`.
fn conj_run<T: Scalar + Number>(n: usize, x: &mut [T], xo: usize) {
    for v in &mut x[xo..xo + n] {
        *v = v.conjugate();
    }
}

#[allow(clippy::float_cmp)]
pub(crate) fn gejsv_c<R, T>(
    joba: JsvAccuracy,
    jobu: JsvLeft,
    jobv: JsvRight,
    jobr: JsvRange,
    transpose: bool,
    perturb: bool,
    m: i32,
    n: i32,
    a: &mut [T],
    lda: i32,
    sva: &mut [R],
    u: &mut [T],
    ldu: i32,
    v: &mut [T],
    ldv: i32,
    cwork: &mut [T],
    rwork: &mut [R],
    iwork: &mut [i32],
) -> Result<i32>
where
    R: Ops + Jsv + Scalar<Real = R>,
    T: Jsv + CJ + Scalar<Real = R>,
{
    let lwork = cwork.len() as i32;
    let lrwork = rwork.len() as i32;
    let (lsvec0, jracc0, rsvec0, errest) = flags(joba, jobu, jobv);
    let mut lsvec = lsvec0;
    let mut jracc = jracc0;
    let mut rsvec = rsvec0;
    let mut rowpiv = matches!(joba, JsvAccuracy::RowPivot | JsvAccuracy::EstimatePivot);
    let mut l2rank = joba == JsvAccuracy::RankRevealing;
    let l2aber = joba == JsvAccuracy::Aggressive;
    let l2tran = transpose && (m == n);
    let mut l2kill = jobr == JsvRange::Kill;
    let mut l2pert = perturb;

    if !(lsvec || jobu == JsvLeft::None || (jobu == JsvLeft::Workspace && rsvec && l2tran)) {
        return Err(invalid(
            2,
            "JOBU = W requires JOBV = V/J and a square transposable A",
        ));
    } else if !(rsvec || jobv == JsvRight::None || (jobv == JsvRight::Workspace && lsvec && l2tran))
    {
        return Err(invalid(
            3,
            "JOBV = W requires JOBU = U/F and a square transposable A",
        ));
    } else if m < 0 {
        return Err(invalid(7, "M must be non-negative"));
    } else if n < 0 || n > m {
        return Err(invalid(8, "N must satisfy 0 <= N <= M"));
    } else if lda < m {
        return Err(invalid(10, "LDA must be at least M"));
    } else if lsvec && ldu < m {
        return Err(invalid(13, "LDU must be at least M"));
    } else if rsvec && ldv < n {
        return Err(invalid(15, "LDV must be at least N"));
    }
    let (minwrk, minrwrk, _) = complex_sizes(joba, jobu, jobv, l2tran, m, n);
    if (lwork as usize) < minwrk {
        return Err(invalid(17, "CWORK is too short"));
    } else if (lrwork as usize) < minrwrk {
        return Err(invalid(19, "RWORK is too short"));
    }
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let rc = |x: R| T::from_real(x);
    let neg = |z: T| z.scale_real(-one);
    if m == 0 || n == 0 {
        for x in &mut iwork[..4] {
            *x = 0;
        }
        for x in &mut rwork[..7] {
            *x = zero;
        }
        return Ok(0);
    }
    let (mu, nu) = (m as usize, n as usize);
    let (lda_u, ldu_u, ldv_u) = (lda as usize, ldu as usize, ldv as usize);
    let ai = |i: usize, j: usize| (i - 1) + (j - 1) * lda_u;
    let ui = |i: usize, j: usize| (i - 1) + (j - 1) * ldu_u;
    let vi = |i: usize, j: usize| (i - 1) + (j - 1) * ldv_u;
    let big_from_sfmin = std::mem::size_of::<R>() == 4;
    let mut n1 = 0usize;
    if lsvec {
        n1 = nu;
        if jobu == JsvLeft::Full {
            n1 = mu;
        }
    }
    let epsln = R::eps();
    let sfmin = R::safe_min();
    let small = sfmin / epsln;
    let big = R::overflow();
    let mut scalem = one / (R::from(m).unwrap() * R::from(n).unwrap()).sqrt();
    let mut noscal = true;
    let mut goscal = true;
    for p in 1..=nu {
        let (mut aapp, mut aaqq) = (zero, one);
        lassq_strided::<T>(mu, a, ai(1, p), 1, &mut aapp, &mut aaqq);
        if aapp > big {
            return Err(invalid(9, "A contains a column with overflowing norm"));
        }
        aaqq = aaqq.sqrt();
        let mut tbig = big;
        if aaqq > one {
            tbig = big / aaqq;
        }
        if aapp < tbig && noscal {
            sva[p - 1] = aapp * aaqq;
        } else {
            noscal = false;
            sva[p - 1] = aapp * (aaqq * scalem);
            if goscal {
                goscal = false;
                scal_strided(p - 1, scalem, sva, 0, 1);
            }
        }
    }
    if noscal {
        scalem = one;
    }
    let mut aapp = zero;
    let mut aaqq = big;
    for p in 0..nu {
        aapp = aapp.max(sva[p]);
        if sva[p] != zero {
            aaqq = aaqq.min(sva[p]);
        }
    }
    if aapp == zero {
        if lsvec {
            laset('G', mu, n1, czero, cone, u, 0, ldu_u);
        }
        if rsvec {
            laset('G', nu, nu, czero, cone, v, 0, ldv_u);
        }
        rwork[0] = one;
        rwork[1] = one;
        if errest {
            rwork[2] = one;
        }
        if lsvec && rsvec {
            rwork[3] = one;
            rwork[4] = one;
        }
        if l2tran {
            rwork[5] = zero;
            rwork[6] = zero;
        }
        iwork[0] = 0;
        iwork[1] = 0;
        iwork[2] = 0;
        iwork[3] = -1;
        return Ok(0);
    }
    let mut warning = 0;
    if aaqq <= sfmin {
        l2rank = true;
        l2kill = true;
        warning = 1;
    }
    if nu == 1 {
        if lsvec {
            <T as CJ>::lascl_g(sva[0], scalem, mu, 1, &mut a[..mu]);
            lacpy('A', mu, 1, a, 0, lda_u, u, 0, ldu_u);
            if n1 != nu {
                {
                    let (tau, wk) = cwork.split_at_mut(nu);
                    T::geqrf(m, n, u, ldu, tau, wk)?;
                    let tau_c = tau.to_vec();
                    T::orgqr(m, n1 as i32, 1, u, ldu, &tau_c, wk)?;
                }
                copy_strided(mu, a, 0, 1, u, 0, 1);
            }
        }
        if rsvec {
            v[0] = cone;
        }
        let mut tbig = big;
        if scalem == zero {
            scalem = one;
        }
        if scalem < one {
            tbig = big * scalem;
        }
        if sva[0] < tbig {
            sva[0] = sva[0] / scalem;
            scalem = one;
        }
        rwork[0] = one / scalem;
        rwork[1] = one;
        if sva[0] != zero {
            iwork[0] = 1;
            iwork[1] = i32::from((sva[0] / scalem) >= sfmin);
        } else {
            iwork[0] = 0;
            iwork[1] = 0;
        }
        iwork[2] = 0;
        iwork[3] = -1;
        if errest {
            rwork[2] = one;
        }
        if lsvec && rsvec {
            rwork[3] = one;
            rwork[4] = one;
        }
        if l2tran {
            rwork[5] = zero;
            rwork[6] = zero;
        }
        return Ok(0);
    }
    let mut transp = false;
    let mut aatmax = -one;
    let mut aatmin = big;
    let mut temp1 = zero;
    if rowpiv || l2tran {
        if l2tran {
            for p in 1..=mu {
                let (mut xsc, mut t1) = (zero, one);
                lassq_strided::<T>(nu, a, ai(p, 1), lda_u, &mut xsc, &mut t1);
                temp1 = t1;
                rwork[mu + p - 1] = xsc * scalem;
                rwork[p - 1] = xsc * (scalem * temp1.sqrt());
                aatmax = aatmax.max(rwork[p - 1]);
                if rwork[p - 1] != zero {
                    aatmin = aatmin.min(rwork[p - 1]);
                }
            }
        } else {
            for p in 1..=mu {
                let ix = idamax_strided::<T>(nu, a, ai(p, 1), lda_u);
                rwork[mu + p - 1] = scalem * a[ai(p, ix)].modulus();
                aatmax = aatmax.max(rwork[mu + p - 1]);
                aatmin = aatmin.min(rwork[mu + p - 1]);
            }
        }
    }
    let mut entra = zero;
    let mut entrat = zero;
    if l2tran {
        let (mut xsc, mut t1) = (zero, one);
        lassq_strided::<R>(nu, sva, 0, 1, &mut xsc, &mut t1);
        temp1 = one / t1;
        entra = zero;
        for p in 1..=nu {
            let q = sva[p - 1] / xsc;
            let big1 = (q * q) * temp1;
            if big1 != zero {
                entra = entra + big1 * big1.ln();
            }
        }
        entra = -entra / R::from(n).unwrap().ln();
        entrat = zero;
        for p in 1..=mu {
            let q = rwork[p - 1] / xsc;
            let big1 = (q * q) * temp1;
            if big1 != zero {
                entrat = entrat + big1 * big1.ln();
            }
        }
        entrat = -entrat / R::from(m).unwrap().ln();
        transp = entrat < entra;
        if transp {
            for p in 1..nu {
                a[ai(p, p)] = a[ai(p, p)].conjugate();
                for q in (p + 1)..=nu {
                    let ct = a[ai(q, p)].conjugate();
                    a[ai(q, p)] = a[ai(p, q)].conjugate();
                    a[ai(p, q)] = ct;
                }
            }
            a[ai(nu, nu)] = a[ai(nu, nu)].conjugate();
            for p in 1..=nu {
                rwork[mu + p - 1] = sva[p - 1];
                sva[p - 1] = rwork[p - 1];
            }
            let t = aapp;
            aapp = aatmax;
            aatmax = t;
            let t = aaqq;
            aaqq = aatmin;
            aatmin = t;
            let kill = lsvec;
            lsvec = rsvec;
            rsvec = kill;
            if lsvec {
                n1 = nu;
            }
            rowpiv = true;
        }
    }
    let big1 = big.sqrt();
    temp1 = (big / R::from(n).unwrap()).sqrt();
    lascl_g(aapp, temp1, nu, sva, n);
    if aaqq > (aapp * sfmin) {
        aaqq = (aaqq / aapp) * temp1;
    } else {
        aaqq = (aaqq * temp1) / aapp;
    }
    temp1 = temp1 * scalem;
    <T as CJ>::lascl_kind(MatrixType::General, aapp, temp1, mu, nu, a, lda_u);
    let mut uscal1 = temp1;
    let mut uscal2 = aapp;
    let mut xsc;
    if l2kill {
        xsc = sfmin.sqrt();
    } else {
        xsc = small;
        if aaqq < sfmin.sqrt() && lsvec && rsvec {
            jracc = true;
        }
    }
    if aaqq < xsc {
        for p in 1..=nu {
            if sva[p - 1] < xsc {
                laset('A', mu, 1, czero, czero, a, ai(1, p), lda_u);
                sva[p - 1] = zero;
            }
        }
    }
    let mut iwoff = 0usize;
    if rowpiv {
        iwoff = if (lsvec && rsvec) && !jracc {
            2 * nu
        } else {
            nu
        };
        for p in 1..mu {
            let q = idamax_strided::<R>(mu - p + 1, rwork, mu + p - 1, 1) + p - 1;
            iwork[iwoff + p - 1] = q as i32;
            if p != q {
                temp1 = rwork[mu + p - 1];
                rwork[mu + p - 1] = rwork[mu + q - 1];
                rwork[mu + q - 1] = temp1;
            }
        }
        let ip: Vec<i32> = iwork[iwoff..iwoff + mu - 1].to_vec();
        laswp_w(nu, a, lda_u, mu, &ip, true);
    }
    for p in 0..nu {
        iwork[p] = 0;
    }
    {
        let (tau, wk) = cwork.split_at_mut(nu);
        T::geqp3(m, n, a, lda, &mut iwork[..nu], tau, wk, rwork)?;
    }
    let mut nr = 1usize;
    if l2aber {
        temp1 = R::from(n).unwrap().sqrt() * epsln;
        for p in 2..=nu {
            if a[ai(p, p)].modulus() >= (temp1 * a[ai(1, 1)].modulus()) {
                nr += 1;
            } else {
                break;
            }
        }
    } else if l2rank {
        temp1 = sfmin.sqrt();
        for p in 2..=nu {
            if a[ai(p, p)].modulus() < (epsln * a[ai(p - 1, p - 1)].modulus())
                || a[ai(p, p)].modulus() < small
                || (l2kill && a[ai(p, p)].modulus() < temp1)
            {
                break;
            }
            nr += 1;
        }
    } else {
        temp1 = sfmin.sqrt();
        for p in 2..=nu {
            if a[ai(p, p)].modulus() < small || (l2kill && a[ai(p, p)].modulus() < temp1) {
                break;
            }
            nr += 1;
        }
    }
    let mut almort = false;
    if nr == nu {
        let mut maxprj = one;
        for p in 2..=nu {
            temp1 = a[ai(p, p)].modulus() / sva[iwork[p - 1] as usize - 1];
            maxprj = maxprj.min(temp1);
        }
        if maxprj * maxprj >= one - R::from(n).unwrap() * epsln {
            almort = true;
        }
    }
    let mut sconda = -one;
    let mut condr1 = -one;
    let mut condr2 = -one;
    if errest {
        if nu == nr {
            if rsvec {
                lacpy('U', nu, nu, a, 0, lda_u, v, 0, ldv_u);
                for p in 1..=nu {
                    temp1 = sva[iwork[p - 1] as usize - 1];
                    dscal_strided::<T>(p, one / temp1, v, vi(1, p), 1);
                }
                let off = if lsvec { nu } else { 0 };
                temp1 = T::pocon(Uplo::Upper, n, v, ldv, &mut cwork[off..], rwork, &mut [])?;
            } else if lsvec {
                lacpy('U', nu, nu, a, 0, lda_u, u, 0, ldu_u);
                for p in 1..=nu {
                    temp1 = sva[iwork[p - 1] as usize - 1];
                    dscal_strided::<T>(p, one / temp1, u, ui(1, p), 1);
                }
                temp1 = T::pocon(Uplo::Upper, n, u, ldu, &mut cwork[nu..], rwork, &mut [])?;
            } else {
                lacpy('U', nu, nu, a, 0, lda_u, cwork, 0, nu);
                for p in 1..=nu {
                    temp1 = sva[iwork[p - 1] as usize - 1];
                    dscal_strided::<T>(p, one / temp1, cwork, (p - 1) * nu, 1);
                }
                let wmat: Vec<T> = cwork[..nu * nu].to_vec();
                temp1 = T::pocon(
                    Uplo::Upper,
                    n,
                    &wmat,
                    n,
                    &mut cwork[nu * nu..],
                    rwork,
                    &mut [],
                )?;
            }
            if temp1 != zero {
                sconda = one / temp1.sqrt();
            } else {
                sconda = -one;
            }
        } else {
            sconda = -one;
        }
    }
    l2pert = l2pert && (a[ai(1, 1)].fortran_div(a[ai(nr, nr)])).modulus() > big1.sqrt();
    let mut scalem_out = scalem;
    let mut numrank = 0i32;
    let mut info_out = 0i32;
    let nr_i = nr as i32;
    let rsq = |x: usize| R::from(x as i32).unwrap().sqrt();
    let gesvj_c_call = |joba: MatrixType,
                        jobu: JacobiU,
                        jobv: JacobiV,
                        mm: i32,
                        nn: i32,
                        aa: &mut [T],
                        lda_: i32,
                        sva: &mut [R],
                        mv: i32,
                        vv: &mut [T],
                        ldv_: i32,
                        cw: &mut [T],
                        rw: &mut [R]|
     -> Result<i32> {
        crate::gesvj::gesvj_c(
            joba,
            jobu,
            jobv,
            mm,
            nn,
            aa,
            lda_,
            sva,
            mv,
            vv,
            ldv_,
            cw,
            rw,
            big_from_sfmin,
        )
    };
    let nint = |x: R| x.round().to_i32().unwrap();

    if !(rsvec || lsvec) {
        // Singular values only.
        for p in 1..=nu.saturating_sub(1).min(nr) {
            copy_inplace(nu - p, a, ai(p, p + 1), lda_u, ai(p + 1, p), 1);
            conj_run(nu - p + 1, a, ai(p, p));
        }
        if nr == nu {
            a[ai(nu, nu)] = a[ai(nu, nu)].conjugate();
        }
        if !almort {
            if l2pert {
                xsc = epsln / R::from(n).unwrap();
                for q in 1..=nr {
                    let ct = rc(xsc * a[ai(q, q)].modulus());
                    for p in 1..=nu {
                        if (p > q && a[ai(p, q)].modulus() <= temp1) || p < q {
                            a[ai(p, q)] = ct;
                        }
                    }
                }
            } else {
                laset('U', nr - 1, nr - 1, czero, czero, a, ai(1, 2), lda_u);
            }
            {
                let (tau, wk) = cwork.split_at_mut(nu);
                T::geqrf(n, nr_i, a, lda, tau, wk)?;
            }
            for p in 1..nr {
                copy_inplace(nr - p, a, ai(p, p + 1), lda_u, ai(p + 1, p), 1);
                conj_run(nr - p + 1, a, ai(p, p));
            }
        }
        if l2pert {
            xsc = epsln / R::from(n).unwrap();
            for q in 1..=nr {
                let ct = rc(xsc * a[ai(q, q)].modulus());
                for p in 1..=nr {
                    if (p > q && a[ai(p, q)].modulus() <= temp1) || p < q {
                        a[ai(p, q)] = ct;
                    }
                }
            }
        } else {
            laset('U', nr - 1, nr - 1, czero, czero, a, ai(1, 2), lda_u);
        }
        info_out = gesvj_c_call(
            MatrixType::LowerTriangular,
            JacobiU::NoVectors,
            JacobiV::NoVectors,
            nr_i,
            nr_i,
            a,
            lda,
            sva,
            n,
            v,
            ldv,
            cwork,
            rwork,
        )?;
        scalem_out = rwork[0];
        numrank = nint(rwork[1]);
    } else if (rsvec && !lsvec && !jracc) || (jracc && !lsvec && nr != nu) {
        if almort {
            for p in 1..=nr {
                copy_strided(nu - p + 1, a, ai(p, p), lda_u, v, vi(p, p), 1);
                conj_run(nu - p + 1, v, vi(p, p));
            }
            laset('U', nr - 1, nr - 1, czero, czero, v, vi(1, 2), ldv_u);
            info_out = gesvj_c_call(
                MatrixType::LowerTriangular,
                JacobiU::Compute,
                JacobiV::NoVectors,
                n,
                nr_i,
                v,
                ldv,
                sva,
                nr_i,
                a,
                lda,
                cwork,
                rwork,
            )?;
            scalem_out = rwork[0];
            numrank = nint(rwork[1]);
        } else {
            laset('L', nr - 1, nr - 1, czero, czero, a, ai(2, 1), lda_u);
            {
                let (tau, wk) = cwork.split_at_mut(nu);
                T::gelqf(nr_i, n, a, lda, tau, wk)?;
            }
            lacpy('L', nr, nr, a, 0, lda_u, v, 0, ldv_u);
            laset('U', nr - 1, nr - 1, czero, czero, v, vi(1, 2), ldv_u);
            {
                let (left, wk) = cwork.split_at_mut(2 * nu);
                T::geqrf(nr_i, nr_i, v, ldv, &mut left[nu..], wk)?;
            }
            for p in 1..=nr {
                copy_inplace(nr - p + 1, v, vi(p, p), ldv_u, vi(p, p), 1);
                conj_run(nr - p + 1, v, vi(p, p));
            }
            laset('U', nr - 1, nr - 1, czero, czero, v, vi(1, 2), ldv_u);
            info_out = gesvj_c_call(
                MatrixType::LowerTriangular,
                JacobiU::Compute,
                JacobiV::NoVectors,
                nr_i,
                nr_i,
                v,
                ldv,
                sva,
                nr_i,
                u,
                ldu,
                &mut cwork[nu..],
                rwork,
            )?;
            scalem_out = rwork[0];
            numrank = nint(rwork[1]);
            if nr < nu {
                laset('A', nu - nr, nr, czero, czero, v, vi(nr + 1, 1), ldv_u);
                laset('A', nr, nu - nr, czero, czero, v, vi(1, nr + 1), ldv_u);
                laset(
                    'A',
                    nu - nr,
                    nu - nr,
                    czero,
                    cone,
                    v,
                    vi(nr + 1, nr + 1),
                    ldv_u,
                );
            }
            {
                let tau = cwork[..nu].to_vec();
                T::ormlq(
                    Side::Left,
                    Trans::ConjugateTranspose,
                    n,
                    n,
                    nr_i,
                    a,
                    lda,
                    &tau,
                    v,
                    ldv,
                    &mut cwork[nu..],
                )?;
            }
        }
        T::lapmr(false, n, n, v, ldv, &mut iwork[..nu]);
        if transp {
            lacpy('A', nu, nu, v, 0, ldv_u, u, 0, ldu_u);
        }
    } else if jracc && !lsvec && nr == nu {
        laset('L', nu - 1, nu - 1, czero, czero, a, ai(2, 1), lda_u);
        info_out = gesvj_c_call(
            MatrixType::UpperTriangular,
            JacobiU::NoVectors,
            JacobiV::Accumulate,
            n,
            n,
            a,
            lda,
            sva,
            n,
            v,
            ldv,
            cwork,
            rwork,
        )?;
        scalem_out = rwork[0];
        numrank = nint(rwork[1]);
        T::lapmr(false, n, n, v, ldv, &mut iwork[..nu]);
    } else if lsvec && !rsvec {
        for p in 1..=nr {
            copy_strided(nu - p + 1, a, ai(p, p), lda_u, u, ui(p, p), 1);
            conj_run(nu - p + 1, u, ui(p, p));
        }
        laset('U', nr - 1, nr - 1, czero, czero, u, ui(1, 2), ldu_u);
        {
            let (left, wk) = cwork.split_at_mut(2 * nu);
            T::geqrf(n, nr_i, u, ldu, &mut left[nu..], wk)?;
        }
        for p in 1..nr {
            copy_inplace(nr - p, u, ui(p, p + 1), ldu_u, ui(p + 1, p), 1);
            conj_run(nu - p + 1, u, ui(p, p));
        }
        laset('U', nr - 1, nr - 1, czero, czero, u, ui(1, 2), ldu_u);
        info_out = gesvj_c_call(
            MatrixType::LowerTriangular,
            JacobiU::Compute,
            JacobiV::NoVectors,
            nr_i,
            nr_i,
            u,
            ldu,
            sva,
            nr_i,
            a,
            lda,
            &mut cwork[nu..],
            rwork,
        )?;
        scalem_out = rwork[0];
        numrank = nint(rwork[1]);
        if nr < mu {
            laset('A', mu - nr, nr, czero, czero, u, ui(nr + 1, 1), ldu_u);
            if nr < n1 {
                laset('A', nr, n1 - nr, czero, czero, u, ui(1, nr + 1), ldu_u);
                laset(
                    'A',
                    mu - nr,
                    n1 - nr,
                    czero,
                    cone,
                    u,
                    ui(nr + 1, nr + 1),
                    ldu_u,
                );
            }
        }
        {
            let tau = cwork[..nu].to_vec();
            T::ormqr(
                Side::Left,
                Trans::NoTranspose,
                m,
                n1 as i32,
                n,
                a,
                lda,
                &tau,
                u,
                ldu,
                &mut cwork[nu..],
            )?;
        }
        if rowpiv {
            let ip: Vec<i32> = iwork[iwoff..iwoff + mu - 1].to_vec();
            laswp_w(n1, u, ldu_u, mu, &ip, false);
        }
        for p in 1..=n1 {
            let xs = one / nrm2_strided::<T>(mu, u, ui(1, p), 1);
            dscal_strided::<T>(mu, xs, u, ui(1, p), 1);
        }
        if transp {
            lacpy('A', nu, nu, u, 0, ldu_u, v, 0, ldv_u);
        }
    } else {
        // Both singular vector sets.
        let wb = 2 * nu + nu * nr + nr; // CWORK(2N+N*NR+NR+1)
        let permute_v = |v: &mut [T], cwork: &mut [T], iwork: &[i32], temp1: R| {
            for q in 1..=nu {
                for p in 1..=nu {
                    cwork[wb + iwork[p - 1] as usize - 1] = v[vi(p, q)];
                }
                for p in 1..=nu {
                    v[vi(p, q)] = cwork[wb + p - 1];
                }
                let xs = one / nrm2_strided::<T>(nu, v, vi(1, q), 1);
                if xs < (one - temp1) || xs > (one + temp1) {
                    dscal_strided::<T>(nu, xs, v, vi(1, q), 1);
                }
            }
        };
        if !jracc {
            if !almort {
                for p in 1..=nr {
                    copy_strided(nu - p + 1, a, ai(p, p), lda_u, v, vi(p, p), 1);
                    conj_run(nu - p + 1, v, vi(p, p));
                }
                if l2pert {
                    xsc = small.sqrt();
                    for q in 1..=nr {
                        let ct = rc(xsc * v[vi(q, q)].modulus());
                        for p in 1..=nu {
                            if (p > q && v[vi(p, q)].modulus() <= temp1) || p < q {
                                v[vi(p, q)] = ct;
                            }
                            if p < q {
                                v[vi(p, q)] = neg(v[vi(p, q)]);
                            }
                        }
                    }
                } else {
                    laset('U', nr - 1, nr - 1, czero, czero, v, vi(1, 2), ldv_u);
                }
                lacpy('L', nr, nr, v, 0, ldv_u, cwork, 2 * nu, nr);
                for p in 1..=nr {
                    let off = 2 * nu + (p - 1) * nr + p - 1;
                    temp1 = nrm2_strided::<T>(nr - p + 1, cwork, off, 1);
                    dscal_strided::<T>(nr - p + 1, one / temp1, cwork, off, 1);
                }
                {
                    let mat: Vec<T> = cwork[2 * nu..2 * nu + nr * nr].to_vec();
                    temp1 = T::pocon(
                        Uplo::Lower,
                        nr_i,
                        &mat,
                        nr_i,
                        &mut cwork[2 * nu + nr * nr..],
                        rwork,
                        &mut [],
                    )?;
                }
                condr1 = one / temp1.sqrt();
                let cond_ok = rsq(nr).sqrt();
                if condr1 < cond_ok {
                    {
                        let (left, wk) = cwork.split_at_mut(2 * nu);
                        T::geqrf(n, nr_i, v, ldv, &mut left[nu..], wk)?;
                    }
                    if l2pert {
                        xsc = small.sqrt() / epsln;
                        for p in 2..=nr {
                            for q in 1..p {
                                let ct = rc(xsc * v[vi(p, p)].modulus().min(v[vi(q, q)].modulus()));
                                if v[vi(q, p)].modulus() <= temp1 {
                                    v[vi(q, p)] = ct;
                                }
                            }
                        }
                    }
                    if nr != nu {
                        lacpy('A', nu, nr, v, 0, ldv_u, cwork, 2 * nu, nu);
                    }
                    for p in 1..nr {
                        copy_inplace(nr - p, v, vi(p, p + 1), ldv_u, vi(p + 1, p), 1);
                        conj_run(nr - p + 1, v, vi(p, p));
                    }
                    v[vi(nr, nr)] = v[vi(nr, nr)].conjugate();
                    condr2 = condr1;
                } else {
                    for p in 1..=nr {
                        iwork[nu + p - 1] = 0;
                    }
                    {
                        let (left, wk) = cwork.split_at_mut(2 * nu);
                        T::geqp3(
                            n,
                            nr_i,
                            v,
                            ldv,
                            &mut iwork[nu..nu + nr],
                            &mut left[nu..],
                            wk,
                            rwork,
                        )?;
                    }
                    if l2pert {
                        xsc = small.sqrt();
                        for p in 2..=nr {
                            for q in 1..p {
                                let ct = rc(xsc * v[vi(p, p)].modulus().min(v[vi(q, q)].modulus()));
                                if v[vi(q, p)].modulus() <= temp1 {
                                    v[vi(q, p)] = ct;
                                }
                            }
                        }
                    }
                    lacpy('A', nu, nr, v, 0, ldv_u, cwork, 2 * nu, nu);
                    if l2pert {
                        xsc = small.sqrt();
                        for p in 2..=nr {
                            for q in 1..p {
                                let ct = rc(xsc * v[vi(p, p)].modulus().min(v[vi(q, q)].modulus()));
                                v[vi(p, q)] = neg(ct);
                            }
                        }
                    } else {
                        laset('L', nr - 1, nr - 1, czero, czero, v, vi(2, 1), ldv_u);
                    }
                    {
                        let split = 2 * nu + nu * nr;
                        let (left, wk) = cwork.split_at_mut(split + nr);
                        T::gelqf(nr_i, nr_i, v, ldv, &mut left[split..], wk)?;
                    }
                    lacpy('L', nr, nr, v, 0, ldv_u, cwork, wb, nr);
                    for p in 1..=nr {
                        let off = wb + p - 1;
                        temp1 = nrm2_strided::<T>(p, cwork, off, nr);
                        dscal_strided::<T>(p, one / temp1, cwork, off, nr);
                    }
                    {
                        let mat: Vec<T> = cwork[wb..wb + nr * nr].to_vec();
                        temp1 = T::pocon(
                            Uplo::Lower,
                            nr_i,
                            &mat,
                            nr_i,
                            &mut cwork[wb + nr * nr..],
                            rwork,
                            &mut [],
                        )?;
                    }
                    condr2 = one / temp1.sqrt();
                    if condr2 >= cond_ok {
                        lacpy('U', nr, nr, v, 0, ldv_u, cwork, 2 * nu, nu);
                    }
                }
                if l2pert {
                    xsc = small.sqrt();
                    for q in 2..=nr {
                        let ct = v[vi(q, q)].scale_real(xsc);
                        for p in 1..q {
                            v[vi(p, q)] = neg(ct);
                        }
                    }
                } else {
                    laset('U', nr - 1, nr - 1, czero, czero, v, vi(1, 2), ldv_u);
                }
                if condr1 < cond_ok {
                    info_out = gesvj_c_call(
                        MatrixType::LowerTriangular,
                        JacobiU::Compute,
                        JacobiV::NoVectors,
                        nr_i,
                        nr_i,
                        v,
                        ldv,
                        sva,
                        nr_i,
                        u,
                        ldu,
                        &mut cwork[wb..],
                        rwork,
                    )?;
                    scalem_out = rwork[0];
                    numrank = nint(rwork[1]);
                    for p in 1..=nr {
                        copy_strided(nr, v, vi(1, p), 1, u, ui(1, p), 1);
                        dscal_strided::<T>(nr, sva[p - 1], v, vi(1, p), 1);
                    }
                    if nr == nu {
                        trsm_w(
                            Uplo::Upper,
                            Trans::NoTranspose,
                            nr,
                            nr,
                            a,
                            0,
                            lda_u,
                            v,
                            0,
                            ldv_u,
                        );
                    } else {
                        let mat: Vec<T> = cwork[2 * nu..].to_vec();
                        trsm_w(
                            Uplo::Upper,
                            Trans::ConjugateTranspose,
                            nr,
                            nr,
                            &mat,
                            0,
                            nu,
                            v,
                            0,
                            ldv_u,
                        );
                        if nr < nu {
                            laset('A', nu - nr, nr, czero, czero, v, vi(nr + 1, 1), ldv_u);
                            laset('A', nr, nu - nr, czero, czero, v, vi(1, nr + 1), ldv_u);
                            laset(
                                'A',
                                nu - nr,
                                nu - nr,
                                czero,
                                cone,
                                v,
                                vi(nr + 1, nr + 1),
                                ldv_u,
                            );
                        }
                        let mat: Vec<T> = cwork[2 * nu..2 * nu + nu * nr].to_vec();
                        let tau: Vec<T> = cwork[nu..nu + nr].to_vec();
                        T::ormqr(
                            Side::Left,
                            Trans::NoTranspose,
                            n,
                            n,
                            nr_i,
                            &mat,
                            n,
                            &tau,
                            v,
                            ldv,
                            &mut cwork[wb..],
                        )?;
                    }
                } else if condr2 < cond_ok {
                    info_out = gesvj_c_call(
                        MatrixType::LowerTriangular,
                        JacobiU::Compute,
                        JacobiV::NoVectors,
                        nr_i,
                        nr_i,
                        v,
                        ldv,
                        sva,
                        nr_i,
                        u,
                        ldu,
                        &mut cwork[wb..],
                        rwork,
                    )?;
                    scalem_out = rwork[0];
                    numrank = nint(rwork[1]);
                    for p in 1..=nr {
                        copy_strided(nr, v, vi(1, p), 1, u, ui(1, p), 1);
                        dscal_strided::<T>(nr, sva[p - 1], u, ui(1, p), 1);
                    }
                    {
                        let mat: Vec<T> = cwork[2 * nu..].to_vec();
                        trsm_w(
                            Uplo::Upper,
                            Trans::NoTranspose,
                            nr,
                            nr,
                            &mat,
                            0,
                            nu,
                            u,
                            0,
                            ldu_u,
                        );
                    }
                    for q in 1..=nr {
                        for p in 1..=nr {
                            cwork[wb + iwork[nu + p - 1] as usize - 1] = u[ui(p, q)];
                        }
                        for p in 1..=nr {
                            u[ui(p, q)] = cwork[wb + p - 1];
                        }
                    }
                    if nr < nu {
                        laset('A', nu - nr, nr, czero, czero, v, vi(nr + 1, 1), ldv_u);
                        laset('A', nr, nu - nr, czero, czero, v, vi(1, nr + 1), ldv_u);
                        laset(
                            'A',
                            nu - nr,
                            nu - nr,
                            czero,
                            cone,
                            v,
                            vi(nr + 1, nr + 1),
                            ldv_u,
                        );
                    }
                    let mat: Vec<T> = cwork[2 * nu..2 * nu + nu * nr].to_vec();
                    let tau: Vec<T> = cwork[nu..nu + nr].to_vec();
                    T::ormqr(
                        Side::Left,
                        Trans::NoTranspose,
                        n,
                        n,
                        nr_i,
                        &mat,
                        n,
                        &tau,
                        v,
                        ldv,
                        &mut cwork[wb..],
                    )?;
                } else {
                    info_out = gesvj_c_call(
                        MatrixType::LowerTriangular,
                        JacobiU::Compute,
                        JacobiV::Accumulate,
                        nr_i,
                        nr_i,
                        v,
                        ldv,
                        sva,
                        nr_i,
                        u,
                        ldu,
                        &mut cwork[wb..],
                        rwork,
                    )?;
                    scalem_out = rwork[0];
                    numrank = nint(rwork[1]);
                    if nr < nu {
                        laset('A', nu - nr, nr, czero, czero, v, vi(nr + 1, 1), ldv_u);
                        laset('A', nr, nu - nr, czero, czero, v, vi(1, nr + 1), ldv_u);
                        laset(
                            'A',
                            nu - nr,
                            nu - nr,
                            czero,
                            cone,
                            v,
                            vi(nr + 1, nr + 1),
                            ldv_u,
                        );
                    }
                    {
                        let mat: Vec<T> = cwork[2 * nu..2 * nu + nu * nr].to_vec();
                        let tau: Vec<T> = cwork[nu..nu + nr].to_vec();
                        T::ormqr(
                            Side::Left,
                            Trans::NoTranspose,
                            n,
                            n,
                            nr_i,
                            &mat,
                            n,
                            &tau,
                            v,
                            ldv,
                            &mut cwork[wb..],
                        )?;
                    }
                    {
                        let mat: Vec<T> = cwork[2 * nu..2 * nu + nu * nr].to_vec();
                        let tau: Vec<T> = cwork[2 * nu + nu * nr..2 * nu + nu * nr + nr].to_vec();
                        T::ormlq(
                            Side::Left,
                            Trans::ConjugateTranspose,
                            nr_i,
                            nr_i,
                            nr_i,
                            &mat,
                            n,
                            &tau,
                            u,
                            ldu,
                            &mut cwork[wb..],
                        )?;
                    }
                    for q in 1..=nr {
                        for p in 1..=nr {
                            cwork[wb + iwork[nu + p - 1] as usize - 1] = u[ui(p, q)];
                        }
                        for p in 1..=nr {
                            u[ui(p, q)] = cwork[wb + p - 1];
                        }
                    }
                }
                temp1 = R::from(n).unwrap().sqrt() * epsln;
                permute_v(v, cwork, iwork, temp1);
                if nr < mu {
                    laset('A', mu - nr, nr, czero, czero, u, ui(nr + 1, 1), ldu_u);
                    if nr < n1 {
                        laset('A', nr, n1 - nr, czero, czero, u, ui(1, nr + 1), ldu_u);
                        laset(
                            'A',
                            mu - nr,
                            n1 - nr,
                            czero,
                            cone,
                            u,
                            ui(nr + 1, nr + 1),
                            ldu_u,
                        );
                    }
                }
                {
                    let tau = cwork[..nu].to_vec();
                    T::ormqr(
                        Side::Left,
                        Trans::NoTranspose,
                        m,
                        n1 as i32,
                        n,
                        a,
                        lda,
                        &tau,
                        u,
                        ldu,
                        &mut cwork[nu..],
                    )?;
                }
                temp1 = R::from(m).unwrap().sqrt() * epsln;
                for p in 1..=nr {
                    xsc = one / nrm2_strided::<T>(mu, u, ui(1, p), 1);
                    if xsc < (one - temp1) || xsc > (one + temp1) {
                        dscal_strided::<T>(mu, xsc, u, ui(1, p), 1);
                    }
                }
                if rowpiv {
                    let ip: Vec<i32> = iwork[iwoff..iwoff + mu - 1].to_vec();
                    laswp_w(n1, u, ldu_u, mu, &ip, false);
                }
            } else {
                lacpy('U', nu, nu, a, 0, lda_u, cwork, nu, nu);
                if l2pert {
                    xsc = small.sqrt();
                    for p in 2..=nu {
                        let ct = cwork[nu + (p - 1) * nu + p - 1].scale_real(xsc);
                        for q in 1..p {
                            cwork[nu + (q - 1) * nu + p - 1] = neg(ct);
                        }
                    }
                } else {
                    laset('L', nu - 1, nu - 1, czero, czero, cwork, nu + 1, nu);
                }
                {
                    let (left, wk) = cwork.split_at_mut(nu + nu * nu);
                    info_out = gesvj_c_call(
                        MatrixType::UpperTriangular,
                        JacobiU::Compute,
                        JacobiV::NoVectors,
                        n,
                        n,
                        &mut left[nu..],
                        n,
                        sva,
                        n,
                        u,
                        ldu,
                        wk,
                        rwork,
                    )?;
                }
                scalem_out = rwork[0];
                numrank = nint(rwork[1]);
                for p in 1..=nu {
                    let src: Vec<T> = cwork[nu + (p - 1) * nu..nu + (p - 1) * nu + nu].to_vec();
                    copy_strided(nu, &src, 0, 1, u, ui(1, p), 1);
                    dscal_strided::<T>(nu, sva[p - 1], cwork, nu + (p - 1) * nu, 1);
                }
                {
                    let mut b: Vec<T> = cwork[nu..nu + nu * nu].to_vec();
                    trsm_w(
                        Uplo::Upper,
                        Trans::NoTranspose,
                        nu,
                        nu,
                        a,
                        0,
                        lda_u,
                        &mut b,
                        0,
                        nu,
                    );
                    cwork[nu..nu + nu * nu].copy_from_slice(&b);
                }
                for p in 1..=nu {
                    let ip = iwork[p - 1] as usize;
                    let src: Vec<T> = cwork.to_vec();
                    copy_strided(nu, &src, nu + p - 1, nu, v, vi(ip, 1), ldv_u);
                }
                temp1 = R::from(n).unwrap().sqrt() * epsln;
                for p in 1..=nu {
                    xsc = one / nrm2_strided::<T>(nu, v, vi(1, p), 1);
                    if xsc < (one - temp1) || xsc > (one + temp1) {
                        dscal_strided::<T>(nu, xsc, v, vi(1, p), 1);
                    }
                }
                if nu < mu {
                    laset('A', mu - nu, nu, czero, czero, u, ui(nu + 1, 1), ldu_u);
                    if nu < n1 {
                        laset('A', nu, n1 - nu, czero, czero, u, ui(1, nu + 1), ldu_u);
                        laset(
                            'A',
                            mu - nu,
                            n1 - nu,
                            czero,
                            cone,
                            u,
                            ui(nu + 1, nu + 1),
                            ldu_u,
                        );
                    }
                }
                {
                    let tau = cwork[..nu].to_vec();
                    T::ormqr(
                        Side::Left,
                        Trans::NoTranspose,
                        m,
                        n1 as i32,
                        n,
                        a,
                        lda,
                        &tau,
                        u,
                        ldu,
                        &mut cwork[nu..],
                    )?;
                }
                temp1 = R::from(m).unwrap().sqrt() * epsln;
                for p in 1..=n1 {
                    xsc = one / nrm2_strided::<T>(mu, u, ui(1, p), 1);
                    if xsc < (one - temp1) || xsc > (one + temp1) {
                        dscal_strided::<T>(mu, xsc, u, ui(1, p), 1);
                    }
                }
                if rowpiv {
                    let ip: Vec<i32> = iwork[iwoff..iwoff + mu - 1].to_vec();
                    laswp_w(n1, u, ldu_u, mu, &ip, false);
                }
            }
        } else {
            // Jacobi on the full n x r factor (JOBV = J).
            for p in 1..=nr {
                copy_strided(nu - p + 1, a, ai(p, p), lda_u, v, vi(p, p), 1);
                conj_run(nu - p + 1, v, vi(p, p));
            }
            if l2pert {
                xsc = (small / epsln).sqrt();
                for q in 1..=nr {
                    let ct = rc(xsc * v[vi(q, q)].modulus());
                    for p in 1..=nu {
                        if (p > q && v[vi(p, q)].modulus() <= temp1) || p < q {
                            v[vi(p, q)] = ct;
                        }
                        if p < q {
                            v[vi(p, q)] = neg(v[vi(p, q)]);
                        }
                    }
                }
            } else {
                laset('U', nr - 1, nr - 1, czero, czero, v, vi(1, 2), ldv_u);
            }
            {
                let (left, wk) = cwork.split_at_mut(2 * nu);
                T::geqrf(n, nr_i, v, ldv, &mut left[nu..], wk)?;
            }
            lacpy('L', nu, nr, v, 0, ldv_u, cwork, 2 * nu, nu);
            for p in 1..=nr {
                copy_strided(nr - p + 1, v, vi(p, p), ldv_u, u, ui(p, p), 1);
                conj_run(nr - p + 1, u, ui(p, p));
            }
            if l2pert {
                xsc = (small / epsln).sqrt();
                for q in 2..=nr {
                    for p in 1..q {
                        let ct = rc(xsc * u[ui(p, p)].modulus().min(u[ui(q, q)].modulus()));
                        u[ui(p, q)] = neg(ct);
                    }
                }
            } else {
                laset('U', nr - 1, nr - 1, czero, czero, u, ui(1, 2), ldu_u);
            }
            {
                let wj = 2 * nu + nu * nr;
                info_out = gesvj_c_call(
                    MatrixType::LowerTriangular,
                    JacobiU::Compute,
                    JacobiV::Accumulate,
                    nr_i,
                    nr_i,
                    u,
                    ldu,
                    sva,
                    n,
                    v,
                    ldv,
                    &mut cwork[wj..],
                    rwork,
                )?;
                scalem_out = rwork[0];
                numrank = nint(rwork[1]);
            }
            if nr < nu {
                laset('A', nu - nr, nr, czero, czero, v, vi(nr + 1, 1), ldv_u);
                laset('A', nr, nu - nr, czero, czero, v, vi(1, nr + 1), ldv_u);
                laset(
                    'A',
                    nu - nr,
                    nu - nr,
                    czero,
                    cone,
                    v,
                    vi(nr + 1, nr + 1),
                    ldv_u,
                );
            }
            {
                let mat: Vec<T> = cwork[2 * nu..2 * nu + nu * nr].to_vec();
                let tau: Vec<T> = cwork[nu..nu + nr].to_vec();
                T::ormqr(
                    Side::Left,
                    Trans::NoTranspose,
                    n,
                    n,
                    nr_i,
                    &mat,
                    n,
                    &tau,
                    v,
                    ldv,
                    &mut cwork[wb..],
                )?;
            }
            temp1 = R::from(n).unwrap().sqrt() * epsln;
            permute_v(v, cwork, iwork, temp1);
            if nr < mu {
                laset('A', mu - nr, nr, czero, czero, u, ui(nr + 1, 1), ldu_u);
                if nr < n1 {
                    laset('A', nr, n1 - nr, czero, czero, u, ui(1, nr + 1), ldu_u);
                    laset(
                        'A',
                        mu - nr,
                        n1 - nr,
                        czero,
                        cone,
                        u,
                        ui(nr + 1, nr + 1),
                        ldu_u,
                    );
                }
            }
            {
                let tau = cwork[..nu].to_vec();
                T::ormqr(
                    Side::Left,
                    Trans::NoTranspose,
                    m,
                    n1 as i32,
                    n,
                    a,
                    lda,
                    &tau,
                    u,
                    ldu,
                    &mut cwork[nu..],
                )?;
            }
            if rowpiv {
                let ip: Vec<i32> = iwork[iwoff..iwoff + mu - 1].to_vec();
                laswp_w(n1, u, ldu_u, mu, &ip, false);
            }
        }
        if transp {
            for p in 1..=nu {
                for i in 0..nu {
                    std::mem::swap(&mut u[ui(1, p) + i], &mut v[vi(1, p) + i]);
                }
            }
        }
    }
    if uscal2 <= (big / sva[0]) * uscal1 {
        lascl_g(uscal1, uscal2, nr, sva, n);
        uscal1 = one;
        uscal2 = one;
    }
    if nr < nu {
        for p in (nr + 1)..=nu {
            sva[p - 1] = zero;
        }
    }
    rwork[0] = uscal2 * scalem_out;
    rwork[1] = uscal1;
    if errest {
        rwork[2] = sconda;
    }
    if lsvec && rsvec {
        rwork[3] = condr1;
        rwork[4] = condr2;
    }
    if l2tran {
        rwork[5] = entra;
        rwork[6] = entrat;
    }
    iwork[0] = nr_i;
    iwork[1] = numrank;
    iwork[2] = warning;
    iwork[3] = if transp { 1 } else { -1 };
    Ok(info_out)
}
