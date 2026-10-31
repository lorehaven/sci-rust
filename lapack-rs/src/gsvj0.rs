//! Pre-processor for the Jacobi SVD driver: applies Jacobi rotations to the
//! columns of `A·diag(D)` (`sgsvj0`, `dgsvj0`).
//!
//! # Purpose
//! `gsvj0` applies one-sided block Jacobi rotations in the same way as
//! [`crate::gesvj`] does, but without checking convergence.
//!
//! # Arguments
//! - `jobv`: [`JacobiV`]: accumulate (`V`), apply to the supplied `V` (`A`) or
//!   do not form the right vectors (`N`).
//! - `m`, `n`, `a`, `lda`: The `m`-by-`n` matrix `A` (`n <= m`).
//! - `d`, `sva`: The column scalings and the scaled column norms.
//! - `mv`, `v`, `ldv`: Rows of `V` and the matrix itself.
//! - `eps`, `sfmin`, `tol`, `nsweep`: Machine constants, rotation threshold and
//!   the maximum number of sweeps.
//! - `work`: Workspace of at least `m` entries.
//!
//! # Errors
//! The reference reports `INFO = -1..-16`; here the position of the offending
//! argument in this signature is reported instead, with the reference's `INFO`
//! numbering noted in the reason.
//!
//! # Returns
//! `Ok(0)` on convergence, `Ok(nsweep - 1)` otherwise.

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
    clippy::many_single_char_names,
    clippy::missing_const_for_fn,
    clippy::mut_range_bound,
    clippy::needless_late_init,
    clippy::needless_pass_by_ref_mut,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::suboptimal_flops,
    clippy::suspicious_operation_groupings,
    clippy::too_long_first_doc_paragraph,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_wraps,
    clippy::useless_let_if_seq,
    unused_assignments
)]

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::helpers::jacobi::{
    Ops, axpy_cols, axpy_work, copy_col, dot_cols, dot_work, lascl_g, lascl_g_col, nrm2_col,
    rotm_cols, scaled_col, sva_norm, swap_cols,
};
use crate::helpers::jacobi_c::{
    CJ, axpy_work_c, copy_col_c, dotc_a_work, dotc_cols, dotc_work_a, nrm2_col_c, rot_cols,
    sva_norm_c, swap_cols_c,
};
use crate::helpers::sum_squares::SumSqScale;
use crate::options::JacobiV;

macro_rules! gsvj0_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            jobv: JacobiV,
            m: i32,
            n: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            d: &mut FortranArray<$t>,
            sva: &mut FortranArray<$t>,
            mv: i32,
            v: &mut FortranArray<$t>,
            ldv: i32,
            eps: $t,
            sfmin: $t,
            tol: $t,
            nsweep: i32,
            work: &mut FortranArray<$t>,
        ) -> Result<i32> {
            gsvj0(
                jobv, m, n, a.get_data_mut(), lda, d.get_data_mut(), sva.get_data_mut(), mv,
                v.get_data_mut(), ldv, eps, sfmin, tol, nsweep, work.get_data_mut(),
            )
        }
    };
}

gsvj0_wrapper!(
    /// Real Single Precision implementation of gsvj0
    sgsvj0,
    f32
);
gsvj0_wrapper!(
    /// Real Double Precision implementation of gsvj0
    dgsvj0,
    f64
);

/// The kernel on flat slices.
pub(crate) fn gsvj0<R: RealScalar + SumSqScale + Ops>(
    jobv: JacobiV,
    m: i32,
    n: i32,
    a: &mut [R],
    lda: i32,
    d: &mut [R],
    sva: &mut [R],
    mv: i32,
    v: &mut [R],
    ldv: i32,
    eps: R,
    sfmin: R,
    tol: R,
    nsweep: i32,
    work: &mut [R],
) -> Result<i32> {
    let applv = jobv == JacobiV::Apply;
    let mut rsvec = jobv == JacobiV::Accumulate;
    let bad = |pos, reason| Err(LapackError::invalid_argument(pos, reason));
    if m < 0 {
        return bad(2, "M must be non-negative (INFO -2)");
    } else if n < 0 || n > m {
        return bad(3, "N must satisfy 0 <= N <= M (INFO -3)");
    } else if lda < m {
        return bad(5, "LDA must be at least M (INFO -5)");
    } else if (rsvec || applv) && mv < 0 {
        return bad(8, "MV must be non-negative (INFO -8)");
    } else if (rsvec && ldv < n) || (applv && ldv < mv) {
        return bad(10, "LDV is too small (INFO -10)");
    } else if tol <= eps {
        return bad(13, "TOL must exceed EPS (INFO -13)");
    } else if nsweep < 0 {
        return bad(14, "NSWEEP must be non-negative (INFO -14)");
    } else if (work.len() as i32) < m {
        return bad(15, "WORK must hold at least M entries (INFO -16)");
    }
    let mut mvl = 0;
    if rsvec {
        mvl = n;
    } else if applv {
        mvl = mv;
    }
    rsvec = rsvec || applv;

    let emptsw = (n / 2) * (n - 1 + n % 2);
    let outcome = sweeps(
        &SweepParams {
            m,
            n,
            lda,
            ldv,
            mvl,
            rsvec,
            eps,
            sfmin,
            tol,
            big: R::one() / sfmin,
            nsweep,
            emptsw,
            swband: 0,
            blskip: 8.min(n) * 8.min(n) + 1,
            conv: R::from(n).unwrap(),
        },
        a,
        d,
        sva,
        v,
        work,
    );
    let converged = outcome.converged;
    let (ldu, ldvu) = (lda as usize, ldv as usize);
    let mu = m as usize;
    let mvlu = mvl as usize;
    let ac = |c: i32| (c as usize - 1) * ldu;
    let vc = |c: i32| (c as usize - 1) * ldvu;
    let info = if converged { 0 } else { nsweep - 1 };

    // Sort the columns by decreasing SVA.
    for p in 1..n {
        let q = idamax_slice(&sva[(p as usize - 1)..n as usize]) + p - 1;
        if p != q {
            sva.swap(p as usize - 1, q as usize - 1);
            d.swap(p as usize - 1, q as usize - 1);
            swap_cols(a, mu, ac(p), ac(q));
            if rsvec {
                swap_cols(v, mvlu, vc(p), vc(q));
            }
        }
    }
    Ok(info)
}

/// `IDAMAX` on a dense slice (1-based result).
pub(crate) fn idamax_slice<R: RealScalar + SumSqScale>(x: &[R]) -> i32 {
    let v = crate::helpers::blocks::vector(x);
    crate::blas::iamax::iamax_real(x.len() as i32, &v, 1)
}

/// The constants driving one run of Jacobi sweeps.
pub(crate) struct SweepParams<R> {
    pub m: i32,
    pub n: i32,
    pub lda: i32,
    pub ldv: i32,
    pub mvl: i32,
    pub rsvec: bool,
    pub eps: R,
    pub sfmin: R,
    pub tol: R,
    /// `BIG`: `1/SFMIN` for `gsvj0`, `DLAMCH('Overflow')` for `gesvj`.
    pub big: R,
    pub nsweep: i32,
    pub emptsw: i32,
    pub swband: i32,
    pub blskip: i32,
    /// `DBLE(N)` or `SQRT(DBLE(N))`: the factor in the stopping test.
    pub conv: R,
}

/// What the sweeps ended with.
#[allow(dead_code)]
pub(crate) struct SweepOutcome<R> {
    pub converged: bool,
    /// The value of the sweep index when the loop ended.
    pub sweep: i32,
    pub mxaapq: R,
    pub mxsinj: R,
}

/// The block Jacobi sweeps shared by `gsvj0` and `gesvj`: `d` holds the
/// column scalings, `work` the `m`-element scratch column.
pub(crate) fn sweeps<R: Ops>(
    prm: &SweepParams<R>,
    a: &mut [R],
    d: &mut [R],
    sva: &mut [R],
    v: &mut [R],
    work: &mut [R],
) -> SweepOutcome<R> {
    let SweepParams {
        m,
        n,
        lda,
        ldv,
        mvl,
        rsvec,
        eps,
        sfmin,
        tol,
        big,
        nsweep,
        emptsw,
        mut swband,
        blskip,
        conv,
    } = *prm;
    let (zero, half, one) = (R::zero(), R::from(0.5).unwrap(), R::one());
    let rooteps = eps.sqrt();
    let rootsfmin = sfmin.sqrt();
    let small = sfmin / eps;
    let rootbig = one / rootsfmin;
    let bigtheta = one / rooteps;
    let roottol = tol.sqrt();
    let dn = R::from(n).unwrap();
    let mut fastr3 = zero; // FASTR(3) = H21
    let mut fastr4 = zero; // FASTR(4) = H12 (FASTR(1) = 0: the "H11 = H22 = 1" form)
    let kbl = 8.min(n);
    let mut nbl = if kbl > 0 { n / kbl } else { 0 };
    if nbl * kbl != n {
        nbl += 1;
    }
    let rowskip = 5.min(kbl);
    let lkahead = 1;
    let mut notrot;
    let mut pskipped;
    let mut mxaapq = zero;
    let mut mxsinj = zero;
    let mut converged = false;
    let mut i_out = nsweep + 1;
    let (ldu, ldvu) = (lda as usize, ldv as usize);
    let mu = m as usize;
    let mvlu = mvl as usize;
    // 0-based offset of column `c` (1-based) in A and V.
    let ac = |c: i32| (c as usize - 1) * ldu;
    let vc = |c: i32| (c as usize - 1) * ldvu;

    // Rotation of columns p, q of A (length m) and V (length mvl) by FASTR.
    macro_rules! rotm_pq {
        ($p:expr, $q:expr) => {{
            rotm_cols(a, mu, ac($p), ac($q), fastr3, fastr4);
            if rsvec {
                rotm_cols(v, mvlu, vc($p), vc($q), fastr3, fastr4);
            }
        }};
    }
    // y(p) += alpha * x(q) on A and V.
    macro_rules! axpy_pq {
        ($alpha:expr, $x:expr, $y:expr) => {{
            let alpha: R = $alpha;
            axpy_cols(a, mu, alpha, ac($x), ac($y));
            if rsvec {
                axpy_cols(v, mvlu, alpha, vc($x), vc($y));
            }
        }};
    }

    'sweeps: for i in 1..=nsweep {
        mxaapq = zero;
        mxsinj = zero;
        let mut iswrot = 0;
        notrot = 0;
        pskipped = 0;
        for ibr in 1..=nbl {
            let mut igl = (ibr - 1) * kbl + 1;
            for ir1 in 0..=lkahead.min(nbl - ibr) {
                igl += ir1 * kbl;
                for p in igl..=(igl + kbl - 1).min(n - 1) {
                    // Find the column of largest norm and swap it into place.
                    let q = idamax_slice(&sva[(p as usize - 1)..n as usize]) + p - 1;
                    if p != q {
                        swap_cols(a, mu, ac(p), ac(q));
                        if rsvec {
                            swap_cols(v, mvlu, vc(p), vc(q));
                        }
                        sva.swap(p as usize - 1, q as usize - 1);
                        d.swap(p as usize - 1, q as usize - 1);
                    }
                    let mut aapp;
                    if ir1 == 0 {
                        let sp = sva[p as usize - 1];
                        if sp < rootbig && sp > rootsfmin {
                            sva[p as usize - 1] = nrm2_col(a, mu, ac(p)) * d[p as usize - 1];
                        } else {
                            sva[p as usize - 1] = sva_norm(a, mu, ac(p), d[p as usize - 1]);
                        }
                        aapp = sva[p as usize - 1];
                    } else {
                        aapp = sva[p as usize - 1];
                    }

                    if aapp > zero {
                        pskipped = 0;
                        'q2002: for q in (p + 1)..=(igl + kbl - 1).min(n) {
                            let aaqq = sva[q as usize - 1];
                            if aaqq > zero {
                                let aapp0 = aapp;
                                let rotok;
                                let aapq;
                                let (dp, dq) = (d[p as usize - 1], d[q as usize - 1]);
                                if aaqq >= one {
                                    rotok = (small * aapp) <= aaqq;
                                    if aapp < (big / aaqq) {
                                        aapq =
                                            (dot_cols(a, mu, ac(p), ac(q)) * dp * dq / aaqq) / aapp;
                                    } else {
                                        scaled_col(a, mu, ac(p), aapp, dp, work);
                                        aapq = dot_work(work, a, mu, ac(q)) * dq / aaqq;
                                    }
                                } else {
                                    rotok = aapp <= (aaqq / small);
                                    if aapp > (small / aaqq) {
                                        aapq =
                                            (dot_cols(a, mu, ac(p), ac(q)) * dp * dq / aaqq) / aapp;
                                    } else {
                                        scaled_col(a, mu, ac(q), aaqq, dq, work);
                                        aapq = dot_work(work, a, mu, ac(p)) * dp / aapp;
                                    }
                                }
                                mxaapq = mxaapq.max(aapq.abs());
                                if aapq.abs() > tol {
                                    if ir1 == 0 {
                                        notrot = 0;
                                        pskipped = 0;
                                        iswrot += 1;
                                    }
                                    if rotok {
                                        let mut aqoap = aaqq / aapp;
                                        let mut apoaq = aapp / aaqq;
                                        let theta = -half * (aqoap - apoaq).abs() / aapq;
                                        if theta.abs() > bigtheta {
                                            let t = half / theta;
                                            fastr3 = t * d[p as usize - 1] / d[q as usize - 1];
                                            fastr4 = -t * d[q as usize - 1] / d[p as usize - 1];
                                            rotm_pq!(p, q);
                                            sva[q as usize - 1] =
                                                aaqq * zero.max(one + t * apoaq * aapq).sqrt();
                                            aapp = aapp * zero.max(one - t * aqoap * aapq).sqrt();
                                            mxsinj = mxsinj.max(t.abs());
                                        } else {
                                            let thsign = -one.copysign(aapq);
                                            let t = one
                                                / (theta + thsign * (one + theta * theta).sqrt());
                                            let cs = (one / (one + t * t)).sqrt();
                                            let sn = t * cs;
                                            mxsinj = mxsinj.max(sn.abs());
                                            sva[q as usize - 1] =
                                                aaqq * zero.max(one + t * apoaq * aapq).sqrt();
                                            aapp = aapp * zero.max(one - t * aqoap * aapq).sqrt();
                                            apoaq = d[p as usize - 1] / d[q as usize - 1];
                                            aqoap = d[q as usize - 1] / d[p as usize - 1];
                                            let (pi, qi) = (p as usize - 1, q as usize - 1);
                                            if d[pi] >= one {
                                                if d[qi] >= one {
                                                    fastr3 = t * apoaq;
                                                    fastr4 = -t * aqoap;
                                                    d[pi] = d[pi] * cs;
                                                    d[qi] = d[qi] * cs;
                                                    rotm_pq!(p, q);
                                                } else {
                                                    axpy_pq!(-t * aqoap, q, p);
                                                    axpy_pq!(cs * sn * apoaq, p, q);
                                                    d[pi] = d[pi] * cs;
                                                    d[qi] = d[qi] / cs;
                                                }
                                            } else if d[qi] >= one {
                                                axpy_pq!(t * apoaq, p, q);
                                                axpy_pq!(-cs * sn * aqoap, q, p);
                                                d[pi] = d[pi] / cs;
                                                d[qi] = d[qi] * cs;
                                            } else if d[pi] >= d[qi] {
                                                axpy_pq!(-t * aqoap, q, p);
                                                axpy_pq!(cs * sn * apoaq, p, q);
                                                d[pi] = d[pi] * cs;
                                                d[qi] = d[qi] / cs;
                                            } else {
                                                axpy_pq!(t * apoaq, p, q);
                                                axpy_pq!(-cs * sn * aqoap, q, p);
                                                d[pi] = d[pi] / cs;
                                                d[qi] = d[qi] * cs;
                                            }
                                        }
                                    } else {
                                        // Rotation of p against q with rescaled copies.
                                        copy_col(a, mu, ac(p), work);
                                        lascl_g(aapp, one, mu, work, lda);
                                        lascl_g_col(aaqq, one, mu, a, ac(q), lda);
                                        let temp1 = -aapq * d[p as usize - 1] / d[q as usize - 1];
                                        axpy_work(temp1, work, a, mu, ac(q));
                                        lascl_g_col(one, aaqq, mu, a, ac(q), lda);
                                        sva[q as usize - 1] =
                                            aaqq * zero.max(one - aapq * aapq).sqrt();
                                        mxsinj = mxsinj.max(sfmin);
                                    }
                                    // Recompute SVA(q) and AAPP if they lost accuracy.
                                    let ratio = sva[q as usize - 1] / aaqq;
                                    if ratio * ratio <= rooteps {
                                        if aaqq < rootbig && aaqq > rootsfmin {
                                            sva[q as usize - 1] =
                                                nrm2_col(a, mu, ac(q)) * d[q as usize - 1];
                                        } else {
                                            sva[q as usize - 1] =
                                                sva_norm(a, mu, ac(q), d[q as usize - 1]);
                                        }
                                    }
                                    if (aapp / aapp0) <= rooteps {
                                        if aapp < rootbig && aapp > rootsfmin {
                                            aapp = nrm2_col(a, mu, ac(p)) * d[p as usize - 1];
                                        } else {
                                            aapp = sva_norm(a, mu, ac(p), d[p as usize - 1]);
                                        }
                                        sva[p as usize - 1] = aapp;
                                    }
                                } else {
                                    if ir1 == 0 {
                                        notrot += 1;
                                    }
                                    pskipped += 1;
                                }
                            } else {
                                if ir1 == 0 {
                                    notrot += 1;
                                }
                                pskipped += 1;
                            }
                            if i <= swband && pskipped > rowskip {
                                if ir1 == 0 {
                                    aapp = -aapp;
                                }
                                notrot = 0;
                                break 'q2002;
                            }
                        }
                        sva[p as usize - 1] = aapp;
                    } else {
                        sva[p as usize - 1] = aapp;
                        if ir1 == 0 && aapp == zero {
                            notrot = notrot + (igl + kbl - 1).min(n) - p;
                        }
                    }
                }
            }
            igl = (ibr - 1) * kbl + 1;
            'jbc: for jbc in (ibr + 1)..=nbl {
                let jgl = (jbc - 1) * kbl + 1;
                let mut ijblsk = 0;
                for p in igl..=(igl + kbl - 1).min(n) {
                    let mut aapp = sva[p as usize - 1];
                    if aapp > zero {
                        pskipped = 0;
                        'q2200: for q in jgl..=(jgl + kbl - 1).min(n) {
                            let aaqq = sva[q as usize - 1];
                            if aaqq > zero {
                                let aapp0 = aapp;
                                let rotok;
                                let aapq;
                                let (dp, dq) = (d[p as usize - 1], d[q as usize - 1]);
                                if aaqq >= one {
                                    if aapp >= aaqq {
                                        rotok = (small * aapp) <= aaqq;
                                    } else {
                                        rotok = (small * aaqq) <= aapp;
                                    }
                                    if aapp < (big / aaqq) {
                                        aapq =
                                            (dot_cols(a, mu, ac(p), ac(q)) * dp * dq / aaqq) / aapp;
                                    } else {
                                        scaled_col(a, mu, ac(p), aapp, dp, work);
                                        aapq = dot_work(work, a, mu, ac(q)) * dq / aaqq;
                                    }
                                } else {
                                    if aapp >= aaqq {
                                        rotok = aapp <= (aaqq / small);
                                    } else {
                                        rotok = aaqq <= (aapp / small);
                                    }
                                    if aapp > (small / aaqq) {
                                        aapq =
                                            (dot_cols(a, mu, ac(p), ac(q)) * dp * dq / aaqq) / aapp;
                                    } else {
                                        scaled_col(a, mu, ac(q), aaqq, dq, work);
                                        aapq = dot_work(work, a, mu, ac(p)) * dp / aapp;
                                    }
                                }
                                mxaapq = mxaapq.max(aapq.abs());
                                if aapq.abs() > tol {
                                    notrot = 0;
                                    pskipped = 0;
                                    iswrot += 1;
                                    if rotok {
                                        let mut aqoap = aaqq / aapp;
                                        let mut apoaq = aapp / aaqq;
                                        let mut theta = -half * (aqoap - apoaq).abs() / aapq;
                                        if aaqq > aapp0 {
                                            theta = -theta;
                                        }
                                        if theta.abs() > bigtheta {
                                            let t = half / theta;
                                            fastr3 = t * d[p as usize - 1] / d[q as usize - 1];
                                            fastr4 = -t * d[q as usize - 1] / d[p as usize - 1];
                                            rotm_pq!(p, q);
                                            sva[q as usize - 1] =
                                                aaqq * zero.max(one + t * apoaq * aapq).sqrt();
                                            aapp = aapp * zero.max(one - t * aqoap * aapq).sqrt();
                                            mxsinj = mxsinj.max(t.abs());
                                        } else {
                                            let mut thsign = -one.copysign(aapq);
                                            if aaqq > aapp0 {
                                                thsign = -thsign;
                                            }
                                            let t = one
                                                / (theta + thsign * (one + theta * theta).sqrt());
                                            let cs = (one / (one + t * t)).sqrt();
                                            let sn = t * cs;
                                            mxsinj = mxsinj.max(sn.abs());
                                            sva[q as usize - 1] =
                                                aaqq * zero.max(one + t * apoaq * aapq).sqrt();
                                            aapp = aapp * zero.max(one - t * aqoap * aapq).sqrt();
                                            apoaq = d[p as usize - 1] / d[q as usize - 1];
                                            aqoap = d[q as usize - 1] / d[p as usize - 1];
                                            let (pi, qi) = (p as usize - 1, q as usize - 1);
                                            if d[pi] >= one {
                                                if d[qi] >= one {
                                                    fastr3 = t * apoaq;
                                                    fastr4 = -t * aqoap;
                                                    d[pi] = d[pi] * cs;
                                                    d[qi] = d[qi] * cs;
                                                    rotm_pq!(p, q);
                                                } else {
                                                    axpy_pq!(-t * aqoap, q, p);
                                                    axpy_pq!(cs * sn * apoaq, p, q);
                                                    d[pi] = d[pi] * cs;
                                                    d[qi] = d[qi] / cs;
                                                }
                                            } else if d[qi] >= one {
                                                axpy_pq!(t * apoaq, p, q);
                                                axpy_pq!(-cs * sn * aqoap, q, p);
                                                d[pi] = d[pi] / cs;
                                                d[qi] = d[qi] * cs;
                                            } else if d[pi] >= d[qi] {
                                                axpy_pq!(-t * aqoap, q, p);
                                                axpy_pq!(cs * sn * apoaq, p, q);
                                                d[pi] = d[pi] * cs;
                                                d[qi] = d[qi] / cs;
                                            } else {
                                                axpy_pq!(t * apoaq, p, q);
                                                axpy_pq!(-cs * sn * aqoap, q, p);
                                                d[pi] = d[pi] / cs;
                                                d[qi] = d[qi] * cs;
                                            }
                                        }
                                    } else if aapp > aaqq {
                                        copy_col(a, mu, ac(p), work);
                                        lascl_g(aapp, one, mu, work, lda);
                                        lascl_g_col(aaqq, one, mu, a, ac(q), lda);
                                        let temp1 = -aapq * d[p as usize - 1] / d[q as usize - 1];
                                        axpy_work(temp1, work, a, mu, ac(q));
                                        lascl_g_col(one, aaqq, mu, a, ac(q), lda);
                                        sva[q as usize - 1] =
                                            aaqq * zero.max(one - aapq * aapq).sqrt();
                                        mxsinj = mxsinj.max(sfmin);
                                    } else {
                                        copy_col(a, mu, ac(q), work);
                                        lascl_g(aaqq, one, mu, work, lda);
                                        lascl_g_col(aapp, one, mu, a, ac(p), lda);
                                        let temp1 = -aapq * d[q as usize - 1] / d[p as usize - 1];
                                        axpy_work(temp1, work, a, mu, ac(p));
                                        lascl_g_col(one, aapp, mu, a, ac(p), lda);
                                        sva[p as usize - 1] =
                                            aapp * zero.max(one - aapq * aapq).sqrt();
                                        mxsinj = mxsinj.max(sfmin);
                                    }
                                    let ratio = sva[q as usize - 1] / aaqq;
                                    if ratio * ratio <= rooteps {
                                        if aaqq < rootbig && aaqq > rootsfmin {
                                            sva[q as usize - 1] =
                                                nrm2_col(a, mu, ac(q)) * d[q as usize - 1];
                                        } else {
                                            sva[q as usize - 1] =
                                                sva_norm(a, mu, ac(q), d[q as usize - 1]);
                                        }
                                    }
                                    let ratio = aapp / aapp0;
                                    if ratio * ratio <= rooteps {
                                        if aapp < rootbig && aapp > rootsfmin {
                                            aapp = nrm2_col(a, mu, ac(p)) * d[p as usize - 1];
                                        } else {
                                            aapp = sva_norm(a, mu, ac(p), d[p as usize - 1]);
                                        }
                                        sva[p as usize - 1] = aapp;
                                    }
                                } else {
                                    notrot += 1;
                                    pskipped += 1;
                                    ijblsk += 1;
                                }
                            } else {
                                notrot += 1;
                                pskipped += 1;
                                ijblsk += 1;
                            }
                            if i <= swband && ijblsk >= blskip {
                                sva[p as usize - 1] = aapp;
                                notrot = 0;
                                break 'jbc;
                            }
                            if i <= swband && pskipped > rowskip {
                                aapp = -aapp;
                                notrot = 0;
                                break 'q2200;
                            }
                        }
                        sva[p as usize - 1] = aapp;
                    } else {
                        if aapp == zero {
                            notrot = notrot + (jgl + kbl - 1).min(n) - jgl + 1;
                        }
                        if aapp < zero {
                            notrot = 0;
                        }
                    }
                }
            }
            for p in igl..=(igl + kbl - 1).min(n) {
                sva[p as usize - 1] = sva[p as usize - 1].abs();
            }
        }
        let nl = n as usize - 1;
        if sva[nl] < rootbig && sva[nl] > rootsfmin {
            sva[nl] = nrm2_col(a, mu, ac(n)) * d[nl];
        } else {
            sva[nl] = sva_norm(a, mu, ac(n), d[nl]);
        }
        if i < swband && (mxaapq <= roottol || iswrot <= n) {
            swband = i;
        }
        if i > swband + 1 && mxaapq < conv * tol && dn * mxaapq * mxsinj < tol {
            converged = true;
            i_out = i;
            break 'sweeps;
        }
        if notrot >= emptsw {
            converged = true;
            i_out = i;
            break 'sweeps;
        }
    }
    SweepOutcome {
        converged,
        sweep: i_out,
        mxaapq,
        mxsinj,
    }
}

/// Constants for the complex sweeps (`D` is complex, the column norms do not
/// carry it).
pub(crate) fn sweeps_c<R: Ops, T: CJ + Scalar<Real = R>>(
    prm: &SweepParams<R>,
    a: &mut [T],
    d: &mut [T],
    sva: &mut [R],
    v: &mut [T],
    work: &mut [T],
) -> SweepOutcome<R> {
    let SweepParams {
        m,
        n,
        lda,
        ldv,
        mvl,
        rsvec,
        eps,
        sfmin,
        tol,
        big,
        nsweep,
        emptsw,
        mut swband,
        blskip,
        conv,
    } = *prm;
    let (zero, half, one) = (R::zero(), R::from(0.5).unwrap(), R::one());
    let rooteps = eps.sqrt();
    let rootsfmin = sfmin.sqrt();
    let small = sfmin / eps;
    let rootbig = one / rootsfmin;
    let bigtheta = one / rooteps;
    let roottol = tol.sqrt();
    let dn = R::from(n).unwrap();
    let rc = |r: R| T::from_real(r);
    let neg = |z: T| z.scale_real(-one);
    let kbl = 8.min(n);
    let mut nbl = if kbl > 0 { n / kbl } else { 0 };
    if nbl * kbl != n {
        nbl += 1;
    }
    let rowskip = 5.min(kbl);
    let lkahead = 1;
    let mut notrot;
    let mut pskipped;
    let mut mxaapq = zero;
    let mut mxsinj = zero;
    let mut converged = false;
    let mut i_out = nsweep + 1;
    let (ldu, ldvu) = (lda as usize, ldv as usize);
    let mu = m as usize;
    let mvlu = mvl as usize;
    let ac = |c: i32| (c as usize - 1) * ldu;
    let vc = |c: i32| (c as usize - 1) * ldvu;

    // ZROT on columns p, q of A and V with cosine `cs` and sine `ompq̄·t`.
    macro_rules! rot_pq {
        ($p:expr, $q:expr, $cs:expr, $s:expr) => {{
            rot_cols(a, mu, ac($p), ac($q), $cs, $s);
            if rsvec {
                rot_cols(v, mvlu, vc($p), vc($q), $cs, $s);
            }
        }};
    }

    'sweeps: for i in 1..=nsweep {
        mxaapq = zero;
        mxsinj = zero;
        let mut iswrot = 0;
        notrot = 0;
        pskipped = 0;
        for ibr in 1..=nbl {
            let mut igl = (ibr - 1) * kbl + 1;
            for ir1 in 0..=lkahead.min(nbl - ibr) {
                igl += ir1 * kbl;
                for p in igl..=(igl + kbl - 1).min(n - 1) {
                    let q = idamax_slice(&sva[(p as usize - 1)..n as usize]) + p - 1;
                    if p != q {
                        swap_cols_c(a, mu, ac(p), ac(q));
                        if rsvec {
                            swap_cols_c(v, mvlu, vc(p), vc(q));
                        }
                        sva.swap(p as usize - 1, q as usize - 1);
                        d.swap(p as usize - 1, q as usize - 1);
                    }
                    let mut aapp;
                    if ir1 == 0 {
                        let sp = sva[p as usize - 1];
                        if sp < rootbig && sp > rootsfmin {
                            sva[p as usize - 1] = nrm2_col_c(a, mu, ac(p));
                        } else {
                            sva[p as usize - 1] = sva_norm_c(a, mu, ac(p));
                        }
                        aapp = sva[p as usize - 1];
                    } else {
                        aapp = sva[p as usize - 1];
                    }
                    if aapp > zero {
                        pskipped = 0;
                        'q2002: for q in (p + 1)..=(igl + kbl - 1).min(n) {
                            let aaqq = sva[q as usize - 1];
                            if aaqq > zero {
                                let aapp0 = aapp;
                                let rotok;
                                let aapq: T;
                                if aaqq >= one {
                                    rotok = (small * aapp) <= aaqq;
                                    if aapp < (big / aaqq) {
                                        aapq = dotc_cols(a, mu, ac(p), ac(q))
                                            .fortran_div(rc(aaqq))
                                            .fortran_div(rc(aapp));
                                    } else {
                                        copy_col_c(a, mu, ac(p), work);
                                        T::lascl_g(aapp, one, mu, 1, &mut work[..mu]);
                                        aapq =
                                            dotc_work_a(work, a, mu, ac(q)).fortran_div(rc(aaqq));
                                    }
                                } else {
                                    rotok = aapp <= (aaqq / small);
                                    if aapp > (small / aaqq) {
                                        aapq = dotc_cols(a, mu, ac(p), ac(q))
                                            .fortran_div(rc(aapp))
                                            .fortran_div(rc(aaqq));
                                    } else {
                                        copy_col_c(a, mu, ac(q), work);
                                        T::lascl_g(aaqq, one, mu, 1, &mut work[..mu]);
                                        aapq =
                                            dotc_a_work(a, work, mu, ac(p)).fortran_div(rc(aapp));
                                    }
                                }
                                let aapq1 = -aapq.modulus();
                                mxaapq = mxaapq.max(-aapq1);
                                if aapq1.abs() > tol {
                                    let ompq = aapq.fortran_div(rc(aapq.modulus()));
                                    if ir1 == 0 {
                                        notrot = 0;
                                        pskipped = 0;
                                        iswrot += 1;
                                    }
                                    if rotok {
                                        let aqoap = aaqq / aapp;
                                        let apoaq = aapp / aaqq;
                                        let theta = -half * (aqoap - apoaq).abs() / aapq1;
                                        if theta.abs() > bigtheta {
                                            let t = half / theta;
                                            let cs = one;
                                            rot_pq!(p, q, cs, ompq.conjugate() * rc(t));
                                            sva[q as usize - 1] =
                                                aaqq * zero.max(one + t * apoaq * aapq1).sqrt();
                                            aapp = aapp * zero.max(one - t * aqoap * aapq1).sqrt();
                                            mxsinj = mxsinj.max(t.abs());
                                        } else {
                                            let thsign = -one.copysign(aapq1);
                                            let t = one
                                                / (theta + thsign * (one + theta * theta).sqrt());
                                            let cs = (one / (one + t * t)).sqrt();
                                            let sn = t * cs;
                                            mxsinj = mxsinj.max(sn.abs());
                                            sva[q as usize - 1] =
                                                aaqq * zero.max(one + t * apoaq * aapq1).sqrt();
                                            aapp = aapp * zero.max(one - t * aqoap * aapq1).sqrt();
                                            rot_pq!(p, q, cs, ompq.conjugate() * rc(sn));
                                        }
                                        d[p as usize - 1] = neg(d[q as usize - 1] * ompq);
                                    } else {
                                        copy_col_c(a, mu, ac(p), work);
                                        T::lascl_g(aapp, one, mu, 1, &mut work[..mu]);
                                        T::lascl_g(aaqq, one, mu, 1, &mut a[ac(q)..ac(q) + mu]);
                                        axpy_work_c(neg(aapq), work, a, mu, ac(q));
                                        T::lascl_g(one, aaqq, mu, 1, &mut a[ac(q)..ac(q) + mu]);
                                        sva[q as usize - 1] =
                                            aaqq * zero.max(one - aapq1 * aapq1).sqrt();
                                        mxsinj = mxsinj.max(sfmin);
                                    }
                                    let ratio = sva[q as usize - 1] / aaqq;
                                    if ratio * ratio <= rooteps {
                                        if aaqq < rootbig && aaqq > rootsfmin {
                                            sva[q as usize - 1] = nrm2_col_c(a, mu, ac(q));
                                        } else {
                                            sva[q as usize - 1] = sva_norm_c(a, mu, ac(q));
                                        }
                                    }
                                    if (aapp / aapp0) <= rooteps {
                                        if aapp < rootbig && aapp > rootsfmin {
                                            aapp = nrm2_col_c(a, mu, ac(p));
                                        } else {
                                            aapp = sva_norm_c(a, mu, ac(p));
                                        }
                                        sva[p as usize - 1] = aapp;
                                    }
                                } else {
                                    if ir1 == 0 {
                                        notrot += 1;
                                    }
                                    pskipped += 1;
                                }
                            } else {
                                if ir1 == 0 {
                                    notrot += 1;
                                }
                                pskipped += 1;
                            }
                            if i <= swband && pskipped > rowskip {
                                if ir1 == 0 {
                                    aapp = -aapp;
                                }
                                notrot = 0;
                                break 'q2002;
                            }
                        }
                        sva[p as usize - 1] = aapp;
                    } else {
                        sva[p as usize - 1] = aapp;
                        if ir1 == 0 && aapp == zero {
                            notrot = notrot + (igl + kbl - 1).min(n) - p;
                        }
                    }
                }
            }
            igl = (ibr - 1) * kbl + 1;
            'jbc: for jbc in (ibr + 1)..=nbl {
                let jgl = (jbc - 1) * kbl + 1;
                let mut ijblsk = 0;
                for p in igl..=(igl + kbl - 1).min(n) {
                    let mut aapp = sva[p as usize - 1];
                    if aapp > zero {
                        pskipped = 0;
                        'q2200: for q in jgl..=(jgl + kbl - 1).min(n) {
                            let aaqq = sva[q as usize - 1];
                            if aaqq > zero {
                                let aapp0 = aapp;
                                let rotok;
                                let aapq: T;
                                if aaqq >= one {
                                    if aapp >= aaqq {
                                        rotok = (small * aapp) <= aaqq;
                                    } else {
                                        rotok = (small * aaqq) <= aapp;
                                    }
                                    if aapp < (big / aaqq) {
                                        aapq = dotc_cols(a, mu, ac(p), ac(q))
                                            .fortran_div(rc(aaqq))
                                            .fortran_div(rc(aapp));
                                    } else {
                                        copy_col_c(a, mu, ac(p), work);
                                        T::lascl_g(aapp, one, mu, 1, &mut work[..mu]);
                                        aapq =
                                            dotc_work_a(work, a, mu, ac(q)).fortran_div(rc(aaqq));
                                    }
                                } else {
                                    if aapp >= aaqq {
                                        rotok = aapp <= (aaqq / small);
                                    } else {
                                        rotok = aaqq <= (aapp / small);
                                    }
                                    if aapp > (small / aaqq) {
                                        aapq = dotc_cols(a, mu, ac(p), ac(q))
                                            .fortran_div(rc(aaqq.max(aapp)))
                                            .fortran_div(rc(aaqq.min(aapp)));
                                    } else {
                                        copy_col_c(a, mu, ac(q), work);
                                        T::lascl_g(aaqq, one, mu, 1, &mut work[..mu]);
                                        aapq =
                                            dotc_a_work(a, work, mu, ac(p)).fortran_div(rc(aapp));
                                    }
                                }
                                let aapq1 = -aapq.modulus();
                                mxaapq = mxaapq.max(-aapq1);
                                if aapq1.abs() > tol {
                                    let ompq = aapq.fortran_div(rc(aapq.modulus()));
                                    notrot = 0;
                                    pskipped = 0;
                                    iswrot += 1;
                                    if rotok {
                                        let aqoap = aaqq / aapp;
                                        let apoaq = aapp / aaqq;
                                        let mut theta = -half * (aqoap - apoaq).abs() / aapq1;
                                        if aaqq > aapp0 {
                                            theta = -theta;
                                        }
                                        if theta.abs() > bigtheta {
                                            let t = half / theta;
                                            let cs = one;
                                            rot_pq!(p, q, cs, ompq.conjugate() * rc(t));
                                            sva[q as usize - 1] =
                                                aaqq * zero.max(one + t * apoaq * aapq1).sqrt();
                                            aapp = aapp * zero.max(one - t * aqoap * aapq1).sqrt();
                                            mxsinj = mxsinj.max(t.abs());
                                        } else {
                                            let mut thsign = -one.copysign(aapq1);
                                            if aaqq > aapp0 {
                                                thsign = -thsign;
                                            }
                                            let t = one
                                                / (theta + thsign * (one + theta * theta).sqrt());
                                            let cs = (one / (one + t * t)).sqrt();
                                            let sn = t * cs;
                                            mxsinj = mxsinj.max(sn.abs());
                                            sva[q as usize - 1] =
                                                aaqq * zero.max(one + t * apoaq * aapq1).sqrt();
                                            aapp = aapp * zero.max(one - t * aqoap * aapq1).sqrt();
                                            rot_pq!(p, q, cs, ompq.conjugate() * rc(sn));
                                        }
                                        d[p as usize - 1] = neg(d[q as usize - 1] * ompq);
                                    } else if aapp > aaqq {
                                        copy_col_c(a, mu, ac(p), work);
                                        T::lascl_g(aapp, one, mu, 1, &mut work[..mu]);
                                        T::lascl_g(aaqq, one, mu, 1, &mut a[ac(q)..ac(q) + mu]);
                                        axpy_work_c(neg(aapq), work, a, mu, ac(q));
                                        T::lascl_g(one, aaqq, mu, 1, &mut a[ac(q)..ac(q) + mu]);
                                        sva[q as usize - 1] =
                                            aaqq * zero.max(one - aapq1 * aapq1).sqrt();
                                        mxsinj = mxsinj.max(sfmin);
                                    } else {
                                        copy_col_c(a, mu, ac(q), work);
                                        T::lascl_g(aaqq, one, mu, 1, &mut work[..mu]);
                                        T::lascl_g(aapp, one, mu, 1, &mut a[ac(p)..ac(p) + mu]);
                                        axpy_work_c(neg(aapq.conjugate()), work, a, mu, ac(p));
                                        T::lascl_g(one, aapp, mu, 1, &mut a[ac(p)..ac(p) + mu]);
                                        sva[p as usize - 1] =
                                            aapp * zero.max(one - aapq1 * aapq1).sqrt();
                                        mxsinj = mxsinj.max(sfmin);
                                    }
                                    let ratio = sva[q as usize - 1] / aaqq;
                                    if ratio * ratio <= rooteps {
                                        if aaqq < rootbig && aaqq > rootsfmin {
                                            sva[q as usize - 1] = nrm2_col_c(a, mu, ac(q));
                                        } else {
                                            sva[q as usize - 1] = sva_norm_c(a, mu, ac(q));
                                        }
                                    }
                                    let ratio = aapp / aapp0;
                                    if ratio * ratio <= rooteps {
                                        if aapp < rootbig && aapp > rootsfmin {
                                            aapp = nrm2_col_c(a, mu, ac(p));
                                        } else {
                                            aapp = sva_norm_c(a, mu, ac(p));
                                        }
                                        sva[p as usize - 1] = aapp;
                                    }
                                } else {
                                    notrot += 1;
                                    pskipped += 1;
                                    ijblsk += 1;
                                }
                            } else {
                                notrot += 1;
                                pskipped += 1;
                                ijblsk += 1;
                            }
                            if i <= swband && ijblsk >= blskip {
                                sva[p as usize - 1] = aapp;
                                notrot = 0;
                                break 'jbc;
                            }
                            if i <= swband && pskipped > rowskip {
                                aapp = -aapp;
                                notrot = 0;
                                break 'q2200;
                            }
                        }
                        sva[p as usize - 1] = aapp;
                    } else {
                        if aapp == zero {
                            notrot = notrot + (jgl + kbl - 1).min(n) - jgl + 1;
                        }
                        if aapp < zero {
                            notrot = 0;
                        }
                    }
                }
            }
            for p in igl..=(igl + kbl - 1).min(n) {
                sva[p as usize - 1] = sva[p as usize - 1].abs();
            }
        }
        let nl = n as usize - 1;
        if sva[nl] < rootbig && sva[nl] > rootsfmin {
            sva[nl] = nrm2_col_c(a, mu, ac(n));
        } else {
            sva[nl] = sva_norm_c(a, mu, ac(n));
        }
        if i < swband && (mxaapq <= roottol || iswrot <= n) {
            swband = i;
        }
        if i > swband + 1 && mxaapq < conv * tol && dn * mxaapq * mxsinj < tol {
            converged = true;
            i_out = i;
            break 'sweeps;
        }
        if notrot >= emptsw {
            converged = true;
            i_out = i;
            break 'sweeps;
        }
    }
    SweepOutcome {
        converged,
        sweep: i_out,
        mxaapq,
        mxsinj,
    }
}

macro_rules! gsvj0_complex_wrapper {
    ($(#[$doc:meta])* $name:ident, $r:ty) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            jobv: JacobiV,
            m: i32,
            n: i32,
            a: &mut FortranArray<num_core::complex::Complex<$r>>,
            lda: i32,
            d: &mut FortranArray<num_core::complex::Complex<$r>>,
            sva: &mut FortranArray<$r>,
            mv: i32,
            v: &mut FortranArray<num_core::complex::Complex<$r>>,
            ldv: i32,
            eps: $r,
            sfmin: $r,
            tol: $r,
            nsweep: i32,
            work: &mut FortranArray<num_core::complex::Complex<$r>>,
        ) -> Result<i32> {
            gsvj0_c(
                jobv, m, n, a.get_data_mut(), lda, d.get_data_mut(), sva.get_data_mut(), mv,
                v.get_data_mut(), ldv, eps, sfmin, tol, nsweep, work.get_data_mut(),
            )
        }
    };
}

gsvj0_complex_wrapper!(
    /// Complex Single Precision implementation of gsvj0
    cgsvj0,
    f32
);
gsvj0_complex_wrapper!(
    /// Complex Double Precision implementation of gsvj0
    zgsvj0,
    f64
);

/// The complex kernel on flat slices.
pub(crate) fn gsvj0_c<R: Ops, T: CJ + Scalar<Real = R>>(
    jobv: JacobiV,
    m: i32,
    n: i32,
    a: &mut [T],
    lda: i32,
    d: &mut [T],
    sva: &mut [R],
    mv: i32,
    v: &mut [T],
    ldv: i32,
    eps: R,
    sfmin: R,
    tol: R,
    nsweep: i32,
    work: &mut [T],
) -> Result<i32> {
    let applv = jobv == JacobiV::Apply;
    let mut rsvec = jobv == JacobiV::Accumulate;
    let bad = |pos, reason| Err(LapackError::invalid_argument(pos, reason));
    if m < 0 {
        return bad(2, "M must be non-negative (INFO -2)");
    } else if n < 0 || n > m {
        return bad(3, "N must satisfy 0 <= N <= M (INFO -3)");
    } else if lda < m {
        return bad(5, "LDA must be at least M (INFO -5)");
    } else if (rsvec || applv) && mv < 0 {
        return bad(8, "MV must be non-negative (INFO -8)");
    } else if (rsvec && ldv < n) || (applv && ldv < mv) {
        return bad(10, "LDV is too small (INFO -10)");
    } else if tol <= eps {
        return bad(13, "TOL must exceed EPS (INFO -13)");
    } else if nsweep < 0 {
        return bad(14, "NSWEEP must be non-negative (INFO -14)");
    } else if (work.len() as i32) < m {
        return bad(15, "WORK must hold at least M entries (INFO -16)");
    }
    let mut mvl = 0;
    if rsvec {
        mvl = n;
    } else if applv {
        mvl = mv;
    }
    rsvec = rsvec || applv;
    let emptsw = (n / 2) * (n - 1 + n % 2);
    let kbl = 8.min(n);
    let outcome = sweeps_c(
        &SweepParams {
            m,
            n,
            lda,
            ldv,
            mvl,
            rsvec,
            eps,
            sfmin,
            tol,
            big: R::one() / sfmin,
            nsweep,
            emptsw,
            swband: 0,
            blskip: kbl * kbl,
            conv: R::from(n).unwrap().sqrt(),
        },
        a,
        d,
        sva,
        v,
        work,
    );
    let info = if outcome.converged { 0 } else { nsweep - 1 };
    let (ldu, ldvu) = (lda as usize, ldv as usize);
    let (mu, mvlu) = (m as usize, mvl as usize);
    let ac = |c: i32| (c as usize - 1) * ldu;
    let vc = |c: i32| (c as usize - 1) * ldvu;
    for p in 1..n {
        let q = idamax_slice(&sva[(p as usize - 1)..n as usize]) + p - 1;
        if p != q {
            sva.swap(p as usize - 1, q as usize - 1);
            d.swap(p as usize - 1, q as usize - 1);
            swap_cols_c(a, mu, ac(p), ac(q));
            if rsvec {
                swap_cols_c(v, mvlu, vc(p), vc(q));
            }
        }
    }
    Ok(info)
}
