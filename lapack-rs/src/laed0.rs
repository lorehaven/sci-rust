//! Computes all eigenvalues and corresponding eigenvectors of a symmetric
//! tridiagonal matrix using the divide and conquer method.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `laed0` computes all eigenvalues and corresponding eigenvectors of a
//! symmetric tridiagonal matrix using the divide and conquer method: the
//! matrix is split into subproblems no larger than the crossover size, each
//! solved by [`crate::steqr`], and the pieces are merged back with
//! [`crate::laed1`] (`icompq = 2`) or [`crate::laed7`] (`icompq = 0, 1`).
//! The forms are `slaed0` and `dlaed0`.
//!
//! # Arguments
//! - `icompq`: `0` eigenvalues only; `1` eigenvalues and eigenvectors of the
//!   original dense matrix (`qsiz` rows); `2` eigenvalues and eigenvectors
//!   of the tridiagonal matrix.
//! - `qsiz`: The dimension of the orthogonal matrix used to reduce the dense
//!   matrix to tridiagonal form (`icompq = 1`).
//! - `n`: The dimension of the tridiagonal matrix.
//! - `d`, `e`: The diagonal and off-diagonal; `d` returns the eigenvalues in
//!   ascending order (`e` is destroyed).
//! - `q`, `ldq`: `[in,out]` (`icompq` 1: the orthogonal reduction matrix on
//!   entry and the eigenvectors on exit; `icompq` 2: the eigenvectors).
//! - `qstore`, `ldqs`: Workspace (`icompq` 1).
//! - `work`, `iwork`: Workspace (sizes as in the reference).
//!
//! # Errors
//! Validates `icompq` (1), `qsiz` (2), `n` (3), `ldq` (7) and `ldqs` (9).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)` with `i > 0`: the algorithm failed to compute
//! an eigenvalue while working on the submatrix lying in rows and columns
//! `i/(n+1)` through `mod(i, n+1)`.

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
    clippy::useless_let_if_seq
)]

use fortran_array::prelude::*;

use crate::blas::gemm::gemm;
use crate::blas::nrm2::{dnrm2, snrm2};
use crate::error::{LapackError, Result};
use crate::ilaenv::ilaenv;
use crate::laed1::laed1;
use crate::laed4::{dlaed4_k, slaed4_k};
use crate::laed7::laed7;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lapy2::{dlapy2, slapy2};
use crate::options::{Compz, Trans};
use crate::steqr::{dsteqr, ssteqr};

type Steqr<R> = fn(
    Compz,
    i32,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    i32,
    &mut FortranArray<R>,
) -> Result<i32>;

/// Kernel services for one precision.
pub(crate) struct Laed0Kit<R: RealScalar> {
    pub name: &'static str,
    pub eps: R,
    pub lapy2: fn(R, R) -> R,
    pub laed4: fn(i32, i32, &[R], &[R], &mut [R], R) -> (R, i32),
    pub nrm2: fn(i32, &FortranArray<R>, i32) -> R,
    pub steqr: Steqr<R>,
}

pub(crate) fn kit_s() -> Laed0Kit<f32> {
    Laed0Kit {
        name: "SLAED0",
        eps: slamch(MachineParam::Eps),
        lapy2: slapy2,
        laed4: slaed4_k,
        nrm2: snrm2,
        steqr: ssteqr,
    }
}
pub(crate) fn kit_d() -> Laed0Kit<f64> {
    Laed0Kit {
        name: "DLAED0",
        eps: dlamch(MachineParam::Eps),
        lapy2: dlapy2,
        laed4: dlaed4_k,
        nrm2: dnrm2,
        steqr: dsteqr,
    }
}

macro_rules! laed0_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $kit:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            icompq: i32,
            qsiz: i32,
            n: i32,
            d: &mut FortranArray<$t>,
            e: &mut FortranArray<$t>,
            q: &mut FortranArray<$t>,
            ldq: i32,
            qstore: &mut FortranArray<$t>,
            ldqs: i32,
            work: &mut FortranArray<$t>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            laed0(
                icompq, qsiz, n, d.get_data_mut(), e.get_data_mut(), q.get_data_mut(), ldq,
                qstore.get_data_mut(), ldqs, work.get_data_mut(), iwork.get_data_mut(), &$kit(),
            )
        }
    };
}

laed0_wrapper!(
    /// Real Single Precision implementation of laed0
    slaed0,
    f32,
    kit_s
);
laed0_wrapper!(
    /// Real Double Precision implementation of laed0
    dlaed0,
    f64,
    kit_d
);

/// `steqr('I', ...)` on a window of flat slices.
fn steqr_i<R: RealScalar + Number>(
    kit: &Laed0Kit<R>,
    matsiz: usize,
    d: &mut [R],
    e: &mut [R],
    z: &mut [R],
    ldz: usize,
) -> Result<i32> {
    let mut dv = FortranArray::new(&d[..matsiz], &[matsiz]);
    let mut ev = FortranArray::new(
        &e[..matsiz.saturating_sub(1).max(1)],
        &[matsiz.saturating_sub(1).max(1)],
    );
    let mut zv = FortranArray::new(&vec![R::zero(); matsiz * matsiz], &[matsiz, matsiz]);
    // Only the leading matsiz x matsiz block is written (compz = 'I'), but
    // copy what is there so untouched entries survive the round trip.
    for j in 0..matsiz {
        zv.get_data_mut()[j * matsiz..j * matsiz + matsiz]
            .copy_from_slice(&z[j * ldz..j * ldz + matsiz]);
    }
    let mut wv = FortranArray::new(
        &vec![R::zero(); (2 * matsiz).saturating_sub(2).max(1)],
        &[(2 * matsiz).saturating_sub(2).max(1)],
    );
    let info = (kit.steqr)(
        Compz::Identity,
        matsiz as i32,
        &mut dv,
        &mut ev,
        &mut zv,
        matsiz as i32,
        &mut wv,
    )?;
    d[..matsiz].copy_from_slice(dv.get_data());
    if matsiz > 1 {
        e[..matsiz - 1].copy_from_slice(&ev.get_data()[..matsiz - 1]);
    }
    for j in 0..matsiz {
        z[j * ldz..j * ldz + matsiz]
            .copy_from_slice(&zv.get_data()[j * matsiz..j * matsiz + matsiz]);
    }
    Ok(info)
}

pub(crate) fn laed0<R: RealScalar + Number>(
    icompq: i32,
    qsiz: i32,
    n: i32,
    d: &mut [R],
    e: &mut [R],
    q: &mut [R],
    ldq: i32,
    qstore: &mut [R],
    ldqs: i32,
    work: &mut [R],
    iwork: &mut [i32],
    kit: &Laed0Kit<R>,
) -> Result<i32> {
    if !(0..=2).contains(&icompq) {
        return Err(LapackError::invalid_argument(1, "ICOMPQ must be 0, 1 or 2"));
    }
    if icompq == 1 && qsiz < 0.max(n) {
        return Err(LapackError::invalid_argument(2, "QSIZ must be at least N"));
    }
    if n < 0 {
        return Err(LapackError::invalid_argument(3, "N must be non-negative"));
    }
    if ldq < 1.max(n) {
        return Err(LapackError::invalid_argument(
            7,
            "LDQ must be at least max(1, N)",
        ));
    }
    if ldqs < 1.max(n) {
        return Err(LapackError::invalid_argument(
            9,
            "LDQS must be at least max(1, N)",
        ));
    }
    if n == 0 {
        return Ok(0);
    }
    let (zero, one) = (R::zero(), R::one());
    let two = one + one;
    let smlsiz = ilaenv(9, kit.name, " ", 0, 0, 0, 0);
    let nu = n as usize;
    let (ld, lds) = (ldq as usize, ldqs as usize);

    // Determine the size and placement of the submatrices, and save in the
    // leading elements of IWORK.
    iwork[0] = n;
    let mut subpbs = 1usize;
    let mut tlvls = 0i32;
    while iwork[subpbs - 1] > smlsiz {
        for j in (1..=subpbs).rev() {
            iwork[2 * j - 1] = (iwork[j - 1] + 1) / 2;
            iwork[2 * j - 2] = iwork[j - 1] / 2;
        }
        tlvls += 1;
        subpbs *= 2;
    }
    for j in 2..=subpbs {
        iwork[j - 1] += iwork[j - 2];
    }
    // Divide the matrix into SUBPBS submatrices of size at most SMLSIZ+1
    // using rank-1 modifications (cuts).
    let spm1 = subpbs - 1;
    for i in 1..=spm1 {
        let submat = (iwork[i - 1] + 1) as usize;
        let smm1 = submat - 1;
        d[smm1 - 1] = d[smm1 - 1] - e[smm1 - 1].abs();
        d[submat - 1] = d[submat - 1] - e[smm1 - 1].abs();
    }
    let indxq = 4 * nu + 3;
    let (mut iprmpt, mut iperm, mut iqptr, mut igivpt, mut igivcl, mut igivnm, mut iq, mut iwrem) = (
        0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize,
    );
    if icompq != 2 {
        // Set up workspaces for eigenvalues only/accumulate new vectors routine.
        let temp = R::from(n).expect("fits").ln() / two.ln();
        let mut lgn = temp.to_i32().unwrap_or(0);
        if (1i64 << lgn) < i64::from(n) {
            lgn += 1;
        }
        if (1i64 << lgn) < i64::from(n) {
            lgn += 1;
        }
        let lg = lgn as usize;
        iprmpt = indxq + nu + 1;
        iperm = iprmpt + nu * lg;
        iqptr = iperm + nu * lg;
        igivpt = iqptr + nu + 2;
        igivcl = igivpt + nu * lg;
        igivnm = 1;
        iq = igivnm + 2 * nu * lg;
        iwrem = iq + nu * nu + 1;
        // Initialize pointers
        for i in 0..=subpbs {
            iwork[iprmpt + i - 1] = 1;
            iwork[igivpt + i - 1] = 1;
        }
        iwork[iqptr - 1] = 1;
    }

    // Solve each submatrix eigenproblem at the bottom of the divide and
    // conquer tree.
    let mut curr = 0usize;
    let mut fail: Option<(usize, usize)> = None;
    'solve: {
        for i in 0..=spm1 {
            let (submat, matsiz) = if i == 0 {
                (1usize, iwork[0] as usize)
            } else {
                (
                    (iwork[i - 1] + 1) as usize,
                    (iwork[i] - iwork[i - 1]) as usize,
                )
            };
            if icompq == 2 {
                let qoff = (submat - 1) + (submat - 1) * ld;
                let info = steqr_i(
                    kit,
                    matsiz,
                    &mut d[submat - 1..],
                    &mut e[submat - 1..],
                    &mut q[qoff..],
                    ld,
                )?;
                if info != 0 {
                    fail = Some((submat, matsiz));
                    break 'solve;
                }
            } else {
                let off = iq - 1 + iwork[iqptr + curr - 1] as usize - 1;
                let info = steqr_i(
                    kit,
                    matsiz,
                    &mut d[submat - 1..],
                    &mut e[submat - 1..],
                    &mut work[off..],
                    matsiz,
                )?;
                if info != 0 {
                    fail = Some((submat, matsiz));
                    break 'solve;
                }
                if icompq == 1 {
                    let qs = qsiz as usize;
                    let a = FortranArray::new(
                        &q[(submat - 1) * ld..(submat - 1 + matsiz) * ld],
                        &[ld, matsiz],
                    );
                    let b = FortranArray::new(&work[off..off + matsiz * matsiz], &[matsiz, matsiz]);
                    let mut c =
                        FortranArray::new(&vec![zero; qs.max(1) * matsiz], &[qs.max(1), matsiz]);
                    gemm(
                        Trans::NoTranspose,
                        Trans::NoTranspose,
                        qsiz,
                        matsiz as i32,
                        matsiz as i32,
                        one,
                        &a,
                        ldq,
                        &b,
                        matsiz as i32,
                        zero,
                        &mut c,
                        qs.max(1) as i32,
                    )?;
                    for j in 0..matsiz {
                        let dst = (submat - 1 + j) * lds;
                        qstore[dst..dst + qs]
                            .copy_from_slice(&c.get_data()[j * qs.max(1)..j * qs.max(1) + qs]);
                    }
                }
                iwork[iqptr + curr] = iwork[iqptr + curr - 1] + (matsiz * matsiz) as i32;
                curr += 1;
            }
            let mut k = 1;
            for j in submat..=(iwork[i] as usize) {
                iwork[indxq + j - 1] = k;
                k += 1;
            }
        }

        // Successively merge eigensystems of adjacent submatrices into
        // eigensystem for the corresponding larger matrix.
        let mut curlvl = 1i32;
        while subpbs > 1 {
            let spm2 = subpbs - 2;
            let mut curprb = 0i32;
            let mut i = 0usize;
            while i <= spm2 {
                let (submat, matsiz, msd2);
                if i == 0 {
                    submat = 1usize;
                    matsiz = iwork[1] as usize;
                    msd2 = iwork[0] as usize;
                    curprb = 0;
                } else {
                    submat = (iwork[i - 1] + 1) as usize;
                    matsiz = (iwork[i + 1] - iwork[i - 1]) as usize;
                    msd2 = matsiz / 2;
                    curprb += 1;
                }
                // Merge lower order eigensystems (of size MSD2 and MATSIZ-MSD2)
                // into an eigensystem of size MATSIZ.
                let info;
                if icompq == 2 {
                    let qoff = (submat - 1) + (submat - 1) * ld;
                    let (lo, hi) = iwork.split_at_mut(indxq - 1);
                    let rho = &mut e[submat + msd2 - 2];
                    info = laed1(
                        matsiz as i32,
                        &mut d[submat - 1..],
                        &mut q[qoff..],
                        ldq,
                        &mut hi[submat..],
                        rho,
                        msd2 as i32,
                        work,
                        &mut lo[subpbs..],
                        kit.eps,
                        kit.lapy2,
                        kit.laed4,
                        kit.nrm2,
                    )?;
                } else {
                    // Carve disjoint windows of IWORK and WORK.
                    let (lo, rest) = iwork.split_at_mut(indxq - 1);
                    let (indxq_w, rest) = rest.split_at_mut(iprmpt - indxq);
                    let (prmptr_w, rest) = rest.split_at_mut(iperm - iprmpt);
                    let (perm_w, rest) = rest.split_at_mut(iqptr - iperm);
                    let (qptr_w, rest) = rest.split_at_mut(igivpt - iqptr);
                    let (givptr_w, givcol_w) = rest.split_at_mut(igivcl - igivpt);
                    let (givnum_w, rest_w) = work.split_at_mut(iq - 1);
                    let (qstore_w, work_w) = rest_w.split_at_mut(iwrem - iq);
                    let _ = igivnm;
                    let qoff = (submat - 1) * lds;
                    let rho = &mut e[submat + msd2 - 2];
                    info = laed7(
                        icompq,
                        matsiz as i32,
                        qsiz,
                        tlvls,
                        curlvl,
                        curprb,
                        &mut d[submat - 1..],
                        &mut qstore[qoff..],
                        ldqs,
                        &mut indxq_w[submat..],
                        rho,
                        msd2 as i32,
                        qstore_w,
                        qptr_w,
                        prmptr_w,
                        perm_w,
                        givptr_w,
                        givcol_w,
                        givnum_w,
                        work_w,
                        &mut lo[subpbs..],
                        kit.eps,
                        kit.lapy2,
                        kit.laed4,
                        kit.nrm2,
                    )?;
                }
                if info != 0 {
                    fail = Some((submat, matsiz));
                    break 'solve;
                }
                iwork[i / 2] = iwork[i + 1];
                i += 2;
            }
            subpbs /= 2;
            curlvl += 1;
        }

        // Re-merge the eigenvalues and eigenvectors which were deflated at
        // the final merge step.
        if icompq == 1 {
            let qs = qsiz as usize;
            for i in 1..=nu {
                let j = iwork[indxq + i - 1] as usize;
                work[i - 1] = d[j - 1];
                q[(i - 1) * ld..(i - 1) * ld + qs]
                    .copy_from_slice(&qstore[(j - 1) * lds..(j - 1) * lds + qs]);
            }
            d[..nu].copy_from_slice(&work[..nu]);
        } else if icompq == 2 {
            for i in 1..=nu {
                let j = iwork[indxq + i - 1] as usize;
                work[i - 1] = d[j - 1];
                work[nu * i..nu * i + nu].copy_from_slice(&q[(j - 1) * ld..(j - 1) * ld + nu]);
            }
            d[..nu].copy_from_slice(&work[..nu]);
            for j in 0..nu {
                q[j * ld..j * ld + nu].copy_from_slice(&work[nu + j * nu..nu + j * nu + nu]);
            }
        } else {
            for i in 1..=nu {
                let j = iwork[indxq + i - 1] as usize;
                work[i - 1] = d[j - 1];
            }
            d[..nu].copy_from_slice(&work[..nu]);
        }
    }
    if let Some((submat, matsiz)) = fail {
        return Ok((submat * (nu + 1) + submat + matsiz - 1) as i32);
    }
    Ok(0)
}

// --------------------------------------------------------------- complex ---

use num_core::complex::Complex;

use crate::blas::rot::{csrot, zdrot};
use crate::lacrm::{clacrm, zlacrm};
use crate::laed7::laed7_complex;

type LacrmFn<T, R> = fn(
    i32,
    i32,
    &FortranArray<T>,
    i32,
    &FortranArray<R>,
    i32,
    &mut FortranArray<T>,
    i32,
    &mut FortranArray<R>,
);

/// Kernel services for the complex versions.
pub(crate) struct Laed0CKit<T: Number, R: RealScalar> {
    pub real: Laed0Kit<R>,
    pub drot: fn(i32, &mut FortranArray<T>, i32, &mut FortranArray<T>, i32, R, R),
    pub lacrm: LacrmFn<T, R>,
}

pub(crate) fn ckit_c() -> Laed0CKit<Complex<f32>, f32> {
    let mut real = kit_s();
    real.name = "CLAED0";
    Laed0CKit {
        real,
        drot: csrot,
        lacrm: clacrm,
    }
}
pub(crate) fn ckit_z() -> Laed0CKit<Complex<f64>, f64> {
    let mut real = kit_d();
    real.name = "ZLAED0";
    Laed0CKit {
        real,
        drot: zdrot,
        lacrm: zlacrm,
    }
}

macro_rules! claed0_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $kit:ident) => {
        $(#[$doc])*
        ///
        /// The complex form: `q` and `qstore` hold `qsiz`-row complex
        /// eigenvectors.
        ///
        /// # Errors
        ///
        /// Validates `qsiz` (reference `INFO` -1), `n` (-2), `ldq` (-6) and
        /// `ldqs` (-8).
        pub fn $name(
            qsiz: i32,
            n: i32,
            d: &mut FortranArray<$r>,
            e: &mut FortranArray<$r>,
            q: &mut FortranArray<$t>,
            ldq: i32,
            qstore: &mut FortranArray<$t>,
            ldqs: i32,
            rwork: &mut FortranArray<$r>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            laed0_complex(
                qsiz, n, d.get_data_mut(), e.get_data_mut(), q.get_data_mut(), ldq,
                qstore.get_data_mut(), ldqs, rwork.get_data_mut(), iwork.get_data_mut(), &$kit(),
            )
        }
    };
}

claed0_wrapper!(
    /// Complex Single Precision implementation of laed0
    claed0,
    Complex<f32>,
    f32,
    ckit_c
);
claed0_wrapper!(
    /// Complex Double Precision implementation of laed0
    zlaed0,
    Complex<f64>,
    f64,
    ckit_z
);

pub(crate) fn laed0_complex<R: RealScalar + Number, T: Scalar<Real = R> + Number>(
    qsiz: i32,
    n: i32,
    d: &mut [R],
    e: &mut [R],
    q: &mut [T],
    ldq: i32,
    qstore: &mut [T],
    ldqs: i32,
    rwork: &mut [R],
    iwork: &mut [i32],
    kit: &Laed0CKit<T, R>,
) -> Result<i32> {
    if qsiz < 0.max(n) {
        return Err(LapackError::invalid_argument(1, "QSIZ must be at least N"));
    }
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    }
    if ldq < 1.max(n) {
        return Err(LapackError::invalid_argument(
            6,
            "LDQ must be at least max(1, N)",
        ));
    }
    if ldqs < 1.max(n) {
        return Err(LapackError::invalid_argument(
            8,
            "LDQS must be at least max(1, N)",
        ));
    }
    if n == 0 {
        return Ok(0);
    }
    let rk = &kit.real;
    let two = R::one() + R::one();
    let smlsiz = ilaenv(9, rk.name, " ", 0, 0, 0, 0);
    let nu = n as usize;
    let (ld, lds, qs) = (ldq as usize, ldqs as usize, qsiz as usize);

    iwork[0] = n;
    let mut subpbs = 1usize;
    let mut tlvls = 0i32;
    while iwork[subpbs - 1] > smlsiz {
        for j in (1..=subpbs).rev() {
            iwork[2 * j - 1] = (iwork[j - 1] + 1) / 2;
            iwork[2 * j - 2] = iwork[j - 1] / 2;
        }
        tlvls += 1;
        subpbs *= 2;
    }
    for j in 2..=subpbs {
        iwork[j - 1] += iwork[j - 2];
    }
    let spm1 = subpbs - 1;
    for i in 1..=spm1 {
        let submat = (iwork[i - 1] + 1) as usize;
        let smm1 = submat - 1;
        d[smm1 - 1] = d[smm1 - 1] - e[smm1 - 1].abs();
        d[submat - 1] = d[submat - 1] - e[smm1 - 1].abs();
    }
    let indxq = 4 * nu + 3;
    let temp = R::from(n).expect("fits").ln() / two.ln();
    let mut lgn = temp.to_i32().unwrap_or(0);
    if (1i64 << lgn) < i64::from(n) {
        lgn += 1;
    }
    if (1i64 << lgn) < i64::from(n) {
        lgn += 1;
    }
    let lg = lgn as usize;
    let iprmpt = indxq + nu + 1;
    let iperm = iprmpt + nu * lg;
    let iqptr = iperm + nu * lg;
    let igivpt = iqptr + nu + 2;
    let igivcl = igivpt + nu * lg;
    let igivnm = 1usize;
    let iq = igivnm + 2 * nu * lg;
    let iwrem = iq + nu * nu + 1;
    for i in 0..=subpbs {
        iwork[iprmpt + i - 1] = 1;
        iwork[igivpt + i - 1] = 1;
    }
    iwork[iqptr - 1] = 1;

    // Solve each submatrix eigenproblem at the bottom of the divide and
    // conquer tree.
    let mut curr = 0usize;
    for i in 0..=spm1 {
        let (submat, matsiz) = if i == 0 {
            (1usize, iwork[0] as usize)
        } else {
            (
                (iwork[i - 1] + 1) as usize,
                (iwork[i] - iwork[i - 1]) as usize,
            )
        };
        let ll = iq - 1 + iwork[iqptr + curr - 1] as usize;
        let info = steqr_i(
            rk,
            matsiz,
            &mut d[submat - 1..],
            &mut e[submat - 1..],
            &mut rwork[ll - 1..],
            matsiz,
        )?;
        {
            // ZLACRM(QSIZ, MATSIZ, Q(1,SUBMAT), LDQ, RWORK(LL), MATSIZ,
            //        QSTORE(1,SUBMAT), LDQS, RWORK(IWREM))
            let mut a = FortranArray::new(&vec![T::zero(); qs * matsiz], &[qs, matsiz]);
            for j in 0..matsiz {
                a.get_data_mut()[j * qs..j * qs + qs]
                    .copy_from_slice(&q[(submat - 1 + j) * ld..(submat - 1 + j) * ld + qs]);
            }
            let b = FortranArray::new(&rwork[ll - 1..ll - 1 + matsiz * matsiz], &[matsiz, matsiz]);
            let mut c = FortranArray::new(&vec![T::zero(); qs * matsiz], &[qs, matsiz]);
            let rlen = 2 * qs * matsiz;
            let mut rw = FortranArray::new(&rwork[iwrem - 1..iwrem - 1 + rlen], &[rlen]);
            (kit.lacrm)(
                qsiz,
                matsiz as i32,
                &a,
                qsiz,
                &b,
                matsiz as i32,
                &mut c,
                qsiz,
                &mut rw,
            );
            rwork[iwrem - 1..iwrem - 1 + rlen].copy_from_slice(rw.get_data());
            for j in 0..matsiz {
                let dst = (submat - 1 + j) * lds;
                qstore[dst..dst + qs].copy_from_slice(&c.get_data()[j * qs..j * qs + qs]);
            }
            // ZLACPY('A', QSIZ, MATSIZ, QSTORE(1,SUBMAT), LDQS, Q(1,SUBMAT), LDQ)
            for j in 0..matsiz {
                let (src, dst) = ((submat - 1 + j) * lds, (submat - 1 + j) * ld);
                q[dst..dst + qs].copy_from_slice(&qstore[src..src + qs]);
            }
        }
        iwork[iqptr + curr] = iwork[iqptr + curr - 1] + (matsiz * matsiz) as i32;
        curr += 1;
        if info > 0 {
            return Ok((submat * (nu + 1) + submat + matsiz - 1) as i32);
        }
        let mut k = 1;
        for j in submat..=(iwork[i] as usize) {
            iwork[indxq + j - 1] = k;
            k += 1;
        }
    }

    // Successively merge eigensystems of adjacent submatrices into
    // eigensystem for the corresponding larger matrix.
    let mut curlvl = 1i32;
    while subpbs > 1 {
        let spm2 = subpbs - 2;
        let mut curprb = 0i32;
        let mut i = 0usize;
        while i <= spm2 {
            let (submat, matsiz, msd2);
            if i == 0 {
                submat = 1usize;
                matsiz = iwork[1] as usize;
                msd2 = iwork[0] as usize;
                curprb = 0;
            } else {
                submat = (iwork[i - 1] + 1) as usize;
                matsiz = (iwork[i + 1] - iwork[i - 1]) as usize;
                msd2 = matsiz / 2;
                curprb += 1;
            }
            let info = {
                let (lo, rest) = iwork.split_at_mut(indxq - 1);
                let (indxq_w, rest) = rest.split_at_mut(iprmpt - indxq);
                let (prmptr_w, rest) = rest.split_at_mut(iperm - iprmpt);
                let (perm_w, rest) = rest.split_at_mut(iqptr - iperm);
                let (qptr_w, rest) = rest.split_at_mut(igivpt - iqptr);
                let (givptr_w, givcol_w) = rest.split_at_mut(igivcl - igivpt);
                let (givnum_w, rest_w) = rwork.split_at_mut(iq - 1);
                let (qstore_w, rwork_w) = rest_w.split_at_mut(iwrem - iq);
                let rho = &mut e[submat + msd2 - 2];
                laed7_complex(
                    matsiz as i32,
                    msd2 as i32,
                    qsiz,
                    tlvls,
                    curlvl,
                    curprb,
                    &mut d[submat - 1..],
                    &mut q[(submat - 1) * ld..],
                    ldq,
                    rho,
                    &mut indxq_w[submat..],
                    qstore_w,
                    qptr_w,
                    prmptr_w,
                    perm_w,
                    givptr_w,
                    givcol_w,
                    givnum_w,
                    &mut qstore[..],
                    rwork_w,
                    &mut lo[subpbs..],
                    rk.eps,
                    rk.lapy2,
                    rk.laed4,
                    rk.nrm2,
                    kit.drot,
                    kit.lacrm,
                )?
            };
            if info > 0 {
                return Ok((submat * (nu + 1) + submat + matsiz - 1) as i32);
            }
            iwork[i / 2] = iwork[i + 1];
            i += 2;
        }
        subpbs /= 2;
        curlvl += 1;
    }

    for i in 1..=nu {
        let j = iwork[indxq + i - 1] as usize;
        rwork[i - 1] = d[j - 1];
        qstore[(i - 1) * lds..(i - 1) * lds + qs]
            .copy_from_slice(&q[(j - 1) * ld..(j - 1) * ld + qs]);
    }
    d[..nu].copy_from_slice(&rwork[..nu]);
    // ZLACPY('A', QSIZ, N, QSTORE, LDQS, Q, LDQ)
    for c in 0..nu {
        q[c * ld..c * ld + qs].copy_from_slice(&qstore[c * lds..c * lds + qs]);
    }
    Ok(0)
}
