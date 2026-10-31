//! Computes the updated eigensystem of a diagonal matrix after modification
//! by a rank-one symmetric matrix (divide and conquer, with the eigenvector
//! history kept).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `laed7` computes the updated eigensystem of a diagonal matrix after
//! modification by a rank-one symmetric matrix, in the case where the
//! original matrix is a dense symmetric matrix that was reduced to
//! tridiagonal form (`icompq = 1`, with `qsiz` rows of eigenvectors) or only
//! the eigenvalues are wanted (`icompq = 0`). It builds the `z` vector
//! ([`crate::laeda`]), deflates ([`crate::laed8`]), solves the secular
//! equation ([`crate::laed9`]) and, for `icompq = 1`, multiplies the
//! eigenvectors out. The forms are `slaed7` and `dlaed7`.
//!
//! # Arguments
//! See the reference documentation; `qstore`, `qptr`, `prmptr`, `perm`,
//! `givptr`, `givcol`, `givnum` hold the history of the merges.
//!
//! # Errors
//! Validates `icompq` (1), `n` (2), `qsiz` (3), `ldq` (9) and `cutpnt` (12).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)` if the `i`-th secular-equation root failed to
//! converge.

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
use crate::laed4::{dlaed4_k, slaed4_k};
use crate::laed8::laed8;
use crate::laed9::laed9;
use crate::laeda::laeda;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lamrg::lamrg_slices;
use crate::lapy2::{dlapy2, slapy2};
use crate::options::Trans;

macro_rules! laed7_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $lamch:ident, $lapy2:ident, $laed4:ident, $nrm2:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            icompq: i32,
            n: i32,
            qsiz: i32,
            tlvls: i32,
            curlvl: i32,
            curpbm: i32,
            d: &mut FortranArray<$t>,
            q: &mut FortranArray<$t>,
            ldq: i32,
            indxq: &mut FortranArray<i32>,
            rho: &mut $t,
            cutpnt: i32,
            qstore: &mut FortranArray<$t>,
            qptr: &mut FortranArray<i32>,
            prmptr: &mut FortranArray<i32>,
            perm: &mut FortranArray<i32>,
            givptr: &mut FortranArray<i32>,
            givcol: &mut FortranArray<i32>,
            givnum: &mut FortranArray<$t>,
            work: &mut FortranArray<$t>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            laed7(
                icompq, n, qsiz, tlvls, curlvl, curpbm, d.get_data_mut(), q.get_data_mut(), ldq,
                indxq.get_data_mut(), rho, cutpnt, qstore.get_data_mut(), qptr.get_data_mut(),
                prmptr.get_data_mut(), perm.get_data_mut(), givptr.get_data_mut(),
                givcol.get_data_mut(), givnum.get_data_mut(), work.get_data_mut(),
                iwork.get_data_mut(), $lamch(MachineParam::Eps), $lapy2, $laed4, $nrm2,
            )
        }
    };
}

laed7_wrapper!(
    /// Real Single Precision implementation of laed7
    slaed7,
    f32,
    slamch,
    slapy2,
    slaed4_k,
    snrm2
);
laed7_wrapper!(
    /// Real Double Precision implementation of laed7
    dlaed7,
    f64,
    dlamch,
    dlapy2,
    dlaed4_k,
    dnrm2
);

pub(crate) fn laed7<R: RealScalar + Number>(
    icompq: i32,
    n: i32,
    qsiz: i32,
    tlvls: i32,
    curlvl: i32,
    curpbm: i32,
    d: &mut [R],
    q: &mut [R],
    ldq: i32,
    indxq: &mut [i32],
    rho: &mut R,
    cutpnt: i32,
    qstore: &mut [R],
    qptr: &mut [i32],
    prmptr: &mut [i32],
    perm: &mut [i32],
    givptr: &mut [i32],
    givcol: &mut [i32],
    givnum: &mut [R],
    work: &mut [R],
    iwork: &mut [i32],
    eps: R,
    lapy2: fn(R, R) -> R,
    laed4: fn(i32, i32, &[R], &[R], &mut [R], R) -> (R, i32),
    nrm2: fn(i32, &FortranArray<R>, i32) -> R,
) -> Result<i32> {
    if !(0..=1).contains(&icompq) {
        return Err(LapackError::invalid_argument(1, "ICOMPQ must be 0 or 1"));
    }
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    }
    if icompq == 1 && qsiz < n {
        return Err(LapackError::invalid_argument(3, "QSIZ must be at least N"));
    }
    if ldq < 1.max(n) {
        return Err(LapackError::invalid_argument(
            9,
            "LDQ must be at least max(1, N)",
        ));
    }
    if 1.min(n) > cutpnt || n < cutpnt {
        return Err(LapackError::invalid_argument(12, "CUTPNT is out of range"));
    }
    if n == 0 {
        return Ok(0);
    }
    let zero = R::zero();
    let nu = n as usize;
    let ldq2 = if icompq == 1 { qsiz } else { n };
    let ldq2u = ldq2 as usize;
    let iz = 0usize;
    let idlmda = iz + nu;
    let iw = idlmda + nu;
    let iq2 = iw + nu;
    let is = iq2 + nu * ldq2u;
    let indx = 0usize;
    let indxp = indx + 3 * nu;
    let mut ptr = 1 + (1i32 << tlvls);
    for i in 1..curlvl {
        ptr += 1i32 << (tlvls - i);
    }
    let curr = (ptr + curpbm) as usize;

    {
        // DLAEDA(..., QSTORE, QPTR, WORK(IZ), WORK(IZ+N), INFO)
        let (zpart, rest) = work.split_at_mut(nu);
        laeda(
            n,
            tlvls,
            curlvl,
            curpbm,
            prmptr,
            perm,
            givptr,
            givcol,
            givnum,
            qstore,
            qptr,
            zpart,
            &mut rest[..nu],
        )?;
    }
    // When the final level is reached the history pointers are initialised.
    if curlvl == tlvls {
        qptr[curr - 1] = 1;
        prmptr[curr - 1] = 1;
        givptr[curr - 1] = 1;
    }
    // Sort and Deflate eigenvalues.
    let k;
    {
        let gp_curr = givptr[curr - 1] as usize;
        let pm_curr = prmptr[curr - 1] as usize;
        let mut gptr_out = 0i32;
        let (zpart, rest) = work.split_at_mut(idlmda);
        let (dlpart, rest) = rest.split_at_mut(nu);
        let (wpart, rest) = rest.split_at_mut(nu);
        let q2part = &mut rest[..nu * ldq2u];
        let (ix, rest_i) = iwork.split_at_mut(indxp);
        let kk = laed8(
            icompq,
            n,
            qsiz,
            d,
            q,
            ldq,
            indxq,
            rho,
            cutpnt,
            &mut zpart[..nu],
            dlpart,
            q2part,
            ldq2,
            wpart,
            &mut perm[pm_curr - 1..],
            &mut gptr_out,
            &mut givcol[2 * (gp_curr - 1)..],
            &mut givnum[2 * (gp_curr - 1)..],
            &mut rest_i[..nu],
            &mut ix[..nu],
            eps,
            lapy2,
        )?;
        givptr[curr] = gptr_out;
        k = kk as usize;
    }
    prmptr[curr] = prmptr[curr - 1] + n;
    givptr[curr] += givptr[curr - 1];

    // Solve Secular Equation.
    if k != 0 {
        let qp = qptr[curr - 1] as usize;
        let info;
        {
            let (head, tail) = work.split_at_mut(is);
            let (dl_all, w_all) = head.split_at_mut(iw);
            let dl = &dl_all[idlmda..idlmda + nu];
            let wv = &mut w_all[..nu];
            info = laed9(
                k as i32,
                1,
                k as i32,
                n,
                d,
                tail,
                k as i32,
                *rho,
                dl,
                wv,
                &mut qstore[qp - 1..],
                k as i32,
                laed4,
                nrm2,
            )?;
        }
        if info != 0 {
            return Ok(info);
        }
        if icompq == 1 {
            // DGEMM('N','N', QSIZ, K, K, ONE, WORK(IQ2), LDQ2, QSTORE(QPTR(CURR)), K, ZERO, Q, LDQ)
            let qs = qsiz as usize;
            let a = FortranArray::new(&work[iq2..iq2 + qs.max(1) * k], &[ldq2u.max(1), k]);
            let b = FortranArray::new(&qstore[qp - 1..qp - 1 + k * k], &[k, k]);
            let mut c = FortranArray::new(&vec![zero; qs.max(1) * k], &[qs.max(1), k]);
            gemm(
                Trans::NoTranspose,
                Trans::NoTranspose,
                qsiz,
                k as i32,
                k as i32,
                R::one(),
                &a,
                ldq2,
                &b,
                k as i32,
                zero,
                &mut c,
                qs.max(1) as i32,
            )?;
            let ld = ldq as usize;
            for j in 0..k {
                q[j * ld..j * ld + qs]
                    .copy_from_slice(&c.get_data()[j * qs.max(1)..j * qs.max(1) + qs]);
            }
        }
        qptr[curr] = qptr[curr - 1] + (k * k) as i32;
        lamrg_slices(k as i32, n - k as i32, &d[..nu], 1, -1, &mut indxq[..nu]);
    } else {
        qptr[curr] = qptr[curr - 1];
        for i in 1..=nu {
            indxq[i - 1] = i as i32;
        }
    }
    Ok(0)
}

// --------------------------------------------------------------- complex ---

use num_core::complex::Complex;

use crate::blas::rot::{csrot, zdrot};
use crate::lacrm::{clacrm, zlacrm};
use crate::laed8::laed8_complex;

type Lacrm<T, R> = fn(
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

macro_rules! claed7_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $lamch:ident, $lapy2:ident, $laed4:ident,
     $nrm2:ident, $drot:ident, $lacrm:ident) => {
        $(#[$doc])*
        ///
        /// The complex form: `q` holds `qsiz`-row complex eigenvectors and
        /// `work` the complex scratch `Q2`.
        ///
        /// # Errors
        ///
        /// Validates `n` (reference `INFO` -1), `cutpnt` (-2), `qsiz` (-3)
        /// and `ldq` (-9).
        pub fn $name(
            n: i32,
            cutpnt: i32,
            qsiz: i32,
            tlvls: i32,
            curlvl: i32,
            curpbm: i32,
            d: &mut FortranArray<$r>,
            q: &mut FortranArray<$t>,
            ldq: i32,
            rho: &mut $r,
            indxq: &mut FortranArray<i32>,
            qstore: &mut FortranArray<$r>,
            qptr: &mut FortranArray<i32>,
            prmptr: &mut FortranArray<i32>,
            perm: &mut FortranArray<i32>,
            givptr: &mut FortranArray<i32>,
            givcol: &mut FortranArray<i32>,
            givnum: &mut FortranArray<$r>,
            work: &mut FortranArray<$t>,
            rwork: &mut FortranArray<$r>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            laed7_complex(
                n, cutpnt, qsiz, tlvls, curlvl, curpbm, d.get_data_mut(), q.get_data_mut(), ldq,
                rho, indxq.get_data_mut(), qstore.get_data_mut(), qptr.get_data_mut(),
                prmptr.get_data_mut(), perm.get_data_mut(), givptr.get_data_mut(),
                givcol.get_data_mut(), givnum.get_data_mut(), work.get_data_mut(),
                rwork.get_data_mut(), iwork.get_data_mut(), $lamch(MachineParam::Eps), $lapy2,
                $laed4, $nrm2, $drot, $lacrm,
            )
        }
    };
}

claed7_wrapper!(
    /// Complex Single Precision implementation of laed7
    claed7,
    Complex<f32>,
    f32,
    slamch,
    slapy2,
    slaed4_k,
    snrm2,
    csrot,
    clacrm
);
claed7_wrapper!(
    /// Complex Double Precision implementation of laed7
    zlaed7,
    Complex<f64>,
    f64,
    dlamch,
    dlapy2,
    dlaed4_k,
    dnrm2,
    zdrot,
    zlacrm
);

pub(crate) fn laed7_complex<R: RealScalar + Number, T: Scalar<Real = R> + Number>(
    n: i32,
    cutpnt: i32,
    qsiz: i32,
    tlvls: i32,
    curlvl: i32,
    curpbm: i32,
    d: &mut [R],
    q: &mut [T],
    ldq: i32,
    rho: &mut R,
    indxq: &mut [i32],
    qstore: &mut [R],
    qptr: &mut [i32],
    prmptr: &mut [i32],
    perm: &mut [i32],
    givptr: &mut [i32],
    givcol: &mut [i32],
    givnum: &mut [R],
    work: &mut [T],
    rwork: &mut [R],
    iwork: &mut [i32],
    eps: R,
    lapy2: fn(R, R) -> R,
    laed4: fn(i32, i32, &[R], &[R], &mut [R], R) -> (R, i32),
    nrm2: fn(i32, &FortranArray<R>, i32) -> R,
    drot: fn(i32, &mut FortranArray<T>, i32, &mut FortranArray<T>, i32, R, R),
    lacrm: Lacrm<T, R>,
) -> Result<i32> {
    if n < 0 {
        return Err(LapackError::invalid_argument(1, "N must be non-negative"));
    }
    if 1.min(n) > cutpnt || n < cutpnt {
        return Err(LapackError::invalid_argument(2, "CUTPNT is out of range"));
    }
    if qsiz < n {
        return Err(LapackError::invalid_argument(3, "QSIZ must be at least N"));
    }
    if ldq < 1.max(n) {
        return Err(LapackError::invalid_argument(
            9,
            "LDQ must be at least max(1, N)",
        ));
    }
    if n == 0 {
        return Ok(0);
    }
    let nu = n as usize;
    let iz = 0usize;
    let idlmda = iz + nu;
    let iw = idlmda + nu;
    let iq = iw + nu;
    let indx = 0usize;
    let indxp = indx + 3 * nu;
    let mut ptr = 1 + (1i32 << tlvls);
    for i in 1..curlvl {
        ptr += 1i32 << (tlvls - i);
    }
    let curr = (ptr + curpbm) as usize;
    {
        let (zpart, rest) = rwork.split_at_mut(nu);
        laeda(
            n,
            tlvls,
            curlvl,
            curpbm,
            prmptr,
            perm,
            givptr,
            givcol,
            givnum,
            qstore,
            qptr,
            zpart,
            &mut rest[..nu],
        )?;
    }
    if curlvl == tlvls {
        qptr[curr - 1] = 1;
        prmptr[curr - 1] = 1;
        givptr[curr - 1] = 1;
    }
    // Sort and Deflate eigenvalues.
    let k;
    {
        let gp_curr = givptr[curr - 1] as usize;
        let pm_curr = prmptr[curr - 1] as usize;
        let mut gptr_out = 0i32;
        let (zpart, rest) = rwork.split_at_mut(idlmda);
        let (dlpart, rest) = rest.split_at_mut(nu);
        let (wpart, _) = rest.split_at_mut(nu);
        let (ix, rest_i) = iwork.split_at_mut(indxp);
        let kk = laed8_complex(
            n,
            qsiz,
            q,
            ldq,
            d,
            rho,
            cutpnt,
            &mut zpart[..nu],
            dlpart,
            work,
            qsiz,
            wpart,
            &mut rest_i[..nu],
            &mut ix[..nu],
            indxq,
            &mut perm[pm_curr - 1..],
            &mut gptr_out,
            &mut givcol[2 * (gp_curr - 1)..],
            &mut givnum[2 * (gp_curr - 1)..],
            eps,
            lapy2,
            drot,
        )?;
        givptr[curr] = gptr_out;
        k = kk as usize;
    }
    prmptr[curr] = prmptr[curr - 1] + n;
    givptr[curr] += givptr[curr - 1];

    // Solve Secular Equation.
    if k != 0 {
        let qp = qptr[curr - 1] as usize;
        let info;
        {
            let (head, tail) = rwork.split_at_mut(iq);
            let (dl_all, w_all) = head.split_at_mut(iw);
            let dl = &dl_all[idlmda..idlmda + nu];
            let wv = &mut w_all[..nu];
            info = laed9(
                k as i32,
                1,
                k as i32,
                n,
                d,
                tail,
                k as i32,
                *rho,
                dl,
                wv,
                &mut qstore[qp - 1..],
                k as i32,
                laed4,
                nrm2,
            )?;
        }
        // ZLACRM(QSIZ, K, WORK, QSIZ, QSTORE(QPTR(CURR)), K, Q, LDQ, RWORK(IQ))
        {
            let qs = qsiz as usize;
            let a = FortranArray::new(&work[..qs * k], &[qs, k]);
            let b = FortranArray::new(&qstore[qp - 1..qp - 1 + k * k], &[k, k]);
            let mut c = FortranArray::new(&vec![T::zero(); qs * k], &[qs, k]);
            let rlen = 2 * qs * k;
            let mut rw = FortranArray::new(&rwork[iq..iq + rlen], &[rlen]);
            lacrm(
                qsiz, k as i32, &a, qsiz, &b, k as i32, &mut c, qsiz, &mut rw,
            );
            rwork[iq..iq + rlen].copy_from_slice(rw.get_data());
            let ld = ldq as usize;
            for j in 0..k {
                q[j * ld..j * ld + qs].copy_from_slice(&c.get_data()[j * qs..j * qs + qs]);
            }
        }
        qptr[curr] = qptr[curr - 1] + (k * k) as i32;
        if info != 0 {
            return Ok(info);
        }
        lamrg_slices(k as i32, n - k as i32, &d[..nu], 1, -1, &mut indxq[..nu]);
    } else {
        qptr[curr] = qptr[curr - 1];
        for i in 1..=nu {
            indxq[i - 1] = i as i32;
        }
    }
    Ok(0)
}
