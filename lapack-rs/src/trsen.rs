//! Reorders a Schur factorization and estimates the cluster's condition numbers.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `trsen` reorders the real (complex) Schur factorization `A = Q*T*Qᴴ` so
//! that a selected cluster of eigenvalues appears in the leading diagonal
//! blocks (elements) of `T`, and the leading columns of `Q` form an
//! orthonormal basis of the corresponding invariant subspace. With a `job`
//! other than [`Sense::None`] it also estimates the reciprocal condition
//! numbers `s` (of the average of the cluster's eigenvalues) and `sep` (of the
//! invariant subspace).
//!
//! The real forms are `strsen`/`dtrsen`; the complex ones `ctrsen`/`ztrsen`.
//!
//! # Arguments
//! - `job`: Which condition numbers to compute.
//! - `compq`: [`Compz::Update`] to update `Q`, [`Compz::NoVectors`] not to.
//! - `select`: The cluster. For a conjugate pair of a real `T`, either flag
//!   selects both.
//! - `n`, `t`, `ldt`, `q`, `ldq`: The Schur form `T` and Schur vectors `Q`.
//! - `wr`, `wi` (real) / `w` (complex): The reordered eigenvalues.
//! - `m`: `[out]` the dimension of the invariant subspace.
//! - `s`, `sep`: `[out]` the condition numbers.
//! - `work`: Workspace; its length is the reference's `LWORK`
//!   ([`dtrsen_work_size`] and friends give the minimum).
//! - `iwork` (real): integer workspace; its length is `LIWORK`.
//!
//! # Errors
//! Validates `compq` (2), `n` (4), `ldt` (6), `ldq` (8) and the workspace
//! lengths.
//!
//! # Returns
//! `Ok(0)` on success; `Ok(1)` (real only) if a reordering swap was
//! rejected as too ill-conditioned, in which case `s` and `sep` are zero.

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
    clippy::many_single_char_names,
    clippy::needless_pass_by_ref_mut,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_wraps,
    clippy::useless_let_if_seq
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::helpers::blocks::{block, vector};
use crate::lacn2::{clacn2, dlacn2, slacn2, zlacn2};
use crate::lange::{clange, dlange, slange, zlange};
use crate::options::{Compz, Norm, Sense, Trans};
use crate::trexc::{ctrexc, dtrexc, strexc, ztrexc};
use crate::trsyl::{ctrsyl, dtrsyl, strsyl, ztrsyl};

type Lange<T, R> = fn(Norm, i32, i32, &FortranArray<T>, i32, &mut FortranArray<R>) -> R;
type Trsyl<T, R> = fn(
    Trans,
    Trans,
    i32,
    i32,
    i32,
    &FortranArray<T>,
    i32,
    &FortranArray<T>,
    i32,
    &mut FortranArray<T>,
    i32,
    &mut R,
) -> Result<i32>;

fn flags(job: Sense) -> (bool, bool) {
    (
        job == Sense::Eigenvalues || job == Sense::Both,
        job == Sense::Subspace || job == Sense::Both,
    )
}

fn minimum_work(job: Sense, n: i32, m: i32, complex: bool) -> (i32, i32) {
    let nn = m * (n - m);
    let (_, wantsp) = flags(job);
    if wantsp {
        (1.max(2 * nn), 1.max(nn))
    } else if job == Sense::None {
        (if complex { 1 } else { 1.max(n) }, 1)
    } else {
        (1.max(nn), 1)
    }
}

/// Minimum `(lwork, liwork)` for the real routines, given the dimension `m`
/// of the selected cluster (the `m` that `trsen` will return).
#[must_use]
pub fn dtrsen_work_size(job: Sense, n: i32, m: i32) -> (i32, i32) {
    minimum_work(job, n, m, false)
}
/// See [`dtrsen_work_size`].
#[must_use]
pub fn strsen_work_size(job: Sense, n: i32, m: i32) -> (i32, i32) {
    minimum_work(job, n, m, false)
}
/// Minimum `lwork` for the complex routines, given the cluster size `m`.
#[must_use]
pub fn ztrsen_work_size(job: Sense, n: i32, m: i32) -> i32 {
    minimum_work(job, n, m, true).0
}
/// See [`ztrsen_work_size`].
#[must_use]
pub fn ctrsen_work_size(job: Sense, n: i32, m: i32) -> i32 {
    minimum_work(job, n, m, true).0
}

fn validate(compq: Compz, n: i32, ldt: i32, ldq: i32) -> Result<bool> {
    if compq == Compz::Identity {
        return Err(LapackError::invalid_argument(
            2,
            "COMPQ must be Update or NoVectors",
        ));
    }
    let wantq = compq == Compz::Update;
    if n < 0 {
        return Err(LapackError::invalid_argument(4, "N must be non-negative"));
    }
    if ldt < 1.max(n) {
        return Err(LapackError::invalid_argument(
            6,
            "LDT must be at least max(1, N)",
        ));
    }
    if ldq < 1 || (wantq && ldq < n) {
        return Err(LapackError::invalid_argument(
            8,
            "LDQ must be at least 1, and N if Q is updated",
        ));
    }
    Ok(wantq)
}

macro_rules! trsen_real {
    ($(#[$doc:meta])* $name:ident, $t:ty, $trexc:ident, $trsyl:ident, $lacn2:ident, $lange:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            job: Sense,
            compq: Compz,
            select: &[bool],
            n: i32,
            t: &mut FortranArray<$t>,
            ldt: i32,
            q: &mut FortranArray<$t>,
            ldq: i32,
            wr: &mut FortranArray<$t>,
            wi: &mut FortranArray<$t>,
            m: &mut i32,
            s: &mut $t,
            sep: &mut $t,
            work: &mut FortranArray<$t>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            trsen_r::<$t>(
                job, compq, select, n, t, ldt, q, ldq, wr, wi, m, s, sep, work, iwork, $trexc,
                $trsyl, $lacn2, $lange,
            )
        }
    };
}
macro_rules! trsen_complex {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $trexc:ident, $trsyl:ident, $lacn2:ident,
     $lange:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            job: Sense,
            compq: Compz,
            select: &[bool],
            n: i32,
            t: &mut FortranArray<$t>,
            ldt: i32,
            q: &mut FortranArray<$t>,
            ldq: i32,
            w: &mut FortranArray<$t>,
            m: &mut i32,
            s: &mut $r,
            sep: &mut $r,
            work: &mut FortranArray<$t>,
        ) -> Result<i32> {
            trsen_c::<$t, $r>(
                job, compq, select, n, t, ldt, q, ldq, w, m, s, sep, work, $trexc, $trsyl,
                $lacn2, $lange,
            )
        }
    };
}

trsen_real!(
    /// Real Single Precision implementation of trsen
    strsen,
    f32,
    strexc,
    strsyl,
    slacn2,
    slange
);
trsen_real!(
    /// Real Double Precision implementation of trsen
    dtrsen,
    f64,
    dtrexc,
    dtrsyl,
    dlacn2,
    dlange
);
trsen_complex!(
    /// Complex Single Precision implementation of trsen
    ctrsen,
    Complex<f32>,
    f32,
    ctrexc,
    ctrsyl,
    clacn2,
    clange
);
trsen_complex!(
    /// Complex Double Precision implementation of trsen
    ztrsen,
    Complex<f64>,
    f64,
    ztrexc,
    ztrsyl,
    zlacn2,
    zlange
);

/// `s` from the Frobenius norm of the solved Sylvester right-hand side.
fn s_from_rnorm<R: RealScalar>(scale: R, rnorm: R) -> R {
    if rnorm == R::zero() {
        R::one()
    } else {
        scale / ((scale * scale / rnorm + rnorm).sqrt() * rnorm.sqrt())
    }
}

fn trsen_r<R: RealScalar + Number>(
    job: Sense,
    compq: Compz,
    select: &[bool],
    n: i32,
    t: &mut FortranArray<R>,
    ldt: i32,
    q: &mut FortranArray<R>,
    ldq: i32,
    wr: &mut FortranArray<R>,
    wi: &mut FortranArray<R>,
    m_out: &mut i32,
    s: &mut R,
    sep: &mut R,
    work: &mut FortranArray<R>,
    iwork: &mut FortranArray<i32>,
    trexc: fn(
        Compz,
        i32,
        &mut FortranArray<R>,
        i32,
        &mut FortranArray<R>,
        i32,
        &mut i32,
        &mut i32,
        &mut FortranArray<R>,
    ) -> Result<i32>,
    trsyl: Trsyl<R, R>,
    lacn2: fn(
        i32,
        &mut FortranArray<R>,
        &mut FortranArray<R>,
        &mut FortranArray<i32>,
        &mut R,
        &mut i32,
        &mut [i32; 3],
    ),
    lange: Lange<R, R>,
) -> Result<i32> {
    let (wants, wantsp) = flags(job);
    validate(compq, n, ldt, ldq)?;
    let (zero, one) = (R::zero(), R::one());
    let nu = n as usize;
    let ldtu = ldt as usize;
    // Size of the cluster.
    let mut m = 0;
    {
        let td = t.get_data();
        let mut pair = false;
        for k in 1..=nu {
            if pair {
                pair = false;
            } else if k < nu {
                if td[(k - 1) * ldtu + k] == zero {
                    if select[k - 1] {
                        m += 1;
                    }
                } else {
                    pair = true;
                    if select[k - 1] || select[k] {
                        m += 2;
                    }
                }
            } else if select[nu - 1] {
                m += 1;
            }
        }
    }
    *m_out = m;
    let (lwmin, liwmin) = minimum_work(job, n, m, false);
    let lwork = work.get_data().len() as i32;
    let liwork = iwork.get_data().len() as i32;
    if lwork < lwmin {
        return Err(LapackError::invalid_argument(
            14,
            "WORK is too small for this problem",
        ));
    }
    if liwork < liwmin {
        return Err(LapackError::invalid_argument(
            15,
            "IWORK is too small for this problem",
        ));
    }
    work.get_data_mut()[0] = R::from(lwmin).expect("fits");
    iwork.get_data_mut()[0] = liwmin;

    let (n1, n2) = (m, n - m);
    let nn = (n1 * n2) as usize;
    let mut info = 0;
    let mut skip_to_end = false;
    if m == n || m == 0 {
        if wants {
            *s = one;
        }
        if wantsp {
            let mut dummy = vector(&[zero]);
            *sep = lange(Norm::One, n, n, t, ldt, &mut dummy);
        }
        skip_to_end = true;
    }
    if !skip_to_end {
        let mut ks = 0i32;
        let mut pair = false;
        for k in 1..=nu {
            if pair {
                pair = false;
            } else {
                let mut swap = select[k - 1];
                if k < nu && t.get_data()[(k - 1) * ldtu + k] != zero {
                    pair = true;
                    swap = swap || select[k];
                }
                if swap {
                    ks += 1;
                    let mut ierr = 0;
                    let mut kk = k as i32;
                    if k as i32 != ks {
                        // The reference hands DTREXC the head of WORK; the swap
                        // kernels never touch it for these sizes, and LWORK may
                        // be shorter than N, so a scratch vector stands in.
                        let mut wk = vector(&vec![zero; nu.max(1)]);
                        ierr = trexc(compq, n, t, ldt, q, ldq, &mut kk, &mut ks, &mut wk)?;
                    }
                    if ierr == 1 || ierr == 2 {
                        info = 1;
                        if wants {
                            *s = zero;
                        }
                        if wantsp {
                            *sep = zero;
                        }
                        skip_to_end = true;
                        break;
                    }
                    if pair {
                        ks += 1;
                    }
                }
            }
        }
    }
    if !skip_to_end {
        let (n1u, n2u) = (n1 as usize, n2 as usize);
        let ta = block(t.get_data(), 0, ldtu, n1u, n1u);
        let tb = block(t.get_data(), n1u * ldtu + n1u, ldtu, n2u, n2u);
        let mut scale = zero;
        if wants {
            {
                let td = t.get_data();
                let w = work.get_data_mut();
                for j in 0..n2u {
                    for i in 0..n1u {
                        w[i + j * n1u] = td[i + (n1u + j) * ldtu];
                    }
                }
            }
            let mut c = FortranArray::new(&work.get_data()[..nn], &[n1u, n2u]);
            trsyl(
                Trans::NoTranspose,
                Trans::NoTranspose,
                -1,
                n1,
                n2,
                &ta,
                n1,
                &tb,
                n2,
                &mut c,
                n1,
                &mut scale,
            )?;
            work.get_data_mut()[..nn].copy_from_slice(c.get_data());
            let mut dummy = vector(&[zero]);
            let rnorm = lange(Norm::Frobenius, n1, n2, &c, n1, &mut dummy);
            *s = s_from_rnorm(scale, rnorm);
        }
        if wantsp {
            let mut est = zero;
            let mut kase = 0;
            let mut isave = [0i32; 3];
            loop {
                let mut v = vector(&work.get_data()[nn..2 * nn]);
                let mut x = vector(&work.get_data()[..nn]);
                lacn2(
                    nn as i32, &mut v, &mut x, iwork, &mut est, &mut kase, &mut isave,
                );
                work.get_data_mut()[nn..2 * nn].copy_from_slice(v.get_data());
                work.get_data_mut()[..nn].copy_from_slice(x.get_data());
                if kase == 0 {
                    break;
                }
                let mut c = FortranArray::new(&work.get_data()[..nn], &[n1u, n2u]);
                let tr = if kase == 1 {
                    Trans::NoTranspose
                } else {
                    Trans::Transpose
                };
                trsyl(tr, tr, -1, n1, n2, &ta, n1, &tb, n2, &mut c, n1, &mut scale)?;
                work.get_data_mut()[..nn].copy_from_slice(c.get_data());
            }
            *sep = scale / est;
        }
    }
    {
        let td = t.get_data();
        let (wrd, wid) = (wr.get_data_mut(), wi.get_data_mut());
        for k in 0..nu {
            wrd[k] = td[k * ldtu + k];
            wid[k] = zero;
        }
        for k in 1..nu {
            if td[(k - 1) * ldtu + k] != zero {
                wid[k - 1] =
                    td[k * ldtu + k - 1].abs().sqrt() * td[(k - 1) * ldtu + k].abs().sqrt();
                wid[k] = -wid[k - 1];
            }
        }
    }
    work.get_data_mut()[0] = R::from(lwmin).expect("fits");
    iwork.get_data_mut()[0] = liwmin;
    Ok(info)
}

fn trsen_c<T, R>(
    job: Sense,
    compq: Compz,
    select: &[bool],
    n: i32,
    t: &mut FortranArray<T>,
    ldt: i32,
    q: &mut FortranArray<T>,
    ldq: i32,
    w: &mut FortranArray<T>,
    m_out: &mut i32,
    s: &mut R,
    sep: &mut R,
    work: &mut FortranArray<T>,
    trexc: fn(
        Compz,
        i32,
        &mut FortranArray<T>,
        i32,
        &mut FortranArray<T>,
        i32,
        i32,
        i32,
    ) -> Result<()>,
    trsyl: Trsyl<T, R>,
    lacn2: fn(i32, &mut FortranArray<T>, &mut FortranArray<T>, &mut R, &mut i32, &mut [i32; 3]),
    lange: Lange<T, R>,
) -> Result<i32>
where
    T: Scalar<Real = R> + Number,
    R: RealScalar,
{
    let (wants, wantsp) = flags(job);
    let (zero, one) = (R::zero(), R::one());
    let nu = n.max(0) as usize;
    let m = select[..nu].iter().filter(|&&b| b).count() as i32;
    *m_out = m;
    let (lwmin, _) = minimum_work(job, n, m, true);
    validate(compq, n, ldt, ldq)?;
    let lwork = work.get_data().len() as i32;
    if lwork < lwmin {
        return Err(LapackError::invalid_argument(
            13,
            "WORK is too small for this problem",
        ));
    }
    work.get_data_mut()[0] = T::from_real(R::from(lwmin).expect("fits"));
    let ldtu = ldt as usize;
    let (n1, n2) = (m, n - m);
    let nn = (n1 * n2) as usize;
    if m == n || m == 0 {
        if wants {
            *s = one;
        }
        if wantsp {
            let mut dummy = vector(&[zero]);
            *sep = lange(Norm::One, n, n, t, ldt, &mut dummy);
        }
    } else {
        let mut ks = 0;
        for k in 1..=nu {
            if select[k - 1] {
                ks += 1;
                if k as i32 != ks {
                    trexc(compq, n, t, ldt, q, ldq, k as i32, ks)?;
                }
            }
        }
        let (n1u, n2u) = (n1 as usize, n2 as usize);
        let ta = block(t.get_data(), 0, ldtu, n1u, n1u);
        let tb = block(t.get_data(), n1u * ldtu + n1u, ldtu, n2u, n2u);
        let mut scale = zero;
        if wants {
            {
                let td = t.get_data();
                let wk = work.get_data_mut();
                for j in 0..n2u {
                    for i in 0..n1u {
                        wk[i + j * n1u] = td[i + (n1u + j) * ldtu];
                    }
                }
            }
            let mut c = FortranArray::new(&work.get_data()[..nn], &[n1u, n2u]);
            trsyl(
                Trans::NoTranspose,
                Trans::NoTranspose,
                -1,
                n1,
                n2,
                &ta,
                n1,
                &tb,
                n2,
                &mut c,
                n1,
                &mut scale,
            )?;
            work.get_data_mut()[..nn].copy_from_slice(c.get_data());
            let mut dummy = vector(&[zero]);
            let rnorm = lange(Norm::Frobenius, n1, n2, &c, n1, &mut dummy);
            *s = s_from_rnorm(scale, rnorm);
        }
        if wantsp {
            let mut est = zero;
            let mut kase = 0;
            let mut isave = [0i32; 3];
            loop {
                let mut v = vector(&work.get_data()[nn..2 * nn]);
                let mut x = vector(&work.get_data()[..nn]);
                lacn2(nn as i32, &mut v, &mut x, &mut est, &mut kase, &mut isave);
                work.get_data_mut()[nn..2 * nn].copy_from_slice(v.get_data());
                work.get_data_mut()[..nn].copy_from_slice(x.get_data());
                if kase == 0 {
                    break;
                }
                let mut c = FortranArray::new(&work.get_data()[..nn], &[n1u, n2u]);
                let tr = if kase == 1 {
                    Trans::NoTranspose
                } else {
                    Trans::ConjugateTranspose
                };
                trsyl(tr, tr, -1, n1, n2, &ta, n1, &tb, n2, &mut c, n1, &mut scale)?;
                work.get_data_mut()[..nn].copy_from_slice(c.get_data());
            }
            *sep = scale / est;
        }
    }
    {
        let td = t.get_data();
        let wd = w.get_data_mut();
        for k in 0..nu {
            wd[k] = td[k * ldtu + k];
        }
    }
    work.get_data_mut()[0] = T::from_real(R::from(lwmin).expect("fits"));
    Ok(0)
}
