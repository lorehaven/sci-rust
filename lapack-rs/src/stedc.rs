//! Computes all eigenvalues and, optionally, eigenvectors of a symmetric
//! tridiagonal matrix using the divide and conquer method.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `stedc` computes all eigenvalues and, optionally, eigenvectors of a
//! symmetric tridiagonal matrix using the divide and conquer method. The
//! eigenvectors of a full or band real symmetric matrix can also be found
//! if `sytrd` has been used to reduce this matrix to tridiagonal form
//! (`compz = Update`). Problems of size at most the crossover (`ilaenv`
//! `ispec = 9`, 25) are solved with [`crate::steqr`]; larger ones are split
//! at negligible off-diagonals and solved with [`crate::laed0`]. The forms
//! are `sstedc` and `dstedc`; `cstedc`/`zstedc` do the same for a complex
//! `z` (the complex divide-and-conquer path of [`crate::laed0`]).
//!
//! # Arguments
//! - `compz`: [`Compz::NoVectors`] eigenvalues only; [`Compz::Update`]
//!   eigenvectors of the original dense matrix (`z` holds the reduction's
//!   orthogonal matrix on entry); [`Compz::Identity`] eigenvectors of the
//!   tridiagonal matrix.
//! - `n`: The order of the matrix.
//! - `d`, `e`: The diagonal and off-diagonal; `d` returns the eigenvalues in
//!   ascending order.
//! - `z`, `ldz`: The eigenvectors (when `compz` is not `NoVectors`).
//! - `work`, `iwork`: Workspace; their lengths are the reference's `LWORK`
//!   and `LIWORK` ([`dstedc_work_size`] gives the minimum). `work(1)` and
//!   `iwork(1)` return the minimum lengths.
//!
//! # Errors
//! Validates `n` (2), `ldz` (6) and the lengths of `work` (7) and `iwork`
//! (8).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)` with `i > 0`: the algorithm failed to compute
//! an eigenvalue while working on the submatrix in rows and columns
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
use crate::error::{LapackError, Result};
use crate::ilaenv::ilaenv;
use crate::laed0::{Laed0Kit, kit_d, kit_s, laed0};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lanst::{dlanst, slanst};
use crate::lascl::{dlascl, slascl};
use crate::options::{Compz, MatrixType, Norm, Trans};
use crate::steqr::{dsteqr, ssteqr};
use crate::sterf::{dsterf, ssterf};

type Fa<R> = FortranArray<R>;

struct Kit<R: RealScalar> {
    name: &'static str,
    eps: R,
    lanst: fn(Norm, i32, &Fa<R>, &Fa<R>) -> R,
    lascl: fn(MatrixType, i32, i32, R, R, i32, i32, &mut Fa<R>, i32) -> Result<()>,
    steqr: fn(Compz, i32, &mut Fa<R>, &mut Fa<R>, &mut Fa<R>, i32, &mut Fa<R>) -> Result<i32>,
    sterf: fn(i32, &mut Fa<R>, &mut Fa<R>) -> Result<i32>,
    laed0: Laed0Kit<R>,
}

macro_rules! stedc_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $nm:literal, $lamch:ident, $lanst:ident,
     $lascl:ident, $steqr:ident, $sterf:ident, $kit:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            compz: Compz,
            n: i32,
            d: &mut FortranArray<$t>,
            e: &mut FortranArray<$t>,
            z: &mut FortranArray<$t>,
            ldz: i32,
            work: &mut FortranArray<$t>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let kit = Kit::<$t> {
                name: $nm,
                eps: $lamch(MachineParam::Eps),
                lanst: $lanst,
                lascl: $lascl,
                steqr: $steqr,
                sterf: $sterf,
                laed0: $kit(),
            };
            stedc(compz, n, d, e, z, ldz, work, iwork, &kit)
        }

        /// The minimum `(lwork, liwork)` for the given `compz` and `n`.
        #[must_use]
        pub fn $size(compz: Compz, n: i32) -> (i32, i32) {
            workspace(compz, n, $nm)
        }
    };
}

stedc_wrapper!(
    /// Real Single Precision implementation of `stedc`
    sstedc,
    sstedc_work_size,
    f32,
    "SSTEDC",
    slamch,
    slanst,
    slascl,
    ssteqr,
    ssterf,
    kit_s
);
stedc_wrapper!(
    /// Real Double Precision implementation of `stedc`
    dstedc,
    dstedc_work_size,
    f64,
    "DSTEDC",
    dlamch,
    dlanst,
    dlascl,
    dsteqr,
    dsterf,
    kit_d
);

/// `(lwmin, liwmin)`.
pub(crate) fn workspace(compz: Compz, n: i32, name: &str) -> (i32, i32) {
    let icompz = match compz {
        Compz::NoVectors => 0,
        Compz::Update => 1,
        Compz::Identity => 2,
    };
    let smlsiz = ilaenv(9, name, " ", 0, 0, 0, 0);
    if n <= 1 || icompz == 0 {
        (1, 1)
    } else if n <= smlsiz {
        (2 * (n - 1), 1)
    } else {
        let mut lgn = (f64::from(n).ln() / 2f64.ln()) as i32;
        if (1i64 << lgn) < i64::from(n) {
            lgn += 1;
        }
        if (1i64 << lgn) < i64::from(n) {
            lgn += 1;
        }
        if icompz == 1 {
            (1 + 3 * n + 2 * n * lgn + 4 * n * n, 6 + 6 * n + 5 * n * lgn)
        } else {
            (1 + 4 * n + n * n, 3 + 5 * n)
        }
    }
}

fn win<R: RealScalar>(d: &[R], off: usize, len: usize) -> Fa<R> {
    FortranArray::new(&d[off..off + len.max(1)], &[len.max(1)])
}

fn stedc<R: RealScalar + Number>(
    compz: Compz,
    n: i32,
    d: &mut Fa<R>,
    e: &mut Fa<R>,
    z: &mut Fa<R>,
    ldz: i32,
    work: &mut Fa<R>,
    iwork: &mut Fa<i32>,
    kit: &Kit<R>,
) -> Result<i32> {
    let (zero, one) = (R::zero(), R::one());
    let icompz = match compz {
        Compz::NoVectors => 0,
        Compz::Update => 1,
        Compz::Identity => 2,
    };
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    }
    if ldz < 1 || (icompz > 0 && ldz < 1.max(n)) {
        return Err(LapackError::invalid_argument(6, "LDZ is too small"));
    }
    let smlsiz = ilaenv(9, kit.name, " ", 0, 0, 0, 0);
    let (lwmin, liwmin) = workspace(compz, n, kit.name);
    let as_r = |x: i32| R::from(x).expect("fits");
    work.get_data_mut()[0] = as_r(lwmin);
    iwork.get_data_mut()[0] = liwmin;
    if (work.get_data().len() as i32) < lwmin {
        return Err(LapackError::invalid_argument(
            7,
            "WORK is shorter than the minimum workspace",
        ));
    }
    if (iwork.get_data().len() as i32) < liwmin {
        return Err(LapackError::invalid_argument(
            8,
            "IWORK is shorter than the minimum workspace",
        ));
    }
    let nu = n as usize;
    let ldzu = ldz as usize;
    if nu == 0 {
        return Ok(0);
    }
    if nu == 1 {
        if icompz != 0 {
            z.get_data_mut()[0] = one;
        }
        return Ok(0);
    }
    let mut info = 0;
    let finish_up = |work: &mut Fa<R>, iwork: &mut Fa<i32>| {
        work.get_data_mut()[0] = as_r(lwmin);
        iwork.get_data_mut()[0] = liwmin;
    };
    // If the following conditional clause is removed, then the routine will
    // use the Divide and Conquer routine to compute only the eigenvalues,
    // which requires (3N + 3N**2) real workspace and (2 + 5N + 2N lg(N))
    // integer workspace. Since on many architectures DSTERF is much faster
    // than any other algorithm for finding eigenvalues only, it is used here.
    if icompz == 0 {
        info = (kit.sterf)(n, d, e)?;
        finish_up(work, iwork);
        return Ok(info);
    }
    // If N is smaller than the minimum divide size (SMLSIZ+1), then solve the
    // problem with another solver.
    if n <= smlsiz {
        info = (kit.steqr)(compz, n, d, e, z, ldz, work)?;
    } else {
        // If COMPZ = 'V', the Z matrix must be stored elsewhere for later use.
        let storez = if icompz == 1 { 1 + nu * nu } else { 1 };
        if icompz == 2 {
            // DLASET('Full', N, N, ZERO, ONE, Z, LDZ)
            let zd = z.get_data_mut();
            for j in 0..nu {
                for i in 0..nu {
                    zd[i + j * ldzu] = if i == j { one } else { zero };
                }
            }
        }
        // Scale.
        let orgnrm0 = (kit.lanst)(Norm::Max, n, d, e);
        if orgnrm0 == zero {
            finish_up(work, iwork);
            return Ok(info);
        }
        let eps = kit.eps;
        // Split the matrix into submatrices.
        let mut start = 1usize;
        'outer: while start <= nu {
            // Let FINISH be the position of the next subdiagonal entry such
            // that E( FINISH ) <= TINY or FINISH = N if no such subdiagonal
            // exists.
            let mut finish = start;
            while finish < nu {
                let dd = d.get_data();
                let tiny = eps * dd[finish - 1].abs().sqrt() * dd[finish].abs().sqrt();
                if e.get_data()[finish - 1].abs() > tiny {
                    finish += 1;
                } else {
                    break;
                }
            }
            // (Sub) Problem determined: between START and FINISH.
            let m = finish - start + 1;
            if m == 1 {
                start = finish + 1;
                continue;
            }
            if m as i32 > smlsiz {
                // Scale.
                let orgnrm = (kit.lanst)(
                    Norm::Max,
                    m as i32,
                    &win(d.get_data(), start - 1, m),
                    &win(e.get_data(), start - 1, m - 1),
                );
                {
                    let mut dv =
                        FortranArray::new(&d.get_data()[start - 1..start - 1 + m], &[m, 1]);
                    (kit.lascl)(
                        MatrixType::General,
                        0,
                        0,
                        orgnrm,
                        one,
                        m as i32,
                        1,
                        &mut dv,
                        m as i32,
                    )?;
                    d.get_data_mut()[start - 1..start - 1 + m].copy_from_slice(dv.get_data());
                    let mut ev =
                        FortranArray::new(&e.get_data()[start - 1..start - 1 + m - 1], &[m - 1, 1]);
                    (kit.lascl)(
                        MatrixType::General,
                        0,
                        0,
                        orgnrm,
                        one,
                        m as i32 - 1,
                        1,
                        &mut ev,
                        m as i32 - 1,
                    )?;
                    e.get_data_mut()[start - 1..start - 1 + m - 1].copy_from_slice(ev.get_data());
                }
                let strtrw = if icompz == 1 { 1 } else { start };
                let zoff = (strtrw - 1) + (start - 1) * ldzu;
                {
                    let wd = work.get_data_mut();
                    let (qstore, wrest): (&mut [R], &mut [R]) = if icompz == 1 {
                        let (a, b) = wd.split_at_mut(nu * nu);
                        (a, b)
                    } else {
                        (&mut [], &mut wd[..])
                    };
                    info = laed0(
                        icompz,
                        n,
                        m as i32,
                        &mut d.get_data_mut()[start - 1..],
                        &mut e.get_data_mut()[start - 1..],
                        &mut z.get_data_mut()[zoff..],
                        ldz,
                        qstore,
                        n,
                        wrest,
                        iwork.get_data_mut(),
                        &kit.laed0,
                    )?;
                }
                if info != 0 {
                    let mi = m as i32;
                    let st = start as i32;
                    info = (info / (mi + 1) + st - 1) * (n + 1) + info % (mi + 1) + st - 1;
                    break 'outer;
                }
                // Scale back.
                let mut dv = FortranArray::new(&d.get_data()[start - 1..start - 1 + m], &[m, 1]);
                (kit.lascl)(
                    MatrixType::General,
                    0,
                    0,
                    one,
                    orgnrm,
                    m as i32,
                    1,
                    &mut dv,
                    m as i32,
                )?;
                d.get_data_mut()[start - 1..start - 1 + m].copy_from_slice(dv.get_data());
            } else {
                if icompz == 1 {
                    // Since QR won't update a Z matrix which is larger than
                    // the length of D, we must solve the sub-problem in a
                    // workspace and then multiply back into Z.
                    let mut dv = win(d.get_data(), start - 1, m);
                    let mut ev = win(e.get_data(), start - 1, m - 1);
                    let mut zz = FortranArray::new(&vec![zero; m * m], &[m, m]);
                    let mut wv = FortranArray::new(
                        &vec![zero; (2 * m).saturating_sub(2).max(1)],
                        &[(2 * m).saturating_sub(2).max(1)],
                    );
                    info = (kit.steqr)(
                        Compz::Identity,
                        m as i32,
                        &mut dv,
                        &mut ev,
                        &mut zz,
                        m as i32,
                        &mut wv,
                    )?;
                    d.get_data_mut()[start - 1..start - 1 + m].copy_from_slice(&dv.get_data()[..m]);
                    e.get_data_mut()[start - 1..start - 1 + m - 1]
                        .copy_from_slice(&ev.get_data()[..m - 1]);
                    // DLACPY('A', N, M, Z(1,START), LDZ, WORK(STOREZ), N)
                    let wd = work.get_data_mut();
                    wd[..m * m].copy_from_slice(zz.get_data());
                    for j in 0..m {
                        for i in 0..nu {
                            wd[storez - 1 + i + j * nu] = z.get_data()[i + (start - 1 + j) * ldzu];
                        }
                    }
                    let a = FortranArray::new(&wd[storez - 1..storez - 1 + nu * m], &[nu, m]);
                    let b = FortranArray::new(&wd[..m * m], &[m, m]);
                    let mut c = FortranArray::new(&vec![zero; nu * m], &[nu, m]);
                    gemm(
                        Trans::NoTranspose,
                        Trans::NoTranspose,
                        n,
                        m as i32,
                        m as i32,
                        one,
                        &a,
                        n,
                        &b,
                        m as i32,
                        zero,
                        &mut c,
                        n,
                    )?;
                    for j in 0..m {
                        for i in 0..nu {
                            z.get_data_mut()[i + (start - 1 + j) * ldzu] = c.get_data()[i + j * nu];
                        }
                    }
                } else if icompz == 2 {
                    let mut dv = win(d.get_data(), start - 1, m);
                    let mut ev = win(e.get_data(), start - 1, m - 1);
                    let mut zz = FortranArray::new(&vec![zero; m * m], &[m, m]);
                    for j in 0..m {
                        for i in 0..m {
                            zz.get_data_mut()[i + j * m] =
                                z.get_data()[(start - 1 + i) + (start - 1 + j) * ldzu];
                        }
                    }
                    let mut wv = FortranArray::new(
                        &vec![zero; (2 * m).saturating_sub(2).max(1)],
                        &[(2 * m).saturating_sub(2).max(1)],
                    );
                    info = (kit.steqr)(
                        Compz::Identity,
                        m as i32,
                        &mut dv,
                        &mut ev,
                        &mut zz,
                        m as i32,
                        &mut wv,
                    )?;
                    d.get_data_mut()[start - 1..start - 1 + m].copy_from_slice(&dv.get_data()[..m]);
                    e.get_data_mut()[start - 1..start - 1 + m - 1]
                        .copy_from_slice(&ev.get_data()[..m - 1]);
                    for j in 0..m {
                        for i in 0..m {
                            z.get_data_mut()[(start - 1 + i) + (start - 1 + j) * ldzu] =
                                zz.get_data()[i + j * m];
                        }
                    }
                } else {
                    let mut dv = win(d.get_data(), start - 1, m);
                    let mut ev = win(e.get_data(), start - 1, m - 1);
                    info = (kit.sterf)(m as i32, &mut dv, &mut ev)?;
                    d.get_data_mut()[start - 1..start - 1 + m].copy_from_slice(&dv.get_data()[..m]);
                    e.get_data_mut()[start - 1..start - 1 + m - 1]
                        .copy_from_slice(&ev.get_data()[..m - 1]);
                }
                if info != 0 {
                    info = (start * (nu + 1) + finish) as i32;
                    break 'outer;
                }
            }
            start = finish + 1;
        }
        if info == 0 {
            // Use Selection Sort to minimize swaps of eigenvectors
            let dd = d.get_data_mut();
            let zd = z.get_data_mut();
            for ii in 2..=nu {
                let i = ii - 1;
                let mut k = i;
                let mut p = dd[i - 1];
                for j in ii..=nu {
                    if dd[j - 1] < p {
                        k = j;
                        p = dd[j - 1];
                    }
                }
                if k != i {
                    dd[k - 1] = dd[i - 1];
                    dd[i - 1] = p;
                    for r in 0..nu {
                        zd.swap(r + (i - 1) * ldzu, r + (k - 1) * ldzu);
                    }
                }
            }
        }
    }
    finish_up(work, iwork);
    Ok(info)
}

// --------------------------------------------------------------- complex ---

use num_core::complex::Complex;

use crate::lacrm::{clacrm, zlacrm};
use crate::laed0::{Laed0CKit, ckit_c, ckit_z, laed0_complex};
use crate::steqr::{csteqr, zsteqr};

type RealStedc<R> = fn(
    Compz,
    i32,
    &mut Fa<R>,
    &mut Fa<R>,
    &mut Fa<R>,
    i32,
    &mut Fa<R>,
    &mut Fa<i32>,
) -> Result<i32>;

struct CKit<T: Number, R: RealScalar> {
    real: Kit<R>,
    ck: Laed0CKit<T, R>,
    name: &'static str,
    zsteqr: fn(Compz, i32, &mut Fa<R>, &mut Fa<R>, &mut Fa<T>, i32, &mut Fa<R>) -> Result<i32>,
    lacrm: fn(i32, i32, &Fa<T>, i32, &Fa<R>, i32, &mut Fa<T>, i32, &mut Fa<R>),
    stedc: RealStedc<R>,
}

macro_rules! cstedc_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $r:ty, $nm:literal, $rnm:literal, $lamch:ident,
     $lanst:ident, $lascl:ident, $steqr:ident, $sterf:ident, $rkit:ident, $ckit:ident,
     $zsteqr:ident, $lacrm:ident, $rstedc:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// Validates `n` (2), `ldz` (6) and the lengths of `work` (7),
        /// `rwork` (8) and `iwork` (9).
        pub fn $name(
            compz: Compz,
            n: i32,
            d: &mut FortranArray<$r>,
            e: &mut FortranArray<$r>,
            z: &mut FortranArray<$t>,
            ldz: i32,
            work: &mut FortranArray<$t>,
            rwork: &mut FortranArray<$r>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let kit = CKit::<$t, $r> {
                real: Kit::<$r> {
                    name: $rnm,
                    eps: $lamch(MachineParam::Eps),
                    lanst: $lanst,
                    lascl: $lascl,
                    steqr: $steqr,
                    sterf: $sterf,
                    laed0: $rkit(),
                },
                ck: $ckit(),
                name: $nm,
                zsteqr: $zsteqr,
                lacrm: $lacrm,
                stedc: $rstedc,
            };
            stedc_complex(compz, n, d, e, z, ldz, work, rwork, iwork, &kit)
        }

        /// The minimum `(lwork, lrwork, liwork)` for the given `compz` and `n`.
        #[must_use]
        pub fn $size(compz: Compz, n: i32) -> (i32, i32, i32) {
            workspace_complex(compz, n, $nm)
        }
    };
}

cstedc_wrapper!(
    /// Complex Single Precision implementation of `stedc`
    cstedc,
    cstedc_work_size,
    Complex<f32>,
    f32,
    "CSTEDC",
    "SSTEDC",
    slamch,
    slanst,
    slascl,
    ssteqr,
    ssterf,
    kit_s,
    ckit_c,
    csteqr,
    clacrm,
    sstedc
);
cstedc_wrapper!(
    /// Complex Double Precision implementation of `stedc`
    zstedc,
    zstedc_work_size,
    Complex<f64>,
    f64,
    "ZSTEDC",
    "DSTEDC",
    dlamch,
    dlanst,
    dlascl,
    dsteqr,
    dsterf,
    kit_d,
    ckit_z,
    zsteqr,
    zlacrm,
    dstedc
);

/// `(lwmin, lrwmin, liwmin)`.
pub(crate) fn workspace_complex(compz: Compz, n: i32, name: &str) -> (i32, i32, i32) {
    let icompz = match compz {
        Compz::NoVectors => 0,
        Compz::Update => 1,
        Compz::Identity => 2,
    };
    let smlsiz = ilaenv(9, name, " ", 0, 0, 0, 0);
    if n <= 1 || icompz == 0 {
        (1, 1, 1)
    } else if n <= smlsiz {
        (1, 2 * (n - 1), 1)
    } else if icompz == 1 {
        let mut lgn = (f64::from(n).ln() / 2f64.ln()) as i32;
        if (1i64 << lgn) < i64::from(n) {
            lgn += 1;
        }
        if (1i64 << lgn) < i64::from(n) {
            lgn += 1;
        }
        (
            n * n,
            1 + 3 * n + 2 * n * lgn + 4 * n * n,
            6 + 6 * n + 5 * n * lgn,
        )
    } else {
        (1, 1 + 4 * n + 2 * n * n, 3 + 5 * n)
    }
}

fn stedc_complex<R: RealScalar + Number, T: Scalar<Real = R> + Number>(
    compz: Compz,
    n: i32,
    d: &mut Fa<R>,
    e: &mut Fa<R>,
    z: &mut Fa<T>,
    ldz: i32,
    work: &mut Fa<T>,
    rwork: &mut Fa<R>,
    iwork: &mut Fa<i32>,
    kit: &CKit<T, R>,
) -> Result<i32> {
    let (zero, one) = (R::zero(), R::one());
    let rk = &kit.real;
    let icompz = match compz {
        Compz::NoVectors => 0,
        Compz::Update => 1,
        Compz::Identity => 2,
    };
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    }
    if ldz < 1 || (icompz > 0 && ldz < 1.max(n)) {
        return Err(LapackError::invalid_argument(6, "LDZ is too small"));
    }
    let smlsiz = ilaenv(9, kit.name, " ", 0, 0, 0, 0);
    let (lwmin, lrwmin, liwmin) = workspace_complex(compz, n, kit.name);
    work.get_data_mut()[0] = T::from_real(R::from(lwmin).expect("fits"));
    rwork.get_data_mut()[0] = R::from(lrwmin).expect("fits");
    iwork.get_data_mut()[0] = liwmin;
    if (work.get_data().len() as i32) < lwmin {
        return Err(LapackError::invalid_argument(7, "WORK is too short"));
    }
    if (rwork.get_data().len() as i32) < lrwmin {
        return Err(LapackError::invalid_argument(8, "RWORK is too short"));
    }
    if (iwork.get_data().len() as i32) < liwmin {
        return Err(LapackError::invalid_argument(9, "IWORK is too short"));
    }
    let nu = n as usize;
    let ldzu = ldz as usize;
    if nu == 0 {
        return Ok(0);
    }
    if nu == 1 {
        if icompz != 0 {
            z.get_data_mut()[0] = T::one();
        }
        return Ok(0);
    }
    let mut info = 0;
    let finish_up = |work: &mut Fa<T>, rwork: &mut Fa<R>, iwork: &mut Fa<i32>| {
        work.get_data_mut()[0] = T::from_real(R::from(lwmin).expect("fits"));
        rwork.get_data_mut()[0] = R::from(lrwmin).expect("fits");
        iwork.get_data_mut()[0] = liwmin;
    };
    if icompz == 0 {
        info = (rk.sterf)(n, d, e)?;
        finish_up(work, rwork, iwork);
        return Ok(info);
    }
    if n <= smlsiz {
        info = (kit.zsteqr)(compz, n, d, e, z, ldz, rwork)?;
        finish_up(work, rwork, iwork);
        return Ok(info);
    }
    if icompz == 2 {
        // DLASET('Full', N, N, ZERO, ONE, RWORK, N); LL = N*N + 1;
        // DSTEDC('I', N, D, E, RWORK, N, RWORK(LL), LRWORK-LL+1, IWORK, LIWORK, INFO)
        let ll = nu * nu + 1;
        let mut zz = FortranArray::new(&vec![zero; nu * nu], &[nu, nu]);
        for j in 0..nu {
            zz.get_data_mut()[j + j * nu] = one;
        }
        let rlen = rwork.get_data().len() - ll + 1;
        let mut rw = FortranArray::new(&rwork.get_data()[ll - 1..], &[rlen]);
        info = (kit.stedc)(Compz::Identity, n, d, e, &mut zz, n, &mut rw, iwork)?;
        rwork.get_data_mut()[ll - 1..].copy_from_slice(rw.get_data());
        rwork.get_data_mut()[..nu * nu].copy_from_slice(zz.get_data());
        for j in 0..nu {
            for i in 0..nu {
                z.get_data_mut()[i + j * ldzu] = T::from_real(rwork.get_data()[j * nu + i]);
            }
        }
        finish_up(work, rwork, iwork);
        return Ok(info);
    }
    // ICOMPZ = 1: scale / split loop.
    let orgnrm0 = (rk.lanst)(Norm::Max, n, d, e);
    if orgnrm0 == zero {
        finish_up(work, rwork, iwork);
        return Ok(info);
    }
    let eps = rk.eps;
    let mut start = 1usize;
    'outer: while start <= nu {
        let mut finish = start;
        while finish < nu {
            let dd = d.get_data();
            let tiny = eps * dd[finish - 1].abs().sqrt() * dd[finish].abs().sqrt();
            if e.get_data()[finish - 1].abs() > tiny {
                finish += 1;
            } else {
                break;
            }
        }
        let m = finish - start + 1;
        if m as i32 > smlsiz {
            let orgnrm = (rk.lanst)(
                Norm::Max,
                m as i32,
                &win(d.get_data(), start - 1, m),
                &win(e.get_data(), start - 1, m - 1),
            );
            {
                let mut dv = FortranArray::new(&d.get_data()[start - 1..start - 1 + m], &[m, 1]);
                (rk.lascl)(
                    MatrixType::General,
                    0,
                    0,
                    orgnrm,
                    one,
                    m as i32,
                    1,
                    &mut dv,
                    m as i32,
                )?;
                d.get_data_mut()[start - 1..start - 1 + m].copy_from_slice(dv.get_data());
                let mut ev =
                    FortranArray::new(&e.get_data()[start - 1..start - 1 + m - 1], &[m - 1, 1]);
                (rk.lascl)(
                    MatrixType::General,
                    0,
                    0,
                    orgnrm,
                    one,
                    m as i32 - 1,
                    1,
                    &mut ev,
                    m as i32 - 1,
                )?;
                e.get_data_mut()[start - 1..start - 1 + m - 1].copy_from_slice(ev.get_data());
            }
            info = laed0_complex(
                n,
                m as i32,
                &mut d.get_data_mut()[start - 1..],
                &mut e.get_data_mut()[start - 1..],
                &mut z.get_data_mut()[(start - 1) * ldzu..],
                ldz,
                work.get_data_mut(),
                n,
                rwork.get_data_mut(),
                iwork.get_data_mut(),
                &kit.ck,
            )?;
            if info > 0 {
                let mi = m as i32;
                let st = start as i32;
                info = (info / (mi + 1) + st - 1) * (n + 1) + info % (mi + 1) + st - 1;
                break 'outer;
            }
            let mut dv = FortranArray::new(&d.get_data()[start - 1..start - 1 + m], &[m, 1]);
            (rk.lascl)(
                MatrixType::General,
                0,
                0,
                one,
                orgnrm,
                m as i32,
                1,
                &mut dv,
                m as i32,
            )?;
            d.get_data_mut()[start - 1..start - 1 + m].copy_from_slice(dv.get_data());
        } else {
            // DSTEQR('I', M, D(START), E(START), RWORK, M, RWORK(M*M+1), INFO)
            let mut dv = win(d.get_data(), start - 1, m);
            let mut ev = win(e.get_data(), start - 1, m - 1);
            let mut zz = FortranArray::new(&vec![zero; m * m], &[m, m]);
            let mut wv = FortranArray::new(
                &vec![zero; (2 * m).saturating_sub(2).max(1)],
                &[(2 * m).saturating_sub(2).max(1)],
            );
            info = (rk.steqr)(
                Compz::Identity,
                m as i32,
                &mut dv,
                &mut ev,
                &mut zz,
                m as i32,
                &mut wv,
            )?;
            d.get_data_mut()[start - 1..start - 1 + m].copy_from_slice(&dv.get_data()[..m]);
            e.get_data_mut()[start - 1..start - 1 + m - 1].copy_from_slice(&ev.get_data()[..m - 1]);
            rwork.get_data_mut()[..m * m].copy_from_slice(zz.get_data());
            // ZLACRM(N, M, Z(1,START), LDZ, RWORK, M, WORK, N, RWORK(M*M+1))
            let mut a = FortranArray::new(&vec![T::zero(); nu * m], &[nu, m]);
            for j in 0..m {
                a.get_data_mut()[j * nu..j * nu + nu].copy_from_slice(
                    &z.get_data()[(start - 1 + j) * ldzu..(start - 1 + j) * ldzu + nu],
                );
            }
            let b = FortranArray::new(&rwork.get_data()[..m * m], &[m, m]);
            let mut c = FortranArray::new(&vec![T::zero(); nu * m], &[nu, m]);
            let rlen = 2 * nu * m;
            let mut rw = FortranArray::new(&rwork.get_data()[m * m..m * m + rlen], &[rlen]);
            (kit.lacrm)(n, m as i32, &a, n, &b, m as i32, &mut c, n, &mut rw);
            rwork.get_data_mut()[m * m..m * m + rlen].copy_from_slice(rw.get_data());
            work.get_data_mut()[..nu * m].copy_from_slice(c.get_data());
            // ZLACPY('A', N, M, WORK, N, Z(1,START), LDZ)
            for j in 0..m {
                z.get_data_mut()[(start - 1 + j) * ldzu..(start - 1 + j) * ldzu + nu]
                    .copy_from_slice(&work.get_data()[j * nu..j * nu + nu]);
            }
            if info > 0 {
                info = (start * (nu + 1) + finish) as i32;
                break 'outer;
            }
        }
        start = finish + 1;
    }
    if info == 0 {
        let dd = d.get_data_mut();
        let zd = z.get_data_mut();
        for ii in 2..=nu {
            let i = ii - 1;
            let mut k = i;
            let mut p = dd[i - 1];
            for j in ii..=nu {
                if dd[j - 1] < p {
                    k = j;
                    p = dd[j - 1];
                }
            }
            if k != i {
                dd[k - 1] = dd[i - 1];
                dd[i - 1] = p;
                for r in 0..nu {
                    zd.swap(r + (i - 1) * ldzu, r + (k - 1) * ldzu);
                }
            }
        }
    }
    finish_up(work, rwork, iwork);
    Ok(info)
}
