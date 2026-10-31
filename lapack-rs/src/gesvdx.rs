//! Computes the singular value decomposition of a general matrix, selected
//! singular values and vectors.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gesvdx` computes the singular value decomposition `A = U*Σ*Vᴴ` of an
//! `m` by `n` matrix, but only the singular values selected by `range` (all,
//! those in `[vl, vu)`, or the `il`-th through `iu`-th largest) and their
//! vectors. `A` is reduced to bidiagonal form (preceded by a QR or LQ
//! factorization when one dimension is much larger), the selected singular
//! triplets of the bidiagonal matrix come from [`crate::bdsvdx`], and the
//! vectors are back-transformed. The real forms are `sgesvdx`/`dgesvdx`; the
//! complex ones `cgesvdx`/`zgesvdx` (which take a real workspace `rwork`).
//!
//! # Arguments
//! - `jobu`, `jobvt`: [`EigJob::Vectors`] computes the first `ns` left /
//!   right singular vectors; [`EigJob::NoVectors`] none.
//! - `range`, `vl`, `vu`, `il`, `iu`: Which singular values.
//! - `m`, `n`, `a`, `lda`: The matrix (destroyed).
//! - `ns`: `[out]` the number of singular values found.
//! - `s`: `[out]` the singular values, decreasing, dimension `min(m,n)`.
//! - `u`, `ldu`: `[out]` `m` by `ns` left singular vectors.
//! - `vt`, `ldvt`: `[out]` `ns` by `n` right singular vectors (conjugate
//!   transposed).
//! - `work`: Workspace; its length is the reference's `LWORK`. The
//!   `*_work_size` functions give the minimum and the optimum.
//! - `rwork` (complex): real workspace.
//! - `iwork`: integer workspace, dimension `12*min(m,n)`.
//!
//! # Errors
//! Validates `jobu` .. `iu` (as the reference, with its numbering), `ldu`
//! (15), `ldvt` (17) and the length of `work` (18).
//!
//! # Returns
//! `Ok(0)` on success, or the positive `info` of [`crate::bdsvdx`].

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cognitive_complexity,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::many_single_char_names,
    clippy::needless_pass_by_ref_mut,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    unused_assignments
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::bdsvdx::{dbdsvdx, sbdsvdx};
use crate::error::{LapackError, Result};
use crate::gebrd::{cgebrd, dgebrd, sgebrd, zgebrd};
use crate::gelqf::{cgelqf, dgelqf, sgelqf, zgelqf};
use crate::geqrf::{cgeqrf, dgeqrf, sgeqrf, zgeqrf};
use crate::helpers::blocks::vector;
use crate::ilaenv::ilaenv;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lange::{clange, dlange, slange, zlange};
use crate::lascl::{clascl, dlascl, slascl, zlascl};
use crate::options::{EigJob, EigRange, MatrixType, Norm, Side, Trans, Uplo, Vect};
use crate::ormbr::{cunmbr, dormbr, sormbr, zunmbr};
use crate::ormlq::{cunmlq, dormlq, sormlq, zunmlq};
use crate::ormqr::{cunmqr, dormqr, sormqr, zunmqr};

type Fa<T> = FortranArray<T>;

struct Kit<T: Number, R: RealScalar> {
    complex: bool,
    names: [&'static str; 6],
    safmin: R,
    eps: R,
    lange: fn(Norm, i32, i32, &Fa<T>, i32, &mut Fa<R>) -> R,
    lascl: fn(MatrixType, i32, i32, R, R, i32, i32, &mut Fa<T>, i32) -> Result<()>,
    lascl_r: fn(MatrixType, i32, i32, R, R, i32, i32, &mut Fa<R>, i32) -> Result<()>,
    geqrf: fn(i32, i32, &mut Fa<T>, i32, &mut Fa<T>, &mut Fa<T>) -> Result<()>,
    gelqf: fn(i32, i32, &mut Fa<T>, i32, &mut Fa<T>, &mut Fa<T>) -> Result<()>,
    gebrd: fn(
        i32,
        i32,
        &mut Fa<T>,
        i32,
        &mut Fa<R>,
        &mut Fa<R>,
        &mut Fa<T>,
        &mut Fa<T>,
        &mut Fa<T>,
    ) -> Result<()>,
    ormbr: fn(
        Vect,
        Side,
        Trans,
        i32,
        i32,
        i32,
        &Fa<T>,
        i32,
        &Fa<T>,
        &mut Fa<T>,
        i32,
        &mut Fa<T>,
    ) -> Result<()>,
    ormqr: fn(
        Side,
        Trans,
        i32,
        i32,
        i32,
        &Fa<T>,
        i32,
        &Fa<T>,
        &mut Fa<T>,
        i32,
        &mut Fa<T>,
    ) -> Result<()>,
    ormlq: fn(
        Side,
        Trans,
        i32,
        i32,
        i32,
        &Fa<T>,
        i32,
        &Fa<T>,
        &mut Fa<T>,
        i32,
        &mut Fa<T>,
    ) -> Result<()>,
    bdsvdx: fn(
        Uplo,
        EigJob,
        EigRange,
        i32,
        &mut Fa<R>,
        &mut Fa<R>,
        R,
        R,
        i32,
        i32,
        &mut i32,
        &mut Fa<R>,
        &mut Fa<R>,
        i32,
        &mut Fa<R>,
        &mut Fa<i32>,
    ) -> Result<i32>,
}

macro_rules! gesvdx_real {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $lamch:ident, $names:expr, $lange:ident,
     $lascl:ident, $geqrf:ident, $gelqf:ident, $gebrd:ident, $ormbr:ident, $ormqr:ident,
     $ormlq:ident, $bdsvdx:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            jobu: EigJob,
            jobvt: EigJob,
            range: EigRange,
            m: i32,
            n: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            vl: $t,
            vu: $t,
            il: i32,
            iu: i32,
            ns: &mut i32,
            s: &mut FortranArray<$t>,
            u: &mut FortranArray<$t>,
            ldu: i32,
            vt: &mut FortranArray<$t>,
            ldvt: i32,
            work: &mut FortranArray<$t>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let kit = Kit::<$t, $t> {
                complex: false,
                names: $names,
                safmin: $lamch(MachineParam::SafeMin),
                eps: $lamch(MachineParam::Precision),
                lange: $lange,
                lascl: $lascl,
                lascl_r: $lascl,
                geqrf: $geqrf,
                gelqf: $gelqf,
                gebrd: $gebrd,
                ormbr: $ormbr,
                ormqr: $ormqr,
                ormlq: $ormlq,
                bdsvdx: $bdsvdx,
            };
            let mut rwork = FortranArray::new(&[0.0 as $t], &[1]);
            gesvdx(
                jobu, jobvt, range, m, n, a, lda, vl, vu, il, iu, ns, s, u, ldu, vt, ldvt, work,
                &mut rwork, iwork, &kit,
            )
        }

        /// `(lwork_min, lwork_opt)` for this call.
        #[must_use]
        pub fn $size(jobu: EigJob, jobvt: EigJob, m: i32, n: i32) -> (i32, i32) {
            sizes(jobu, jobvt, m, n, false, $names)
        }
    };
}
macro_rules! gesvdx_complex {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $r:ty, $lamch:ident, $names:expr,
     $lange:ident, $lascl:ident, $lascl_r:ident, $geqrf:ident, $gelqf:ident, $gebrd:ident,
     $ormbr:ident, $ormqr:ident, $ormlq:ident, $bdsvdx:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            jobu: EigJob,
            jobvt: EigJob,
            range: EigRange,
            m: i32,
            n: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            vl: $r,
            vu: $r,
            il: i32,
            iu: i32,
            ns: &mut i32,
            s: &mut FortranArray<$r>,
            u: &mut FortranArray<$t>,
            ldu: i32,
            vt: &mut FortranArray<$t>,
            ldvt: i32,
            work: &mut FortranArray<$t>,
            rwork: &mut FortranArray<$r>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let kit = Kit::<$t, $r> {
                complex: true,
                names: $names,
                safmin: $lamch(MachineParam::SafeMin),
                eps: $lamch(MachineParam::Precision),
                lange: $lange,
                lascl: $lascl,
                lascl_r: $lascl_r,
                geqrf: $geqrf,
                gelqf: $gelqf,
                gebrd: $gebrd,
                ormbr: $ormbr,
                ormqr: $ormqr,
                ormlq: $ormlq,
                bdsvdx: $bdsvdx,
            };
            gesvdx(
                jobu, jobvt, range, m, n, a, lda, vl, vu, il, iu, ns, s, u, ldu, vt, ldvt, work,
                rwork, iwork, &kit,
            )
        }

        /// `(lwork_min, lwork_opt)` for this call.
        #[must_use]
        pub fn $size(jobu: EigJob, jobvt: EigJob, m: i32, n: i32) -> (i32, i32) {
            sizes(jobu, jobvt, m, n, true, $names)
        }
    };
}

gesvdx_real!(
    /// Real Single Precision implementation of `gesvdx`
    sgesvdx,
    sgesvdx_work_size,
    f32,
    slamch,
    ["SGESVD", "SGEQRF", "SGELQF", "SGEBRD", "SORMQR", "SORMLQ"],
    slange,
    slascl,
    sgeqrf,
    sgelqf,
    sgebrd,
    sormbr,
    sormqr,
    sormlq,
    sbdsvdx
);
gesvdx_real!(
    /// Real Double Precision implementation of `gesvdx`
    dgesvdx,
    dgesvdx_work_size,
    f64,
    dlamch,
    ["DGESVD", "DGEQRF", "DGELQF", "DGEBRD", "DORMQR", "DORMLQ"],
    dlange,
    dlascl,
    dgeqrf,
    dgelqf,
    dgebrd,
    dormbr,
    dormqr,
    dormlq,
    dbdsvdx
);
gesvdx_complex!(
    /// Complex Single Precision implementation of `gesvdx`
    cgesvdx,
    cgesvdx_work_size,
    Complex<f32>,
    f32,
    slamch,
    ["CGESVD", "CGEQRF", "CGELQF", "CGEBRD", "CUNMQR", "CUNMLQ"],
    clange,
    clascl,
    slascl,
    cgeqrf,
    cgelqf,
    cgebrd,
    cunmbr,
    cunmqr,
    cunmlq,
    sbdsvdx
);
gesvdx_complex!(
    /// Complex Double Precision implementation of `gesvdx`
    zgesvdx,
    zgesvdx_work_size,
    Complex<f64>,
    f64,
    dlamch,
    ["ZGESVD", "ZGEQRF", "ZGELQF", "ZGEBRD", "ZUNMQR", "ZUNMLQ"],
    zlange,
    zlascl,
    dlascl,
    zgeqrf,
    zgelqf,
    zgebrd,
    zunmbr,
    zunmqr,
    zunmlq,
    dbdsvdx
);

/// `(minwrk, maxwrk)`; `mnthr` is returned alongside through `sizes_full`.
fn sizes(jobu: EigJob, jobvt: EigJob, m: i32, n: i32, complex: bool, nm: [&str; 6]) -> (i32, i32) {
    let (a, b, _) = sizes_full(jobu, jobvt, m, n, complex, nm);
    (a, b)
}

fn sizes_full(
    jobu: EigJob,
    jobvt: EigJob,
    m: i32,
    n: i32,
    complex: bool,
    nm: [&str; 6],
) -> (i32, i32, i32) {
    let wantu = jobu == EigJob::Vectors;
    let wantvt = jobvt == EigJob::Vectors;
    let minmn = m.min(n);
    let mut minwrk = 1;
    let mut maxwrk = 1;
    let mut mnthr = 0;
    let opts = format!("{}{}", jobu.to_char(), jobvt.to_char());
    if minmn > 0 {
        let il =
            |name: &str, o: &str, a: i32, b: i32, c: i32, d: i32| ilaenv(1, name, o, a, b, c, d);
        mnthr = ilaenv(6, nm[0], &opts, m, n, 0, 0);
        let (big, small) = if m >= n { (m, n) } else { (n, m) };
        let qr = if m >= n { nm[1] } else { nm[2] };
        if big >= mnthr {
            if !complex {
                maxwrk = small + small * il(qr, " ", m, n, -1, -1);
                maxwrk = maxwrk
                    .max(small * (small + 5) + 2 * small * il(nm[3], " ", small, small, -1, -1));
                if wantu {
                    maxwrk = maxwrk.max(
                        small * (small * 3 + 6) + small * il(nm[4], " ", small, small, -1, -1),
                    );
                }
                if wantvt {
                    maxwrk = maxwrk.max(
                        small * (small * 3 + 6) + small * il(nm[5], " ", small, small, -1, -1),
                    );
                }
                minwrk = small * (small * 3 + 20);
            } else {
                minwrk = small * (small + 5);
                maxwrk = small + small * il(qr, " ", m, n, -1, -1);
                maxwrk = maxwrk.max(
                    small * small + 2 * small + 2 * small * il(nm[3], " ", small, small, -1, -1),
                );
                if wantu || wantvt {
                    maxwrk = maxwrk.max(
                        small * small
                            + 2 * small
                            + small * il(nm[4], "LN", small, small, small, -1),
                    );
                }
            }
        } else if !complex {
            maxwrk = 4 * small + (m + n) * il(nm[3], " ", m, n, -1, -1);
            if wantu {
                maxwrk = maxwrk
                    .max(small * (small * 2 + 5) + small * il(nm[4], " ", small, small, -1, -1));
            }
            if wantvt {
                maxwrk = maxwrk
                    .max(small * (small * 2 + 5) + small * il(nm[5], " ", small, small, -1, -1));
            }
            minwrk = (small * (small * 2 + 19)).max(4 * small + big);
        } else {
            minwrk = 3 * small + big;
            maxwrk = 2 * small + (m + n) * il(nm[3], " ", m, n, -1, -1);
            if wantu || wantvt {
                maxwrk = maxwrk.max(2 * small + small * il(nm[4], "LN", small, small, small, -1));
            }
        }
    }
    (minwrk, maxwrk.max(minwrk), mnthr)
}

fn gesvdx<R: RealScalar + Number, T: Scalar<Real = R> + Number>(
    jobu: EigJob,
    jobvt: EigJob,
    range: EigRange,
    m: i32,
    n: i32,
    a: &mut Fa<T>,
    lda: i32,
    vl: R,
    vu: R,
    il: i32,
    iu: i32,
    ns_out: &mut i32,
    s: &mut Fa<R>,
    u: &mut Fa<T>,
    ldu: i32,
    vt: &mut Fa<T>,
    ldvt: i32,
    work: &mut Fa<T>,
    _rwork: &mut Fa<R>,
    iwork: &mut Fa<i32>,
    kit: &Kit<T, R>,
) -> Result<i32> {
    let (zero, one) = (R::zero(), R::one());
    *ns_out = 0;
    let lwork = work.get_data().len() as i32;
    let minmn = m.min(n);
    let wantu = jobu == EigJob::Vectors;
    let wantvt = jobvt == EigJob::Vectors;
    let jobz = if wantu || wantvt {
        EigJob::Vectors
    } else {
        EigJob::NoVectors
    };
    let alls = range == EigRange::All;
    let vals = range == EigRange::Value;
    let inds = range == EigRange::Index;
    if m < 0 {
        return Err(LapackError::invalid_argument(4, "M must be non-negative"));
    }
    if n < 0 {
        return Err(LapackError::invalid_argument(5, "N must be non-negative"));
    }
    if m > lda {
        return Err(LapackError::invalid_argument(7, "LDA must be at least M"));
    }
    if minmn > 0 {
        if vals {
            if vl < zero {
                return Err(LapackError::invalid_argument(8, "VL must be non-negative"));
            }
            if vu <= vl {
                return Err(LapackError::invalid_argument(9, "VU must exceed VL"));
            }
        } else if inds {
            if il < 1 || il > 1.max(minmn) {
                return Err(LapackError::invalid_argument(
                    10,
                    "IL must be in 1..=max(1, min(M,N))",
                ));
            }
            if iu < minmn.min(il) || iu > minmn {
                return Err(LapackError::invalid_argument(
                    11,
                    "IU must be in min(M,N,IL)..=min(M,N)",
                ));
            }
        }
        if wantu && ldu < m {
            return Err(LapackError::invalid_argument(15, "LDU must be at least M"));
        } else if wantvt {
            if inds {
                if ldvt < iu - il + 1 {
                    return Err(LapackError::invalid_argument(17, "LDVT is too small"));
                }
            } else if ldvt < minmn {
                return Err(LapackError::invalid_argument(
                    17,
                    "LDVT must be at least min(M,N)",
                ));
            }
        }
    }
    let (minwrk, maxwrk, mnthr) = sizes_full(
        jobu,
        jobvt,
        m,
        n,
        kit.complex,
        [
            kit.names[0],
            kit.names[1],
            kit.names[2],
            kit.names[3],
            kit.names[4],
            kit.names[5],
        ],
    );
    let as_t = |x: i32| T::from_real(R::from(x).expect("fits"));
    work.get_data_mut()[0] = as_t(maxwrk);
    if lwork < minwrk {
        return Err(LapackError::invalid_argument(
            18,
            "WORK is shorter than the minimum workspace",
        ));
    }
    if m == 0 || n == 0 {
        return Ok(0);
    }
    let (rngtgk, iltgk, iutgk) = if alls {
        (EigRange::Index, 1, minmn)
    } else if inds {
        (EigRange::Index, il, iu)
    } else {
        (EigRange::Value, 0, 0)
    };
    // Scale A if max element outside range [SMLNUM,BIGNUM]
    let smlnum = kit.safmin.sqrt() / kit.eps;
    let bignum = one / smlnum;
    let mut dum = FortranArray::new(&[zero], &[1]);
    let anrm = (kit.lange)(Norm::Max, m, n, a, lda, &mut dum);
    let mut iscl = false;
    let mut info = 0;
    if anrm > zero && anrm < smlnum {
        iscl = true;
        (kit.lascl)(MatrixType::General, 0, 0, anrm, smlnum, m, n, a, lda)?;
    } else if anrm > bignum {
        iscl = true;
        (kit.lascl)(MatrixType::General, 0, 0, anrm, bignum, m, n, a, lda)?;
    }
    let (mu, nu, ldau, ldu_u, ldvt_u) = (
        m as usize,
        n as usize,
        lda as usize,
        ldu as usize,
        ldvt as usize,
    );
    let wlen = lwork.max(1) as usize;
    let mut ns = 0i32;
    // The Golub-Kahan solve on an `k`-order bidiagonal (d, e), upper or lower;
    // returns Z (2k x (k+1)) and sets ns / info.
    macro_rules! bdsolve {
        ($uplo:expr, $k:expr, $d:expr, $e:expr) => {{
            let kk = $k as usize;
            let mut z = FortranArray::new(&vec![zero; 2 * kk * (kk + 1)], &[2 * kk, kk + 1]);
            let mut wk = vector(&vec![zero; 14 * kk + 16]);
            let mut iw = FortranArray::new(&vec![0i32; 12 * kk + 16], &[12 * kk + 16]);
            info = (kit.bdsvdx)(
                $uplo, jobz, rngtgk, $k, $d, $e, vl, vu, iltgk, iutgk, &mut ns, s, &mut z,
                2 * $k, &mut wk, &mut iw,
            )?;
            z
        }};
    }
    // U(1:k, i) = Z(1:k, i), VT(i, 1:k) = Z(k+1:2k, i)
    let fill_u = |z: &Fa<R>, k: usize, ns: usize, u: &mut Fa<T>| {
        let zd = z.get_data();
        let ud = u.get_data_mut();
        for i in 0..ns {
            for j in 0..k {
                ud[j + i * ldu_u] = T::from_real(zd[j + i * 2 * k]);
            }
        }
    };
    let fill_vt = |z: &Fa<R>, k: usize, ns: usize, vt: &mut Fa<T>| {
        let zd = z.get_data();
        let vd = vt.get_data_mut();
        for i in 0..ns {
            for j in 0..k {
                vd[i + j * ldvt_u] = T::from_real(zd[k + j + i * 2 * k]);
            }
        }
    };
    let zero_t = |arr: &mut Fa<T>, ld: usize, r0: usize, rows: usize, c0: usize, cols: usize| {
        let d = arr.get_data_mut();
        for c in 0..cols {
            for r in 0..rows {
                d[r0 + r + (c0 + c) * ld] = T::zero();
            }
        }
    };
    let sub = |real: usize, cpl: usize| {
        wlen.saturating_sub(if kit.complex { cpl } else { real })
            .max(1)
    };
    let trans_p = if kit.complex {
        Trans::ConjugateTranspose
    } else {
        Trans::Transpose
    };

    if m >= n {
        if m >= mnthr {
            // Path 1 (M much larger than N): QR first.
            let mut tau = vector(&vec![T::zero(); nu]);
            let mut wk = vector(&vec![T::zero(); (wlen).saturating_sub(nu).max(1)]);
            (kit.geqrf)(m, n, a, lda, &mut tau, &mut wk)?;
            // R into a square N x N matrix with zeros below.
            let mut r = FortranArray::new(&vec![T::zero(); nu * nu], &[nu, nu]);
            for j in 0..nu {
                for i in 0..=j {
                    r.get_data_mut()[i + j * nu] = a.get_data()[i + j * ldau];
                }
            }
            let mut d = vector(&vec![zero; nu]);
            let mut e = vector(&vec![zero; nu]);
            let mut tauq = vector(&vec![T::zero(); nu]);
            let mut taup = vector(&vec![T::zero(); nu]);
            let mut wk2 = vector(&vec![T::zero(); sub(5 * nu + nu * nu, 3 * nu + nu * nu)]);
            (kit.gebrd)(
                n, n, &mut r, n, &mut d, &mut e, &mut tauq, &mut taup, &mut wk2,
            )?;
            let z = bdsolve!(Uplo::Upper, n, &mut d, &mut e);
            let nsu = ns as usize;
            if wantu {
                fill_u(&z, nu, nsu, u);
                zero_t(u, ldu_u, nu, mu - nu, 0, nsu);
                let mut wk3 = vector(&vec![T::zero(); sub(nu * (nu * 3 + 6), 3 * nu + nu * nu)]);
                (kit.ormbr)(
                    Vect::Q,
                    Side::Left,
                    Trans::NoTranspose,
                    n,
                    ns,
                    n,
                    &r,
                    n,
                    &tauq,
                    u,
                    ldu,
                    &mut wk3,
                )?;
                (kit.ormqr)(
                    Side::Left,
                    Trans::NoTranspose,
                    m,
                    ns,
                    n,
                    a,
                    lda,
                    &tau,
                    u,
                    ldu,
                    &mut wk3,
                )?;
                info = 0;
            }
            if wantvt {
                fill_vt(&z, nu, nsu, vt);
                let mut wk3 = vector(&vec![T::zero(); sub(nu * (nu * 3 + 6), 3 * nu + nu * nu)]);
                (kit.ormbr)(
                    Vect::P,
                    Side::Right,
                    trans_p,
                    ns,
                    n,
                    n,
                    &r,
                    n,
                    &taup,
                    vt,
                    ldvt,
                    &mut wk3,
                )?;
                info = 0;
            }
        } else {
            // Path 2 (M at least N, but not much larger): bidiagonalize directly.
            let mut d = vector(&vec![zero; nu]);
            let mut e = vector(&vec![zero; nu]);
            let mut tauq = vector(&vec![T::zero(); nu]);
            let mut taup = vector(&vec![T::zero(); nu]);
            let mut wk = vector(&vec![T::zero(); sub(4 * nu, 2 * nu)]);
            (kit.gebrd)(m, n, a, lda, &mut d, &mut e, &mut tauq, &mut taup, &mut wk)?;
            let z = bdsolve!(Uplo::Upper, n, &mut d, &mut e);
            let nsu = ns as usize;
            if wantu {
                fill_u(&z, nu, nsu, u);
                zero_t(u, ldu_u, nu, mu - nu, 0, nsu);
                let mut wk3 = vector(&vec![T::zero(); sub(nu * (nu * 2 + 1) + 4 * nu, 2 * nu)]);
                (kit.ormbr)(
                    Vect::Q,
                    Side::Left,
                    Trans::NoTranspose,
                    m,
                    ns,
                    n,
                    a,
                    lda,
                    &tauq,
                    u,
                    ldu,
                    &mut wk3,
                )?;
            }
            if wantvt {
                fill_vt(&z, nu, nsu, vt);
                let mut wk3 = vector(&vec![T::zero(); sub(nu * (nu * 2 + 1) + 4 * nu, 2 * nu)]);
                (kit.ormbr)(
                    Vect::P,
                    Side::Right,
                    trans_p,
                    ns,
                    n,
                    n,
                    a,
                    lda,
                    &taup,
                    vt,
                    ldvt,
                    &mut wk3,
                )?;
            }
        }
    } else if n >= mnthr {
        // Path 3 (N much larger than M): LQ first.
        let mut tau = vector(&vec![T::zero(); mu]);
        let mut wk = vector(&vec![T::zero(); wlen.saturating_sub(mu).max(1)]);
        (kit.gelqf)(m, n, a, lda, &mut tau, &mut wk)?;
        let mut l = FortranArray::new(&vec![T::zero(); mu * mu], &[mu, mu]);
        for j in 0..mu {
            for i in j..mu {
                l.get_data_mut()[i + j * mu] = a.get_data()[i + j * ldau];
            }
        }
        let mut d = vector(&vec![zero; mu]);
        let mut e = vector(&vec![zero; mu]);
        let mut tauq = vector(&vec![T::zero(); mu]);
        let mut taup = vector(&vec![T::zero(); mu]);
        let mut wk2 = vector(&vec![T::zero(); sub(5 * mu + mu * mu, 3 * mu + mu * mu)]);
        (kit.gebrd)(
            m, m, &mut l, m, &mut d, &mut e, &mut tauq, &mut taup, &mut wk2,
        )?;
        let z = bdsolve!(Uplo::Upper, m, &mut d, &mut e);
        let nsu = ns as usize;
        if wantu {
            fill_u(&z, mu, nsu, u);
            let mut wk3 = vector(&vec![T::zero(); sub(mu * (mu * 3 + 6), 3 * mu + mu * mu)]);
            (kit.ormbr)(
                Vect::Q,
                Side::Left,
                Trans::NoTranspose,
                m,
                ns,
                m,
                &l,
                m,
                &tauq,
                u,
                ldu,
                &mut wk3,
            )?;
            info = 0;
        }
        if wantvt {
            fill_vt(&z, mu, nsu, vt);
            zero_t(vt, ldvt_u, 0, nsu, mu, nu - mu);
            let mut wk3 = vector(&vec![T::zero(); sub(mu * (mu * 3 + 6), 3 * mu + mu * mu)]);
            (kit.ormbr)(
                Vect::P,
                Side::Right,
                trans_p,
                ns,
                m,
                m,
                &l,
                m,
                &taup,
                vt,
                ldvt,
                &mut wk3,
            )?;
            (kit.ormlq)(
                Side::Right,
                Trans::NoTranspose,
                ns,
                n,
                m,
                a,
                lda,
                &tau,
                vt,
                ldvt,
                &mut wk3,
            )?;
            info = 0;
        }
    } else {
        // Path 4 (N greater than M, but not much larger): bidiagonalize directly.
        let mut d = vector(&vec![zero; mu]);
        let mut e = vector(&vec![zero; mu]);
        let mut tauq = vector(&vec![T::zero(); mu]);
        let mut taup = vector(&vec![T::zero(); mu]);
        let mut wk = vector(&vec![T::zero(); sub(4 * mu, 2 * mu)]);
        (kit.gebrd)(m, n, a, lda, &mut d, &mut e, &mut tauq, &mut taup, &mut wk)?;
        let z = bdsolve!(Uplo::Lower, m, &mut d, &mut e);
        let nsu = ns as usize;
        if wantu {
            fill_u(&z, mu, nsu, u);
            let mut wk3 = vector(&vec![T::zero(); sub(mu * (mu * 2 + 1) + 4 * mu, 2 * mu)]);
            (kit.ormbr)(
                Vect::Q,
                Side::Left,
                Trans::NoTranspose,
                m,
                ns,
                n,
                a,
                lda,
                &tauq,
                u,
                ldu,
                &mut wk3,
            )?;
            info = 0;
        }
        if wantvt {
            fill_vt(&z, mu, nsu, vt);
            zero_t(vt, ldvt_u, 0, nsu, mu, nu - mu);
            let mut wk3 = vector(&vec![T::zero(); sub(mu * (mu * 2 + 1) + 4 * mu, 2 * mu)]);
            (kit.ormbr)(
                Vect::P,
                Side::Right,
                trans_p,
                ns,
                n,
                m,
                a,
                lda,
                &taup,
                vt,
                ldvt,
                &mut wk3,
            )?;
            info = 0;
        }
    }
    // Undo scaling if necessary
    if iscl && ns > 0 {
        let nsu = ns as usize;
        let mut sv = FortranArray::new(&s.get_data()[..nsu], &[nsu, 1]);
        if anrm > bignum {
            (kit.lascl_r)(
                MatrixType::General,
                0,
                0,
                bignum,
                anrm,
                ns,
                1,
                &mut sv,
                minmn,
            )?;
        } else if anrm < smlnum {
            (kit.lascl_r)(
                MatrixType::General,
                0,
                0,
                smlnum,
                anrm,
                ns,
                1,
                &mut sv,
                minmn,
            )?;
        }
        s.get_data_mut()[..nsu].copy_from_slice(sv.get_data());
        info = 0;
    }
    *ns_out = ns;
    work.get_data_mut()[0] = as_t(maxwrk);
    let _ = &iwork;
    Ok(info)
}
