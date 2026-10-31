//! Computes the eigenvalues of a Hessenberg matrix `H` and, optionally, the
//! matrices `T` and `Z` from the Schur decomposition `H = Z T Zᴴ`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `hseqr` computes the eigenvalues of a Hessenberg matrix `H` and,
//! optionally, the matrices `T` and `Z` from the Schur decomposition
//! `H = Z T Zᴴ`, where `T` is an upper (quasi-)triangular matrix (the Schur
//! form), and `Z` is the orthogonal (unitary) matrix of Schur vectors.
//! Optionally `Z` may be postmultiplied into an input orthogonal (unitary)
//! matrix `Q`, so that this routine can give the Schur factorization of a
//! matrix `A` which has been reduced to the Hessenberg form `H` by the
//! orthogonal matrix `Q`: `A = Q H Qᴴ = (QZ) T (QZ)ᴴ`.
//!
//! For matrices up to order 15 it uses [`crate::lahqr`], otherwise the
//! multishift QR algorithm of [`crate::laqr0`].
//!
//! # Arguments
//! - `job`: [`SchurJob::Eigenvalues`] or [`SchurJob::Schur`].
//! - `compz`: [`Compz::NoVectors`] (no Schur vectors), [`Compz::Update`]
//!   (`Z` contains an orthogonal matrix `Q` which is updated) or
//!   [`Compz::Identity`] (`Z` is initialised to the identity first).
//! - `n`: The order of `H`.
//! - `ilo`, `ihi`: It is assumed that `H` is already upper triangular in
//!   rows and columns `1:ilo-1` and `ihi+1:n` (as set by [`crate::gebal`]);
//!   otherwise `ilo = 1`, `ihi = n`.
//! - `h`, `ldh`: `[in,out]` the upper Hessenberg matrix.
//! - `wr`, `wi` (real) / `w` (complex): The computed eigenvalues. In the real
//!   case complex conjugate pairs appear consecutively with the eigenvalue
//!   having positive imaginary part first.
//! - `z`, `ldz`: `[in,out]` the Schur vectors, if `compz` is not
//!   `NoVectors`.
//! - `work`: Workspace; its length plays the reference's `LWORK` (at least
//!   `max(1, n)`; see [`dhseqr_work_size`] and friends), and `work(1)`
//!   returns the optimum.
//!
//! # Errors
//! Validates `n` (3), `ilo` (4), `ihi` (5), `ldh` (7), `ldz` (11, or 10 for
//! the complex forms) and the length of `work` (12, or 11 for the complex
//! forms).
//!
//! # Returns
//! `Ok(0)` on success. `Ok(i)` with `i > 0`: `hseqr` failed to compute all
//! of the eigenvalues. Elements `i+1:n` of the eigenvalues contain those
//! that have been successfully computed; the contents of `h` and `z` are
//! then partially updated.
//!
//! # Note
//! The reference's small-matrix fallback (`n < 49`) runs [`crate::laqr0`] on
//! a padded `49 x 49` local copy `HL` of `H`; it is reproduced as such.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::helpers::blocks::{block, put_block};
use crate::ilaenv::ilaenv;
use crate::lahqr::{clahqr, dlahqr, slahqr, zlahqr};
use crate::laqr0::{
    claqr0, claqr0_work_size, dlaqr0, dlaqr0_work_size, slaqr0, slaqr0_work_size, zlaqr0,
    zlaqr0_work_size,
};
use crate::options::{Compz, SchurJob};
use num_core::complex::Complex;

type Fa<T> = FortranArray<T>;
const NTINY: i32 = 15;
const NL: i32 = 49;

type RLahqr<R> = fn(
    bool,
    bool,
    i32,
    i32,
    i32,
    &mut Fa<R>,
    i32,
    &mut Fa<R>,
    &mut Fa<R>,
    i32,
    i32,
    &mut Fa<R>,
    i32,
) -> Result<i32>;
type RLaqr0<R> = crate::laqr2::Lahqr13<R>;
type CLahqr<T> = fn(
    bool,
    bool,
    i32,
    i32,
    i32,
    &mut Fa<T>,
    i32,
    &mut Fa<T>,
    i32,
    i32,
    &mut Fa<T>,
    i32,
) -> Result<i32>;
type CLaqr0<T> = crate::laqr2::CLahqr13<T>;

fn flags(job: SchurJob, compz: Compz) -> (bool, bool, bool) {
    let wantt = job == SchurJob::Schur;
    let initz = compz == Compz::Identity;
    let wantz = initz || compz == Compz::Update;
    (wantt, wantz, initz)
}

fn nmin_of(name: &str, job: SchurJob, compz: Compz, n: i32, ilo: i32, ihi: i32, lwork: i32) -> i32 {
    let opts = format!("{}{}", job.to_char(), compz.to_char());
    NTINY.max(ilaenv(12, name, &opts, n, ilo, ihi, lwork))
}

macro_rules! hseqr_real {
    ($(#[$doc:meta])* $name:ident, $size:ident, $r:ty, $nm:literal, $lahqr:ident, $laqr0:ident,
     $laqr0_ws:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            job: SchurJob,
            compz: Compz,
            n: i32,
            ilo: i32,
            ihi: i32,
            h: &mut FortranArray<$r>,
            ldh: i32,
            wr: &mut FortranArray<$r>,
            wi: &mut FortranArray<$r>,
            z: &mut FortranArray<$r>,
            ldz: i32,
            work: &mut FortranArray<$r>,
        ) -> Result<i32> {
            hseqr_r(job, compz, n, ilo, ihi, h, ldh, wr, wi, z, ldz, work, $nm, $lahqr, $laqr0)
        }

        /// The workspace length (`LWORK`) the routine performs best with:
        /// the reference's workspace query.
        #[must_use]
        pub fn $size(job: SchurJob, compz: Compz, n: i32, ilo: i32, ihi: i32) -> i32 {
            let (wantt, wantz, _) = flags(job, compz);
            if n == 0 {
                1
            } else {
                1.max(n).max($laqr0_ws(n, ilo, ihi, wantt, wantz))
            }
        }
    };
}

hseqr_real!(
    /// Real Single Precision implementation of `hseqr`
    shseqr,
    shseqr_work_size,
    f32,
    "SHSEQR",
    slahqr,
    slaqr0,
    slaqr0_work_size
);
hseqr_real!(
    /// Real Double Precision implementation of `hseqr`
    dhseqr,
    dhseqr_work_size,
    f64,
    "DHSEQR",
    dlahqr,
    dlaqr0,
    dlaqr0_work_size
);

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation
)]
fn hseqr_r<R: RealScalar>(
    job: SchurJob,
    compz: Compz,
    n: i32,
    ilo: i32,
    ihi: i32,
    h: &mut Fa<R>,
    ldh: i32,
    wr: &mut Fa<R>,
    wi: &mut Fa<R>,
    z: &mut Fa<R>,
    ldz: i32,
    work: &mut Fa<R>,
    name: &str,
    lahqr: RLahqr<R>,
    laqr0: RLaqr0<R>,
) -> Result<i32> {
    let (zero, one) = (R::zero(), R::one());
    let (wantt, wantz, initz) = flags(job, compz);
    let lwork = work.get_data().len() as i32;
    let as_r = |x: i32| R::from(f64::from(x)).expect("an i32 fits every Float");
    if lwork >= 1 {
        work.get_data_mut()[0] = as_r(1.max(n));
    }
    if n < 0 {
        return Err(LapackError::invalid_argument(3, "N must be non-negative"));
    }
    if ilo < 1 || ilo > 1.max(n) {
        return Err(LapackError::invalid_argument(
            4,
            "ILO must be in 1..=max(1, N)",
        ));
    }
    if ihi < ilo.min(n) || ihi > n {
        return Err(LapackError::invalid_argument(
            5,
            "IHI must be in min(ILO, N)..=N",
        ));
    }
    if ldh < 1.max(n) {
        return Err(LapackError::invalid_argument(
            7,
            "LDH must be at least max(1, N)",
        ));
    }
    if ldz < 1 || (wantz && ldz < 1.max(n)) {
        return Err(LapackError::invalid_argument(11, "LDZ is too small"));
    }
    if lwork < 1.max(n) {
        return Err(LapackError::invalid_argument(
            12,
            "WORK must have at least max(1, N) elements",
        ));
    }
    if n == 0 {
        return Ok(0);
    }
    let (ldh_u, ldz_u) = (ldh as usize, ldz as usize);
    let ix = |i: i32| (i - 1) as usize;
    let ih = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldh_u;

    // ==== copy eigenvalues isolated by DGEBAL ====
    for i in 1..ilo {
        let v = h.get_data()[ih(i, i)];
        wr.get_data_mut()[ix(i)] = v;
        wi.get_data_mut()[ix(i)] = zero;
    }
    for i in ihi + 1..=n {
        let v = h.get_data()[ih(i, i)];
        wr.get_data_mut()[ix(i)] = v;
        wi.get_data_mut()[ix(i)] = zero;
    }
    // ==== Initialize Z, if requested ====
    if initz {
        let zd = z.get_data_mut();
        for c in 0..n as usize {
            for r in 0..n as usize {
                zd[r + c * ldz_u] = if r == c { one } else { zero };
            }
        }
    }
    // ==== Quick return if possible ====
    if ilo == ihi {
        let v = h.get_data()[ih(ilo, ilo)];
        wr.get_data_mut()[ix(ilo)] = v;
        wi.get_data_mut()[ix(ilo)] = zero;
        return Ok(0);
    }

    // ==== DLAHQR/DLAQR0 crossover point ====
    let nmin = nmin_of(name, job, compz, n, ilo, ihi, lwork);
    let mut info;
    if n > nmin {
        // ==== DLAQR0 for big matrices ====
        info = laqr0(
            wantt, wantz, n, ilo, ihi, h, ldh, wr, wi, ilo, ihi, z, ldz, work,
        )?;
    } else {
        // ==== Small matrix ====
        info = lahqr(wantt, wantz, n, ilo, ihi, h, ldh, wr, wi, ilo, ihi, z, ldz)?;
        if info > 0 {
            // ==== A rare DLAHQR failure! DLAQR0 sometimes succeeds when
            // DLAHQR fails. ====
            let kbot = info;
            if n >= NL {
                // ==== Larger matrices have enough subdiagonal scratch space
                // to call DLAQR0 directly. ====
                info = laqr0(
                    wantt, wantz, n, ilo, kbot, h, ldh, wr, wi, ilo, ihi, z, ldz, work,
                )?;
            } else {
                // ==== Tiny matrices don't have enough subdiagonal scratch
                // space to benefit from DLAQR0. Hence, tiny matrices must be
                // copied into a larger array before calling DLAQR0. ====
                let (nlu, nu) = (NL as usize, n as usize);
                let mut hl = vec![zero; nlu * nlu];
                let src = block(h.get_data(), 0, ldh_u, nu, nu);
                put_block(&mut hl, 0, nlu, nu, nu, &src);
                // HL(N+1,N) = ZERO; DLASET('A', NL, NL-N, 0, 0, HL(1,N+1), NL)
                hl[nu + (nu - 1) * nlu] = zero;
                for c in nu..nlu {
                    for r in 0..nlu {
                        hl[r + c * nlu] = zero;
                    }
                }
                let mut hla = FortranArray::new(&hl, &[nlu, nlu]);
                let mut workl = FortranArray::new(&vec![zero; nlu], &[nlu]);
                info = laqr0(
                    wantt, wantz, NL, ilo, kbot, &mut hla, NL, wr, wi, ilo, ihi, z, ldz, &mut workl,
                )?;
                if wantt || info != 0 {
                    let back = block(hla.get_data(), 0, nlu, nu, nu);
                    put_block(h.get_data_mut(), 0, ldh_u, nu, nu, &back);
                }
            }
        }
    }

    // ==== Clear out the trash, if necessary. ====
    if (wantt || info != 0) && n > 2 {
        let hd = h.get_data_mut();
        for c in 1..=n - 2 {
            for r in c..=n - 2 {
                hd[(r + 2 - 1) as usize + (c - 1) as usize * ldh_u] = zero;
            }
        }
    }
    // ==== Ensure reported workspace size is backward-compatible with
    // previous LAPACK versions. ====
    let w1 = work.get_data()[0];
    work.get_data_mut()[0] = as_r(1.max(n)).max(w1);
    Ok(info)
}

macro_rules! hseqr_complex {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $r:ty, $nm:literal, $lahqr:ident,
     $laqr0:ident, $laqr0_ws:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            job: SchurJob,
            compz: Compz,
            n: i32,
            ilo: i32,
            ihi: i32,
            h: &mut FortranArray<$t>,
            ldh: i32,
            w: &mut FortranArray<$t>,
            z: &mut FortranArray<$t>,
            ldz: i32,
            work: &mut FortranArray<$t>,
        ) -> Result<i32> {
            hseqr_c::<$t, $r>(job, compz, n, ilo, ihi, h, ldh, w, z, ldz, work, $nm, $lahqr, $laqr0)
        }

        /// The workspace length (`LWORK`) the routine performs best with:
        /// the reference's workspace query.
        #[must_use]
        pub fn $size(job: SchurJob, compz: Compz, n: i32, ilo: i32, ihi: i32) -> i32 {
            let (wantt, wantz, _) = flags(job, compz);
            if n == 0 {
                1
            } else {
                1.max(n).max($laqr0_ws(n, ilo, ihi, wantt, wantz))
            }
        }
    };
}

hseqr_complex!(
    /// Complex Single Precision implementation of `hseqr`
    chseqr,
    chseqr_work_size,
    Complex<f32>,
    f32,
    "CHSEQR",
    clahqr,
    claqr0,
    claqr0_work_size
);
hseqr_complex!(
    /// Complex Double Precision implementation of `hseqr`
    zhseqr,
    zhseqr_work_size,
    Complex<f64>,
    f64,
    "ZHSEQR",
    zlahqr,
    zlaqr0,
    zlaqr0_work_size
);

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation
)]
fn hseqr_c<T: Scalar<Real = R> + Number, R: RealScalar>(
    job: SchurJob,
    compz: Compz,
    n: i32,
    ilo: i32,
    ihi: i32,
    h: &mut Fa<T>,
    ldh: i32,
    w: &mut Fa<T>,
    z: &mut Fa<T>,
    ldz: i32,
    work: &mut Fa<T>,
    name: &str,
    lahqr: CLahqr<T>,
    laqr0: CLaqr0<T>,
) -> Result<i32> {
    let (zero, one) = (T::zero(), T::one());
    let (wantt, wantz, initz) = flags(job, compz);
    let lwork = work.get_data().len() as i32;
    let as_t = |x: i32| T::from_real(R::from(f64::from(x)).expect("an i32 fits every Float"));
    if lwork >= 1 {
        work.get_data_mut()[0] = as_t(1.max(n));
    }
    if n < 0 {
        return Err(LapackError::invalid_argument(3, "N must be non-negative"));
    }
    if ilo < 1 || ilo > 1.max(n) {
        return Err(LapackError::invalid_argument(
            4,
            "ILO must be in 1..=max(1, N)",
        ));
    }
    if ihi < ilo.min(n) || ihi > n {
        return Err(LapackError::invalid_argument(
            5,
            "IHI must be in min(ILO, N)..=N",
        ));
    }
    if ldh < 1.max(n) {
        return Err(LapackError::invalid_argument(
            7,
            "LDH must be at least max(1, N)",
        ));
    }
    if ldz < 1 || (wantz && ldz < 1.max(n)) {
        return Err(LapackError::invalid_argument(10, "LDZ is too small"));
    }
    if lwork < 1.max(n) {
        return Err(LapackError::invalid_argument(
            11,
            "WORK must have at least max(1, N) elements",
        ));
    }
    if n == 0 {
        return Ok(0);
    }
    let (ldh_u, ldz_u) = (ldh as usize, ldz as usize);
    let ix = |i: i32| (i - 1) as usize;
    let ih = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldh_u;

    // ==== copy eigenvalues isolated by ZGEBAL ====
    for i in 1..ilo {
        let v = h.get_data()[ih(i, i)];
        w.get_data_mut()[ix(i)] = v;
    }
    for i in ihi + 1..=n {
        let v = h.get_data()[ih(i, i)];
        w.get_data_mut()[ix(i)] = v;
    }
    // ==== Initialize Z, if requested ====
    if initz {
        let zd = z.get_data_mut();
        for c in 0..n as usize {
            for r in 0..n as usize {
                zd[r + c * ldz_u] = if r == c { one } else { zero };
            }
        }
    }
    // ==== Quick return if possible ====
    if ilo == ihi {
        let v = h.get_data()[ih(ilo, ilo)];
        w.get_data_mut()[ix(ilo)] = v;
        return Ok(0);
    }

    let nmin = nmin_of(name, job, compz, n, ilo, ihi, lwork);
    let mut info;
    if n > nmin {
        info = laqr0(wantt, wantz, n, ilo, ihi, h, ldh, w, ilo, ihi, z, ldz, work)?;
    } else {
        info = lahqr(wantt, wantz, n, ilo, ihi, h, ldh, w, ilo, ihi, z, ldz)?;
        if info > 0 {
            let kbot = info;
            if n >= NL {
                info = laqr0(
                    wantt, wantz, n, ilo, kbot, h, ldh, w, ilo, ihi, z, ldz, work,
                )?;
            } else {
                let (nlu, nu) = (NL as usize, n as usize);
                let mut hl = vec![zero; nlu * nlu];
                let src = block(h.get_data(), 0, ldh_u, nu, nu);
                put_block(&mut hl, 0, nlu, nu, nu, &src);
                hl[nu + (nu - 1) * nlu] = zero;
                for c in nu..nlu {
                    for r in 0..nlu {
                        hl[r + c * nlu] = zero;
                    }
                }
                let mut hla = FortranArray::new(&hl, &[nlu, nlu]);
                let mut workl = FortranArray::new(&vec![zero; nlu], &[nlu]);
                info = laqr0(
                    wantt, wantz, NL, ilo, kbot, &mut hla, NL, w, ilo, ihi, z, ldz, &mut workl,
                )?;
                if wantt || info != 0 {
                    let back = block(hla.get_data(), 0, nlu, nu, nu);
                    put_block(h.get_data_mut(), 0, ldh_u, nu, nu, &back);
                }
            }
        }
    }

    // ==== Clear out the trash, if necessary. ====
    if (wantt || info != 0) && n > 2 {
        let hd = h.get_data_mut();
        for c in 1..=n - 2 {
            for r in c..=n - 2 {
                hd[(r + 2 - 1) as usize + (c - 1) as usize * ldh_u] = zero;
            }
        }
    }
    // ==== Ensure reported workspace size is backward-compatible with
    // previous LAPACK versions. ====
    let w1 = work.get_data()[0].real_part();
    let nn = R::from(f64::from(1.max(n))).expect("n");
    work.get_data_mut()[0] = T::from_real(if nn > w1 { nn } else { w1 });
    Ok(info)
}
