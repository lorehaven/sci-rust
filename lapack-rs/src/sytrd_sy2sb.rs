//! Two-stage tridiagonalization, stage one: `sytrd_sy2sb`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Reduces a symmetric (Hermitian) matrix `A` to a band matrix with `kd`
//! sub/superdiagonals by an orthogonal (unitary) similarity transformation;
//! the band is stored in `ab` and the reflectors in the triangle of `a` and in
//! `tau`.
//!
//! # Arguments
//! See the reference documentation. `lwork` is `work.len()`; `*_work_size`
//! gives the minimal length. The blocked QR/LQ kernels use the part of `work`
//! the reference gives them, so the block sizes agree with the reference.
//!
//! # Errors
//! Validates `uplo`-independent arguments `n` (2), `kd` (3), `lda` (5), `ldab`
//! (7) and `lwork` (10).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::similar_names,
    clippy::many_single_char_names
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::gemm::{cgemm, dgemm, sgemm, zgemm};
use crate::blas::symm::{chemm, dsymm, ssymm, zhemm};
use crate::blas::syr2k::{cher2k, dsyr2k, ssyr2k, zher2k};
use crate::error::{LapackError, Result};
use crate::gelqf::{cgelqf, dgelqf, sgelqf, zgelqf};
use crate::geqrf::{cgeqrf, dgeqrf, sgeqrf, zgeqrf};
use crate::helpers::blocks::{block, put_block, vector};
use crate::ilaenv2stage::ilaenv2stage;
use crate::larft::{clarft, dlarft, slarft, zlarft};
use crate::options::{Direct, Side, Storev, Trans, Uplo};

type Fa<T> = FortranArray<T>;

struct Kit<T: Number, R: RealScalar> {
    name: &'static str,
    gelqf: fn(i32, i32, &mut Fa<T>, i32, &mut Fa<T>, &mut Fa<T>) -> Result<()>,
    geqrf: fn(i32, i32, &mut Fa<T>, i32, &mut Fa<T>, &mut Fa<T>) -> Result<()>,
    larft: fn(Direct, Storev, i32, i32, &Fa<T>, i32, &Fa<T>, &mut Fa<T>, i32) -> Result<()>,
    gemm: fn(
        Trans,
        Trans,
        i32,
        i32,
        i32,
        T,
        &Fa<T>,
        i32,
        &Fa<T>,
        i32,
        T,
        &mut Fa<T>,
        i32,
    ) -> Result<()>,
    symm: fn(Side, Uplo, i32, i32, T, &Fa<T>, i32, &Fa<T>, i32, T, &mut Fa<T>, i32) -> Result<()>,
    rank2k:
        fn(Uplo, Trans, i32, i32, T, &Fa<T>, i32, &Fa<T>, i32, R, &mut Fa<T>, i32) -> Result<()>,
}

macro_rules! sy2sb_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $r:ty, $nm:literal, $gelqf:ident, $geqrf:ident,
     $larft:ident, $gemm:ident, $symm:ident, $r2k:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo,
            n: i32,
            kd: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            ab: &mut FortranArray<$t>,
            ldab: i32,
            tau: &mut FortranArray<$t>,
            work: &mut FortranArray<$t>,
        ) -> Result<()> {
            let kit = Kit::<$t, $r> {
                name: $nm,
                gelqf: $gelqf,
                geqrf: $geqrf,
                larft: $larft,
                gemm: $gemm,
                symm: $symm,
                rank2k: $r2k,
            };
            sy2sb(uplo, n, kd, a, lda, ab, ldab, tau, work, &kit)
        }

        /// The minimal workspace length.
        #[must_use]
        pub fn $size(n: i32, kd: i32) -> i32 {
            lwmin(n, kd, $nm)
        }
    };
}

sy2sb_wrapper!(
    /// Real Single Precision implementation of `sytrd_sy2sb`
    ssytrd_sy2sb,
    ssytrd_sy2sb_work_size,
    f32,
    f32,
    "SSYTRD_SY2SB",
    sgelqf,
    sgeqrf,
    slarft,
    sgemm,
    ssymm,
    ssyr2k
);
sy2sb_wrapper!(
    /// Real Double Precision implementation of `sytrd_sy2sb`
    dsytrd_sy2sb,
    dsytrd_sy2sb_work_size,
    f64,
    f64,
    "DSYTRD_SY2SB",
    dgelqf,
    dgeqrf,
    dlarft,
    dgemm,
    dsymm,
    dsyr2k
);
sy2sb_wrapper!(
    /// Complex Single Precision implementation of `hetrd_he2hb`
    chetrd_he2hb,
    chetrd_he2hb_work_size,
    Complex<f32>,
    f32,
    "CHETRD_HE2HB",
    cgelqf,
    cgeqrf,
    clarft,
    cgemm,
    chemm,
    cher2k
);
sy2sb_wrapper!(
    /// Complex Double Precision implementation of `hetrd_he2hb`
    zhetrd_he2hb,
    zhetrd_he2hb_work_size,
    Complex<f64>,
    f64,
    "ZHETRD_HE2HB",
    zgelqf,
    zgeqrf,
    zlarft,
    zgemm,
    zhemm,
    zher2k
);

fn lwmin(n: i32, kd: i32, name: &str) -> i32 {
    if n <= kd + 1 {
        1
    } else {
        ilaenv2stage(4, name, " ", n, kd, -1, -1)
    }
}

fn sy2sb<T, R>(
    uplo: Uplo,
    n: i32,
    kd: i32,
    a: &mut Fa<T>,
    lda: i32,
    ab: &mut Fa<T>,
    ldab: i32,
    tau: &mut Fa<T>,
    work: &mut Fa<T>,
    kit: &Kit<T, R>,
) -> Result<()>
where
    T: Scalar<Real = R> + Number,
    R: RealScalar,
{
    let upper = uplo == Uplo::Upper;
    let lwork = work.get_data().len() as i32;
    let lwmin = lwmin(n, kd, kit.name);
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    } else if kd < 0 {
        return Err(LapackError::invalid_argument(3, "KD must be non-negative"));
    } else if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            5,
            "LDA must be at least max(1, N)",
        ));
    } else if ldab < 1.max(kd + 1) {
        return Err(LapackError::invalid_argument(
            7,
            "LDAB must be at least max(1, KD+1)",
        ));
    } else if lwork < lwmin {
        return Err(LapackError::invalid_argument(10, "LWORK is too small"));
    }
    let rone = R::one();
    let (zero, one) = (T::zero(), T::one());
    let half = T::from_real(R::from(0.5).expect("c"));
    let neg_half = half.scale_real(-rone);
    let neg_one = one.scale_real(-rone);
    let as_t = |x: i32| T::from_real(R::from(x).expect("fits"));
    let (lda_u, ldab_u) = (lda as usize, ldab as usize);
    let ai = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * lda_u;
    let abi = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldab_u;

    if n <= kd + 1 {
        if upper {
            for i in 1..=n {
                let lk = (kd + 1).min(i);
                for k in 0..lk {
                    ab.get_data_mut()[abi(kd + 1 - lk + 1, i) + k as usize] =
                        a.get_data()[ai(i - lk + 1, i) + k as usize];
                }
            }
        } else {
            for i in 1..=n {
                let lk = (kd + 1).min(n - i + 1);
                for k in 0..lk {
                    ab.get_data_mut()[abi(1, i) + k as usize] = a.get_data()[ai(i, i) + k as usize];
                }
            }
        }
        work.get_data_mut()[0] = as_t(1);
        return Ok(());
    }

    let ldt = kd;
    let lt = ldt * kd;
    let lw = n * kd;
    let ls1 = kd * kd;
    let ls2 = lwmin - lt - lw - ls1;
    let ku = kd as usize;
    let mut t = FortranArray::new(&vec![zero; ku * ku], &[ku, ku]);
    let copy_row = |a: &Fa<T>, ab: &mut Fa<T>, j: i32| {
        let lk = kd.min(n - j) + 1;
        for k in 0..lk {
            ab.get_data_mut()[abi(kd + 1, j) + (k as usize) * (ldab_u - 1)] =
                a.get_data()[ai(j, j) + (k as usize) * lda_u];
        }
    };
    let copy_col = |a: &Fa<T>, ab: &mut Fa<T>, j: i32| {
        let lk = kd.min(n - j) + 1;
        for k in 0..lk {
            ab.get_data_mut()[abi(1, j) + k as usize] = a.get_data()[ai(j, j) + k as usize];
        }
    };
    let mut i = 1;
    while i <= n - kd {
        let pn = n - i - kd + 1;
        let pk = pn.min(kd);
        let (pnu, pku) = (pn as usize, pk as usize);
        let mut tau_w = vector(&tau.get_data()[(i - 1) as usize..(i - 1) as usize + pku]);
        let mut wrk = vector(&vec![zero; ls2.max(1) as usize]);
        if upper {
            // A(I, I+KD) is a KD x PN block; its first PK rows hold the reflectors.
            let off = ai(i, i + kd);
            let mut blk = block(a.get_data(), off, lda_u, ku, pnu);
            (kit.gelqf)(kd, pn, &mut blk, kd, &mut tau_w, &mut wrk)?;
            put_block(a.get_data_mut(), off, lda_u, ku, pnu, &blk);
            tau.get_data_mut()[(i - 1) as usize..(i - 1) as usize + pku]
                .copy_from_slice(tau_w.get_data());
            for j in i..i + pk {
                copy_row(a, ab, j);
            }
            // DLASET('Lower', PK, PK, ZERO, ONE, A(I, I+KD), LDA)
            for c in 0..pku {
                for r in c..pku {
                    a.get_data_mut()[off + r + c * lda_u] = if r == c { one } else { zero };
                }
            }
            let v = block(a.get_data(), off, lda_u, pku, pnu);
            (kit.larft)(
                Direct::Forward,
                Storev::Rowwise,
                pn,
                pk,
                &v,
                pk,
                &tau_w,
                &mut t,
                kd,
            )?;
            let tw = block(t.get_data(), 0, ku, pku, pku);
            let mut s2 = FortranArray::new(&vec![zero; pku * pnu], &[pku, pnu]);
            (kit.gemm)(
                Trans::ConjugateTranspose,
                Trans::NoTranspose,
                pk,
                pn,
                pk,
                one,
                &tw,
                pk,
                &v,
                pk,
                zero,
                &mut s2,
                pk,
            )?;
            let a22 = block(a.get_data(), ai(i + kd, i + kd), lda_u, pnu, pnu);
            let mut w = FortranArray::new(&vec![zero; pku * pnu], &[pku, pnu]);
            (kit.symm)(
                Side::Right,
                uplo,
                pk,
                pn,
                one,
                &a22,
                pn,
                &s2,
                pk,
                zero,
                &mut w,
                pk,
            )?;
            let mut s1 = FortranArray::new(&vec![zero; pku * pku], &[pku, pku]);
            (kit.gemm)(
                Trans::NoTranspose,
                Trans::ConjugateTranspose,
                pk,
                pk,
                pn,
                one,
                &w,
                pk,
                &s2,
                pk,
                zero,
                &mut s1,
                pk,
            )?;
            (kit.gemm)(
                Trans::NoTranspose,
                Trans::NoTranspose,
                pk,
                pn,
                pk,
                neg_half,
                &s1,
                pk,
                &v,
                pk,
                one,
                &mut w,
                pk,
            )?;
            let mut c22 = a22;
            (kit.rank2k)(
                uplo,
                Trans::ConjugateTranspose,
                pn,
                pk,
                neg_one,
                &v,
                pk,
                &w,
                pk,
                rone,
                &mut c22,
                pn,
            )?;
            put_block(a.get_data_mut(), ai(i + kd, i + kd), lda_u, pnu, pnu, &c22);
        } else {
            let off = ai(i + kd, i);
            let mut blk = block(a.get_data(), off, lda_u, pnu, ku);
            (kit.geqrf)(pn, kd, &mut blk, pn, &mut tau_w, &mut wrk)?;
            put_block(a.get_data_mut(), off, lda_u, pnu, ku, &blk);
            tau.get_data_mut()[(i - 1) as usize..(i - 1) as usize + pku]
                .copy_from_slice(tau_w.get_data());
            for j in i..i + pk {
                copy_col(a, ab, j);
            }
            // DLASET('Upper', PK, PK, ZERO, ONE, A(I+KD, I), LDA)
            for c in 0..pku {
                for r in 0..=c {
                    a.get_data_mut()[off + r + c * lda_u] = if r == c { one } else { zero };
                }
            }
            let v = block(a.get_data(), off, lda_u, pnu, pku);
            (kit.larft)(
                Direct::Forward,
                Storev::Columnwise,
                pn,
                pk,
                &v,
                pn,
                &tau_w,
                &mut t,
                kd,
            )?;
            let tw = block(t.get_data(), 0, ku, pku, pku);
            let mut s2 = FortranArray::new(&vec![zero; pnu * pku], &[pnu, pku]);
            (kit.gemm)(
                Trans::NoTranspose,
                Trans::NoTranspose,
                pn,
                pk,
                pk,
                one,
                &v,
                pn,
                &tw,
                pk,
                zero,
                &mut s2,
                pn,
            )?;
            let a22 = block(a.get_data(), ai(i + kd, i + kd), lda_u, pnu, pnu);
            let mut w = FortranArray::new(&vec![zero; pnu * pku], &[pnu, pku]);
            (kit.symm)(
                Side::Left,
                uplo,
                pn,
                pk,
                one,
                &a22,
                pn,
                &s2,
                pn,
                zero,
                &mut w,
                pn,
            )?;
            let mut s1 = FortranArray::new(&vec![zero; pku * pku], &[pku, pku]);
            (kit.gemm)(
                Trans::ConjugateTranspose,
                Trans::NoTranspose,
                pk,
                pk,
                pn,
                one,
                &s2,
                pn,
                &w,
                pn,
                zero,
                &mut s1,
                pk,
            )?;
            (kit.gemm)(
                Trans::NoTranspose,
                Trans::NoTranspose,
                pn,
                pk,
                pk,
                neg_half,
                &v,
                pn,
                &s1,
                pk,
                one,
                &mut w,
                pn,
            )?;
            let mut c22 = a22;
            (kit.rank2k)(
                uplo,
                Trans::NoTranspose,
                pn,
                pk,
                neg_one,
                &v,
                pn,
                &w,
                pn,
                rone,
                &mut c22,
                pn,
            )?;
            put_block(a.get_data_mut(), ai(i + kd, i + kd), lda_u, pnu, pnu, &c22);
        }
        i += kd;
    }
    for j in n - kd + 1..=n {
        if upper {
            copy_row(a, ab, j);
        } else {
            copy_col(a, ab, j);
        }
    }
    work.get_data_mut()[0] = as_t(lwmin);
    Ok(())
}
