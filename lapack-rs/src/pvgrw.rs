//! Reciprocal pivot growth factors (`la_gerpvgrw`, `la_gbrpvgrw`,
//! `la_porpvgrw`, `la_syrpvgrw`, `la_herpvgrw`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Each routine returns `min_j (max_i |A(i,j)| / max_i |U(i,j)|)` over the
//! columns that were factored, where `U` is the upper triangular factor held
//! in `af`; complex variants use `|Re| + |Im|`.
//!
//! # Errors
//! The reference routines validate nothing; neither do these.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::float_cmp
)]

use crate::helpers::GfMaxMin;
use fortran_array::prelude::*;
use num_core::Float;
use num_core::complex::Complex;

use crate::options::Uplo;

fn gerpvgrw_kernel<T: Scalar + Number>(
    n: usize,
    ncols: usize,
    a: &[T],
    lda: usize,
    af: &[T],
    ldaf: usize,
) -> T::Real {
    let (zr, one) = (
        <T::Real as num_core::Zero>::zero(),
        <T::Real as num_core::One>::one(),
    );
    let mut rpvgrw = one;
    for j in 0..ncols {
        let amax = a[j * lda..j * lda + n]
            .iter()
            .fold(zr, |m, v| m.gmax(v.abs1()));
        let umax = af[j * ldaf..=j * ldaf + j]
            .iter()
            .fold(zr, |m, v| m.max(v.abs1()));
        if umax != zr {
            rpvgrw = (amax / umax).min(rpvgrw);
        }
    }
    rpvgrw
}

fn gbrpvgrw_kernel<T: Scalar + Number>(
    n: usize,
    kl: usize,
    ku: usize,
    ncols: usize,
    ab: &[T],
    ldab: usize,
    afb: &[T],
    ldafb: usize,
) -> T::Real {
    let (zr, one) = (
        <T::Real as num_core::Zero>::zero(),
        <T::Real as num_core::One>::one(),
    );
    let mut rpvgrw = one;
    let kd = ku + 1;
    for j in 1..=ncols {
        let lo = if j > ku { j - ku } else { 1 };
        let (a0, u0) = (
            kd + lo - j - 1 + (j - 1) * ldab,
            kd + lo - j - 1 + (j - 1) * ldafb,
        );
        let amax = ab[a0..a0 + ((j + kl).min(n) + 1 - lo)]
            .iter()
            .fold(zr, |m, v| m.gmax(v.abs1()));
        let umax = afb[u0..u0 + (j + 1 - lo)]
            .iter()
            .fold(zr, |m, v| m.max(v.abs1()));
        if umax != zr {
            rpvgrw = (amax / umax).min(rpvgrw);
        }
    }
    rpvgrw
}

fn porpvgrw_kernel<T: Scalar + Number>(
    uplo: Uplo,
    ncols: usize,
    a: &[T],
    lda: usize,
    af: &[T],
    ldaf: usize,
    work: &mut [T::Real],
) -> T::Real {
    let (zr, one) = (
        <T::Real as num_core::Zero>::zero(),
        <T::Real as num_core::One>::one(),
    );
    let upper = uplo == Uplo::Upper;
    let mut rpvgrw = one;
    for w in work.iter_mut().take(2 * ncols) {
        *w = zr;
    }
    for j in 0..ncols {
        let (lo, hi) = if upper { (0, j) } else { (j, ncols - 1) };
        let col = &a[lo + j * lda..=hi + j * lda];
        work[ncols + j] = col.iter().fold(work[ncols + j], |m, v| m.max(v.abs1()));
    }
    for j in 0..ncols {
        let (lo, hi) = if upper { (0, j) } else { (j, ncols - 1) };
        let col = &af[lo + j * ldaf..=hi + j * ldaf];
        work[j] = col.iter().fold(work[j], |m, v| m.max(v.abs1()));
    }
    for i in 0..ncols {
        let umax = work[i];
        let amax = work[ncols + i];
        if umax != zr {
            rpvgrw = (amax / umax).min(rpvgrw);
        }
    }
    rpvgrw
}

fn syrpvgrw_kernel<T: Scalar + Number>(
    uplo: Uplo,
    n: usize,
    info: usize,
    a: &[T],
    lda: usize,
    af: &[T],
    ldaf: usize,
    ipiv: &[i32],
    work: &mut [T::Real],
) -> T::Real {
    let (zr, one) = (
        <T::Real as num_core::Zero>::zero(),
        <T::Real as num_core::One>::one(),
    );
    let upper = uplo == Uplo::Upper;
    let ncols = if info == 0 {
        if upper { 1 } else { n }
    } else {
        info
    };
    let mut rpvgrw = one;
    for w in work.iter_mut().take(2 * n) {
        *w = zr;
    }
    // 1-based helpers
    let wi = |i: usize| i - 1;
    let af1 = |i: usize, j: usize| af[(i - 1) + (j - 1) * ldaf].abs1();
    // `max` of `start` and `|af(i, j)|` for `i` in `lo..=hi`, in order
    let colmax = |start: T::Real, lo: usize, hi: usize, j: usize| {
        let c = (j - 1) * ldaf;
        af[c + lo - 1..c + hi]
            .iter()
            .fold(start, |m, v| m.max(v.abs1()))
    };
    let w = &mut work[n..2 * n];
    if upper {
        for j in 1..=n {
            let col = &a[(j - 1) * lda..(j - 1) * lda + j];
            for (i, v) in col.iter().enumerate() {
                let x = v.abs1();
                w[i] = w[i].max(x);
                w[j - 1] = w[j - 1].max(x);
            }
        }
    } else {
        for j in 1..=n {
            let col = &a[(j - 1) * lda + j - 1..(j - 1) * lda + n];
            for (k, v) in col.iter().enumerate() {
                let x = v.abs1();
                w[j - 1 + k] = w[j - 1 + k].max(x);
                w[j - 1] = w[j - 1].max(x);
            }
        }
    }
    let swap = |work: &mut [T::Real], x: usize, y: usize| work.swap(wi(x), wi(y));
    if upper {
        let mut k = n;
        while k < ncols && k > 0 {
            if ipiv[k - 1] > 0 {
                let kp = ipiv[k - 1] as usize;
                if kp != k {
                    swap(work, n + k, n + kp);
                }
                work[wi(k)] = colmax(work[wi(k)], 1, k, k);
                k -= 1;
            } else {
                let kp = (-ipiv[k - 1]) as usize;
                swap(work, n + k - 1, n + kp);
                work[wi(k)] = colmax(work[wi(k)], 1, k - 1, k);
                work[wi(k - 1)] = colmax(work[wi(k - 1)], 1, k - 1, k - 1);
                work[wi(k)] = work[wi(k)].max(af1(k, k));
                k -= 2;
            }
        }
        let mut k = ncols;
        while k <= n {
            if ipiv[k - 1] > 0 {
                let kp = ipiv[k - 1] as usize;
                if kp != k {
                    swap(work, n + k, n + kp);
                }
                k += 1;
            } else {
                let kp = (-ipiv[k - 1]) as usize;
                swap(work, n + k, n + kp);
                k += 2;
            }
        }
    } else {
        let mut k = 1;
        while k <= ncols {
            if ipiv[k - 1] > 0 {
                let kp = ipiv[k - 1] as usize;
                if kp != k {
                    swap(work, n + k, n + kp);
                }
                work[wi(k)] = colmax(work[wi(k)], k, n, k);
                k += 1;
            } else {
                let kp = (-ipiv[k - 1]) as usize;
                swap(work, n + k + 1, n + kp);
                work[wi(k)] = colmax(work[wi(k)], k + 1, n, k);
                work[wi(k + 1)] = colmax(work[wi(k + 1)], k + 1, n, k + 1);
                work[wi(k)] = work[wi(k)].max(af1(k, k));
                k += 2;
            }
        }
        let mut k = ncols;
        while k >= 1 {
            if ipiv[k - 1] > 0 {
                let kp = ipiv[k - 1] as usize;
                if kp != k {
                    swap(work, n + k, n + kp);
                }
                k -= 1;
            } else {
                let kp = (-ipiv[k - 1]) as usize;
                swap(work, n + k, n + kp);
                k = k.saturating_sub(2);
            }
        }
    }
    if upper {
        for i in ncols..=n {
            let umax = work[wi(i)];
            let amax = work[wi(n + i)];
            if umax != zr {
                rpvgrw = (amax / umax).min(rpvgrw);
            }
        }
    } else {
        for i in 1..=ncols {
            let umax = work[wi(i)];
            let amax = work[wi(n + i)];
            if umax != zr {
                rpvgrw = (amax / umax).min(rpvgrw);
            }
        }
    }
    rpvgrw
}

macro_rules! pvgrw_family {
    ($t:ty, $r:ty, $ger:ident, $gb:ident, $por:ident, $syr:ident) => {
        /// Reciprocal pivot growth for an LU factorization.
        #[must_use]
        pub fn $ger(
            n: i32,
            ncols: i32,
            a: &FortranArray<$t>,
            lda: i32,
            af: &FortranArray<$t>,
            ldaf: i32,
        ) -> $r {
            gerpvgrw_kernel::<$t>(
                n.max(0) as usize,
                ncols.max(0) as usize,
                a.get_data(),
                lda.max(1) as usize,
                af.get_data(),
                ldaf.max(1) as usize,
            )
        }

        /// Reciprocal pivot growth for a band LU factorization.
        #[must_use]
        pub fn $gb(
            n: i32,
            kl: i32,
            ku: i32,
            ncols: i32,
            ab: &FortranArray<$t>,
            ldab: i32,
            afb: &FortranArray<$t>,
            ldafb: i32,
        ) -> $r {
            gbrpvgrw_kernel::<$t>(
                n.max(0) as usize,
                kl.max(0) as usize,
                ku.max(0) as usize,
                ncols.max(0) as usize,
                ab.get_data(),
                ldab.max(1) as usize,
                afb.get_data(),
                ldafb.max(1) as usize,
            )
        }

        /// Reciprocal pivot growth for a Cholesky factorization.
        #[must_use]
        pub fn $por(
            uplo: Uplo,
            ncols: i32,
            a: &FortranArray<$t>,
            lda: i32,
            af: &FortranArray<$t>,
            ldaf: i32,
            work: &mut FortranArray<$r>,
        ) -> $r {
            porpvgrw_kernel::<$t>(
                uplo,
                ncols.max(0) as usize,
                a.get_data(),
                lda.max(1) as usize,
                af.get_data(),
                ldaf.max(1) as usize,
                work.get_data_mut(),
            )
        }

        /// Reciprocal pivot growth for a symmetric (Hermitian) indefinite factorization.
        #[must_use]
        pub fn $syr(
            uplo: Uplo,
            n: i32,
            info: i32,
            a: &FortranArray<$t>,
            lda: i32,
            af: &FortranArray<$t>,
            ldaf: i32,
            ipiv: &FortranArray<i32>,
            work: &mut FortranArray<$r>,
        ) -> $r {
            syrpvgrw_kernel::<$t>(
                uplo,
                n.max(0) as usize,
                info.max(0) as usize,
                a.get_data(),
                lda.max(1) as usize,
                af.get_data(),
                ldaf.max(1) as usize,
                ipiv.get_data(),
                work.get_data_mut(),
            )
        }
    };
}
pvgrw_family!(
    f32,
    f32,
    sla_gerpvgrw,
    sla_gbrpvgrw,
    sla_porpvgrw,
    sla_syrpvgrw
);
pvgrw_family!(
    f64,
    f64,
    dla_gerpvgrw,
    dla_gbrpvgrw,
    dla_porpvgrw,
    dla_syrpvgrw
);
pvgrw_family!(
    Complex<f32>,
    f32,
    cla_gerpvgrw,
    cla_gbrpvgrw,
    cla_porpvgrw,
    cla_syrpvgrw
);
pvgrw_family!(
    Complex<f64>,
    f64,
    zla_gerpvgrw,
    zla_gbrpvgrw,
    zla_porpvgrw,
    zla_syrpvgrw
);

/// Reciprocal pivot growth for a Hermitian indefinite factorization.
#[must_use]
pub fn cla_herpvgrw(
    uplo: Uplo,
    n: i32,
    info: i32,
    a: &FortranArray<Complex<f32>>,
    lda: i32,
    af: &FortranArray<Complex<f32>>,
    ldaf: i32,
    ipiv: &FortranArray<i32>,
    work: &mut FortranArray<f32>,
) -> f32 {
    cla_syrpvgrw(uplo, n, info, a, lda, af, ldaf, ipiv, work)
}

/// Reciprocal pivot growth for a Hermitian indefinite factorization.
#[must_use]
pub fn zla_herpvgrw(
    uplo: Uplo,
    n: i32,
    info: i32,
    a: &FortranArray<Complex<f64>>,
    lda: i32,
    af: &FortranArray<Complex<f64>>,
    ldaf: i32,
    ipiv: &FortranArray<i32>,
    work: &mut FortranArray<f64>,
) -> f64 {
    zla_syrpvgrw(uplo, n, info, a, lda, af, ldaf, ipiv, work)
}
