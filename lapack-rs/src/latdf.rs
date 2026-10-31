//! Contribution to the Dif estimate from a generalized Sylvester solve
//! (`latdf`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `latdf` uses the LU factorization of the `n`-by-`n` matrix `Z` computed by
//! `getc2` (with complete pivoting) and computes a contribution to the
//! reciprocal Dif-estimate by solving `Z * x = b` for `x`, choosing the
//! right-hand side `b` so the solution is large.
//!
//! # Arguments
//! - `ijob`: `2` uses a `gecon`-based estimate, otherwise a local
//!   look-ahead strategy.
//! - `n`, `z`, `ldz`, `ipiv`, `jpiv`: The LU factors and pivots (`n <= 8` for
//!   real, `n <= 2` for complex).
//! - `rhs`: `[in,out]` the right-hand side, overwritten by the solution.
//! - `rdsum`, `rdscal`: `[in,out]` the running sum of squares, updated.

#![allow(
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::type_complexity,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::suboptimal_flops,
    clippy::missing_panics_doc,
    clippy::float_cmp,
    clippy::manual_swap,
    clippy::assign_op_pattern,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::if_not_else,
    clippy::manual_memcpy,
    clippy::ptr_arg,
    clippy::unnecessary_cast,
    clippy::similar_names
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::asum::{dasum, dzasum, sasum, scasum};
use crate::gecon::{cgecon, dgecon, sgecon, zgecon};
use crate::gesc2::{cgesc2, dgesc2, sgesc2, zgesc2};
use crate::helpers::complex_math::csqrt;
use crate::helpers::lu::laswp;
use crate::lassq::{classq, dlassq, slassq, zlassq};
use crate::options::Norm;

/// Largest `n` the reference's fixed-size scratch arrays support.
const MAXDIM_REAL: usize = 8;
const MAXDIM_CPLX: usize = 2;

macro_rules! latdf_real {
    ($(#[$doc:meta])* $name:ident, $t:ty, $gecon:ident, $gesc2:ident, $lassq:ident, $asum:ident) => {
        $(#[$doc])*
        pub fn $name(
            ijob: i32, n: i32, z: &FortranArray<$t>, ldz: i32, rhs: &mut FortranArray<$t>, rdsum: &mut $t,
            rdscal: &mut $t, ipiv: &FortranArray<i32>, jpiv: &FortranArray<i32>,
        ) {
            let (zero, one) = (0.0 as $t, 1.0 as $t);
            let (nu, ldzu) = (n as usize, ldz as usize);
            debug_assert!(nu <= MAXDIM_REAL);
            let zd = z.get_data();
            let zz = |i: usize, j: usize| zd[(i - 1) + (j - 1) * ldzu];
            if ijob != 2 {
                laswp(1, rhs.get_data_mut(), 0, ldzu, 1, nu - 1, ipiv.get_data(), true);
                let mut pmone = -one;
                for j in 1..nu {
                    let r = rhs.get_data_mut();
                    let bp = r[j - 1] + one;
                    let bm = r[j - 1] - one;
                    let mut splus = one;
                    let mut dzz = zero;
                    let mut dzr = zero;
                    for k in 0..nu - j {
                        dzz = dzz + zz(j + 1 + k, j) * zz(j + 1 + k, j);
                        dzr = dzr + zz(j + 1 + k, j) * r[j + k];
                    }
                    splus = splus + dzz;
                    let sminu = dzr;
                    splus = splus * r[j - 1];
                    if splus > sminu {
                        r[j - 1] = bp;
                    } else if sminu > splus {
                        r[j - 1] = bm;
                    } else {
                        r[j - 1] = r[j - 1] + pmone;
                        pmone = one;
                    }
                    let temp = -r[j - 1];
                    if temp != zero {
                        for k in 0..nu - j {
                            r[j + k] = r[j + k] + temp * zz(j + 1 + k, j);
                        }
                    }
                }
                let r = rhs.get_data_mut();
                let mut xp = [zero; MAXDIM_REAL];
                xp[..nu - 1].copy_from_slice(&r[..nu - 1]);
                xp[nu - 1] = r[nu - 1] + one;
                r[nu - 1] = r[nu - 1] - one;
                let (mut splus, mut sminu) = (zero, zero);
                for i in (1..=nu).rev() {
                    let temp = one / zz(i, i);
                    xp[i - 1] = xp[i - 1] * temp;
                    r[i - 1] = r[i - 1] * temp;
                    for k in i + 1..=nu {
                        xp[i - 1] = xp[i - 1] - xp[k - 1] * (zz(i, k) * temp);
                        r[i - 1] = r[i - 1] - r[k - 1] * (zz(i, k) * temp);
                    }
                    splus = splus + xp[i - 1].abs();
                    sminu = sminu + r[i - 1].abs();
                }
                if splus > sminu {
                    r[..nu].copy_from_slice(&xp[..nu]);
                }
                laswp(1, r, 0, ldzu, 1, nu - 1, jpiv.get_data(), false);
                $lassq(n, rhs, 1, rdscal, rdsum);
            } else {
                let mut work = FortranArray::new(&[zero; 4 * MAXDIM_REAL], &[4 * MAXDIM_REAL]);
                let mut iwork = FortranArray::new(&[0i32; MAXDIM_REAL], &[MAXDIM_REAL]);
                let _ = $gecon(Norm::Inf, n, z, ldz, one, &mut work, &mut iwork);
                let mut xm = [zero; MAXDIM_REAL];
                xm[..nu].copy_from_slice(&work.get_data()[nu..2 * nu]);
                laswp(1, &mut xm, 0, ldzu, 1, nu - 1, ipiv.get_data(), false);
                let mut dxx = zero;
                for k in 0..nu {
                    dxx = dxx + xm[k] * xm[k];
                }
                let temp = one / dxx.sqrt();
                for k in 0..nu {
                    xm[k] = temp * xm[k];
                }
                let mut xp = xm;
                for k in 0..nu {
                    xp[k] = xp[k] + one * rhs.get_data()[k];
                }
                for k in 0..nu {
                    let r = rhs.get_data_mut();
                    r[k] = r[k] + (-one) * xm[k];
                }
                let _ = $gesc2(n, z, ldz, rhs, ipiv, jpiv);
                let mut xpa = FortranArray::new(&xp[..nu.max(1)], &[nu.max(1)]);
                let _ = $gesc2(n, z, ldz, &mut xpa, ipiv, jpiv);
                if $asum(n, &xpa, 1) > $asum(n, rhs, 1) {
                    rhs.get_data_mut()[..nu].copy_from_slice(&xpa.get_data()[..nu]);
                }
                $lassq(n, rhs, 1, rdscal, rdsum);
            }
        }
    };
}

latdf_real!(
    /// Real Single Precision implementation of latdf
    slatdf,
    f32,
    sgecon,
    sgesc2,
    slassq,
    sasum
);
latdf_real!(
    /// Real Double Precision implementation of latdf
    dlatdf,
    f64,
    dgecon,
    dgesc2,
    dlassq,
    dasum
);

macro_rules! latdf_cplx {
    ($(#[$doc:meta])* $name:ident, $r:ty, $gecon:ident, $gesc2:ident, $lassq:ident, $asum:ident) => {
        $(#[$doc])*
        pub fn $name(
            ijob: i32, n: i32, z: &FortranArray<Complex<$r>>, ldz: i32, rhs: &mut FortranArray<Complex<$r>>,
            rdsum: &mut $r, rdscal: &mut $r, ipiv: &FortranArray<i32>, jpiv: &FortranArray<i32>,
        ) {
            type C = Complex<$r>;
            let (zero, one) = (0.0 as $r, 1.0 as $r);
            let (czero, cone) = (C::new(zero, zero), C::new(one, zero));
            let (nu, ldzu) = (n as usize, ldz as usize);
            debug_assert!(nu <= MAXDIM_CPLX);
            let zd = z.get_data();
            let zz = |i: usize, j: usize| zd[(i - 1) + (j - 1) * ldzu];
            // ZDOTC(n, x, 1, y, 1) = sum conj(x) * y
            let dotc = |x: &dyn Fn(usize) -> C, y: &dyn Fn(usize) -> C, len: usize| {
                let mut t = czero;
                for k in 0..len {
                    t = t + x(k).conj() * y(k);
                }
                t
            };
            if ijob != 2 {
                laswp(1, rhs.get_data_mut(), 0, ldzu, 1, nu - 1, ipiv.get_data(), true);
                let mut pmone = -cone;
                for j in 1..nu {
                    let r = rhs.get_data_mut();
                    let bp = r[j - 1] + cone;
                    let bm = r[j - 1] - cone;
                    let mut splus = one;
                    let zjj = |k: usize| zz(j + 1 + k, j);
                    splus = splus + dotc(&zjj, &zjj, nu - j).re;
                    let rj = r.to_vec();
                    let sminu = dotc(&zjj, &|k: usize| rj[j + k], nu - j).re;
                    splus = splus * r[j - 1].re;
                    if splus > sminu {
                        r[j - 1] = bp;
                    } else if sminu > splus {
                        r[j - 1] = bm;
                    } else {
                        r[j - 1] = r[j - 1] + pmone;
                        pmone = cone;
                    }
                    let temp = -r[j - 1];
                    // ZAXPY returns early when CABS1(alpha) == 0
                    if temp.re.abs() + temp.im.abs() != zero {
                        for k in 0..nu - j {
                            r[j + k] = r[j + k] + temp * zz(j + 1 + k, j);
                        }
                    }
                }
                let r = rhs.get_data_mut();
                let mut work = [czero; 4 * MAXDIM_CPLX];
                work[..nu - 1].copy_from_slice(&r[..nu - 1]);
                work[nu - 1] = r[nu - 1] + cone;
                r[nu - 1] = r[nu - 1] - cone;
                let (mut splus, mut sminu) = (zero, zero);
                for i in (1..=nu).rev() {
                    let temp = cone.fortran_div(zz(i, i));
                    work[i - 1] = work[i - 1] * temp;
                    r[i - 1] = r[i - 1] * temp;
                    for k in i + 1..=nu {
                        work[i - 1] = work[i - 1] - work[k - 1] * (zz(i, k) * temp);
                        r[i - 1] = r[i - 1] - r[k - 1] * (zz(i, k) * temp);
                    }
                    splus = splus + work[i - 1].modulus();
                    sminu = sminu + r[i - 1].modulus();
                }
                if splus > sminu {
                    r[..nu].copy_from_slice(&work[..nu]);
                }
                laswp(1, r, 0, ldzu, 1, nu - 1, jpiv.get_data(), false);
                $lassq(n, rhs, 1, rdscal, rdsum);
                return;
            }
            let mut work = FortranArray::new(&[czero; 4 * MAXDIM_CPLX], &[4 * MAXDIM_CPLX]);
            // the reference declares RWORK(MAXDIM) although ZGECON needs 2*N entries
            let mut rwork = FortranArray::new(&[zero; 2 * MAXDIM_CPLX], &[2 * MAXDIM_CPLX]);
            let _ = $gecon(Norm::Inf, n, z, ldz, one, &mut work, &mut rwork);
            let mut xm = [czero; MAXDIM_CPLX];
            xm[..nu].copy_from_slice(&work.get_data()[nu..2 * nu]);
            laswp(1, &mut xm, 0, ldzu, 1, nu - 1, ipiv.get_data(), false);
            let xmc = xm;
            let dd = dotc(&|k: usize| xmc[k], &|k: usize| xmc[k], nu);
            let temp = cone.fortran_div(csqrt(dd));
            for k in 0..nu {
                xm[k] = temp * xm[k];
            }
            let mut xp = xm;
            for k in 0..nu {
                xp[k] = xp[k] + cone * rhs.get_data()[k];
            }
            for k in 0..nu {
                let r = rhs.get_data_mut();
                r[k] = r[k] + (-cone) * xm[k];
            }
            let _ = $gesc2(n, z, ldz, rhs, ipiv, jpiv);
            let mut xpa = FortranArray::new(&xp[..nu.max(1)], &[nu.max(1)]);
            let _ = $gesc2(n, z, ldz, &mut xpa, ipiv, jpiv);
            if $asum(n, &xpa, 1) > $asum(n, rhs, 1) {
                rhs.get_data_mut()[..nu].copy_from_slice(&xpa.get_data()[..nu]);
            }
            $lassq(n, rhs, 1, rdscal, rdsum);
        }
    };
}

latdf_cplx!(
    /// Complex Single Precision implementation of latdf
    clatdf,
    f32,
    cgecon,
    cgesc2,
    classq,
    scasum
);
latdf_cplx!(
    /// Complex Double Precision implementation of latdf
    zlatdf,
    f64,
    zgecon,
    zgesc2,
    zlassq,
    dzasum
);
