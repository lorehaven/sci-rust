//! Inverse iteration for one eigenvector of a Hessenberg matrix: `laein`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Uses inverse iteration to find a right or left eigenvector of the upper
//! Hessenberg matrix `H` corresponding to the eigenvalue `(wr, wi)` (`w` for
//! the complex forms), with the starting vector in `vr` (and `vi`) unless
//! `noinit` is set.
//!
//! # Arguments
//! - `rightv`: Right (`true`) or left (`false`) eigenvector.
//! - `noinit`: Start from a vector of `eps3`s instead of the supplied one.
//! - `n`, `h`, `ldh`: The Hessenberg matrix.
//! - `wr`, `wi` (`w`): The eigenvalue.
//! - `vr`, `vi` (`v`): The starting vector, overwritten by the eigenvector.
//! - `b`, `ldb`: Workspace for the shifted matrix; `ldb >= n + 1` for a
//!   complex eigenvalue of a real matrix and `b` holds `ldb * n` entries.
//! - `work` (`rwork`): `n` entries of scratch.
//! - `eps3`, `smlnum`, `bignum`: Perturbation and scaling thresholds.
//!
//! # Returns
//! `info`: `1` if the iteration did not converge to a vector of sufficient
//! norm after `n` steps, else `0`. The reference validates nothing.

#![allow(
    unused_assignments,
    clippy::assign_op_pattern,
    clippy::cast_precision_loss,
    clippy::useless_let_if_seq,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cognitive_complexity,
    clippy::suboptimal_flops,
    clippy::needless_range_loop
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::asum::{dasum, dzasum, sasum, scasum};
use crate::blas::iamax::{icamax, idamax, isamax, izamax};
use crate::blas::nrm2::{dnrm2, dznrm2, scnrm2, snrm2};
use crate::blas::scal::{csscal, dscal, sscal, zdscal};
use crate::helpers::blocks::vget;
use crate::ladiv::{cladiv, dladiv, sladiv, zladiv};
use crate::lapy2::{dlapy2, slapy2};
use crate::latrs::{clatrs, dlatrs, slatrs, zlatrs};
use crate::options::{Diag, Trans, Uplo};

macro_rules! laein_real {
    ($(#[$doc:meta])* $name:ident, $t:ty, $nrm2:ident, $asum:ident, $iamax:ident, $scal:ident,
     $lapy2:ident, $ladiv:ident, $latrs:ident) => {
        $(#[$doc])*
        #[must_use]
        pub fn $name(
            rightv: bool, noinit: bool, n: usize, h: &[$t], ldh: usize, wr: $t, wi: $t,
            vr: &mut [$t], vi: &mut [$t], b: &mut [$t], ldb: usize, work: &mut [$t], eps3: $t,
            smlnum: $t, bignum: $t,
        ) -> i32 {
            let (zero, one, tenth): ($t, $t, $t) = (0.0, 1.0, 0.1);
            let mut info = 0;
            let ni = n as i32;
            let rootn = (n as $t).sqrt();
            let growto = tenth / ((n as $t) * eps3);
            let nrmsml = one.max(eps3 * rootn) * smlnum;
            let bi = |i: usize, j: usize| (i - 1) + (j - 1) * ldb;
            let hi = |i: usize, j: usize| (i - 1) + (j - 1) * ldh;
            let fv = |s: &[$t]| FortranArray::new(&s[..n], &[n]);
            let scal_v = |alpha: $t, v: &mut [$t]| {
                let mut a = fv(v);
                $scal(ni, alpha, &mut a, 1);
                v[..n].copy_from_slice(&a.get_data()[..n]);
            };
            let strided = |d: &[$t], off: usize, inc: usize, cnt: usize| vget(d, off, inc, cnt);
            for j in 1..=n {
                for i in 1..j {
                    b[bi(i, j)] = h[hi(i, j)];
                }
                b[bi(j, j)] = h[hi(j, j)] - wr;
            }
            if wi == zero {
                if noinit {
                    vr[..n].fill(eps3);
                } else {
                    let vnorm = $nrm2(ni, &fv(vr), 1);
                    scal_v((eps3 * rootn) / vnorm.max(nrmsml), vr);
                }
                let trans;
                if rightv {
                    for i in 1..n {
                        let ei = h[hi(i + 1, i)];
                        if b[bi(i, i)].abs() < ei.abs() {
                            let x = b[bi(i, i)] / ei;
                            b[bi(i, i)] = ei;
                            for j in i + 1..=n {
                                let temp = b[bi(i + 1, j)];
                                b[bi(i + 1, j)] = b[bi(i, j)] - x * temp;
                                b[bi(i, j)] = temp;
                            }
                        } else {
                            if b[bi(i, i)] == zero {
                                b[bi(i, i)] = eps3;
                            }
                            let x = ei / b[bi(i, i)];
                            if x != zero {
                                for j in i + 1..=n {
                                    b[bi(i + 1, j)] -= x * b[bi(i, j)];
                                }
                            }
                        }
                    }
                    if b[bi(n, n)] == zero {
                        b[bi(n, n)] = eps3;
                    }
                    trans = Trans::NoTranspose;
                } else {
                    for j in (2..=n).rev() {
                        let ej = h[hi(j, j - 1)];
                        if b[bi(j, j)].abs() < ej.abs() {
                            let x = b[bi(j, j)] / ej;
                            b[bi(j, j)] = ej;
                            for i in 1..j {
                                let temp = b[bi(i, j - 1)];
                                b[bi(i, j - 1)] = b[bi(i, j)] - x * temp;
                                b[bi(i, j)] = temp;
                            }
                        } else {
                            if b[bi(j, j)] == zero {
                                b[bi(j, j)] = eps3;
                            }
                            let x = ej / b[bi(j, j)];
                            if x != zero {
                                for i in 1..j {
                                    b[bi(i, j - 1)] -= x * b[bi(i, j)];
                                }
                            }
                        }
                    }
                    if b[bi(1, 1)] == zero {
                        b[bi(1, 1)] = eps3;
                    }
                    trans = Trans::Transpose;
                }
                let mut normin = false;
                let mut converged = false;
                for its in 1..=n {
                    let v0norm = $asum(ni, &fv(vr), 1);
                    let ba = FortranArray::new(&b[..ldb * n], &[ldb, n]);
                    let mut x = fv(vr);
                    let mut cn = fv(work);
                    let scale = $latrs(Uplo::Upper, trans, Diag::NonUnit, normin, ni, &ba, ldb as i32, &mut x, &mut cn)
                        .unwrap_or(one);
                    vr[..n].copy_from_slice(&x.get_data()[..n]);
                    work[..n].copy_from_slice(&cn.get_data()[..n]);
                    normin = true;
                    let v1norm = $asum(ni, &fv(vr), 1);
                    if v1norm >= growto * scale * v0norm {
                        converged = true;
                        break;
                    }
                    let temp = eps3 / (rootn + one);
                    vr[0] = eps3;
                    for i in 2..=n {
                        vr[i - 1] = temp;
                    }
                    vr[n - its] -= eps3 * rootn;
                }
                if !converged {
                    info = 1;
                }
                let i = $iamax(ni, &fv(vr), 1) as usize;
                scal_v(one / vr[i - 1].abs(), vr);
            } else {
                if noinit {
                    vr[..n].fill(eps3);
                    vi[..n].fill(zero);
                } else {
                    let norm = $lapy2($nrm2(ni, &fv(vr), 1), $nrm2(ni, &fv(vi), 1));
                    let rec = (eps3 * rootn) / norm.max(nrmsml);
                    scal_v(rec, vr);
                    scal_v(rec, vi);
                }
                let (i1, i2, i3): (isize, isize, isize);
                if rightv {
                    b[bi(2, 1)] = -wi;
                    for i in 2..=n {
                        b[bi(i + 1, 1)] = zero;
                    }
                    for i in 1..n {
                        let mut absbii = $lapy2(b[bi(i, i)], b[bi(i + 1, i)]);
                        let mut ei = h[hi(i + 1, i)];
                        if absbii < ei.abs() {
                            let xr = b[bi(i, i)] / ei;
                            let xi = b[bi(i + 1, i)] / ei;
                            b[bi(i, i)] = ei;
                            b[bi(i + 1, i)] = zero;
                            for j in i + 1..=n {
                                let temp = b[bi(i + 1, j)];
                                b[bi(i + 1, j)] = b[bi(i, j)] - xr * temp;
                                b[bi(j + 1, i + 1)] = b[bi(j + 1, i)] - xi * temp;
                                b[bi(i, j)] = temp;
                                b[bi(j + 1, i)] = zero;
                            }
                            b[bi(i + 2, i)] = -wi;
                            b[bi(i + 1, i + 1)] = b[bi(i + 1, i + 1)] - xi * wi;
                            b[bi(i + 2, i + 1)] = b[bi(i + 2, i + 1)] + xr * wi;
                        } else {
                            if absbii == zero {
                                b[bi(i, i)] = eps3;
                                b[bi(i + 1, i)] = zero;
                                absbii = eps3;
                            }
                            ei = (ei / absbii) / absbii;
                            let xr = b[bi(i, i)] * ei;
                            let xi = -b[bi(i + 1, i)] * ei;
                            for j in i + 1..=n {
                                b[bi(i + 1, j)] = b[bi(i + 1, j)] - xr * b[bi(i, j)] + xi * b[bi(j + 1, i)];
                                b[bi(j + 1, i + 1)] = -xr * b[bi(j + 1, i)] - xi * b[bi(i, j)];
                            }
                            b[bi(i + 2, i + 1)] = b[bi(i + 2, i + 1)] - wi;
                        }
                        let r1 = strided(b, bi(i, i + 1), ldb, n - i);
                        let r2 = strided(b, bi(i + 2, i), 1, n - i);
                        work[i - 1] = $asum((n - i) as i32, &r1, 1) + $asum((n - i) as i32, &r2, 1);
                    }
                    if b[bi(n, n)] == zero && b[bi(n + 1, n)] == zero {
                        b[bi(n, n)] = eps3;
                    }
                    work[n - 1] = zero;
                    i1 = n as isize;
                    i2 = 1;
                    i3 = -1;
                } else {
                    b[bi(n + 1, n)] = wi;
                    for j in 1..n {
                        b[bi(n + 1, j)] = zero;
                    }
                    for j in (2..=n).rev() {
                        let mut ej = h[hi(j, j - 1)];
                        let mut absbjj = $lapy2(b[bi(j, j)], b[bi(j + 1, j)]);
                        if absbjj < ej.abs() {
                            let xr = b[bi(j, j)] / ej;
                            let xi = b[bi(j + 1, j)] / ej;
                            b[bi(j, j)] = ej;
                            b[bi(j + 1, j)] = zero;
                            for i in 1..j {
                                let temp = b[bi(i, j - 1)];
                                b[bi(i, j - 1)] = b[bi(i, j)] - xr * temp;
                                b[bi(j, i)] = b[bi(j + 1, i)] - xi * temp;
                                b[bi(i, j)] = temp;
                                b[bi(j + 1, i)] = zero;
                            }
                            b[bi(j + 1, j - 1)] = wi;
                            b[bi(j - 1, j - 1)] = b[bi(j - 1, j - 1)] + xi * wi;
                            b[bi(j, j - 1)] = b[bi(j, j - 1)] - xr * wi;
                        } else {
                            if absbjj == zero {
                                b[bi(j, j)] = eps3;
                                b[bi(j + 1, j)] = zero;
                                absbjj = eps3;
                            }
                            ej = (ej / absbjj) / absbjj;
                            let xr = b[bi(j, j)] * ej;
                            let xi = -b[bi(j + 1, j)] * ej;
                            for i in 1..j {
                                b[bi(i, j - 1)] = b[bi(i, j - 1)] - xr * b[bi(i, j)] + xi * b[bi(j + 1, i)];
                                b[bi(j, i)] = -xr * b[bi(j + 1, i)] - xi * b[bi(i, j)];
                            }
                            b[bi(j, j - 1)] = b[bi(j, j - 1)] + wi;
                        }
                        let r1 = strided(b, bi(1, j), 1, j - 1);
                        let r2 = strided(b, bi(j + 1, 1), ldb, j - 1);
                        work[j - 1] = $asum((j - 1) as i32, &r1, 1) + $asum((j - 1) as i32, &r2, 1);
                    }
                    if b[bi(1, 1)] == zero && b[bi(2, 1)] == zero {
                        b[bi(1, 1)] = eps3;
                    }
                    work[0] = zero;
                    i1 = 1;
                    i2 = n as isize;
                    i3 = 1;
                }
                let mut converged = false;
                for its in 1..=n {
                    let v0norm = $asum(ni, &fv(vr), 1) + $asum(ni, &fv(vi), 1);
                    let mut scale = one;
                    let mut vmax = one;
                    let mut vcrit = bignum;
                    let mut i = i1;
                    while (i3 > 0 && i <= i2) || (i3 < 0 && i >= i2) {
                        let iu = i as usize;
                        if work[iu - 1] > vcrit {
                            let rec = one / vmax;
                            scal_v(rec, vr);
                            scal_v(rec, vi);
                            scale *= rec;
                            vmax = one;
                            vcrit = bignum;
                        }
                        let mut xr = vr[iu - 1];
                        let mut xi = vi[iu - 1];
                        if rightv {
                            for j in iu + 1..=n {
                                xr = xr - b[bi(iu, j)] * vr[j - 1] + b[bi(j + 1, iu)] * vi[j - 1];
                                xi = xi - b[bi(iu, j)] * vi[j - 1] - b[bi(j + 1, iu)] * vr[j - 1];
                            }
                        } else {
                            for j in 1..iu {
                                xr = xr - b[bi(j, iu)] * vr[j - 1] + b[bi(iu + 1, j)] * vi[j - 1];
                                xi = xi - b[bi(j, iu)] * vi[j - 1] - b[bi(iu + 1, j)] * vr[j - 1];
                            }
                        }
                        let w = b[bi(iu, iu)].abs() + b[bi(iu + 1, iu)].abs();
                        if w > smlnum {
                            if w < one {
                                let w1 = xr.abs() + xi.abs();
                                if w1 > w * bignum {
                                    let rec = one / w1;
                                    scal_v(rec, vr);
                                    scal_v(rec, vi);
                                    xr = vr[iu - 1];
                                    xi = vi[iu - 1];
                                    scale *= rec;
                                    vmax *= rec;
                                }
                            }
                            let (p, q) = $ladiv(xr, xi, b[bi(iu, iu)], b[bi(iu + 1, iu)]);
                            vr[iu - 1] = p;
                            vi[iu - 1] = q;
                            vmax = (vr[iu - 1].abs() + vi[iu - 1].abs()).max(vmax);
                            vcrit = bignum / vmax;
                        } else {
                            vr[..n].fill(zero);
                            vi[..n].fill(zero);
                            vr[iu - 1] = one;
                            vi[iu - 1] = one;
                            scale = zero;
                            vmax = one;
                            vcrit = bignum;
                        }
                        i += i3;
                    }
                    let v1norm = $asum(ni, &fv(vr), 1) + $asum(ni, &fv(vi), 1);
                    if v1norm >= growto * scale * v0norm {
                        converged = true;
                        break;
                    }
                    let y = eps3 / (rootn + one);
                    vr[0] = eps3;
                    vi[0] = zero;
                    for i in 2..=n {
                        vr[i - 1] = y;
                        vi[i - 1] = zero;
                    }
                    vr[n - its] -= eps3 * rootn;
                }
                if !converged {
                    info = 1;
                }
                let mut vnorm = zero;
                for i in 0..n {
                    vnorm = vnorm.max(vr[i].abs() + vi[i].abs());
                }
                scal_v(one / vnorm, vr);
                scal_v(one / vnorm, vi);
            }
            info
        }
    };
}

laein_real!(
    /// Real Single Precision implementation of `laein`
    slaein,
    f32,
    snrm2,
    sasum,
    isamax,
    sscal,
    slapy2,
    sladiv,
    slatrs
);
laein_real!(
    /// Real Double Precision implementation of `laein`
    dlaein,
    f64,
    dnrm2,
    dasum,
    idamax,
    dscal,
    dlapy2,
    dladiv,
    dlatrs
);

macro_rules! laein_complex {
    ($(#[$doc:meta])* $name:ident, $r:ty, $nrm2:ident, $asum:ident, $iamax:ident, $scal:ident,
     $ladiv:ident, $latrs:ident) => {
        $(#[$doc])*
        #[must_use]
        pub fn $name(
            rightv: bool, noinit: bool, n: usize, h: &[Complex<$r>], ldh: usize, w: Complex<$r>,
            v: &mut [Complex<$r>], b: &mut [Complex<$r>], ldb: usize, rwork: &mut [$r],
            eps3: $r, smlnum: $r,
        ) -> i32 {
            type Z = Complex<$r>;
            let (one, tenth): ($r, $r) = (1.0, 0.1);
            let zero = Z::new(0.0, 0.0);
            let cr = |x: $r| Z::new(x, 0.0);
            let cabs1 = |z: Z| z.re.abs() + z.im.abs();
            let mut info = 0;
            let ni = n as i32;
            let rootn = (n as $r).sqrt();
            let growto = tenth / ((n as $r) * eps3);
            let nrmsml = one.max(eps3 * rootn) * smlnum;
            let bi = |i: usize, j: usize| (i - 1) + (j - 1) * ldb;
            let hi = |i: usize, j: usize| (i - 1) + (j - 1) * ldh;
            let fv = |s: &[Z]| FortranArray::new(&s[..n], &[n]);
            let scal_v = |alpha: $r, v: &mut [Z]| {
                let mut a = fv(v);
                $scal(ni, alpha, &mut a, 1);
                v[..n].copy_from_slice(&a.get_data()[..n]);
            };
            for j in 1..=n {
                for i in 1..j {
                    b[bi(i, j)] = h[hi(i, j)];
                }
                b[bi(j, j)] = h[hi(j, j)] - w;
            }
            if noinit {
                v[..n].fill(cr(eps3));
            } else {
                let vnorm = $nrm2(ni, &fv(v), 1);
                scal_v((eps3 * rootn) / vnorm.max(nrmsml), v);
            }
            let trans;
            if rightv {
                for i in 1..n {
                    let ei = h[hi(i + 1, i)];
                    if cabs1(b[bi(i, i)]) < cabs1(ei) {
                        let x = $ladiv(b[bi(i, i)], ei);
                        b[bi(i, i)] = ei;
                        for j in i + 1..=n {
                            let temp = b[bi(i + 1, j)];
                            b[bi(i + 1, j)] = b[bi(i, j)] - x * temp;
                            b[bi(i, j)] = temp;
                        }
                    } else {
                        if b[bi(i, i)] == zero {
                            b[bi(i, i)] = cr(eps3);
                        }
                        let x = $ladiv(ei, b[bi(i, i)]);
                        if x != zero {
                            for j in i + 1..=n {
                                b[bi(i + 1, j)] = b[bi(i + 1, j)] - x * b[bi(i, j)];
                            }
                        }
                    }
                }
                if b[bi(n, n)] == zero {
                    b[bi(n, n)] = cr(eps3);
                }
                trans = Trans::NoTranspose;
            } else {
                for j in (2..=n).rev() {
                    let ej = h[hi(j, j - 1)];
                    if cabs1(b[bi(j, j)]) < cabs1(ej) {
                        let x = $ladiv(b[bi(j, j)], ej);
                        b[bi(j, j)] = ej;
                        for i in 1..j {
                            let temp = b[bi(i, j - 1)];
                            b[bi(i, j - 1)] = b[bi(i, j)] - x * temp;
                            b[bi(i, j)] = temp;
                        }
                    } else {
                        if b[bi(j, j)] == zero {
                            b[bi(j, j)] = cr(eps3);
                        }
                        let x = $ladiv(ej, b[bi(j, j)]);
                        if x != zero {
                            for i in 1..j {
                                b[bi(i, j - 1)] = b[bi(i, j - 1)] - x * b[bi(i, j)];
                            }
                        }
                    }
                }
                if b[bi(1, 1)] == zero {
                    b[bi(1, 1)] = cr(eps3);
                }
                trans = Trans::ConjugateTranspose;
            }
            let mut normin = false;
            let mut converged = false;
            for its in 1..=n {
                let v0norm = $asum(ni, &fv(v), 1);
                let ba = FortranArray::new(&b[..ldb * n], &[ldb, n]);
                let mut x = fv(v);
                let mut cn = FortranArray::new(&rwork[..n], &[n]);
                let scale = $latrs(Uplo::Upper, trans, Diag::NonUnit, normin, ni, &ba, ldb as i32, &mut x, &mut cn)
                    .unwrap_or(one);
                v[..n].copy_from_slice(&x.get_data()[..n]);
                rwork[..n].copy_from_slice(&cn.get_data()[..n]);
                normin = true;
                let v1norm = $asum(ni, &fv(v), 1);
                if v1norm >= growto * scale * v0norm {
                    converged = true;
                    break;
                }
                let rtemp = eps3 / (rootn + one);
                v[0] = cr(eps3);
                for i in 2..=n {
                    v[i - 1] = cr(rtemp);
                }
                v[n - its] = v[n - its] - cr(eps3 * rootn);
            }
            if !converged {
                info = 1;
            }
            let i = $iamax(ni, &fv(v), 1) as usize;
            scal_v(one / cabs1(v[i - 1]), v);
            info
        }
    };
}

laein_complex!(
    /// Complex Single Precision implementation of `laein`
    claein,
    f32,
    scnrm2,
    scasum,
    icamax,
    csscal,
    cladiv,
    clatrs
);
laein_complex!(
    /// Complex Double Precision implementation of `laein`
    zlaein,
    f64,
    dznrm2,
    dzasum,
    izamax,
    zdscal,
    zladiv,
    zlatrs
);
