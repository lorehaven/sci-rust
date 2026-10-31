//! Finds a single root of the secular equation.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `laed4` computes the `i`-th updated eigenvalue of a symmetric rank-one
//! modification to a diagonal matrix whose elements are given in the sorted
//! array `d`, assuming `d(i) < d(j)` for `i < j`. The eigenvalues are found
//! by solving the secular equation with a rational interpolation
//! ([`crate::laed5`] for `n = 2`, [`crate::laed6`] for the three-pole
//! step). The forms are `slaed4` and `dlaed4`.
//!
//! # Arguments
//! - `n`: The length of all arrays.
//! - `i`: The index of the eigenvalue to compute, `1 <= i <= n`.
//! - `d`: The original eigenvalues (distinct, ascending).
//! - `z`: The components of the updating vector.
//! - `delta`: `[out]` `d(j) - lambda(i)` (to high relative accuracy).
//! - `rho`: The scalar in the symmetric updating formula.
//! - `dlam`: `[out]` the computed `lambda(i)`.
//!
//! # Returns
//! `0` on success; `1` if the iteration failed to converge in 30 steps.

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

use crate::laed5::{dlaed5, slaed5};
use crate::laed6::{dlaed6, slaed6};
use crate::lamch::{MachineParam, dlamch, slamch};

macro_rules! laed4_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $lamch:ident, $laed5:ident, $laed6:ident) => {
        $(#[$doc])*
        #[must_use]
        pub fn $name(
            n: i32,
            i: i32,
            d: &FortranArray<$t>,
            z: &FortranArray<$t>,
            delta: &mut FortranArray<$t>,
            rho: $t,
            dlam: &mut $t,
        ) -> i32 {
            let (lam, info) = laed4(
                n, i, d.get_data(), z.get_data(), delta.get_data_mut(), rho,
                $lamch(MachineParam::Eps), $laed5, $laed6,
            );
            *dlam = lam;
            info
        }
    };
}

laed4_wrapper!(
    /// Real Single Precision implementation of laed4
    slaed4,
    f32,
    slamch,
    slaed5,
    slaed6
);
laed4_wrapper!(
    /// Real Double Precision implementation of laed4
    dlaed4,
    f64,
    dlamch,
    dlaed5,
    dlaed6
);

fn sign<R: RealScalar>(mag: R, s: R) -> R {
    if s.is_sign_negative() {
        -mag.abs()
    } else {
        mag.abs()
    }
}

/// The kernel; returns `(dlam, info)`.
pub(crate) fn laed4<R: RealScalar>(
    n: i32,
    i: i32,
    d: &[R],
    z: &[R],
    delta: &mut [R],
    rho: R,
    eps: R,
    laed5: fn(i32, &[R; 2], &[R; 2], &mut [R; 2], R) -> R,
    laed6: fn(i32, bool, R, &[R; 3], &[R; 3], R) -> (R, i32),
) -> (R, i32) {
    const MAXIT: i32 = 30;
    let zero = R::zero();
    let one = R::one();
    let two = one + one;
    let three = two + one;
    let four = two + two;
    let eight = four + four;
    let ten = eight + two;
    let nu = n as usize;
    let iu = i as usize;
    let dv = |j: usize| d[j - 1];
    let zv = |j: usize| z[j - 1];

    if n == 1 {
        let dlam = d[0] + rho * z[0] * z[0];
        delta[0] = one;
        return (dlam, 0);
    }
    if n == 2 {
        let mut del = [delta[0], delta[1]];
        let dlam = laed5(i, &[d[0], d[1]], &[z[0], z[1]], &mut del, rho);
        delta[0] = del[0];
        delta[1] = del[1];
        return (dlam, 0);
    }

    // Presumably, I=N when the matrix is of order N.
    let rhoinv = one / rho;

    if iu == nu {
        // The case I = N
        let ii = nu - 1;
        let mut niter = 1;
        // Initial guess
        let midpt = rho / two;
        // If ||Z||_2 is not one, then TEMP should be set to RHO * ||Z||_2^2 / TWO
        for j in 1..=nu {
            delta[j - 1] = (dv(j) - dv(iu)) - midpt;
        }
        let mut psi = zero;
        for j in 1..=(nu - 2) {
            psi = psi + zv(j) * zv(j) / delta[j - 1];
        }
        let mut c = rhoinv + psi;
        let mut w = c + zv(ii) * zv(ii) / delta[ii - 1] + zv(nu) * zv(nu) / delta[nu - 1];
        let (mut tau, mut dltlb, mut dltub);
        if w <= zero {
            let temp =
                zv(nu - 1) * zv(nu - 1) / (dv(nu) - dv(nu - 1) + rho) + zv(nu) * zv(nu) / rho;
            if c <= temp {
                tau = rho;
            } else {
                let del = dv(nu) - dv(nu - 1);
                let a = -(c * del) + zv(nu - 1) * zv(nu - 1) + zv(nu) * zv(nu);
                let b = zv(nu) * zv(nu) * del;
                tau = if a < zero {
                    two * b / ((a * a + four * b * c).sqrt() - a)
                } else {
                    (a + (a * a + four * b * c).sqrt()) / (two * c)
                };
            }
            // It can be proved that DW <= RHO * ||Z||^2 / ....
            dltlb = midpt;
            dltub = rho;
        } else {
            let del = dv(nu) - dv(nu - 1);
            let a = -(c * del) + zv(nu - 1) * zv(nu - 1) + zv(nu) * zv(nu);
            let b = zv(nu) * zv(nu) * del;
            tau = if a < zero {
                two * b / ((a * a + four * b * c).sqrt() - a)
            } else {
                (a + (a * a + four * b * c).sqrt()) / (two * c)
            };
            dltlb = zero;
            dltub = midpt;
        }
        for j in 1..=nu {
            delta[j - 1] = (dv(j) - dv(iu)) - tau;
        }
        // Evaluate PSI and the derivative DPSI
        let mut dpsi = zero;
        psi = zero;
        let mut erretm = zero;
        for j in 1..=ii {
            let temp = zv(j) / delta[j - 1];
            psi = psi + zv(j) * temp;
            dpsi = dpsi + temp * temp;
            erretm = erretm + psi;
        }
        erretm = erretm.abs();
        // Evaluate PHI and the derivative DPHI
        let mut temp = zv(nu) / delta[nu - 1];
        let mut phi = zv(nu) * temp;
        let mut dphi = temp * temp;
        erretm = eight * (-phi - psi) + erretm - phi + rhoinv + tau.abs() * (dpsi + dphi);
        w = rhoinv + phi + psi;
        // Test for convergence
        if w.abs() <= eps * erretm {
            return (dv(iu) + tau, 0);
        }
        // Calculate the new step
        if w <= zero {
            dltlb = dltlb.max(tau);
        } else {
            dltub = dltub.min(tau);
        }
        niter += 1;
        c = w - delta[nu - 2] * dpsi - delta[nu - 1] * dphi;
        let a = (delta[nu - 2] + delta[nu - 1]) * w - delta[nu - 2] * delta[nu - 1] * (dpsi + dphi);
        let b = delta[nu - 2] * delta[nu - 1] * w;
        if c < zero {
            c = c.abs();
        }
        let mut eta = if c == zero {
            -w / (dpsi + dphi)
        } else if a >= zero {
            (a + (a * a - four * b * c).abs().sqrt()) / (two * c)
        } else {
            two * b / (a - (a * a - four * b * c).abs().sqrt())
        };
        // Note, eta should be positive if w is negative, and eta should be negative otherwise.
        if w * eta > zero {
            eta = -w / (dpsi + dphi);
        }
        temp = tau + eta;
        if temp > dltub || temp < dltlb {
            let eta1 = -w / (dpsi + dphi);
            temp = tau + eta1;
            let eta2 = if w < zero {
                (dltub - tau) / two
            } else {
                (dltlb - tau) / two
            };
            if dltlb <= temp && temp <= dltub {
                eta = sign(one, eta1) * eta1.abs().sqrt() * eta2.abs().sqrt();
            } else {
                eta = eta2;
            }
        }
        for j in 1..=nu {
            delta[j - 1] = delta[j - 1] - eta;
        }
        tau = tau + eta;
        // Evaluate PSI and the derivative DPSI
        dpsi = zero;
        psi = zero;
        erretm = zero;
        for j in 1..=ii {
            temp = zv(j) / delta[j - 1];
            psi = psi + zv(j) * temp;
            dpsi = dpsi + temp * temp;
            erretm = erretm + psi;
        }
        erretm = erretm.abs();
        // Evaluate PHI and the derivative DPHI
        temp = zv(nu) / delta[nu - 1];
        phi = zv(nu) * temp;
        dphi = temp * temp;
        erretm = eight * (-phi - psi) + erretm - phi + rhoinv + tau.abs() * (dpsi + dphi);
        w = rhoinv + phi + psi;
        // Main loop to update the values of the array DELTA
        let iter = niter + 1;
        for _niter in iter..=MAXIT {
            // Test for convergence
            if w.abs() <= eps * erretm {
                return (dv(iu) + tau, 0);
            }
            if w <= zero {
                dltlb = dltlb.max(tau);
            } else {
                dltub = dltub.min(tau);
            }
            // Calculate the new step
            c = w - delta[nu - 2] * dpsi - delta[nu - 1] * dphi;
            let a =
                (delta[nu - 2] + delta[nu - 1]) * w - delta[nu - 2] * delta[nu - 1] * (dpsi + dphi);
            let b = delta[nu - 2] * delta[nu - 1] * w;
            eta = if a >= zero {
                (a + (a * a - four * b * c).abs().sqrt()) / (two * c)
            } else {
                two * b / (a - (a * a - four * b * c).abs().sqrt())
            };
            if w * eta > zero {
                eta = -w / (dpsi + dphi);
            }
            temp = tau + eta;
            if temp > dltub || temp < dltlb {
                eta = if w < zero {
                    (dltub - tau) / two
                } else {
                    (dltlb - tau) / two
                };
            }
            for j in 1..=nu {
                delta[j - 1] = delta[j - 1] - eta;
            }
            tau = tau + eta;
            // Evaluate PSI and the derivative DPSI
            dpsi = zero;
            psi = zero;
            erretm = zero;
            for j in 1..=ii {
                temp = zv(j) / delta[j - 1];
                psi = psi + zv(j) * temp;
                dpsi = dpsi + temp * temp;
                erretm = erretm + psi;
            }
            erretm = erretm.abs();
            // Evaluate PHI and the derivative DPHI
            temp = zv(nu) / delta[nu - 1];
            phi = zv(nu) * temp;
            dphi = temp * temp;
            erretm = eight * (-phi - psi) + erretm - phi + rhoinv + tau.abs() * (dpsi + dphi);
            w = rhoinv + phi + psi;
        }
        // Return with INFO = 1, NITER = MAXIT and not converged
        return (dv(iu) + tau, 1);
    }

    // The case for I < N
    let mut niter = 1;
    let ip1 = iu + 1;
    // Calculate initial guess
    let del = dv(ip1) - dv(iu);
    let midpt = del / two;
    for j in 1..=nu {
        delta[j - 1] = (dv(j) - dv(iu)) - midpt;
    }
    let mut psi = zero;
    for j in 1..iu {
        psi = psi + zv(j) * zv(j) / delta[j - 1];
    }
    let mut phi = zero;
    let mut j = nu;
    while j >= iu + 2 {
        phi = phi + zv(j) * zv(j) / delta[j - 1];
        j -= 1;
    }
    let c = rhoinv + psi + phi;
    let mut w = c + zv(iu) * zv(iu) / delta[iu - 1] + zv(ip1) * zv(ip1) / delta[ip1 - 1];
    let orgati;
    let (mut tau, mut dltlb, mut dltub);
    if w > zero {
        // d(i) < the ith eigenvalue < (d(i)+d(i+1))/2: We choose d(i) as origin.
        orgati = true;
        let a = c * del + zv(iu) * zv(iu) + zv(ip1) * zv(ip1);
        let b = zv(iu) * zv(iu) * del;
        tau = if a > zero {
            two * b / (a + (a * a - four * b * c).abs().sqrt())
        } else {
            (a - (a * a - four * b * c).abs().sqrt()) / (two * c)
        };
        dltlb = zero;
        dltub = midpt;
    } else {
        // (d(i)+d(i+1))/2 <= the ith eigenvalue < d(i+1): We choose d(i+1) as origin.
        orgati = false;
        let a = c * del - zv(iu) * zv(iu) - zv(ip1) * zv(ip1);
        let b = zv(ip1) * zv(ip1) * del;
        tau = if a < zero {
            two * b / (a - (a * a + four * b * c).abs().sqrt())
        } else {
            -(a + (a * a + four * b * c).abs().sqrt()) / (two * c)
        };
        dltlb = -midpt;
        dltub = zero;
    }
    if orgati {
        for j in 1..=nu {
            delta[j - 1] = (dv(j) - dv(iu)) - tau;
        }
    } else {
        for j in 1..=nu {
            delta[j - 1] = (dv(j) - dv(ip1)) - tau;
        }
    }
    let ii = if orgati { iu } else { iu + 1 };
    let iim1 = ii - 1;
    let iip1 = ii + 1;
    // Evaluate PSI and the derivative DPSI
    let mut dpsi = zero;
    psi = zero;
    let mut erretm = zero;
    for j in 1..=iim1 {
        let temp = zv(j) / delta[j - 1];
        psi = psi + zv(j) * temp;
        dpsi = dpsi + temp * temp;
        erretm = erretm + psi;
    }
    erretm = erretm.abs();
    // Evaluate PHI and the derivative DPHI
    let mut dphi = zero;
    phi = zero;
    let mut j = nu;
    while j >= iip1 {
        let temp = zv(j) / delta[j - 1];
        phi = phi + zv(j) * temp;
        dphi = dphi + temp * temp;
        erretm = erretm + phi;
        j -= 1;
    }
    w = rhoinv + phi + psi;
    // W is the value of the secular function with its ii-th element removed.
    let mut swtch3 = false;
    if orgati {
        if w < zero {
            swtch3 = true;
        }
    } else if w > zero {
        swtch3 = true;
    }
    if ii == 1 || ii == nu {
        swtch3 = false;
    }
    let mut temp = zv(ii) / delta[ii - 1];
    let mut dw = dpsi + dphi + temp * temp;
    temp = zv(ii) * temp;
    w = w + temp;
    erretm = eight * (phi - psi) + erretm + two * rhoinv + three * temp.abs() + tau.abs() * dw;
    // Test for convergence
    if w.abs() <= eps * erretm {
        let dlam = if orgati { dv(iu) + tau } else { dv(ip1) + tau };
        return (dlam, 0);
    }
    if w <= zero {
        dltlb = dltlb.max(tau);
    } else {
        dltub = dltub.min(tau);
    }
    // Calculate the new step
    niter += 1;
    let mut eta;
    let mut zz = [zero; 3];
    if !swtch3 {
        let c = if orgati {
            let q = zv(iu) / delta[iu - 1];
            w - delta[ip1 - 1] * dw - (dv(iu) - dv(ip1)) * (q * q)
        } else {
            let q = zv(ip1) / delta[ip1 - 1];
            w - delta[iu - 1] * dw - (dv(ip1) - dv(iu)) * (q * q)
        };
        let mut a = (delta[iu - 1] + delta[ip1 - 1]) * w - delta[iu - 1] * delta[ip1 - 1] * dw;
        let b = delta[iu - 1] * delta[ip1 - 1] * w;
        if c == zero {
            if a == zero {
                a = if orgati {
                    zv(iu) * zv(iu) + delta[ip1 - 1] * delta[ip1 - 1] * (dpsi + dphi)
                } else {
                    zv(ip1) * zv(ip1) + delta[iu - 1] * delta[iu - 1] * (dpsi + dphi)
                };
            }
            eta = b / a;
        } else if a <= zero {
            eta = (a - (a * a - four * b * c).abs().sqrt()) / (two * c);
        } else {
            eta = two * b / (a + (a * a - four * b * c).abs().sqrt());
        }
    } else {
        // Interpolation using THREE most relevant poles
        temp = rhoinv + psi + phi;
        let c;
        if orgati {
            let mut temp1 = zv(iim1) / delta[iim1 - 1];
            temp1 = temp1 * temp1;
            c = temp - delta[iip1 - 1] * (dpsi + dphi) - (dv(iim1) - dv(iip1)) * temp1;
            zz[0] = zv(iim1) * zv(iim1);
            zz[2] = delta[iip1 - 1] * delta[iip1 - 1] * ((dpsi - temp1) + dphi);
        } else {
            let mut temp1 = zv(iip1) / delta[iip1 - 1];
            temp1 = temp1 * temp1;
            c = temp - delta[iim1 - 1] * (dpsi + dphi) - (dv(iip1) - dv(iim1)) * temp1;
            zz[0] = delta[iim1 - 1] * delta[iim1 - 1] * (dpsi + (dphi - temp1));
            zz[2] = zv(iip1) * zv(iip1);
        }
        zz[1] = zv(ii) * zv(ii);
        let dd3 = [delta[iim1 - 1], delta[iim1], delta[iim1 + 1]];
        let (e, info) = laed6(niter, orgati, c, &dd3, &zz, w);
        eta = e;
        if info != 0 {
            // If INFO is not 0, i.e., DLAED6 failed, go back to 250 (finish).
            let dlam = if orgati { dv(iu) + tau } else { dv(ip1) + tau };
            return (dlam, info);
        }
    }
    // Note, eta should be positive if w is negative, and eta should be negative otherwise.
    if w * eta >= zero {
        eta = -w / dw;
    }
    temp = tau + eta;
    if temp > dltub || temp < dltlb {
        eta = if w < zero {
            (dltub - tau) / two
        } else {
            (dltlb - tau) / two
        };
    }
    let mut prew = w;
    for j in 1..=nu {
        delta[j - 1] = delta[j - 1] - eta;
    }
    // Evaluate PSI and the derivative DPSI
    dpsi = zero;
    psi = zero;
    erretm = zero;
    for j in 1..=iim1 {
        temp = zv(j) / delta[j - 1];
        psi = psi + zv(j) * temp;
        dpsi = dpsi + temp * temp;
        erretm = erretm + psi;
    }
    erretm = erretm.abs();
    // Evaluate PHI and the derivative DPHI
    dphi = zero;
    phi = zero;
    let mut j = nu;
    while j >= iip1 {
        temp = zv(j) / delta[j - 1];
        phi = phi + zv(j) * temp;
        dphi = dphi + temp * temp;
        erretm = erretm + phi;
        j -= 1;
    }
    temp = zv(ii) / delta[ii - 1];
    dw = dpsi + dphi + temp * temp;
    temp = zv(ii) * temp;
    w = rhoinv + phi + psi + temp;
    erretm =
        eight * (phi - psi) + erretm + two * rhoinv + three * temp.abs() + (tau + eta).abs() * dw;
    let mut swtch = false;
    if orgati {
        if -w > prew.abs() / ten {
            swtch = true;
        }
    } else if w > prew.abs() / ten {
        swtch = true;
    }
    tau = tau + eta;
    // Main loop to update the values of the array DELTA
    let iter = niter + 1;
    for niter in iter..=MAXIT {
        // Test for convergence
        if w.abs() <= eps * erretm {
            let dlam = if orgati { dv(iu) + tau } else { dv(ip1) + tau };
            return (dlam, 0);
        }
        if w <= zero {
            dltlb = dltlb.max(tau);
        } else {
            dltub = dltub.min(tau);
        }
        // Calculate the new step
        if !swtch3 {
            let c;
            if !swtch {
                c = if orgati {
                    let q = zv(iu) / delta[iu - 1];
                    w - delta[ip1 - 1] * dw - (dv(iu) - dv(ip1)) * (q * q)
                } else {
                    let q = zv(ip1) / delta[ip1 - 1];
                    w - delta[iu - 1] * dw - (dv(ip1) - dv(iu)) * (q * q)
                };
            } else {
                temp = zv(ii) / delta[ii - 1];
                if orgati {
                    dpsi = dpsi + temp * temp;
                } else {
                    dphi = dphi + temp * temp;
                }
                c = w - delta[iu - 1] * dpsi - delta[ip1 - 1] * dphi;
            }
            let mut a = (delta[iu - 1] + delta[ip1 - 1]) * w - delta[iu - 1] * delta[ip1 - 1] * dw;
            let b = delta[iu - 1] * delta[ip1 - 1] * w;
            if c == zero {
                if a == zero {
                    if !swtch {
                        a = if orgati {
                            zv(iu) * zv(iu) + delta[ip1 - 1] * delta[ip1 - 1] * (dpsi + dphi)
                        } else {
                            zv(ip1) * zv(ip1) + delta[iu - 1] * delta[iu - 1] * (dpsi + dphi)
                        };
                    } else {
                        a = delta[iu - 1] * delta[iu - 1] * dpsi
                            + delta[ip1 - 1] * delta[ip1 - 1] * dphi;
                    }
                }
                eta = b / a;
            } else if a <= zero {
                eta = (a - (a * a - four * b * c).abs().sqrt()) / (two * c);
            } else {
                eta = two * b / (a + (a * a - four * b * c).abs().sqrt());
            }
        } else {
            // Interpolation using THREE most relevant poles
            temp = rhoinv + psi + phi;
            let c;
            if swtch {
                c = temp - delta[iim1 - 1] * dpsi - delta[iip1 - 1] * dphi;
                zz[0] = delta[iim1 - 1] * delta[iim1 - 1] * dpsi;
                zz[2] = delta[iip1 - 1] * delta[iip1 - 1] * dphi;
            } else if orgati {
                let mut temp1 = zv(iim1) / delta[iim1 - 1];
                temp1 = temp1 * temp1;
                c = temp - delta[iip1 - 1] * (dpsi + dphi) - (dv(iim1) - dv(iip1)) * temp1;
                zz[0] = zv(iim1) * zv(iim1);
                zz[2] = delta[iip1 - 1] * delta[iip1 - 1] * ((dpsi - temp1) + dphi);
            } else {
                let mut temp1 = zv(iip1) / delta[iip1 - 1];
                temp1 = temp1 * temp1;
                c = temp - delta[iim1 - 1] * (dpsi + dphi) - (dv(iip1) - dv(iim1)) * temp1;
                zz[0] = delta[iim1 - 1] * delta[iim1 - 1] * (dpsi + (dphi - temp1));
                zz[2] = zv(iip1) * zv(iip1);
            }
            let dd3 = [delta[iim1 - 1], delta[iim1], delta[iim1 + 1]];
            let (e, info) = laed6(niter, orgati, c, &dd3, &zz, w);
            eta = e;
            if info != 0 {
                let dlam = if orgati { dv(iu) + tau } else { dv(ip1) + tau };
                return (dlam, info);
            }
        }
        // Note, eta should be positive if w is negative, and eta should be negative otherwise.
        if w * eta >= zero {
            eta = -w / dw;
        }
        temp = tau + eta;
        if temp > dltub || temp < dltlb {
            let eta1 = -w / dw;
            temp = tau + eta1;
            let eta2 = if w < zero {
                (dltub - tau) / two
            } else {
                (dltlb - tau) / two
            };
            if dltlb <= temp && temp <= dltub {
                eta = sign(one, eta1) * eta1.abs().sqrt() * eta2.abs().sqrt();
            } else {
                eta = eta2;
            }
        }
        for j in 1..=nu {
            delta[j - 1] = delta[j - 1] - eta;
        }
        tau = tau + eta;
        prew = w;
        // Evaluate PSI and the derivative DPSI
        dpsi = zero;
        psi = zero;
        erretm = zero;
        for j in 1..=iim1 {
            temp = zv(j) / delta[j - 1];
            psi = psi + zv(j) * temp;
            dpsi = dpsi + temp * temp;
            erretm = erretm + psi;
        }
        erretm = erretm.abs();
        // Evaluate PHI and the derivative DPHI
        dphi = zero;
        phi = zero;
        let mut j = nu;
        while j >= iip1 {
            temp = zv(j) / delta[j - 1];
            phi = phi + zv(j) * temp;
            dphi = dphi + temp * temp;
            erretm = erretm + phi;
            j -= 1;
        }
        temp = zv(ii) / delta[ii - 1];
        dw = dpsi + dphi + temp * temp;
        temp = zv(ii) * temp;
        w = rhoinv + phi + psi + temp;
        erretm = eight * (phi - psi) + erretm + two * rhoinv + three * temp.abs() + tau.abs() * dw;
        if w * prew > zero && w.abs() > prew.abs() / ten {
            swtch = !swtch;
        }
    }
    // Return with INFO = 1, NITER = MAXIT and not converged
    let dlam = if orgati { dv(iu) + tau } else { dv(ip1) + tau };
    (dlam, 1)
}

/// Slice-level entry points used by the divide-and-conquer drivers.
pub(crate) fn slaed4_k(
    n: i32,
    i: i32,
    d: &[f32],
    z: &[f32],
    delta: &mut [f32],
    rho: f32,
) -> (f32, i32) {
    laed4(
        n,
        i,
        d,
        z,
        delta,
        rho,
        slamch(MachineParam::Eps),
        slaed5,
        slaed6,
    )
}
pub(crate) fn dlaed4_k(
    n: i32,
    i: i32,
    d: &[f64],
    z: &[f64],
    delta: &mut [f64],
    rho: f64,
) -> (f64, i32) {
    laed4(
        n,
        i,
        d,
        z,
        delta,
        rho,
        dlamch(MachineParam::Eps),
        dlaed5,
        dlaed6,
    )
}
