//! Computes the square root of the `i`-th updated eigenvalue of a positive
//! symmetric rank-one modification to a positive diagonal matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lasd4` computes the square root of the `i`-th updated eigenvalue of a
//! positive symmetric rank-one modification to a positive diagonal matrix
//! whose entries are given as the squares of the corresponding entries in
//! the array `d`, and that `0 <= d(i) < d(j)` for `i < j`:
//!
//! ```text
//! diag(d) * diag(d) + rho * z * zᵀ,   where ||z|| = 1.
//! ```
//!
//! The method consists of approximating the rational functions in the secular
//! equation by simpler interpolating rational functions. It is the root finder
//! behind the divide-and-conquer SVD ([`crate::lasd3`], [`crate::lasd8`]).
//!
//! # Arguments
//! - `n`: The length of all arrays.
//! - `i`: The index of the eigenvalue to be computed, `1 <= i <= n`.
//! - `d`: The original eigenvalues, dimension `n`, `0 <= d(i) < d(j)` for
//!   `i < j`.
//! - `z`: The components of the updating vector, dimension `n`.
//! - `delta`: `[out]` - `delta(j) = d(j) - sigma_i`, dimension `n`.
//! - `rho`: The scalar in the symmetric updating formula.
//! - `work`: `[out]` - `work(j) = d(j) + sigma_i`, dimension `n`.
//!
//! # Returns
//! `(sigma, info)`: the computed `sigma_i` (the updated eigenvalue's square
//! root) and `info`: `0` on success, `1` if the iteration for the `i`-th root
//! did not converge within 400 steps (a numerical outcome, so it travels in
//! the return value rather than as an error).
//!
//! # Note
//! The reference's `GO TO 240` exits are the labelled block `'done`. For
//! `n == 1` and `n == 2` the answer is closed-form ([`crate::lasd5`] handles
//! the latter). This function is part of the LAPACK library.

#![allow(
    clippy::assign_op_pattern,
    clippy::suspicious_operation_groupings,
    clippy::if_not_else
)]

use fortran_array::prelude::*;

use crate::laed6::{dlaed6, slaed6};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lasd5::{dlasd5, slasd5};

type Laed6<R> = fn(i32, bool, R, &[R; 3], &[R; 3], R) -> (R, i32);
type Lasd5<R> = fn(i32, &[R; 2], &[R; 2], &mut [R; 2], R, &mut [R; 2]) -> R;

/// Real Single Precision implementation of `lasd4`
#[must_use]
pub fn slasd4(
    n: i32,
    i: i32,
    d: &FortranArray<f32>,
    z: &FortranArray<f32>,
    delta: &mut FortranArray<f32>,
    rho: f32,
    work: &mut FortranArray<f32>,
) -> (f32, i32) {
    lasd4(
        n,
        i,
        d,
        z,
        delta,
        rho,
        work,
        slamch(MachineParam::Eps),
        slaed6,
        slasd5,
    )
}

/// Real Double Precision implementation of `lasd4`
#[must_use]
pub fn dlasd4(
    n: i32,
    i: i32,
    d: &FortranArray<f64>,
    z: &FortranArray<f64>,
    delta: &mut FortranArray<f64>,
    rho: f64,
    work: &mut FortranArray<f64>,
) -> (f64, i32) {
    lasd4(
        n,
        i,
        d,
        z,
        delta,
        rho,
        work,
        dlamch(MachineParam::Eps),
        dlaed6,
        dlasd5,
    )
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cognitive_complexity,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::suboptimal_flops
)]
fn lasd4<R: RealScalar>(
    n: i32,
    i: i32,
    d: &FortranArray<R>,
    z: &FortranArray<R>,
    delta: &mut FortranArray<R>,
    rho: R,
    work: &mut FortranArray<R>,
    eps: R,
    laed6: Laed6<R>,
    lasd5: Lasd5<R>,
) -> (R, i32) {
    let c = |x: f64| R::from(x).expect("constant fits every Float");
    let (zero, one, two, three, four, eight, ten) =
        (R::zero(), R::one(), c(2.0), c(3.0), c(4.0), c(8.0), c(10.0));
    let maxit = 400;
    let mut info = 0;
    let mut sigma;

    // Since this routine is called in an inner loop, we do no argument
    // checking.

    // Quick return for N=1 and 2.
    if n == 1 {
        // Presumably, I=1 upon entry.
        sigma = (d[1_i32] * d[1_i32] + rho * z[1_i32] * z[1_i32]).sqrt();
        delta[1_i32] = one;
        work[1_i32] = one;
        return (sigma, 0);
    }
    if n == 2 {
        let (dd, zz) = ([d[1_i32], d[2_i32]], [z[1_i32], z[2_i32]]);
        let (mut dl, mut wk) = ([zero; 2], [zero; 2]);
        sigma = lasd5(i, &dd, &zz, &mut dl, rho, &mut wk);
        delta[1_i32] = dl[0];
        delta[2_i32] = dl[1];
        work[1_i32] = wk[0];
        work[2_i32] = wk[1];
        return (sigma, 0);
    }

    // Compute machine epsilon (done by the caller) and the initial values.
    let rhoinv = one / rho;
    let mut tau2;
    let mut tau;

    // The case I = N.
    'done: {
        if i == n {
            // Initialize some basic variables.
            let ii = n - 1;
            let mut niter = 1;

            // Calculate initial guess.
            let mut temp = rho / two;

            // If ||Z||_2 is not one, then TEMP should be set to RHO * ||Z||_2^2 / TWO.
            let mut temp1 = temp / (d[n] + (d[n] * d[n] + temp).sqrt());
            for j in 1..=n {
                work[j] = d[j] + d[n] + temp1;
                delta[j] = (d[j] - d[n]) - temp1;
            }

            let mut psi = zero;
            for j in 1..=(n - 2) {
                psi = psi + z[j] * z[j] / (delta[j] * work[j]);
            }

            let mut cc = rhoinv + psi;
            let mut w =
                cc + z[ii] * z[ii] / (delta[ii] * work[ii]) + z[n] * z[n] / (delta[n] * work[n]);

            if w <= zero {
                temp1 = (d[n] * d[n] + rho).sqrt();
                temp = z[n - 1] * z[n - 1]
                    / ((d[n - 1] + temp1) * (d[n] - d[n - 1] + rho / (d[n] + temp1)))
                    + z[n] * z[n] / rho;

                // The following TAU2 is to approximate SIGMA_n^2 - D( N )*D( N )
                if cc <= temp {
                    tau = rho;
                } else {
                    let delsq = (d[n] - d[n - 1]) * (d[n] + d[n - 1]);
                    let a = -cc * delsq + z[n - 1] * z[n - 1] + z[n] * z[n];
                    let b = z[n] * z[n] * delsq;
                    if a < zero {
                        tau2 = two * b / ((a * a + four * b * cc).sqrt() - a);
                    } else {
                        tau2 = (a + (a * a + four * b * cc).sqrt()) / (two * cc);
                    }

                    // TAU2 is the updated TAU: SIGMA_n^2 - D(N)*D(N); TAU is
                    // SIGMA_n - D(N).
                    tau = tau2 / (d[n] + (d[n] * d[n] + tau2).sqrt());
                }
            } else {
                let delsq = (d[n] - d[n - 1]) * (d[n] + d[n - 1]);
                let a = -cc * delsq + z[n - 1] * z[n - 1] + z[n] * z[n];
                let b = z[n] * z[n] * delsq;

                // The following TAU2 is to approximate SIGMA_n^2 - D( N )*D( N )
                if a < zero {
                    tau2 = two * b / ((a * a + four * b * cc).sqrt() - a);
                } else {
                    tau2 = (a + (a * a + four * b * cc).sqrt()) / (two * cc);
                }

                // TAU2 is the updated TAU: SIGMA_n^2 - D(N)*D(N).
                tau = tau2 / (d[n] + (d[n] * d[n] + tau2).sqrt());
            }

            // The following TAU is to approximate SIGMA_n - D( N )
            sigma = d[n] + tau;
            for j in 1..=n {
                delta[j] = (d[j] - d[n]) - tau;
                work[j] = d[j] + d[n] + tau;
            }

            // Evaluate PSI and the derivative DPSI.
            let mut dpsi = zero;
            psi = zero;
            let mut erretm = zero;
            for j in 1..=ii {
                temp = z[j] / (delta[j] * work[j]);
                psi = psi + z[j] * temp;
                dpsi = dpsi + temp * temp;
                erretm = erretm + psi;
            }
            erretm = erretm.abs();

            // Evaluate PHI and the derivative DPHI.
            temp = z[n] / (delta[n] * work[n]);
            let mut phi = z[n] * temp;
            let mut dphi = temp * temp;
            erretm = eight * (-phi - psi) + erretm - phi + rhoinv;
            w = rhoinv + phi + psi;

            // Test for convergence.
            if w.abs() <= eps * erretm {
                break 'done;
            }

            // Calculate the new step.
            niter += 1;
            let mut dtnsq1 = work[n - 1] * delta[n - 1];
            let mut dtnsq = work[n] * delta[n];
            cc = w - dtnsq1 * dpsi - dtnsq * dphi;
            let mut a = (dtnsq + dtnsq1) * w - dtnsq * dtnsq1 * (dpsi + dphi);
            let mut b = dtnsq * dtnsq1 * w;
            if cc < zero {
                cc = cc.abs();
            }
            let mut eta;
            if cc == zero {
                eta = rho - sigma * sigma;
            } else if a >= zero {
                eta = (a + (a * a - four * b * cc).abs().sqrt()) / (two * cc);
            } else {
                eta = two * b / (a - (a * a - four * b * cc).abs().sqrt());
            }

            // Note, eta should be positive if w is negative, and eta should be
            // negative otherwise. However, if for some reason caused by
            // roundoff, eta*w > 0, we simply use one Newton step instead.
            if w * eta > zero {
                eta = -w / (dpsi + dphi);
            }
            temp = eta - dtnsq;
            if temp > rho {
                eta = rho + dtnsq;
            }

            eta = eta / (sigma + (eta + sigma * sigma).sqrt());
            tau = tau + eta;
            sigma = sigma + eta;

            for j in 1..=n {
                delta[j] = delta[j] - eta;
                work[j] = work[j] + eta;
            }

            // Evaluate PSI and the derivative DPSI.
            dpsi = zero;
            psi = zero;
            erretm = zero;
            for j in 1..=ii {
                temp = z[j] / (work[j] * delta[j]);
                psi = psi + z[j] * temp;
                dpsi = dpsi + temp * temp;
                erretm = erretm + psi;
            }
            erretm = erretm.abs();

            // Evaluate PHI and the derivative DPHI.
            tau2 = work[n] * delta[n];
            temp = z[n] / tau2;
            phi = z[n] * temp;
            dphi = temp * temp;
            erretm = eight * (-phi - psi) + erretm - phi + rhoinv;
            w = rhoinv + phi + psi;

            // Main loop to update the values of the array DELTA.
            let iter = niter + 1;
            niter = iter;
            while niter <= maxit {
                // Test for convergence.
                if w.abs() <= eps * erretm {
                    break 'done;
                }

                // Calculate the new step.
                dtnsq1 = work[n - 1] * delta[n - 1];
                dtnsq = work[n] * delta[n];
                cc = w - dtnsq1 * dpsi - dtnsq * dphi;
                a = (dtnsq + dtnsq1) * w - dtnsq1 * dtnsq * (dpsi + dphi);
                b = dtnsq1 * dtnsq * w;
                if a >= zero {
                    eta = (a + (a * a - four * b * cc).abs().sqrt()) / (two * cc);
                } else {
                    eta = two * b / (a - (a * a - four * b * cc).abs().sqrt());
                }

                // Note, eta should be positive if w is negative, and eta
                // should be negative otherwise.
                if w * eta > zero {
                    eta = -w / (dpsi + dphi);
                }
                temp = eta - dtnsq;
                if temp <= zero {
                    eta = eta / two;
                }

                eta = eta / (sigma + (eta + sigma * sigma).sqrt());
                tau = tau + eta;
                sigma = sigma + eta;

                for j in 1..=n {
                    delta[j] = delta[j] - eta;
                    work[j] = work[j] + eta;
                }

                // Evaluate PSI and the derivative DPSI.
                dpsi = zero;
                psi = zero;
                erretm = zero;
                for j in 1..=ii {
                    temp = z[j] / (work[j] * delta[j]);
                    psi = psi + z[j] * temp;
                    dpsi = dpsi + temp * temp;
                    erretm = erretm + psi;
                }
                erretm = erretm.abs();

                // Evaluate PHI and the derivative DPHI.
                tau2 = work[n] * delta[n];
                temp = z[n] / tau2;
                phi = z[n] * temp;
                dphi = temp * temp;
                erretm = eight * (-phi - psi) + erretm - phi + rhoinv;
                w = rhoinv + phi + psi;
                niter += 1;
            }

            // Return with INFO = 1, NITER = MAXIT and not converged.
            info = 1;
            break 'done;
        }

        // The case for I < N.
        let mut niter = 1;
        let ip1 = i + 1;

        // Calculate initial guess.
        let delsq = (d[ip1] - d[i]) * (d[ip1] + d[i]);
        let delsq2 = delsq / two;
        let sq2 = ((d[i] * d[i] + d[ip1] * d[ip1]) / two).sqrt();
        let mut temp = delsq2 / (d[i] + sq2);
        for j in 1..=n {
            work[j] = d[j] + d[i] + temp;
            delta[j] = (d[j] - d[i]) - temp;
        }

        let mut psi = zero;
        for j in 1..i {
            psi = psi + z[j] * z[j] / (work[j] * delta[j]);
        }

        let mut phi = zero;
        let mut j = n;
        while j >= i + 2 {
            phi = phi + z[j] * z[j] / (work[j] * delta[j]);
            j -= 1;
        }
        let mut cc = rhoinv + psi + phi;
        let mut w =
            cc + z[i] * z[i] / (work[i] * delta[i]) + z[ip1] * z[ip1] / (work[ip1] * delta[ip1]);

        let mut geomavg = false;
        let orgati;
        let ii;
        let mut sglb;
        let mut sgub;
        if w > zero {
            // d(i)^2 < the ith sigma^2 < (d(i)^2+d(i+1)^2)/2
            //
            // We choose d(i) as origin, so the root of the secular equation
            // is the smallest in absolute value.
            orgati = true;
            ii = i;
            sglb = zero;
            sgub = delsq2 / (d[i] + sq2);
            let a = cc * delsq + z[i] * z[i] + z[ip1] * z[ip1];
            let b = z[i] * z[i] * delsq;
            if a > zero {
                tau2 = two * b / (a + (a * a - four * b * cc).abs().sqrt());
            } else {
                tau2 = (a - (a * a - four * b * cc).abs().sqrt()) / (two * cc);
            }

            // TAU2 is the updated TAU: SIGMA_i^2 - D(I)*D(I); TAU is SIGMA_i - D(I).
            tau = tau2 / (d[i] + (d[i] * d[i] + tau2).sqrt());
            temp = eps.sqrt();
            if d[i] <= temp * d[ip1] && z[i].abs() <= temp && d[i] > zero {
                tau = (ten * d[i]).min(sgub);
                geomavg = true;
            }
        } else {
            // (d(i)^2+d(i+1)^2)/2 <= the ith sigma^2 < d(i+1)^2/2
            //
            // We choose d(i+1) as origin, so the root of the secular
            // equation is the smallest in absolute value.
            orgati = false;
            ii = ip1;
            sglb = -delsq2 / (d[ii] + sq2);
            sgub = zero;
            let a = cc * delsq - z[i] * z[i] - z[ip1] * z[ip1];
            let b = z[ip1] * z[ip1] * delsq;
            if a < zero {
                tau2 = two * b / (a - (a * a + four * b * cc).abs().sqrt());
            } else {
                tau2 = -(a + (a * a + four * b * cc).abs().sqrt()) / (two * cc);
            }

            // TAU2 is the updated TAU: SIGMA_i^2 - D(i+1)*D(i+1);
            tau = tau2 / (d[ip1] + (d[ip1] * d[ip1] + tau2).abs().sqrt());
        }

        sigma = d[ii] + tau;
        for j in 1..=n {
            work[j] = d[j] + d[ii] + tau;
            delta[j] = (d[j] - d[ii]) - tau;
        }
        let iim1 = ii - 1;
        let iip1 = ii + 1;

        // Evaluate PSI and the derivative DPSI.
        let mut dpsi = zero;
        psi = zero;
        let mut erretm = zero;
        for j in 1..=iim1 {
            temp = z[j] / (work[j] * delta[j]);
            psi = psi + z[j] * temp;
            dpsi = dpsi + temp * temp;
            erretm = erretm + psi;
        }
        erretm = erretm.abs();

        // Evaluate PHI and the derivative DPHI.
        let mut dphi = zero;
        phi = zero;
        let mut j = n;
        while j >= iip1 {
            temp = z[j] / (work[j] * delta[j]);
            phi = phi + z[j] * temp;
            dphi = dphi + temp * temp;
            erretm = erretm + phi;
            j -= 1;
        }

        w = rhoinv + phi + psi;

        // W is the value of the secular function with its ii-th element
        // removed.
        let mut swtch3 = false;
        if orgati {
            if w < zero {
                swtch3 = true;
            }
        } else if w > zero {
            swtch3 = true;
        }
        if ii == 1 || ii == n {
            swtch3 = false;
        }

        temp = z[ii] / (work[ii] * delta[ii]);
        let mut dw = dpsi + dphi + temp * temp;
        temp = z[ii] * temp;
        w = w + temp;
        erretm = eight * (phi - psi) + erretm + two * rhoinv + three * temp.abs();

        // Test for convergence.
        if w.abs() <= eps * erretm {
            break 'done;
        }

        if w <= zero {
            sglb = sglb.max(tau);
        } else {
            sgub = sgub.min(tau);
        }

        // Calculate the new step.
        niter += 1;
        let mut eta;
        let mut dtipsq;
        let mut dtisq;
        if !swtch3 {
            dtipsq = work[ip1] * delta[ip1];
            dtisq = work[i] * delta[i];
            if orgati {
                let q = z[i] / dtisq;
                cc = w - dtipsq * dw + delsq * (q * q);
            } else {
                let q = z[ip1] / dtipsq;
                cc = w - dtisq * dw - delsq * (q * q);
            }
            let mut a = (dtipsq + dtisq) * w - dtipsq * dtisq * dw;
            let b = dtipsq * dtisq * w;
            if cc == zero {
                if a == zero {
                    if orgati {
                        a = z[i] * z[i] + dtipsq * dtipsq * (dpsi + dphi);
                    } else {
                        a = z[ip1] * z[ip1] + dtisq * dtisq * (dpsi + dphi);
                    }
                }
                eta = b / a;
            } else if a <= zero {
                eta = (a - (a * a - four * b * cc).abs().sqrt()) / (two * cc);
            } else {
                eta = two * b / (a + (a * a - four * b * cc).abs().sqrt());
            }
        } else {
            // Interpolation using THREE most relevant poles.
            let dtiim = work[iim1] * delta[iim1];
            let dtiip = work[iip1] * delta[iip1];
            temp = rhoinv + psi + phi;
            let mut zz = [zero; 3];
            if orgati {
                let mut temp1 = z[iim1] / dtiim;
                temp1 = temp1 * temp1;
                cc = (temp - dtiip * (dpsi + dphi))
                    - (d[iim1] - d[iip1]) * (d[iim1] + d[iip1]) * temp1;
                zz[0] = z[iim1] * z[iim1];
                if dpsi < temp1 {
                    zz[2] = dtiip * dtiip * dphi;
                } else {
                    zz[2] = dtiip * dtiip * ((dpsi - temp1) + dphi);
                }
            } else {
                let mut temp1 = z[iip1] / dtiip;
                temp1 = temp1 * temp1;
                cc = (temp - dtiim * (dpsi + dphi))
                    - (d[iip1] - d[iim1]) * (d[iim1] + d[iip1]) * temp1;
                if dphi < temp1 {
                    zz[0] = dtiim * dtiim * dpsi;
                } else {
                    zz[0] = dtiim * dtiim * (dpsi + (dphi - temp1));
                }
                zz[2] = z[iip1] * z[iip1];
            }
            zz[1] = z[ii] * z[ii];
            let dd = [dtiim, delta[ii] * work[ii], dtiip];
            let (e, inf) = laed6(niter, orgati, cc, &dd, &zz, w);
            eta = e;
            info = inf;
            dtipsq = work[ip1] * delta[ip1];
            dtisq = work[i] * delta[i];
            if info != 0 {
                // If INFO is not 0, i.e., DLAED6 failed, switch back to
                // 2 pole interpolation.
                swtch3 = false;
                info = 0;
                if orgati {
                    let q = z[i] / dtisq;
                    cc = w - dtipsq * dw + delsq * (q * q);
                } else {
                    let q = z[ip1] / dtipsq;
                    cc = w - dtisq * dw - delsq * (q * q);
                }
                let mut a = (dtipsq + dtisq) * w - dtipsq * dtisq * dw;
                let b = dtipsq * dtisq * w;
                if cc == zero {
                    if a == zero {
                        if orgati {
                            a = z[i] * z[i] + dtipsq * dtipsq * (dpsi + dphi);
                        } else {
                            a = z[ip1] * z[ip1] + dtisq * dtisq * (dpsi + dphi);
                        }
                    }
                    eta = b / a;
                } else if a <= zero {
                    eta = (a - (a * a - four * b * cc).abs().sqrt()) / (two * cc);
                } else {
                    eta = two * b / (a + (a * a - four * b * cc).abs().sqrt());
                }
            }
        }

        // Note, eta should be positive if w is negative, and eta should be
        // negative otherwise. However, if for some reason caused by roundoff,
        // eta*w > 0, we simply use one Newton step instead.
        if w * eta >= zero {
            eta = -w / dw;
        }

        eta = eta / (sigma + (sigma * sigma + eta).sqrt());
        temp = tau + eta;
        if temp > sgub || temp < sglb {
            if w < zero {
                eta = (sgub - tau) / two;
            } else {
                eta = (sglb - tau) / two;
            }
            if geomavg {
                if w < zero {
                    if tau > zero {
                        eta = (sgub * tau).sqrt() - tau;
                    }
                } else if sglb > zero {
                    eta = (sglb * tau).sqrt() - tau;
                }
            }
        }

        let mut prew = w;
        tau = tau + eta;
        sigma = sigma + eta;

        for j in 1..=n {
            work[j] = work[j] + eta;
            delta[j] = delta[j] - eta;
        }

        // Evaluate PSI and the derivative DPSI.
        dpsi = zero;
        psi = zero;
        erretm = zero;
        for j in 1..=iim1 {
            temp = z[j] / (work[j] * delta[j]);
            psi = psi + z[j] * temp;
            dpsi = dpsi + temp * temp;
            erretm = erretm + psi;
        }
        erretm = erretm.abs();

        // Evaluate PHI and the derivative DPHI.
        dphi = zero;
        phi = zero;
        let mut j = n;
        while j >= iip1 {
            temp = z[j] / (work[j] * delta[j]);
            phi = phi + z[j] * temp;
            dphi = dphi + temp * temp;
            erretm = erretm + phi;
            j -= 1;
        }

        tau2 = work[ii] * delta[ii];
        temp = z[ii] / tau2;
        dw = dpsi + dphi + temp * temp;
        temp = z[ii] * temp;
        w = rhoinv + phi + psi + temp;
        erretm = eight * (phi - psi) + erretm + two * rhoinv + three * temp.abs();

        let mut swtch = false;
        if orgati {
            if -w > prew.abs() / ten {
                swtch = true;
            }
        } else if w > prew.abs() / ten {
            swtch = true;
        }

        // Main loop to update the values of the array DELTA and WORK.
        let iter = niter + 1;
        niter = iter;
        while niter <= maxit {
            // Test for convergence.
            if w.abs() <= eps * erretm {
                // Here, the following is for the case when the root is
                // already found (ORGATI) - no action; GO TO 240.
                break 'done;
            }

            if w <= zero {
                sglb = sglb.max(tau);
            } else {
                sgub = sgub.min(tau);
            }

            // Calculate the new step.
            if !swtch3 {
                dtipsq = work[ip1] * delta[ip1];
                dtisq = work[i] * delta[i];
                if !swtch {
                    if orgati {
                        let q = z[i] / dtisq;
                        cc = w - dtipsq * dw + delsq * (q * q);
                    } else {
                        let q = z[ip1] / dtipsq;
                        cc = w - dtisq * dw - delsq * (q * q);
                    }
                } else {
                    temp = z[ii] / (work[ii] * delta[ii]);
                    if orgati {
                        dpsi = dpsi + temp * temp;
                    } else {
                        dphi = dphi + temp * temp;
                    }
                    cc = w - dtisq * dpsi - dtipsq * dphi;
                }
                let mut a = (dtipsq + dtisq) * w - dtipsq * dtisq * dw;
                let b = dtipsq * dtisq * w;
                if cc == zero {
                    if a == zero {
                        if !swtch {
                            if orgati {
                                a = z[i] * z[i] + dtipsq * dtipsq * (dpsi + dphi);
                            } else {
                                a = z[ip1] * z[ip1] + dtisq * dtisq * (dpsi + dphi);
                            }
                        } else {
                            a = dtisq * dtisq * dpsi + dtipsq * dtipsq * dphi;
                        }
                    }
                    eta = b / a;
                } else if a <= zero {
                    eta = (a - (a * a - four * b * cc).abs().sqrt()) / (two * cc);
                } else {
                    eta = two * b / (a + (a * a - four * b * cc).abs().sqrt());
                }
            } else {
                // Interpolation using THREE most relevant poles.
                let dtiim = work[iim1] * delta[iim1];
                let dtiip = work[iip1] * delta[iip1];
                temp = rhoinv + psi + phi;
                let mut zz = [zero; 3];
                if swtch {
                    cc = temp - dtiim * dpsi - dtiip * dphi;
                    zz[0] = dtiim * dtiim * dpsi;
                    zz[2] = dtiip * dtiip * dphi;
                } else if orgati {
                    let mut temp1 = z[iim1] / dtiim;
                    temp1 = temp1 * temp1;
                    let temp2 = (d[iim1] - d[iip1]) * (d[iim1] + d[iip1]) * temp1;
                    cc = temp - dtiip * (dpsi + dphi) - temp2;
                    zz[0] = z[iim1] * z[iim1];
                    if dpsi < temp1 {
                        zz[2] = dtiip * dtiip * dphi;
                    } else {
                        zz[2] = dtiip * dtiip * ((dpsi - temp1) + dphi);
                    }
                } else {
                    let mut temp1 = z[iip1] / dtiip;
                    temp1 = temp1 * temp1;
                    let temp2 = (d[iip1] - d[iim1]) * (d[iim1] + d[iip1]) * temp1;
                    cc = temp - dtiim * (dpsi + dphi) - temp2;
                    if dphi < temp1 {
                        zz[0] = dtiim * dtiim * dpsi;
                    } else {
                        zz[0] = dtiim * dtiim * (dpsi + (dphi - temp1));
                    }
                    zz[2] = z[iip1] * z[iip1];
                }
                let dd = [dtiim, delta[ii] * work[ii], dtiip];
                zz[1] = z[ii] * z[ii];
                // (The reference assigns ZZ( 2 ) once, before the loop; its value
                // never changes, so setting it on every pass is equivalent.)
                let (e, inf) = laed6(niter, orgati, cc, &dd, &zz, w);
                eta = e;
                info = inf;
                if info != 0 {
                    // If INFO is not 0, i.e., DLAED6 failed, switch back to
                    // two pole interpolation.
                    swtch3 = false;
                    info = 0;
                    dtipsq = work[ip1] * delta[ip1];
                    dtisq = work[i] * delta[i];
                    if !swtch {
                        if orgati {
                            let q = z[i] / dtisq;
                            cc = w - dtipsq * dw + delsq * (q * q);
                        } else {
                            let q = z[ip1] / dtipsq;
                            cc = w - dtisq * dw - delsq * (q * q);
                        }
                    } else {
                        temp = z[ii] / (work[ii] * delta[ii]);
                        if orgati {
                            dpsi = dpsi + temp * temp;
                        } else {
                            dphi = dphi + temp * temp;
                        }
                        cc = w - dtisq * dpsi - dtipsq * dphi;
                    }
                    let mut a = (dtipsq + dtisq) * w - dtipsq * dtisq * dw;
                    let b = dtipsq * dtisq * w;
                    if cc == zero {
                        if a == zero {
                            if !swtch {
                                if orgati {
                                    a = z[i] * z[i] + dtipsq * dtipsq * (dpsi + dphi);
                                } else {
                                    a = z[ip1] * z[ip1] + dtisq * dtisq * (dpsi + dphi);
                                }
                            } else {
                                a = dtisq * dtisq * dpsi + dtipsq * dtipsq * dphi;
                            }
                        }
                        eta = b / a;
                    } else if a <= zero {
                        eta = (a - (a * a - four * b * cc).abs().sqrt()) / (two * cc);
                    } else {
                        eta = two * b / (a + (a * a - four * b * cc).abs().sqrt());
                    }
                }
            }

            // Note, eta should be positive if w is negative, and eta should
            // be negative otherwise. However, if for some reason caused by
            // roundoff, eta*w > 0, we simply use one Newton step instead.
            if w * eta >= zero {
                eta = -w / dw;
            }

            eta = eta / (sigma + (sigma * sigma + eta).sqrt());
            temp = tau + eta;
            if temp > sgub || temp < sglb {
                if w < zero {
                    eta = (sgub - tau) / two;
                } else {
                    eta = (sglb - tau) / two;
                }
                if geomavg {
                    if w < zero {
                        if tau > zero {
                            eta = (sgub * tau).sqrt() - tau;
                        }
                    } else if sglb > zero {
                        eta = (sglb * tau).sqrt() - tau;
                    }
                }
            }

            prew = w;
            tau = tau + eta;
            sigma = sigma + eta;

            for j in 1..=n {
                work[j] = work[j] + eta;
                delta[j] = delta[j] - eta;
            }

            // Evaluate PSI and the derivative DPSI.
            dpsi = zero;
            psi = zero;
            erretm = zero;
            for j in 1..=iim1 {
                temp = z[j] / (work[j] * delta[j]);
                psi = psi + z[j] * temp;
                dpsi = dpsi + temp * temp;
                erretm = erretm + psi;
            }
            erretm = erretm.abs();

            // Evaluate PHI and the derivative DPHI.
            dphi = zero;
            phi = zero;
            let mut j = n;
            while j >= iip1 {
                temp = z[j] / (work[j] * delta[j]);
                phi = phi + z[j] * temp;
                dphi = dphi + temp * temp;
                erretm = erretm + phi;
                j -= 1;
            }

            tau2 = work[ii] * delta[ii];
            temp = z[ii] / tau2;
            dw = dpsi + dphi + temp * temp;
            temp = z[ii] * temp;
            w = rhoinv + phi + psi + temp;
            erretm = eight * (phi - psi) + erretm + two * rhoinv + three * temp.abs();

            if w * prew > zero && w.abs() > prew.abs() / ten {
                swtch = !swtch;
            }
            niter += 1;
        }

        // Return with INFO = 1, NITER = MAXIT and not converged.
        info = 1;
    }
    (sigma, info)
}
