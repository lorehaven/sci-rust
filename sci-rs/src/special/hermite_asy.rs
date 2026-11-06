//! Gauss-Hermite nodes and weights for large orders by the asymptotic method of Townsend (the `_roots_hermite_asy` of SciPy's
//! `_orthogonal.py`, which `roots_hermite` uses above order 150): starting values from the Tricomi and Gatteschi expansions, then
//! Newton's method in the angle `theta`, on the uniform asymptotic expansion of the parabolic cylinder function (DLMF 12.10 vii)
//! in terms of Airy functions. Each node costs a few evaluations, so the whole rule is O(n).

#![allow(clippy::excessive_precision)] // the coefficients of DLMF 12.10.43, to the digits given there

use std::f64::consts::PI;

use super::bessel::airy;
use super::more::ai_zeros;

/// The root of equation 3.1 of Townsend's lemma 3.1, by five Newton steps from `pi / 2`.
fn compute_tauk(n: usize, k: f64) -> f64 {
    let half = (n as f64 / 2.0).floor();
    let a = (n % 2) as f64 - 0.5;
    let c = (4.0 * half - 4.0 * k + 3.0) * PI / (4.0 * half + 2.0 * a + 2.0);
    let mut xi = 0.5 * PI;
    for _ in 0..5 {
        xi -= (xi - xi.sin() - c) / (1.0 - xi.cos());
    }
    xi
}

/// The Tricomi initial approximation to the square of the `k`-th root (accurate except near `sqrt(2n + 1)`).
fn initial_nodes_a(n: usize, k: f64) -> f64 {
    let tauk = compute_tauk(n, k);
    let sigk = (0.5 * tauk).cos() * (0.5 * tauk).cos();
    let a = (n % 2) as f64 - 0.5;
    let nu = 4.0 * (n as f64 / 2.0).floor() + 2.0 * a + 2.0;
    let om = 1.0 - sigk;
    nu * sigk - 1.0 / (3.0 * nu) * (5.0 / (4.0 * (om * om)) - 1.0 / om - 0.25)
}

/// The Gatteschi initial approximation to the square of a root from the Airy zero `ak` (accurate just below `sqrt(2n + 1)`).
fn initial_nodes_b(n: usize, ak: f64) -> f64 {
    let a = (n % 2) as f64 - 0.5;
    let nu = 4.0 * (n as f64 / 2.0).floor() + 2.0 * a + 2.0;
    nu + 2.0_f64.powf(2.0 / 3.0) * ak * nu.powf(1.0 / 3.0)
        + 1.0 / 5.0 * 2.0_f64.powf(4.0 / 3.0) * (ak * ak) * nu.powf(-1.0 / 3.0)
        + (9.0 / 140.0 - 12.0 / 175.0 * ak.powf(3.0)) * nu.powf(-1.0)
        + (16.0 / 1575.0 * ak + 92.0 / 7875.0 * ak.powf(4.0))
            * 2.0_f64.powf(2.0 / 3.0)
            * nu.powf(-5.0 / 3.0)
        - (15152.0 / 3031875.0 * ak.powf(5.0) + 1088.0 / 121275.0 * (ak * ak))
            * 2.0_f64.powf(1.0 / 3.0)
            * nu.powf(-7.0 / 3.0)
}

/// The initial approximations to the non-negative roots (the zero root first for odd `n`).
fn initial_nodes(n: usize) -> Vec<f64> {
    // the turnover between the two expansions: a linear fit to the error of 10, 25, 40, ..., 1000 point rules
    let fit = 0.49082003 * n as f64 - 4.37859653;
    let turnover = round_half_even(fit).max(0.0) as usize;
    let m = n / 2;
    let a_count = (turnover + 1).min(m);
    let mut sq: Vec<f64> = (1..=a_count)
        .map(|k| initial_nodes_a(n, k as f64))
        .collect();
    // the indices m, m-1, ..., 1 after the first `turnover + 1`: m - turnover - 1 down to 1, against the Airy zeros reversed
    let b_count = m - a_count;
    if b_count > 0 {
        let zeros = ai_zeros(b_count).0;
        sq.extend(zeros.iter().rev().map(|&ak| initial_nodes_b(n, ak)));
    }
    let mut iv: Vec<f64> = sq.iter().map(|v| v.sqrt()).collect();
    if n % 2 == 1 {
        iv.insert(0, 0.0);
    }
    iv
}

/// numpy's `around`: the nearest integer, ties to even.
fn round_half_even(v: f64) -> f64 {
    let r = v.round();
    if (v - v.trunc()).abs() == 0.5 && r % 2.0 != 0.0 {
        r - v.signum()
    } else {
        r
    }
}

/// The parabolic cylinder function `U` and its derivative for the order `n` at the angle `theta` (DLMF 12.10 vii).
fn pbcf(n: usize, theta: f64) -> (f64, f64) {
    let (st, ct) = (theta.sin(), theta.cos());
    let mu = 2.0 * n as f64 + 1.0;
    let eta = 0.5 * theta - 0.5 * st * ct;
    let zeta = -(3.0 * eta / 2.0).powf(2.0 / 3.0);
    let phi = (-zeta / (st * st)).powf(0.25);
    let (a0, a1, a2, a3, a4, a5) = (
        1.0,
        0.104_166_666_666_666_666_67,
        0.083_550_347_222_222_222_22,
        0.128_226_574_556_327_160_49,
        0.291_849_026_464_140_464_25,
        0.881_627_267_443_757_652_42,
    );
    let (b0, b1, b2, b3, b4, b5) = (
        1.0,
        -0.145_833_333_333_333_333_33,
        -0.098_741_319_444_444_444_44,
        -0.143_312_053_915_895_061_73,
        -0.317_227_202_678_413_548_10,
        -0.942_429_147_957_120_249_14,
    );
    let c: Vec<f64> = (0..16).map(|j| ct.powf(j as f64)).collect();
    let u0 = 1.0;
    let u1 = (1.0 * c[3] - 6.0 * ct) / 24.0;
    let u2 = (-9.0 * c[4] + 249.0 * c[2] + 145.0) / 1152.0;
    let u3 = (-4042.0 * c[9] + 18189.0 * c[7] - 28287.0 * c[5] - 151995.0 * c[3] - 259290.0 * ct)
        / 414720.0;
    let u4 = (72756.0 * c[10] - 321339.0 * c[8] - 154982.0 * c[6]
        + 50938215.0 * c[4]
        + 122602962.0 * c[2]
        + 12773113.0)
        / 39813120.0;
    let u5 = (82393456.0 * c[15] - 617950920.0 * c[13] + 1994971575.0 * c[11]
        - 3630137104.0 * c[9]
        + 4433574213.0 * c[7]
        - 37370295816.0 * c[5]
        - 119582875013.0 * c[3]
        - 34009066266.0 * ct)
        / 6688604160.0;
    let v0 = 1.0;
    let v1 = (1.0 * c[3] + 6.0 * ct) / 24.0;
    let v2 = (15.0 * c[4] - 327.0 * c[2] - 143.0) / 1152.0;
    let v3 = (-4042.0 * c[9] + 18189.0 * c[7] - 36387.0 * c[5] + 238425.0 * c[3] + 259290.0 * ct)
        / 414720.0;
    let v4 = (-121260.0 * c[10] + 551733.0 * c[8]
        - 151958.0 * c[6]
        - 57484425.0 * c[4]
        - 132752238.0 * c[2]
        - 12118727.0)
        / 39813120.0;
    let v5 = (82393456.0 * c[15] - 617950920.0 * c[13] + 2025529095.0 * c[11]
        - 3750839308.0 * c[9]
        + 3832454253.0 * c[7]
        + 35213253348.0 * c[5]
        + 130919230435.0 * c[3]
        + 34009066266.0 * ct)
        / 6688604160.0;
    let (ai, aip, _, _) = airy(mu.powf(4.0 / 6.0) * zeta);
    let p = 2.0 * PI.sqrt() * mu.powf(1.0 / 6.0) * phi;
    let phip: Vec<f64> = (1..=5).map(|j| phi.powf(6.0 * j as f64)).collect();
    let (z3, z6) = (zeta.powf(3.0), zeta.powf(6.0));
    let a_0 = b0 * u0;
    let a_1 = (b2 * u0 + phip[0] * b1 * u1 + phip[1] * b0 * u2) / z3;
    let a_2 =
        (b4 * u0 + phip[0] * b3 * u1 + phip[1] * b2 * u2 + phip[2] * b1 * u3 + phip[3] * b0 * u4)
            / z6;
    let b_0 = -(a1 * u0 + phip[0] * a0 * u1) / (zeta * zeta);
    let b_1 =
        -(a3 * u0 + phip[0] * a2 * u1 + phip[1] * a1 * u2 + phip[2] * a0 * u3) / zeta.powf(5.0);
    let b_2 = -(a5 * u0
        + phip[0] * a4 * u1
        + phip[1] * a3 * u2
        + phip[2] * a2 * u3
        + phip[3] * a1 * u4
        + phip[4] * a0 * u5)
        / zeta.powf(8.0);
    let (m2, m4) = (mu.powf(2.0), mu.powf(4.0));
    let u = p
        * (ai * (a_0 + a_1 / m2 + a_2 / m4)
            + aip * (b_0 + b_1 / m2 + b_2 / m4) / mu.powf(8.0 / 6.0));
    let pd = (2.0 * PI).sqrt() * mu.powf(2.0 / 6.0) / phi;
    let c_0 = -(b1 * v0 + phip[0] * b0 * v1) / zeta;
    let c_1 =
        -(b3 * v0 + phip[0] * b2 * v1 + phip[1] * b1 * v2 + phip[2] * b0 * v3) / zeta.powf(4.0);
    let c_2 = -(b5 * v0
        + phip[0] * b4 * v1
        + phip[1] * b3 * v2
        + phip[2] * b2 * v3
        + phip[3] * b1 * v4
        + phip[4] * b0 * v5)
        / zeta.powf(7.0);
    let d_0 = a0 * v0;
    let d_1 = (a2 * v0 + phip[0] * a1 * v1 + phip[1] * a0 * v2) / z3;
    let d_2 =
        (a4 * v0 + phip[0] * a3 * v1 + phip[1] * a2 * v2 + phip[2] * a1 * v3 + phip[3] * a0 * v4)
            / z6;
    let ud = pd
        * (ai * (c_0 + c_1 / m2 + c_2 / m4) / mu.powf(4.0 / 6.0)
            + aip * (d_0 + d_1 / m2 + d_2 / m4));
    (u, ud)
}

/// Newton's method on the angle for all non-negative roots at once, and the weights from the derivative.
fn newton(n: usize, x_initial: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mu = (2.0 * n as f64 + 1.0).sqrt();
    let mut theta: Vec<f64> = x_initial.iter().map(|&x| (x / mu).acos()).collect();
    let mut ud = vec![0.0; theta.len()];
    for _ in 0..5 {
        let mut worst = 0.0_f64;
        for (th, d) in theta.iter_mut().zip(ud.iter_mut()) {
            let (u, ud_i) = pbcf(n, *th);
            *d = ud_i;
            let dtheta = u / (2.0_f64.sqrt() * mu * th.sin() * ud_i);
            *th += dtheta;
            worst = worst.max(dtheta.abs());
        }
        if worst < 1e-14 {
            break;
        }
    }
    let mut x: Vec<f64> = theta.iter().map(|&th| mu * th.cos()).collect();
    if n % 2 == 1 {
        x[0] = 0.0;
    }
    // the weights use the derivative of the last evaluation, as SciPy's do
    let w = x
        .iter()
        .zip(&ud)
        .map(|(&xi, &d)| (-xi * xi).exp() / (2.0 * d * d))
        .collect();
    (x, w)
}

/// The nodes (ascending) and weights of the `n`-point Gauss-Hermite rule, for large `n`.
pub(super) fn roots_hermite_asy(n: usize) -> (Vec<f64>, Vec<f64>) {
    let (x, w) = newton(n, &initial_nodes(n));
    let (mut nodes, mut weights): (Vec<f64>, Vec<f64>);
    if n.is_multiple_of(2) {
        nodes = x
            .iter()
            .rev()
            .map(|v| -v)
            .chain(x.iter().copied())
            .collect();
        weights = w.iter().rev().copied().chain(w.iter().copied()).collect();
    } else {
        nodes = x[1..]
            .iter()
            .rev()
            .map(|v| -v)
            .chain(x.iter().copied())
            .collect();
        weights = w[1..]
            .iter()
            .rev()
            .copied()
            .chain(w.iter().copied())
            .collect();
    }
    let scale = PI.sqrt() / weights.iter().sum::<f64>();
    weights.iter_mut().for_each(|v| *v *= scale);
    nodes.shrink_to_fit();
    (nodes, weights)
}
