//! The Legendre functions with derivatives: `legendre_p`, `legendre_p_all`, `assoc_legendre_p`, `assoc_legendre_p_all`,
//! `sph_legendre_p`, `sph_legendre_p_all` and `assoc_laguerre`. The derivatives come from running the three-term recurrences on
//! truncated Taylor series ("jets") of the argument, so they are exact derivatives of the recurrence.

#![allow(clippy::cast_precision_loss, clippy::needless_range_loop)]

use std::f64::consts::PI;

use super::eval_genlaguerre;

/// A Taylor series to a fixed order: coefficient `k` is `f^(k)(x0) / k!`.
#[derive(Clone, Debug)]
struct Jet(Vec<f64>);

impl Jet {
    fn constant(c: f64, d: usize) -> Self {
        let mut v = vec![0.0; d + 1];
        v[0] = c;
        Self(v)
    }

    fn variable(x0: f64, d: usize) -> Self {
        let mut j = Self::constant(x0, d);
        if d >= 1 {
            j.0[1] = 1.0;
        }
        j
    }

    fn sub(&self, o: &Self) -> Self {
        Self(self.0.iter().zip(&o.0).map(|(a, b)| a - b).collect())
    }

    fn scale(&self, c: f64) -> Self {
        Self(self.0.iter().map(|a| a * c).collect())
    }

    fn mul(&self, o: &Self) -> Self {
        let n = self.0.len();
        let mut out = vec![0.0; n];
        for i in 0..n {
            for j in 0..n - i {
                out[i + j] += self.0[i] * o.0[j];
            }
        }
        Self(out)
    }

    /// The square root of a series with a positive leading coefficient.
    fn sqrt(&self) -> Self {
        let n = self.0.len();
        let mut s = vec![0.0; n];
        s[0] = self.0[0].sqrt();
        for k in 1..n {
            let conv: f64 = (1..k).map(|j| s[j] * s[k - j]).sum();
            s[k] = (self.0[k] - conv) / (2.0 * s[0]);
        }
        Self(s)
    }

    /// The derivatives `f^(k)`, `k = 0..=d`.
    fn derivatives(&self) -> Vec<f64> {
        let mut fact = 1.0;
        self.0
            .iter()
            .enumerate()
            .map(|(k, c)| {
                if k > 0 {
                    fact *= k as f64;
                }
                c * fact
            })
            .collect()
    }
}

/// `sin` and `cos` of `theta0 + h` as series in `h`.
fn sin_cos_jets(theta0: f64, d: usize) -> (Jet, Jet) {
    let (s0, c0) = theta0.sin_cos();
    let mut sin = vec![0.0; d + 1];
    let mut cos = vec![0.0; d + 1];
    let mut fact = 1.0;
    for k in 0..=d {
        if k > 0 {
            fact *= k as f64;
        }
        let sign = if (k / 2) % 2 == 0 { 1.0 } else { -1.0 };
        if k % 2 == 0 {
            sin[k] = s0 * sign / fact;
            cos[k] = c0 * sign / fact;
        } else {
            sin[k] = c0 * sign / fact;
            cos[k] = -s0 * sign / fact;
        }
    }
    (Jet(sin), Jet(cos))
}

/// The recurrence in the degree for a fixed order `m`, from the seed `P_m^m`: returns the series of `P_n^m` for `n = 0..=nmax`
/// (zero below `m`).
fn recur_degrees(nmax: usize, m: usize, z: &Jet, seed: &Jet) -> Vec<Jet> {
    let d = z.0.len() - 1;
    let zero = Jet::constant(0.0, d);
    let mut out = vec![zero; nmax + 1];
    if m > nmax {
        return out;
    }
    out[m] = seed.clone();
    if m < nmax {
        out[m + 1] = z.mul(seed).scale((2 * m + 1) as f64);
    }
    for n in m + 1..nmax {
        let a = z.mul(&out[n]).scale((2 * n + 1) as f64);
        let b = out[n - 1].scale((n + m) as f64);
        out[n + 1] = a.sub(&b).scale(1.0 / (n - m + 1) as f64);
    }
    out
}

fn double_factorial_odd(m: usize) -> f64 {
    // (2m - 1)!!
    (1..=m).map(|k| (2 * k - 1) as f64).product()
}

/// `ln((n + m)! / (n - m)!)`.
fn ln_ratio(n: usize, m: usize) -> f64 {
    super::gammaln((n + m + 1) as f64) - super::gammaln((n - m + 1) as f64)
}

/// `P_n(z)` and its derivatives up to order `diff_n` (`scipy.special.legendre_p`).
#[must_use]
pub fn legendre_p(n: u32, z: f64, diff_n: usize) -> Vec<f64> {
    legendre_p_all(n, z, diff_n)
        .into_iter()
        .map(|row| row[n as usize])
        .collect()
}

/// `P_k(z)` for `k = 0..=n`, with derivatives up to order `diff_n`: `result[derivative][k]` (`scipy.special.legendre_p_all`).
#[must_use]
pub fn legendre_p_all(n: u32, z: f64, diff_n: usize) -> Vec<Vec<f64>> {
    let zj = Jet::variable(z, diff_n);
    let one = Jet::constant(1.0, diff_n);
    let all = recur_degrees(n as usize, 0, &zj, &one);
    let ders: Vec<Vec<f64>> = all.iter().map(Jet::derivatives).collect();
    (0..=diff_n)
        .map(|d| ders.iter().map(|k| k[d]).collect())
        .collect()
}

/// Which branch cut `assoc_legendre_p` uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BranchCut {
    /// The cut on the real axis `|z| > 1` (the default).
    Two,
    /// The cut on the real axis `-1 < z < 1`.
    Three,
}

/// The seed `P_m^m` for the argument jet `z` (a series in `z`).
fn assoc_seed(m: usize, z: &Jet, branch: BranchCut) -> Option<Jet> {
    let d = z.0.len() - 1;
    let one = Jet::constant(1.0, d);
    let zz = z.mul(z);
    let base = match branch {
        BranchCut::Two => one.sub(&zz),
        BranchCut::Three => zz.sub(&one),
    };
    // SciPy leaves the order-m functions undefined (NaN) off the real interval of the chosen branch
    let z0 = z.0[0];
    if m > 0
        && match branch {
            BranchCut::Two => z0.abs() > 1.0,
            BranchCut::Three => z0 < 1.0,
        }
    {
        return None;
    }
    let mut seed = one;
    for _ in 0..m / 2 {
        seed = seed.mul(&base);
    }
    if m % 2 == 1 {
        if base.0[0] < 0.0 {
            return None;
        }
        if base.0[0] == 0.0 {
            // the square root is singular at |z| = 1: only the value is defined
            if d > 0 {
                return None;
            }
            seed = seed.scale(0.0);
        } else {
            seed = seed.mul(&base.sqrt());
        }
    }
    let phase = if branch == BranchCut::Two && m % 2 == 1 {
        -1.0
    } else {
        1.0
    };
    Some(seed.scale(phase * double_factorial_odd(m)))
}

fn nan_jet(d: usize, nmax: usize) -> Vec<Jet> {
    vec![Jet(vec![f64::NAN; d + 1]); nmax + 1]
}

/// The degrees `0..=nmax` of order `m >= 0` as series.
fn assoc_degrees(nmax: usize, m: usize, z: &Jet, branch: BranchCut) -> Vec<Jet> {
    let d = z.0.len() - 1;
    match assoc_seed(m, z, branch) {
        Some(seed) => recur_degrees(nmax, m, z, &seed),
        None => nan_jet(d, nmax),
    }
}

/// Apply the normalisation and the sign for a negative order to the series of `P_n^|m|`.
fn finish(series: &Jet, n: usize, m: i64, norm: Option<f64>) -> Vec<f64> {
    let am = m.unsigned_abs() as usize;
    if am > n {
        return vec![0.0; series.0.len()];
    }
    let ln_r = ln_ratio(n, am);
    let mut factor = 1.0;
    match norm {
        Some(denom) => {
            // sqrt((2n + 1) (n - m)! / (denom (n + m)!)), with the sign (-1)^m for a negative order
            factor *= (((2 * n + 1) as f64).ln() - ln_r - denom.ln())
                .mul_add(0.5, 0.0)
                .exp();
            if m < 0 && am % 2 == 1 {
                factor = -factor;
            }
        }
        None => {
            if m < 0 {
                let sign = if am % 2 == 1 { -1.0 } else { 1.0 };
                factor = sign * (-ln_r).exp();
            }
        }
    }
    series.scale(factor).derivatives()
}

/// `P_n^m(z)` and its derivatives up to `diff_n` (`scipy.special.assoc_legendre_p`).
#[must_use]
pub fn assoc_legendre_p(
    n: u32,
    m: i32,
    z: f64,
    branch_cut: BranchCut,
    norm: bool,
    diff_n: usize,
) -> Vec<f64> {
    let (n, am) = (n as usize, m.unsigned_abs() as usize);
    let zj = Jet::variable(z, diff_n);
    let degrees = assoc_degrees(n, am, &zj, branch_cut);
    finish(&degrees[n], n, i64::from(m), norm.then_some(2.0))
}

/// All `P_k^j(z)` for `k = 0..=n` and `j = -m..=m` with derivatives: `result[derivative][k][j]`, the orders laid out as
/// `0, 1, .., m, -m, .., -1` (`scipy.special.assoc_legendre_p_all`).
#[must_use]
pub fn assoc_legendre_p_all(
    n: u32,
    m: u32,
    z: f64,
    branch_cut: BranchCut,
    norm: bool,
    diff_n: usize,
) -> Vec<Vec<Vec<f64>>> {
    let zj = Jet::variable(z, diff_n);
    layout_all(
        n as usize,
        m as usize,
        diff_n,
        |am| assoc_degrees(n as usize, am, &zj, branch_cut),
        norm.then_some(2.0),
    )
}

fn layout_all(
    n: usize,
    m: usize,
    diff_n: usize,
    degrees_for: impl Fn(usize) -> Vec<Jet>,
    norm: Option<f64>,
) -> Vec<Vec<Vec<f64>>> {
    let mut out = vec![vec![vec![0.0; 2 * m + 1]; n + 1]; diff_n + 1];
    for am in 0..=m {
        let degrees = degrees_for(am);
        for k in 0..=n {
            let pos = finish(&degrees[k], k, am as i64, norm);
            for (d, v) in pos.iter().enumerate() {
                out[d][k][am] = *v;
            }
            if am > 0 {
                let neg = finish(&degrees[k], k, -(am as i64), norm);
                for (d, v) in neg.iter().enumerate() {
                    out[d][k][2 * m + 1 - am] = *v;
                }
            }
        }
    }
    out
}

/// The degrees as series in `theta`, with `z = cos(theta)` and `(1 - z^2)^(m/2) = sin(theta)^m`.
fn sph_degrees(nmax: usize, m: usize, theta: f64, diff_n: usize) -> Vec<Jet> {
    let (sin, cos) = sin_cos_jets(theta, diff_n);
    let mut seed = Jet::constant(1.0, diff_n);
    for _ in 0..m {
        seed = seed.mul(&sin);
    }
    let sign = if m % 2 == 1 { -1.0 } else { 1.0 };
    let seed = seed.scale(sign * double_factorial_odd(m));
    recur_degrees(nmax, m, &cos, &seed)
}

/// `sqrt((2n + 1) (n - m)! / (4 pi (n + m)!))`-normalised `P_n^m(cos theta)` and its derivatives in `theta`
/// (`scipy.special.sph_legendre_p`).
#[must_use]
pub fn sph_legendre_p(n: u32, m: i32, theta: f64, diff_n: usize) -> Vec<f64> {
    let (n, am) = (n as usize, m.unsigned_abs() as usize);
    let degrees = sph_degrees(n, am, theta, diff_n);
    finish(&degrees[n], n, i64::from(m), Some(4.0 * PI))
}

/// All spherical Legendre functions for `k = 0..=n`, `j = -m..=m` with derivatives: `result[derivative][k][j]`
/// (`scipy.special.sph_legendre_p_all`).
#[must_use]
pub fn sph_legendre_p_all(n: u32, m: u32, theta: f64, diff_n: usize) -> Vec<Vec<Vec<f64>>> {
    layout_all(
        n as usize,
        m as usize,
        diff_n,
        |am| sph_degrees(n as usize, am, theta, diff_n),
        Some(4.0 * PI),
    )
}

/// `assoc_laguerre(x, n, k)`: the generalised Laguerre polynomial `L_n^(k)(x)`.
#[must_use]
pub fn assoc_laguerre(x: f64, n: f64, k: f64) -> f64 {
    eval_genlaguerre(n, k, x)
}

/// `lqmn(m, n, z)`: the associated Legendre functions of the second kind `Q_j^k(x)` and their derivatives for `k = 0..=m` and
/// `j = 0..=n`, as `(values, derivatives)` with the order `k` indexing the rows. For `|x| < 1` these are Ferrers functions
/// (with the factor `(-1)^k`); for `|x| > 1` they are `(x^2 - 1)^(k/2) d^k Q_j / dx^k`.
#[must_use]
pub fn lqmn(m: usize, n: usize, x: f64) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let (q0, dq0) = super::ortho::lqn(n, x);
    let inside = x.abs() < 1.0;
    let w = if inside {
        (1.0 - x * x).sqrt()
    } else {
        (x * x - 1.0).sqrt()
    };
    // rows 0..=m+1 of Q^k_j, from Q^0, Q^1 = -+ w Q' and the recurrence in the order
    let mut rows: Vec<Vec<f64>> = vec![
        q0.clone(),
        dq0.iter()
            .map(|d| if inside { -w * d } else { w * d })
            .collect(),
    ];
    for k in 0..m {
        let next: Vec<f64> = (0..=n)
            .map(|j| {
                let c = (j as f64 - k as f64) * (j as f64 + k as f64 + 1.0);
                let lead = -2.0 * (k as f64 + 1.0) * x / w * rows[k + 1][j];
                if inside {
                    lead - c * rows[k][j]
                } else {
                    lead + c * rows[k][j]
                }
            })
            .collect();
        rows.push(next);
    }
    let derivs: Vec<Vec<f64>> = (0..=m)
        .map(|k| {
            (0..=n)
                .map(|j| {
                    let t = rows[k + 1][j] + k as f64 * x * rows[k][j] / w;
                    if inside { -t / w } else { t / w }
                })
                .collect()
        })
        .collect();
    rows.truncate(m + 1);
    (rows, derivs)
}
