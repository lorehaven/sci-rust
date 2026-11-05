//! `scipy.integrate.cubature`: adaptive multidimensional integration by repeated bisection of the hyperrectangle with the largest
//! error, using a product of Gauss-Kronrod rules or the Genz-Malik rule.

#![allow(clippy::cast_precision_loss, clippy::needless_range_loop)]

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use super::gk_nodes::{WG15, WG21, WGK15, WGK21, XGK15, XGK21};
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// The rule applied on each subregion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CubatureRule {
    /// A product of 15-point Gauss-Kronrod rules.
    Gk15,
    /// A product of 21-point Gauss-Kronrod rules (the default).
    Gk21,
    /// The degree-7 Genz-Malik rule (two or more dimensions).
    GenzMalik,
}

/// The outcome of [`cubature`].
#[derive(Clone, Debug, PartialEq)]
pub struct CubatureResult {
    /// The estimate of the integral.
    pub estimate: f64,
    /// The estimate of the absolute error.
    pub error: f64,
    /// `"converged"` or `"not_converged"`.
    pub status: &'static str,
    /// The number of subdivisions made.
    pub subdivisions: usize,
}

struct Region {
    est: f64,
    err: f64,
    a: Vec<f64>,
    b: Vec<f64>,
}

impl PartialEq for Region {
    fn eq(&self, other: &Self) -> bool {
        self.err == other.err
    }
}
impl Eq for Region {}
impl PartialOrd for Region {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Region {
    fn cmp(&self, other: &Self) -> Ordering {
        self.err.abs().total_cmp(&other.err.abs())
    }
}

/// The nodes (as points of `[-1, 1]^d`), weights and the lower-order nodes and weights of a rule.
struct Rule {
    nodes: Vec<Vec<f64>>,
    weights: Vec<f64>,
    lower_nodes: Vec<Vec<f64>>,
    lower_weights: Vec<f64>,
}

fn gk_1d(rule: CubatureRule) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let (x, w, g): (&[f64], &[f64], &[f64]) = if rule == CubatureRule::Gk15 {
        (&XGK15, &WGK15, &WG15)
    } else {
        (&XGK21, &WGK21, &WG21)
    };
    let n = x.len();
    let (mut nodes, mut weights, mut ln, mut lw) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    // descending from the largest node, mirrored to the negative side; the centre once
    for i in 0..n {
        nodes.push(x[i]);
        weights.push(w[i]);
        if g[i] != 0.0 {
            ln.push(x[i]);
            lw.push(g[i]);
        }
    }
    for i in (0..n).rev() {
        if x[i] != 0.0 {
            nodes.push(-x[i]);
            weights.push(w[i]);
            if g[i] != 0.0 {
                ln.push(-x[i]);
                lw.push(g[i]);
            }
        }
    }
    (nodes, weights, ln, lw)
}

fn product_rule(rule: CubatureRule, ndim: usize) -> Rule {
    let (n1, w1, ln1, lw1) = gk_1d(rule);
    let cart = |nodes: &[f64], weights: &[f64]| -> (Vec<Vec<f64>>, Vec<f64>) {
        let mut pts: Vec<Vec<f64>> = vec![Vec::new()];
        let mut ws: Vec<f64> = vec![1.0];
        for _ in 0..ndim {
            let mut np = Vec::with_capacity(pts.len() * nodes.len());
            let mut nw = Vec::with_capacity(pts.len() * nodes.len());
            for (p, w) in pts.iter().zip(&ws) {
                for (x, wx) in nodes.iter().zip(weights) {
                    let mut q = p.clone();
                    q.push(*x);
                    np.push(q);
                    nw.push(w * wx);
                }
            }
            pts = np;
            ws = nw;
        }
        (pts, ws)
    };
    let (nodes, weights) = cart(&n1, &w1);
    let (lower_nodes, lower_weights) = cart(&ln1, &lw1);
    Rule {
        nodes,
        weights,
        lower_nodes,
        lower_weights,
    }
}

fn distinct_permutations(items: &[f64]) -> Vec<Vec<f64>> {
    let mut v: Vec<f64> = items.to_vec();
    v.sort_by(f64::total_cmp);
    let mut out = vec![v.clone()];
    loop {
        let n = v.len();
        let Some(i) = (0..n.saturating_sub(1)).rev().find(|&i| v[i] < v[i + 1]) else {
            break;
        };
        let j = (i + 1..n).rev().find(|&j| v[i] < v[j]).unwrap_or(i + 1);
        v.swap(i, j);
        v[i + 1..].reverse();
        out.push(v.clone());
    }
    out
}

fn genz_malik(ndim: usize) -> Rule {
    let (l2, l3, l4, l5) = (
        (9.0_f64 / 70.0).sqrt(),
        (9.0_f64 / 10.0).sqrt(),
        (9.0_f64 / 10.0).sqrt(),
        (9.0_f64 / 19.0).sqrt(),
    );
    let d = ndim as f64;
    let pad = |head: &[f64]| -> Vec<f64> {
        let mut v = head.to_vec();
        v.resize(ndim, 0.0);
        v
    };
    let mut lower: Vec<Vec<f64>> = vec![vec![0.0; ndim]];
    for lam in [l2, -l2, l3, -l3] {
        lower.extend(distinct_permutations(&pad(&[lam])));
    }
    for (a, b) in [(l4, l4), (l4, -l4), (-l4, -l4)] {
        lower.extend(distinct_permutations(&pad(&[a, b])));
    }
    let mut nodes = lower.clone();
    // all sign patterns of l5, last coordinate varying fastest
    for mask in 0..(1usize << ndim) {
        nodes.push(
            (0..ndim)
                .map(|k| {
                    if (mask >> (ndim - 1 - k)) & 1 == 0 {
                        l5
                    } else {
                        -l5
                    }
                })
                .collect(),
        );
    }
    let two = 2.0_f64.powi(ndim as i32);
    let w1 = two * (12824.0 - 9120.0 * d + 400.0 * d * d) / 19683.0;
    let w2 = two * 980.0 / 6561.0;
    let w3 = two * (1820.0 - 400.0 * d) / 19683.0;
    let w4 = two * 200.0 / 19683.0;
    let w5 = 6859.0 / 19683.0;
    let mut weights = vec![w1];
    weights.extend(vec![w2; 2 * ndim]);
    weights.extend(vec![w3; 2 * ndim]);
    weights.extend(vec![w4; 2 * (ndim - 1) * ndim]);
    weights.extend(vec![w5; 1 << ndim]);
    let l1 = two * (729.0 - 950.0 * d + 50.0 * d * d) / 729.0;
    let l2w = two * 245.0 / 486.0;
    let l3w = two * (265.0 - 100.0 * d) / 1458.0;
    let l4w = two * 25.0 / 729.0;
    let mut lower_weights = vec![l1];
    lower_weights.extend(vec![l2w; 2 * ndim]);
    lower_weights.extend(vec![l3w; 2 * ndim]);
    lower_weights.extend(vec![l4w; 2 * (ndim - 1) * ndim]);
    Rule {
        nodes,
        weights,
        lower_nodes: lower,
        lower_weights,
    }
}

impl Rule {
    fn sum(
        nodes: &[Vec<f64>],
        weights: &[f64],
        a: &[f64],
        b: &[f64],
        f: &dyn Fn(&[f64]) -> f64,
    ) -> f64 {
        let d = a.len();
        let scale: f64 = (0..d).map(|i| b[i] - a[i]).product::<f64>() / 2.0_f64.powi(d as i32);
        let mut point = vec![0.0; d];
        let mut total = 0.0;
        for (node, w) in nodes.iter().zip(weights) {
            for i in 0..d {
                point[i] = (node[i] + 1.0) * ((b[i] - a[i]) * 0.5) + a[i];
            }
            total += w * scale * f(&point);
        }
        total
    }

    fn estimate(&self, a: &[f64], b: &[f64], f: &dyn Fn(&[f64]) -> f64) -> f64 {
        Self::sum(&self.nodes, &self.weights, a, b, f)
    }

    fn error(&self, a: &[f64], b: &[f64], f: &dyn Fn(&[f64]) -> f64) -> f64 {
        let hi = Self::sum(&self.nodes, &self.weights, a, b, f);
        let lo = Self::sum(&self.lower_nodes, &self.lower_weights, a, b, f);
        // SciPy forms the difference of the two weighted sums in a single pass; the order of summation differs only in rounding
        (hi - lo).abs()
    }
}

fn split(a: &[f64], b: &[f64], at: Option<&[f64]>) -> Vec<(Vec<f64>, Vec<f64>)> {
    let d = a.len();
    let mid: Vec<f64> = at.map_or_else(
        || (0..d).map(|i| (a[i] + b[i]) / 2.0).collect(),
        <[f64]>::to_vec,
    );
    let mut out = Vec::with_capacity(1 << d);
    for mask in 0..(1usize << d) {
        let mut lo = vec![0.0; d];
        let mut hi = vec![0.0; d];
        for i in 0..d {
            if (mask >> (d - 1 - i)) & 1 == 0 {
                lo[i] = a[i];
                hi[i] = mid[i];
            } else {
                lo[i] = mid[i];
                hi[i] = b[i];
            }
        }
        out.push((lo, hi));
    }
    out
}

type ScalarFn<'a> = Box<dyn Fn(&[f64]) -> f64 + 'a>;

/// `scipy.integrate.cubature(f, a, b, rule=, rtol=, atol=, max_subdivisions=, points=)` for a scalar integrand `f(x)` of the
/// point `x`. Limits may be infinite (mapped to finite ones as SciPy does); `points` are locations where the integrand is
/// troublesome, which become corners of the initial subregions.
///
/// # Errors
/// `ValueError` for empty or mismatched limits, or the Genz-Malik rule in one dimension.
///
/// SciPy 1.18.1 returns infinite estimates for a lower limit of `-inf` with a finite upper limit; here the integral is returned.
#[allow(clippy::too_many_arguments)]
pub fn cubature(
    f: &dyn Fn(&[f64]) -> f64,
    a: &[f64],
    b: &[f64],
    rule: CubatureRule,
    rtol: f64,
    atol: f64,
    max_subdivisions: Option<usize>,
    points: &[Vec<f64>],
) -> Result<CubatureResult> {
    let ndim = a.len();
    if ndim == 0 || b.len() != ndim {
        return Err(value_error(
            "`a` and `b` must be nonempty 1D arrays of equal length",
        ));
    }
    if rule == CubatureRule::GenzMalik && ndim < 2 {
        return Err(value_error(
            "Genz-Malik cubature is only defined for ndim >= 2",
        ));
    }
    let max_sub = max_subdivisions.unwrap_or(usize::MAX);
    let mut sign = 1.0;
    let (mut lo, mut hi) = (a.to_vec(), b.to_vec());
    for i in 0..ndim {
        if lo[i] > hi[i] {
            std::mem::swap(&mut lo[i], &mut hi[i]);
            sign = -sign;
        }
    }
    // infinite limits: (-inf, inf) -> (-1, 1) by x = (1 - |t|) / t; semi-infinite -> (0, 1) by x = start + (1 - t) / t
    let double: Vec<bool> = (0..ndim)
        .map(|i| lo[i] == f64::NEG_INFINITY && hi[i] == f64::INFINITY)
        .collect();
    let semi: Vec<bool> = (0..ndim)
        .map(|i| {
            (lo[i] != f64::NEG_INFINITY && hi[i] == f64::INFINITY)
                || (lo[i] == f64::NEG_INFINITY && hi[i] != f64::INFINITY)
        })
        .collect();
    let any_inf = double.iter().chain(&semi).any(|&x| x);
    let mut start = lo.clone();
    let mut pts: Vec<Vec<f64>> = points.to_vec();
    let transformed: ScalarFn<'_>;
    if any_inf {
        for i in 0..ndim {
            if semi[i] && lo[i] == f64::NEG_INFINITY {
                // t = -x reduces it to (-hi, inf)
                start[i] = -hi[i];
            }
        }
        let flipped: Vec<bool> = (0..ndim)
            .map(|i| semi[i] && lo[i] == f64::NEG_INFINITY)
            .collect();
        let (st, dbl, sm) = (start.clone(), double.clone(), semi.clone());
        let st_points = start.clone();
        transformed = Box::new(move |t: &[f64]| {
            let mut x = t.to_vec();
            let mut jac = 1.0;
            for i in 0..t.len() {
                if dbl[i] {
                    x[i] = (1.0 - t[i].abs()) / t[i];
                    jac *= 1.0 / (t[i] * t[i]);
                } else if sm[i] {
                    x[i] = st[i] + (1.0 - t[i]) / t[i];
                    if flipped[i] {
                        x[i] = -x[i];
                    }
                    jac *= 1.0 / (t[i] * t[i]);
                }
            }
            f(&x) * jac
        });
        for i in 0..ndim {
            if double[i] {
                lo[i] = -1.0;
                hi[i] = 1.0;
            } else if semi[i] {
                lo[i] = 0.0;
                hi[i] = 1.0;
            }
        }
        // the transformed origin is problematic
        pts = pts
            .iter()
            .map(|p| {
                (0..ndim)
                    .map(|i| {
                        if double[i] {
                            if p[i] == 0.0 {
                                f64::INFINITY
                            } else {
                                1.0 / (p[i] + p[i].signum())
                            }
                        } else if semi[i] {
                            1.0 / (p[i] - st_points[i] + 1.0)
                        } else {
                            p[i]
                        }
                    })
                    .collect()
            })
            .collect();
        pts.push(vec![0.0; ndim]);
    } else {
        transformed = Box::new(f);
    }
    let rules = if rule == CubatureRule::GenzMalik {
        genz_malik(ndim)
    } else {
        product_rule(rule, ndim)
    };
    let g: &dyn Fn(&[f64]) -> f64 = &*transformed;
    // initial regions, split at the points that lie strictly inside
    let mut initial: Vec<(Vec<f64>, Vec<f64>)> = vec![(lo.clone(), hi.clone())];
    for p in &pts {
        if p.iter().any(|v| v.is_infinite()) {
            continue;
        }
        let mut next = Vec::new();
        for (ak, bk) in initial {
            let strictly =
                !(p == &ak || p == &bk) && (0..ndim).all(|i| ak[i] <= p[i] && p[i] <= bk[i]);
            if strictly {
                for (l, r) in split(&ak, &bk, Some(p)) {
                    if (0..ndim).any(|i| l[i] == r[i]) {
                        continue;
                    }
                    next.push((l, r));
                }
            } else {
                next.push((ak, bk));
            }
        }
        initial = next;
    }
    let mut heap: BinaryHeap<Region> = BinaryHeap::new();
    let (mut est, mut err) = (0.0, 0.0);
    for (ak, bk) in initial {
        let e = rules.estimate(&ak, &bk, g);
        let er = rules.error(&ak, &bk, g);
        est += e;
        err += er;
        heap.push(Region {
            est: e,
            err: er,
            a: ak,
            b: bk,
        });
    }
    let mut subdivisions = 0usize;
    let mut success = true;
    while err > atol + rtol * est.abs() {
        let Some(top) = heap.pop() else { break };
        est -= top.est;
        err -= top.err;
        for (ak, bk) in split(&top.a, &top.b, None) {
            let e = rules.estimate(&ak, &bk, g);
            let er = rules.error(&ak, &bk, g);
            est += e;
            err += er;
            heap.push(Region {
                est: e,
                err: er,
                a: ak,
                b: bk,
            });
        }
        subdivisions += 1;
        if subdivisions >= max_sub {
            success = false;
            break;
        }
    }
    Ok(CubatureResult {
        estimate: sign * est,
        error: err,
        status: if success {
            "converged"
        } else {
            "not_converged"
        },
        subdivisions,
    })
}

/// The result of [`qmc_quad`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QmcQuadResult {
    /// The estimate of the integral.
    pub integral: f64,
    /// The standard error of the estimate.
    pub standard_error: f64,
}

/// `scipy.integrate.qmc_quad(func, a, b, n_estimates=, n_points=, qrng=)`: a quasi-Monte Carlo estimate of the integral of `func`
/// (called with the `d x n_points` array of points, one row per coordinate, returning `n_points` values) over a box, as the mean
/// of `n_estimates` independently scrambled estimates. `qrng` is the first engine; later ones are rebuilt from generators spawned
/// from its generator, as SciPy does.
///
/// # Errors
/// `ValueError` for mismatched limits or an engine of the wrong dimension.
pub fn qmc_quad<E: crate::stats::QuadEngine>(
    func: &dyn Fn(&[Vec<f64>]) -> Vec<f64>,
    a: &[f64],
    b: &[f64],
    n_estimates: usize,
    n_points: usize,
    mut qrng: E,
) -> Result<QmcQuadResult> {
    let d = a.len();
    if d == 0 || b.len() != d || qrng.dim() != d {
        return Err(value_error(
            "`a`, `b` and the engine must have the same dimension",
        ));
    }
    if n_estimates < 2 {
        return Err(value_error("`n_estimates` must be at least 2"));
    }
    if (0..d).any(|i| a[i] == b[i]) {
        return Ok(QmcQuadResult {
            integral: 0.0,
            standard_error: 0.0,
        });
    }
    let mut lo = a.to_vec();
    let mut hi = b.to_vec();
    let mut sign = 1.0;
    for i in 0..d {
        if hi[i] < lo[i] {
            std::mem::swap(&mut lo[i], &mut hi[i]);
            sign = -sign;
        }
    }
    let area: f64 = (0..d).map(|i| hi[i] - lo[i]).product();
    let d_a = area / n_points as f64;
    let rngs = qrng.spawn_rngs(n_estimates)?;
    let mut estimates = Vec::with_capacity(n_estimates);
    for i in 0..n_estimates {
        let sample = qrng.random(n_points)?;
        let x: Vec<Vec<f64>> = (0..d)
            .map(|k| {
                sample
                    .iter()
                    .map(|row| row[k] * (hi[k] - lo[k]) + lo[k])
                    .collect()
            })
            .collect();
        estimates.push(func(&x).iter().map(|v| v * d_a).sum::<f64>());
        qrng = qrng.rebuild(rngs[i].clone())?;
    }
    let n = n_estimates as f64;
    let mean = estimates.iter().sum::<f64>() / n;
    let std = (estimates.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
    Ok(QmcQuadResult {
        integral: mean * sign,
        standard_error: std / n.sqrt(),
    })
}

/// The orders for which [`lebedev_rule`] has a rule.
pub const LEBEDEV_ORDERS: [usize; 32] = [
    3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 35, 41, 47, 53, 59, 65, 71, 77, 83, 89,
    95, 101, 107, 113, 119, 125, 131,
];

/// `scipy.integrate.lebedev_rule(n)`: the points `(x, y, z)` on the unit sphere and the weights (summing to `4 pi`) of the Lebedev
/// quadrature that integrates spherical harmonics up to order `n` exactly.
///
/// # Errors
/// `NotImplementedError`-style `ValueError` unless `n` is one of [`LEBEDEV_ORDERS`].
pub fn lebedev_rule(n: usize) -> Result<(Vec<[f64; 3]>, Vec<f64>)> {
    use super::lebedev_data::{DEGREES, ORBITS, PATTERNS};
    let Some(k) = LEBEDEV_ORDERS.iter().position(|&o| o == n) else {
        return Err(value_error(format!(
            "Order n={n} not available. Available orders are {LEBEDEV_ORDERS:?}."
        )));
    };
    let _ = DEGREES[k];
    let mut points = Vec::with_capacity(DEGREES[k]);
    let mut weights = Vec::with_capacity(DEGREES[k]);
    for &(t, a, b, v) in ORBITS[k] {
        let (p0, p1, p2) = match t {
            1 => (1.0, 0.0, 0.0),
            2 => (0.5_f64.sqrt(), 0.0, 0.0),
            3 => ((1.0_f64 / 3.0).sqrt(), 0.0, 0.0),
            4 => (a, (1.0 - 2.0 * a * a).sqrt(), 0.0),
            5 => (a, (1.0 - a * a).sqrt(), 0.0),
            _ => (a, b, (1.0 - a * a - b * b).sqrt()),
        };
        let vals = [p0, p1, p2];
        for pat in PATTERNS[usize::from(t) - 1] {
            let coord = |c: (i8, u8)| {
                if c.0 == 0 {
                    0.0
                } else {
                    f64::from(c.0) * vals[usize::from(c.1)]
                }
            };
            points.push([coord(pat[0]), coord(pat[1]), coord(pat[2])]);
            weights.push(4.0 * std::f64::consts::PI * v);
        }
    }
    Ok((points, weights))
}
