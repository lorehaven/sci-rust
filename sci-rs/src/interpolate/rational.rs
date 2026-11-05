//! Barycentric rational interpolation (`FloaterHormannInterpolator`, `AAA`), the legacy `Rbf`, and `insert` (knot insertion).

#![allow(clippy::needless_range_loop)]

use num_rs::ndarray::NdArray;

use super::fitpack::Tck;
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// A rational function in barycentric form: `r(z) = sum(w_j f_j / (z - z_j)) / sum(w_j / (z - z_j))`.
#[derive(Clone, Debug, PartialEq)]
pub struct BarycentricRational {
    /// The support points.
    pub support_points: Vec<f64>,
    /// The values at the support points.
    pub support_values: Vec<f64>,
    /// The weights.
    pub weights: Vec<f64>,
}

impl BarycentricRational {
    /// The value at `z`, interpolating at the support points.
    #[must_use]
    pub fn eval(&self, z: f64) -> f64 {
        if z.is_nan() {
            return f64::NAN;
        }
        if z.is_infinite() {
            let num: f64 = self
                .weights
                .iter()
                .zip(&self.support_values)
                .map(|(w, f)| w * f)
                .sum();
            return num / self.weights.iter().sum::<f64>();
        }
        if let Some(j) = self.support_points.iter().position(|p| *p == z) {
            return self.support_values[j];
        }
        let (mut num, mut den) = (0.0, 0.0);
        for ((p, f), w) in self
            .support_points
            .iter()
            .zip(&self.support_values)
            .zip(&self.weights)
        {
            let cj = 1.0 / (z - p);
            num += cj * (w * f);
            den += cj * w;
        }
        num / den
    }

    /// The values at every `z`.
    #[must_use]
    pub fn eval_all(&self, z: &[f64]) -> Vec<f64> {
        z.iter().map(|&v| self.eval(v)).collect()
    }
}

/// The finite data, sorted by `x` with repeated abscissae dropped (as `numpy.unique` does).
fn clean(x: &[f64], y: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
    if x.len() != y.len() {
        return Err(value_error("`x` and `y` must have the same size."));
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(value_error("`x` must be finite."));
    }
    let mut pairs: Vec<(f64, f64)> = x
        .iter()
        .zip(y)
        .filter(|(_, f)| f.is_finite())
        .map(|(a, b)| (*a, *b))
        .collect();
    pairs.sort_by(|p, q| p.0.total_cmp(&q.0));
    pairs.dedup_by(|b, a| a.0 == b.0);
    Ok((
        pairs.iter().map(|p| p.0).collect(),
        pairs.iter().map(|p| p.1).collect(),
    ))
}

/// `scipy.interpolate.FloaterHormannInterpolator(points, values, d=3)`.
///
/// # Errors
/// `ValueError` for mismatched sizes, non-finite points, or `d` not below the number of points.
pub fn floater_hormann(points: &[f64], values: &[f64], d: usize) -> Result<BarycentricRational> {
    let (z, f) = clean(points, values)?;
    let n = z.len();
    if d >= n {
        return Err(value_error("`d` must satisfy 0 <= d < n"));
    }
    let mut w = vec![0.0; n];
    for k in 0..n {
        for i in k.saturating_sub(d)..(k + 1).min(n - d) {
            let prod: f64 = (i..=i + d)
                .filter(|&j| j != k)
                .map(|j| (z[k] - z[j]).abs())
                .product();
            w[k] += 1.0 / prod;
        }
    }
    for (k, wk) in w.iter_mut().enumerate() {
        // (-1)^(k - d)
        if (k as i64 - d as i64) % 2 != 0 {
            *wk = -*wk;
        }
    }
    Ok(BarycentricRational {
        support_points: z,
        support_values: f,
        weights: w,
    })
}

/// The result of [`aaa`]: the approximant and the maximum error after each added support point.
#[derive(Clone, Debug, PartialEq)]
pub struct Aaa {
    /// The rational approximant.
    pub rational: BarycentricRational,
    /// The error at each step.
    pub errors: Vec<f64>,
}

fn dense(rows: &[Vec<f64>], cols: usize) -> Result<NdArray<f64>> {
    NdArray::from_vec(
        rows.iter()
            .flat_map(|r| r[..cols].iter().copied())
            .collect(),
        &[rows.len(), cols],
    )
}

/// `scipy.interpolate.AAA(x, y, rtol, max_terms, clean_up=False)`: the AAA algorithm for real data, without the removal of
/// Froissart doublets.
///
/// # Errors
/// `ValueError` for bad data or `max_terms` below one.
pub fn aaa(x: &[f64], y: &[f64], rtol: Option<f64>, max_terms: usize) -> Result<Aaa> {
    if max_terms < 1 {
        return Err(value_error(
            "`max_terms` must be an integer value greater than or equal to one.",
        ));
    }
    let (z, f) = clean(x, y)?;
    let m_pts = z.len();
    let rtol = rtol.unwrap_or_else(|| f64::EPSILON.powf(0.75));
    let atol = rtol * f.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
    let mut mask = vec![true; m_pts];
    let (mut zj, mut fj): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
    let mut cauchy: Vec<Vec<f64>> = vec![Vec::new(); m_pts];
    let mut loewner: Vec<Vec<f64>> = vec![Vec::new(); m_pts];
    let mean = f.iter().sum::<f64>() / m_pts as f64;
    let mut r = vec![mean; m_pts];
    let mut errors = Vec::new();
    let mut ill = false;
    let ill_tol = 1.0 / (3.0 * f64::EPSILON);
    let mut wj: Vec<f64> = Vec::new();
    for m in 0..max_terms {
        // the next support point: the largest error among the unused points
        let jj = (0..m_pts)
            .filter(|&i| mask[i])
            .max_by(|&a, &b| {
                (f[a] - r[a])
                    .abs()
                    .total_cmp(&(f[b] - r[b]).abs())
                    .then(b.cmp(&a))
            })
            .ok_or_else(|| value_error("no points left"))?;
        zj.push(z[jj]);
        fj.push(f[jj]);
        for i in 0..m_pts {
            let c = 1.0 / (z[i] - z[jj]);
            cauchy[i].push(c);
            loewner[i].push((f[i] - f[jj]) * c);
        }
        mask[jj] = false;
        let rows: Vec<usize> = (0..m_pts).filter(|&i| mask[i]).collect();
        let sub = |scale: Option<&[f64]>| -> Vec<Vec<f64>> {
            rows.iter()
                .map(|&i| {
                    (0..=m)
                        .map(|j| loewner[i][j] / scale.map_or(1.0, |s| s[j]))
                        .collect()
                })
                .collect()
        };
        if rows.len() > m {
            let mut col_norm: Option<Vec<f64>> = None;
            let mut svd = crate::linalg::svd(&dense(&sub(None), m + 1)?, false, true)?;
            if !ill {
                let s = svd.s.to_vec();
                if s[0] / s[s.len() - 1] > ill_tol {
                    ill = true;
                }
            }
            if ill {
                let cn: Vec<f64> = (0..=m)
                    .map(|j| {
                        rows.iter()
                            .map(|&i| loewner[i][j].powi(2))
                            .sum::<f64>()
                            .sqrt()
                    })
                    .collect();
                svd = crate::linalg::svd(&dense(&sub(Some(&cn)), m + 1)?, false, true)?;
                col_norm = Some(cn);
            }
            let s = svd.s.to_vec();
            let vh = svd
                .vh
                .ok_or_else(|| value_error("no singular vectors"))?
                .to_vec();
            let smin = s.iter().copied().fold(f64::INFINITY, f64::min);
            let picked: Vec<usize> = (0..s.len()).filter(|&i| s[i] == smin).collect();
            wj = (0..=m)
                .map(|j| {
                    picked.iter().map(|&i| vh[i * (m + 1) + j]).sum::<f64>()
                        / (picked.len() as f64).sqrt()
                })
                .collect();
            if let Some(cn) = col_norm {
                for (w, c) in wj.iter_mut().zip(&cn) {
                    *w /= c;
                }
            }
        } else {
            // fewer rows than columns: a null-space vector
            let a = dense(&sub(None), m + 1)?;
            let svd = crate::linalg::svd(&a, true, true)?;
            let s = svd.s.to_vec();
            let vh = svd
                .vh
                .ok_or_else(|| value_error("no singular vectors"))?
                .to_vec();
            let tol = s.iter().copied().fold(0.0, f64::max)
                * f64::EPSILON
                * (rows.len().max(m + 1)) as f64;
            let num = s.iter().filter(|v| **v > tol).count();
            let nm = m + 1 - num;
            wj = (0..=m)
                .map(|j| (num..=m).map(|i| vh[i * (m + 1) + j]).sum::<f64>() / (nm as f64).sqrt())
                .collect();
        }
        // the rational approximant on all points
        let keep: Vec<usize> = (0..=m).filter(|&j| wj[j] != 0.0).collect();
        for i in 0..m_pts {
            let num: f64 = keep.iter().map(|&j| cauchy[i][j] * (wj[j] * fj[j])).sum();
            let den: f64 = keep.iter().map(|&j| cauchy[i][j] * wj[j]).sum();
            r[i] = if den.is_infinite() || den.is_nan() {
                f[i]
            } else {
                num / den
            };
        }
        let max_error = (0..m_pts).map(|i| (f[i] - r[i]).abs()).fold(0.0, f64::max);
        errors.push(max_error);
        if max_error <= atol {
            break;
        }
    }
    let keep: Vec<usize> = (0..wj.len()).filter(|&j| wj[j] != 0.0).collect();
    Ok(Aaa {
        rational: BarycentricRational {
            support_points: keep.iter().map(|&j| zj[j]).collect(),
            support_values: keep.iter().map(|&j| fj[j]).collect(),
            weights: keep.iter().map(|&j| wj[j]).collect(),
        },
        errors,
    })
}

/// The radial function of [`Rbf`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum RbfFunction {
    /// `sqrt((r / eps)^2 + 1)` (the default).
    #[default]
    Multiquadric,
    /// `1 / sqrt((r / eps)^2 + 1)`.
    Inverse,
    /// `exp(-(r / eps)^2)`.
    Gaussian,
    /// `r`.
    Linear,
    /// `r^3`.
    Cubic,
    /// `r^5`.
    Quintic,
    /// `r^2 log(r)`.
    ThinPlate,
}

/// `scipy.interpolate.Rbf(*args, function, epsilon, smooth)` in its `1-D` mode (scalar values), with the Euclidean norm.
#[derive(Clone, Debug, PartialEq)]
pub struct Rbf {
    xi: Vec<Vec<f64>>,
    function: RbfFunction,
    /// The scale parameter (the default is the average distance between nodes of the bounding box).
    pub epsilon: f64,
    /// The interpolation weights.
    pub nodes: Vec<f64>,
}

impl Rbf {
    fn phi(function: RbfFunction, epsilon: f64, r: f64) -> f64 {
        match function {
            RbfFunction::Multiquadric => ((r / epsilon).powi(2) + 1.0).sqrt(),
            RbfFunction::Inverse => 1.0 / ((r / epsilon).powi(2) + 1.0).sqrt(),
            RbfFunction::Gaussian => (-(r / epsilon).powi(2)).exp(),
            RbfFunction::Linear => r,
            RbfFunction::Cubic => r.powi(3),
            RbfFunction::Quintic => r.powi(5),
            RbfFunction::ThinPlate => {
                if r == 0.0 {
                    0.0
                } else {
                    r * r * r.ln()
                }
            }
        }
    }

    fn dist(a: &[f64], b: &[f64]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f64>()
            .sqrt()
    }

    /// Fits the interpolant to `values` at the `points` (one row per point).
    ///
    /// # Errors
    /// `ValueError` for mismatched sizes; `LinAlgError` for a singular system.
    pub fn new(
        points: &[Vec<f64>],
        values: &[f64],
        function: RbfFunction,
        epsilon: Option<f64>,
        smooth: f64,
    ) -> Result<Self> {
        let n = points.len();
        if n == 0 || values.len() != n || points.iter().any(|p| p.len() != points[0].len()) {
            return Err(value_error("All arrays must be equal length."));
        }
        let dim = points[0].len();
        let epsilon = epsilon.unwrap_or_else(|| {
            let edges: Vec<f64> = (0..dim)
                .map(|d| {
                    let (lo, hi) = points
                        .iter()
                        .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), p| {
                            (l.min(p[d]), h.max(p[d]))
                        });
                    hi - lo
                })
                .filter(|e| *e != 0.0)
                .collect();
            (edges.iter().product::<f64>() / n as f64).powf(1.0 / edges.len() as f64)
        });
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                a[i * n + j] = Self::phi(function, epsilon, Self::dist(&points[i], &points[j]))
                    - if i == j { smooth } else { 0.0 };
            }
        }
        let nodes = crate::linalg::solve(
            &NdArray::from_vec(a, &[n, n])?,
            &NdArray::from_values(values.to_vec()),
            crate::linalg::AssumeA::General,
            false,
            false,
        )?
        .to_vec();
        Ok(Self {
            xi: points.to_vec(),
            function,
            epsilon,
            nodes,
        })
    }

    /// The interpolant at `x`.
    #[must_use]
    pub fn eval(&self, x: &[f64]) -> f64 {
        self.xi
            .iter()
            .zip(&self.nodes)
            .map(|(p, w)| Self::phi(self.function, self.epsilon, Self::dist(x, p)) * w)
            .sum()
    }
}

/// `scipy.interpolate.insert(x, tck, m)`: inserts the knot `x` `m` times.
///
/// # Errors
/// `ValueError` if `x` lies outside the base interval.
pub fn insert(x: f64, tck: &Tck, m: usize) -> Result<Tck> {
    let k = tck.k;
    let mut t = tck.t.clone();
    let n0 = t.len() - k - 1;
    let mut c: Vec<f64> = tck.c[..n0.min(tck.c.len())].to_vec();
    for _ in 0..m {
        let n = t.len() - k - 1;
        if x < t[k] || x > t[n] {
            return Err(value_error("Invalid input data"));
        }
        // t[l] <= x < t[l + 1]
        let l = t.partition_point(|v| *v <= x) - 1;
        let l = l.min(n - 1);
        let mut nc = Vec::with_capacity(n + 1);
        for i in 0..=n {
            if i + k <= l {
                nc.push(c[i]);
            } else if i > l {
                nc.push(c[i - 1]);
            } else {
                let a = if t[i + k] == t[i] {
                    0.0
                } else {
                    (x - t[i]) / (t[i + k] - t[i])
                };
                nc.push((1.0 - a) * c[i - 1] + a * c[i]);
            }
        }
        t.insert(l + 1, x);
        c = nc;
    }
    let mut padded = c;
    padded.resize(t.len(), 0.0);
    Ok(Tck { t, c: padded, k })
}
