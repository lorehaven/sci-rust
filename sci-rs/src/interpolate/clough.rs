//! `scipy.interpolate.CloughTocher2DInterpolator`: a C1 piecewise cubic interpolant on the Delaunay triangulation of
//! scattered points in the plane.
//!
//! The gradient at every vertex minimises the sum over the triangulation's edges of the integrated squared second
//! derivative of the cubic Hermite interpolant along the edge (SciPy iterates Gauss-Seidel to a tolerance; the
//! minimiser is solved for exactly here). Every triangle is split at its centroid into three cubics that are joined
//! with continuous gradient; on each outer edge the cross-boundary derivative, in the direction from the centroid of
//! the triangle towards the centroid of its neighbour (or towards the edge midpoint on the hull), is linear along the edge.

#![allow(clippy::needless_range_loop)]

use std::collections::HashMap;

use num_rs::ndarray::NdArray;

use crate::linalg::{AssumeA, lstsq, solve};
use crate::spatial::Delaunay;
use crate::{ErrorKind, NumError, Result};

fn value_error(m: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, m)
}

/// Monomials `x^a y^b` with `a + b <= 3`, in a fixed order.
const MON: [(i32, i32); 10] = [
    (0, 0),
    (1, 0),
    (0, 1),
    (2, 0),
    (1, 1),
    (0, 2),
    (3, 0),
    (2, 1),
    (1, 2),
    (0, 3),
];

fn mon(x: f64, y: f64) -> [f64; 10] {
    MON.map(|(a, b)| x.powi(a) * y.powi(b))
}

fn mon_dx(x: f64, y: f64) -> [f64; 10] {
    MON.map(|(a, b)| {
        if a > 0 {
            f64::from(a) * x.powi(a - 1) * y.powi(b)
        } else {
            0.0
        }
    })
}

fn mon_dy(x: f64, y: f64) -> [f64; 10] {
    MON.map(|(a, b)| {
        if b > 0 {
            f64::from(b) * x.powi(a) * y.powi(b - 1)
        } else {
            0.0
        }
    })
}

/// The Clough-Tocher interpolant of scalar data.
#[derive(Clone, Debug)]
pub struct CloughTocher2DInterpolator {
    tri: Delaunay,
    points: Vec<[f64; 2]>,
    /// The estimated gradients.
    pub grad: Vec<[f64; 2]>,
    /// Per triangle: the polynomial coefficients of its three sub-triangles in the reference frame.
    coeffs: Vec<[[f64; 10]; 3]>,
    fill_value: f64,
}

const REF: [[f64; 2]; 3] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
const CENTROID: [f64; 2] = [1.0 / 3.0, 1.0 / 3.0];

fn element(dirs: &[[f64; 2]; 3]) -> Result<Vec<Vec<f64>>> {
    // rows: constraints on the 30 coefficients; right-hand sides: 9 columns (f1..3, gx1, gy1, ...)
    let mut a: Vec<[f64; 30]> = Vec::new();
    let mut b: Vec<[f64; 9]> = Vec::new();
    let mut add = |cv: &[(usize, [f64; 10], f64)], rhs: [f64; 9]| {
        let mut row = [0.0; 30];
        for (k, v, s) in cv {
            for (i, x) in v.iter().enumerate() {
                row[10 * k + i] += s * x;
            }
        }
        a.push(row);
        b.push(rhs);
    };
    let unit = |i: usize| {
        let mut e = [0.0; 9];
        e[i] = 1.0;
        e
    };
    let comb = |terms: &[(usize, f64)]| {
        let mut e = [0.0; 9];
        for (i, c) in terms {
            e[*i] += c;
        }
        e
    };
    for k in 0..3 {
        for vi in [k, (k + 1) % 3] {
            let p = REF[vi];
            add(&[(k, mon(p[0], p[1]), 1.0)], unit(vi));
            add(&[(k, mon_dx(p[0], p[1]), 1.0)], unit(3 + 2 * vi));
            add(&[(k, mon_dy(p[0], p[1]), 1.0)], unit(4 + 2 * vi));
        }
    }
    for k in 0..3 {
        let (i, j) = (k, (k + 1) % 3);
        let d = [REF[j][0] - REF[i][0], REF[j][1] - REF[i][1]];
        let nd = dirs[k];
        for t in [0.25_f64, 0.5, 0.75] {
            let p = [REF[i][0] + t * d[0], REF[i][1] + t * d[1]];
            let (h00, h10, h01, h11) = (
                2.0 * t.powi(3) - 3.0 * t * t + 1.0,
                t.powi(3) - 2.0 * t * t + t,
                -2.0 * t.powi(3) + 3.0 * t * t,
                t.powi(3) - t * t,
            );
            let rv = comb(&[
                (i, h00),
                (3 + 2 * i, d[0] * h10),
                (4 + 2 * i, d[1] * h10),
                (j, h01),
                (3 + 2 * j, d[0] * h11),
                (4 + 2 * j, d[1] * h11),
            ]);
            add(&[(k, mon(p[0], p[1]), 1.0)], rv);
            let rn = comb(&[
                (3 + 2 * i, (1.0 - t) * nd[0]),
                (4 + 2 * i, (1.0 - t) * nd[1]),
                (3 + 2 * j, t * nd[0]),
                (4 + 2 * j, t * nd[1]),
            ]);
            let dx = mon_dx(p[0], p[1]);
            let dy = mon_dy(p[0], p[1]);
            let mut row = [0.0; 10];
            for m in 0..10 {
                row[m] = dx[m] * nd[0] + dy[m] * nd[1];
            }
            add(&[(k, row, 1.0)], rn);
        }
    }
    for k in 0..3 {
        let (a_sub, b_sub) = ((k + 2) % 3, k);
        let d = [CENTROID[0] - REF[k][0], CENTROID[1] - REF[k][1]];
        let nrm = [-d[1], d[0]];
        for t in [0.2_f64, 0.4, 0.6, 0.8] {
            let p = [REF[k][0] + t * d[0], REF[k][1] + t * d[1]];
            add(
                &[
                    (a_sub, mon(p[0], p[1]), 1.0),
                    (b_sub, mon(p[0], p[1]), -1.0),
                ],
                [0.0; 9],
            );
            let dx = mon_dx(p[0], p[1]);
            let dy = mon_dy(p[0], p[1]);
            let mut row = [0.0; 10];
            for m in 0..10 {
                row[m] = dx[m] * nrm[0] + dy[m] * nrm[1];
            }
            add(&[(a_sub, row, 1.0), (b_sub, row, -1.0)], [0.0; 9]);
        }
    }
    let rows = a.len();
    let amat = NdArray::from_vec(a.iter().flatten().copied().collect(), &[rows, 30])?;
    let bmat = NdArray::from_vec(b.iter().flatten().copied().collect(), &[rows, 9])?;
    let sol = lstsq(&amat, &bmat, None)?.solution.to_vec();
    Ok((0..30).map(|r| sol[r * 9..(r + 1) * 9].to_vec()).collect())
}

fn centroid(p: &[[f64; 2]], t: [usize; 3]) -> [f64; 2] {
    [
        (p[t[0]][0] + p[t[1]][0] + p[t[2]][0]) / 3.0,
        (p[t[0]][1] + p[t[1]][1] + p[t[2]][1]) / 3.0,
    ]
}

impl CloughTocher2DInterpolator {
    /// `CloughTocher2DInterpolator(points, values, fill_value=nan)`.
    ///
    /// # Errors
    /// `ValueError` for points that are not two-dimensional, fewer than three, or values that do not match.
    pub fn new(points: &[Vec<f64>], values: &[f64], fill_value: f64) -> Result<Self> {
        if points.len() != values.len() || points.iter().any(|p| p.len() != 2) {
            return Err(value_error(
                "points must be two-dimensional and match values",
            ));
        }
        let tri = Delaunay::new(points)?;
        let pts: Vec<[f64; 2]> = points.iter().map(|p| [p[0], p[1]]).collect();
        let n = pts.len();
        // the edges of the triangulation
        let mut edges: Vec<(usize, usize)> = Vec::new();
        for s in &tri.simplices {
            for k in 0..3 {
                let (i, j) = (s[k].min(s[(k + 1) % 3]), s[k].max(s[(k + 1) % 3]));
                edges.push((i, j));
            }
        }
        edges.sort_unstable();
        edges.dedup();
        // minimise the sum of (4/L)(p^2 + pq + q^2) - (12/L) a (p + q) over the edges
        let mut mat = vec![0.0; 4 * n * n];
        let mut rhs = vec![0.0; 2 * n];
        for &(i, j) in &edges {
            let e = [pts[j][0] - pts[i][0], pts[j][1] - pts[i][1]];
            let len = e[0].hypot(e[1]);
            let u = [e[0] / len, e[1] / len];
            let slope = (values[j] - values[i]) / len;
            let pv = [u[0], u[1], 0.0, 0.0];
            let qv = [0.0, 0.0, u[0], u[1]];
            let idx = [2 * i, 2 * i + 1, 2 * j, 2 * j + 1];
            for r in 0..4 {
                rhs[idx[r]] += 12.0 / len * slope * (pv[r] + qv[r]);
                for c in 0..4 {
                    mat[idx[r] * 2 * n + idx[c]] += 4.0 / len
                        * (2.0 * pv[r] * pv[c]
                            + pv[r] * qv[c]
                            + qv[r] * pv[c]
                            + 2.0 * qv[r] * qv[c]);
                }
            }
        }
        let g = solve(
            &NdArray::from_vec(mat, &[2 * n, 2 * n])?,
            &NdArray::from_vec(rhs, &[2 * n])?,
            AssumeA::General,
            false,
            false,
        )?
        .to_vec();
        let grad: Vec<[f64; 2]> = (0..n).map(|i| [g[2 * i], g[2 * i + 1]]).collect();
        // neighbours across every edge
        let mut across: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
        for (t, s) in tri.simplices.iter().enumerate() {
            for k in 0..3 {
                let key = (s[k].min(s[(k + 1) % 3]), s[k].max(s[(k + 1) % 3]));
                across.entry(key).or_default().push(t);
            }
        }
        let mut coeffs = Vec::with_capacity(tri.simplices.len());
        for (t, s) in tri.simplices.iter().enumerate() {
            let p0 = pts[s[0]];
            let jm = [
                [pts[s[1]][0] - p0[0], pts[s[2]][0] - p0[0]],
                [pts[s[1]][1] - p0[1], pts[s[2]][1] - p0[1]],
            ];
            let det = jm[0][0] * jm[1][1] - jm[0][1] * jm[1][0];
            let to_ref = |d: [f64; 2]| {
                [
                    (jm[1][1] * d[0] - jm[0][1] * d[1]) / det,
                    (-jm[1][0] * d[0] + jm[0][0] * d[1]) / det,
                ]
            };
            let c0 = centroid(&pts, *s);
            let mut dirs = [[0.0; 2]; 3];
            for k in 0..3 {
                let key = (s[k].min(s[(k + 1) % 3]), s[k].max(s[(k + 1) % 3]));
                let other = across[&key].iter().copied().find(|&o| o != t);
                let target = match other {
                    Some(o) => centroid(&pts, tri.simplices[o]),
                    None => [
                        (pts[s[k]][0] + pts[s[(k + 1) % 3]][0]) / 2.0,
                        (pts[s[k]][1] + pts[s[(k + 1) % 3]][1]) / 2.0,
                    ],
                };
                dirs[k] = to_ref([target[0] - c0[0], target[1] - c0[1]]);
            }
            let m = element(&dirs)?;
            let mut inp = [0.0; 9];
            for k in 0..3 {
                inp[k] = values[s[k]];
                let gk = grad[s[k]];
                inp[3 + 2 * k] = jm[0][0] * gk[0] + jm[1][0] * gk[1];
                inp[4 + 2 * k] = jm[0][1] * gk[0] + jm[1][1] * gk[1];
            }
            let mut c = [[0.0; 10]; 3];
            for sub in 0..3 {
                for i in 0..10 {
                    c[sub][i] = (0..9).map(|j| m[10 * sub + i][j] * inp[j]).sum();
                }
            }
            coeffs.push(c);
        }
        Ok(Self {
            tri,
            points: pts,
            grad,
            coeffs,
            fill_value,
        })
    }

    /// The interpolant at `(x, y)` (`fill_value` outside the convex hull).
    #[must_use]
    pub fn eval(&self, x: f64, y: f64) -> f64 {
        let Some(t) = self.tri.find_simplex([x, y]) else {
            return self.fill_value;
        };
        let s = self.tri.simplices[t];
        let p0 = self.points[s[0]];
        let (a, b) = (self.points[s[1]], self.points[s[2]]);
        let (j00, j01, j10, j11) = (a[0] - p0[0], b[0] - p0[0], a[1] - p0[1], b[1] - p0[1]);
        let det = j00 * j11 - j01 * j10;
        let (dx, dy) = (x - p0[0], y - p0[1]);
        let xi = [(j11 * dx - j01 * dy) / det, (-j10 * dx + j00 * dy) / det];
        let mut best = (0, f64::NEG_INFINITY);
        for k in 0..3 {
            let (v0, v1) = (REF[k], REF[(k + 1) % 3]);
            // barycentric coordinates in the sub-triangle (v0, v1, centroid); the sub-triangle containing the
            // point maximises the smallest of them
            let m = [
                [v0[0] - CENTROID[0], v1[0] - CENTROID[0]],
                [v0[1] - CENTROID[1], v1[1] - CENTROID[1]],
            ];
            let d = m[0][0] * m[1][1] - m[0][1] * m[1][0];
            let r = [xi[0] - CENTROID[0], xi[1] - CENTROID[1]];
            let l0 = (m[1][1] * r[0] - m[0][1] * r[1]) / d;
            let l1 = (-m[1][0] * r[0] + m[0][0] * r[1]) / d;
            let worst = l0.min(l1).min(1.0 - l0 - l1);
            if worst > best.1 {
                best = (k, worst);
            }
        }
        let monos = mon(xi[0], xi[1]);
        monos
            .iter()
            .zip(&self.coeffs[t][best.0])
            .map(|(a, b)| a * b)
            .sum()
    }
}
