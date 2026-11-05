//! `scipy.spatial.transform.RotationSpline`: a cubic spline through rotations with continuous angular rate and acceleration.

use super::rotation::Rotation;
use crate::{ErrorKind, NumError, Result};

type V3 = [f64; 3];
type M3 = [[f64; 3]; 3];

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

fn norm(v: V3) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn skew(x: V3) -> M3 {
    [[0.0, -x[2], x[1]], [x[2], 0.0, -x[0]], [-x[1], x[0], 0.0]]
}

fn matmul(a: &M3, b: &M3) -> M3 {
    let mut o = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            o[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    o
}

fn matvec(a: &M3, v: V3) -> V3 {
    [0, 1, 2].map(|i| dot(a[i], v))
}

/// Maps an angular rate to the derivative of the rotation vector.
fn rate_to_rotvec_dot(rv: V3) -> M3 {
    let n = norm(rv);
    let k = if n > 1e-4 {
        (1.0 - 0.5 * n / (0.5 * n).tan()) / (n * n)
    } else {
        1.0 / 12.0 + n * n / 720.0
    };
    let s = skew(rv);
    let s2 = matmul(&s, &s);
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = f64::from(u8::from(i == j)) + 0.5 * s[i][j] + k * s2[i][j];
        }
    }
    r
}

/// Maps the derivative of the rotation vector to the angular rate.
fn rotvec_dot_to_rate(rv: V3) -> M3 {
    let n = norm(rv);
    let (k1, k2) = if n > 1e-4 {
        ((1.0 - n.cos()) / (n * n), (n - n.sin()) / n.powi(3))
    } else {
        (0.5 - n * n / 24.0, 1.0 / 6.0 - n * n / 120.0)
    };
    let s = skew(rv);
    let s2 = matmul(&s, &s);
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = f64::from(u8::from(i == j)) - k1 * s[i][j] + k2 * s2[i][j];
        }
    }
    r
}

fn nonlinear_term(rv: V3, rvd: V3) -> V3 {
    let n = norm(rv);
    let dp = dot(rv, rvd);
    let cp = cross(rv, rvd);
    let ccp = cross(rv, cp);
    let dccp = cross(rvd, cp);
    let (k1, k2, k3) = if n > 1e-4 {
        (
            (-n * n.sin() - 2.0 * (n.cos() - 1.0)) / n.powi(4),
            (-2.0 * n + 3.0 * n.sin() - n * n.cos()) / n.powi(5),
            (n - n.sin()) / n.powi(3),
        )
    } else {
        (
            1.0 / 12.0 - n * n / 180.0,
            -1.0 / 60.0 + n * n / 12604.0,
            1.0 / 6.0 - n * n / 120.0,
        )
    };
    [0, 1, 2].map(|i| dp * (k1 * cp[i] + k2 * ccp[i]) + k3 * dccp[i])
}

fn solve_dense(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Result<Vec<f64>> {
    let n = b.len();
    for col in 0..n {
        let piv = (col..n)
            .max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))
            .unwrap_or(col);
        if a[piv][col] == 0.0 {
            return Err(value_error("singular system"));
        }
        a.swap(col, piv);
        b.swap(col, piv);
        for r in col + 1..n {
            let f = a[r][col] / a[col][col];
            if f != 0.0 {
                let pivot_row = a[col].clone();
                for (target, src) in a[r][col..n].iter_mut().zip(&pivot_row[col..n]) {
                    *target -= f * src;
                }
                b[r] -= f * b[col];
            }
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let s: f64 = (i + 1..n).map(|j| a[i][j] * x[j]).sum();
        x[i] = (b[i] - s) / a[i][i];
    }
    Ok(x)
}

/// A cubic spline of rotations (`scipy.spatial.transform.RotationSpline`).
#[derive(Clone, Debug)]
pub struct RotationSpline {
    times: Vec<f64>,
    rotations: Vec<Rotation>,
    coeff: Vec<[V3; 4]>,
}

impl RotationSpline {
    /// The spline through `rotations` at the increasing `times`.
    ///
    /// # Errors
    /// `ValueError` for fewer than two rotations, mismatched lengths or non-increasing times.
    pub fn new(times: &[f64], rotations: &[Rotation]) -> Result<Self> {
        if rotations.len() < 2 {
            return Err(value_error(
                "`rotations` must contain at least 2 rotations.",
            ));
        }
        if times.len() != rotations.len() {
            return Err(value_error(format!(
                "Expected number of rotations to be equal to number of timestamps given, got {} rotations and {} timestamps.",
                rotations.len(),
                times.len()
            )));
        }
        let dt: Vec<f64> = times.windows(2).map(|w| w[1] - w[0]).collect();
        if dt.iter().any(|&d| d <= 0.0) {
            return Err(value_error(
                "Values in `times` must be in a strictly increasing order.",
            ));
        }
        let m = dt.len();
        let rotvecs: Vec<V3> = (0..m)
            .map(|k| rotations[k].inv().mul(&rotations[k + 1]).as_rotvec())
            .collect();
        let mut rates: Vec<V3> = (0..m).map(|k| rotvecs[k].map(|x| x / dt[k])).collect();
        let rotvecs_dot: Vec<V3>;
        if rotations.len() == 2 {
            rotvecs_dot = rates.clone();
        } else {
            let first = rates[0];
            let a: Vec<M3> = rotvecs.iter().map(|&r| rate_to_rotvec_dot(r)).collect();
            let a_inv: Vec<M3> = rotvecs.iter().map(|&r| rotvec_dot_to_rate(r)).collect();
            let blocks = m - 1; // n - 2 unknown rates
            let size = 3 * blocks;
            let mut mat = vec![vec![0.0; size]; size];
            for k in 0..blocks {
                let d = 4.0 * (1.0 / dt[k] + 1.0 / dt[k + 1]);
                for r in 0..3 {
                    mat[3 * k + r][3 * k + r] = d;
                }
            }
            for blk in 0..blocks.saturating_sub(1) {
                let scale = 2.0 / dt[1 + blk];
                for r in 0..3 {
                    for c in 0..3 {
                        mat[3 * (blk + 1) + r][3 * blk + c] = scale * a_inv[1 + blk][r][c];
                        mat[3 * blk + r][3 * (blk + 1) + c] = scale * a[1 + blk][r][c];
                    }
                }
            }
            let mut b0: Vec<V3> = (0..blocks)
                .map(|k| {
                    [0, 1, 2].map(|i| {
                        6.0 * (rotvecs[k][i] / dt[k].powi(2)
                            + rotvecs[k + 1][i] / dt[k + 1].powi(2))
                    })
                })
                .collect();
            let f0 = matvec(&a_inv[0], first);
            for i in 0..3 {
                b0[0][i] -= 2.0 / dt[0] * f0[i];
            }
            let last = matvec(&a[m - 1], rates[m - 1]);
            for i in 0..3 {
                b0[blocks - 1][i] -= 2.0 / dt[m - 1] * last[i];
            }
            for _ in 0..10 {
                let rd: Vec<V3> = (0..m).map(|k| matvec(&a[k], rates[k])).collect();
                let mut rhs = Vec::with_capacity(size);
                for k in 0..blocks {
                    let nl = nonlinear_term(rotvecs[k], rd[k]);
                    for i in 0..3 {
                        rhs.push(b0[k][i] - nl[i]);
                    }
                }
                let x = solve_dense(mat.clone(), rhs)?;
                let mut done = true;
                for k in 0..blocks {
                    let new = [x[3 * k], x[3 * k + 1], x[3 * k + 2]];
                    for i in 0..3 {
                        if (new[i] - rates[k][i]).abs() >= 1e-9 * (1.0 + new[i].abs()) {
                            done = false;
                        }
                    }
                    rates[k] = new;
                }
                if done {
                    break;
                }
            }
            rotvecs_dot = (0..m).map(|k| matvec(&a[k], rates[k])).collect();
            let mut shifted = vec![first];
            shifted.extend(&rates[..m - 1]);
            rates = shifted;
        }
        let coeff = (0..m)
            .map(|k| {
                let d = dt[k];
                let c0 = [0, 1, 2].map(|i| {
                    (-2.0 * rotvecs[k][i] + d * rates[k][i] + d * rotvecs_dot[k][i]) / d.powi(3)
                });
                let c1 = [0, 1, 2].map(|i| {
                    (3.0 * rotvecs[k][i] - 2.0 * d * rates[k][i] - d * rotvecs_dot[k][i])
                        / d.powi(2)
                });
                [c0, c1, rates[k], [0.0; 3]]
            })
            .collect();
        Ok(Self {
            times: times.to_vec(),
            rotations: rotations.to_vec(),
            coeff,
        })
    }

    fn segment(&self, t: f64) -> usize {
        let idx = self.times.partition_point(|&x| x <= t).saturating_sub(1);
        idx.min(self.times.len() - 2)
    }

    fn poly(&self, t: f64, order: usize) -> V3 {
        let k = self.segment(t);
        let s = t - self.times[k];
        let c = &self.coeff[k];
        [0, 1, 2].map(|i| match order {
            0 => ((c[0][i] * s + c[1][i]) * s + c[2][i]) * s + c[3][i],
            1 => (3.0 * c[0][i] * s + 2.0 * c[1][i]) * s + c[2][i],
            _ => 6.0 * c[0][i] * s + 2.0 * c[1][i],
        })
    }

    /// `spline(t)`: the rotation at time `t` (extrapolating the end segments).
    #[must_use]
    pub fn rotation(&self, t: f64) -> Rotation {
        let k = self.segment(t);
        self.rotations[k].mul(&Rotation::from_rotvec(self.poly(t, 0)))
    }

    /// `spline(t, order=1)`: the angular rate at time `t`.
    #[must_use]
    pub fn angular_rate(&self, t: f64) -> [f64; 3] {
        matvec(&rotvec_dot_to_rate(self.poly(t, 0)), self.poly(t, 1))
    }

    /// `spline(t, order=2)`: the angular acceleration at time `t`.
    #[must_use]
    pub fn angular_acceleration(&self, t: f64) -> [f64; 3] {
        let rv = self.poly(t, 0);
        let rd = self.poly(t, 1);
        let rdd = self.poly(t, 2);
        let a = matvec(&rotvec_dot_to_rate(rv), rdd);
        let nl = nonlinear_term(rv, rd);
        [a[0] + nl[0], a[1] + nl[1], a[2] + nl[2]]
    }
}
