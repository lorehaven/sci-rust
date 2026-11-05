//! `scipy.spatial.transform.Rotation` and `Slerp`: rotations in three dimensions as unit quaternions (scalar last).

use std::f64::consts::PI;

use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// A rotation in three dimensions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rotation {
    quat: [f64; 4],
}

fn compose(p: [f64; 4], q: [f64; 4]) -> [f64; 4] {
    let cross = [
        p[1] * q[2] - p[2] * q[1],
        p[2] * q[0] - p[0] * q[2],
        p[0] * q[1] - p[1] * q[0],
    ];
    [
        p[3] * q[0] + q[3] * p[0] + cross[0],
        p[3] * q[1] + q[3] * p[1] + cross[1],
        p[3] * q[2] + q[3] * p[2] + cross[2],
        p[3] * q[3] - p[0] * q[0] - p[1] * q[1] - p[2] * q[2],
    ]
}

fn axis_index(c: char) -> Option<usize> {
    match c.to_ascii_lowercase() {
        'x' => Some(0),
        'y' => Some(1),
        'z' => Some(2),
        _ => None,
    }
}

fn elementary(axis: usize, angle: f64) -> [f64; 4] {
    let mut q = [0.0; 4];
    q[axis] = (angle / 2.0).sin();
    q[3] = (angle / 2.0).cos();
    q
}

/// Validates an Euler sequence and returns `(axes, extrinsic)`.
fn parse_seq(seq: &str) -> Result<([usize; 3], bool)> {
    let chars: Vec<char> = seq.chars().collect();
    if chars.len() != 3 {
        return Err(value_error(
            "Expected axis specification to be a string of length 3",
        ));
    }
    let intrinsic = chars.iter().all(|c| c.is_ascii_uppercase());
    let extrinsic = chars.iter().all(|c| c.is_ascii_lowercase());
    if !(intrinsic || extrinsic) {
        return Err(value_error(
            "Expected axes from `seq` to be from ['x', 'y', 'z'] or ['X', 'Y', 'Z'], got a mix",
        ));
    }
    let mut axes = [0usize; 3];
    for (a, c) in axes.iter_mut().zip(&chars) {
        *a = axis_index(*c)
            .ok_or_else(|| value_error("Expected axes from `seq` to be from ['x', 'y', 'z']"))?;
    }
    if axes[0] == axes[1] || axes[1] == axes[2] {
        return Err(value_error("Expected consecutive axes to be different"));
    }
    Ok((axes, extrinsic))
}

impl Rotation {
    /// The identity rotation.
    #[must_use]
    pub fn identity() -> Self {
        Self {
            quat: [0.0, 0.0, 0.0, 1.0],
        }
    }

    /// `Rotation.from_quat(quat)` (scalar last), normalised.
    ///
    /// # Errors
    /// `ValueError` for a zero quaternion.
    pub fn from_quat(q: [f64; 4]) -> Result<Self> {
        let n = q.iter().map(|v| v * v).sum::<f64>().sqrt();
        if n == 0.0 {
            return Err(value_error("Found zero norm quaternions in `quat`."));
        }
        Ok(Self {
            quat: q.map(|v| v / n),
        })
    }

    /// `as_quat(canonical)`: scalar last; the canonical form has a non-negative scalar part.
    #[must_use]
    pub fn as_quat(&self, canonical: bool) -> [f64; 4] {
        let q = self.quat;
        if canonical
            && (q[3] < 0.0
                || (q[3] == 0.0
                    && (q[0] < 0.0
                        || (q[0] == 0.0 && (q[1] < 0.0 || (q[1] == 0.0 && q[2] < 0.0))))))
        {
            q.map(|v| -v)
        } else {
            q
        }
    }

    /// `Rotation.from_matrix(matrix)` for an orthogonal matrix.
    ///
    /// # Errors
    /// `ValueError` for a matrix that is not 3 by 3.
    pub fn from_matrix(m: &[Vec<f64>]) -> Result<Self> {
        if m.len() != 3 || m.iter().any(|r| r.len() != 3) {
            return Err(value_error("Expected `matrix` to have shape (3, 3)"));
        }
        let decision = [m[0][0], m[1][1], m[2][2], m[0][0] + m[1][1] + m[2][2]];
        let mut choice = 0;
        for i in 1..4 {
            if decision[i] > decision[choice] {
                choice = i;
            }
        }
        let mut q = [0.0; 4];
        if choice != 3 {
            let i = choice;
            let j = (i + 1) % 3;
            let k = (j + 1) % 3;
            q[i] = 1.0 - decision[3] + 2.0 * m[i][i];
            q[j] = m[j][i] + m[i][j];
            q[k] = m[k][i] + m[i][k];
            q[3] = m[k][j] - m[j][k];
        } else {
            q[0] = m[2][1] - m[1][2];
            q[1] = m[0][2] - m[2][0];
            q[2] = m[1][0] - m[0][1];
            q[3] = 1.0 + decision[3];
        }
        Self::from_quat(q)
    }

    /// `as_matrix()`.
    #[must_use]
    pub fn as_matrix(&self) -> Vec<Vec<f64>> {
        let [x, y, z, w] = self.quat;
        let (x2, y2, z2, w2) = (x * x, y * y, z * z, w * w);
        let (xy, zw, xz, yw, yz, xw) = (x * y, z * w, x * z, y * w, y * z, x * w);
        vec![
            vec![x2 - y2 - z2 + w2, 2.0 * (xy - zw), 2.0 * (xz + yw)],
            vec![2.0 * (xy + zw), -x2 + y2 - z2 + w2, 2.0 * (yz - xw)],
            vec![2.0 * (xz - yw), 2.0 * (yz + xw), -x2 - y2 + z2 + w2],
        ]
    }

    /// `Rotation.from_rotvec(rotvec)`.
    #[must_use]
    pub fn from_rotvec(v: [f64; 3]) -> Self {
        let angle = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let scale = if angle <= 1e-3 {
            0.5 - angle * angle / 48.0 + angle.powi(4) / 3840.0
        } else {
            (angle / 2.0).sin() / angle
        };
        Self {
            quat: [
                scale * v[0],
                scale * v[1],
                scale * v[2],
                (angle / 2.0).cos(),
            ],
        }
    }

    /// `as_rotvec()`.
    #[must_use]
    pub fn as_rotvec(&self) -> [f64; 3] {
        let q = self.as_quat(true);
        let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt();
        let angle = 2.0 * norm.atan2(q[3]);
        let scale = if angle <= 1e-3 {
            2.0 + angle * angle / 12.0 + 7.0 * angle.powi(4) / 2880.0
        } else {
            angle / (angle / 2.0).sin()
        };
        [scale * q[0], scale * q[1], scale * q[2]]
    }

    /// `Rotation.from_euler(seq, angles, degrees)`.
    ///
    /// # Errors
    /// `ValueError` for an invalid sequence or the wrong number of angles.
    pub fn from_euler(seq: &str, angles: &[f64], degrees: bool) -> Result<Self> {
        let (axes, extrinsic) = parse_seq(seq)?;
        if angles.len() != 3 {
            return Err(value_error("Expected `angles` to have shape (3,)"));
        }
        let ang: Vec<f64> = angles
            .iter()
            .map(|a| if degrees { a.to_radians() } else { *a })
            .collect();
        let mut result = elementary(axes[0], ang[0]);
        for i in 1..3 {
            let e = elementary(axes[i], ang[i]);
            result = if extrinsic {
                compose(e, result)
            } else {
                compose(result, e)
            };
        }
        Ok(Self { quat: result })
    }

    /// `as_euler(seq, degrees)` (Bernardes and Viollet's algorithm).
    ///
    /// # Errors
    /// `ValueError` for an invalid sequence.
    pub fn as_euler(&self, seq: &str, degrees: bool) -> Result<[f64; 3]> {
        let (axes, extrinsic) = parse_seq(seq)?;
        let axes = if extrinsic {
            axes
        } else {
            [axes[2], axes[1], axes[0]]
        };
        let (i, j) = (axes[0], axes[1]);
        let proper = axes[0] == axes[2];
        let k = if proper { 3 - i - j } else { axes[2] };
        let sign =
            ((i as isize - j as isize) * (j as isize - k as isize) * (k as isize - i as isize) / 2)
                as f64;
        let q = self.quat;
        let (a, b, c, d) = if proper {
            (q[3], q[i], q[j], q[k] * sign)
        } else {
            (
                q[3] - q[j],
                q[i] + q[k] * sign,
                q[j] + q[3],
                q[k] * sign - q[i],
            )
        };
        let mut angles = [0.0; 3];
        angles[1] = 2.0 * c.hypot(d).atan2(a.hypot(b));
        let eps = 1e-7;
        let case = if angles[1].abs() <= eps {
            1
        } else if (angles[1] - PI).abs() <= eps {
            2
        } else {
            0
        };
        let half_sum = b.atan2(a);
        let half_diff = d.atan2(c);
        if case == 0 {
            angles[0] = half_sum - half_diff;
            angles[2] = half_sum + half_diff;
        } else {
            angles[2] = 0.0;
            angles[0] = if case == 1 {
                2.0 * half_sum
            } else {
                2.0 * half_diff * if extrinsic { -1.0 } else { 1.0 }
            };
        }
        if !proper {
            angles[2] *= sign;
            angles[1] -= PI / 2.0;
        }
        if !extrinsic {
            angles.swap(0, 2);
        }
        for a in &mut angles {
            if *a < -PI {
                *a += 2.0 * PI;
            } else if *a > PI {
                *a -= 2.0 * PI;
            }
            if degrees {
                *a = a.to_degrees();
            }
        }
        Ok(angles)
    }

    /// `apply(v)`: rotates a vector.
    #[must_use]
    pub fn apply(&self, v: [f64; 3]) -> [f64; 3] {
        let m = self.as_matrix();
        [
            m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
        ]
    }

    /// `inv()`.
    #[must_use]
    pub fn inv(&self) -> Self {
        Self {
            quat: [-self.quat[0], -self.quat[1], -self.quat[2], self.quat[3]],
        }
    }

    /// `self * other`: the rotation `other` followed by `self`.
    #[must_use]
    pub fn mul(&self, other: &Rotation) -> Self {
        Self {
            quat: compose(self.quat, other.quat),
        }
    }

    /// `magnitude()`: the rotation angle in radians.
    #[must_use]
    pub fn magnitude(&self) -> f64 {
        let q = self.quat;
        2.0 * (q[0] * q[0] + q[1] * q[1] + q[2] * q[2])
            .sqrt()
            .atan2(q[3].abs())
    }

    /// `Rotation.mean(rotations)`: the chordal L2 mean.
    ///
    /// # Errors
    /// `ValueError` for an empty list.
    pub fn mean(rotations: &[Rotation]) -> Result<Self> {
        if rotations.is_empty() {
            return Err(value_error("Cannot compute the mean of no rotations"));
        }
        let mut flat = vec![0.0; 16];
        for r in rotations {
            for (idx, slot) in flat.iter_mut().enumerate() {
                *slot += r.quat[idx / 4] * r.quat[idx % 4];
            }
        }
        flat.iter_mut().for_each(|v| *v /= rotations.len() as f64);
        let m = num_rs::ndarray::NdArray::from_vec(flat, &[4, 4])?;
        let (_, vecs) = crate::linalg::eigh(&m, true)?;
        let v = vecs.to_vec();
        // the eigenvector of the largest eigenvalue: the last column
        Self::from_quat([v[3], v[7], v[11], v[15]])
    }
}

/// `scipy.spatial.transform.Slerp(times, rotations)`: spherical linear interpolation between key rotations.
#[derive(Clone, Debug)]
pub struct Slerp {
    times: Vec<f64>,
    rotations: Vec<Rotation>,
    rotvecs: Vec<[f64; 3]>,
}

impl Slerp {
    /// Builds the interpolator.
    ///
    /// # Errors
    /// `ValueError` for fewer than two keys, mismatched lengths, or times that are not strictly increasing.
    pub fn new(times: &[f64], rotations: &[Rotation]) -> Result<Self> {
        if times.len() != rotations.len() {
            return Err(value_error(
                "Expected number of rotations to be equal to number of timestamps given",
            ));
        }
        if rotations.len() < 2 {
            return Err(value_error("Expected at least 2 rotations."));
        }
        if times.windows(2).any(|w| w[1] <= w[0]) {
            return Err(value_error("Times must be strictly increasing."));
        }
        let rotvecs = (0..rotations.len() - 1)
            .map(|i| rotations[i + 1].mul(&rotations[i].inv()).as_rotvec())
            .collect();
        Ok(Self {
            times: times.to_vec(),
            rotations: rotations.to_vec(),
            rotvecs,
        })
    }

    /// The interpolated rotation at `t`.
    ///
    /// # Errors
    /// `ValueError` for a time outside the keys.
    pub fn at(&self, t: f64) -> Result<Rotation> {
        let n = self.times.len();
        if t < self.times[0] || t > self.times[n - 1] {
            return Err(value_error(
                "Interpolation times must be within the range of the key times.",
            ));
        }
        let idx = (self.times.partition_point(|&v| v <= t).saturating_sub(1)).min(n - 2);
        let frac = (t - self.times[idx]) / (self.times[idx + 1] - self.times[idx]);
        let rv = self.rotvecs[idx].map(|v| v * frac);
        Ok(Rotation::from_rotvec(rv).mul(&self.rotations[idx]))
    }
}
