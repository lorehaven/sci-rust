//! `scipy.spatial.transform.RigidTransform`: a rotation followed by a translation.

use super::rotation::Rotation;
use crate::Result;

/// A rigid transformation `x -> R x + t` of three-dimensional space (`scipy.spatial.transform.RigidTransform`).
#[derive(Clone, Debug, PartialEq)]
pub struct RigidTransform {
    rotation: Rotation,
    translation: [f64; 3],
}

fn cross_matrix(w: [f64; 3]) -> [[f64; 3]; 3] {
    [[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]]
}

fn mat_vec(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|i| (0..3).map(|j| m[i][j] * v[j]).sum())
}

fn mat_mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    out
}

/// The matrix `V` of the exponential map of `se(3)`: `t = V rho`.
fn left_jacobian(w: [f64; 3]) -> [[f64; 3]; 3] {
    let theta2: f64 = w.iter().map(|x| x * x).sum();
    let theta = theta2.sqrt();
    let (a, b) = if theta < 1e-8 {
        (0.5 - theta2 / 24.0, 1.0 / 6.0 - theta2 / 120.0)
    } else {
        (
            (1.0 - theta.cos()) / theta2,
            (theta - theta.sin()) / (theta2 * theta),
        )
    };
    let k = cross_matrix(w);
    let k2 = mat_mul(&k, &k);
    let mut v = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            v[i][j] = f64::from(u8::from(i == j)) + a * k[i][j] + b * k2[i][j];
        }
    }
    v
}

/// The inverse of `V`.
fn left_jacobian_inv(w: [f64; 3]) -> [[f64; 3]; 3] {
    let theta2: f64 = w.iter().map(|x| x * x).sum();
    let theta = theta2.sqrt();
    let c = if theta < 1e-8 {
        1.0 / 12.0 + theta2 / 720.0
    } else {
        (1.0 - theta * theta.sin() / (2.0 * (1.0 - theta.cos()))) / theta2
    };
    let k = cross_matrix(w);
    let k2 = mat_mul(&k, &k);
    let mut v = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            v[i][j] = f64::from(u8::from(i == j)) - 0.5 * k[i][j] + c * k2[i][j];
        }
    }
    v
}

impl RigidTransform {
    /// The identity transformation.
    #[must_use]
    pub fn identity() -> Self {
        Self {
            rotation: Rotation::identity(),
            translation: [0.0; 3],
        }
    }

    /// `from_components(translation, rotation)`: rotate, then translate.
    #[must_use]
    pub fn from_components(translation: [f64; 3], rotation: Rotation) -> Self {
        Self {
            rotation,
            translation,
        }
    }

    /// `from_rotation(rotation)`.
    #[must_use]
    pub fn from_rotation(rotation: Rotation) -> Self {
        Self {
            rotation,
            translation: [0.0; 3],
        }
    }

    /// `from_translation(translation)`.
    #[must_use]
    pub fn from_translation(translation: [f64; 3]) -> Self {
        Self {
            rotation: Rotation::identity(),
            translation,
        }
    }

    /// `from_matrix(matrix)` from a `4 x 4` homogeneous matrix.
    ///
    /// # Errors
    /// `ValueError` for a matrix of the wrong shape or whose rotation block is not a rotation.
    pub fn from_matrix(matrix: &[Vec<f64>]) -> Result<Self> {
        if matrix.len() != 4 || matrix.iter().any(|r| r.len() != 4) {
            return Err(crate::NumError::new(
                crate::ErrorKind::Value,
                "Expected `matrix` to have shape (4, 4)".to_string(),
            ));
        }
        let block: Vec<Vec<f64>> = matrix[..3].iter().map(|r| r[..3].to_vec()).collect();
        Ok(Self {
            rotation: Rotation::from_matrix(&block)?,
            translation: [matrix[0][3], matrix[1][3], matrix[2][3]],
        })
    }

    /// `from_exp_coords(exp_coords)`: `[rotation vector, rho]`, with the translation `V(rotation vector) rho`.
    #[must_use]
    pub fn from_exp_coords(c: [f64; 6]) -> Self {
        let w = [c[0], c[1], c[2]];
        let t = mat_vec(&left_jacobian(w), [c[3], c[4], c[5]]);
        Self {
            rotation: Rotation::from_rotvec(w),
            translation: t,
        }
    }

    /// `as_exp_coords()`.
    #[must_use]
    pub fn as_exp_coords(&self) -> [f64; 6] {
        let w = self.rotation.as_rotvec();
        let rho = mat_vec(&left_jacobian_inv(w), self.translation);
        [w[0], w[1], w[2], rho[0], rho[1], rho[2]]
    }

    /// `from_dual_quat(dual_quat)` (scalar last): `[real quaternion, dual quaternion]`.
    ///
    /// # Errors
    /// `ValueError` for a zero real part.
    pub fn from_dual_quat(dq: [f64; 8]) -> Result<Self> {
        let norm = dq[..4].iter().map(|x| x * x).sum::<f64>().sqrt();
        let real = [dq[0] / norm, dq[1] / norm, dq[2] / norm, dq[3] / norm];
        let dual = [dq[4] / norm, dq[5] / norm, dq[6] / norm, dq[7] / norm];
        // t = 2 * dual * conj(real), vector part
        let conj = [-real[0], -real[1], -real[2], real[3]];
        let p = quat_mul(dual, conj);
        Ok(Self {
            rotation: Rotation::from_quat(real)?,
            translation: [2.0 * p[0], 2.0 * p[1], 2.0 * p[2]],
        })
    }

    /// `as_dual_quat()` (scalar last, real part with non-negative scalar): `[real quaternion, dual quaternion]`.
    #[must_use]
    pub fn as_dual_quat(&self) -> [f64; 8] {
        let q = self.rotation.as_quat(true);
        let t = [
            self.translation[0],
            self.translation[1],
            self.translation[2],
            0.0,
        ];
        let d = quat_mul(t, q);
        [
            q[0],
            q[1],
            q[2],
            q[3],
            0.5 * d[0],
            0.5 * d[1],
            0.5 * d[2],
            0.5 * d[3],
        ]
    }

    /// `as_matrix()`: the `4 x 4` homogeneous matrix.
    #[must_use]
    pub fn as_matrix(&self) -> Vec<Vec<f64>> {
        let r = self.rotation.as_matrix();
        let mut m: Vec<Vec<f64>> = r
            .iter()
            .zip(&self.translation)
            .map(|(row, &t)| {
                let mut v = row.clone();
                v.push(t);
                v
            })
            .collect();
        m.push(vec![0.0, 0.0, 0.0, 1.0]);
        m
    }

    /// The rotation part.
    #[must_use]
    pub fn rotation(&self) -> &Rotation {
        &self.rotation
    }

    /// The translation part.
    #[must_use]
    pub fn translation(&self) -> [f64; 3] {
        self.translation
    }

    /// `apply(vector)`.
    #[must_use]
    pub fn apply(&self, v: [f64; 3]) -> [f64; 3] {
        let r = self.rotation.apply(v);
        [
            r[0] + self.translation[0],
            r[1] + self.translation[1],
            r[2] + self.translation[2],
        ]
    }

    /// `inv()`.
    #[must_use]
    pub fn inv(&self) -> Self {
        let r = self.rotation.inv();
        let t = r.apply(self.translation);
        Self {
            rotation: r,
            translation: [-t[0], -t[1], -t[2]],
        }
    }

    /// `self * other`: apply `other` first, then `self`.
    #[must_use]
    pub fn compose(&self, other: &Self) -> Self {
        let t = self.rotation.apply(other.translation);
        Self {
            rotation: self.rotation.mul(&other.rotation),
            translation: [
                t[0] + self.translation[0],
                t[1] + self.translation[1],
                t[2] + self.translation[2],
            ],
        }
    }

    /// `self ** n`: the `n`-th power through the exponential coordinates.
    #[must_use]
    pub fn pow(&self, n: f64) -> Self {
        let c = self.as_exp_coords();
        Self::from_exp_coords([c[0] * n, c[1] * n, c[2] * n, c[3] * n, c[4] * n, c[5] * n])
    }
}

/// Hamilton product of quaternions stored scalar last.
fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}
