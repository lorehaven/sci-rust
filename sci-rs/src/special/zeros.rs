//! More zeros of special functions: `y0_zeros`, `y1_zeros`, `y1p_zeros`, `jnyn_zeros`, `jnjnp_zeros` and `kelvin_zeros`
//! (the complex-valued variants of SciPy are returned as their real parts; the zeros here are real).

use super::bessel::{jn_zeros, jnp_zeros, y0, y1, yn_zeros, ynp_zeros};
use super::more::{
    bei_zeros, beip_zeros, ber_zeros, berp_zeros, kei_zeros, keip_zeros, ker_zeros, kerp_zeros,
};

/// `y0_zeros(nt)`: the first `nt` zeros of `Y_0` and, as SciPy returns them, the values of `Y_1` at them.
#[must_use]
pub fn y0_zeros(nt: usize) -> (Vec<f64>, Vec<f64>) {
    let z = yn_zeros(0, nt);
    let d = z.iter().map(|&x| y1(x)).collect();
    (z, d)
}

/// `y1_zeros(nt)`: the first `nt` zeros of `Y_1` and the values of `Y_1'` at them.
#[must_use]
pub fn y1_zeros(nt: usize) -> (Vec<f64>, Vec<f64>) {
    let z = yn_zeros(1, nt);
    let d = z.iter().map(|&x| y0(x) - y1(x) / x).collect();
    (z, d)
}

/// `y1p_zeros(nt)`: the first `nt` zeros of `Y_1'` and the values of `Y_1` at them.
#[must_use]
pub fn y1p_zeros(nt: usize) -> (Vec<f64>, Vec<f64>) {
    let z = ynp_zeros(1, nt);
    let v = z.iter().map(|&x| y1(x)).collect();
    (z, v)
}

/// `jnyn_zeros(n, nt)`: the first `nt` zeros of `J_n`, `J_n'`, `Y_n` and `Y_n'`.
#[must_use]
pub fn jnyn_zeros(n: i32, nt: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    (
        jn_zeros(n, nt),
        jnp_zeros(n, nt),
        yn_zeros(n, nt),
        ynp_zeros(n, nt),
    )
}

/// The zeros of the Kelvin functions, as returned by `kelvin_zeros(nt)`.
#[derive(Clone, Debug, PartialEq)]
pub struct KelvinZeros {
    /// Zeros of `ber`.
    pub ber: Vec<f64>,
    /// Zeros of `bei`.
    pub bei: Vec<f64>,
    /// Zeros of `ker`.
    pub ker: Vec<f64>,
    /// Zeros of `kei`.
    pub kei: Vec<f64>,
    /// Zeros of `ber'`.
    pub berp: Vec<f64>,
    /// Zeros of `bei'`.
    pub beip: Vec<f64>,
    /// Zeros of `ker'`.
    pub kerp: Vec<f64>,
    /// Zeros of `kei'`.
    pub keip: Vec<f64>,
}

/// `kelvin_zeros(nt)`: the first `nt` zeros of each Kelvin function and its derivative.
#[must_use]
pub fn kelvin_zeros(nt: usize) -> KelvinZeros {
    KelvinZeros {
        ber: ber_zeros(nt),
        bei: bei_zeros(nt),
        ker: ker_zeros(nt),
        kei: kei_zeros(nt),
        berp: berp_zeros(nt),
        beip: beip_zeros(nt),
        kerp: kerp_zeros(nt),
        keip: keip_zeros(nt),
    }
}

/// The result of [`jnjnp_zeros`].
#[derive(Clone, Debug, PartialEq)]
pub struct JnJnpZeros {
    /// The zeros, ascending.
    pub zo: Vec<f64>,
    /// The order of the Bessel function of each zero.
    pub n: Vec<i32>,
    /// The index of each zero among those of its function.
    pub m: Vec<i32>,
    /// 0 for a zero of `J_n`, 1 for a zero of `J_n'`.
    pub t: Vec<i32>,
}

/// `jnjnp_zeros(nt)`: the `nt` smallest zeros of the Bessel functions `J_n` and their derivatives, over all orders `n`.
#[must_use]
pub fn jnjnp_zeros(nt: usize) -> JnJnpZeros {
    let mut bound = 10.0_f64;
    loop {
        // (value, n, m, t)
        let mut all: Vec<(f64, i32, i32, i32)> = vec![(0.0, 0, 0, 1)];
        let max_n = bound.floor() as i32;
        for n in 0..=max_n {
            let per = (bound / 2.0).ceil() as usize + 4;
            for (t, zeros) in [(0, jn_zeros(n, per)), (1, jnp_zeros(n, per))] {
                for (i, z) in zeros.into_iter().enumerate() {
                    if z <= bound {
                        all.push((z, n, i as i32 + 1, t));
                    }
                }
            }
        }
        // the zero of J_0' at the origin is not repeated, and J_0' = -J_1 gives the first-order zeros twice
        all.sort_by(|a, b| {
            if (a.0 - b.0).abs() <= 1e-9 * a.0.abs().max(1.0) {
                a.3.cmp(&b.3)
            } else {
                a.0.total_cmp(&b.0)
            }
        });
        if all.len() >= nt && all[nt - 1].0 < bound {
            all.truncate(nt);
            return JnJnpZeros {
                zo: all.iter().map(|v| v.0).collect(),
                n: all.iter().map(|v| v.1).collect(),
                m: all.iter().map(|v| v.2).collect(),
                t: all.iter().map(|v| v.3).collect(),
            };
        }
        bound *= 2.0;
    }
}
