//! Ellipsoidal (Lame) harmonic functions: `ellip_harm`, `ellip_harm_2` and `ellip_normal`.
//!
//! Every Lame function is `s^a (s^2 - h2)^(b/2) (s^2 - k2)^(c/2) P(s^2)` with a monic polynomial `P`
//! whose coefficients are an eigenvector of a tridiagonal matrix (one of eight families according to the
//! parity of `n` and the class K, L, M or N); the functions of one degree are numbered by descending
//! eigenvalue, as in SciPy.

use std::f64::consts::FRAC_PI_2;

use num_rs::ndarray::NdArray;

use crate::integrate::quad_with;

/// One Lame function `E^p_n` for fixed `h2`, `k2`.
struct Lame {
    a: i32,
    b: i32,
    c: i32,
    coeffs: Vec<f64>,
    h2: f64,
    k2: f64,
}

impl Lame {
    fn new(h2: f64, k2: f64, n: u32, p: u32) -> Option<Self> {
        if !(h2 > 0.0 && k2 > h2) || p < 1 || p > 2 * n + 1 {
            return None;
        }
        let (n_us, r) = (n as usize, (n / 2) as usize);
        let even = n.is_multiple_of(2);
        let sizes = [r + 1, n_us - r, n_us - r, r];
        let mut q = (p - 1) as usize;
        let mut class = 0;
        while q >= sizes[class] {
            q -= sizes[class];
            class += 1;
        }
        let (a, b, c) = match (class, even) {
            (0, true) => (0, 0, 0),
            (0, false) => (1, 0, 0),
            (1, true) => (1, 1, 0),
            (1, false) => (0, 1, 0),
            (2, true) => (1, 0, 1),
            (2, false) => (0, 0, 1),
            (3, true) => (0, 1, 1),
            _ => (1, 1, 1),
        };
        let size = sizes[class];
        let shift = f64::from(a + b + c);
        let nf = f64::from(n);
        let (h, k) = (h2, k2);
        let up = |j: f64| (2.0 * j - nf + shift) * (2.0 * j + nf + shift + 1.0);
        let diag = |j: f64| match (a, b, c) {
            (0, 0, 0) => -4.0 * j * j * (h + k),
            (1, 0, 0) | (0, 1, 1) => -(h + k) * (2.0 * j + 1.0).powi(2),
            (0, 1, 0) => -4.0 * h * j * j - 4.0 * j * j * k - 4.0 * j * k - k,
            (1, 1, 0) => {
                -4.0 * h * j * j - 4.0 * h * j - h - 4.0 * j * j * k - 8.0 * j * k - 4.0 * k
            }
            (0, 0, 1) => -4.0 * h * j * j - 4.0 * h * j - h - 4.0 * j * j * k,
            (1, 0, 1) => {
                -4.0 * h * j * j - 8.0 * h * j - 4.0 * h - 4.0 * j * j * k - 4.0 * j * k - k
            }
            _ => -4.0 * (h + k) * (j + 1.0).powi(2),
        };
        let down = |j: f64| {
            if a == 0 {
                2.0 * h * j * k * (2.0 * j - 1.0)
            } else {
                2.0 * h * j * k * (2.0 * j + 1.0)
            }
        };
        // M c = -Lambda c with M tridiagonal (real eigenvalues, ordered from the largest)
        let mut m = vec![0.0; size * size];
        for i in 0..size {
            m[i * size + i] = diag(i as f64);
            if i > 0 {
                m[i * size + i - 1] = up(i as f64 - 1.0);
            }
            if i + 1 < size {
                m[i * size + i + 1] = down(i as f64 + 1.0);
            }
        }
        let eig = crate::linalg::eig(&NdArray::from_vec(m, &[size, size]).ok()?).ok()?;
        let values = eig.values.to_vec();
        let vectors = eig.vectors.to_vec();
        let mut order: Vec<usize> = (0..size).collect();
        order.sort_by(|&x, &y| values[y].re.total_cmp(&values[x].re));
        let col = order[q];
        let mut coeffs: Vec<f64> = (0..size).map(|i| vectors[i * size + col].re).collect();
        let top = coeffs[size - 1];
        for x in &mut coeffs {
            *x /= top;
        }
        Some(Self {
            a,
            b,
            c,
            coeffs,
            h2,
            k2,
        })
    }

    /// `E(s)`, with the radicals taken in absolute value.
    fn eval_abs(&self, s: f64) -> f64 {
        let t = s * s;
        let poly = self.coeffs.iter().rev().fold(0.0, |acc, &c| acc * t + c);
        s.powi(self.a)
            * (t - self.h2).abs().powf(f64::from(self.b) / 2.0)
            * (t - self.k2).abs().powf(f64::from(self.c) / 2.0)
            * poly
    }
}

/// `scipy.special.ellip_harm(h2, k2, n, p, s)`: the ellipsoidal harmonic `E^p_n(s)` of the first kind
/// (`1 <= p <= 2n + 1`, `0 < h2 < k2`), normalised to a monic polynomial part. As in SciPy the radicals
/// are taken of absolute values, so the function is defined (and real) for every `s`.
#[must_use]
pub fn ellip_harm(h2: f64, k2: f64, n: u32, p: u32, s: f64) -> f64 {
    Lame::new(h2, k2, n, p).map_or(f64::NAN, |l| l.eval_abs(s))
}

/// `scipy.special.ellip_harm_2(h2, k2, n, p, s)`: the ellipsoidal harmonic `F^p_n(s)` of the second kind.
#[must_use]
pub fn ellip_harm_2(h2: f64, k2: f64, n: u32, p: u32, s: f64) -> f64 {
    let Some(l) = Lame::new(h2, k2, n, p) else {
        return f64::NAN;
    };
    if s.is_nan() || s * s <= k2 {
        return f64::NAN;
    }
    let f = |t: f64| 1.0 / (l.eval_abs(t).powi(2) * ((t * t - h2) * (t * t - k2)).sqrt());
    let integral = quad_with(f, s, f64::INFINITY, 0.0, 1e-13, 500).value;
    f64::from(2 * n + 1) * l.eval_abs(s) * integral
}

/// `scipy.special.ellip_normal(h2, k2, n, p)`: the normalisation constant of `E^p_n`.
///
/// SciPy evaluates the double integral with nested `quad` calls at its default tolerance (about 1e-8);
/// this one is accurate to about 1e-12.
#[must_use]
pub fn ellip_normal(h2: f64, k2: f64, n: u32, p: u32) -> f64 {
    let Some(l) = Lame::new(h2, k2, n, p) else {
        return f64::NAN;
    };
    let h = h2.sqrt();
    let inner = |a: f64| {
        let s = h * a.sin();
        let es = l.eval_abs(s).powi(2) / (k2 - s * s).sqrt();
        let g = |b: f64| {
            let t = (h2 + (k2 - h2) * b.sin().powi(2)).sqrt();
            (t * t - s * s) * l.eval_abs(t).powi(2) / t
        };
        es * quad_with(g, 0.0, FRAC_PI_2, 0.0, 1e-13, 200).value
    };
    8.0 * quad_with(inner, 0.0, FRAC_PI_2, 0.0, 1e-12, 200).value
}
