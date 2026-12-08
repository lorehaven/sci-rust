//! `scipy.interpolate.PPoly`: piecewise polynomials in the power basis.

use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// What a piecewise polynomial does outside its breakpoints.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Extrapolate {
    /// Continue the first and last polynomials.
    Yes,
    /// Return NaN.
    No,
    /// Repeat the pattern with the period of the span.
    Periodic,
}

/// A piecewise polynomial: on `x[i] <= t < x[i + 1]` it is `sum_m c[k - m - 1][i] (t - x[i])^m`.
#[derive(Clone, Debug, PartialEq)]
pub struct PPoly {
    /// Coefficients: `c[j][i]` is the coefficient of `(t - x[i])^(k - 1 - j)`.
    pub c: Vec<Vec<f64>>,
    /// The breakpoints, strictly increasing.
    pub x: Vec<f64>,
    /// What happens outside `[x[0], x[-1]]`.
    pub extrapolate: Extrapolate,
}

/// The rising factorial `a (a + 1) ... (a + n - 1)`.
fn poch(a: f64, n: usize) -> f64 {
    (0..n).fold(1.0, |acc, i| acc * (a + i as f64))
}

impl PPoly {
    /// `PPoly(c, x, extrapolate)`.
    ///
    /// # Errors
    /// `ValueError` if the shapes do not fit or `x` is not strictly increasing.
    pub fn new(c: Vec<Vec<f64>>, x: Vec<f64>, extrapolate: Extrapolate) -> Result<Self> {
        if c.is_empty() || x.len() < 2 {
            return Err(value_error(
                "PPoly needs at least one coefficient row and two breakpoints.",
            ));
        }
        if c.iter().any(|r| r.len() != x.len() - 1) {
            return Err(value_error("number of coefficients != len(x)-1"));
        }
        if x.windows(2).any(|w| w[1] <= w[0]) {
            return Err(value_error("`x` must be strictly increasing sequence."));
        }
        Ok(Self { c, x, extrapolate })
    }

    /// The order of the polynomials plus one.
    #[must_use]
    pub fn order(&self) -> usize {
        self.c.len()
    }

    /// The interval of `t` (the last for the right end), or `None` for NaN or an excluded extrapolation.
    fn interval(&self, t: f64, extrapolate: bool) -> Option<usize> {
        let n = self.x.len();
        if t.is_nan() {
            return None;
        }
        if t < self.x[0] {
            return extrapolate.then_some(0);
        }
        if t > self.x[n - 1] {
            return extrapolate.then_some(n - 2);
        }
        if t == self.x[n - 1] {
            return Some(n - 2);
        }
        // the last i with x[i] <= t
        let mut lo = 0;
        let mut hi = n - 1;
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if t >= self.x[mid] {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Some(lo)
    }

    fn poly(&self, i: usize, s: f64, dx: i32) -> f64 {
        let k = self.c.len();
        let mut res = 0.0;
        let mut z = 1.0;
        if dx < 0 {
            // antiderivative: terms c[k - kp - 1] s^(kp + 1) / (kp + 1)
            for kp in 0..k {
                z *= s;
                res += self.c[k - kp - 1][i] * z / (kp as f64 + 1.0);
            }
            return res;
        }
        let dx = dx as usize;
        for kp in 0..k {
            if kp >= dx {
                let prefactor = (0..dx).fold(1.0, |acc, m| acc * (kp - m) as f64);
                res += self.c[k - kp - 1][i] * z * prefactor;
            }
            if kp < k - 1 && kp >= dx {
                z *= s;
            }
        }
        res
    }

    /// The `nu`-th derivative of the piecewise polynomial at `t`.
    #[must_use]
    pub fn eval_nu(&self, t: f64, nu: usize) -> f64 {
        let (t, extra) = match self.extrapolate {
            Extrapolate::Periodic => {
                let (a, b) = (self.x[0], self.x[self.x.len() - 1]);
                let period = b - a;
                (a + (t - a).rem_euclid(period), true)
            }
            Extrapolate::Yes => (t, true),
            Extrapolate::No => (t, false),
        };
        match self.interval(t, extra) {
            Some(i) => self.poly(i, t - self.x[i], nu as i32),
            None => f64::NAN,
        }
    }

    /// The value at `t`.
    #[must_use]
    pub fn eval(&self, t: f64) -> f64 {
        self.eval_nu(t, 0)
    }

    /// The value at every `t`.
    #[must_use]
    pub fn eval_all(&self, t: &[f64]) -> Vec<f64> {
        if self.extrapolate == Extrapolate::Periodic {
            return t.iter().map(|&v| self.eval(v)).collect();
        }
        let extra = self.extrapolate == Extrapolate::Yes;
        let k = self.c.len();
        // the coefficient rows by ascending power
        let rows: Vec<&[f64]> = (0..k).map(|p| self.c[k - p - 1].as_slice()).collect();
        let n = self.x.len();
        let x = self.x.as_slice();
        // the interval of the previous point: queries tend to come in order, so the next one is usually the same or the next interval
        let mut hint = 0;
        t.iter()
            .map(|&v| {
                let i = if v >= x[0] && v < x[n - 1] {
                    if x[hint] <= v && v < x[hint + 1] {
                        hint
                    } else if hint + 2 < n && x[hint + 1] <= v && v < x[hint + 2] {
                        hint + 1
                    } else {
                        self.interval(v, extra).unwrap_or(hint)
                    }
                } else {
                    match self.interval(v, extra) {
                        Some(i) => i,
                        None => return f64::NAN,
                    }
                };
                hint = i;
                let s = v - x[i];
                let (mut res, mut z) = (0.0, 1.0);
                for row in &rows {
                    res += row[i] * z;
                    z *= s;
                }
                res
            })
            .collect()
    }

    /// The piecewise polynomial of the `nu`-th derivative.
    #[must_use]
    pub fn derivative(&self, nu: usize) -> PPoly {
        if nu == 0 {
            return self.clone();
        }
        let k = self.c.len();
        let m = self.x.len() - 1;
        let mut c: Vec<Vec<f64>> = if k > nu {
            self.c[..k - nu].to_vec()
        } else {
            vec![vec![0.0; m]]
        };
        if k > nu {
            let rows = c.len();
            for (j, row) in c.iter_mut().enumerate() {
                let factor = poch((rows - j) as f64, nu);
                row.iter_mut().for_each(|v| *v *= factor);
            }
        }
        PPoly {
            c,
            x: self.x.clone(),
            extrapolate: self.extrapolate,
        }
    }

    /// The piecewise polynomial of the `nu`-th antiderivative, continuous and zero at the first breakpoint.
    #[must_use]
    pub fn antiderivative(&self, nu: usize) -> PPoly {
        if nu == 0 {
            return self.clone();
        }
        let k = self.c.len();
        let m = self.x.len() - 1;
        let mut c = vec![vec![0.0; m]; k + nu];
        for (j, row) in c.iter_mut().enumerate().take(k) {
            let factor = poch((k - j) as f64, nu);
            for (i, v) in row.iter_mut().enumerate() {
                *v = self.c[j][i] / factor;
            }
        }
        let anti = PPoly {
            c,
            x: self.x.clone(),
            extrapolate: self.extrapolate,
        };
        let mut c = anti.c;
        let order = nu - 1;
        let kk = c.len();
        // continuity of the added degrees of freedom: derivatives 0..=order from the interval on the left
        for i in 1..m {
            let dxl = self.x[i] - self.x[i - 1];
            for jp in 0..=order {
                // the jp-th derivative of interval i - 1 at its right end
                let mut res = 0.0;
                let mut z = 1.0;
                for kp in 0..kk {
                    if kp >= jp {
                        let pre = (0..jp).fold(1.0, |acc, q| acc * (kp - q) as f64);
                        res += c[kk - kp - 1][i - 1] * z * pre;
                    }
                    if kp < kk - 1 && kp >= jp {
                        z *= dxl;
                    }
                }
                let fact: f64 = (1..=jp).map(|v| v as f64).product();
                c[kk - 1 - jp][i] = res / fact;
            }
        }
        PPoly {
            c,
            x: self.x.clone(),
            // a periodic function need not have a periodic antiderivative
            extrapolate: if self.extrapolate == Extrapolate::Periodic {
                Extrapolate::No
            } else {
                self.extrapolate
            },
        }
    }

    /// The definite integral over `[a, b]`.
    ///
    /// # Errors
    /// None.
    pub fn integrate(&self, a: f64, b: f64, extrapolate: Option<Extrapolate>) -> Result<f64> {
        let extrapolate = extrapolate.unwrap_or(self.extrapolate);
        if a == b {
            return Ok(0.0);
        }
        let (a, b, sign) = if a > b { (b, a, -1.0) } else { (a, b, 1.0) };
        let (x0, xn) = (self.x[0], self.x[self.x.len() - 1]);
        if extrapolate == Extrapolate::Periodic {
            let period = xn - x0;
            let full = self.integrate_plain(x0, xn, true);
            let wrap = |v: f64| -> (f64, f64) {
                let k = ((v - x0) / period).floor();
                (k, v - k * period)
            };
            let (ka, ra) = wrap(a);
            let (kb, rb) = wrap(b);
            let total = if ka == kb {
                self.integrate_plain(ra, rb, true)
            } else {
                self.integrate_plain(ra, xn, true)
                    + (kb - ka - 1.0) * full
                    + self.integrate_plain(x0, rb, true)
            };
            return Ok(sign * total);
        }
        Ok(sign * self.integrate_plain(a, b, extrapolate == Extrapolate::Yes))
    }

    fn integrate_plain(&self, a: f64, b: f64, extrapolate: bool) -> f64 {
        let n = self.x.len();
        let (x0, xn) = (self.x[0], self.x[n - 1]);
        if !extrapolate && (a < x0 || b > xn) {
            // outside the range the function is NaN
            if a < x0 || b > xn {
                return f64::NAN;
            }
        }
        let ia = self.interval(a, true).unwrap_or(0);
        let ib = self.interval(b, true).unwrap_or(n - 2);
        if ia == ib {
            return self.poly(ia, b - self.x[ia], -1) - self.poly(ia, a - self.x[ia], -1);
        }
        let mut res =
            self.poly(ia, self.x[ia + 1] - self.x[ia], -1) - self.poly(ia, a - self.x[ia], -1);
        for i in ia + 1..ib {
            res += self.poly(i, self.x[i + 1] - self.x[i], -1);
        }
        res + self.poly(ib, b - self.x[ib], -1)
    }

    /// The real roots, in increasing order (`discontinuity` also reports sign changes at the breakpoints).
    ///
    /// # Errors
    /// `LinAlgError` if an eigenvalue computation fails.
    pub fn roots(&self, discontinuity: bool, extrapolate: Option<Extrapolate>) -> Result<Vec<f64>> {
        let extrapolate = extrapolate.unwrap_or(self.extrapolate);
        let m = self.x.len() - 1;
        let k = self.c.len();
        let mut out: Vec<f64> = Vec::new();
        let mut prev_value: Option<f64> = None;
        for i in 0..m {
            let dxi = self.x[i + 1] - self.x[i];
            let coeffs: Vec<f64> = (0..k).map(|j| self.c[j][i]).collect();
            // value at the left end, to detect sign changes at breakpoints
            let left = self.poly(i, 0.0, 0);
            if discontinuity
                && i > 0
                && prev_value
                    .is_some_and(|pv| pv != 0.0 && left != 0.0 && (pv > 0.0) != (left > 0.0))
            {
                out.push(self.x[i]);
            }
            prev_value = Some(self.poly(i, dxi, 0));
            let mut roots = poly_real_roots(&coeffs)?;
            roots.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            for s in roots {
                let lo = if i == 0 && extrapolate == Extrapolate::Yes {
                    f64::NEG_INFINITY
                } else {
                    0.0
                };
                let hi = if i == m - 1 && extrapolate == Extrapolate::Yes {
                    f64::INFINITY
                } else {
                    dxi
                };
                if s >= lo && s <= hi {
                    let r = self.x[i] + s;
                    if out.last().is_none_or(|l| *l != r) {
                        out.push(r);
                    }
                }
            }
        }
        out.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        out.dedup();
        Ok(out)
    }
}

/// The real roots of a polynomial with coefficients from the highest degree down (as `numpy.roots`: eigenvalues of the companion).
pub(super) fn poly_real_roots(coeffs: &[f64]) -> Result<Vec<f64>> {
    let mut c: Vec<f64> = coeffs.to_vec();
    // strip leading zeros
    while c.len() > 1 && c[0] == 0.0 {
        c.remove(0);
    }
    // trailing zeros are roots at 0
    let mut zeros = 0;
    while c.len() > 1 && c[c.len() - 1] == 0.0 {
        c.pop();
        zeros += 1;
    }
    let n = c.len() - 1;
    let mut roots = vec![0.0; zeros.min(1)];
    if zeros > 1 || (c.len() == 1 && zeros > 0) {
        roots = vec![0.0];
    }
    if n < 1 {
        return Ok(roots);
    }
    if n == 1 {
        roots.push(-c[1] / c[0]);
        return Ok(roots);
    }
    let mut comp = vec![0.0; n * n];
    for j in 0..n {
        comp[j] = -c[j + 1] / c[0];
    }
    for i in 1..n {
        comp[i * n + (i - 1)] = 1.0;
    }
    let mat = num_rs::ndarray::NdArray::from_vec(comp, &[n, n])?;
    let ev = crate::linalg::eigvals(&mat)?;
    for z in ev.to_vec() {
        if z.im == 0.0 {
            roots.push(z.re);
        }
    }
    Ok(roots)
}

#[cfg(test)]
mod eval_all_tests {
    use super::*;

    #[test]
    fn eval_all_matches_eval() {
        let mut state = 99_u64;
        let mut rnd = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        for (m, k) in [(1_usize, 1_usize), (1, 4), (2, 3), (50, 4), (7, 6)] {
            let mut x = vec![0.0];
            for _ in 0..m {
                x.push(x[x.len() - 1] + 0.1 + rnd());
            }
            let c: Vec<Vec<f64>> = (0..k)
                .map(|_| (0..m).map(|_| rnd() - 0.5).collect())
                .collect();
            let hi = x[m];
            let mut q: Vec<f64> = (0..300).map(|_| rnd() * (hi + 2.0) - 1.0).collect();
            q.extend([
                f64::NAN,
                x[0],
                hi,
                f64::INFINITY,
                f64::NEG_INFINITY,
                x[m / 2],
                -0.0,
            ]);
            let mut sorted = q.clone();
            sorted.retain(|v| !v.is_nan());
            sorted.sort_by(f64::total_cmp);
            for extrapolate in [Extrapolate::Yes, Extrapolate::No, Extrapolate::Periodic] {
                let p = PPoly::new(c.clone(), x.clone(), extrapolate).unwrap();
                for queries in [&q, &sorted] {
                    let got = p.eval_all(queries);
                    for (g, &t) in got.iter().zip(queries) {
                        let want = p.eval(t);
                        assert!(
                            g.to_bits() == want.to_bits() || (g.is_nan() && want.is_nan()),
                            "{extrapolate:?} t={t}: {g} vs {want}"
                        );
                    }
                }
            }
        }
        let p = PPoly::new(vec![vec![1.0]], vec![0.0, 1.0], Extrapolate::Yes).unwrap();
        assert!(p.eval_all(&[]).is_empty());
    }
}
