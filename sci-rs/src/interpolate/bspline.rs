//! B-splines: `BSpline`, `make_interp_spline`, `make_lsq_spline`, `design_matrix`.

use num_rs::ndarray::NdArray;

use super::ppoly::Extrapolate;
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// A B-spline of degree `k` with knots `t` and coefficients `c`.
#[derive(Clone, Debug, PartialEq)]
pub struct BSpline {
    /// The knots, non-decreasing.
    pub t: Vec<f64>,
    /// The coefficients (at least `len(t) - k - 1`).
    pub c: Vec<f64>,
    /// The degree.
    pub k: usize,
    /// What happens outside `[t[k], t[n]]`.
    pub extrapolate: Extrapolate,
}

impl BSpline {
    /// `BSpline(t, c, k, extrapolate)`.
    ///
    /// # Errors
    /// `ValueError` for decreasing knots or too few knots or coefficients.
    pub fn new(t: Vec<f64>, c: Vec<f64>, k: usize, extrapolate: Extrapolate) -> Result<Self> {
        if t.len() < 2 * k + 2 {
            return Err(value_error(format!(
                "Need at least {} knots for degree {k}",
                2 * k + 2
            )));
        }
        if t.windows(2).any(|w| w[1] < w[0]) {
            return Err(value_error("Knots must be in a non-decreasing order."));
        }
        let n = t.len() - k - 1;
        if c.len() < n {
            return Err(value_error(format!(
                "Knots, coefficients and degree are inconsistent: need {n} coefficients, got {}.",
                c.len()
            )));
        }
        if t[k] == t[n] {
            return Err(value_error("Out of bounds: the base interval is empty."));
        }
        Ok(Self {
            t,
            c,
            k,
            extrapolate,
        })
    }

    fn n(&self) -> usize {
        self.t.len() - self.k - 1
    }

    /// The interval index `l` with `t[l] <= x < t[l + 1]`, within `k..n`.
    fn find_interval(&self, x: f64, extrapolate: bool) -> Option<usize> {
        self.find_interval_hint(x, extrapolate, &mut 0)
    }

    /// [`Self::find_interval`] that first tries the interval of the previous call (`hint`) and the next one, which are the right
    /// ones when the points come in increasing order; the interval found is the same as without the hint.
    fn find_interval_hint(&self, x: f64, extrapolate: bool, hint: &mut usize) -> Option<usize> {
        let (k, n) = (self.k, self.n());
        if x.is_nan() {
            return None;
        }
        if !extrapolate && (x < self.t[k] || x > self.t[n]) {
            return None;
        }
        let h = *hint;
        if (k..n).contains(&h) {
            if self.t[h] <= x && x < self.t[h + 1] {
                return Some(h);
            }
            if h + 1 < n && self.t[h + 1] <= x && x < self.t[h + 2] {
                *hint = h + 1;
                return Some(h + 1);
            }
        }
        // searchsorted(t, x, 'right') - 1, clipped to [k, n - 1]
        let pos = self.t.partition_point(|&v| v <= x);
        let l = pos.saturating_sub(1).clamp(k, n - 1);
        *hint = l;
        Some(l)
    }

    /// The values at `x` (or of their `nu`-th derivative) of the `k + 1` basis functions that are not zero there: the index of
    /// the first of them and the values. Each is the spline with a single unit coefficient, evaluated as `eval` does, so the
    /// numbers are those of the full row of the collocation matrix; the other entries of the row are zero.
    pub(super) fn basis_row(&mut self, x: f64, nu: usize) -> (usize, Vec<f64>) {
        self.basis_row_hint(x, nu, &mut 0)
    }

    /// [`Self::basis_row`] with the interval of the previous point as a starting guess (for points in increasing order).
    pub(super) fn basis_row_hint(
        &mut self,
        x: f64,
        nu: usize,
        hint: &mut usize,
    ) -> (usize, Vec<f64>) {
        let k = self.k;
        let l = self.find_interval_hint(x, true, hint).unwrap_or(k);
        let lo = l - k;
        if nu == 0 && !x.is_nan() {
            return (lo, self.unit_values(x, l));
        }
        if nu == 0 {
            let vals = (lo..=l)
                .map(|j| {
                    self.c[j] = 1.0;
                    let v = self.eval(x);
                    self.c[j] = 0.0;
                    v
                })
                .collect();
            return (lo, vals);
        }
        // A derivative at `x` only involves the knots t[l-k ..= l+k+1] and the coefficients c[l-k ..= l], so it is taken on
        // that window (2k + 2 knots) instead of on the whole spline; the operations and their operands are the same.
        let window = self.t[lo..lo + 2 * k + 2].to_vec();
        let vals = (0..=k)
            .map(|j| {
                let mut c = vec![0.0; k + 1];
                c[j] = 1.0;
                let s = BSpline {
                    t: window.clone(),
                    c,
                    k,
                    extrapolate: Extrapolate::Yes,
                };
                s.eval_nu(x, nu)
            })
            .collect();
        (lo, vals)
    }

    /// The values at `x` (in interval `l`) of the `k + 1` basis functions that are not zero there: de Boor's recurrence of
    /// [`Self::eval_hint`] for each unit coefficient vector, with the weights of the recurrence computed once for all of them, so
    /// every number is the one `eval` gives for that unit spline.
    fn unit_values(&self, x: f64, l: usize) -> Vec<f64> {
        let mut out = vec![0.0; self.k + 1];
        self.unit_values_into(x, l, &mut out);
        out
    }

    /// [`Self::unit_values`] into `out` (`k + 1` long).
    #[inline]
    fn unit_values_into(&self, x: f64, l: usize, out: &mut [f64]) {
        // the usual degrees with their loops unrolled
        match self.k {
            1 => self.unit_values_fixed::<1, 2>(x, l, out),
            2 => self.unit_values_fixed::<2, 3>(x, l, out),
            3 => self.unit_values_fixed::<3, 4>(x, l, out),
            4 => self.unit_values_fixed::<4, 5>(x, l, out),
            5 => self.unit_values_fixed::<5, 6>(x, l, out),
            k => unit_values_with(
                &self.t,
                k,
                x,
                l,
                &mut vec![0.0; k * (k + 1)],
                &mut vec![0.0; k + 1],
                out,
            ),
        }
    }

    #[inline]
    fn unit_values_fixed<const K: usize, const K1: usize>(
        &self,
        x: f64,
        l: usize,
        out: &mut [f64],
    ) {
        let mut alpha = [[0.0; K1]; K];
        let mut d = [0.0; K1];
        unit_values_with(&self.t, K, x, l, alpha.as_flattened_mut(), &mut d, out);
    }

    /// The first of the basis functions that are not zero at `x`, their values written into `out` (`k + 1` long): the values of
    /// [`Self::basis_row_hint`] with `nu = 0`, without the allocation.
    pub(super) fn basis_into(&mut self, x: f64, hint: &mut usize, out: &mut [f64]) -> usize {
        if x.is_nan() {
            let (lo, v) = self.basis_row_hint(x, 0, hint);
            out.copy_from_slice(&v);
            return lo;
        }
        let l = self.find_interval_hint(x, true, hint).unwrap_or(self.k);
        self.unit_values_into(x, l, out);
        l - self.k
    }

    /// The `nu`-th derivative at `x`.
    #[must_use]
    pub fn eval_nu(&self, x: f64, nu: usize) -> f64 {
        if nu > 0 {
            if nu > self.k {
                return 0.0;
            }
            return self.derivative(nu).eval(x);
        }
        self.eval(x)
    }

    /// The value at `x` (de Boor's algorithm).
    #[must_use]
    pub fn eval(&self, x: f64) -> f64 {
        self.eval_hint(x, &mut 0)
    }

    /// [`Self::eval`] with the interval of the previous point as a starting guess (see `find_interval_hint`).
    pub(super) fn eval_hint(&self, x: f64, hint: &mut usize) -> f64 {
        let (x, extra) = match self.extrapolate {
            Extrapolate::Periodic => {
                let (a, b) = (self.t[self.k], self.t[self.n()]);
                (a + (x - a).rem_euclid(b - a), true)
            }
            Extrapolate::Yes => (x, true),
            Extrapolate::No => (x, false),
        };
        let Some(l) = self.find_interval_hint(x, extra, hint) else {
            return f64::NAN;
        };
        let k = self.k;
        // the k + 1 coefficients of the interval, on the stack for the usual degrees
        let mut small = [0.0_f64; 8];
        let mut large;
        let d: &mut [f64] = if k < small.len() {
            small[..=k].copy_from_slice(&self.c[l - k..=l]);
            &mut small[..=k]
        } else {
            large = self.c[l - k..=l].to_vec();
            &mut large
        };
        for r in 1..=k {
            for j in (r..=k).rev() {
                let i = l - k + j;
                let denom = self.t[i + k + 1 - r] - self.t[i];
                let alpha = if denom == 0.0 {
                    0.0
                } else {
                    (x - self.t[i]) / denom
                };
                d[j] = (1.0 - alpha) * d[j - 1] + alpha * d[j];
            }
        }
        d[k]
    }

    /// The values at every `x`.
    #[must_use]
    pub fn eval_all(&self, x: &[f64]) -> Vec<f64> {
        let mut hint = 0;
        x.iter().map(|&v| self.eval_hint(v, &mut hint)).collect()
    }

    /// The B-spline of the `nu`-th derivative.
    #[must_use]
    pub fn derivative(&self, nu: usize) -> BSpline {
        let mut t = self.t.clone();
        let mut c: Vec<f64> = self.c.clone();
        let mut k = self.k;
        c.resize(
            t.len() - k - 1 + (self.c.len().saturating_sub(t.len() - k - 1)),
            0.0,
        );
        for _ in 0..nu {
            if k == 0 {
                return BSpline {
                    t: vec![t[0], t[t.len() - 1]],
                    c: vec![0.0],
                    k: 0,
                    extrapolate: self.extrapolate,
                };
            }
            let n = t.len() - k - 1;
            let new_c: Vec<f64> = (0..n - 1)
                .map(|i| {
                    let dt = t[i + k + 1] - t[i + 1];
                    if dt == 0.0 {
                        0.0
                    } else {
                        k as f64 * (c[i + 1] - c[i]) / dt
                    }
                })
                .collect();
            t = t[1..t.len() - 1].to_vec();
            c = new_c;
            k -= 1;
        }
        let n = t.len() - k - 1;
        c.resize(n.max(c.len()), 0.0);
        BSpline {
            t,
            c,
            k,
            extrapolate: self.extrapolate,
        }
    }

    /// The B-spline of the `nu`-th antiderivative (zero at the left end of the support).
    #[must_use]
    pub fn antiderivative(&self, nu: usize) -> BSpline {
        let mut t = self.t.clone();
        let mut c: Vec<f64> = self.c[..self.n()].to_vec();
        let mut k = self.k;
        for _ in 0..nu {
            let n = c.len();
            let mut cum = vec![0.0; n + 1];
            for j in 0..n {
                cum[j + 1] = cum[j] + c[j] * (t[j + k + 1] - t[j]) / (k as f64 + 1.0);
            }
            let mut nt = vec![t[0]];
            nt.extend_from_slice(&t);
            nt.push(t[t.len() - 1]);
            t = nt;
            c = cum;
            k += 1;
        }
        BSpline {
            t,
            c,
            k,
            extrapolate: self.extrapolate,
        }
    }

    /// The definite integral over `[a, b]`.
    ///
    /// # Errors
    /// None.
    pub fn integrate(&self, a: f64, b: f64, extrapolate: Option<Extrapolate>) -> Result<f64> {
        let extrapolate = extrapolate.unwrap_or(self.extrapolate);
        let (a, b, sign) = if a > b { (b, a, -1.0) } else { (a, b, 1.0) };
        let anti = self.antiderivative(1);
        let (lo, hi) = (self.t[self.k], self.t[self.n()]);
        if extrapolate == Extrapolate::Periodic {
            let period = hi - lo;
            let full = anti.eval_clamped(hi) - anti.eval_clamped(lo);
            let wrap = |v: f64| -> (f64, f64) {
                let q = ((v - lo) / period).floor();
                (q, v - q * period)
            };
            let (qa, ra) = wrap(a);
            let (qb, rb) = wrap(b);
            let part = |u: f64, w: f64| anti.eval_clamped(w) - anti.eval_clamped(u);
            let total = if qa == qb {
                part(ra, rb)
            } else {
                part(ra, hi) + (qb - qa - 1.0) * full + part(lo, rb)
            };
            return Ok(sign * total);
        }
        if extrapolate == Extrapolate::No && (a < lo || b > hi) {
            return Ok(sign * f64::NAN);
        }
        Ok(sign * (anti.eval_ext(b) - anti.eval_ext(a)))
    }

    fn eval_clamped(&self, x: f64) -> f64 {
        self.eval_ext(x)
    }

    /// The value with extrapolation of the end polynomials, whatever `self.extrapolate` says.
    fn eval_ext(&self, x: f64) -> f64 {
        let mut s = self.clone();
        s.extrapolate = Extrapolate::Yes;
        s.eval(x)
    }
}

/// The matrix of the B-spline basis functions at `x`: `B[i][j] = B_j(x_i)` (dense).
///
/// # Errors
/// `ValueError` if `x` is outside the base interval.
pub fn design_matrix(x: &[f64], t: &[f64], k: usize) -> Result<Vec<Vec<f64>>> {
    let n = t
        .len()
        .checked_sub(k + 1)
        .ok_or_else(|| value_error("Too few knots."))?;
    if x.iter().any(|&v| v < t[k] || v > t[n]) {
        return Err(value_error("Out of bounds w/ extrapolate=False"));
    }
    let mut unit = BSpline {
        t: t.to_vec(),
        c: vec![0.0; n],
        k,
        extrapolate: Extrapolate::No,
    };
    let mut rows = Vec::with_capacity(x.len());
    for &xv in x {
        let mut row = vec![0.0; n];
        // only the k + 1 basis functions of the interval of `xv` are not zero
        let l = unit.find_interval(xv, false).unwrap_or(k);
        for (slot, j) in row[l - k..=l].iter_mut().zip(l - k..=l) {
            unit.c[j] = 1.0;
            *slot = unit.eval(xv);
            unit.c[j] = 0.0;
        }
        rows.push(row);
    }
    Ok(rows)
}

/// The rows of a collocation matrix, each as its first column and `w` values from there.
struct Rows {
    lo: Vec<usize>,
    vals: Vec<f64>,
    w: usize,
}

/// Solves the collocation system `rows` for the right-hand sides `rhs`, which become the solutions.
fn solve_collocation(rows: &Rows, rhs: &mut [Vec<f64>], m: usize) -> Result<()> {
    let w = rows.w;
    // the widths of the band below and above the diagonal
    let (mut kl, mut ku) = (0_usize, 0_usize);
    for (r, lo) in rows.lo.iter().enumerate() {
        kl = kl.max(r.saturating_sub(*lo));
        ku = ku.max((lo + w).saturating_sub(r + 1));
    }
    let mut ab = vec![0.0; (kl + ku + 1) * m];
    for (r, (lo, vals)) in rows.lo.iter().zip(rows.vals.chunks_exact(w)).enumerate() {
        for (i, &v) in vals.iter().enumerate() {
            let col = lo + i;
            ab[(ku + r - col) * m + col] = v;
        }
    }
    crate::linalg::solve_band_columns(kl, ku, m, &ab, rhs)
}

/// A boundary condition of [`make_interp_spline`] at one end.
#[derive(Clone, Debug, PartialEq)]
pub enum SplineBc {
    /// The default: not-a-knot (knots chosen, no conditions).
    NotAKnot,
    /// The second derivative is zero (`k = 3`).
    Natural,
    /// The first derivative is zero.
    Clamped,
    /// Given derivatives `(order, value)`.
    Derivatives(Vec<(usize, f64)>),
}

fn not_a_knot(x: &[f64], k: usize) -> Vec<f64> {
    let n = x.len();
    let (k2, base): (usize, Vec<f64>) = if k % 2 == 1 {
        (k.div_ceil(2), x.to_vec())
    } else {
        (k / 2, (0..n - 1).map(|i| (x[i + 1] + x[i]) / 2.0).collect())
    };
    let mut t = vec![x[0]; k + 1];
    if base.len() > 2 * k2 {
        t.extend_from_slice(&base[k2..base.len() - k2]);
    }
    t.extend(std::iter::repeat_n(x[n - 1], k + 1));
    t
}

/// De Boor's recurrence for each of the `k + 1` unit coefficient vectors of the interval `l` (see `BSpline::unit_values`);
/// `alpha` is `k (k + 1)` long and `d` and `out` are `k + 1` long.
#[inline(always)]
fn unit_values_with(
    t: &[f64],
    k: usize,
    x: f64,
    l: usize,
    alpha: &mut [f64],
    d: &mut [f64],
    out: &mut [f64],
) {
    // alpha[(r - 1) * (k + 1) + j] for r in 1..=k, j in r..=k
    for r in 1..=k {
        for j in r..=k {
            let i = l - k + j;
            let denom = t[i + k + 1 - r] - t[i];
            alpha[(r - 1) * (k + 1) + j] = if denom == 0.0 {
                0.0
            } else {
                (x - t[i]) / denom
            };
        }
    }
    let d = &mut d[..=k];
    for (c, o) in out[..=k].iter_mut().enumerate() {
        d.fill(0.0);
        d[c] = 1.0;
        for r in 1..=k {
            let a = &alpha[(r - 1) * (k + 1)..r * (k + 1)];
            for j in (r..=k).rev() {
                d[j] = (1.0 - a[j]) * d[j - 1] + a[j] * d[j];
            }
        }
        *o = d[k];
    }
}

/// `scipy.interpolate.make_interp_spline(x, y, k, t, bc_type)`: the interpolating B-spline.
///
/// # Errors
/// `ValueError` for bad shapes, unsorted `x`, too few points, or a singular system.
pub fn make_interp_spline(
    x: &[f64],
    y: &[f64],
    k: usize,
    t: Option<&[f64]>,
    bc: (&SplineBc, &SplineBc),
) -> Result<BSpline> {
    let mut all = make_interp_splines(x, &[y], k, t, bc)?;
    Ok(all.remove(0))
}

/// [`make_interp_spline`] for several sets of values `ys` at the same `x`: the collocation matrix is built and factored once, and each
/// spline is what `make_interp_spline` gives for its values (the solves of the columns do not depend on one another).
///
/// # Errors
/// As [`make_interp_spline`].
pub(crate) fn make_interp_splines(
    x: &[f64],
    ys: &[&[f64]],
    k: usize,
    t: Option<&[f64]>,
    bc: (&SplineBc, &SplineBc),
) -> Result<Vec<BSpline>> {
    let n = x.len();
    if ys.iter().any(|y| y.len() != n) {
        return Err(value_error("Shapes of x and y are incompatible"));
    }
    if x.windows(2).any(|w| w[1] <= w[0]) {
        return Err(value_error(
            "Expect x to be a 1D strictly increasing sequence.",
        ));
    }
    if k == 0 {
        if bc.0 != &SplineBc::NotAKnot || bc.1 != &SplineBc::NotAKnot {
            return Err(value_error(
                "Too much info for k=0: bc_type can only be None.",
            ));
        }
        let mut kn = x.to_vec();
        kn.push(x[n - 1]);
        return ys
            .iter()
            .map(|y| BSpline::new(kn.clone(), y.to_vec(), 0, Extrapolate::Yes))
            .collect();
    }
    if k == 1 && t.is_none() && bc.0 == &SplineBc::NotAKnot && bc.1 == &SplineBc::NotAKnot {
        let mut kn = vec![x[0]];
        kn.extend_from_slice(x);
        kn.push(x[n - 1]);
        return ys
            .iter()
            .map(|y| BSpline::new(kn.clone(), y.to_vec(), 1, Extrapolate::Yes))
            .collect();
    }
    let conds = |b: &SplineBc| -> Vec<(usize, f64)> {
        match b {
            SplineBc::NotAKnot => Vec::new(),
            SplineBc::Natural => vec![(2, 0.0)],
            SplineBc::Clamped => vec![(1, 0.0)],
            SplineBc::Derivatives(d) => d.clone(),
        }
    };
    let (dl, dr) = (conds(bc.0), conds(bc.1));
    let knots: Vec<f64> = match t {
        Some(t) => t.to_vec(),
        None => {
            if dl.is_empty() && dr.is_empty() {
                not_a_knot(x, k)
            } else {
                // augmented knots
                let mut t = vec![x[0]; k];
                t.extend_from_slice(x);
                t.extend(std::iter::repeat_n(x[n - 1], k));
                t
            }
        }
    };
    let nt = knots.len();
    if dl.len() + dr.len() + n != nt - k - 1 {
        return Err(value_error(format!(
            "The number of derivatives at boundaries does not match: expected {}, got {}+{}",
            nt - k - 1 - n,
            dl.len(),
            dr.len()
        )));
    }
    let m = nt - k - 1;
    let mut unit = BSpline {
        t: knots.clone(),
        c: vec![0.0; m],
        k,
        extrapolate: Extrapolate::Yes,
    };
    // the rows of the collocation matrix, each as its first column and the k + 1 values that are not zero
    let mut rows = Rows {
        lo: Vec::with_capacity(m),
        vals: vec![0.0; m * (k + 1)],
        w: k + 1,
    };
    let mut hint = 0;
    let points = (dl.iter().map(|d| (x[0], d.0)))
        .chain(x.iter().map(|&xi| (xi, 0)))
        .chain(dr.iter().map(|d| (x[n - 1], d.0)));
    for ((xi, order), out) in points.zip(rows.vals.chunks_exact_mut(k + 1)) {
        let lo = if order == 0 {
            unit.basis_into(xi, &mut hint, out)
        } else {
            let (lo, v) = unit.basis_row(xi, order);
            out.copy_from_slice(&v);
            lo
        };
        rows.lo.push(lo);
    }
    // the right-hand sides: the boundary values, the data, the boundary values
    let mut rhs: Vec<Vec<f64>> = ys
        .iter()
        .map(|y| {
            let mut r = Vec::with_capacity(m);
            r.extend(dl.iter().map(|d| d.1));
            r.extend_from_slice(y);
            r.extend(dr.iter().map(|d| d.1));
            r
        })
        .collect();
    solve_collocation(&rows, &mut rhs, m)?;
    rhs.into_iter()
        .map(|c| BSpline::new(knots.clone(), c, k, Extrapolate::Yes))
        .collect()
}

/// `scipy.interpolate.make_lsq_spline(x, y, t, k, w)`: the least-squares B-spline with the given knots.
///
/// # Errors
/// `ValueError` for bad shapes, unsorted `x`, knots that do not satisfy the Schoenberg-Whitney conditions.
pub fn make_lsq_spline(
    x: &[f64],
    y: &[f64],
    t: &[f64],
    k: usize,
    w: Option<&[f64]>,
) -> Result<BSpline> {
    let n = t.len() - k - 1;
    if x.len() != y.len() || x.windows(2).any(|v| v[1] < v[0]) {
        return Err(value_error("Expect x to be a 1-D sorted array_like."));
    }
    if t[..=k].iter().any(|v| *v != t[0]) || t[n..].iter().any(|v| *v != t[t.len() - 1]) {
        return Err(value_error(format!(
            "First {} and last {} knots must be equal.",
            k + 1,
            k + 1
        )));
    }
    if x.len() < n {
        return Err(value_error(format!(
            "Need more x points than knots: {} < {n}",
            x.len()
        )));
    }
    let a = design_matrix(x, t, k)?;
    let w: Vec<f64> = w.map_or_else(|| vec![1.0; x.len()], <[f64]>::to_vec);
    let m = x.len();
    let flat: Vec<f64> = a
        .iter()
        .zip(&w)
        .flat_map(|(row, wi)| row.iter().map(move |v| v * wi))
        .collect();
    let am = NdArray::from_vec(flat, &[m, n])?;
    let bm = NdArray::from_values((0..m).map(|i| y[i] * w[i]).collect());
    let sol = crate::linalg::lstsq(&am, &bm, None)?;
    BSpline::new(t.to_vec(), sol.solution.to_vec(), k, Extrapolate::Yes)
}

#[cfg(test)]
mod shared_solve_tests {
    use super::*;

    #[test]
    fn shared_factorisation_gives_the_coefficients_of_separate_solves() {
        let x: Vec<f64> = (0..23)
            .map(|i| f64::from(i) + 0.1 * f64::from(i * i % 7))
            .collect();
        let ys: Vec<Vec<f64>> = (0..9)
            .map(|c| {
                (0..x.len())
                    .map(|i| ((i * 31 + c * 17) % 29) as f64 / 7.0 - 2.0 + (i as f64 * 0.3).sin())
                    .collect()
            })
            .collect();
        let refs: Vec<&[f64]> = ys.iter().map(Vec::as_slice).collect();
        let derivatives = SplineBc::Derivatives(vec![(1, 0.5)]);
        let bcs = [
            (SplineBc::NotAKnot, SplineBc::NotAKnot),
            (SplineBc::Natural, SplineBc::Natural),
            (SplineBc::Clamped, SplineBc::Derivatives(vec![(1, 0.25)])),
            (derivatives, SplineBc::Natural),
        ];
        for k in [1usize, 2, 3, 4, 5] {
            for (l, r) in &bcs {
                // the conditions need the degree to fit; skip the combinations the single call rejects too
                let single = make_interp_spline(&x, &ys[0], k, None, (l, r));
                let many = make_interp_splines(&x, &refs, k, None, (l, r));
                match (single, many) {
                    (Ok(_), Ok(many)) => {
                        for (y, s) in ys.iter().zip(&many) {
                            let one = make_interp_spline(&x, y, k, None, (l, r)).expect("single");
                            assert_eq!(one.t, s.t);
                            for (a, b) in one.c.iter().zip(&s.c) {
                                assert_eq!(a.to_bits(), b.to_bits(), "k={k} {l:?} {r:?}");
                            }
                        }
                    }
                    (Err(_), Err(_)) => {}
                    (a, b) => panic!("k={k}: {} vs {}", a.is_ok(), b.is_ok()),
                }
            }
        }
    }
}
