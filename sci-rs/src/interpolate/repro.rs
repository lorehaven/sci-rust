//! `generate_knots`, `make_splrep` and `make_splprep`: SciPy's Python re-implementation of FITPACK's smoothing
//! splines (`scipy/interpolate/_fitpack_repro.py`), for the default (not-a-knot, non-periodic) case.
//!
//! The knots are chosen as FITPACK does (a knot is added at the middle data point of the knot interval with the
//! largest residual sum) and the smoothing parameter `p` is found by FITPACK's rational-interpolation iteration.
//! SciPy factors the least-squares problems with banded Givens rotations; here they are solved with a dense
//! SVD least-squares routine, so coefficients agree to rounding of the conditioning, not bit for bit.

use num_rs::ndarray::NdArray;

use super::bspline::{BSpline, SplineBc, make_interp_spline};
use super::ppoly::Extrapolate;
use crate::linalg::lstsq;
use crate::{ErrorKind, NumError, Result};

const TOL: f64 = 0.001;
const MAXIT: usize = 20;

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// A vector-valued B-spline curve: the common knots and one coefficient vector per output (`c[i][d]`).
#[derive(Clone, Debug, PartialEq)]
pub struct CurveSpline {
    /// The knots.
    pub t: Vec<f64>,
    /// The coefficients, `len(t) - k - 1` rows of one value per coordinate.
    pub c: Vec<Vec<f64>>,
    /// The degree.
    pub k: usize,
}

impl CurveSpline {
    /// The point of the curve at the parameter `u`.
    ///
    /// # Errors
    /// `ValueError` for inconsistent knots.
    pub fn eval(&self, u: f64) -> Result<Vec<f64>> {
        let d = self.c.first().map_or(0, Vec::len);
        (0..d)
            .map(|j| {
                let col: Vec<f64> = self.c.iter().map(|row| row[j]).collect();
                Ok(BSpline::new(self.t.clone(), col, self.k, Extrapolate::Yes)?.eval(u))
            })
            .collect()
    }
}

/// The solution of a weighted least-squares spline problem.
struct Lsq {
    /// `c[i][d]`
    c: Vec<Vec<f64>>,
    /// The weighted squared residual of every data point, summed over the columns.
    residuals: Vec<f64>,
    fp: f64,
}

/// The rows of a banded system, one after the other in `vals`: row `n` has its values from column `lo[n]`, up to `end[n]`.
#[derive(Clone, Default)]
struct BandRows {
    lo: Vec<usize>,
    end: Vec<usize>,
    vals: Vec<f64>,
}

impl BandRows {
    fn len(&self) -> usize {
        self.lo.len()
    }

    fn row(&self, n: usize) -> &[f64] {
        let start = if n == 0 { 0 } else { self.end[n - 1] };
        &self.vals[start..self.end[n]]
    }

    fn push(&mut self, lo: usize, vals: impl IntoIterator<Item = f64>) {
        self.lo.push(lo);
        self.vals.extend(vals);
        self.end.push(self.vals.len());
    }

    /// The rows with their first columns.
    fn iter(&self) -> impl Iterator<Item = (usize, &[f64])> {
        (0..self.len()).map(|n| (self.lo[n], self.row(n)))
    }

    /// The length of the longest row.
    fn width(&self) -> usize {
        (0..self.len())
            .map(|n| self.row(n).len())
            .max()
            .unwrap_or(1)
    }
}

/// The upper triangular band `r` (`r[i * w + l]` is `R[i][i + l]`, `w` wide) and the transformed right-hand sides `z` (`d` per
/// row) of the banded system `rows` (the other entries are zero) with the right-hand sides `rhs` (`d` per row), by Givens
/// rotations as FITPACK does. `w` is the length of the longest row.
fn band_triangularize(
    rows: &BandRows,
    rhs: &[f64],
    nc: usize,
    w: usize,
    d: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut r = vec![0.0_f64; nc * w];
    let mut z = vec![0.0_f64; nc * d];
    // in order of the first column, so that the fill-in of a row stays near the row
    let mut order: Vec<usize> = (0..rows.len()).collect();
    order.sort_by_key(|&n| rows.lo[n]);
    let (mut h, mut yr) = (Vec::with_capacity(2 * w), vec![0.0; d]);
    for n in order {
        let lo = rows.lo[n];
        h.clear();
        h.extend_from_slice(rows.row(n));
        if d > 0 {
            yr.copy_from_slice(&rhs[n * d..(n + 1) * d]);
        }
        let mut j = 0;
        while j < h.len() {
            if h[j] != 0.0 {
                let i = lo + j;
                let ri = &mut r[i * w..(i + 1) * w];
                let (a, b) = (ri[0], h[j]);
                let rr = a.hypot(b);
                let (c, sn) = (a / rr, b / rr);
                ri[0] = rr;
                // the triangular row may reach past the end of the working row, which then grows
                let reach = w.min(nc - i);
                if reach > 1 && h.len() < j + reach {
                    h.resize(j + reach, 0.0);
                }
                if reach > 1 {
                    for (ra, hb) in ri[1..reach].iter_mut().zip(&mut h[j + 1..j + reach]) {
                        let (x, y) = (*ra, *hb);
                        *ra = c * x + sn * y;
                        *hb = c * y - sn * x;
                    }
                }
                for (za, yb) in z[i * d..(i + 1) * d].iter_mut().zip(&mut yr) {
                    let (x, y) = (*za, *yb);
                    *za = c * x + sn * y;
                    *yb = c * y - sn * x;
                }
            }
            j += 1;
        }
    }
    (r, z)
}

/// The least-squares solution (`d` values per column) of a banded system (see [`band_triangularize`]) by back substitution.
/// `None` when a diagonal of the triangular factor is zero to rounding (the rank is deficient: the minimum-norm solution of the
/// dense solver is wanted).
fn band_lsq(rows: &BandRows, rhs: &[f64], nc: usize, d: usize) -> Option<Vec<f64>> {
    let w = rows.width();
    let (r, z) = band_triangularize(rows, rhs, nc, w, d);
    let big = r
        .chunks_exact(w)
        .map(|row| row[0].abs())
        .fold(0.0_f64, f64::max);
    if r.chunks_exact(w).any(|row| row[0].abs() <= big * 1e-12) {
        return None;
    }
    let mut c = vec![0.0; nc * d];
    for i in (0..nc).rev() {
        let row = &r[i * w..(i + 1) * w];
        for dd in 0..d {
            let mut acc = z[i * d + dd];
            for l in 1..w.min(nc - i) {
                acc -= row[l] * c[(i + l) * d + dd];
            }
            c[i * d + dd] = acc / row[0];
        }
    }
    Some(c)
}

/// The least-squares solution of `rows` by [`band_lsq`], or by the dense solver when the rank is deficient.
fn solve_rows(rows: &BandRows, rhs: &[f64], nc: usize, d: usize) -> Result<Vec<f64>> {
    if let Some(c) = band_lsq(rows, rhs, nc, d) {
        return Ok(c);
    }
    let a = NdArray::from_vec(dense_rows(rows, nc), &[rows.len(), nc])?;
    let b = NdArray::from_vec(rhs.to_vec(), &[rows.len(), d])?;
    Ok(lstsq(&a, &b, None)?.solution.to_vec())
}

/// `sum_i vals[i] * c[lo + i][j]`: the fit of one data row in column `j` of `d`.
#[inline]
fn fit_of(vals: &[f64], c: &[f64], lo: usize, d: usize, j: usize) -> f64 {
    vals.iter()
        .enumerate()
        .map(|(i, a)| a * c[(lo + i) * d + j])
        .sum()
}

/// The rows of the weighted data matrix: for each point the k + 1 basis functions that are not zero there (the first of them
/// and the values), times the weight.
fn weighted_rows(x: &[f64], w: &[f64], t: &[f64], k: usize) -> Result<BandRows> {
    let nc = t.len() - k - 1;
    if x.iter().any(|&v| v < t[k] || v > t[nc]) {
        return Err(value_error("Out of bounds w/ extrapolate=False"));
    }
    let mut unit = BSpline {
        t: t.to_vec(),
        c: vec![0.0; nc],
        k,
        extrapolate: Extrapolate::Yes,
    };
    let m = x.len().min(w.len());
    let mut rows = BandRows {
        lo: Vec::with_capacity(m),
        end: (1..=m).map(|n| n * (k + 1)).collect(),
        vals: vec![0.0; m * (k + 1)],
    };
    let mut hint = 0;
    for ((&xi, &wi), out) in x.iter().zip(w).zip(rows.vals.chunks_exact_mut(k + 1)) {
        rows.lo.push(unit.basis_into(xi, &mut hint, out));
        for v in out {
            *v *= wi;
        }
    }
    Ok(rows)
}

/// The rows as a dense row-major matrix.
fn dense_rows(rows: &BandRows, nc: usize) -> Vec<f64> {
    let mut out = vec![0.0; rows.len() * nc];
    for (row, (lo, vals)) in out.chunks_exact_mut(nc).zip(rows.iter()) {
        row[lo..lo + vals.len()].copy_from_slice(vals);
    }
    out
}

/// The right-hand sides `y` times the weights, one row after the other.
fn weighted_values(y: &[Vec<f64>], w: &[f64]) -> Vec<f64> {
    y.iter()
        .zip(w)
        .flat_map(|(row, &wi)| row.iter().map(move |v| v * wi))
        .collect()
}

/// Least-squares spline coefficients for `x`, `y[i][d]`, weights `w` and knots `t`.
fn lsq_solve(x: &[f64], y: &[Vec<f64>], t: &[f64], k: usize, w: &[f64]) -> Result<Lsq> {
    let nc = t.len() - k - 1;
    let d = y[0].len();
    let rows = weighted_rows(x, w, t, k)?;
    let yw = weighted_values(y, w);
    let c = solve_rows(&rows, &yw, nc, d)?;
    let mut residuals = Vec::with_capacity(x.len());
    for (n, (lo, vals)) in rows.iter().enumerate() {
        let mut r = 0.0;
        for j in 0..d {
            r += (yw[n * d + j] - fit_of(vals, &c, lo, d, j)).powi(2);
        }
        residuals.push(r);
    }
    let fp = residuals.iter().sum();
    let c = (0..nc).map(|i| c[i * d..(i + 1) * d].to_vec()).collect();
    Ok(Lsq { c, residuals, fp })
}

/// The per-interval residual sums and numbers of data points `fpcurf` keeps while it adds knots.
#[derive(Clone, Debug)]
struct KnotState {
    fpint: Vec<f64>,
    nrdata: Vec<usize>,
}

/// FITPACK's bookkeeping of a knot interval split: the residual sums and point counts of every interval of `t`.
///
/// As in `fpcurf`, the residual of the data point that opens a knot interval is shared half and half with the
/// previous interval, and the first and last data points do not count towards the number of points.
fn knot_state(x: &[f64], t: &[f64], k: usize, residuals: &[f64]) -> KnotState {
    let (n, m) = (t.len(), x.len());
    let mut fp: Vec<f64> = Vec::new();
    let mut bounds: Vec<usize> = Vec::new();
    let mut l = k + 1;
    let mut fpart = 0.0;
    for (i, (&xi, &r)) in x.iter().zip(residuals).enumerate() {
        fpart += r;
        if l < n - k - 1 && xi >= t[l] {
            let half = r * 0.5;
            fp.push(fpart - half);
            fpart = half;
            bounds.push(i);
            l += 1;
        }
    }
    fp.push(fpart);
    let nrint = fp.len();
    let nrdata = (0..nrint)
        .map(|j| {
            let left = if j == 0 { 0 } else { bounds[j - 1] };
            let right = if j + 1 < nrint { bounds[j] } else { m - 1 };
            right.saturating_sub(left + 1)
        })
        .collect();
    KnotState { fpint: fp, nrdata }
}

/// FITPACK's `fpknot`: the data point in the middle of the interval with the largest residual sum (and at least one
/// interior point); the state is updated as `fpknot` does, with the sum split in proportion to the point counts.
fn fpknot_step(x: &[f64], state: &mut KnotState) -> f64 {
    let nrint = state.fpint.len();
    let (mut number, mut fpmax, mut maxpt, mut maxbeg) = (0, 0.0, 0, 0);
    let mut jbegin = 0;
    for j in 0..nrint {
        let jpoint = state.nrdata[j];
        if jpoint != 0 && state.fpint[j] > fpmax {
            fpmax = state.fpint[j];
            number = j;
            maxpt = jpoint;
            maxbeg = jbegin;
        }
        jbegin += jpoint + 1;
    }
    let ihalf = maxpt / 2 + 1;
    let knot = x[(maxbeg + ihalf).min(x.len() - 1)];
    state.fpint.insert(number + 1, 0.0);
    state.nrdata.insert(number + 1, 0);
    state.nrdata[number] = ihalf - 1;
    state.nrdata[number + 1] = maxpt - ihalf;
    let am = maxpt as f64;
    state.fpint[number] = fpmax * state.nrdata[number] as f64 / am;
    state.fpint[number + 1] = fpmax * state.nrdata[number + 1] as f64 / am;
    knot
}

fn insert_knot(t: &[f64], new: f64) -> Vec<f64> {
    let idx = t.partition_point(|&v| v < new);
    let mut out = t[..idx].to_vec();
    out.push(new);
    out.extend_from_slice(&t[idx..]);
    out
}

fn not_a_knot(x: &[f64], k: usize) -> Vec<f64> {
    let (k2, base): (usize, Vec<f64>) = if k % 2 == 1 {
        (k.div_ceil(2), x.to_vec())
    } else {
        (k / 2, x.windows(2).map(|w| (w[0] + w[1]) / 2.0).collect())
    };
    let mut t = vec![x[0]; k + 1];
    t.extend_from_slice(&base[k2..base.len() - k2]);
    t.extend(std::iter::repeat_n(x[x.len() - 1], k + 1));
    t
}

struct Problem<'a> {
    x: &'a [f64],
    y: Vec<Vec<f64>>,
    w: Vec<f64>,
    xb: f64,
    xe: f64,
    k: usize,
    s: f64,
}

/// The knot vectors tried, and whether the run stopped at the capped number of knots `cap` without reaching `s`.
fn generate_impl(
    p: &Problem<'_>,
    nest: Option<usize>,
    incremental: bool,
    cap: Option<usize>,
) -> Result<(Vec<Vec<f64>>, bool)> {
    let (x, k, s) = (p.x, p.k, p.s);
    let acc = s * TOL;
    let m = x.len();
    let nest = match nest {
        None => (m + k + 1).max(2 * k + 3),
        Some(v) if v < 2 * (k + 1) => {
            return Err(value_error(format!(
                "`nest` too small: nest = {v} < 2*(k+1) = {}.",
                2 * (k + 1)
            )));
        }
        Some(v) => v,
    };
    let (nmin, nmax) = (2 * (k + 1), m + k + 1);
    let mut out = Vec::new();
    let mut fp = 0.0;
    let mut t: Vec<f64> = std::iter::repeat_n(p.xb, k + 1)
        .chain(std::iter::repeat_n(p.xe, k + 1))
        .collect();
    let mut n = t.len();
    let mut nplus = 1_usize;
    for _ in 0..m {
        out.push(t.clone());
        let fpold = fp;
        let sol = lsq_solve(x, &p.y, &t, k, &p.w)?;
        if sol.residuals.iter().sum::<f64>().is_nan() {
            return Err(value_error(
                "A theoretically impossible result when finding a smoothing spline with fixed knots.",
            ));
        }
        fp = sol.fp;
        let fpms = fp - s;
        if fpms.abs() < acc || fpms < 0.0 {
            return Ok((out, false));
        }
        if cap == Some(n) {
            return Ok((out, true));
        }
        if n == nmin {
            nplus = 1;
        } else {
            let delta = fpold - fp;
            let npl1 = if delta > acc {
                (nplus as f64 * fpms / delta) as usize
            } else {
                nplus * 2
            };
            nplus = (nplus * 2).min(npl1.max(nplus / 2).max(1));
        }
        let mut state = knot_state(x, &t, k, &sol.residuals);
        for j in 0..nplus {
            let new = fpknot_step(x, &mut state);
            t = insert_knot(&t, new);
            n = t.len();
            if n >= nmax {
                out.push(not_a_knot(x, k));
                return Ok((out, false));
            }
            if n >= nest {
                out.push(t.clone());
                return Ok((out, false));
            }
            if cap == Some(n) {
                break;
            }
            if j < nplus - 1 && !incremental {
                // make_splrep recomputes the residuals after every added knot, fpcurf only splits the sums
                let residuals = lsq_solve(x, &p.y, &t, k, &p.w)?.residuals;
                state = knot_state(x, &t, k, &residuals);
            }
        }
    }
    Ok((out, false))
}

fn prodd(t: &[f64], i: usize, j: usize, k: usize) -> f64 {
    (0..k + 2)
        .filter(|&s| i + s != j)
        .map(|s| t[j] - t[i + s])
        .product()
}

/// The discontinuity jumps of the `k`-th derivative of the B-splines at the interior knots (`(nrint - 1) x (k + 2)`).
fn disc(t: &[f64], k: usize) -> Vec<Vec<f64>> {
    let n = t.len();
    let delta = t[n - k - 1] - t[k];
    let nrint = n - 2 * k - 1;
    let scale = (delta / nrint as f64).powi(k as i32);
    (0..nrint - 1)
        .map(|jj| {
            let j = jj + k + 1;
            (0..k + 2)
                .map(|ii| {
                    let i = jj + ii;
                    (t[i + k + 1] - t[i]) / prodd(t, i, j, k) * scale
                })
                .collect()
        })
        .collect()
}

/// FITPACK's `fprati`: the next iterate of the rational interpolation of `f(p)`.
fn fprati(p1: f64, f1: f64, p2: f64, f2: f64, p3: f64, f3: f64) -> f64 {
    let h1 = f1 * (f2 - f3);
    let h2 = f2 * (f3 - f1);
    let h3 = f3 * (f1 - f2);
    if p3.is_infinite() {
        return -(p2 * h1 + p1 * h2) / h3;
    }
    -(p1 * p2 * h3 + p2 * p3 * h1 + p1 * p3 * h2) / (p1 * h1 + p2 * h2 + p3 * h3)
}

fn fpcheck(x: &[f64], t: &[f64], k: usize) -> Result<()> {
    let (m, n) = (x.len(), t.len());
    if n < 2 * k + 2 || !(k < n - k - 1 && n - k - 1 <= m) {
        return Err(value_error(format!(
            "Need k+1 <= n-k-1 <= m. Got m = {m}, n = {n}, k = {k}."
        )));
    }
    let nk1 = n - k - 1;
    if t[..=k].windows(2).any(|w| w[0] > w[1]) || t[nk1..].windows(2).any(|w| w[0] > w[1]) {
        return Err(value_error("The first and last k knots must be ordered."));
    }
    if t[k + 1..n - k].windows(2).any(|w| w[1] <= w[0])
        || t[k + 1] <= t[k]
        || t[n - k - 1] <= t[n - k - 2]
    {
        return Err(value_error("Internal knots must be distinct."));
    }
    if x[0] < t[k] || x[m - 1] > t[n - k - 1] {
        return Err(value_error("Out of bounds: x outside the knot interval."));
    }
    let mesg = "Schoenberg-Whitney condition is violated.";
    if x[0] >= t[k + 1] || x[m - 1] <= t[n - k - 2] {
        return Err(value_error(mesg));
    }
    if n < k + 3 + 2 {
        return Ok(());
    }
    let nk3 = n - k - 3;
    let mut l = k + 1;
    for j in 1..=nk3 {
        let tj = t[j];
        l += 1;
        let tl = t[l];
        let i = x.iter().position(|&v| v > tj).unwrap_or(0);
        if i >= m - 1 || x[i] >= tl {
            return Err(value_error(mesg));
        }
    }
    Ok(())
}

fn make_impl(
    p: &Problem<'_>,
    t: Option<&[f64]>,
    nest: Option<usize>,
    incremental: bool,
    capped: bool,
) -> Result<CurveSpline> {
    let (x, k, s) = (p.x, p.k, p.s);
    let acc = s * TOL;
    let t: Vec<f64> = match t {
        None => {
            // `UnivariateSpline` starts with room for max(m / 2, 2 (k + 1)) knots and, if that runs out before `s` is
            // reached, starts again with the maximal number
            let cap = (incremental && capped).then(|| (x.len() / 2).max(2 * (k + 1)));
            let (mut out, hit) = generate_impl(p, nest, incremental, cap)?;
            if hit {
                out = generate_impl(p, nest, incremental, None)?.0;
            }
            out.pop()
                .ok_or_else(|| value_error("no knots were generated"))?
        }
        Some(t) => {
            if nest.is_some() {
                return Err(value_error("Either supply `t` or `nest`."));
            }
            fpcheck(x, t, k)?;
            t.to_vec()
        }
    };
    let finish = |t: Vec<f64>, c: Vec<Vec<f64>>| CurveSpline { t, c, k };
    if t.len() == 2 * (k + 1) {
        let sol = lsq_solve(x, &p.y, &t, k, &p.w)?;
        return Ok(finish(t, sol.c));
    }
    let nc = t.len() - k - 1;
    // the initial p: nc over the sum of the diagonal of the triangular factor of the data matrix
    let data_rows = weighted_rows(x, &p.w, &t, k)?;
    let (rfac, _) = band_triangularize(&data_rows, &[], nc, k + 1, 0);
    let diag_sum: f64 = rfac.chunks_exact(k + 1).map(|row| row[0].abs()).sum();
    let p0 = nc as f64 / diag_sum;

    let fpinf = lsq_solve(x, &p.y, &t, k, &p.w)?.fp - s;
    let t0: Vec<f64> = std::iter::repeat_n(p.xb, k + 1)
        .chain(std::iter::repeat_n(p.xe, k + 1))
        .collect();
    let fp0 = lsq_solve(x, &p.y, &t0, k, &p.w)?.fp - s;

    let jumps = disc(&t, k);
    let d = p.y[0].len();
    let mut last_c: Vec<f64> = Vec::new();
    let yw = weighted_values(&p.y, &p.w);
    let mut f = |pp: f64| -> Result<f64> {
        // augmented least squares: the rows of the jump matrix scaled by 1/p are appended with zero right-hand side
        let mut rows = data_rows.clone();
        for (jj, jr) in jumps.iter().enumerate() {
            rows.push(jj, jr.iter().map(|v| v / pp));
        }
        let mut rhs = yw.clone();
        rhs.resize(rows.len() * d, 0.0);
        let c = solve_rows(&rows, &rhs, nc, d)?;
        let mut fp = 0.0;
        for (n, (lo, vals)) in data_rows.iter().enumerate() {
            for j in 0..d {
                fp += (yw[n * d + j] - fit_of(vals, &c, lo, d, j)).powi(2);
            }
        }
        last_c = c;
        Ok(fp - s)
    };
    // root_rati
    let (con1, con9, con4) = (0.1, 0.9, 0.04);
    let (mut ich1, mut ich3) = (0, 0);
    let (mut p1, mut f1) = (0.0, fp0);
    let (mut p3, mut f3) = (f64::INFINITY, fpinf);
    let mut pcur = p0;
    for _ in 0..MAXIT {
        let (p2, f2) = (pcur, f(pcur)?);
        if f2.abs() < acc {
            break;
        }
        if ich3 == 0 {
            if f2 - f3 <= acc {
                p3 = p2;
                f3 = f2;
                pcur *= con4;
                if pcur <= p1 {
                    pcur = p1 * con9 + p2 * con1;
                }
                continue;
            } else if f2 < 0.0 {
                ich3 = 1;
            }
        }
        if ich1 == 0 {
            if f1 - f2 <= acc {
                p1 = p2;
                f1 = f2;
                pcur /= con4;
                if p3.is_finite() && pcur <= p3 {
                    pcur = p2 * con1 + p3 * con9;
                }
                continue;
            } else if f2 > 0.0 {
                ich1 = 1;
            }
        }
        if f1 <= f2 || f2 <= f3 {
            break;
        }
        pcur = fprati(p1, f1, p2, f2, p3, f3);
        if f2 < 0.0 {
            p3 = p2;
            f3 = f2;
        } else {
            p1 = p2;
            f1 = f2;
        }
    }
    let last_c = last_c.chunks(d.max(1)).map(<[f64]>::to_vec).collect();
    Ok(finish(t, last_c))
}

fn check_inputs(x: &[f64], w: Option<&[f64]>, s: f64, m_y: usize) -> Result<Vec<f64>> {
    let w = w.map_or_else(|| vec![1.0; x.len()], <[f64]>::to_vec);
    if w.iter().any(|&v| v < 0.0) {
        return Err(value_error("Weights must be non-negative"));
    }
    if w.iter().sum::<f64>() == 0.0 {
        return Err(value_error("All weights are zero."));
    }
    if w.len() != x.len() || x.len() != m_y {
        return Err(value_error(
            "Data is incompatible: x, y and w must have the same length.",
        ));
    }
    if x.windows(2).any(|v| v[1] < v[0]) {
        return Err(value_error("Expect `x` to be an ordered 1D sequence."));
    }
    if s < 0.0 {
        return Err(value_error(format!(
            "`s` must be non-negative. Got s = {s}"
        )));
    }
    Ok(w)
}

/// `scipy.interpolate.generate_knots(x, y, w=w, xb=xb, xe=xe, k=k, s=s, nest=nest)`: the successive knot vectors tried on
/// the way to the smoothing spline.
///
/// # Errors
/// `ValueError` for inconsistent inputs, a negative `s`, or `nest` below `2 (k + 1)`.
pub fn generate_knots(
    x: &[f64],
    y: &[f64],
    w: Option<&[f64]>,
    bounds: (Option<f64>, Option<f64>),
    k: usize,
    s: f64,
    nest: Option<usize>,
) -> Result<Vec<Vec<f64>>> {
    if s == 0.0 {
        if nest.is_some() || w.is_some() {
            return Err(value_error("s == 0 is interpolation only"));
        }
        return Ok(vec![not_a_knot(x, k)]);
    }
    let w = check_inputs(x, w, s, y.len())?;
    let xb = bounds
        .0
        .unwrap_or_else(|| x.iter().copied().fold(f64::INFINITY, f64::min));
    let xe = bounds
        .1
        .unwrap_or_else(|| x.iter().copied().fold(f64::NEG_INFINITY, f64::max));
    let p = Problem {
        x,
        y: y.iter().map(|&v| vec![v]).collect(),
        w,
        xb,
        xe,
        k,
        s,
    };
    Ok(generate_impl(&p, nest, false, None)?.0)
}

/// `scipy.interpolate.make_splrep(x, y, w=w, xb=xb, xe=xe, k=k, s=s, t=t, nest=nest)` with the default (not-a-knot)
/// boundary condition: `s = 0` interpolates, otherwise FITPACK's smoothing spline with `sum (w (y - spl(x)))^2 <= s`.
///
/// # Errors
/// `ValueError` for inconsistent inputs, `s = 0` together with `t`, `w` or `nest`, or knots that violate the
/// Schoenberg-Whitney conditions.
#[allow(clippy::too_many_arguments)]
pub fn make_splrep(
    x: &[f64],
    y: &[f64],
    w: Option<&[f64]>,
    bounds: (Option<f64>, Option<f64>),
    k: usize,
    s: f64,
    t: Option<&[f64]>,
    nest: Option<usize>,
) -> Result<BSpline> {
    if s == 0.0 {
        if t.is_some() || w.is_some() || nest.is_some() {
            return Err(value_error("s==0 is for interpolation only"));
        }
        return make_interp_spline(x, y, k, None, (&SplineBc::NotAKnot, &SplineBc::NotAKnot));
    }
    let w = check_inputs(x, w, s, y.len())?;
    let xb = bounds
        .0
        .unwrap_or_else(|| x.iter().copied().fold(f64::INFINITY, f64::min));
    let xe = bounds
        .1
        .unwrap_or_else(|| x.iter().copied().fold(f64::NEG_INFINITY, f64::max));
    let p = Problem {
        x,
        y: y.iter().map(|&v| vec![v]).collect(),
        w,
        xb,
        xe,
        k,
        s,
    };
    let spl = make_impl(&p, t, nest, false, false)?;
    BSpline::new(
        spl.t,
        spl.c.iter().map(|r| r[0]).collect(),
        k,
        Extrapolate::Yes,
    )
}

/// `scipy.interpolate.make_splprep(x, w=w, u=u, ub=ub, ue=ue, k=k, s=s, t=t, nest=nest)` with the default boundary
/// condition: a smoothing spline curve through the points `x[i][d]`, and the parameter values `u` used.
///
/// # Errors
/// As [`make_splrep`].
#[allow(clippy::too_many_arguments)]
pub fn make_splprep(
    x: &[Vec<f64>],
    w: Option<&[f64]>,
    u: Option<&[f64]>,
    bounds: (Option<f64>, Option<f64>),
    k: usize,
    s: f64,
    t: Option<&[f64]>,
    nest: Option<usize>,
) -> Result<(CurveSpline, Vec<f64>)> {
    if x.len() < 2 || x.iter().any(|r| r.len() != x[0].len()) {
        return Err(value_error(
            "`x` must hold at least two points of equal dimension.",
        ));
    }
    let u: Vec<f64> = if let Some(u) = u {
        u.to_vec()
    } else {
        let mut acc = 0.0;
        let mut cum = vec![0.0];
        for pair in x.windows(2) {
            acc += pair[0]
                .iter()
                .zip(&pair[1])
                .map(|(a, b)| (b - a).powi(2))
                .sum::<f64>()
                .sqrt();
            cum.push(acc);
        }
        cum.iter().map(|v| v / acc).collect()
    };
    if s == 0.0 {
        if t.is_some() || w.is_some() || nest.is_some() {
            return Err(value_error("s==0 is for interpolation only"));
        }
        let d = x[0].len();
        let cols: Vec<BSpline> = (0..d)
            .map(|j| {
                let col: Vec<f64> = x.iter().map(|r| r[j]).collect();
                make_interp_spline(
                    &u,
                    &col,
                    k,
                    None,
                    (&SplineBc::NotAKnot, &SplineBc::NotAKnot),
                )
            })
            .collect::<Result<_>>()?;
        let c = (0..cols[0].c.len())
            .map(|i| cols.iter().map(|b| b.c[i]).collect())
            .collect();
        return Ok((
            CurveSpline {
                t: cols[0].t.clone(),
                c,
                k,
            },
            u,
        ));
    }
    let w = check_inputs(&u, w, s, x.len())?;
    let ub = bounds
        .0
        .unwrap_or_else(|| u.iter().copied().fold(f64::INFINITY, f64::min));
    let ue = bounds
        .1
        .unwrap_or_else(|| u.iter().copied().fold(f64::NEG_INFINITY, f64::max));
    let p = Problem {
        x: &u,
        y: x.to_vec(),
        w,
        xb: ub,
        xe: ue,
        k,
        s,
    };
    let spl = make_impl(&p, t, nest, false, false)?;
    Ok((spl, u))
}

/// `scipy.interpolate.UnivariateSpline` and `LSQUnivariateSpline`: a FITPACK (`curfit`) spline of degree `k` fitted
/// to weighted data, either smoothing (`s`) or by least squares on given interior knots.
#[derive(Clone, Debug, PartialEq)]
pub struct UnivariateSpline {
    spline: BSpline,
    fp: f64,
}

/// `scipy.interpolate.LSQUnivariateSpline`: see [`UnivariateSpline::lsq`].
pub type LsqUnivariateSpline = UnivariateSpline;

impl UnivariateSpline {
    /// `UnivariateSpline(x, y, w=w, bbox=bbox, k=k, s=s)`; `s` defaults to the number of points.
    ///
    /// Unlike [`make_splrep`], FITPACK adds several knots per pass from the residual sums split in proportion to the point
    /// counts rather than recomputed, so the knots of the two can differ.
    ///
    /// # Errors
    /// `ValueError` for inconsistent inputs, a non-increasing `x` with `s > 0`, or `k` outside `1..=5`.
    pub fn new(
        x: &[f64],
        y: &[f64],
        w: Option<&[f64]>,
        bbox: (Option<f64>, Option<f64>),
        k: usize,
        s: Option<f64>,
    ) -> Result<Self> {
        if !(1..=5).contains(&k) {
            return Err(value_error(format!("k must be 1 <= k <= 5, got {k}")));
        }
        if x.len() <= k {
            return Err(value_error("m > k must hold"));
        }
        let s = s.unwrap_or(x.len() as f64);
        let xb = bbox.0.unwrap_or(x[0]);
        let xe = bbox.1.unwrap_or(x[x.len() - 1]);
        if s > 0.0 && x.windows(2).any(|v| v[1] <= v[0]) {
            return Err(value_error("x must be increasing if s > 0"));
        }
        if s == 0.0 {
            if x.windows(2).any(|v| v[1] <= v[0]) {
                return Err(value_error("x must be strictly increasing if s = 0"));
            }
            let spline =
                make_interp_spline(x, y, k, None, (&SplineBc::NotAKnot, &SplineBc::NotAKnot))?;
            return Ok(Self { spline, fp: 0.0 });
        }
        let w = check_inputs(x, w, s, y.len())?;
        let p = Problem {
            x,
            y: y.iter().map(|&v| vec![v]).collect(),
            w,
            xb,
            xe,
            k,
            s,
        };
        let fit = make_impl(&p, None, None, true, true)?;
        let c: Vec<f64> = fit.c.iter().map(|r| r[0]).collect();
        let spline = BSpline::new(fit.t.clone(), c.clone(), k, Extrapolate::Yes)?;
        let fp = x
            .iter()
            .zip(y)
            .zip(&p.w)
            .map(|((&xi, &yi), &wi)| (wi * (yi - spline.eval(xi))).powi(2))
            .sum();
        Ok(Self { spline, fp })
    }

    /// `LSQUnivariateSpline(x, y, t, w=w, bbox=bbox, k=k)`: the least-squares spline with the interior knots `t`.
    ///
    /// # Errors
    /// `ValueError` for inconsistent inputs, or knots that are not strictly increasing, lie outside `bbox` or
    /// violate the Schoenberg-Whitney conditions.
    pub fn lsq(
        x: &[f64],
        y: &[f64],
        t: &[f64],
        w: Option<&[f64]>,
        bbox: (Option<f64>, Option<f64>),
        k: usize,
    ) -> Result<Self> {
        if !(1..=5).contains(&k) {
            return Err(value_error(format!("k must be 1 <= k <= 5, got {k}")));
        }
        let xb = bbox.0.unwrap_or(x[0]);
        let xe = bbox.1.unwrap_or(x[x.len() - 1]);
        let w = check_inputs(x, w, 1.0, y.len())?;
        if t.windows(2).any(|v| v[1] <= v[0])
            || t.first().is_some_and(|&v| v <= xb)
            || t.last().is_some_and(|&v| v >= xe)
        {
            return Err(value_error(
                "Interior knots t must satisfy Schoenberg-Whitney conditions",
            ));
        }
        let mut full = vec![xb; k + 1];
        full.extend_from_slice(t);
        full.extend(std::iter::repeat_n(xe, k + 1));
        fpcheck(x, &full, k)?;
        let y2: Vec<Vec<f64>> = y.iter().map(|&v| vec![v]).collect();
        let sol = lsq_solve(x, &y2, &full, k, &w)?;
        let spline = BSpline::new(
            full,
            sol.c.iter().map(|r| r[0]).collect(),
            k,
            Extrapolate::Yes,
        )?;
        Ok(Self { spline, fp: sol.fp })
    }

    /// The spline at `x` (`ext = 0`: extrapolated).
    #[must_use]
    pub fn eval(&self, x: f64) -> f64 {
        self.spline.eval(x)
    }

    /// The `nu`-th derivative at `x`.
    #[must_use]
    pub fn eval_nu(&self, x: f64, nu: usize) -> f64 {
        self.spline.eval_nu(x, nu)
    }

    /// The integral over `[a, b]`.
    ///
    /// # Errors
    /// `ValueError` as [`BSpline::integrate`].
    pub fn integral(&self, a: f64, b: f64) -> Result<f64> {
        self.spline.integrate(a, b, Some(Extrapolate::Yes))
    }

    /// The knots including the two boundary knots (`get_knots`).
    #[must_use]
    pub fn get_knots(&self) -> Vec<f64> {
        let (k, n) = (self.spline.k, self.spline.t.len());
        self.spline.t[k..n - k].to_vec()
    }

    /// The B-spline coefficients (`get_coeffs`).
    #[must_use]
    pub fn get_coeffs(&self) -> Vec<f64> {
        self.spline.c.clone()
    }

    /// The weighted sum of squared residuals (`get_residual`).
    #[must_use]
    pub fn get_residual(&self) -> f64 {
        self.fp
    }

    /// The underlying B-spline.
    #[must_use]
    pub fn spline(&self) -> &BSpline {
        &self.spline
    }
}

/// What [`splprep`] returns.
#[derive(Clone, Debug, PartialEq)]
pub struct SplprepResult {
    /// The curve.
    pub curve: CurveSpline,
    /// The parameter values of the data.
    pub u: Vec<f64>,
    /// The weighted sum of squared residuals.
    pub fp: f64,
}

/// `scipy.interpolate.splprep(x, w=w, u=u, ub=ub, ue=ue, k=k, s=s, nest=nest)`: FITPACK's `parcur`, a smoothing spline
/// curve through the points `x[i][d]`. The parameter defaults to the normalised chord length, and `s` to
/// `m - sqrt(2 m)`.
///
/// # Errors
/// `ValueError` for inconsistent inputs, `k` outside `1..=5`, or fewer than `k + 1` points.
pub fn splprep(
    x: &[Vec<f64>],
    w: Option<&[f64]>,
    u: Option<&[f64]>,
    bounds: (Option<f64>, Option<f64>),
    k: usize,
    s: Option<f64>,
    nest: Option<usize>,
) -> Result<SplprepResult> {
    let m = x.len();
    if !(1..=5).contains(&k) || m <= k {
        return Err(value_error("1 <= k <= 5 and m > k must hold"));
    }
    if x.iter().any(|r| r.len() != x[0].len()) {
        return Err(value_error("all points must have the same dimension"));
    }
    let s = s.unwrap_or(m as f64 - (2.0 * m as f64).sqrt());
    let (curve, u) = if s == 0.0 {
        let (c, u) = make_splprep(x, w, u, bounds, k, 0.0, None, nest)?;
        (c, u)
    } else {
        let u: Vec<f64> = if let Some(u) = u {
            u.to_vec()
        } else {
            let mut acc = 0.0;
            let mut cum = vec![0.0];
            for pair in x.windows(2) {
                acc += pair[0]
                    .iter()
                    .zip(&pair[1])
                    .map(|(a, b)| (b - a).powi(2))
                    .sum::<f64>()
                    .sqrt();
                cum.push(acc);
            }
            cum.iter().map(|v| v / acc).collect()
        };
        let w = check_inputs(&u, w, s, m)?;
        let ub = bounds.0.unwrap_or(u[0]);
        let ue = bounds.1.unwrap_or(u[m - 1]);
        let p = Problem {
            x: &u,
            y: x.to_vec(),
            w,
            xb: ub,
            xe: ue,
            k,
            s,
        };
        (make_impl(&p, None, nest, true, false)?, u)
    };
    let wv = w.map_or_else(|| vec![1.0; m], <[f64]>::to_vec);
    let mut fp = 0.0;
    for (i, &ui) in u.iter().enumerate() {
        let pt = curve.eval(ui)?;
        fp += pt
            .iter()
            .zip(&x[i])
            .map(|(a, b)| (wv[i] * (b - a)).powi(2))
            .sum::<f64>();
    }
    Ok(SplprepResult { curve, u, fp })
}
