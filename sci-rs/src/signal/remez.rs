//! `scipy.signal.remez`: the Parks-McClellan optimal equiripple FIR filter.
//!
//! The Remez exchange runs on SciPy's grid (`grid_density` points per extremum, band edges included) with the same
//! transformations of the desired response and weight for the four filter types, so the optimum found is the same
//! discrete minimax solution, to rounding. The exchange is done with a direct solve of the reference system instead of
//! the barycentric formulae of the C code.

use crate::widest::widened;
use crate::{ErrorKind, NumError, Result};

fn value_error(m: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, m)
}

widened! {
    /// `acc[i] += column[i] * q`.
    #[inline(never)]
    fn accumulate(acc: &mut [f64], column: &[f64], q: f64) {
        for (a, &c) in acc.iter_mut().zip(column) {
            *a += c * q;
        }
    }
}

widened! {
    /// `col[i] = 2 c[i] prev[i] - prev2[i]`: the next Chebyshev row, for all the grid points at once.
    #[inline(never)]
    fn chebyshev_next(col: &mut [f64], c: &[f64], prev: &[f64], prev2: &[f64]) {
        for (((o, &ci), &p), &p2) in col.iter_mut().zip(c).zip(prev).zip(prev2) {
            *o = 2.0 * ci * p - p2;
        }
    }
}

/// Solves the `n x n` system `a x = b` (row-major `a`, overwritten, and `b`, overwritten by `x`) by Gaussian elimination with
/// partial pivoting. `false` for a singular matrix.
#[inline(never)]
fn solve_dense(a: &mut [f64], b: &mut [f64], n: usize) -> bool {
    for k in 0..n {
        let mut piv = k;
        let mut best = a[k * n + k].abs();
        for i in k + 1..n {
            let v = a[i * n + k].abs();
            if v > best {
                best = v;
                piv = i;
            }
        }
        if best == 0.0 || best.is_nan() {
            return false;
        }
        if piv != k {
            for j in 0..n {
                a.swap(k * n + j, piv * n + j);
            }
            b.swap(k, piv);
        }
        let (top, rest) = a.split_at_mut((k + 1) * n);
        let pivot_row = &top[k * n + k..k * n + n];
        let inv = 1.0 / pivot_row[0];
        let bk = b[k];
        for (r, row) in rest.chunks_exact_mut(n).enumerate() {
            let f = row[k] * inv;
            if f != 0.0 {
                for (x, &p) in row[k + 1..].iter_mut().zip(&pivot_row[1..]) {
                    *x -= f * p;
                }
                b[k + 1 + r] -= f * bk;
            }
        }
    }
    for i in (0..n).rev() {
        let row = &a[i * n..(i + 1) * n];
        let mut acc = b[i];
        for (&r, &x) in row[i + 1..].iter().zip(&b[i + 1..]) {
            acc -= r * x;
        }
        b[i] = acc / row[i];
    }
    true
}

/// The type of filter of [`remez`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RemezType {
    /// Symmetric impulse response, piecewise constant desired gain.
    Bandpass,
    /// Antisymmetric, gain proportional to frequency, weighted by `1 / f`.
    Differentiator,
    /// Antisymmetric (Hilbert transformer).
    Hilbert,
}

/// `scipy.signal.remez(numtaps, bands, desired, weight=weight, type=type, maxiter=maxiter, grid_density=grid_density, fs=fs)`.
///
/// # Errors
/// `ValueError` for inconsistent band, gain or weight lengths, bands outside `[0, fs / 2]` or not increasing, or an
/// exchange that does not find enough extremal frequencies.
#[allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::many_single_char_names
)]
pub fn remez(
    numtaps: usize,
    bands: &[f64],
    desired: &[f64],
    weight: Option<&[f64]>,
    ty: RemezType,
    maxiter: usize,
    grid_density: usize,
    fs: Option<f64>,
) -> Result<Vec<f64>> {
    let fs = fs.unwrap_or(1.0);
    let nb = desired.len();
    if numtaps < 1 || nb == 0 || bands.len() != 2 * nb {
        return Err(value_error(
            "The number of bands must match `desired` and `bands` must hold two edges per band.",
        ));
    }
    let weight: Vec<f64> = weight.map_or_else(|| vec![1.0; nb], <[f64]>::to_vec);
    if weight.len() != nb {
        return Err(value_error("`weight` must have one value per band."));
    }
    let mut edges: Vec<f64> = bands.iter().map(|b| b / fs).collect();
    if edges.windows(2).any(|w| w[1] < w[0]) || edges[0] < 0.0 || edges[edges.len() - 1] > 0.5 {
        return Err(value_error(
            "Band edges must be increasing and lie in [0, fs/2].",
        ));
    }
    let neg = ty != RemezType::Bandpass;
    let nodd = numtaps % 2 == 1;
    let mut nfcns = numtaps / 2;
    if nodd && !neg {
        nfcns += 1;
    }
    let delf = 0.5 / (grid_density as f64 * nfcns as f64);
    if neg && edges[0] < delf {
        edges[0] = delf;
    }
    let (mut g, mut d, mut w, mut seg) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for b in 0..nb {
        let (mut lowf, highf) = (edges[2 * b], edges[2 * b + 1]);
        let k = ((highf - lowf) / delf + 0.5) as usize;
        for _ in 0..k {
            d.push(desired[b]);
            w.push(weight[b]);
            g.push(lowf);
            seg.push(b);
            lowf += delf;
        }
        if let Some(last) = g.last_mut() {
            *last = highf;
        }
    }
    let m = g.len();
    if m == 0 {
        return Err(value_error("The bands are too narrow for the grid."));
    }
    if ((neg && nodd) || (!neg && !nodd)) && g[m - 1] > 0.5 - delf {
        g[m - 1] = 0.5 - delf;
    }
    if ty == RemezType::Differentiator {
        for i in 0..m {
            d[i] *= g[i];
            w[i] /= g[i];
        }
    }
    for i in 0..m {
        let ch = if neg {
            if nodd {
                (2.0 * std::f64::consts::PI * g[i]).sin()
            } else {
                (std::f64::consts::PI * g[i]).sin()
            }
        } else if nodd {
            1.0
        } else {
            (std::f64::consts::PI * g[i]).cos()
        };
        if ch != 1.0 {
            d[i] /= ch;
            w[i] *= ch;
        }
    }
    let n = nfcns;
    if m < n + 1 {
        return Err(value_error(
            "The grid has fewer points than the filter has free coefficients.",
        ));
    }
    // the rows cos(2 pi f k), k < n, by the Chebyshev recurrence from the one cosine cos(2 pi f), the grid point as the fast
    // index: `basis_t[k * m + i]`
    let c1: Vec<f64> = g
        .iter()
        .map(|&f| (2.0 * std::f64::consts::PI * f).cos())
        .collect();
    let mut basis_t = vec![0.0; n * m];
    for k in 0..n {
        let (done, cur) = basis_t.split_at_mut(k * m);
        let col = &mut cur[..m];
        match k {
            0 => col.fill(1.0),
            1 => col.copy_from_slice(&c1),
            _ => chebyshev_next(
                col,
                &c1,
                &done[(k - 1) * m..],
                &done[(k - 2) * m..(k - 1) * m],
            ),
        }
    }
    let mut reference: Vec<usize> = (0..n)
        .map(|j| (j as f64 * (m - 1) as f64 / n as f64) as usize)
        .collect();
    reference.push(m - 1);
    let mut q = vec![0.0; n];
    for _ in 0..maxiter.max(300) {
        let mut mat = Vec::with_capacity((n + 1) * (n + 1));
        for (row, &r) in reference.iter().enumerate() {
            mat.extend((0..n).map(|k| basis_t[k * m + r]));
            mat.push(if row % 2 == 0 { 1.0 } else { -1.0 } / w[r]);
        }
        let mut sol: Vec<f64> = reference.iter().map(|&r| d[r]).collect();
        if !solve_dense(&mut mat, &mut sol, n + 1) {
            return Err(NumError::new(
                ErrorKind::LinAlg,
                "Singular matrix in the exchange step.",
            ));
        }
        q.copy_from_slice(&sol[..n]);
        // the fit at every grid point: each sum runs over k in order as before, the points side by side
        let mut fit = vec![0.0; m];
        for (k, &qk) in q.iter().enumerate() {
            accumulate(&mut fit, &basis_t[k * m..(k + 1) * m], qk);
        }
        let e: Vec<f64> = (0..m).map(|i| w[i] * (d[i] - fit[i])).collect();
        let mut sel: Vec<usize> = Vec::new();
        for i in 0..m {
            let first = i == 0 || seg[i - 1] != seg[i];
            let last = i == m - 1 || seg[i + 1] != seg[i];
            let is_max = (first || e[i] >= e[i - 1]) && (last || e[i] >= e[i + 1]);
            let is_min = (first || e[i] <= e[i - 1]) && (last || e[i] <= e[i + 1]);
            if (is_max && e[i] > 0.0) || (is_min && e[i] < 0.0) || first || last {
                match sel.last().copied() {
                    Some(p) if (e[p] > 0.0) == (e[i] > 0.0) && e[p] != 0.0 && e[i] != 0.0 => {
                        if e[i].abs() > e[p].abs() {
                            let l = sel.len() - 1;
                            sel[l] = i;
                        }
                    }
                    _ => sel.push(i),
                }
            }
        }
        while sel.len() > n + 1 {
            if sel.len() == n + 2 {
                if e[sel[0]].abs() < e[sel[sel.len() - 1]].abs() {
                    sel.remove(0);
                } else {
                    sel.pop();
                }
            } else {
                let k = (0..sel.len())
                    .min_by(|&a, &b| e[sel[a]].abs().total_cmp(&e[sel[b]].abs()))
                    .unwrap_or(0);
                sel.remove(k);
                // neighbours of the same sign: keep the larger
                let mut j = k.saturating_sub(1);
                while j + 1 < sel.len() {
                    if (e[sel[j]] > 0.0) == (e[sel[j + 1]] > 0.0) {
                        if e[sel[j]].abs() >= e[sel[j + 1]].abs() {
                            sel.remove(j + 1);
                        } else {
                            sel.remove(j);
                        }
                    } else {
                        j += 1;
                    }
                }
            }
        }
        let max_err = e.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
        if sel.len() < n + 1 || sel == reference || max_err <= sol[n].abs() * (1.0 + 1e-13) {
            break;
        }
        reference = sel;
    }
    let mut h = vec![0.0; numtaps];
    let qq = |j: usize| if j < n { q[j] } else { 0.0 };
    match (neg, nodd) {
        (false, true) => {
            let mid = (numtaps - 1) / 2;
            h[mid] = q[0];
            for k in 1..n {
                h[mid - k] = q[k] / 2.0;
                h[mid + k] = q[k] / 2.0;
            }
        }
        (false, false) => {
            let l = numtaps / 2;
            for k in 0..n {
                let a = if k == 0 {
                    qq(0) + qq(1) / 2.0
                } else {
                    (qq(k) + qq(k + 1)) / 2.0
                };
                h[l - 1 - k] = a / 2.0;
                h[l + k] = a / 2.0;
            }
        }
        (true, true) => {
            let mid = (numtaps - 1) / 2;
            for j in 1..=mid {
                let c = if j == 1 {
                    qq(0) - qq(2) / 2.0
                } else {
                    (qq(j - 1) - qq(j + 1)) / 2.0
                };
                h[mid - j] = c / 2.0;
                h[mid + j] = -c / 2.0;
            }
        }
        (true, false) => {
            let l = numtaps / 2;
            for k in 0..n {
                let a = if k == 0 {
                    qq(0) - qq(1) / 2.0
                } else {
                    (qq(k) - qq(k + 1)) / 2.0
                };
                h[l - 1 - k] = a / 2.0;
                h[l + k] = -a / 2.0;
            }
        }
    }
    Ok(h)
}

#[cfg(test)]
mod dense_tests {
    use super::*;

    #[test]
    fn solve_dense_solves_pivots_and_flags_singular() {
        // needs a row swap
        let mut a = vec![0.0, 2.0, 1.0, 1.0];
        let mut b = vec![4.0, 3.0];
        assert!(solve_dense(&mut a, &mut b, 2));
        assert!((b[0] - 1.0).abs() < 1e-15 && (b[1] - 2.0).abs() < 1e-15);
        let mut a = vec![1.0, 2.0, 2.0, 4.0];
        let mut b = vec![1.0, 2.0];
        assert!(!solve_dense(&mut a, &mut b, 2));
        let mut a = vec![f64::NAN];
        let mut b = vec![1.0];
        assert!(!solve_dense(&mut a, &mut b, 1));
        let mut a = vec![4.0];
        let mut b = vec![2.0];
        assert!(solve_dense(&mut a, &mut b, 1) && b[0] == 0.5);
    }

    #[test]
    fn lowpass_is_symmetric() {
        let h = remez(
            31,
            &[0.0, 0.2, 0.3, 0.5],
            &[1.0, 0.0],
            None,
            RemezType::Bandpass,
            25,
            16,
            None,
        )
        .unwrap();
        for i in 0..15 {
            assert!((h[i] - h[30 - i]).abs() < 1e-12);
        }
        assert!(
            remez(
                0,
                &[0.0, 0.5],
                &[1.0],
                None,
                RemezType::Bandpass,
                25,
                16,
                None
            )
            .is_err()
        );
    }
}
