//! Integration of sampled data and fixed-order Gaussian quadrature: `trapezoid`, `cumulative_trapezoid`, `simpson`,
//! `cumulative_simpson`, `romb`, `fixed_quad`.

use num_rs::ndarray::NdArray;

use super::lanes::{map_lanes, value_error};
use crate::Result;

/// The sample spacing: a constant, or the positions of the samples (one-dimensional, as long as the lanes).
#[derive(Clone, Copy, Debug)]
pub enum Spacing<'a> {
    /// Evenly spaced samples `dx` apart.
    Dx(f64),
    /// The positions of the samples.
    X(&'a [f64]),
}

impl Spacing<'_> {
    /// The gaps between neighbours, for `n` samples.
    fn gaps(self, n: usize) -> Result<Vec<f64>> {
        match self {
            Spacing::Dx(d) => Ok(vec![d; n.saturating_sub(1)]),
            Spacing::X(x) => {
                if x.len() != n {
                    return Err(value_error(
                        "If given, length of x along axis must be the same as y.",
                    ));
                }
                Ok(x.windows(2).map(|w| w[1] - w[0]).collect())
            }
        }
    }
}

/// `scipy.integrate.trapezoid(y, x, dx, axis)`: the integral by the composite trapezoidal rule.
///
/// # Errors
/// `ValueError` if `x` does not match `y`; `AxisError`.
pub fn trapezoid(y: &NdArray<f64>, spacing: Spacing<'_>, axis: isize) -> Result<NdArray<f64>> {
    map_lanes(y, axis, None, |l| {
        let d = spacing.gaps(l.len())?;
        Ok(vec![
            d.iter()
                .zip(l.windows(2))
                .map(|(d, w)| d * (w[0] + w[1]) / 2.0)
                .sum(),
        ])
    })
}

/// `scipy.integrate.cumulative_trapezoid(y, x, dx, axis, initial)`: the running integral; `initial_zero` puts a leading zero.
///
/// # Errors
/// `ValueError` for an empty axis or a mismatched `x`; `AxisError`.
pub fn cumulative_trapezoid(
    y: &NdArray<f64>,
    spacing: Spacing<'_>,
    axis: isize,
    initial_zero: bool,
) -> Result<NdArray<f64>> {
    let nd = y.ndim();
    let ax = super::lanes::axis_index(axis, nd)?;
    let n = y.shape()[ax];
    if n == 0 {
        return Err(value_error("At least one point is required along `axis`."));
    }
    let out_len = if initial_zero { n } else { n - 1 };
    map_lanes(y, axis, Some(out_len), |l| {
        let d = spacing.gaps(l.len())?;
        let mut out = vec![0.0; out_len];
        let skip = usize::from(initial_zero);
        trapezoid_terms(&mut out[skip..], &d, l);
        running_sum(&mut out[skip..]);
        Ok(out)
    })
}

/// `out[i] = d[i] * (l[i] + l[i + 1]) / 2`: the areas of the trapezoids (a vectorisable pass).
#[inline(never)]
fn trapezoid_terms(out: &mut [f64], d: &[f64], l: &[f64]) {
    let m = out.len();
    let (d, hi) = (&d[..m], &l[1..=m]);
    let lo = &l[..m];
    for i in 0..m {
        out[i] = d[i] * (lo[i] + hi[i]) / 2.0;
    }
}

/// The running sum in place, added in order.
#[inline(never)]
fn running_sum(x: &mut [f64]) {
    let mut acc = 0.0;
    for v in x {
        acc += *v;
        *v = acc;
    }
}

fn div_or_zero(a: f64, b: f64) -> f64 {
    if b == 0.0 { 0.0 } else { a / b }
}

/// Simpson's rule on `l[start..stop+1]` in steps of two intervals, with gaps `h`.
fn basic_simpson(l: &[f64], h: &[f64], start: usize, stop: usize) -> f64 {
    let mut sum = 0.0;
    let mut i = start;
    while i < stop {
        let (h0, h1) = (h[i], h[i + 1]);
        let hsum = h0 + h1;
        let hprod = h0 * h1;
        let h0divh1 = div_or_zero(h0, h1);
        sum += hsum / 6.0
            * (l[i] * (2.0 - div_or_zero(1.0, h0divh1))
                + l[i + 1] * (hsum * div_or_zero(hsum, hprod))
                + l[i + 2] * (2.0 - h0divh1));
        i += 2;
    }
    sum
}

/// `scipy.integrate.simpson(y, x, dx, axis)`: Simpson's rule; for an even number of samples the last interval is treated with
/// Cartwright's correction.
///
/// # Errors
/// `ValueError` if `x` does not match `y`; `AxisError`.
pub fn simpson(y: &NdArray<f64>, spacing: Spacing<'_>, axis: isize) -> Result<NdArray<f64>> {
    map_lanes(y, axis, None, |l| {
        let n = l.len();
        let h = spacing.gaps(n)?;
        let uniform = matches!(spacing, Spacing::Dx(_));
        let dx = if let Spacing::Dx(d) = spacing { d } else { 0.0 };
        let simple = |start: usize, stop: usize| -> f64 {
            if uniform {
                let mut s = 0.0;
                let mut i = start;
                while i < stop {
                    s += l[i] + 4.0 * l[i + 1] + l[i + 2];
                    i += 2;
                }
                dx / 3.0 * s
            } else {
                basic_simpson(l, &h, start, stop)
            }
        };
        if n % 2 == 0 {
            if n == 2 {
                let last = h[0];
                return Ok(vec![0.5 * last * (l[1] + l[0])]);
            }
            let mut result = simple(0, n - 3);
            let (h0, h1) = (h[n - 3], h[n - 2]);
            let alpha = div_or_zero(2.0 * h1 * h1 + 3.0 * h0 * h1, 6.0 * (h1 + h0));
            let beta = div_or_zero(h1 * h1 + 3.0 * h0 * h1, 6.0 * h0);
            let eta = div_or_zero(h1.powi(3), 6.0 * h0 * (h0 + h1));
            result += alpha * l[n - 1] + beta * l[n - 2] - eta * l[n - 3];
            Ok(vec![result])
        } else if n == 1 {
            Ok(vec![0.0])
        } else {
            Ok(vec![simple(0, n - 2)])
        }
    })
}

/// The integrals over the first interval of every triple of samples: equal intervals.
fn simpson_equal(y: &[f64], dx: &[f64]) -> Vec<f64> {
    (0..y.len() - 2)
        .map(|i| dx[i] / 3.0 * (5.0 * y[i] / 4.0 + 2.0 * y[i + 1] - y[i + 2] / 4.0))
        .collect()
}

/// As [`simpson_equal`], for unequal intervals.
fn simpson_unequal(y: &[f64], dx: &[f64]) -> Vec<f64> {
    (0..y.len() - 2)
        .map(|i| {
            let (x21, x32) = (dx[i], dx[i + 1]);
            let x31 = x21 + x32;
            let x21_x31 = x21 / x31;
            let x21_x32 = x21 / x32;
            let x21x21_x31x32 = x21_x31 * x21_x32;
            x21 / 6.0
                * ((3.0 - x21_x31) * y[i]
                    + (3.0 + x21x21_x31x32 + x21_x31) * y[i + 1]
                    + (-x21x21_x31x32) * y[i + 2])
        })
        .collect()
}

/// The running Simpson integral of one lane (at least three samples).
fn cumulative_simpson_lane(y: &[f64], dx: &[f64], sub: fn(&[f64], &[f64]) -> Vec<f64>) -> Vec<f64> {
    let n = y.len();
    let h1 = sub(y, dx);
    let yr: Vec<f64> = y.iter().rev().copied().collect();
    let dr: Vec<f64> = dx.iter().rev().copied().collect();
    let mut h2 = sub(&yr, &dr);
    h2.reverse();
    let mut parts = vec![0.0; n - 1];
    let mut i = 0;
    while i < n - 2 {
        parts[i] = h1[i];
        i += 2;
    }
    let mut j = 1;
    let mut k = 0;
    while j < n - 1 {
        parts[j] = h2[k];
        j += 2;
        k += 2;
    }
    parts[n - 2] = h2[n - 3];
    let mut acc = 0.0;
    parts
        .into_iter()
        .map(|p| {
            acc += p;
            acc
        })
        .collect()
}

/// `scipy.integrate.cumulative_simpson(y, x, dx, axis, initial)`: the running integral by Simpson's rule (for fewer than three samples
/// the trapezoidal rule); `initial_zero` puts a leading zero.
///
/// # Errors
/// `ValueError` for an `x` that does not match or is not increasing; `AxisError`.
pub fn cumulative_simpson(
    y: &NdArray<f64>,
    spacing: Spacing<'_>,
    axis: isize,
    initial_zero: bool,
) -> Result<NdArray<f64>> {
    let nd = y.ndim();
    let ax = super::lanes::axis_index(axis, nd)?;
    let n = y.shape()[ax];
    if n < 3 {
        return cumulative_trapezoid(y, spacing, axis, initial_zero);
    }
    if let Spacing::X(x) = spacing {
        if x.len() != n {
            return Err(value_error(
                "If given, shape of `x` must be the same as `y` or 1-D with the same length as `y` along `axis`.",
            ));
        }
        if x.windows(2).any(|w| w[1] - w[0] <= 0.0) {
            return Err(value_error("Input x must be strictly increasing."));
        }
    }
    let out_len = if initial_zero { n } else { n - 1 };
    map_lanes(y, axis, Some(out_len), |l| {
        let dx = spacing.gaps(l.len())?;
        let mut res = if matches!(spacing, Spacing::X(_)) {
            cumulative_simpson_lane(l, &dx, simpson_unequal)
        } else {
            cumulative_simpson_lane(l, &dx, simpson_equal)
        };
        if initial_zero {
            res.insert(0, 0.0);
        }
        Ok(res)
    })
}

/// `scipy.integrate.romb(y, dx, axis)`: Romberg integration of `2^k + 1` equally spaced samples.
///
/// # Errors
/// `ValueError` unless the number of samples is one plus a power of two; `AxisError`.
pub fn romb(y: &NdArray<f64>, dx: f64, axis: isize) -> Result<NdArray<f64>> {
    map_lanes(y, axis, None, |l| {
        let n = l.len();
        let intervals = n.saturating_sub(1).max(1);
        let mut pow = 1usize;
        let mut k = 0usize;
        while pow < intervals {
            pow <<= 1;
            k += 1;
        }
        if n == 0 || pow != n - 1 {
            return Err(value_error(
                "Number of samples must be one plus a non-negative power of 2.",
            ));
        }
        let mut table = vec![vec![0.0; k + 1]; k + 1];
        let mut h = intervals as f64 * dx;
        table[0][0] = (l[0] + l[n - 1]) / 2.0 * h;
        let (mut start, mut step) = (intervals, intervals);
        for i in 1..=k {
            start >>= 1;
            let mut sum = 0.0;
            let mut idx = start;
            while idx < intervals {
                sum += l[idx];
                idx += step;
            }
            step >>= 1;
            table[i][0] = 0.5 * (table[i - 1][0] + h * sum);
            for j in 1..=i {
                let prev = table[i][j - 1];
                table[i][j] =
                    prev + (prev - table[i - 1][j - 1]) / (((1u64 << (2 * j)) - 1) as f64);
            }
            h /= 2.0;
        }
        Ok(vec![table[k][k]])
    })
}

/// The Gauss-Legendre rule of `n` points, kept for the next call (as SciPy's `fixed_quad` does with `functools.cache`): computing
/// the rule costs far more than evaluating a function at its nodes.
fn cached_legendre(n: usize) -> Result<std::rc::Rc<crate::special::Quadrature>> {
    type Rules = Vec<(usize, std::rc::Rc<crate::special::Quadrature>)>;
    thread_local! {
        static RULES: std::cell::RefCell<Rules> = const { std::cell::RefCell::new(Vec::new()) };
    }
    RULES.with(|cell| {
        if let Some((_, q)) = cell.borrow().iter().find(|(k, _)| *k == n) {
            return Ok(std::rc::Rc::clone(q));
        }
        let q = std::rc::Rc::new(crate::special::roots_legendre(n)?);
        let mut rules = cell.borrow_mut();
        if rules.len() >= 16 {
            rules.remove(0);
        }
        rules.push((n, std::rc::Rc::clone(&q)));
        Ok(q)
    })
}

/// `scipy.integrate.fixed_quad(func, a, b, n)`: Gauss-Legendre quadrature of order `n`.
///
/// # Errors
/// `ValueError` for `n < 1`.
pub fn fixed_quad(func: impl Fn(f64) -> f64, a: f64, b: f64, n: usize) -> Result<f64> {
    let q = cached_legendre(n)?;
    let half = (b - a) / 2.0;
    Ok(q.x
        .iter()
        .zip(&q.w)
        .map(|(x, w)| w * func(half * (x + 1.0) + a))
        .sum::<f64>()
        * half)
}

#[cfg(test)]
mod cumulative_trapezoid_tests {
    use super::*;

    #[test]
    fn matches_the_sequential_definition() {
        let mut state = 17_u64;
        let mut rnd = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        for n in [1_usize, 2, 3, 10, 1001] {
            let y: Vec<f64> = (0..n).map(|_| rnd()).collect();
            let x: Vec<f64> = (0..n)
                .scan(0.0, |a, _| {
                    *a += rnd() + 0.1;
                    Some(*a)
                })
                .collect();
            let arr = NdArray::from_values(y.clone());
            for zero in [false, true] {
                for sp in [Spacing::Dx(0.25), Spacing::X(&x)] {
                    let got = cumulative_trapezoid(&arr, sp, -1, zero).unwrap().to_vec();
                    let gaps = sp.gaps(n).unwrap();
                    let mut want = Vec::new();
                    if zero {
                        want.push(0.0);
                    }
                    let mut acc = 0.0;
                    for (d, w) in gaps.iter().zip(y.windows(2)) {
                        acc += d * (w[0] + w[1]) / 2.0;
                        want.push(acc);
                    }
                    assert_eq!(got, want);
                }
            }
        }
        // NaN propagates; a mismatched x is an error
        let nan = NdArray::from_values(vec![1.0, f64::NAN, 2.0]);
        let r = cumulative_trapezoid(&nan, Spacing::Dx(1.0), -1, true)
            .unwrap()
            .to_vec();
        assert!(r[2].is_nan() && r[0] == 0.0);
        assert!(cumulative_trapezoid(&nan, Spacing::X(&[0.0, 1.0]), -1, true).is_err());
    }
}
