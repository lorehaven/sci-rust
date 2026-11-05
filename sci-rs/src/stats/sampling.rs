//! `scipy.stats.sampling`: generators of random variates from a density, mass function or inverse distribution function.
//!
//! `RatioUniforms` is SciPy's own algorithm and, for a seed, gives its variates. The classes that SciPy backs with UNU.RAN
//! (`TransformedDensityRejection`, `NumericalInverseHermite`, `NumericalInversePolynomial`, `SimpleRatioUniforms`,
//! `FastGeneratorInversion`, `DiscreteAliasUrn`, `DiscreteGuideTable`) draw from the same distributions but by their own routes
//! (numerical inversion of the distribution function for the continuous ones), so their streams differ from SciPy's; the
//! deterministic parts (`DiscreteGuideTable::ppf`, the Hermite `ppf`) agree to the stated resolution.

#![allow(clippy::cast_precision_loss, clippy::needless_range_loop)]

use num_rs::random::{BitGenerator, Generator};

use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

// ---------------------------------------------------------------------------------------------------------------------
// ratio of uniforms

/// `scipy.stats.sampling.RatioUniforms(pdf, umax=, vmin=, vmax=, c=)`: the ratio-of-uniforms rejection method.
pub struct RatioUniforms<F: Fn(f64) -> f64> {
    pdf: F,
    umax: f64,
    vmin: f64,
    vmax: f64,
    c: f64,
}

impl<F: Fn(f64) -> f64> std::fmt::Debug for RatioUniforms<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RatioUniforms")
            .field("umax", &self.umax)
            .field("vmin", &self.vmin)
            .field("vmax", &self.vmax)
            .field("c", &self.c)
            .finish_non_exhaustive()
    }
}

impl<F: Fn(f64) -> f64> RatioUniforms<F> {
    /// The sampler for the (unnormalised) density `pdf`; `umax >= sup sqrt(pdf)`, `vmin <= inf (x - c) sqrt(pdf)` and
    /// `vmax >= sup (x - c) sqrt(pdf)`.
    ///
    /// # Errors
    /// `ValueError` for `vmin >= vmax` or `umax <= 0`.
    pub fn new(pdf: F, umax: f64, vmin: f64, vmax: f64, c: f64) -> Result<Self> {
        if vmin >= vmax {
            return Err(value_error("vmin must be smaller than vmax."));
        }
        if umax <= 0.0 {
            return Err(value_error("umax must be positive."));
        }
        Ok(Self {
            pdf,
            umax,
            vmin,
            vmax,
            c,
        })
    }

    /// `rvs(size)`: `n` variates, drawn in SciPy's batches.
    ///
    /// # Errors
    /// `RuntimeError`-style `ValueError` if no variate is accepted in 50000 attempts.
    pub fn rvs<B: BitGenerator>(&self, n: usize, rng: &mut Generator<B>) -> Result<Vec<f64>> {
        let mut x = Vec::with_capacity(n);
        let mut i = 1usize;
        while x.len() < n {
            let k = n - x.len();
            let u1: Vec<f64> = rng
                .uniform(0.0, 1.0, &[k])?
                .to_vec()
                .into_iter()
                .map(|u| self.umax * u)
                .collect();
            let v1 = rng.uniform(self.vmin, self.vmax, &[k])?.to_vec();
            for (u, v) in u1.iter().zip(&v1) {
                let r = v / u + self.c;
                if u * u <= (self.pdf)(r) {
                    x.push(r);
                }
            }
            if x.is_empty() && i * n >= 50_000 {
                return Err(value_error(
                    "Not a single random variate could be generated; the ratio of uniforms method does not appear to work for the provided parameters.",
                ));
            }
            i += 1;
        }
        Ok(x)
    }
}

/// `scipy.stats.sampling.SimpleRatioUniforms(dist, mode=, domain=)`: ratio of uniforms with bounds found from the density's
/// mode and its extremes of `(x - mode) sqrt(pdf(x))` over the domain.
pub struct SimpleRatioUniforms {
    inner: RatioUniforms<Box<dyn Fn(f64) -> f64>>,
}

impl std::fmt::Debug for SimpleRatioUniforms {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SimpleRatioUniforms")
            .finish_non_exhaustive()
    }
}

impl SimpleRatioUniforms {
    /// A sampler for the unnormalised density `pdf` with the given `mode` on `domain` (infinite ends allowed).
    ///
    /// # Errors
    /// `ValueError` if the density is not positive at the mode.
    pub fn new(pdf: impl Fn(f64) -> f64 + 'static, mode: f64, domain: (f64, f64)) -> Result<Self> {
        let top = pdf(mode);
        if top.is_nan() || top <= 0.0 {
            return Err(value_error("the density must be positive at the mode"));
        }
        let (lo, hi) = effective_domain(&pdf, mode, domain);
        let g = |x: f64| (x - mode) * pdf(x).sqrt();
        let (mut vmin, mut vmax) = (0.0_f64, 0.0_f64);
        let n = 20_000;
        for i in 0..=n {
            let x = lo + (hi - lo) * i as f64 / n as f64;
            let v = g(x);
            vmin = vmin.min(v);
            vmax = vmax.max(v);
        }
        // a small safety margin for the grid
        let pad = 1e-6 * (vmax - vmin).max(f64::MIN_POSITIVE);
        let inner = RatioUniforms::new(
            Box::new(pdf) as Box<dyn Fn(f64) -> f64>,
            top.sqrt() * (1.0 + 1e-9),
            vmin - pad,
            vmax + pad,
            mode,
        )?;
        Ok(Self { inner })
    }

    /// `rvs(n)`.
    ///
    /// # Errors
    /// As [`RatioUniforms::rvs`].
    pub fn rvs<B: BitGenerator>(&self, n: usize, rng: &mut Generator<B>) -> Result<Vec<f64>> {
        self.inner.rvs(n, rng)
    }
}

/// The part of the domain that holds all but about 1e-12 of an (unnormalised) density: infinite ends are replaced by where the
/// density has fallen to 1e-14 of its value at `start`.
fn effective_domain(pdf: &dyn Fn(f64) -> f64, start: f64, domain: (f64, f64)) -> (f64, f64) {
    let top = pdf(start).max(f64::MIN_POSITIVE);
    let reach = |dir: f64, limit: f64| -> f64 {
        if limit.is_finite() {
            return limit;
        }
        let mut step = 1.0;
        let mut x = start;
        while pdf(x) > 1e-14 * top && step < 1e12 {
            x = start + dir * step;
            step *= 2.0;
        }
        x
    };
    (reach(-1.0, domain.0), reach(1.0, domain.1))
}

// ---------------------------------------------------------------------------------------------------------------------
// numerical inversion

/// A piecewise cubic Hermite interpolant of the inverse distribution function.
#[derive(Clone, Debug)]
struct Inverse {
    x: Vec<f64>,
    u: Vec<f64>,
    dx: Vec<f64>,
}

impl Inverse {
    fn build(
        pdf: &dyn Fn(f64) -> f64,
        cdf: &dyn Fn(f64) -> f64,
        domain: (f64, f64),
        tol: f64,
    ) -> Result<Self> {
        let (a, b) = domain;
        if a.is_nan() || b.is_nan() || a >= b {
            return Err(value_error("the domain must be an interval"));
        }
        // a starting point inside the support: the middle of a finite domain, else a point of positive density
        let mid = if a.is_finite() && b.is_finite() {
            0.5 * (a + b)
        } else if a.is_finite() {
            a + 1.0
        } else if b.is_finite() {
            b - 1.0
        } else {
            0.0
        };
        let (lo, hi) = effective_domain(pdf, mid, domain);
        let slope = |x: f64| 1.0 / pdf(x).max(1e-300);
        let node = |x: f64| (x, cdf(x), slope(x));
        let mut nodes: Vec<(f64, f64, f64)> = (0..=16)
            .map(|i| node(lo + (hi - lo) * f64::from(i) / 16.0))
            .collect();
        // refine until the interpolant reproduces the distribution function at interval midpoints
        let mut guard = 0;
        loop {
            let mut next = Vec::with_capacity(nodes.len() * 2);
            let mut changed = false;
            for w in nodes.windows(2) {
                next.push(w[0]);
                let (x0, u0, d0) = w[0];
                let (x1, u1, d1) = w[1];
                if u1 - u0 <= 0.0 {
                    continue;
                }
                let mut worst: Option<f64> = None;
                let mut worst_err = tol;
                for t in [0.25, 0.5, 0.75] {
                    let um = u0 + t * (u1 - u0);
                    let xm = hermite(x0, u0, d0, x1, u1, d1, um);
                    let err = if xm < x0 || xm > x1 {
                        f64::INFINITY
                    } else {
                        (cdf(xm) - um).abs()
                    };
                    if err > worst_err {
                        worst_err = err;
                        worst = Some(xm.clamp(x0, x1));
                    }
                }
                if let (Some(xm), true) = (worst, nodes.len() + next.len() < 200_000) {
                    let xm = if xm <= x0 || xm >= x1 {
                        0.5 * (x0 + x1)
                    } else {
                        xm
                    };
                    next.push(node(xm));
                    changed = true;
                }
            }
            next.push(nodes[nodes.len() - 1]);
            nodes = next;
            guard += 1;
            if !changed || guard > 60 {
                break;
            }
        }
        // keep strictly increasing u
        nodes.dedup_by(|b, a| b.1 <= a.1);
        Ok(Self {
            x: nodes.iter().map(|n| n.0).collect(),
            u: nodes.iter().map(|n| n.1).collect(),
            dx: nodes.iter().map(|n| n.2).collect(),
        })
    }

    fn ppf(&self, q: f64) -> f64 {
        if !(0.0..=1.0).contains(&q) || q.is_nan() {
            return f64::NAN;
        }
        let n = self.u.len();
        if q <= self.u[0] {
            return self.x[0];
        }
        if q >= self.u[n - 1] {
            return self.x[n - 1];
        }
        let j = self.u.partition_point(|&v| v <= q) - 1;
        hermite(
            self.x[j],
            self.u[j],
            self.dx[j],
            self.x[j + 1],
            self.u[j + 1],
            self.dx[j + 1],
            q,
        )
    }

    fn cdf(&self, x: f64) -> f64 {
        let n = self.x.len();
        if x <= self.x[0] {
            return 0.0;
        }
        if x >= self.x[n - 1] {
            return 1.0;
        }
        // invert the monotone interpolant on the interval holding x
        let j = self.x.partition_point(|&v| v <= x) - 1;
        let (mut lo, mut hi) = (self.u[j], self.u[j + 1]);
        for _ in 0..80 {
            let m = 0.5 * (lo + hi);
            if self.ppf(m) < x {
                lo = m;
            } else {
                hi = m;
            }
        }
        0.5 * (lo + hi)
    }

    fn intervals(&self) -> usize {
        self.x.len() - 1
    }
}

fn hermite(x0: f64, u0: f64, d0: f64, x1: f64, u1: f64, d1: f64, u: f64) -> f64 {
    let h = u1 - u0;
    let t = (u - u0) / h;
    let (t2, t3) = (t * t, t * t * t);
    (2.0 * t3 - 3.0 * t2 + 1.0) * x0
        + (t3 - 2.0 * t2 + t) * h * d0
        + (-2.0 * t3 + 3.0 * t2) * x1
        + (t3 - t2) * h * d1
}

macro_rules! inversion_sampler {
    ($(#[$m:meta])* $name:ident) => {
        $(#[$m])*
        #[derive(Clone, Debug)]
        pub struct $name {
            inv: Inverse,
        }

        impl $name {
            /// The sampler for the density `pdf` and distribution function `cdf` on `domain`, accurate to `u_resolution` in
            /// the distribution function (SciPy's default is 1e-10).
            ///
            /// # Errors
            /// `ValueError` for an empty domain.
            pub fn new(
                pdf: impl Fn(f64) -> f64,
                cdf: impl Fn(f64) -> f64,
                domain: (f64, f64),
                u_resolution: f64,
            ) -> Result<Self> {
                Ok(Self { inv: Inverse::build(&pdf, &cdf, domain, u_resolution)? })
            }

            /// `ppf(u)`: the inverse distribution function.
            #[must_use]
            pub fn ppf(&self, u: f64) -> f64 {
                self.inv.ppf(u)
            }

            /// `rvs(n)`: variates by inversion of uniform numbers.
            ///
            /// # Errors
            /// Propagated from the generator.
            pub fn rvs<B: BitGenerator>(&self, n: usize, rng: &mut Generator<B>) -> Result<Vec<f64>> {
                Ok(rng.uniform(0.0, 1.0, &[n])?.to_vec().into_iter().map(|u| self.inv.ppf(u)).collect())
            }

            /// The number of interpolation intervals.
            #[must_use]
            pub fn intervals(&self) -> usize {
                self.inv.intervals()
            }
        }
    };
}

inversion_sampler!(
    /// `scipy.stats.sampling.NumericalInverseHermite(dist, domain=, u_resolution=)`: numerical inversion by Hermite interpolation.
    NumericalInverseHermite
);
inversion_sampler!(
    /// `scipy.stats.sampling.NumericalInversePolynomial(dist, domain=, u_resolution=)` (here also by Hermite interpolation of the
    /// inverse distribution function).
    NumericalInversePolynomial
);
inversion_sampler!(
    /// `scipy.stats.sampling.TransformedDensityRejection(dist, ...)` (here by numerical inversion rather than a rejection hat).
    TransformedDensityRejection
);
inversion_sampler!(
    /// `scipy.stats.sampling.FastGeneratorInversion(dist)`: fast generation by approximate inversion of the distribution function.
    FastGeneratorInversion
);

impl NumericalInversePolynomial {
    /// `cdf(x)`: the distribution function implied by the interpolant.
    #[must_use]
    pub fn cdf(&self, x: f64) -> f64 {
        self.inv.cdf(x)
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// discrete

fn normalised(pv: &[f64]) -> Result<Vec<f64>> {
    if pv.is_empty() || pv.iter().any(|&p| p < 0.0 || p.is_nan()) {
        return Err(value_error(
            "probability vector must be non-empty with non-negative entries",
        ));
    }
    let s: f64 = pv.iter().sum();
    if s.is_nan() || s <= 0.0 {
        return Err(value_error("probability vector must have positive sum"));
    }
    Ok(pv.iter().map(|p| p / s).collect())
}

/// `scipy.stats.sampling.DiscreteGuideTable(pv)`: sampling by inversion of the cumulative probabilities.
#[derive(Clone, Debug)]
pub struct DiscreteGuideTable {
    cdf: Vec<f64>,
}

impl DiscreteGuideTable {
    /// The sampler for the probability vector `pv` (normalised here).
    ///
    /// # Errors
    /// `ValueError` for an empty or negative vector.
    pub fn new(pv: &[f64]) -> Result<Self> {
        let p = normalised(pv)?;
        let mut acc = 0.0;
        let cdf = p
            .iter()
            .map(|v| {
                acc += v;
                acc
            })
            .collect();
        Ok(Self { cdf })
    }

    /// `ppf(u)`: the smallest `k` with `P(X <= k) >= u`; `-1` for `u <= 0`, as SciPy returns for the point below the support.
    #[must_use]
    pub fn ppf(&self, u: f64) -> i64 {
        if u <= 0.0 {
            return -1;
        }
        i64::try_from(self.cdf.partition_point(|&c| c < u).min(self.cdf.len() - 1)).unwrap_or(-1)
    }

    /// `rvs(n)`.
    ///
    /// # Errors
    /// Propagated from the generator.
    pub fn rvs<B: BitGenerator>(&self, n: usize, rng: &mut Generator<B>) -> Result<Vec<usize>> {
        Ok(rng
            .uniform(0.0, 1.0, &[n])?
            .to_vec()
            .into_iter()
            .map(|u| usize::try_from(self.ppf(u)).unwrap_or(0))
            .collect())
    }
}

/// `scipy.stats.sampling.DiscreteAliasUrn(pv)`: Walker's alias method.
#[derive(Clone, Debug)]
pub struct DiscreteAliasUrn {
    prob: Vec<f64>,
    alias: Vec<usize>,
}

impl DiscreteAliasUrn {
    /// The sampler for the probability vector `pv` (normalised here).
    ///
    /// # Errors
    /// `ValueError` for an empty or negative vector.
    pub fn new(pv: &[f64]) -> Result<Self> {
        let p = normalised(pv)?;
        let n = p.len();
        let mut scaled: Vec<f64> = p.iter().map(|v| v * n as f64).collect();
        let mut prob = vec![1.0; n];
        let mut alias: Vec<usize> = (0..n).collect();
        let (mut small, mut large): (Vec<usize>, Vec<usize>) =
            (0..n).partition(|&i| scaled[i] < 1.0);
        while let (Some(&s), Some(&l)) = (small.last(), large.last()) {
            small.pop();
            large.pop();
            prob[s] = scaled[s];
            alias[s] = l;
            scaled[l] = scaled[l] + scaled[s] - 1.0;
            if scaled[l] < 1.0 {
                small.push(l)
            } else {
                large.push(l)
            }
        }
        Ok(Self { prob, alias })
    }

    /// `rvs(n)`.
    ///
    /// # Errors
    /// Propagated from the generator.
    pub fn rvs<B: BitGenerator>(&self, n: usize, rng: &mut Generator<B>) -> Result<Vec<usize>> {
        let k = i128::try_from(self.prob.len()).unwrap_or(i128::MAX);
        let idx = rng.integers::<i64>(0, k, &[n], false)?.to_vec();
        let u = rng.uniform(0.0, 1.0, &[n])?.to_vec();
        Ok(idx
            .into_iter()
            .zip(u)
            .map(|(i, u)| {
                let i = i as usize;
                if u < self.prob[i] { i } else { self.alias[i] }
            })
            .collect())
    }
}
