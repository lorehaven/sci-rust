//! The random variable objects of `scipy.stats`' newer interface: `Normal`, `Binomial`, `Mixture`, the transformations `abs`,
//! `exp` and `log`, `truncate`, `order_statistic`, and `make_distribution` for wrapping a classic distribution.
//!
//! Every object offers `pdf` (the mass function for discrete ones), `cdf`, `icdf`, `support`, `mean`, `variance` and `entropy`.
//! Moments and entropies of the derived objects are computed by quadrature; they agree with SciPy to its own integration
//! accuracy (about 1e-8).

#![allow(clippy::cast_precision_loss, clippy::many_single_char_names)]

use std::f64::consts::PI;

use super::dist::{ContinuousDist, Frozen};
use crate::integrate::quad_with;
use crate::optimize::brentq;
use crate::special as sp;
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// A random variable with a density (or mass function), distribution function and quantile function.
pub trait Distribution: std::fmt::Debug {
    /// The interval the variable lives on (infinite ends allowed).
    fn support(&self) -> (f64, f64);
    /// The density, or the mass function for a discrete variable.
    fn pdf(&self, x: f64) -> f64;
    /// The distribution function.
    fn cdf(&self, x: f64) -> f64;
    /// Whether the variable takes integer values only.
    fn is_discrete(&self) -> bool {
        false
    }
    /// The inverse of the distribution function.
    fn icdf(&self, p: f64) -> f64 {
        let (a, b) = self.support();
        if !(0.0..=1.0).contains(&p) || p.is_nan() {
            return f64::NAN;
        }
        if p == 0.0 {
            return a;
        }
        if p == 1.0 {
            return b;
        }
        if self.is_discrete() {
            let mut k = a;
            while k < b && self.cdf(k) < p {
                k += 1.0;
            }
            return k;
        }
        let mut lo = if a.is_finite() { a } else { -1.0 };
        let mut hi = if b.is_finite() { b } else { 1.0 };
        while !a.is_finite() && self.cdf(lo) > p {
            lo *= 2.0;
        }
        while !b.is_finite() && self.cdf(hi) < p {
            hi *= 2.0;
        }
        brentq(|x| self.cdf(x) - p, lo, hi, 1e-15, 4.0 * f64::EPSILON, 300)
            .map_or(f64::NAN, |r| r.root)
    }
    /// `E[g(X)]`.
    fn expect(&self, g: &dyn Fn(f64) -> f64) -> f64 {
        let (a, b) = self.support();
        if self.is_discrete() {
            let mut k = a;
            let mut s = 0.0;
            while k <= b {
                s += g(k) * self.pdf(k);
                k += 1.0;
            }
            return s;
        }
        // split at quantiles reaching far into both tails so that infinite ranges are covered piece by piece
        let mut qs = vec![1e-15, 1e-12, 1e-9, 1e-6, 1e-3, 0.25, 0.5, 0.75];
        qs.extend([1e-3, 1e-6, 1e-9, 1e-12, 1e-15].iter().map(|t| 1.0 - t));
        let mut pts: Vec<f64> = qs
            .iter()
            .map(|&q| self.icdf(q))
            .filter(|x| x.is_finite())
            .collect();
        pts.insert(0, a);
        pts.push(b);
        pts.dedup_by(|y, x| y <= x);
        let f = |x: f64| {
            let p = self.pdf(x);
            if p == 0.0 { 0.0 } else { g(x) * p }
        };
        pts.windows(2)
            .map(|w| quad_with(f, w[0], w[1], 1e-14, 1e-12, 300).value)
            .sum()
    }
    /// The mean.
    fn mean(&self) -> f64 {
        self.expect(&|x| x)
    }
    /// The variance.
    fn variance(&self) -> f64 {
        let m = self.mean();
        self.expect(&|x| (x - m) * (x - m))
    }
    /// The differential (or Shannon) entropy.
    fn entropy(&self) -> f64 {
        -self.expect(&|x| self.pdf(x).ln())
    }
}

/// `scipy.stats.Normal(mu=, sigma=)`.
#[derive(Clone, Copy, Debug)]
pub struct Normal {
    /// The mean.
    pub mu: f64,
    /// The standard deviation.
    pub sigma: f64,
}

impl Distribution for Normal {
    fn support(&self) -> (f64, f64) {
        (f64::NEG_INFINITY, f64::INFINITY)
    }
    fn pdf(&self, x: f64) -> f64 {
        let z = (x - self.mu) / self.sigma;
        (-0.5 * z * z).exp() / (self.sigma * (2.0 * PI).sqrt())
    }
    fn cdf(&self, x: f64) -> f64 {
        sp::ndtr((x - self.mu) / self.sigma)
    }
    fn icdf(&self, p: f64) -> f64 {
        self.mu + self.sigma * sp::ndtri(p)
    }
    fn mean(&self) -> f64 {
        self.mu
    }
    fn variance(&self) -> f64 {
        self.sigma * self.sigma
    }
    fn entropy(&self) -> f64 {
        0.5 * (2.0 * PI * std::f64::consts::E * self.sigma * self.sigma).ln()
    }
}

/// `scipy.stats.Binomial(n=, p=)`.
#[derive(Clone, Copy, Debug)]
pub struct Binomial {
    /// The number of trials.
    pub n: f64,
    /// The success probability.
    pub p: f64,
}

impl Distribution for Binomial {
    fn support(&self) -> (f64, f64) {
        (0.0, self.n)
    }
    fn is_discrete(&self) -> bool {
        true
    }
    fn pdf(&self, k: f64) -> f64 {
        if k < 0.0 || k > self.n || k.fract() != 0.0 {
            return 0.0;
        }
        (sp::gammaln(self.n + 1.0) - sp::gammaln(k + 1.0) - sp::gammaln(self.n - k + 1.0)
            + k * self.p.ln()
            + (self.n - k) * (1.0 - self.p).ln())
        .exp()
    }
    fn cdf(&self, x: f64) -> f64 {
        let k = x.floor();
        if k < 0.0 {
            0.0
        } else if k >= self.n {
            1.0
        } else {
            sp::betainc(self.n - k, k + 1.0, 1.0 - self.p)
        }
    }
    fn mean(&self) -> f64 {
        self.n * self.p
    }
    fn variance(&self) -> f64 {
        self.n * self.p * (1.0 - self.p)
    }
}

/// `scipy.stats.Mixture(components, weights=)`.
#[derive(Debug)]
pub struct Mixture {
    components: Vec<Box<dyn Distribution>>,
    weights: Vec<f64>,
}

impl Mixture {
    /// A mixture of `components` with `weights` (normalised here); equal weights if `None`.
    ///
    /// # Errors
    /// `ValueError` for no components, mismatched weights or negative weights.
    pub fn new(components: Vec<Box<dyn Distribution>>, weights: Option<&[f64]>) -> Result<Self> {
        if components.is_empty() {
            return Err(value_error(
                "`components` must contain at least one component",
            ));
        }
        let w: Vec<f64> = match weights {
            Some(w) => w.to_vec(),
            None => vec![1.0; components.len()],
        };
        if w.len() != components.len() || w.iter().any(|&x| x < 0.0) {
            return Err(value_error(
                "`weights` must be non-negative with one entry per component",
            ));
        }
        let s: f64 = w.iter().sum();
        Ok(Self {
            weights: w.iter().map(|x| x / s).collect(),
            components,
        })
    }
}

impl Distribution for Mixture {
    fn support(&self) -> (f64, f64) {
        let lo = self
            .components
            .iter()
            .map(|c| c.support().0)
            .fold(f64::INFINITY, f64::min);
        let hi = self
            .components
            .iter()
            .map(|c| c.support().1)
            .fold(f64::NEG_INFINITY, f64::max);
        (lo, hi)
    }
    fn is_discrete(&self) -> bool {
        self.components.iter().all(|c| c.is_discrete())
    }
    fn pdf(&self, x: f64) -> f64 {
        self.components
            .iter()
            .zip(&self.weights)
            .map(|(c, w)| w * c.pdf(x))
            .sum()
    }
    fn cdf(&self, x: f64) -> f64 {
        self.components
            .iter()
            .zip(&self.weights)
            .map(|(c, w)| w * c.cdf(x))
            .sum()
    }
    fn mean(&self) -> f64 {
        self.components
            .iter()
            .zip(&self.weights)
            .map(|(c, w)| w * c.mean())
            .sum()
    }
    fn variance(&self) -> f64 {
        let m = self.mean();
        self.components
            .iter()
            .zip(&self.weights)
            .map(|(c, w)| w * (c.variance() + (c.mean() - m).powi(2)))
            .sum()
    }
}

/// `abs(X)`.
#[derive(Debug)]
pub struct Abs(pub Box<dyn Distribution>);

impl Distribution for Abs {
    fn support(&self) -> (f64, f64) {
        let (a, b) = self.0.support();
        if a >= 0.0 {
            (a, b)
        } else if b <= 0.0 {
            (-b, -a)
        } else {
            (0.0, b.max(-a))
        }
    }
    fn pdf(&self, x: f64) -> f64 {
        if x < 0.0 {
            0.0
        } else {
            self.0.pdf(x) + self.0.pdf(-x)
        }
    }
    fn cdf(&self, x: f64) -> f64 {
        if x < 0.0 {
            0.0
        } else {
            (self.0.cdf(x) - self.0.cdf(-x)).clamp(0.0, 1.0)
        }
    }
    fn expect(&self, g: &dyn Fn(f64) -> f64) -> f64 {
        self.0.expect(&|x| g(x.abs()))
    }
}

/// `exp(X)`.
#[derive(Debug)]
pub struct Exp(pub Box<dyn Distribution>);

impl Distribution for Exp {
    fn support(&self) -> (f64, f64) {
        let (a, b) = self.0.support();
        (a.exp(), b.exp())
    }
    fn pdf(&self, y: f64) -> f64 {
        if y <= 0.0 {
            0.0
        } else {
            self.0.pdf(y.ln()) / y
        }
    }
    fn cdf(&self, y: f64) -> f64 {
        if y <= 0.0 { 0.0 } else { self.0.cdf(y.ln()) }
    }
    fn icdf(&self, p: f64) -> f64 {
        self.0.icdf(p).exp()
    }
    fn expect(&self, g: &dyn Fn(f64) -> f64) -> f64 {
        self.0.expect(&|z| g(z.exp()))
    }
}

/// `log(X)` for a variable on the positive axis.
#[derive(Debug)]
pub struct Log(pub Box<dyn Distribution>);

impl Distribution for Log {
    fn support(&self) -> (f64, f64) {
        let (a, b) = self.0.support();
        (a.max(0.0).ln(), b.ln())
    }
    fn pdf(&self, y: f64) -> f64 {
        let e = y.exp();
        self.0.pdf(e) * e
    }
    fn cdf(&self, y: f64) -> f64 {
        self.0.cdf(y.exp())
    }
    fn icdf(&self, p: f64) -> f64 {
        self.0.icdf(p).ln()
    }
    fn expect(&self, g: &dyn Fn(f64) -> f64) -> f64 {
        self.0.expect(&|x| g(x.ln()))
    }
}

/// `truncate(X, lb, ub)`.
#[derive(Debug)]
pub struct Truncated {
    inner: Box<dyn Distribution>,
    lb: f64,
    ub: f64,
    f_lb: f64,
    z: f64,
}

/// `scipy.stats.truncate(X, lb=, ub=)`: the variable conditioned on `lb <= X <= ub`.
///
/// # Errors
/// `ValueError` unless `lb < ub`.
pub fn truncate(dist: Box<dyn Distribution>, lb: f64, ub: f64) -> Result<Truncated> {
    if lb.is_nan() || ub.is_nan() || lb >= ub {
        return Err(value_error("`lb` must be less than `ub`."));
    }
    let (a, b) = dist.support();
    let (lb, ub) = (lb.max(a), ub.min(b));
    let f_lb = if lb == a { 0.0 } else { dist.cdf(lb) };
    let z = dist.cdf(ub) - f_lb;
    Ok(Truncated {
        inner: dist,
        lb,
        ub,
        f_lb,
        z,
    })
}

impl Distribution for Truncated {
    fn support(&self) -> (f64, f64) {
        (self.lb, self.ub)
    }
    fn is_discrete(&self) -> bool {
        self.inner.is_discrete()
    }
    fn pdf(&self, x: f64) -> f64 {
        if x < self.lb || x > self.ub {
            0.0
        } else {
            self.inner.pdf(x) / self.z
        }
    }
    fn cdf(&self, x: f64) -> f64 {
        if x < self.lb {
            0.0
        } else if x >= self.ub {
            1.0
        } else {
            (self.inner.cdf(x) - self.f_lb) / self.z
        }
    }
    fn icdf(&self, p: f64) -> f64 {
        if self.inner.is_discrete() {
            let mut k = self.lb;
            while k < self.ub && self.cdf(k) < p {
                k += 1.0;
            }
            return k;
        }
        self.inner.icdf(self.f_lb + p * self.z)
    }
}

/// `order_statistic(X, r=, n=)`: the `r`-th smallest of `n` independent copies of `X`.
#[derive(Debug)]
pub struct OrderStatistic {
    inner: Box<dyn Distribution>,
    r: f64,
    n: f64,
}

/// `scipy.stats.order_statistic(X, r=, n=)`.
///
/// # Errors
/// `ValueError` unless `1 <= r <= n`.
pub fn order_statistic(dist: Box<dyn Distribution>, r: usize, n: usize) -> Result<OrderStatistic> {
    if r < 1 || r > n {
        return Err(value_error("`r` must satisfy 1 <= r <= n."));
    }
    Ok(OrderStatistic {
        inner: dist,
        r: r as f64,
        n: n as f64,
    })
}

impl Distribution for OrderStatistic {
    fn support(&self) -> (f64, f64) {
        self.inner.support()
    }
    fn pdf(&self, x: f64) -> f64 {
        let (f, g) = (self.inner.cdf(x), self.inner.pdf(x));
        let (r, n) = (self.r, self.n);
        g * f.powf(r - 1.0) * (1.0 - f).powf(n - r) / sp::beta(r, n - r + 1.0)
    }
    fn cdf(&self, x: f64) -> f64 {
        sp::betainc(self.r, self.n - self.r + 1.0, self.inner.cdf(x))
    }
    fn icdf(&self, p: f64) -> f64 {
        self.inner
            .icdf(sp::betaincinv(self.r, self.n - self.r + 1.0, p))
    }
}

/// `make_distribution(dist)` applied to a classic distribution with its parameters: the new-interface object.
#[derive(Debug)]
pub struct FromContinuous<D: ContinuousDist + std::fmt::Debug>(pub Frozen<D>);

/// `scipy.stats.make_distribution(dist)`: wraps a classic continuous distribution (with its location and scale) as a
/// [`Distribution`].
pub fn make_distribution<D: ContinuousDist + std::fmt::Debug>(
    dist: D,
    loc: f64,
    scale: f64,
) -> FromContinuous<D> {
    FromContinuous(Frozen::new(dist, loc, scale))
}

impl<D: ContinuousDist + std::fmt::Debug> Distribution for FromContinuous<D> {
    fn support(&self) -> (f64, f64) {
        let (a, b) = self.0.dist.support();
        (self.0.loc + self.0.scale * a, self.0.loc + self.0.scale * b)
    }
    fn pdf(&self, x: f64) -> f64 {
        self.0.pdf(x)
    }
    fn cdf(&self, x: f64) -> f64 {
        self.0.cdf(x)
    }
    fn icdf(&self, p: f64) -> f64 {
        self.0.ppf(p)
    }
    fn mean(&self) -> f64 {
        self.0.mean()
    }
    fn variance(&self) -> f64 {
        self.0.var()
    }
    fn entropy(&self) -> f64 {
        self.0.entropy()
    }
}
