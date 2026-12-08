//! Probability distributions: the continuous distributions of `scipy.stats` as shape-parameter structs implementing
//! [`ContinuousDist`], and [`Frozen`] to give them a location and a scale.

use std::f64::consts::{E, PI};

use crate::special as sp;

const EULER: f64 = std::f64::consts::EULER_GAMMA;

/// A continuous distribution in standard form (location 0, scale 1).
pub trait ContinuousDist {
    /// Whether the shape parameters are valid.
    fn args_ok(&self) -> bool {
        true
    }
    /// The support `(a, b)`.
    fn support(&self) -> (f64, f64) {
        (f64::NEG_INFINITY, f64::INFINITY)
    }
    /// The density.
    fn pdf0(&self, x: f64) -> f64;
    /// The log of the density.
    fn logpdf0(&self, x: f64) -> f64 {
        self.pdf0(x).ln()
    }
    /// The distribution function.
    fn cdf0(&self, x: f64) -> f64;
    /// Whether the distribution function is clamped to `[0, 1]` (it is not for the periodic continuation of the von Mises distribution).
    fn clamp_cdf(&self) -> bool {
        true
    }
    /// Whether SciPy reports the `n`-th raw moment as infinite although `stats` leaves skewness and kurtosis undefined.
    fn moment_diverges(&self, _n: u32) -> bool {
        false
    }
    /// The log of the distribution function.
    fn logcdf0(&self, x: f64) -> f64 {
        self.cdf0(x).ln()
    }
    /// The survival function.
    fn sf0(&self, x: f64) -> f64 {
        1.0 - self.cdf0(x)
    }
    /// The log of the survival function.
    fn logsf0(&self, x: f64) -> f64 {
        self.sf0(x).ln()
    }
    /// The percent point function (inverse of the distribution function).
    fn ppf0(&self, q: f64) -> f64;
    /// The inverse survival function.
    fn isf0(&self, q: f64) -> f64 {
        self.ppf0(1.0 - q)
    }
    /// Mean, variance, skewness and excess kurtosis.
    fn stats0(&self) -> (f64, f64, f64, f64);
    /// The differential entropy.
    fn entropy0(&self) -> f64;
}

/// A continuous distribution with a location and a scale (`rv_frozen`).
#[derive(Clone, Copy, Debug)]
pub struct Frozen<D> {
    /// The standard distribution.
    pub dist: D,
    /// The location.
    pub loc: f64,
    /// The scale.
    pub scale: f64,
}

impl<D: ContinuousDist> Frozen<D> {
    /// The distribution `dist` shifted by `loc` and stretched by `scale`.
    #[must_use]
    pub fn new(dist: D, loc: f64, scale: f64) -> Self {
        Self { dist, loc, scale }
    }

    fn ok(&self) -> bool {
        self.dist.args_ok() && self.scale > 0.0 && self.loc.is_finite() && !self.scale.is_nan()
    }

    fn std(&self, x: f64) -> f64 {
        (x - self.loc) / self.scale
    }

    /// The probability density function.
    #[must_use]
    pub fn pdf(&self, x: f64) -> f64 {
        if !self.ok() || x.is_nan() {
            return f64::NAN;
        }
        let (a, b) = self.dist.support();
        let z = self.std(x);
        if z < a || z > b {
            return 0.0;
        }
        self.dist.pdf0(z) / self.scale
    }

    /// The log of the density.
    #[must_use]
    pub fn logpdf(&self, x: f64) -> f64 {
        if !self.ok() || x.is_nan() {
            return f64::NAN;
        }
        let (a, b) = self.dist.support();
        let z = self.std(x);
        if z < a || z > b {
            return f64::NEG_INFINITY;
        }
        self.dist.logpdf0(z) - self.scale.ln()
    }

    /// The cumulative distribution function.
    #[must_use]
    pub fn cdf(&self, x: f64) -> f64 {
        if !self.ok() || x.is_nan() {
            return f64::NAN;
        }
        let (a, b) = self.dist.support();
        let z = self.std(x);
        if z <= a {
            return 0.0;
        }
        if z >= b {
            return 1.0;
        }
        let c = self.dist.cdf0(z);
        if self.dist.clamp_cdf() {
            c.clamp(0.0, 1.0)
        } else {
            c
        }
    }

    /// The log of the cumulative distribution function.
    #[must_use]
    pub fn logcdf(&self, x: f64) -> f64 {
        if !self.ok() || x.is_nan() {
            return f64::NAN;
        }
        let (a, b) = self.dist.support();
        let z = self.std(x);
        if z <= a {
            return f64::NEG_INFINITY;
        }
        if z >= b {
            return 0.0;
        }
        self.dist.logcdf0(z)
    }

    /// The survival function.
    #[must_use]
    pub fn sf(&self, x: f64) -> f64 {
        if !self.ok() || x.is_nan() {
            return f64::NAN;
        }
        let (a, b) = self.dist.support();
        let z = self.std(x);
        if z <= a {
            return 1.0;
        }
        if z >= b {
            return 0.0;
        }
        {
            let v = self.dist.sf0(z);
            if self.dist.clamp_cdf() {
                v.clamp(0.0, 1.0)
            } else {
                v
            }
        }
    }

    /// The log of the survival function.
    #[must_use]
    pub fn logsf(&self, x: f64) -> f64 {
        if !self.ok() || x.is_nan() {
            return f64::NAN;
        }
        let (a, b) = self.dist.support();
        let z = self.std(x);
        if z <= a {
            return 0.0;
        }
        if z >= b {
            return f64::NEG_INFINITY;
        }
        self.dist.logsf0(z)
    }

    /// The percent point function.
    #[must_use]
    pub fn ppf(&self, q: f64) -> f64 {
        if !self.ok() || q.is_nan() || !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        let (a, b) = self.dist.support();
        if q == 0.0 {
            return a * self.scale + self.loc;
        }
        if q == 1.0 {
            return b * self.scale + self.loc;
        }
        self.dist.ppf0(q) * self.scale + self.loc
    }

    /// The inverse survival function.
    #[must_use]
    pub fn isf(&self, q: f64) -> f64 {
        if !self.ok() || q.is_nan() || !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        let (a, b) = self.dist.support();
        if q == 1.0 {
            return a * self.scale + self.loc;
        }
        if q == 0.0 {
            return b * self.scale + self.loc;
        }
        self.dist.isf0(q) * self.scale + self.loc
    }

    /// Mean, variance, skewness and excess kurtosis.
    #[must_use]
    pub fn stats(&self) -> (f64, f64, f64, f64) {
        if !self.ok() {
            return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
        }
        let (m, v, s, k) = self.dist.stats0();
        (m * self.scale + self.loc, v * self.scale * self.scale, s, k)
    }

    /// The mean.
    #[must_use]
    pub fn mean(&self) -> f64 {
        self.stats().0
    }

    /// The variance.
    #[must_use]
    pub fn var(&self) -> f64 {
        self.stats().1
    }

    /// The standard deviation.
    #[must_use]
    pub fn std_dev(&self) -> f64 {
        self.stats().1.sqrt()
    }

    /// The median.
    #[must_use]
    pub fn median(&self) -> f64 {
        self.ppf(0.5)
    }

    /// The differential entropy.
    #[must_use]
    pub fn entropy(&self) -> f64 {
        if !self.ok() {
            return f64::NAN;
        }
        self.dist.entropy0() + self.scale.ln()
    }

    /// The endpoints of the range containing the central fraction `confidence` of the distribution.
    #[must_use]
    pub fn interval(&self, confidence: f64) -> (f64, f64) {
        if !(0.0..=1.0).contains(&confidence) {
            return (f64::NAN, f64::NAN);
        }
        (
            self.ppf((1.0 - confidence) / 2.0),
            self.ppf((1.0 + confidence) / 2.0),
        )
    }

    /// The expected value of `func` under the distribution, by quadrature over `[lb, ub]` (the support by default).
    #[must_use]
    pub fn expect(&self, func: impl Fn(f64) -> f64, lb: Option<f64>, ub: Option<f64>) -> f64 {
        let (a, b) = self.dist.support();
        let lo = lb.unwrap_or(a * self.scale + self.loc);
        let hi = ub.unwrap_or(b * self.scale + self.loc);
        crate::integrate::quad(|x| func(x) * self.pdf(x), lo, hi).value
    }

    /// The non-central moment of order `n`.
    #[must_use]
    pub fn moment(&self, n: u32) -> f64 {
        let (m, v, s, k) = self.stats();
        if n >= 2 && self.dist.moment_diverges(n) {
            return f64::INFINITY;
        }
        match n {
            0 => 1.0,
            1 => m,
            2 => v + m * m,
            3 => {
                let sd = v.sqrt();
                s * sd * sd * sd + 3.0 * m * v + m * m * m
            }
            4 => {
                let sd = v.sqrt();
                let c4 = (k + 3.0) * v * v;
                let c3 = s * sd * sd * sd;
                c4 + 4.0 * m * c3 + 6.0 * m * m * v + m.powi(4)
            }
            _ => self.expect(|x| x.powi(n as i32), None, None),
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// the distributions

const LN_SQRT_2PI: f64 = 0.918_938_533_204_672_7;

/// The normal distribution.
#[derive(Clone, Copy, Debug, Default)]
pub struct Norm;

impl ContinuousDist for Norm {
    fn pdf0(&self, x: f64) -> f64 {
        (-x * x / 2.0).exp() / (2.0 * PI).sqrt()
    }
    fn logpdf0(&self, x: f64) -> f64 {
        -x * x / 2.0 - LN_SQRT_2PI
    }
    fn cdf0(&self, x: f64) -> f64 {
        sp::ndtr(x)
    }
    fn logcdf0(&self, x: f64) -> f64 {
        sp::log_ndtr(x)
    }
    fn sf0(&self, x: f64) -> f64 {
        sp::ndtr(-x)
    }
    fn logsf0(&self, x: f64) -> f64 {
        sp::log_ndtr(-x)
    }
    fn ppf0(&self, q: f64) -> f64 {
        sp::ndtri(q)
    }
    fn isf0(&self, q: f64) -> f64 {
        -sp::ndtri(q)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        (0.0, 1.0, 0.0, 0.0)
    }
    fn entropy0(&self) -> f64 {
        0.5 * ((2.0 * PI).ln() + 1.0)
    }
}

/// The exponential distribution.
#[derive(Clone, Copy, Debug, Default)]
pub struct Expon;

impl ContinuousDist for Expon {
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        (-x).exp()
    }
    fn logpdf0(&self, x: f64) -> f64 {
        -x
    }
    fn cdf0(&self, x: f64) -> f64 {
        -(-x).exp_m1()
    }
    fn logcdf0(&self, x: f64) -> f64 {
        (-(-x).exp_m1()).ln()
    }
    fn sf0(&self, x: f64) -> f64 {
        (-x).exp()
    }
    fn logsf0(&self, x: f64) -> f64 {
        -x
    }
    fn ppf0(&self, q: f64) -> f64 {
        -(-q).ln_1p()
    }
    fn isf0(&self, q: f64) -> f64 {
        -q.ln()
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        (1.0, 1.0, 2.0, 6.0)
    }
    fn entropy0(&self) -> f64 {
        1.0
    }
}

/// The uniform distribution on `[0, 1]`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Uniform;

impl ContinuousDist for Uniform {
    fn support(&self) -> (f64, f64) {
        (0.0, 1.0)
    }
    fn pdf0(&self, _x: f64) -> f64 {
        1.0
    }
    fn cdf0(&self, x: f64) -> f64 {
        x
    }
    fn ppf0(&self, q: f64) -> f64 {
        q
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        (0.5, 1.0 / 12.0, 0.0, -1.2)
    }
    fn entropy0(&self) -> f64 {
        0.0
    }
}

/// The log-normal distribution with shape `s`.
#[derive(Clone, Copy, Debug)]
pub struct Lognorm {
    /// The shape.
    pub s: f64,
}

impl ContinuousDist for Lognorm {
    fn args_ok(&self) -> bool {
        self.s > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        self.logpdf0(x).exp()
    }
    fn logpdf0(&self, x: f64) -> f64 {
        let lx = x.ln();
        -lx * lx / (2.0 * self.s * self.s) - (x * self.s).ln() - LN_SQRT_2PI
    }
    fn cdf0(&self, x: f64) -> f64 {
        sp::ndtr(x.ln() / self.s)
    }
    fn sf0(&self, x: f64) -> f64 {
        sp::ndtr(-x.ln() / self.s)
    }
    fn ppf0(&self, q: f64) -> f64 {
        (self.s * sp::ndtri(q)).exp()
    }
    fn isf0(&self, q: f64) -> f64 {
        (-self.s * sp::ndtri(q)).exp()
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let p = (self.s * self.s).exp();
        let mean = (self.s * self.s / 2.0).exp();
        let var = (self.s * self.s).exp_m1() * p;
        let skew = (2.0 + p) * (p - 1.0).sqrt();
        let kurt = p.powi(4) + 2.0 * p.powi(3) + 3.0 * p * p - 6.0;
        (mean, var, skew, kurt)
    }
    fn entropy0(&self) -> f64 {
        0.5 * (1.0 + (2.0 * PI * self.s * self.s).ln())
    }
}

/// The gamma distribution with shape `a`.
#[derive(Clone, Copy, Debug)]
pub struct Gamma {
    /// The shape.
    pub a: f64,
}

impl ContinuousDist for Gamma {
    fn args_ok(&self) -> bool {
        self.a > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        self.logpdf0(x).exp()
    }
    fn logpdf0(&self, x: f64) -> f64 {
        sp::xlogy(self.a - 1.0, x) - x - sp::gammaln(self.a)
    }
    fn cdf0(&self, x: f64) -> f64 {
        sp::gammainc(self.a, x)
    }
    fn sf0(&self, x: f64) -> f64 {
        sp::gammaincc(self.a, x)
    }
    fn ppf0(&self, q: f64) -> f64 {
        sp::gammaincinv(self.a, q)
    }
    fn isf0(&self, q: f64) -> f64 {
        sp::gammainccinv(self.a, q)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        (self.a, self.a, 2.0 / self.a.sqrt(), 6.0 / self.a)
    }
    fn entropy0(&self) -> f64 {
        self.a + sp::gammaln(self.a) + (1.0 - self.a) * sp::psi(self.a)
    }
}

/// The chi-squared distribution with `df` degrees of freedom.
#[derive(Clone, Copy, Debug)]
pub struct Chi2 {
    /// The degrees of freedom.
    pub df: f64,
}

impl ContinuousDist for Chi2 {
    fn args_ok(&self) -> bool {
        self.df > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        self.logpdf0(x).exp()
    }
    fn logpdf0(&self, x: f64) -> f64 {
        let h = self.df / 2.0;
        sp::xlogy(h - 1.0, x) - x / 2.0 - h * 2.0_f64.ln() - sp::gammaln(h)
    }
    fn cdf0(&self, x: f64) -> f64 {
        sp::chdtr(self.df, x)
    }
    fn sf0(&self, x: f64) -> f64 {
        sp::chdtrc(self.df, x)
    }
    fn ppf0(&self, q: f64) -> f64 {
        2.0 * sp::gammaincinv(self.df / 2.0, q)
    }
    fn isf0(&self, q: f64) -> f64 {
        2.0 * sp::gammainccinv(self.df / 2.0, q)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        (
            self.df,
            2.0 * self.df,
            (8.0 / self.df).sqrt(),
            12.0 / self.df,
        )
    }
    fn entropy0(&self) -> f64 {
        let h = self.df / 2.0;
        h + 2.0_f64.ln() + sp::gammaln(h) + (1.0 - h) * sp::psi(h)
    }
}

/// The beta distribution.
#[derive(Clone, Copy, Debug)]
pub struct Beta {
    /// The first shape.
    pub a: f64,
    /// The second shape.
    pub b: f64,
}

impl ContinuousDist for Beta {
    fn args_ok(&self) -> bool {
        self.a > 0.0 && self.b > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, 1.0)
    }
    fn pdf0(&self, x: f64) -> f64 {
        self.logpdf0(x).exp()
    }
    fn logpdf0(&self, x: f64) -> f64 {
        sp::xlogy(self.a - 1.0, x) + sp::xlog1py(self.b - 1.0, -x) - sp::betaln(self.a, self.b)
    }
    fn cdf0(&self, x: f64) -> f64 {
        sp::betainc(self.a, self.b, x)
    }
    fn sf0(&self, x: f64) -> f64 {
        sp::betaincc(self.a, self.b, x)
    }
    fn ppf0(&self, q: f64) -> f64 {
        sp::betaincinv(self.a, self.b, q)
    }
    fn isf0(&self, q: f64) -> f64 {
        sp::betainccinv(self.a, self.b, q)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let (a, b) = (self.a, self.b);
        let s = a + b;
        let mean = a / s;
        let var = a * b / (s * s * (s + 1.0));
        let skew = 2.0 * (b - a) * (s + 1.0).sqrt() / ((s + 2.0) * (a * b).sqrt());
        let kurt = 6.0 * ((a - b).powi(2) * (s + 1.0) - a * b * (s + 2.0))
            / (a * b * (s + 2.0) * (s + 3.0));
        (mean, var, skew, kurt)
    }
    fn entropy0(&self) -> f64 {
        let (a, b) = (self.a, self.b);
        sp::betaln(a, b) - (a - 1.0) * sp::psi(a) - (b - 1.0) * sp::psi(b)
            + (a + b - 2.0) * sp::psi(a + b)
    }
}

/// Student's t distribution with `df` degrees of freedom.
#[derive(Clone, Copy, Debug)]
pub struct StudentT {
    /// The degrees of freedom.
    pub df: f64,
}

impl ContinuousDist for StudentT {
    fn args_ok(&self) -> bool {
        self.df > 0.0
    }
    fn pdf0(&self, x: f64) -> f64 {
        self.logpdf0(x).exp()
    }
    fn logpdf0(&self, x: f64) -> f64 {
        let df = self.df;
        let r = (df + 1.0) / 2.0;
        sp::gammaln(r) - sp::gammaln(df / 2.0) - 0.5 * (df * PI).ln() - r * (x * x / df).ln_1p()
    }
    fn cdf0(&self, x: f64) -> f64 {
        sp::stdtr(self.df, x)
    }
    fn sf0(&self, x: f64) -> f64 {
        sp::stdtr(self.df, -x)
    }
    fn ppf0(&self, q: f64) -> f64 {
        sp::stdtrit(self.df, q)
    }
    fn isf0(&self, q: f64) -> f64 {
        -sp::stdtrit(self.df, q)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let df = self.df;
        let mean = if df > 1.0 { 0.0 } else { f64::NAN };
        let var = if df > 2.0 {
            df / (df - 2.0)
        } else if df > 1.0 {
            f64::INFINITY
        } else {
            f64::NAN
        };
        let skew = if df > 3.0 { 0.0 } else { f64::NAN };
        let kurt = if df > 4.0 {
            6.0 / (df - 4.0)
        } else if df > 2.0 {
            f64::INFINITY
        } else {
            f64::NAN
        };
        (mean, var, skew, kurt)
    }
    fn entropy0(&self) -> f64 {
        let df = self.df;
        let h = (df + 1.0) / 2.0;
        h * (sp::psi(h) - sp::psi(df / 2.0)) + (df.sqrt() * sp::beta(df / 2.0, 0.5)).ln()
    }
}

/// The F distribution.
#[derive(Clone, Copy, Debug)]
pub struct FDist {
    /// Numerator degrees of freedom.
    pub dfn: f64,
    /// Denominator degrees of freedom.
    pub dfd: f64,
}

impl ContinuousDist for FDist {
    fn args_ok(&self) -> bool {
        self.dfn > 0.0 && self.dfd > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        self.logpdf0(x).exp()
    }
    fn logpdf0(&self, x: f64) -> f64 {
        let (m, n) = (self.dfn, self.dfd);
        0.5 * (sp::xlogy(m, m) + sp::xlogy(n, n)) + sp::xlogy(m / 2.0 - 1.0, x)
            - 0.5 * (m + n) * (n + m * x).ln()
            - sp::betaln(m / 2.0, n / 2.0)
    }
    fn cdf0(&self, x: f64) -> f64 {
        sp::fdtr(self.dfn, self.dfd, x)
    }
    fn sf0(&self, x: f64) -> f64 {
        sp::fdtrc(self.dfn, self.dfd, x)
    }
    fn ppf0(&self, q: f64) -> f64 {
        sp::fdtri(self.dfn, self.dfd, q)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let (m, n) = (self.dfn, self.dfd);
        let mean = if n > 2.0 { n / (n - 2.0) } else { f64::NAN };
        let var = if n > 4.0 {
            2.0 * n * n * (m + n - 2.0) / (m * (n - 2.0).powi(2) * (n - 4.0))
        } else {
            f64::NAN
        };
        let skew = if n > 6.0 {
            (2.0 * m + n - 2.0) * (8.0 * (n - 4.0)).sqrt()
                / ((n - 6.0) * (m * (m + n - 2.0)).sqrt())
        } else {
            f64::NAN
        };
        let kurt = if n > 8.0 {
            12.0 * (m * (5.0 * n - 22.0) * (m + n - 2.0) + (n - 4.0) * (n - 2.0).powi(2))
                / (m * (n - 6.0) * (n - 8.0) * (m + n - 2.0))
        } else {
            f64::NAN
        };
        (mean, var, skew, kurt)
    }
    fn entropy0(&self) -> f64 {
        let (m, n) = (self.dfn, self.dfd);
        (n / m).ln() + sp::betaln(m / 2.0, n / 2.0) + (1.0 - m / 2.0) * sp::psi(m / 2.0)
            - (1.0 + n / 2.0) * sp::psi(n / 2.0)
            + (m + n) / 2.0 * sp::psi((m + n) / 2.0)
    }
}

/// The Cauchy distribution.
#[derive(Clone, Copy, Debug, Default)]
pub struct Cauchy;

impl ContinuousDist for Cauchy {
    fn pdf0(&self, x: f64) -> f64 {
        1.0 / (PI * (1.0 + x * x))
    }
    fn cdf0(&self, x: f64) -> f64 {
        0.5 + x.atan() / PI
    }
    fn ppf0(&self, q: f64) -> f64 {
        (PI * q - PI / 2.0).tan()
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        (f64::NAN, f64::NAN, f64::NAN, f64::NAN)
    }
    fn entropy0(&self) -> f64 {
        (4.0 * PI).ln()
    }
}

/// The Laplace distribution.
#[derive(Clone, Copy, Debug, Default)]
pub struct Laplace;

impl ContinuousDist for Laplace {
    fn pdf0(&self, x: f64) -> f64 {
        0.5 * (-x.abs()).exp()
    }
    fn cdf0(&self, x: f64) -> f64 {
        if x > 0.0 {
            1.0 - 0.5 * (-x).exp()
        } else {
            0.5 * x.exp()
        }
    }
    fn sf0(&self, x: f64) -> f64 {
        if x > 0.0 {
            0.5 * (-x).exp()
        } else {
            1.0 - 0.5 * x.exp()
        }
    }
    fn ppf0(&self, q: f64) -> f64 {
        if q > 0.5 {
            -(2.0 - 2.0 * q).ln()
        } else {
            (2.0 * q).ln()
        }
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        (0.0, 2.0, 0.0, 3.0)
    }
    fn entropy0(&self) -> f64 {
        2.0_f64.ln() + 1.0
    }
}

/// The logistic distribution.
#[derive(Clone, Copy, Debug, Default)]
pub struct Logistic;

impl ContinuousDist for Logistic {
    fn pdf0(&self, x: f64) -> f64 {
        let e = (-x).exp();
        e / ((1.0 + e) * (1.0 + e))
    }
    fn logpdf0(&self, x: f64) -> f64 {
        -x - 2.0 * (-x).exp().ln_1p()
    }
    fn cdf0(&self, x: f64) -> f64 {
        sp::expit(x)
    }
    fn logcdf0(&self, x: f64) -> f64 {
        sp::log_expit(x)
    }
    fn sf0(&self, x: f64) -> f64 {
        sp::expit(-x)
    }
    fn ppf0(&self, q: f64) -> f64 {
        sp::logit(q)
    }
    fn isf0(&self, q: f64) -> f64 {
        -sp::logit(q)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        (0.0, PI * PI / 3.0, 0.0, 1.2)
    }
    fn entropy0(&self) -> f64 {
        2.0
    }
}

/// The right-skewed Gumbel distribution.
#[derive(Clone, Copy, Debug, Default)]
pub struct GumbelR;

impl ContinuousDist for GumbelR {
    fn pdf0(&self, x: f64) -> f64 {
        (-(x + (-x).exp())).exp()
    }
    fn logpdf0(&self, x: f64) -> f64 {
        -x - (-x).exp()
    }
    fn cdf0(&self, x: f64) -> f64 {
        (-(-x).exp()).exp()
    }
    fn logcdf0(&self, x: f64) -> f64 {
        -(-x).exp()
    }
    fn sf0(&self, x: f64) -> f64 {
        -(-(-x).exp()).exp_m1()
    }
    fn ppf0(&self, q: f64) -> f64 {
        -(-q.ln()).ln()
    }
    fn isf0(&self, q: f64) -> f64 {
        -(-(-q).ln_1p()).ln()
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        (
            EULER,
            PI * PI / 6.0,
            12.0 * 6.0_f64.sqrt() * sp::zeta(3.0) / PI.powi(3),
            12.0 / 5.0,
        )
    }
    fn entropy0(&self) -> f64 {
        EULER + 1.0
    }
}

/// The left-skewed Gumbel distribution.
#[derive(Clone, Copy, Debug, Default)]
pub struct GumbelL;

impl ContinuousDist for GumbelL {
    fn pdf0(&self, x: f64) -> f64 {
        (x - x.exp()).exp()
    }
    fn logpdf0(&self, x: f64) -> f64 {
        x - x.exp()
    }
    fn cdf0(&self, x: f64) -> f64 {
        -(-x.exp()).exp_m1()
    }
    fn sf0(&self, x: f64) -> f64 {
        (-x.exp()).exp()
    }
    fn logsf0(&self, x: f64) -> f64 {
        -x.exp()
    }
    fn ppf0(&self, q: f64) -> f64 {
        (-(-q).ln_1p()).ln()
    }
    fn isf0(&self, q: f64) -> f64 {
        (-q.ln()).ln()
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        (
            -EULER,
            PI * PI / 6.0,
            -12.0 * 6.0_f64.sqrt() * sp::zeta(3.0) / PI.powi(3),
            12.0 / 5.0,
        )
    }
    fn entropy0(&self) -> f64 {
        EULER + 1.0
    }
}

/// The Weibull minimum distribution with shape `c`.
#[derive(Clone, Copy, Debug)]
pub struct WeibullMin {
    /// The shape.
    pub c: f64,
}

impl WeibullMin {
    fn raw_moment(&self, n: f64) -> f64 {
        sp::gamma(1.0 + n / self.c)
    }

    /// `x^c`: the common shapes 1/2, 1, 3/2 and 2 without the general `powf` (a square root and a product differ from it by at most
    /// about an ulp).
    #[inline]
    fn xc(&self, x: f64) -> f64 {
        if self.c == 1.0 {
            x
        } else if self.c == 2.0 {
            x * x
        } else if self.c == 0.5 {
            x.sqrt()
        } else if self.c == 1.5 {
            x * x.sqrt()
        } else {
            x.powf(self.c)
        }
    }
}

impl ContinuousDist for WeibullMin {
    fn args_ok(&self) -> bool {
        self.c > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        self.c * x.powf(self.c - 1.0) * (-self.xc(x)).exp()
    }
    fn logpdf0(&self, x: f64) -> f64 {
        self.c.ln() + sp::xlogy(self.c - 1.0, x) - self.xc(x)
    }
    fn cdf0(&self, x: f64) -> f64 {
        -(-self.xc(x)).exp_m1()
    }
    fn sf0(&self, x: f64) -> f64 {
        (-self.xc(x)).exp()
    }
    fn logsf0(&self, x: f64) -> f64 {
        -self.xc(x)
    }
    fn ppf0(&self, q: f64) -> f64 {
        (-(-q).ln_1p()).powf(1.0 / self.c)
    }
    fn isf0(&self, q: f64) -> f64 {
        (-q.ln()).powf(1.0 / self.c)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let (m1, m2, m3, m4) = (
            self.raw_moment(1.0),
            self.raw_moment(2.0),
            self.raw_moment(3.0),
            self.raw_moment(4.0),
        );
        let var = m2 - m1 * m1;
        let skew = (m3 - 3.0 * m1 * var - m1.powi(3)) / var.powf(1.5);
        let kurt = (m4 - 4.0 * m1 * m3 + 6.0 * m1 * m1 * m2 - 3.0 * m1.powi(4)) / (var * var) - 3.0;
        (m1, var, skew, kurt)
    }
    fn entropy0(&self) -> f64 {
        EULER * (1.0 - 1.0 / self.c) - self.c.ln() + 1.0
    }
}

/// The Weibull maximum distribution with shape `c`.
#[derive(Clone, Copy, Debug)]
pub struct WeibullMax {
    /// The shape.
    pub c: f64,
}

impl ContinuousDist for WeibullMax {
    fn args_ok(&self) -> bool {
        self.c > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (f64::NEG_INFINITY, 0.0)
    }
    fn pdf0(&self, x: f64) -> f64 {
        WeibullMin { c: self.c }.pdf0(-x)
    }
    fn logpdf0(&self, x: f64) -> f64 {
        WeibullMin { c: self.c }.logpdf0(-x)
    }
    fn cdf0(&self, x: f64) -> f64 {
        (-(-x).powf(self.c)).exp()
    }
    fn sf0(&self, x: f64) -> f64 {
        -(-(-x).powf(self.c)).exp_m1()
    }
    fn ppf0(&self, q: f64) -> f64 {
        -(-q.ln()).powf(1.0 / self.c)
    }
    fn isf0(&self, q: f64) -> f64 {
        -(-(-q).ln_1p()).powf(1.0 / self.c)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let (m, v, s, k) = WeibullMin { c: self.c }.stats0();
        (-m, v, -s, k)
    }
    fn entropy0(&self) -> f64 {
        WeibullMin { c: self.c }.entropy0()
    }
}

/// The Pareto distribution with shape `b`.
#[derive(Clone, Copy, Debug)]
pub struct Pareto {
    /// The shape.
    pub b: f64,
}

impl ContinuousDist for Pareto {
    fn args_ok(&self) -> bool {
        self.b > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (1.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        self.b / x.powf(self.b + 1.0)
    }
    fn logpdf0(&self, x: f64) -> f64 {
        self.b.ln() - (self.b + 1.0) * x.ln()
    }
    fn cdf0(&self, x: f64) -> f64 {
        1.0 - x.powf(-self.b)
    }
    fn sf0(&self, x: f64) -> f64 {
        x.powf(-self.b)
    }
    fn ppf0(&self, q: f64) -> f64 {
        (1.0 - q).powf(-1.0 / self.b)
    }
    fn isf0(&self, q: f64) -> f64 {
        q.powf(-1.0 / self.b)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let b = self.b;
        let mean = if b > 1.0 {
            b / (b - 1.0)
        } else {
            f64::INFINITY
        };
        let var = if b > 2.0 {
            b / ((b - 1.0).powi(2) * (b - 2.0))
        } else if b > 1.0 {
            f64::INFINITY
        } else {
            f64::NAN
        };
        let skew = if b > 3.0 {
            2.0 * (b + 1.0) / (b - 3.0) * ((b - 2.0) / b).sqrt()
        } else {
            f64::NAN
        };
        let kurt = if b > 4.0 {
            6.0 * (b.powi(3) + b * b - 6.0 * b - 2.0) / (b * (b - 3.0) * (b - 4.0))
        } else {
            f64::NAN
        };
        (mean, var, skew, kurt)
    }
    fn entropy0(&self) -> f64 {
        1.0 + 1.0 / self.b - self.b.ln()
    }
}

/// The Rayleigh distribution.
#[derive(Clone, Copy, Debug, Default)]
pub struct Rayleigh;

impl ContinuousDist for Rayleigh {
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        x * (-x * x / 2.0).exp()
    }
    fn logpdf0(&self, x: f64) -> f64 {
        x.ln() - x * x / 2.0
    }
    fn cdf0(&self, x: f64) -> f64 {
        -(-x * x / 2.0).exp_m1()
    }
    fn sf0(&self, x: f64) -> f64 {
        (-x * x / 2.0).exp()
    }
    fn ppf0(&self, q: f64) -> f64 {
        (-2.0 * (-q).ln_1p()).sqrt()
    }
    fn isf0(&self, q: f64) -> f64 {
        (-2.0 * q.ln()).sqrt()
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let mean = (PI / 2.0).sqrt();
        let var = (4.0 - PI) / 2.0;
        let skew = 2.0 * PI.sqrt() * (PI - 3.0) / (4.0 - PI).powf(1.5);
        let kurt = -(6.0 * PI * PI - 24.0 * PI + 16.0) / (4.0 - PI).powi(2);
        (mean, var, skew, kurt)
    }
    fn entropy0(&self) -> f64 {
        EULER / 2.0 + 1.0 - 0.5 * 2.0_f64.ln()
    }
}

/// The half-normal distribution.
#[derive(Clone, Copy, Debug, Default)]
pub struct HalfNorm;

impl ContinuousDist for HalfNorm {
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        (2.0 / PI).sqrt() * (-x * x / 2.0).exp()
    }
    fn logpdf0(&self, x: f64) -> f64 {
        0.5 * (2.0 / PI).ln() - x * x / 2.0
    }
    fn cdf0(&self, x: f64) -> f64 {
        2.0 * sp::ndtr(x) - 1.0
    }
    fn sf0(&self, x: f64) -> f64 {
        2.0 * sp::ndtr(-x)
    }
    fn ppf0(&self, q: f64) -> f64 {
        sp::ndtri((1.0 + q) / 2.0)
    }
    fn isf0(&self, q: f64) -> f64 {
        -sp::ndtri(q / 2.0)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        (
            (2.0 / PI).sqrt(),
            1.0 - 2.0 / PI,
            2.0_f64.sqrt() * (4.0 - PI) / (PI - 2.0).powf(1.5),
            8.0 * (PI - 3.0) / (PI - 2.0).powi(2),
        )
    }
    fn entropy0(&self) -> f64 {
        0.5 * (PI * E / 2.0).ln()
    }
}

/// The inverse gamma distribution with shape `a`.
#[derive(Clone, Copy, Debug)]
pub struct InvGamma {
    /// The shape.
    pub a: f64,
}

impl ContinuousDist for InvGamma {
    fn args_ok(&self) -> bool {
        self.a > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        self.logpdf0(x).exp()
    }
    fn logpdf0(&self, x: f64) -> f64 {
        -(self.a + 1.0) * x.ln() - sp::gammaln(self.a) - 1.0 / x
    }
    fn cdf0(&self, x: f64) -> f64 {
        sp::gammaincc(self.a, 1.0 / x)
    }
    fn sf0(&self, x: f64) -> f64 {
        sp::gammainc(self.a, 1.0 / x)
    }
    fn ppf0(&self, q: f64) -> f64 {
        1.0 / sp::gammainccinv(self.a, q)
    }
    fn isf0(&self, q: f64) -> f64 {
        1.0 / sp::gammaincinv(self.a, q)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let a = self.a;
        let mean = if a > 1.0 {
            1.0 / (a - 1.0)
        } else {
            f64::INFINITY
        };
        let var = if a > 2.0 {
            1.0 / ((a - 1.0).powi(2) * (a - 2.0))
        } else if a > 1.0 {
            f64::INFINITY
        } else {
            f64::NAN
        };
        let skew = if a > 3.0 {
            4.0 * (a - 2.0).sqrt() / (a - 3.0)
        } else {
            f64::NAN
        };
        let kurt = if a > 4.0 {
            6.0 * (5.0 * a - 11.0) / ((a - 3.0) * (a - 4.0))
        } else {
            f64::NAN
        };
        (mean, var, skew, kurt)
    }
    fn entropy0(&self) -> f64 {
        let a = self.a;
        a - (1.0 + a) * sp::psi(a) + sp::gammaln(a)
    }
}

/// The Maxwell distribution (the chi distribution with three degrees of freedom).
#[derive(Clone, Copy, Debug, Default)]
pub struct Maxwell;

impl ContinuousDist for Maxwell {
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        (2.0 / PI).sqrt() * x * x * (-x * x / 2.0).exp()
    }
    fn cdf0(&self, x: f64) -> f64 {
        sp::gammainc(1.5, x * x / 2.0)
    }
    fn sf0(&self, x: f64) -> f64 {
        sp::gammaincc(1.5, x * x / 2.0)
    }
    fn ppf0(&self, q: f64) -> f64 {
        (2.0 * sp::gammaincinv(1.5, q)).sqrt()
    }
    fn isf0(&self, q: f64) -> f64 {
        (2.0 * sp::gammainccinv(1.5, q)).sqrt()
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let mean = 2.0 * (2.0 / PI).sqrt();
        let var = 3.0 - 8.0 / PI;
        let skew = 2.0 * 2f64.sqrt() * (16.0 - 5.0 * PI) / (3.0 * PI - 8.0).powf(1.5);
        let kurt = (-12.0 * PI * PI + 160.0 * PI - 384.0) / (3.0 * PI - 8.0).powi(2);
        (mean, var, skew, kurt)
    }
    fn entropy0(&self) -> f64 {
        EULER + 0.5 * (2.0 * PI).ln() - 0.5
    }
}

/// The chi distribution with `df` degrees of freedom.
#[derive(Clone, Copy, Debug)]
pub struct Chi {
    /// The degrees of freedom.
    pub df: f64,
}

impl ContinuousDist for Chi {
    fn args_ok(&self) -> bool {
        self.df > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        self.logpdf0(x).exp()
    }
    fn logpdf0(&self, x: f64) -> f64 {
        let h = self.df / 2.0;
        sp::xlogy(self.df - 1.0, x) - x * x / 2.0 - (h - 1.0) * 2f64.ln() - sp::gammaln(h)
    }
    fn cdf0(&self, x: f64) -> f64 {
        sp::gammainc(self.df / 2.0, x * x / 2.0)
    }
    fn sf0(&self, x: f64) -> f64 {
        sp::gammaincc(self.df / 2.0, x * x / 2.0)
    }
    fn ppf0(&self, q: f64) -> f64 {
        (2.0 * sp::gammaincinv(self.df / 2.0, q)).sqrt()
    }
    fn isf0(&self, q: f64) -> f64 {
        (2.0 * sp::gammainccinv(self.df / 2.0, q)).sqrt()
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let df = self.df;
        let mu = 2f64.sqrt() * (sp::gammaln(df / 2.0 + 0.5) - sp::gammaln(df / 2.0)).exp();
        let mu2 = df - mu * mu;
        let g1 = (2.0 * mu.powi(3) + mu * (1.0 - 2.0 * df)) / mu2.powf(1.5);
        let g2 = (2.0 * df * (1.0 - df) - 6.0 * mu.powi(4) + 4.0 * mu * mu * (2.0 * df - 1.0))
            / (mu2 * mu2);
        (mu, mu2, g1, g2)
    }
    fn entropy0(&self) -> f64 {
        let df = self.df;
        sp::gammaln(0.5 * df) + 0.5 * (df - 2f64.ln() - (df - 1.0) * sp::psi(0.5 * df))
    }
}

/// The Lomax (Pareto type II) distribution with shape `c`.
#[derive(Clone, Copy, Debug)]
pub struct Lomax {
    /// The shape.
    pub c: f64,
}

impl ContinuousDist for Lomax {
    fn args_ok(&self) -> bool {
        self.c > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        self.c / (1.0 + x).powf(self.c + 1.0)
    }
    fn logpdf0(&self, x: f64) -> f64 {
        self.c.ln() - (self.c + 1.0) * x.ln_1p()
    }
    fn cdf0(&self, x: f64) -> f64 {
        -(-self.c * x.ln_1p()).exp_m1()
    }
    fn sf0(&self, x: f64) -> f64 {
        (-self.c * x.ln_1p()).exp()
    }
    fn ppf0(&self, q: f64) -> f64 {
        (-(-q).ln_1p() / self.c).exp_m1()
    }
    fn isf0(&self, q: f64) -> f64 {
        (-q.ln() / self.c).exp_m1()
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let c = self.c;
        let mean = if c > 1.0 {
            1.0 / (c - 1.0)
        } else {
            f64::INFINITY
        };
        let var = if c > 2.0 {
            c / ((c - 1.0).powi(2) * (c - 2.0))
        } else {
            f64::NAN
        };
        let skew = if c > 3.0 {
            2.0 * (1.0 + c) / (c - 3.0) * ((c - 2.0) / c).sqrt()
        } else {
            f64::NAN
        };
        let kurt = if c > 4.0 {
            6.0 * (c.powi(3) + c * c - 6.0 * c - 2.0) / (c * (c - 3.0) * (c - 4.0))
        } else {
            f64::NAN
        };
        (mean, var, skew, kurt)
    }
    fn entropy0(&self) -> f64 {
        1.0 + 1.0 / self.c - self.c.ln()
    }
}

/// The power-law distribution on `[0, 1]` with exponent `a`.
#[derive(Clone, Copy, Debug)]
pub struct PowerLaw {
    /// The exponent.
    pub a: f64,
}

impl ContinuousDist for PowerLaw {
    fn args_ok(&self) -> bool {
        self.a > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, 1.0)
    }
    fn pdf0(&self, x: f64) -> f64 {
        self.a * x.powf(self.a - 1.0)
    }
    fn cdf0(&self, x: f64) -> f64 {
        x.powf(self.a)
    }
    fn ppf0(&self, q: f64) -> f64 {
        q.powf(1.0 / self.a)
    }
    fn isf0(&self, q: f64) -> f64 {
        (1.0 - q).powf(1.0 / self.a)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let a = self.a;
        let mean = a / (a + 1.0);
        let var = a / ((a + 1.0).powi(2) * (a + 2.0));
        let skew = 2.0 * (1.0 - a) * (a + 2.0).sqrt() / ((a + 3.0) * a.sqrt());
        let kurt = 6.0 * (a.powi(3) - a * a - 6.0 * a + 2.0) / (a * (a + 3.0) * (a + 4.0));
        (mean, var, skew, kurt)
    }
    fn entropy0(&self) -> f64 {
        1.0 - 1.0 / self.a - self.a.ln()
    }
}

/// The triangular distribution on `[0, 1]` with the mode at `c`.
#[derive(Clone, Copy, Debug)]
pub struct Triang {
    /// The mode, in `[0, 1]`.
    pub c: f64,
}

impl ContinuousDist for Triang {
    fn args_ok(&self) -> bool {
        (0.0..=1.0).contains(&self.c)
    }
    fn support(&self) -> (f64, f64) {
        (0.0, 1.0)
    }
    fn pdf0(&self, x: f64) -> f64 {
        if x < self.c {
            2.0 * x / self.c
        } else {
            2.0 * (1.0 - x) / (1.0 - self.c)
        }
    }
    fn cdf0(&self, x: f64) -> f64 {
        if x < self.c {
            x * x / self.c
        } else {
            1.0 - (1.0 - x).powi(2) / (1.0 - self.c)
        }
    }
    fn ppf0(&self, q: f64) -> f64 {
        if q < self.c {
            (q * self.c).sqrt()
        } else {
            1.0 - ((1.0 - q) * (1.0 - self.c)).sqrt()
        }
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let c = self.c;
        let v = 1.0 - c + c * c;
        (
            (1.0 + c) / 3.0,
            v / 18.0,
            2f64.sqrt() * (2.0 * c - 1.0) * (c + 1.0) * (c - 2.0) / (5.0 * v.powf(1.5)),
            -0.6,
        )
    }
    fn entropy0(&self) -> f64 {
        0.5 - 2f64.ln()
    }
}

/// The arcsine distribution on `[0, 1]`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Arcsine;

impl ContinuousDist for Arcsine {
    fn support(&self) -> (f64, f64) {
        (0.0, 1.0)
    }
    fn pdf0(&self, x: f64) -> f64 {
        1.0 / (PI * (x * (1.0 - x)).sqrt())
    }
    fn cdf0(&self, x: f64) -> f64 {
        2.0 / PI * x.sqrt().asin()
    }
    fn ppf0(&self, q: f64) -> f64 {
        (PI * q / 2.0).sin().powi(2)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        (0.5, 0.125, 0.0, -1.5)
    }
    fn entropy0(&self) -> f64 {
        (PI / 4.0).ln()
    }
}

#[cfg(test)]
mod weibull_shape_tests {
    use super::*;

    #[test]
    fn common_shapes_agree_with_powf() {
        for c in [0.5, 1.0, 1.5, 2.0, 2.5] {
            let d = WeibullMin { c };
            for x in [0.0, 1e-300, 1e-8, 0.3, 1.0, 2.5, 40.0, f64::INFINITY] {
                let want_sf = (-x.powf(c)).exp();
                let got = d.sf0(x);
                assert!(
                    (got - want_sf).abs()
                        <= 1e-15 * (1.0 + x.powf(c).min(1e3)) * want_sf.abs().max(1e-300),
                    "c={c} x={x}"
                );
                let want_cdf = -(-x.powf(c)).exp_m1();
                let got = d.cdf0(x);
                assert!(
                    (got - want_cdf).abs()
                        <= 1e-15 * (1.0 + x.powf(c).min(1e3)) * want_cdf.abs().max(1e-300),
                    "c={c} x={x}"
                );
            }
            assert!(d.cdf0(f64::NAN).is_nan());
        }
    }
}
