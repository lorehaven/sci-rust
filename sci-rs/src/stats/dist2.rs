//! More continuous distributions of `scipy.stats`, in standard form: closed-form density, distribution function and quantile, with
//! the moments and the entropy computed by quadrature of the density where SciPy has no shorter route.

#![allow(clippy::many_single_char_names)]

use std::f64::consts::PI;

use super::dist::ContinuousDist;
use crate::integrate::quad_with;
use crate::optimize::brentq;
use crate::special as sp;

/// The mean, variance, skewness and excess kurtosis by integrating the density over the support.
fn num_stats<D: ContinuousDist>(d: &D) -> (f64, f64, f64, f64) {
    let (a, b) = d.support();
    let int = |f: &dyn Fn(f64) -> f64| quad_with(f, a, b, 1e-12, 1e-12, 400).value;
    let m = int(&|x| x * d.pdf0(x));
    let c2 = int(&|x| (x - m).powi(2) * d.pdf0(x));
    let c3 = int(&|x| (x - m).powi(3) * d.pdf0(x));
    let c4 = int(&|x| (x - m).powi(4) * d.pdf0(x));
    (m, c2, c3 / c2.powf(1.5), c4 / (c2 * c2) - 3.0)
}

/// The differential entropy `-int f ln f`.
fn num_entropy<D: ContinuousDist>(d: &D) -> f64 {
    let (a, b) = d.support();
    -quad_with(
        |x| {
            let f = d.pdf0(x);
            if f > 0.0 { f * f.ln() } else { 0.0 }
        },
        a,
        b,
        1e-12,
        1e-12,
        400,
    )
    .value
}

/// The quantile by bracketing and Brent's method on the distribution function.
fn num_ppf<D: ContinuousDist>(d: &D, q: f64) -> f64 {
    if !(0.0..=1.0).contains(&q) || q.is_nan() {
        return f64::NAN;
    }
    let (a, b) = d.support();
    if q == 0.0 {
        return a;
    }
    if q == 1.0 {
        return b;
    }
    let mut lo = if a.is_finite() { a } else { -1.0 };
    let mut hi = if b.is_finite() { b } else { 1.0 };
    while !a.is_finite() && d.cdf0(lo) > q {
        lo *= 2.0;
    }
    while !b.is_finite() && d.cdf0(hi) < q {
        hi *= 2.0;
    }
    if a.is_finite() && d.cdf0(a) >= q {
        return a;
    }
    brentq(|x| d.cdf0(x) - q, lo, hi, 1e-15, 4.0 * f64::EPSILON, 300).map_or(f64::NAN, |r| r.root)
}

/// The mean, variance, skewness and excess kurtosis from the raw moments `m1..m4` (NaN where a moment does not exist).
fn stats_from_raw(m: [f64; 4]) -> (f64, f64, f64, f64) {
    let [m1, m2, m3, m4] = m;
    let var = m2 - m1 * m1;
    let c3 = m3 - 3.0 * m1 * m2 + 2.0 * m1.powi(3);
    let c4 = m4 - 4.0 * m1 * m3 + 6.0 * m1 * m1 * m2 - 3.0 * m1.powi(4);
    (m1, var, c3 / var.powf(1.5), c4 / (var * var) - 3.0)
}

macro_rules! numeric {
    () => {
        fn stats0(&self) -> (f64, f64, f64, f64) {
            num_stats(self)
        }
        fn entropy0(&self) -> f64 {
            num_entropy(self)
        }
    };
}

macro_rules! dist {
    ($(#[$m:meta])* $name:ident { $($(#[$fm:meta])* $f:ident),* }) => {
        $(#[$m])*
        #[derive(Clone, Copy, Debug)]
        pub struct $name { $($(#[$fm])* pub $f: f64),* }
    };
}

/// `scipy.stats.cosine`.
#[derive(Clone, Copy, Debug)]
pub struct Cosine;

impl ContinuousDist for Cosine {
    fn support(&self) -> (f64, f64) {
        (-PI, PI)
    }
    fn pdf0(&self, x: f64) -> f64 {
        (1.0 + x.cos()) / (2.0 * PI)
    }
    fn cdf0(&self, x: f64) -> f64 {
        0.5 + (x + x.sin()) / (2.0 * PI)
    }
    fn ppf0(&self, q: f64) -> f64 {
        num_ppf(self, q)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        (
            0.0,
            PI * PI / 3.0 - 2.0,
            0.0,
            -6.0 * (PI.powi(4) - 90.0) / (5.0 * (PI * PI - 6.0).powi(2)),
        )
    }
    fn entropy0(&self) -> f64 {
        (4.0 * PI).ln() - 1.0
    }
}

/// `scipy.stats.anglit`.
#[derive(Clone, Copy, Debug)]
pub struct Anglit;

impl ContinuousDist for Anglit {
    fn support(&self) -> (f64, f64) {
        (-PI / 4.0, PI / 4.0)
    }
    fn pdf0(&self, x: f64) -> f64 {
        (2.0 * x).cos()
    }
    fn cdf0(&self, x: f64) -> f64 {
        (x + PI / 4.0).sin().powi(2)
    }
    fn ppf0(&self, q: f64) -> f64 {
        q.sqrt().asin() - PI / 4.0
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        (
            0.0,
            PI * PI / 16.0 - 0.5,
            0.0,
            -2.0 * (PI.powi(4) - 96.0) / (PI * PI - 8.0).powi(2),
        )
    }
    fn entropy0(&self) -> f64 {
        1.0 - std::f64::consts::LN_2
    }
}

/// `scipy.stats.semicircular`.
#[derive(Clone, Copy, Debug)]
pub struct Semicircular;

impl ContinuousDist for Semicircular {
    fn support(&self) -> (f64, f64) {
        (-1.0, 1.0)
    }
    fn pdf0(&self, x: f64) -> f64 {
        2.0 / PI * (1.0 - x * x).sqrt()
    }
    fn cdf0(&self, x: f64) -> f64 {
        0.5 + x * (1.0 - x * x).sqrt() / PI + x.asin() / PI
    }
    fn ppf0(&self, q: f64) -> f64 {
        num_ppf(self, q)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        (0.0, 0.25, 0.0, -1.0)
    }
    fn entropy0(&self) -> f64 {
        (PI).ln() - 0.5
    }
}

dist!(
    /// `scipy.stats.gompertz`.
    Gompertz {
        /// The shape.
        c
    }
);

impl ContinuousDist for Gompertz {
    fn args_ok(&self) -> bool {
        self.c > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        self.c * (x - self.c * x.exp_m1()).exp()
    }
    fn cdf0(&self, x: f64) -> f64 {
        -(-self.c * x.exp_m1()).exp_m1()
    }
    fn sf0(&self, x: f64) -> f64 {
        (-self.c * x.exp_m1()).exp()
    }
    fn ppf0(&self, q: f64) -> f64 {
        (-(-q).ln_1p() / self.c).ln_1p()
    }
    fn isf0(&self, q: f64) -> f64 {
        (-q.ln() / self.c).ln_1p()
    }
    numeric!();
}

dist!(
    /// `scipy.stats.fisk` (the log-logistic distribution).
    Fisk {
        /// The shape.
        c
    }
);

impl ContinuousDist for Fisk {
    fn args_ok(&self) -> bool {
        self.c > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        self.c * x.powf(self.c - 1.0) / (1.0 + x.powf(self.c)).powi(2)
    }
    fn cdf0(&self, x: f64) -> f64 {
        1.0 / (1.0 + x.powf(-self.c))
    }
    fn sf0(&self, x: f64) -> f64 {
        1.0 / (1.0 + x.powf(self.c))
    }
    fn ppf0(&self, q: f64) -> f64 {
        (q / (1.0 - q)).powf(1.0 / self.c)
    }
    fn isf0(&self, q: f64) -> f64 {
        ((1.0 - q) / q).powf(1.0 / self.c)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let c = self.c;
        let raw = |k: f64| {
            if c > k {
                sp::gamma(1.0 + k / c) * sp::gamma(1.0 - k / c)
            } else {
                f64::NAN
            }
        };
        stats_from_raw([raw(1.0), raw(2.0), raw(3.0), raw(4.0)])
    }
    fn entropy0(&self) -> f64 {
        num_entropy(self)
    }
}

dist!(
    /// `scipy.stats.burr`.
    Burr {
        /// The first shape.
        c,
        /// The second shape.
        d
    }
);

impl ContinuousDist for Burr {
    fn args_ok(&self) -> bool {
        self.c > 0.0 && self.d > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        self.c * self.d * x.powf(-self.c - 1.0) * (1.0 + x.powf(-self.c)).powf(-self.d - 1.0)
    }
    fn cdf0(&self, x: f64) -> f64 {
        (1.0 + x.powf(-self.c)).powf(-self.d)
    }
    fn ppf0(&self, q: f64) -> f64 {
        (q.powf(-1.0 / self.d) - 1.0).powf(-1.0 / self.c)
    }
    numeric!();
}

dist!(
    /// `scipy.stats.burr12`.
    Burr12 {
        /// The first shape.
        c,
        /// The second shape.
        d
    }
);

impl ContinuousDist for Burr12 {
    fn args_ok(&self) -> bool {
        self.c > 0.0 && self.d > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        self.c * self.d * x.powf(self.c - 1.0) * (1.0 + x.powf(self.c)).powf(-self.d - 1.0)
    }
    fn cdf0(&self, x: f64) -> f64 {
        1.0 - (-self.d * x.powf(self.c).ln_1p()).exp()
    }
    fn sf0(&self, x: f64) -> f64 {
        (-self.d * x.powf(self.c).ln_1p()).exp()
    }
    fn ppf0(&self, q: f64) -> f64 {
        ((-(-q).ln_1p() / self.d).exp_m1()).powf(1.0 / self.c)
    }
    fn isf0(&self, q: f64) -> f64 {
        ((-q.ln() / self.d).exp_m1()).powf(1.0 / self.c)
    }
    numeric!();
}

dist!(
    /// `scipy.stats.invweibull` (Frechet).
    InvWeibull {
        /// The shape.
        c
    }
);

impl ContinuousDist for InvWeibull {
    fn args_ok(&self) -> bool {
        self.c > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        self.c * x.powf(-self.c - 1.0) * (-x.powf(-self.c)).exp()
    }
    fn cdf0(&self, x: f64) -> f64 {
        (-x.powf(-self.c)).exp()
    }
    fn ppf0(&self, q: f64) -> f64 {
        (-q.ln()).powf(-1.0 / self.c)
    }
    numeric!();
}

/// `scipy.stats.halfcauchy`.
#[derive(Clone, Copy, Debug)]
pub struct HalfCauchy;

impl ContinuousDist for HalfCauchy {
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        2.0 / (PI * (1.0 + x * x))
    }
    fn cdf0(&self, x: f64) -> f64 {
        2.0 / PI * x.atan()
    }
    fn sf0(&self, x: f64) -> f64 {
        2.0 / PI * (1.0 / x).atan()
    }
    fn ppf0(&self, q: f64) -> f64 {
        (PI * q / 2.0).tan()
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        (f64::INFINITY, f64::INFINITY, f64::NAN, f64::NAN)
    }
    fn entropy0(&self) -> f64 {
        (2.0 * PI).ln()
    }
}

/// `scipy.stats.halflogistic`.
#[derive(Clone, Copy, Debug)]
pub struct HalfLogistic;

impl ContinuousDist for HalfLogistic {
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        0.5 / (0.5 * x).cosh().powi(2)
    }
    fn cdf0(&self, x: f64) -> f64 {
        (0.5 * x).tanh()
    }
    fn ppf0(&self, q: f64) -> f64 {
        2.0 * q.atanh()
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        num_stats(self)
    }
    fn entropy0(&self) -> f64 {
        2.0 - std::f64::consts::LN_2
    }
}

/// `scipy.stats.hypsecant`.
#[derive(Clone, Copy, Debug)]
pub struct HypSecant;

impl ContinuousDist for HypSecant {
    fn pdf0(&self, x: f64) -> f64 {
        1.0 / (PI * x.cosh())
    }
    fn cdf0(&self, x: f64) -> f64 {
        2.0 / PI * x.exp().atan()
    }
    fn ppf0(&self, q: f64) -> f64 {
        (PI * q / 2.0).tan().ln()
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        (0.0, PI * PI / 4.0, 0.0, 2.0)
    }
    fn entropy0(&self) -> f64 {
        (2.0 * PI).ln()
    }
}

/// `scipy.stats.levy`.
#[derive(Clone, Copy, Debug)]
pub struct Levy;

impl ContinuousDist for Levy {
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        1.0 / (2.0 * PI * x * x * x).sqrt() * (-0.5 / x).exp()
    }
    fn cdf0(&self, x: f64) -> f64 {
        sp::erfc((0.5 / x).sqrt())
    }
    fn sf0(&self, x: f64) -> f64 {
        sp::erf((0.5 / x).sqrt())
    }
    fn ppf0(&self, q: f64) -> f64 {
        1.0 / sp::ndtri(1.0 - q / 2.0).powi(2)
    }
    fn isf0(&self, q: f64) -> f64 {
        1.0 / sp::ndtri(0.5 + q / 2.0).powi(2)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        (f64::INFINITY, f64::INFINITY, f64::NAN, f64::NAN)
    }
    fn entropy0(&self) -> f64 {
        (1.0 + 3.0 * 0.577_215_664_901_532_9 + (16.0 * PI).ln()) / 2.0
    }
}

dist!(
    /// `scipy.stats.invgauss` (mean `mu`).
    InvGauss {
        /// The shape.
        mu
    }
);

impl ContinuousDist for InvGauss {
    fn args_ok(&self) -> bool {
        self.mu > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        let m = self.mu;
        1.0 / (2.0 * PI * x * x * x).sqrt() * (-(x - m).powi(2) / (2.0 * x * m * m)).exp()
    }
    fn cdf0(&self, x: f64) -> f64 {
        let m = self.mu;
        sp::ndtr((x / m - 1.0) / x.sqrt())
            + (2.0 / m + sp::log_ndtr(-(x / m + 1.0) / x.sqrt())).exp()
    }
    fn ppf0(&self, q: f64) -> f64 {
        num_ppf(self, q)
    }
    numeric!();
}

/// `scipy.stats.wald`: the inverse Gaussian distribution with mean 1.
#[derive(Clone, Copy, Debug)]
pub struct Wald;

impl ContinuousDist for Wald {
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        InvGauss { mu: 1.0 }.pdf0(x)
    }
    fn cdf0(&self, x: f64) -> f64 {
        InvGauss { mu: 1.0 }.cdf0(x)
    }
    fn ppf0(&self, q: f64) -> f64 {
        num_ppf(self, q)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        (1.0, 1.0, 3.0, 15.0)
    }
    fn entropy0(&self) -> f64 {
        num_entropy(self)
    }
}

dist!(
    /// `scipy.stats.exponpow`.
    ExponPow {
        /// The shape.
        b
    }
);

impl ContinuousDist for ExponPow {
    fn args_ok(&self) -> bool {
        self.b > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        let xb = x.powf(self.b);
        (1.0 + xb - xb.exp()).exp() * self.b * x.powf(self.b - 1.0)
    }
    fn cdf0(&self, x: f64) -> f64 {
        -(-x.powf(self.b).exp_m1()).exp_m1()
    }
    fn sf0(&self, x: f64) -> f64 {
        (-x.powf(self.b).exp_m1()).exp()
    }
    fn ppf0(&self, q: f64) -> f64 {
        (-(-q).ln_1p()).ln_1p().powf(1.0 / self.b)
    }
    numeric!();
}

dist!(
    /// `scipy.stats.fatiguelife` (Birnbaum-Saunders).
    FatigueLife {
        /// The shape.
        c
    }
);

impl ContinuousDist for FatigueLife {
    fn args_ok(&self) -> bool {
        self.c > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        let c = self.c;
        (x + 1.0) / (2.0 * c * (2.0 * PI * x * x * x).sqrt())
            * (-(x - 1.0).powi(2) / (2.0 * x * c * c)).exp()
    }
    fn cdf0(&self, x: f64) -> f64 {
        sp::ndtr((x.sqrt() - 1.0 / x.sqrt()) / self.c)
    }
    fn ppf0(&self, q: f64) -> f64 {
        let z = sp::ndtri(q);
        0.25 * (self.c * z + (self.c * self.c * z * z + 4.0).sqrt()).powi(2)
    }
    numeric!();
}

dist!(
    /// `scipy.stats.foldnorm`.
    FoldNorm {
        /// The shape.
        c
    }
);

impl ContinuousDist for FoldNorm {
    fn args_ok(&self) -> bool {
        self.c >= 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        {
            let h = -(x * x + self.c * self.c) / 2.0;
            (0.5 * (2.0 / PI).sqrt()) * ((self.c * x + h).exp() + (-self.c * x + h).exp())
        }
    }
    fn cdf0(&self, x: f64) -> f64 {
        sp::ndtr(x - self.c) - sp::ndtr(-x - self.c)
    }
    fn sf0(&self, x: f64) -> f64 {
        sp::ndtr(-x + self.c) + sp::ndtr(-x - self.c)
    }
    fn ppf0(&self, q: f64) -> f64 {
        num_ppf(self, q)
    }
    numeric!();
}

dist!(
    /// `scipy.stats.dgamma` (the double gamma distribution).
    DGamma {
        /// The shape.
        a
    }
);

impl ContinuousDist for DGamma {
    fn args_ok(&self) -> bool {
        self.a > 0.0
    }
    fn pdf0(&self, x: f64) -> f64 {
        0.5 * x.abs().powf(self.a - 1.0) * (-x.abs()).exp() / sp::gamma(self.a)
    }
    fn cdf0(&self, x: f64) -> f64 {
        if x > 0.0 {
            0.5 + 0.5 * sp::gammainc(self.a, x)
        } else {
            0.5 * sp::gammaincc(self.a, -x)
        }
    }
    fn sf0(&self, x: f64) -> f64 {
        if x > 0.0 {
            0.5 * sp::gammaincc(self.a, x)
        } else {
            0.5 + 0.5 * sp::gammainc(self.a, -x)
        }
    }
    fn ppf0(&self, q: f64) -> f64 {
        if q > 0.5 {
            sp::gammaincinv(self.a, 2.0 * q - 1.0)
        } else {
            -sp::gammainccinv(self.a, 2.0 * q)
        }
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let a = self.a;
        (
            0.0,
            a * (a + 1.0),
            0.0,
            (a + 2.0) * (a + 3.0) / (a * (a + 1.0)) - 3.0,
        )
    }
    fn entropy0(&self) -> f64 {
        num_entropy(self)
    }
}

dist!(
    /// `scipy.stats.dweibull` (the double Weibull distribution).
    DWeibull {
        /// The shape.
        c
    }
);

impl ContinuousDist for DWeibull {
    fn args_ok(&self) -> bool {
        self.c > 0.0
    }
    fn pdf0(&self, x: f64) -> f64 {
        0.5 * self.c * x.abs().powf(self.c - 1.0) * (-x.abs().powf(self.c)).exp()
    }
    fn cdf0(&self, x: f64) -> f64 {
        let h = 0.5 * (-x.abs().powf(self.c)).exp();
        if x > 0.0 { 1.0 - h } else { h }
    }
    fn sf0(&self, x: f64) -> f64 {
        let h = 0.5 * (-x.abs().powf(self.c)).exp();
        if x > 0.0 { h } else { 1.0 - h }
    }
    fn ppf0(&self, q: f64) -> f64 {
        let t = (-(2.0 * q.min(1.0 - q)).ln()).powf(1.0 / self.c);
        if q > 0.5 { t } else { -t }
    }
    numeric!();
}

dist!(
    /// `scipy.stats.loglaplace`.
    LogLaplace {
        /// The shape.
        c
    }
);

impl ContinuousDist for LogLaplace {
    fn args_ok(&self) -> bool {
        self.c > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        let c = self.c;
        if x < 1.0 {
            0.5 * c * x.powf(c - 1.0)
        } else {
            0.5 * c * x.powf(-c - 1.0)
        }
    }
    fn cdf0(&self, x: f64) -> f64 {
        if x < 1.0 {
            0.5 * x.powf(self.c)
        } else {
            1.0 - 0.5 * x.powf(-self.c)
        }
    }
    fn ppf0(&self, q: f64) -> f64 {
        if q < 0.5 {
            (2.0 * q).powf(1.0 / self.c)
        } else {
            (2.0 * (1.0 - q)).powf(-1.0 / self.c)
        }
    }
    numeric!();
}

dist!(
    /// `scipy.stats.truncexpon`, on `[0, b]`.
    TruncExpon {
        /// The upper end.
        b
    }
);

impl ContinuousDist for TruncExpon {
    fn args_ok(&self) -> bool {
        self.b > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, self.b)
    }
    fn pdf0(&self, x: f64) -> f64 {
        (-x).exp() / -(-self.b).exp_m1()
    }
    fn cdf0(&self, x: f64) -> f64 {
        (-x).exp_m1() / (-self.b).exp_m1()
    }
    fn ppf0(&self, q: f64) -> f64 {
        -(q * (-self.b).exp_m1()).ln_1p()
    }
    numeric!();
}

dist!(
    /// `scipy.stats.gennorm` (the generalised normal distribution).
    GenNorm {
        /// The shape.
        beta
    }
);

impl ContinuousDist for GenNorm {
    fn args_ok(&self) -> bool {
        self.beta > 0.0
    }
    fn pdf0(&self, x: f64) -> f64 {
        self.beta / (2.0 * sp::gamma(1.0 / self.beta)) * (-x.abs().powf(self.beta)).exp()
    }
    fn cdf0(&self, x: f64) -> f64 {
        let c = 0.5 * sp::gammainc(1.0 / self.beta, x.abs().powf(self.beta));
        if x >= 0.0 { 0.5 + c } else { 0.5 - c }
    }
    fn sf0(&self, x: f64) -> f64 {
        let c = 0.5 * sp::gammainc(1.0 / self.beta, x.abs().powf(self.beta));
        if x >= 0.0 { 0.5 - c } else { 0.5 + c }
    }
    fn ppf0(&self, q: f64) -> f64 {
        let r = sp::gammainccinv(1.0 / self.beta, 2.0 * q.min(1.0 - q)).powf(1.0 / self.beta);
        if q > 0.5 { r } else { -r }
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let b = self.beta;
        let (g1, g3, g5) = (sp::gamma(1.0 / b), sp::gamma(3.0 / b), sp::gamma(5.0 / b));
        (0.0, g3 / g1, 0.0, g5 * g1 / (g3 * g3) - 3.0)
    }
    fn entropy0(&self) -> f64 {
        1.0 / self.beta - (self.beta / (2.0 * sp::gamma(1.0 / self.beta))).ln()
    }
}

dist!(
    /// `scipy.stats.genpareto`.
    GenPareto {
        /// The shape.
        c
    }
);

impl ContinuousDist for GenPareto {
    fn support(&self) -> (f64, f64) {
        if self.c < 0.0 {
            (0.0, -1.0 / self.c)
        } else {
            (0.0, f64::INFINITY)
        }
    }
    fn pdf0(&self, x: f64) -> f64 {
        if self.c == 0.0 {
            (-x).exp()
        } else {
            (1.0 + self.c * x).powf(-1.0 - 1.0 / self.c)
        }
    }
    fn cdf0(&self, x: f64) -> f64 {
        if self.c == 0.0 {
            -(-x).exp_m1()
        } else {
            -(-(self.c * x).ln_1p() / self.c).exp_m1()
        }
    }
    fn sf0(&self, x: f64) -> f64 {
        if self.c == 0.0 {
            (-x).exp()
        } else {
            (-(self.c * x).ln_1p() / self.c).exp()
        }
    }
    fn ppf0(&self, q: f64) -> f64 {
        if self.c == 0.0 {
            -(-q).ln_1p()
        } else {
            (-self.c * (-q).ln_1p()).exp_m1() / self.c
        }
    }
    fn isf0(&self, q: f64) -> f64 {
        if self.c == 0.0 {
            -q.ln()
        } else {
            (-self.c * q.ln()).exp_m1() / self.c
        }
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let c = self.c;
        // E[X^k] = k! / prod_{i<=k} (1 - i c) while k c < 1
        let raw = |k: u32| {
            if c * f64::from(k) < 1.0 {
                (1..=k)
                    .map(|i| f64::from(i) / (1.0 - f64::from(i) * c))
                    .product::<f64>()
            } else {
                f64::NAN
            }
        };
        stats_from_raw([raw(1), raw(2), raw(3), raw(4)])
    }
    fn entropy0(&self) -> f64 {
        num_entropy(self)
    }
}

dist!(
    /// `scipy.stats.powernorm`.
    PowerNorm {
        /// The shape.
        c
    }
);

impl ContinuousDist for PowerNorm {
    fn args_ok(&self) -> bool {
        self.c > 0.0
    }
    fn pdf0(&self, x: f64) -> f64 {
        self.c * (-0.5 * x * x).exp() / (2.0 * PI).sqrt() * sp::ndtr(-x).powf(self.c - 1.0)
    }
    fn cdf0(&self, x: f64) -> f64 {
        1.0 - sp::ndtr(-x).powf(self.c)
    }
    fn sf0(&self, x: f64) -> f64 {
        sp::ndtr(-x).powf(self.c)
    }
    fn ppf0(&self, q: f64) -> f64 {
        -sp::ndtri((1.0 - q).powf(1.0 / self.c))
    }
    fn isf0(&self, q: f64) -> f64 {
        -sp::ndtri(q.powf(1.0 / self.c))
    }
    numeric!();
}

/// `scipy.stats.moyal`.
#[derive(Clone, Copy, Debug)]
pub struct Moyal;

impl ContinuousDist for Moyal {
    fn pdf0(&self, x: f64) -> f64 {
        (-(x + (-x).exp()) / 2.0).exp() / (2.0 * PI).sqrt()
    }
    fn cdf0(&self, x: f64) -> f64 {
        sp::erfc((-x / 2.0).exp() / std::f64::consts::SQRT_2)
    }
    fn sf0(&self, x: f64) -> f64 {
        sp::erf((-x / 2.0).exp() / std::f64::consts::SQRT_2)
    }
    fn ppf0(&self, q: f64) -> f64 {
        -(2.0 * sp::erfcinv(q).powi(2)).ln()
    }
    fn isf0(&self, q: f64) -> f64 {
        -(2.0 * sp::erfcinv(1.0 - q).powi(2)).ln()
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        (
            0.577_215_664_901_532_9 + std::f64::consts::LN_2,
            PI * PI / 2.0,
            1.5351415907229,
            4.0,
        )
    }
    fn entropy0(&self) -> f64 {
        num_entropy(self)
    }
}

dist!(
    /// `scipy.stats.nakagami`.
    Nakagami {
        /// The shape.
        nu
    }
);

impl ContinuousDist for Nakagami {
    fn args_ok(&self) -> bool {
        self.nu > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        let nu = self.nu;
        2.0 * (nu * nu.ln() - sp::gammaln(nu) + (2.0 * nu - 1.0) * x.ln() - nu * x * x).exp()
    }
    fn cdf0(&self, x: f64) -> f64 {
        sp::gammainc(self.nu, self.nu * x * x)
    }
    fn sf0(&self, x: f64) -> f64 {
        sp::gammaincc(self.nu, self.nu * x * x)
    }
    fn ppf0(&self, q: f64) -> f64 {
        (sp::gammaincinv(self.nu, q) / self.nu).sqrt()
    }
    fn isf0(&self, q: f64) -> f64 {
        (sp::gammainccinv(self.nu, q) / self.nu).sqrt()
    }
    numeric!();
}

dist!(
    /// `scipy.stats.mielke`.
    Mielke {
        /// The first shape.
        k,
        /// The second shape.
        s
    }
);

impl ContinuousDist for Mielke {
    fn args_ok(&self) -> bool {
        self.k > 0.0 && self.s > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        self.k * x.powf(self.k - 1.0) / (1.0 + x.powf(self.s)).powf(1.0 + self.k / self.s)
    }
    fn cdf0(&self, x: f64) -> f64 {
        x.powf(self.k) / (1.0 + x.powf(self.s)).powf(self.k / self.s)
    }
    fn ppf0(&self, q: f64) -> f64 {
        let qsk = q.powf(self.s / self.k);
        (qsk / (1.0 - qsk)).powf(1.0 / self.s)
    }
    numeric!();
}

dist!(
    /// `scipy.stats.recipinvgauss`.
    RecipInvGauss {
        /// The shape.
        mu
    }
);

impl ContinuousDist for RecipInvGauss {
    fn args_ok(&self) -> bool {
        self.mu > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        1.0 / (2.0 * PI * x).sqrt()
            * (-(1.0 - self.mu * x).powi(2) / (2.0 * x * self.mu * self.mu)).exp()
    }
    fn cdf0(&self, x: f64) -> f64 {
        let m = self.mu;
        {
            let isqx = 1.0 / x.sqrt();
            1.0 - sp::ndtr(isqx * (1.0 / m - x)) - (2.0 / m).exp() * sp::ndtr(-isqx * (1.0 / m + x))
        }
    }
    fn ppf0(&self, q: f64) -> f64 {
        num_ppf(self, q)
    }
    numeric!();
}
