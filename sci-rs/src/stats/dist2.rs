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
    num_stats_on(d, a, b)
}

fn num_stats_on<D: ContinuousDist>(d: &D, a: f64, b: f64) -> (f64, f64, f64, f64) {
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
    num_entropy_on(d, a, b)
}

fn num_entropy_on<D: ContinuousDist>(d: &D, a: f64, b: f64) -> f64 {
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
        (1.0 + 3.0 * std::f64::consts::EULER_GAMMA + (16.0 * PI).ln()) / 2.0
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
            std::f64::consts::EULER_GAMMA + std::f64::consts::LN_2,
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

// ---------------------------------------------------------------------------------------------------------------------
// a third group

dist!(
    /// `scipy.stats.genextreme`.
    GenExtreme {
        /// The shape.
        c
    }
);

impl ContinuousDist for GenExtreme {
    fn support(&self) -> (f64, f64) {
        match self.c.partial_cmp(&0.0) {
            Some(std::cmp::Ordering::Greater) => (f64::NEG_INFINITY, 1.0 / self.c),
            Some(std::cmp::Ordering::Less) => (1.0 / self.c, f64::INFINITY),
            _ => (f64::NEG_INFINITY, f64::INFINITY),
        }
    }
    fn pdf0(&self, x: f64) -> f64 {
        let c = self.c;
        if c == 0.0 {
            return (-x - (-x).exp()).exp();
        }
        let t = 1.0 - c * x;
        (-t.powf(1.0 / c)).exp() * t.powf(1.0 / c - 1.0)
    }
    fn cdf0(&self, x: f64) -> f64 {
        let c = self.c;
        if c == 0.0 {
            (-(-x).exp()).exp()
        } else {
            (-(1.0 - c * x).powf(1.0 / c)).exp()
        }
    }
    fn ppf0(&self, q: f64) -> f64 {
        let c = self.c;
        if c == 0.0 {
            -(-q.ln()).ln()
        } else {
            (1.0 - (-q.ln()).powf(c)) / c
        }
    }
    fn isf0(&self, q: f64) -> f64 {
        let c = self.c;
        if c == 0.0 {
            -(-(-q).ln_1p()).ln()
        } else {
            (1.0 - (-(-q).ln_1p()).powf(c)) / c
        }
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let c = self.c;
        if c == 0.0 {
            return (
                std::f64::consts::EULER_GAMMA,
                PI * PI / 6.0,
                12.0 * 6f64.sqrt() * sp::zeta(3.0) / PI.powi(3),
                12.0 / 5.0,
            );
        }
        // with Y = (1 - c X)^(1/c) ~ Exp(1): E[Y^(k c)] = Gamma(1 + k c) exists while 1 + k c > 0
        let g = |k: f64| {
            if 1.0 + k * c > 0.0 {
                sp::gamma(1.0 + k * c)
            } else {
                f64::NAN
            }
        };
        let (g1, g2, g3, g4) = (g(1.0), g(2.0), g(3.0), g(4.0));
        let var0 = g2 - g1 * g1;
        (
            (1.0 - g1) / c,
            var0 / (c * c),
            c.signum() * (-g3 + 3.0 * g2 * g1 - 2.0 * g1.powi(3)) / var0.powf(1.5),
            (g4 - 4.0 * g3 * g1 + 6.0 * g2 * g1 * g1 - 3.0 * g1.powi(4)) / (var0 * var0) - 3.0,
        )
    }
    fn entropy0(&self) -> f64 {
        num_entropy(self)
    }
}

dist!(
    /// `scipy.stats.gengamma`.
    GenGamma {
        /// The first shape.
        a,
        /// The second shape.
        c
    }
);

impl ContinuousDist for GenGamma {
    fn args_ok(&self) -> bool {
        self.a > 0.0 && self.c != 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        (self.c.abs().ln() + (self.a * self.c - 1.0) * x.ln()
            - x.powf(self.c)
            - sp::gammaln(self.a))
        .exp()
    }
    fn cdf0(&self, x: f64) -> f64 {
        if self.c > 0.0 {
            sp::gammainc(self.a, x.powf(self.c))
        } else {
            sp::gammaincc(self.a, x.powf(self.c))
        }
    }
    fn sf0(&self, x: f64) -> f64 {
        if self.c > 0.0 {
            sp::gammaincc(self.a, x.powf(self.c))
        } else {
            sp::gammainc(self.a, x.powf(self.c))
        }
    }
    fn ppf0(&self, q: f64) -> f64 {
        if self.c > 0.0 {
            sp::gammaincinv(self.a, q).powf(1.0 / self.c)
        } else {
            sp::gammainccinv(self.a, q).powf(1.0 / self.c)
        }
    }
    fn isf0(&self, q: f64) -> f64 {
        if self.c > 0.0 {
            sp::gammainccinv(self.a, q).powf(1.0 / self.c)
        } else {
            sp::gammaincinv(self.a, q).powf(1.0 / self.c)
        }
    }
    numeric!();
}

dist!(
    /// `scipy.stats.exponweib`.
    ExponWeib {
        /// The exponent.
        a,
        /// The Weibull shape.
        c
    }
);

impl ContinuousDist for ExponWeib {
    fn args_ok(&self) -> bool {
        self.a > 0.0 && self.c > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        let xc = x.powf(self.c);
        let negexpm1 = -(-xc).exp_m1();
        self.a * self.c * negexpm1.powf(self.a - 1.0) * (-xc).exp() * x.powf(self.c - 1.0)
    }
    fn cdf0(&self, x: f64) -> f64 {
        (-(-x.powf(self.c)).exp_m1()).powf(self.a)
    }
    fn ppf0(&self, q: f64) -> f64 {
        (-(-q.powf(1.0 / self.a)).ln_1p()).powf(1.0 / self.c)
    }
    numeric!();
}

dist!(
    /// `scipy.stats.genlogistic`.
    GenLogistic {
        /// The shape.
        c
    }
);

impl ContinuousDist for GenLogistic {
    fn args_ok(&self) -> bool {
        self.c > 0.0
    }
    fn pdf0(&self, x: f64) -> f64 {
        (self.c.ln() - x - (self.c + 1.0) * (-x).exp().ln_1p()).exp()
    }
    fn cdf0(&self, x: f64) -> f64 {
        (1.0 + (-x).exp()).powf(-self.c)
    }
    fn ppf0(&self, q: f64) -> f64 {
        -(q.powf(-1.0 / self.c) - 1.0).ln()
    }
    numeric!();
}

dist!(
    /// `scipy.stats.genhalflogistic`, on `[0, 1/c]`.
    GenHalfLogistic {
        /// The shape.
        c
    }
);

impl ContinuousDist for GenHalfLogistic {
    fn args_ok(&self) -> bool {
        self.c > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, 1.0 / self.c)
    }
    fn pdf0(&self, x: f64) -> f64 {
        let limit = 1.0 / self.c;
        let t = 1.0 - self.c * x;
        let _ = limit;
        2.0 * t.powf(1.0 / self.c - 1.0) / (1.0 + t.powf(1.0 / self.c)).powi(2)
    }
    fn cdf0(&self, x: f64) -> f64 {
        let t = (1.0 - self.c * x).powf(1.0 / self.c);
        (1.0 - t) / (1.0 + t)
    }
    fn ppf0(&self, q: f64) -> f64 {
        (1.0 - ((1.0 - q) / (1.0 + q)).powf(self.c)) / self.c
    }
    numeric!();
}

dist!(
    /// `scipy.stats.halfgennorm`.
    HalfGenNorm {
        /// The shape.
        beta
    }
);

impl ContinuousDist for HalfGenNorm {
    fn args_ok(&self) -> bool {
        self.beta > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        self.beta / sp::gamma(1.0 / self.beta) * (-x.powf(self.beta)).exp()
    }
    fn cdf0(&self, x: f64) -> f64 {
        sp::gammainc(1.0 / self.beta, x.powf(self.beta))
    }
    fn sf0(&self, x: f64) -> f64 {
        sp::gammaincc(1.0 / self.beta, x.powf(self.beta))
    }
    fn ppf0(&self, q: f64) -> f64 {
        sp::gammaincinv(1.0 / self.beta, q).powf(1.0 / self.beta)
    }
    fn isf0(&self, q: f64) -> f64 {
        sp::gammainccinv(1.0 / self.beta, q).powf(1.0 / self.beta)
    }
    numeric!();
}

dist!(
    /// `scipy.stats.loggamma`.
    LogGamma {
        /// The shape.
        c
    }
);

impl ContinuousDist for LogGamma {
    fn args_ok(&self) -> bool {
        self.c > 0.0
    }
    fn pdf0(&self, x: f64) -> f64 {
        (self.c * x - x.exp() - sp::gammaln(self.c)).exp()
    }
    fn cdf0(&self, x: f64) -> f64 {
        sp::gammainc(self.c, x.exp())
    }
    fn sf0(&self, x: f64) -> f64 {
        sp::gammaincc(self.c, x.exp())
    }
    fn ppf0(&self, q: f64) -> f64 {
        sp::gammaincinv(self.c, q).ln()
    }
    fn isf0(&self, q: f64) -> f64 {
        sp::gammainccinv(self.c, q).ln()
    }
    numeric!();
}

dist!(
    /// `scipy.stats.johnsonsu`.
    JohnsonSu {
        /// The first shape.
        a,
        /// The second shape.
        b
    }
);

impl ContinuousDist for JohnsonSu {
    fn args_ok(&self) -> bool {
        self.b > 0.0
    }
    fn pdf0(&self, x: f64) -> f64 {
        let z = self.a + self.b * x.asinh();
        self.b / (x * x + 1.0).sqrt() * (-0.5 * z * z).exp() / (2.0 * PI).sqrt()
    }
    fn cdf0(&self, x: f64) -> f64 {
        sp::ndtr(self.a + self.b * x.asinh())
    }
    fn sf0(&self, x: f64) -> f64 {
        sp::ndtr(-(self.a + self.b * x.asinh()))
    }
    fn ppf0(&self, q: f64) -> f64 {
        ((sp::ndtri(q) - self.a) / self.b).sinh()
    }
    numeric!();
}

dist!(
    /// `scipy.stats.johnsonsb`, on `(0, 1)`.
    JohnsonSb {
        /// The first shape.
        a,
        /// The second shape.
        b
    }
);

impl ContinuousDist for JohnsonSb {
    fn args_ok(&self) -> bool {
        self.b > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, 1.0)
    }
    fn pdf0(&self, x: f64) -> f64 {
        let z = self.a + self.b * (x / (1.0 - x)).ln();
        self.b / (x * (1.0 - x)) * (-0.5 * z * z).exp() / (2.0 * PI).sqrt()
    }
    fn cdf0(&self, x: f64) -> f64 {
        sp::ndtr(self.a + self.b * (x / (1.0 - x)).ln())
    }
    fn sf0(&self, x: f64) -> f64 {
        sp::ndtr(-(self.a + self.b * (x / (1.0 - x)).ln()))
    }
    fn ppf0(&self, q: f64) -> f64 {
        let t = ((sp::ndtri(q) - self.a) / self.b).exp();
        t / (1.0 + t)
    }
    numeric!();
}

dist!(
    /// `scipy.stats.skewnorm`.
    SkewNorm {
        /// The skewness parameter.
        a
    }
);

impl ContinuousDist for SkewNorm {
    fn pdf0(&self, x: f64) -> f64 {
        2.0 * (-0.5 * x * x).exp() / (2.0 * PI).sqrt() * sp::ndtr(self.a * x)
    }
    fn cdf0(&self, x: f64) -> f64 {
        if x < -0.5 {
            quad_with(|t| self.pdf0(t), f64::NEG_INFINITY, x, 0.0, 1e-13, 200).value
        } else {
            sp::ndtr(x) - 2.0 * sp::owens_t(x, self.a)
        }
    }
    fn sf0(&self, x: f64) -> f64 {
        if x > 0.5 {
            quad_with(|t| self.pdf0(t), x, f64::INFINITY, 0.0, 1e-13, 200).value
        } else {
            sp::ndtr(-x) + 2.0 * sp::owens_t(x, self.a)
        }
    }
    fn ppf0(&self, q: f64) -> f64 {
        num_ppf(self, q)
    }
    numeric!();
}

dist!(
    /// `scipy.stats.truncnorm`, standardised to the interval `[a, b]`.
    TruncNorm {
        /// The lower end.
        a,
        /// The upper end.
        b
    }
);

impl ContinuousDist for TruncNorm {
    fn args_ok(&self) -> bool {
        self.a < self.b
    }
    fn support(&self) -> (f64, f64) {
        (self.a, self.b)
    }
    fn pdf0(&self, x: f64) -> f64 {
        (-0.5 * x * x).exp() / (2.0 * PI).sqrt() / (sp::ndtr(self.b) - sp::ndtr(self.a))
    }
    fn cdf0(&self, x: f64) -> f64 {
        (sp::ndtr(x) - sp::ndtr(self.a)) / (sp::ndtr(self.b) - sp::ndtr(self.a))
    }
    fn ppf0(&self, q: f64) -> f64 {
        sp::ndtri(sp::ndtr(self.a) + q * (sp::ndtr(self.b) - sp::ndtr(self.a)))
    }
    numeric!();
}

dist!(
    /// `scipy.stats.vonmises`, on `[-pi, pi]`.
    VonMises {
        /// The concentration.
        kappa
    }
);

impl ContinuousDist for VonMises {
    fn args_ok(&self) -> bool {
        self.kappa > 0.0
    }
    fn pdf0(&self, x: f64) -> f64 {
        (self.kappa * (x.cos() - 1.0)).exp() / (2.0 * PI * sp::i0e(self.kappa))
    }
    fn cdf0(&self, x: f64) -> f64 {
        // the cdf continued so that cdf(x + 2 pi) = cdf(x) + 1, as in SciPy
        let k = (x / (2.0 * PI)).round();
        let y = x - 2.0 * PI * k;
        quad_with(|t| self.pdf0(t), -PI, y, 1e-14, 1e-14, 200).value + k
    }
    fn clamp_cdf(&self) -> bool {
        false
    }
    fn ppf0(&self, q: f64) -> f64 {
        num_ppf(self, q)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        num_stats_on(self, -PI, PI)
    }
    fn entropy0(&self) -> f64 {
        num_entropy_on(self, -PI, PI)
    }
}

dist!(
    /// `scipy.stats.wrapcauchy`, on `[0, 2 pi]`.
    WrapCauchy {
        /// The shape.
        c
    }
);

impl ContinuousDist for WrapCauchy {
    fn args_ok(&self) -> bool {
        self.c > 0.0 && self.c < 1.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, 2.0 * PI)
    }
    fn pdf0(&self, x: f64) -> f64 {
        let c = self.c;
        (1.0 - c * c) / (2.0 * PI * (1.0 + c * c - 2.0 * c * x.cos()))
    }
    fn cdf0(&self, x: f64) -> f64 {
        let k = (1.0 + self.c) / (1.0 - self.c);
        if x < PI {
            (k * (x / 2.0).tan()).atan() / PI
        } else {
            1.0 - (k * ((2.0 * PI - x) / 2.0).tan()).atan() / PI
        }
    }
    fn ppf0(&self, q: f64) -> f64 {
        let k = (1.0 + self.c) / (1.0 - self.c);
        if q < 0.5 {
            2.0 * ((PI * q).tan() / k).atan()
        } else {
            2.0 * PI - 2.0 * ((PI * (1.0 - q)).tan() / k).atan()
        }
    }
    numeric!();
}

dist!(
    /// `scipy.stats.rdist`, on `[-1, 1]`.
    RDist {
        /// The shape.
        c
    }
);

impl ContinuousDist for RDist {
    fn args_ok(&self) -> bool {
        self.c > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (-1.0, 1.0)
    }
    fn pdf0(&self, x: f64) -> f64 {
        (1.0 - x * x).powf(self.c / 2.0 - 1.0) / (sp::betaln(0.5, self.c / 2.0)).exp()
    }
    fn cdf0(&self, x: f64) -> f64 {
        sp::betainc(self.c / 2.0, self.c / 2.0, (1.0 + x) / 2.0)
    }
    fn ppf0(&self, q: f64) -> f64 {
        2.0 * sp::betaincinv(self.c / 2.0, self.c / 2.0, q) - 1.0
    }
    numeric!();
}

dist!(
    /// `scipy.stats.loguniform` (`reciprocal`), on `[a, b]`.
    LogUniform {
        /// The lower end.
        a,
        /// The upper end.
        b
    }
);

impl ContinuousDist for LogUniform {
    fn args_ok(&self) -> bool {
        self.a > 0.0 && self.b > self.a
    }
    fn support(&self) -> (f64, f64) {
        (self.a, self.b)
    }
    fn pdf0(&self, x: f64) -> f64 {
        1.0 / (x * (self.b / self.a).ln())
    }
    fn cdf0(&self, x: f64) -> f64 {
        (x / self.a).ln() / (self.b / self.a).ln()
    }
    fn ppf0(&self, q: f64) -> f64 {
        self.a * (q * (self.b / self.a).ln()).exp()
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        num_stats(self)
    }
    fn entropy0(&self) -> f64 {
        0.5 * (self.a * self.b).ln() + (self.b / self.a).ln().ln()
    }
}

dist!(
    /// `scipy.stats.powerlognorm`.
    PowerLogNorm {
        /// The power.
        c,
        /// The log-normal shape.
        s
    }
);

impl ContinuousDist for PowerLogNorm {
    fn args_ok(&self) -> bool {
        self.c > 0.0 && self.s > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        let z = x.ln() / self.s;
        self.c / (x * self.s) * (-0.5 * z * z).exp() / (2.0 * PI).sqrt()
            * sp::ndtr(-z).powf(self.c - 1.0)
    }
    fn cdf0(&self, x: f64) -> f64 {
        -(self.c * sp::log_ndtr(-x.ln() / self.s)).exp_m1()
    }
    fn sf0(&self, x: f64) -> f64 {
        sp::ndtr(-x.ln() / self.s).powf(self.c)
    }
    fn ppf0(&self, q: f64) -> f64 {
        (-self.s * sp::ndtri((1.0 - q).powf(1.0 / self.c))).exp()
    }
    fn isf0(&self, q: f64) -> f64 {
        (-self.s * sp::ndtri(q.powf(1.0 / self.c))).exp()
    }
    numeric!();
}

dist!(
    /// `scipy.stats.exponnorm` (exponentially modified normal).
    ExponNorm {
        /// The shape `K`.
        k
    }
);

impl ContinuousDist for ExponNorm {
    fn args_ok(&self) -> bool {
        self.k > 0.0
    }
    fn pdf0(&self, x: f64) -> f64 {
        let k = self.k;
        0.5 / k
            * (0.5 / (k * k) - x / k).exp()
            * sp::erfc(-(x - 1.0 / k) / std::f64::consts::SQRT_2)
    }
    fn cdf0(&self, x: f64) -> f64 {
        let k = self.k;
        sp::ndtr(x) - (0.5 / (k * k) - x / k).exp() * sp::ndtr(x - 1.0 / k)
    }
    fn ppf0(&self, q: f64) -> f64 {
        num_ppf(self, q)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let k2 = self.k * self.k;
        let var = 1.0 + k2;
        (
            self.k,
            var,
            2.0 * self.k.powi(3) / var.powf(1.5),
            6.0 * k2 * k2 / (var * var),
        )
    }
    fn entropy0(&self) -> f64 {
        num_entropy(self)
    }
}

dist!(
    /// `scipy.stats.bradford`, on `[0, 1]`.
    Bradford {
        /// The shape.
        c
    }
);

impl ContinuousDist for Bradford {
    fn args_ok(&self) -> bool {
        self.c > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, 1.0)
    }
    fn pdf0(&self, x: f64) -> f64 {
        self.c / (self.c.ln_1p() * (1.0 + self.c * x))
    }
    fn cdf0(&self, x: f64) -> f64 {
        (self.c * x).ln_1p() / self.c.ln_1p()
    }
    fn ppf0(&self, q: f64) -> f64 {
        (q * self.c.ln_1p()).exp_m1() / self.c
    }
    numeric!();
}

/// `scipy.stats.gibrat`.
#[derive(Clone, Copy, Debug)]
pub struct Gibrat;

impl ContinuousDist for Gibrat {
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        (-0.5 * x.ln().powi(2)).exp() / (x * (2.0 * PI).sqrt())
    }
    fn cdf0(&self, x: f64) -> f64 {
        sp::ndtr(x.ln())
    }
    fn sf0(&self, x: f64) -> f64 {
        sp::ndtr(-x.ln())
    }
    fn ppf0(&self, q: f64) -> f64 {
        sp::ndtri(q).exp()
    }
    fn isf0(&self, q: f64) -> f64 {
        (-sp::ndtri(q)).exp()
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let e = std::f64::consts::E;
        (
            (0.5_f64).exp(),
            e * (e - 1.0),
            (e + 2.0) * (e - 1.0).sqrt(),
            e.powi(4) + 2.0 * e.powi(3) + 3.0 * e * e - 6.0,
        )
    }
    fn entropy0(&self) -> f64 {
        0.5 * (2.0 * PI).ln() + 0.5
    }
}

dist!(
    /// `scipy.stats.laplace_asymmetric`.
    LaplaceAsymmetric {
        /// The asymmetry.
        kappa
    }
);

impl ContinuousDist for LaplaceAsymmetric {
    fn args_ok(&self) -> bool {
        self.kappa > 0.0
    }
    fn pdf0(&self, x: f64) -> f64 {
        let k = self.kappa;
        (if x >= 0.0 {
            (-x * k).exp()
        } else {
            (x / k).exp()
        }) / (k + 1.0 / k)
    }
    fn cdf0(&self, x: f64) -> f64 {
        let k = self.kappa;
        if x >= 0.0 {
            1.0 - (-x * k).exp() / (k * k + 1.0)
        } else {
            k * k * (x / k).exp() / (k * k + 1.0)
        }
    }
    fn sf0(&self, x: f64) -> f64 {
        let k = self.kappa;
        if x >= 0.0 {
            (-x * k).exp() / (k * k + 1.0)
        } else {
            1.0 - k * k * (x / k).exp() / (k * k + 1.0)
        }
    }
    fn ppf0(&self, q: f64) -> f64 {
        let k = self.kappa;
        let c = k * k / (k * k + 1.0);
        if q < c {
            k * (q / c).ln()
        } else {
            -((1.0 - q) * (k * k + 1.0)).ln() / k
        }
    }
    numeric!();
}

dist!(
    /// `scipy.stats.trapezoid`, on `[0, 1]`.
    Trapezoid {
        /// The end of the rising edge.
        c,
        /// The start of the falling edge.
        d
    }
);

impl ContinuousDist for Trapezoid {
    fn args_ok(&self) -> bool {
        self.c >= 0.0 && self.c <= 1.0 && self.d >= 0.0 && self.d <= 1.0 && self.d >= self.c
    }
    fn support(&self) -> (f64, f64) {
        (0.0, 1.0)
    }
    fn pdf0(&self, x: f64) -> f64 {
        let (c, d) = (self.c, self.d);
        let u = 2.0 / (d - c + 1.0);
        if x < c {
            u * x / c
        } else if x <= d {
            u
        } else {
            u * (1.0 - x) / (1.0 - d)
        }
    }
    fn cdf0(&self, x: f64) -> f64 {
        let (c, d) = (self.c, self.d);
        let u = 2.0 / (d - c + 1.0);
        if x < c {
            0.5 * u * x * x / c
        } else if x <= d {
            u * (0.5 * c + (x - c))
        } else {
            1.0 - 0.5 * u * (1.0 - x) * (1.0 - x) / (1.0 - d)
        }
    }
    fn ppf0(&self, q: f64) -> f64 {
        let (c, d) = (self.c, self.d);
        let u = 2.0 / (d - c + 1.0);
        let (qc, qd) = (0.5 * u * c, 1.0 - 0.5 * u * (1.0 - d));
        if q < qc {
            (2.0 * q * c / u).sqrt()
        } else if q <= qd {
            q / u + 0.5 * c
        } else {
            1.0 - (2.0 * (1.0 - q) * (1.0 - d) / u).sqrt()
        }
    }
    numeric!();
}

// ---------------------------------------------------------------------------------------------------------------------
// a fourth group, with the non-central distributions

dist!(
    /// `scipy.stats.alpha`.
    Alpha {
        /// The shape.
        a
    }
);

impl ContinuousDist for Alpha {
    fn args_ok(&self) -> bool {
        self.a > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        (-2.0 * x.ln()
            - 0.5 * (self.a - 1.0 / x).powi(2)
            - sp::ndtr(self.a).ln()
            - 0.5 * (2.0 * PI).ln())
        .exp()
    }
    fn cdf0(&self, x: f64) -> f64 {
        sp::ndtr(self.a - 1.0 / x) / sp::ndtr(self.a)
    }
    fn ppf0(&self, q: f64) -> f64 {
        1.0 / (self.a - sp::ndtri(q * sp::ndtr(self.a)))
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        (f64::INFINITY, f64::INFINITY, f64::NAN, f64::NAN)
    }
    fn entropy0(&self) -> f64 {
        num_entropy(self)
    }
}

dist!(
    /// `scipy.stats.betaprime`.
    BetaPrime {
        /// The first shape.
        a,
        /// The second shape.
        b
    }
);

impl ContinuousDist for BetaPrime {
    fn args_ok(&self) -> bool {
        self.a > 0.0 && self.b > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        ((self.a - 1.0) * x.ln() - (self.a + self.b) * x.ln_1p() - sp::betaln(self.a, self.b)).exp()
    }
    fn cdf0(&self, x: f64) -> f64 {
        sp::betainc(self.a, self.b, x / (1.0 + x))
    }
    fn ppf0(&self, q: f64) -> f64 {
        let t = sp::betaincinv(self.a, self.b, q);
        t / (1.0 - t)
    }
    numeric!();
}

/// `scipy.stats.levy_l`: the Levy distribution reflected to the negative axis.
#[derive(Clone, Copy, Debug)]
pub struct LevyL;

impl ContinuousDist for LevyL {
    fn support(&self) -> (f64, f64) {
        (f64::NEG_INFINITY, 0.0)
    }
    fn pdf0(&self, x: f64) -> f64 {
        Levy.pdf0(-x)
    }
    fn cdf0(&self, x: f64) -> f64 {
        Levy.sf0(-x)
    }
    fn sf0(&self, x: f64) -> f64 {
        Levy.cdf0(-x)
    }
    fn ppf0(&self, q: f64) -> f64 {
        -Levy.isf0(q)
    }
    fn isf0(&self, q: f64) -> f64 {
        -Levy.ppf0(q)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        (f64::INFINITY, f64::INFINITY, f64::NAN, f64::NAN)
    }
    fn entropy0(&self) -> f64 {
        Levy.entropy0()
    }
}

dist!(
    /// `scipy.stats.foldcauchy`.
    FoldCauchy {
        /// The shape.
        c
    }
);

impl ContinuousDist for FoldCauchy {
    fn args_ok(&self) -> bool {
        self.c >= 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        1.0 / (PI * (1.0 + (x - self.c).powi(2))) + 1.0 / (PI * (1.0 + (x + self.c).powi(2)))
    }
    fn cdf0(&self, x: f64) -> f64 {
        ((x - self.c).atan() + (x + self.c).atan()) / PI
    }
    fn sf0(&self, x: f64) -> f64 {
        (1.0 / (x - self.c)).atan() / PI * 0.0
            + ((-(x - self.c)).atan() + (-(x + self.c)).atan()) / PI
            + 1.0
    }
    fn ppf0(&self, q: f64) -> f64 {
        num_ppf(self, q)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        (f64::INFINITY, f64::INFINITY, f64::NAN, f64::NAN)
    }
    fn entropy0(&self) -> f64 {
        num_entropy(self)
    }
}

dist!(
    /// `scipy.stats.skewcauchy`.
    SkewCauchy {
        /// The skewness, in `(-1, 1)`.
        a
    }
);

impl ContinuousDist for SkewCauchy {
    fn args_ok(&self) -> bool {
        self.a.abs() < 1.0
    }
    fn pdf0(&self, x: f64) -> f64 {
        let s = if x < 0.0 { -1.0 } else { 1.0 };
        1.0 / (PI * (1.0 + (x / (1.0 + self.a * s)).powi(2)))
    }
    fn cdf0(&self, x: f64) -> f64 {
        let a = self.a;
        if x <= 0.0 {
            (1.0 - a) / 2.0 + (1.0 - a) / PI * (x / (1.0 - a)).atan()
        } else {
            (1.0 - a) / 2.0 + (1.0 + a) / PI * (x / (1.0 + a)).atan()
        }
    }
    fn ppf0(&self, q: f64) -> f64 {
        let a = self.a;
        if q < (1.0 - a) / 2.0 {
            (1.0 - a) * ((PI / (1.0 - a)) * (q - (1.0 - a) / 2.0)).tan()
        } else {
            (1.0 + a) * ((PI / (1.0 + a)) * (q - (1.0 - a) / 2.0)).tan()
        }
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        (f64::NAN, f64::NAN, f64::NAN, f64::NAN)
    }
    fn entropy0(&self) -> f64 {
        num_entropy(self)
    }
}

dist!(
    /// `scipy.stats.kappa3`.
    Kappa3 {
        /// The shape.
        a
    }
);

impl ContinuousDist for Kappa3 {
    fn args_ok(&self) -> bool {
        self.a > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        self.a * (self.a + x.powf(self.a)).powf(-(self.a + 1.0) / self.a)
    }
    fn cdf0(&self, x: f64) -> f64 {
        x / (self.a + x.powf(self.a)).powf(1.0 / self.a)
    }
    fn ppf0(&self, q: f64) -> f64 {
        (self.a * q.powf(self.a) / (1.0 - q.powf(self.a))).powf(1.0 / self.a)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        // the n-th moment exists while n < a
        let raw = |n: f64| {
            if self.a > n {
                quad_with(
                    |x| x.powf(n) * self.pdf0(x),
                    0.0,
                    f64::INFINITY,
                    1e-12,
                    1e-12,
                    400,
                )
                .value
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
    /// `scipy.stats.truncpareto`, on `[1, c]`.
    TruncPareto {
        /// The Pareto shape.
        b,
        /// The upper end.
        c
    }
);

impl ContinuousDist for TruncPareto {
    fn args_ok(&self) -> bool {
        self.b > 0.0 && self.c > 1.0
    }
    fn support(&self) -> (f64, f64) {
        (1.0, self.c)
    }
    fn pdf0(&self, x: f64) -> f64 {
        self.b * x.powf(-self.b - 1.0) / (1.0 - self.c.powf(-self.b))
    }
    fn cdf0(&self, x: f64) -> f64 {
        (1.0 - x.powf(-self.b)) / (1.0 - self.c.powf(-self.b))
    }
    fn ppf0(&self, q: f64) -> f64 {
        (1.0 - q * (1.0 - self.c.powf(-self.b))).powf(-1.0 / self.b)
    }
    numeric!();
}

dist!(
    /// `scipy.stats.truncweibull_min`, on `[a, b]`.
    TruncWeibullMin {
        /// The Weibull shape.
        c,
        /// The lower end.
        a,
        /// The upper end.
        b
    }
);

impl ContinuousDist for TruncWeibullMin {
    fn args_ok(&self) -> bool {
        self.c > 0.0 && self.a >= 0.0 && self.b > self.a
    }
    fn support(&self) -> (f64, f64) {
        (self.a, self.b)
    }
    fn pdf0(&self, x: f64) -> f64 {
        let (ea, eb) = ((-self.a.powf(self.c)).exp(), (-self.b.powf(self.c)).exp());
        self.c * x.powf(self.c - 1.0) * (-x.powf(self.c)).exp() / (ea - eb)
    }
    fn cdf0(&self, x: f64) -> f64 {
        let (ea, eb) = ((-self.a.powf(self.c)).exp(), (-self.b.powf(self.c)).exp());
        (ea - (-x.powf(self.c)).exp()) / (ea - eb)
    }
    fn ppf0(&self, q: f64) -> f64 {
        let (ea, eb) = ((-self.a.powf(self.c)).exp(), (-self.b.powf(self.c)).exp());
        (-(ea - q * (ea - eb)).ln()).powf(1.0 / self.c)
    }
    numeric!();
}

dist!(
    /// `scipy.stats.genexpon`.
    GenExpon {
        /// The first shape.
        a,
        /// The second shape.
        b,
        /// The third shape.
        c
    }
);

impl ContinuousDist for GenExpon {
    fn args_ok(&self) -> bool {
        self.a > 0.0 && self.b > 0.0 && self.c > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        let (a, b, c) = (self.a, self.b, self.c);
        (a + b * (-(-c * x).exp_m1())) * (-(a + b) * x + b * (-(-c * x).exp_m1()) / c).exp()
    }
    fn cdf0(&self, x: f64) -> f64 {
        -(-(self.a + self.b) * x + self.b * (-(-self.c * x).exp_m1()) / self.c).exp_m1()
    }
    fn sf0(&self, x: f64) -> f64 {
        (-(self.a + self.b) * x + self.b * (-(-self.c * x).exp_m1()) / self.c).exp()
    }
    fn ppf0(&self, q: f64) -> f64 {
        num_ppf(self, q)
    }
    numeric!();
}

/// The Poisson-weighted sum `sum_j pois(j; mu) f(j)`, summed outward from the mode until the terms are negligible.
fn poisson_mixture(mu: f64, f: impl Fn(f64) -> f64) -> f64 {
    if mu == 0.0 {
        return f(0.0);
    }
    let weight = |j: f64| (j * mu.ln() - mu - sp::gammaln(j + 1.0)).exp();
    let mode = mu.floor();
    let mut total = weight(mode) * f(mode);
    let mut j = mode + 1.0;
    loop {
        let t = weight(j) * f(j);
        total += t;
        if t.abs() < 1e-18 * total.abs() && weight(j) < 1e-18 || j > mode + 5000.0 {
            break;
        }
        j += 1.0;
    }
    let mut j = mode - 1.0;
    while j >= 0.0 {
        let t = weight(j) * f(j);
        total += t;
        if t.abs() < 1e-18 * total.abs() && weight(j) < 1e-18 {
            break;
        }
        j -= 1.0;
    }
    total
}

dist!(
    /// `scipy.stats.ncx2` (non-central chi-square).
    NcX2 {
        /// The degrees of freedom.
        df,
        /// The non-centrality.
        nc
    }
);

impl ContinuousDist for NcX2 {
    fn args_ok(&self) -> bool {
        self.df > 0.0 && self.nc >= 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        poisson_mixture(self.nc / 2.0, |j| {
            let k = self.df + 2.0 * j;
            ((k / 2.0 - 1.0) * x.ln()
                - x / 2.0
                - (k / 2.0) * std::f64::consts::LN_2
                - sp::gammaln(k / 2.0))
            .exp()
        })
    }
    fn cdf0(&self, x: f64) -> f64 {
        poisson_mixture(self.nc / 2.0, |j| sp::gammainc(self.df / 2.0 + j, x / 2.0))
    }
    fn sf0(&self, x: f64) -> f64 {
        poisson_mixture(self.nc / 2.0, |j| sp::gammaincc(self.df / 2.0 + j, x / 2.0))
    }
    fn ppf0(&self, q: f64) -> f64 {
        num_ppf(self, q)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let (k, l) = (self.df, self.nc);
        (
            k + l,
            2.0 * (k + 2.0 * l),
            2.0_f64.powf(1.5) * (k + 3.0 * l) / (k + 2.0 * l).powf(1.5),
            12.0 * (k + 4.0 * l) / (k + 2.0 * l).powi(2),
        )
    }
    fn entropy0(&self) -> f64 {
        num_entropy(self)
    }
}

dist!(
    /// `scipy.stats.rice`.
    Rice {
        /// The shape.
        b
    }
);

impl ContinuousDist for Rice {
    fn args_ok(&self) -> bool {
        self.b >= 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        x * (-(x - self.b).powi(2) / 2.0).exp() * sp::i0e(x * self.b)
    }
    fn cdf0(&self, x: f64) -> f64 {
        NcX2 {
            df: 2.0,
            nc: self.b * self.b,
        }
        .cdf0(x * x)
    }
    fn sf0(&self, x: f64) -> f64 {
        NcX2 {
            df: 2.0,
            nc: self.b * self.b,
        }
        .sf0(x * x)
    }
    fn ppf0(&self, q: f64) -> f64 {
        num_ppf(self, q)
    }
    numeric!();
}

dist!(
    /// `scipy.stats.ncf` (non-central F).
    NcF {
        /// The numerator degrees of freedom.
        dfn,
        /// The denominator degrees of freedom.
        dfd,
        /// The non-centrality.
        nc
    }
);

impl ContinuousDist for NcF {
    fn args_ok(&self) -> bool {
        self.dfn > 0.0 && self.dfd > 0.0 && self.nc >= 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        let (m, n) = (self.dfn, self.dfd);
        let u = m * x / (m * x + n);
        let du = m * n / (m * x + n).powi(2);
        poisson_mixture(self.nc / 2.0, |j| {
            let a = m / 2.0 + j;
            ((a - 1.0) * u.ln() + (n / 2.0 - 1.0) * (-u).ln_1p() - sp::betaln(a, n / 2.0)).exp()
        }) * du
    }
    fn cdf0(&self, x: f64) -> f64 {
        let u = self.dfn * x / (self.dfn * x + self.dfd);
        poisson_mixture(self.nc / 2.0, |j| {
            sp::betainc(self.dfn / 2.0 + j, self.dfd / 2.0, u)
        })
    }
    fn ppf0(&self, q: f64) -> f64 {
        num_ppf(self, q)
    }
    numeric!();
}

dist!(
    /// `scipy.stats.tukeylambda`.
    TukeyLambda {
        /// The shape.
        lam
    }
);

impl TukeyLambda {
    fn quantile(&self, q: f64) -> f64 {
        if self.lam == 0.0 {
            (q / (1.0 - q)).ln()
        } else {
            (q.powf(self.lam) - (1.0 - q).powf(self.lam)) / self.lam
        }
    }
}

impl ContinuousDist for TukeyLambda {
    fn support(&self) -> (f64, f64) {
        if self.lam > 0.0 {
            (-1.0 / self.lam, 1.0 / self.lam)
        } else {
            (f64::NEG_INFINITY, f64::INFINITY)
        }
    }
    fn pdf0(&self, x: f64) -> f64 {
        let q = self.cdf0(x);
        1.0 / (q.powf(self.lam - 1.0) + (1.0 - q).powf(self.lam - 1.0))
    }
    fn cdf0(&self, x: f64) -> f64 {
        brentq(
            |q| self.quantile(q) - x,
            1e-300,
            1.0 - 1e-16,
            1e-15,
            4.0 * f64::EPSILON,
            300,
        )
        .map_or(f64::NAN, |r| r.root)
    }
    fn ppf0(&self, q: f64) -> f64 {
        self.quantile(q)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let raw =
            |n: i32| quad_with(|q| self.quantile(q).powi(n), 0.0, 1.0, 1e-13, 1e-13, 400).value;
        stats_from_raw([raw(1), raw(2), raw(3), raw(4)])
    }
    fn entropy0(&self) -> f64 {
        quad_with(
            |q| (q.powf(self.lam - 1.0) + (1.0 - q).powf(self.lam - 1.0)).ln(),
            0.0,
            1.0,
            1e-13,
            1e-13,
            400,
        )
        .value
    }
}

dist!(
    /// `scipy.stats.argus`, on `(0, 1)`.
    Argus {
        /// The shape.
        chi
    }
);

impl Argus {
    fn psi(chi: f64) -> f64 {
        sp::ndtr(chi) - chi * (-0.5 * chi * chi).exp() / (2.0 * PI).sqrt() - 0.5
    }
}

impl ContinuousDist for Argus {
    fn args_ok(&self) -> bool {
        self.chi > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, 1.0)
    }
    fn pdf0(&self, x: f64) -> f64 {
        let c = self.chi;
        c.powi(3) / ((2.0 * PI).sqrt() * Self::psi(c))
            * x
            * (1.0 - x * x).sqrt()
            * (-0.5 * c * c * (1.0 - x * x)).exp()
    }
    fn cdf0(&self, x: f64) -> f64 {
        1.0 - Self::psi(self.chi * (1.0 - x * x).sqrt()) / Self::psi(self.chi)
    }
    fn sf0(&self, x: f64) -> f64 {
        Self::psi(self.chi * (1.0 - x * x).sqrt()) / Self::psi(self.chi)
    }
    fn ppf0(&self, q: f64) -> f64 {
        num_ppf(self, q)
    }
    numeric!();
}

// ---------------------------------------------------------------------------------------------------------------------
// a fifth group

dist!(
    /// `scipy.stats.pearson3`: the standardised Pearson type III (a shifted, scaled gamma).
    Pearson3 {
        /// The skewness.
        skew
    }
);

impl Pearson3 {
    /// `(alpha, beta)` of the underlying gamma: `x = (g - alpha) / beta` with `g ~ Gamma(alpha)`.
    fn shape(&self) -> (f64, f64) {
        (4.0 / (self.skew * self.skew), 2.0 / self.skew)
    }
    fn flat(&self) -> bool {
        self.skew.abs() < 1e-6
    }
}

impl ContinuousDist for Pearson3 {
    fn support(&self) -> (f64, f64) {
        if self.flat() {
            return (f64::NEG_INFINITY, f64::INFINITY);
        }
        let (a, b) = self.shape();
        if b > 0.0 {
            (-a / b, f64::INFINITY)
        } else {
            (f64::NEG_INFINITY, -a / b)
        }
    }
    fn pdf0(&self, x: f64) -> f64 {
        if self.flat() {
            return (-0.5 * x * x).exp() / (2.0 * PI).sqrt();
        }
        let (a, b) = self.shape();
        let v = x * b + a;
        b.abs() * ((a - 1.0) * v.ln() - v - sp::gammaln(a)).exp()
    }
    fn cdf0(&self, x: f64) -> f64 {
        if self.flat() {
            return sp::ndtr(x);
        }
        let (a, b) = self.shape();
        let v = x * b + a;
        if b > 0.0 {
            sp::gammainc(a, v)
        } else {
            sp::gammaincc(a, v)
        }
    }
    fn sf0(&self, x: f64) -> f64 {
        if self.flat() {
            return sp::ndtr(-x);
        }
        let (a, b) = self.shape();
        let v = x * b + a;
        if b > 0.0 {
            sp::gammaincc(a, v)
        } else {
            sp::gammainc(a, v)
        }
    }
    fn ppf0(&self, q: f64) -> f64 {
        if self.flat() {
            return sp::ndtri(q);
        }
        let (a, b) = self.shape();
        let g = if b > 0.0 {
            sp::gammaincinv(a, q)
        } else {
            sp::gammainccinv(a, q)
        };
        (g - a) / b
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        (0.0, 1.0, self.skew, 1.5 * self.skew * self.skew)
    }
    fn entropy0(&self) -> f64 {
        num_entropy(self)
    }
}

dist!(
    /// `scipy.stats.norminvgauss`.
    NormInvGauss {
        /// The tail heaviness.
        a,
        /// The asymmetry, `|b| < a`.
        b
    }
);

impl ContinuousDist for NormInvGauss {
    fn args_ok(&self) -> bool {
        self.a > 0.0 && self.b.abs() < self.a
    }
    fn pdf0(&self, x: f64) -> f64 {
        let s = (1.0 + x * x).sqrt();
        let g = (self.a * self.a - self.b * self.b).sqrt();
        self.a * sp::kve(1.0, self.a * s) / (PI * s) * (g + self.b * x - self.a * s).exp()
    }
    fn cdf0(&self, x: f64) -> f64 {
        if x > 0.0 {
            return 1.0 - self.sf0(x);
        }
        quad_with(|t| self.pdf0(t), f64::NEG_INFINITY, x, 1e-30, 1e-13, 400).value
    }
    fn sf0(&self, x: f64) -> f64 {
        if x < 0.0 {
            return 1.0 - self.cdf0(x);
        }
        quad_with(|t| self.pdf0(t), x, f64::INFINITY, 1e-30, 1e-13, 400).value
    }
    fn ppf0(&self, q: f64) -> f64 {
        num_ppf(self, q)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let (a, b) = (self.a, self.b);
        let g = (a * a - b * b).sqrt();
        (
            b / g,
            a * a / g.powi(3),
            3.0 * b / (a * g.sqrt()),
            3.0 * (1.0 + 4.0 * b * b / (a * a)) / g,
        )
    }
    fn entropy0(&self) -> f64 {
        num_entropy(self)
    }
}

dist!(
    /// `scipy.stats.crystalball`.
    CrystalBall {
        /// Where the Gaussian core turns into the power-law tail.
        beta,
        /// The tail exponent.
        m
    }
);

impl CrystalBall {
    fn norm(&self) -> f64 {
        let (b, m) = (self.beta, self.m);
        1.0 / (m / b / (m - 1.0) * (-b * b / 2.0).exp()
            + (PI / 2.0).sqrt() * (sp::erf(b / 2.0_f64.sqrt()) + 1.0))
    }
}

impl ContinuousDist for CrystalBall {
    fn args_ok(&self) -> bool {
        self.beta > 0.0 && self.m > 1.0
    }
    fn pdf0(&self, x: f64) -> f64 {
        let (b, m) = (self.beta, self.m);
        if x > -b {
            self.norm() * (-x * x / 2.0).exp()
        } else {
            self.norm() * (-b * b / 2.0).exp() * (m / b).powf(m) * (m / b - b - x).powf(-m)
        }
    }
    fn cdf0(&self, x: f64) -> f64 {
        let (b, m) = (self.beta, self.m);
        if x > -b {
            self.norm()
                * (m / b / (m - 1.0) * (-b * b / 2.0).exp()
                    + (PI / 2.0).sqrt()
                        * (sp::erf(x / 2.0_f64.sqrt()) + sp::erf(b / 2.0_f64.sqrt())))
        } else {
            self.norm() * (m / b).powf(m) * (-b * b / 2.0).exp() * (m / b - b - x).powf(1.0 - m)
                / (m - 1.0)
        }
    }
    fn ppf0(&self, q: f64) -> f64 {
        num_ppf(self, q)
    }
    fn moment_diverges(&self, n: u32) -> bool {
        f64::from(n) + 1.0 >= self.m
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let m = self.m;
        let raw = |n: i32| {
            if m > f64::from(n) + 1.0 {
                quad_with(
                    |x| x.powi(n) * self.pdf0(x),
                    f64::NEG_INFINITY,
                    -self.beta,
                    1e-13,
                    1e-12,
                    400,
                )
                .value
                    + quad_with(
                        |x| x.powi(n) * self.pdf0(x),
                        -self.beta,
                        f64::INFINITY,
                        1e-13,
                        1e-12,
                        400,
                    )
                    .value
            } else {
                f64::NAN
            }
        };
        let r1 = raw(1);
        if m <= 3.0 {
            return (r1, f64::INFINITY, f64::NAN, f64::NAN);
        }
        stats_from_raw([r1, raw(2), raw(3), raw(4)])
    }
    fn entropy0(&self) -> f64 {
        num_entropy(self)
    }
}

dist!(
    /// `scipy.stats.nct` (non-central Student t).
    Nct {
        /// The degrees of freedom.
        df,
        /// The non-centrality.
        nc
    }
);

impl Nct {
    /// The density of `s = sqrt(chi2_df / df)`.
    fn mix(&self, s: f64) -> f64 {
        let n = self.df;
        let v = n * s * s;
        (std::f64::consts::LN_2 + n.ln() + s.ln() + (n / 2.0 - 1.0) * v.ln()
            - v / 2.0
            - (n / 2.0) * std::f64::consts::LN_2
            - sp::gammaln(n / 2.0))
        .exp()
    }
}

impl ContinuousDist for Nct {
    fn args_ok(&self) -> bool {
        self.df > 0.0
    }
    fn pdf0(&self, x: f64) -> f64 {
        quad_with(
            |s| s * (-0.5 * (x * s - self.nc).powi(2)).exp() / (2.0 * PI).sqrt() * self.mix(s),
            0.0,
            f64::INFINITY,
            1e-15,
            1e-13,
            400,
        )
        .value
    }
    fn cdf0(&self, x: f64) -> f64 {
        quad_with(
            |s| sp::ndtr(x * s - self.nc) * self.mix(s),
            0.0,
            f64::INFINITY,
            1e-15,
            1e-13,
            400,
        )
        .value
    }
    fn sf0(&self, x: f64) -> f64 {
        quad_with(
            |s| sp::ndtr(self.nc - x * s) * self.mix(s),
            0.0,
            f64::INFINITY,
            1e-15,
            1e-13,
            400,
        )
        .value
    }
    fn ppf0(&self, q: f64) -> f64 {
        num_ppf(self, q)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let (n, d) = (self.df, self.nc);
        let r1 = if n > 1.0 {
            d * (n / 2.0).sqrt() * (sp::gammaln((n - 1.0) / 2.0) - sp::gammaln(n / 2.0)).exp()
        } else {
            f64::NAN
        };
        let r2 = if n > 2.0 {
            n * (1.0 + d * d) / (n - 2.0)
        } else {
            f64::NAN
        };
        let r3 = if n > 3.0 {
            d * (3.0 + d * d)
                * n.powf(1.5)
                * (sp::gammaln((n - 3.0) / 2.0) - sp::gammaln(n / 2.0)).exp()
                / 2.0_f64.powf(1.5)
        } else {
            f64::NAN
        };
        let r4 = if n > 4.0 {
            n * n * (3.0 + 6.0 * d * d + d.powi(4)) / ((n - 2.0) * (n - 4.0))
        } else {
            f64::NAN
        };
        stats_from_raw([r1, r2, r3, r4])
    }
    fn entropy0(&self) -> f64 {
        num_entropy(self)
    }
}

/// `scipy.stats.kstwobign`: the limiting Kolmogorov-Smirnov distribution of `sqrt(n) * D_n`.
#[derive(Clone, Copy, Debug)]
pub struct KsTwoBign;

impl ContinuousDist for KsTwoBign {
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        if x < 1.0 {
            let mut t = 0.0;
            for k in 1..=40 {
                let a = f64::from(2 * k - 1).powi(2) * PI * PI / 8.0;
                t += (-a / (x * x)).exp() * (-1.0 / (x * x) + 2.0 * a / x.powi(4));
            }
            (2.0 * PI).sqrt() * t
        } else {
            let mut t = 0.0;
            for k in 1..=100 {
                let kf = f64::from(k);
                let e = (-2.0 * kf * kf * x * x).exp();
                t += if k % 2 == 1 {
                    kf * kf * e
                } else {
                    -kf * kf * e
                };
            }
            8.0 * x * t
        }
    }
    fn cdf0(&self, x: f64) -> f64 {
        if x < 1.0 {
            let mut t = 0.0;
            for k in 1..=40 {
                t += (-f64::from(2 * k - 1).powi(2) * PI * PI / (8.0 * x * x)).exp();
            }
            (2.0 * PI).sqrt() / x * t
        } else {
            1.0 - self.sf0(x)
        }
    }
    fn sf0(&self, x: f64) -> f64 {
        if x < 1.0 {
            return 1.0 - self.cdf0(x);
        }
        let mut t = 0.0;
        for k in 1..=100 {
            let kf = f64::from(k);
            let e = (-2.0 * kf * kf * x * x).exp();
            t += if k % 2 == 1 { e } else { -e };
        }
        2.0 * t
    }
    fn ppf0(&self, q: f64) -> f64 {
        num_ppf(self, q)
    }
    numeric!();
}

dist!(
    /// `scipy.stats.irwinhall`: the sum of `n` independent uniforms on `[0, 1]`.
    IrwinHall {
        /// The (integer) number of terms.
        n
    }
);

impl IrwinHall {
    /// `(1/m!) sum_k (-1)^k C(n, k) (x - k)_+^m`.
    fn spline(&self, x: f64, m: i32) -> f64 {
        let n = self.n as i64;
        let mut total = 0.0;
        for k in 0..=n {
            let t = x - k as f64;
            if t <= 0.0 {
                break;
            }
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            total += sign * sp::binom(self.n, k as f64) * t.powi(m);
        }
        total / sp::gamma(f64::from(m) + 1.0)
    }
}

impl ContinuousDist for IrwinHall {
    fn args_ok(&self) -> bool {
        self.n >= 1.0 && self.n == self.n.floor()
    }
    fn support(&self) -> (f64, f64) {
        (0.0, self.n)
    }
    fn pdf0(&self, x: f64) -> f64 {
        self.spline(x, self.n as i32 - 1)
    }
    fn cdf0(&self, x: f64) -> f64 {
        self.spline(x, self.n as i32)
    }
    fn sf0(&self, x: f64) -> f64 {
        self.spline(self.n - x, self.n as i32)
    }
    fn ppf0(&self, q: f64) -> f64 {
        num_ppf(self, q)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        (self.n / 2.0, self.n / 12.0, 0.0, -6.0 / (5.0 * self.n))
    }
    fn entropy0(&self) -> f64 {
        num_entropy(self)
    }
}

dist!(
    /// `scipy.stats.geninvgauss`.
    GenInvGauss {
        /// The order.
        p,
        /// The shape, positive.
        b
    }
);

impl ContinuousDist for GenInvGauss {
    fn args_ok(&self) -> bool {
        self.b > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        self.logpdf0(x).exp()
    }
    fn logpdf0(&self, x: f64) -> f64 {
        let (p, b) = (self.p, self.b);
        (p - 1.0) * x.ln() - 0.5 * b * (x + 1.0 / x) - std::f64::consts::LN_2 - sp::kve(p, b).ln()
            + b
    }
    fn cdf0(&self, x: f64) -> f64 {
        quad_with(|t| self.pdf0(t), 0.0, x, 1e-15, 1e-13, 400).value
    }
    fn sf0(&self, x: f64) -> f64 {
        quad_with(|t| self.pdf0(t), x, f64::INFINITY, 1e-15, 1e-13, 400).value
    }
    fn ppf0(&self, q: f64) -> f64 {
        num_ppf(self, q)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let raw = |n: f64| sp::kve(self.p + n, self.b) / sp::kve(self.p, self.b);
        stats_from_raw([raw(1.0), raw(2.0), raw(3.0), raw(4.0)])
    }
    fn entropy0(&self) -> f64 {
        num_entropy(self)
    }
}

dist!(
    /// `scipy.stats.rel_breitwigner`.
    RelBreitWigner {
        /// The shape.
        rho
    }
);

fn c_mul(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

fn c_sqrt(a: (f64, f64)) -> (f64, f64) {
    let r = a.0.hypot(a.1);
    let re = ((r + a.0) / 2.0).sqrt();
    let im = ((r - a.0) / 2.0).sqrt();
    (re, if a.1 < 0.0 { -im } else { im })
}

fn c_ln(a: (f64, f64)) -> (f64, f64) {
    (a.0.hypot(a.1).ln(), a.1.atan2(a.0))
}

impl RelBreitWigner {
    fn norm_c(&self) -> f64 {
        let rho = self.rho;
        (2.0 * (1.0 + 1.0 / (rho * rho)) / (1.0 + (1.0 + 1.0 / (rho * rho)).sqrt())).sqrt() * 2.0
            / PI
    }
}

impl ContinuousDist for RelBreitWigner {
    fn args_ok(&self) -> bool {
        self.rho > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        let rho = self.rho;
        self.norm_c() / ((((x - rho) * (x + rho) / rho).powi(2)) + 1.0)
    }
    fn cdf0(&self, x: f64) -> f64 {
        let rho = self.rho;
        let c = (2.0 / (1.0 + (1.0 + 1.0 / (rho * rho)).sqrt())).sqrt() / PI;
        // sqrt(-1 + i/rho) * arctan(x / sqrt(-rho (rho + i)))
        let w = c_sqrt((-rho * rho, -rho));
        let denom = w.0 * w.0 + w.1 * w.1;
        let z = (x * w.0 / denom, -x * w.1 / denom);
        // arctan z = (i/2) (ln(1 - i z) - ln(1 + i z))
        let l1 = c_ln((1.0 + z.1, -z.0));
        let l2 = c_ln((1.0 - z.1, z.0));
        let at = c_mul((0.0, 0.5), (l1.0 - l2.0, l1.1 - l2.1));
        let r = c_mul(c_sqrt((-1.0, 1.0 / rho)), at);
        (c * 2.0 * r.1).min(1.0)
    }
    fn ppf0(&self, q: f64) -> f64 {
        num_ppf(self, q)
    }
    fn moment_diverges(&self, n: u32) -> bool {
        n >= 3
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let rho = self.rho;
        let m1 = (2.0 * (1.0 + 1.0 / (rho * rho)) / (1.0 + (1.0 + 1.0 / (rho * rho)).sqrt()))
            .sqrt()
            / PI
            * rho
            * (PI / 2.0 + rho.atan());
        let cc = ((1.0 + 1.0 / (rho * rho)) / (2.0 * (1.0 + (1.0 + 1.0 / (rho * rho)).sqrt())))
            .sqrt()
            * rho;
        // (1 - i rho) / sqrt(-1 - i/rho)
        let s = c_sqrt((-1.0, -1.0 / rho));
        let d = s.0 * s.0 + s.1 * s.1;
        let re = (s.0 + (-rho) * s.1) / d;
        let m2 = 2.0 * cc * re;
        (m1, m2 - m1 * m1, f64::NAN, f64::NAN)
    }
    fn entropy0(&self) -> f64 {
        num_entropy(self)
    }
}

dist!(
    /// `scipy.stats.kappa4`.
    Kappa4 {
        /// The first shape.
        h,
        /// The second shape.
        k
    }
);

impl Kappa4 {
    /// The highest raw moment order (exclusive) that exists, as SciPy decides it.
    fn max_order(&self) -> i64 {
        let (h, k) = (self.h, self.k);
        if h < 0.0 && k >= 0.0 {
            (-1.0 / h * k).trunc() as i64
        } else if k < 0.0 {
            (-1.0 / k).trunc() as i64
        } else {
            5
        }
    }
}

impl ContinuousDist for Kappa4 {
    fn support(&self) -> (f64, f64) {
        let (h, k) = (self.h, self.k);
        let lower = if h > 0.0 && k > 0.0 || h > 0.0 && k < 0.0 {
            (1.0 - h.powf(-k)) / k
        } else if h > 0.0 {
            h.ln()
        } else if k < 0.0 {
            1.0 / k
        } else {
            f64::NEG_INFINITY
        };
        let upper = if k > 0.0 { 1.0 / k } else { f64::INFINITY };
        (lower, upper)
    }
    fn pdf0(&self, x: f64) -> f64 {
        self.logpdf0(x).exp()
    }
    fn logpdf0(&self, x: f64) -> f64 {
        let (h, k) = (self.h, self.k);
        let xlog1py = |a: f64, b: f64| if a == 0.0 { 0.0 } else { a * b.ln_1p() };
        match (h != 0.0, k != 0.0) {
            (true, true) => {
                xlog1py(1.0 / k - 1.0, -k * x)
                    + xlog1py(1.0 / h - 1.0, -h * (1.0 - k * x).powf(1.0 / k))
            }
            (false, true) => xlog1py(1.0 / k - 1.0, -k * x) - (1.0 - k * x).powf(1.0 / k),
            (true, false) => -x + xlog1py(1.0 / h - 1.0, -h * (-x).exp()),
            (false, false) => -x - (-x).exp(),
        }
    }
    fn cdf0(&self, x: f64) -> f64 {
        let (h, k) = (self.h, self.k);
        let log = match (h != 0.0, k != 0.0) {
            (true, true) => (1.0 / h) * (-h * (1.0 - k * x).powf(1.0 / k)).ln_1p(),
            (false, true) => -(1.0 - k * x).powf(1.0 / k),
            (true, false) => (1.0 / h) * (-h * (-x).exp()).ln_1p(),
            (false, false) => -(-x).exp(),
        };
        log.exp()
    }
    fn ppf0(&self, q: f64) -> f64 {
        let (h, k) = (self.h, self.k);
        match (h != 0.0, k != 0.0) {
            (true, true) => 1.0 / k * (1.0 - ((1.0 - q.powf(h)) / h).powf(k)),
            (false, true) => 1.0 / k * (1.0 - (-q.ln()).powf(k)),
            (true, false) => -(-q.powf(h)).ln_1p() + h.ln(),
            (false, false) => -(-q.ln()).ln(),
        }
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let maxr = self.max_order();
        let raw = |m: i64| {
            if m >= maxr {
                f64::NAN
            } else {
                quad_with(|q| self.ppf0(q).powi(m as i32), 0.0, 1.0, 1e-13, 1e-12, 400).value
            }
        };
        stats_from_raw([raw(1), raw(2), raw(3), raw(4)])
    }
    fn entropy0(&self) -> f64 {
        num_entropy(self)
    }
}

dist!(
    /// `scipy.stats.vonmises_line`: the von Mises density truncated to `[-pi, pi]`, with the ordinary (non-periodic) distribution
    /// function.
    VonMisesLine {
        /// The concentration.
        kappa
    }
);

impl ContinuousDist for VonMisesLine {
    fn args_ok(&self) -> bool {
        self.kappa >= 0.0
    }
    fn support(&self) -> (f64, f64) {
        (-PI, PI)
    }
    fn pdf0(&self, x: f64) -> f64 {
        (self.kappa * (x.cos() - 1.0)).exp() / (2.0 * PI * sp::i0e(self.kappa))
    }
    fn cdf0(&self, x: f64) -> f64 {
        quad_with(|t| self.pdf0(t), -PI, x, 1e-15, 1e-14, 200).value
    }
    fn ppf0(&self, q: f64) -> f64 {
        num_ppf(self, q)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        num_stats_on(self, -PI, PI)
    }
    fn entropy0(&self) -> f64 {
        num_entropy_on(self, -PI, PI)
    }
}

dist!(
    /// `scipy.stats.ksone`: the distribution of the one-sided Kolmogorov-Smirnov statistic for `n` observations.
    KsOne {
        /// The (integer) sample size.
        n
    }
);

impl KsOne {
    /// The derivative of Smirnov's survival function with respect to `d`.
    fn smirnov_derivative(&self, d: f64) -> f64 {
        let n = self.n;
        let jmax = (n * (1.0 - d)).floor() as i64;
        let mut total = 0.0;
        for j in 0..=jmax {
            let jf = j as f64;
            let a = jf / n;
            let (p, q) = (d + a, 1.0 - d - a);
            if q <= 0.0 {
                // the term vanishes (with its slope kept on the left only): SciPy takes the right-hand derivative
                continue;
            }
            let c = sp::binom(n, jf);
            if j == 0 {
                total += -n * (1.0 - d).powf(n - 1.0);
            } else {
                let mut t = p.powf(jf - 1.0) * q.powf(n - jf);
                if j > 1 {
                    t += d * (jf - 1.0) * p.powf(jf - 2.0) * q.powf(n - jf);
                }
                if n - jf > 0.0 {
                    t -= d * (n - jf) * p.powf(jf - 1.0) * q.powf(n - jf - 1.0);
                }
                total += c * t;
            }
        }
        total
    }
}

impl ContinuousDist for KsOne {
    fn args_ok(&self) -> bool {
        self.n >= 1.0 && self.n == self.n.round()
    }
    fn support(&self) -> (f64, f64) {
        (0.0, 1.0)
    }
    fn pdf0(&self, x: f64) -> f64 {
        -self.smirnov_derivative(x)
    }
    fn cdf0(&self, x: f64) -> f64 {
        1.0 - sp::smirnov(self.n as u32, x)
    }
    fn sf0(&self, x: f64) -> f64 {
        sp::smirnov(self.n as u32, x)
    }
    fn ppf0(&self, q: f64) -> f64 {
        num_ppf(self, q)
    }
    fn isf0(&self, q: f64) -> f64 {
        sp::smirnovi(self.n as u32, q)
    }
    numeric!();
}

dist!(
    /// `scipy.stats.jf_skew_t` (Jones and Faddy's skew t).
    JfSkewT {
        /// The first shape.
        a,
        /// The second shape.
        b
    }
);

impl JfSkewT {
    fn y(&self, x: f64) -> f64 {
        (1.0 + x / (self.a + self.b + x * x).sqrt()) * 0.5
    }

    /// The `n`-th raw moment (`NaN` unless `a, b > n/2`).
    fn munp(&self, n: u32) -> f64 {
        let (a, b, nf) = (self.a, self.b, f64::from(n));
        if !(a > 0.5 * nf && b > 0.5 * nf) {
            return f64::NAN;
        }
        let mut sum = 0.0;
        for i in 0..=n {
            let sgn = if i % 2 == 1 { -1.0 } else { 1.0 };
            let fi = f64::from(i);
            sum += sp::comb(nf, fi, false) * sgn * sp::beta(a + 0.5 * nf - fi, b - 0.5 * nf + fi);
        }
        (a + b).powf(0.5 * nf) / (2.0_f64.powf(nf) * sp::beta(a, b)) * sum
    }
}

impl ContinuousDist for JfSkewT {
    fn args_ok(&self) -> bool {
        self.a > 0.0 && self.b > 0.0
    }
    fn pdf0(&self, x: f64) -> f64 {
        let (a, b) = (self.a, self.b);
        let c = 2.0_f64.powf(a + b - 1.0) * sp::beta(a, b) * (a + b).sqrt();
        let r = x / (a + b + x * x).sqrt();
        (1.0 + r).powf(a + 0.5) * (1.0 - r).powf(b + 0.5) / c
    }
    fn cdf0(&self, x: f64) -> f64 {
        sp::betainc(self.a, self.b, self.y(x))
    }
    fn sf0(&self, x: f64) -> f64 {
        sp::betaincc(self.a, self.b, self.y(x))
    }
    fn ppf0(&self, q: f64) -> f64 {
        let d1 = sp::betaincinv(self.a, self.b, q);
        (2.0 * d1 - 1.0) * (self.a + self.b).sqrt() / (2.0 * (d1 * (1.0 - d1)).sqrt())
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        stats_from_raw([self.munp(1), self.munp(2), self.munp(3), self.munp(4)])
    }
    fn entropy0(&self) -> f64 {
        num_entropy(self)
    }
}

dist!(
    /// `scipy.stats.dpareto_lognorm` (double Pareto lognormal).
    DparetoLognorm {
        /// The location of the underlying normal (of the log).
        u,
        /// Its scale.
        s,
        /// The upper tail exponent.
        a,
        /// The lower tail exponent.
        b
    }
);

impl DparetoLognorm {
    fn log_r(z: f64) -> f64 {
        sp::log_ndtr(-z) - (-0.5 * z * z - 0.5 * (2.0 * PI).ln())
    }

    fn munp(&self, n: u32) -> f64 {
        let (m, k) = (self.u, f64::from(n));
        if self.a <= k {
            return f64::NAN;
        }
        self.a * self.b / ((self.a - k) * (self.b + k))
            * (k * m + k * k * self.s * self.s / 2.0).exp()
    }
}

impl ContinuousDist for DparetoLognorm {
    fn args_ok(&self) -> bool {
        self.s > 0.0 && self.a > 0.0 && self.b > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pdf0(&self, x: f64) -> f64 {
        self.logpdf0(x).exp()
    }
    fn logpdf0(&self, x: f64) -> f64 {
        if x <= 0.0 || x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        let (a, b, s) = (self.a, self.b, self.s);
        let log_y = x.ln();
        let z = (log_y - self.u) / s;
        let (x1, x2) = (a * s - z, b * s + z);
        let (l1, l2) = (Self::log_r(x1), Self::log_r(x2));
        let hi = l1.max(l2);
        let lse = hi + ((l1 - hi).exp() + (l2 - hi).exp()).ln();
        a.ln() + b.ln() - (a + b).ln() - log_y - 0.5 * z * z - 0.5 * (2.0 * PI).ln() + lse
    }
    fn cdf0(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return 0.0;
        }
        if x.is_infinite() {
            return 1.0;
        }
        let (a, b, s) = (self.a, self.b, self.s);
        let z = (x.ln() - self.u) / s;
        let (x1, x2) = (a * s - z, b * s + z);
        let phi = (-0.5 * z * z).exp() / (2.0 * PI).sqrt();
        let t = b * Self::log_r(x1).exp() - a * Self::log_r(x2).exp();
        (sp::ndtr(z) - phi * t / (a + b)).clamp(0.0, 1.0)
    }
    fn ppf0(&self, q: f64) -> f64 {
        num_ppf(self, q)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        stats_from_raw([self.munp(1), self.munp(2), self.munp(3), self.munp(4)])
    }
    fn entropy0(&self) -> f64 {
        num_entropy(self)
    }
}

dist!(
    /// `scipy.stats.gausshyper` (Gauss hypergeometric).
    GaussHyper {
        /// The first beta shape.
        a,
        /// The second beta shape.
        b,
        /// The exponent of the denominator.
        c,
        /// The denominator weight, greater than -1.
        z
    }
);

impl GaussHyper {
    fn munp(&self, n: u32) -> f64 {
        let (a, b, c, z, nf) = (self.a, self.b, self.c, self.z, f64::from(n));
        sp::beta(nf + a, b) / sp::beta(a, b) * sp::hyp2f1(c, a + nf, a + b + nf, -z)
            / sp::hyp2f1(c, a, a + b, -z)
    }
}

impl ContinuousDist for GaussHyper {
    fn args_ok(&self) -> bool {
        self.a > 0.0 && self.b > 0.0 && !self.c.is_nan() && self.z > -1.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, 1.0)
    }
    fn pdf0(&self, x: f64) -> f64 {
        let (a, b, c, z) = (self.a, self.b, self.c, self.z);
        let norm = sp::beta(a, b) * sp::hyp2f1(c, a, a + b, -z);
        x.powf(a - 1.0) * (1.0 - x).powf(b - 1.0) / (1.0 + z * x).powf(c) / norm
    }
    fn cdf0(&self, x: f64) -> f64 {
        quad_with(|t| self.pdf0(t), 0.0, x, 1e-13, 1e-13, 400).value
    }
    fn sf0(&self, x: f64) -> f64 {
        quad_with(|t| self.pdf0(t), x, 1.0, 1e-13, 1e-13, 400).value
    }
    fn ppf0(&self, q: f64) -> f64 {
        num_ppf(self, q)
    }
    fn isf0(&self, q: f64) -> f64 {
        if !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        if q == 0.0 {
            return 1.0;
        }
        if q == 1.0 {
            return 0.0;
        }
        brentq(
            |x| self.sf0(x) - q,
            0.0,
            1.0,
            1e-15,
            4.0 * f64::EPSILON,
            300,
        )
        .map_or(f64::NAN, |r| r.root)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        stats_from_raw([self.munp(1), self.munp(2), self.munp(3), self.munp(4)])
    }
    fn entropy0(&self) -> f64 {
        num_entropy(self)
    }
}

dist!(
    /// `scipy.stats.genhyperbolic` (generalized hyperbolic).
    GenHyperbolic {
        /// The order of the Bessel functions.
        p,
        /// The tail heaviness.
        a,
        /// The asymmetry.
        b
    }
);

impl GenHyperbolic {
    fn gamma(&self) -> f64 {
        ((self.a + self.b) * (self.a - self.b)).sqrt()
    }

    fn integrate(&self, x0: f64, x1: f64) -> f64 {
        let g = self.gamma();
        let mean = self.b / g * sp::kv(self.p + 1.0, g) / sp::kv(self.p, g);
        let f = |t: f64| self.pdf0(t);
        let v = if x0 < mean && mean < x1 {
            quad_with(f, x0, mean, 0.0, 1e-10, 400).value
                + quad_with(f, mean, x1, 0.0, 1e-10, 400).value
        } else {
            quad_with(f, x0, x1, 0.0, 1e-10, 400).value
        };
        v.clamp(0.0, 1.0)
    }
}

impl ContinuousDist for GenHyperbolic {
    fn args_ok(&self) -> bool {
        (self.b.abs() < self.a && self.p >= 0.0) || (self.b.abs() <= self.a && self.p < 0.0)
    }
    fn pdf0(&self, x: f64) -> f64 {
        self.logpdf0(x).exp()
    }
    fn logpdf0(&self, x: f64) -> f64 {
        let (p, a, b) = (self.p, self.a, self.b);
        let g = self.gamma();
        let s = a * (1.0 + x * x).sqrt();
        // kv(nu, z) = kve(nu, z) exp(-z)
        0.5 * p * (g * g).ln() - 0.5 * (2.0 * PI).ln() - (p - 0.5) * a.ln() - sp::kve(p, g).ln()
            + g
            + b * x
            + sp::kve(p - 0.5, s).ln()
            - s
            + 0.25 * (2.0 * p - 1.0) * (1.0 + x * x).ln()
    }
    fn cdf0(&self, x: f64) -> f64 {
        self.integrate(f64::NEG_INFINITY, x)
    }
    fn sf0(&self, x: f64) -> f64 {
        self.integrate(x, f64::INFINITY)
    }
    fn ppf0(&self, q: f64) -> f64 {
        num_ppf(self, q)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let (p, b) = (self.p, self.b);
        let t1 = self.gamma();
        let t2 = 1.0 / t1;
        let k: Vec<f64> = (0..5).map(|i| sp::kv(p + f64::from(i), t1)).collect();
        let (b0, b1, b2, b3, b4) = (k[0], k[1], k[2], k[3], k[4]);
        let (r1, r2, r3, r4) = (b1 / b0, b2 / b0, b3 / b0, b4 / b0);
        let m = b * t2 * r1;
        let v = t2 * r1 + b * b * t2 * t2 * (r2 - r1 * r1);
        let m3e = b.powi(3) * t2.powi(3) * (r3 - 3.0 * b2 * b1 / (b0 * b0) + 2.0 * r1.powi(3))
            + 3.0 * b * t2 * t2 * (r2 - r1 * r1);
        let m4e = b.powi(4)
            * t2.powi(4)
            * (r4 - 4.0 * b3 * b1 / (b0 * b0) + 6.0 * b2 * b1 * b1 / b0.powi(3) - 3.0 * r1.powi(4))
            + b * b * t2.powi(3) * (6.0 * r3 - 12.0 * b2 * b1 / (b0 * b0) + 6.0 * r1.powi(3))
            + 3.0 * t2 * t2 * r2;
        (m, v, m3e * v.powf(-1.5), m4e / (v * v) - 3.0)
    }
    fn entropy0(&self) -> f64 {
        num_entropy(self)
    }
}

dist!(
    /// `scipy.stats.kstwo`: the distribution of the two-sided Kolmogorov-Smirnov statistic for `n` observations.
    KsTwo {
        /// The number of observations.
        n
    }
);

impl KsTwo {
    fn nn(&self) -> usize {
        self.n as usize
    }
}

impl ContinuousDist for KsTwo {
    fn args_ok(&self) -> bool {
        self.n >= 1.0 && self.n == self.n.round()
    }
    fn support(&self) -> (f64, f64) {
        (0.5 / self.n, 1.0)
    }
    fn pdf0(&self, x: f64) -> f64 {
        let (a, b) = self.support();
        if x <= a || x >= b {
            return 0.0;
        }
        if x >= 0.5 && self.n <= 20_000.0 {
            return 2.0 * KsOne { n: self.n }.pdf0(x);
        }
        // a five-point derivative of whichever of the distribution and survival functions is the smaller there, which keeps
        // relative accuracy in both tails
        let h = 2e-5_f64.min((x - a) / 2.0).min((b - x) / 2.0).max(1e-9);
        let n = self.nn();
        if super::ks::kstwo_cdf(x, n) <= 0.5 {
            let f = |t: f64| super::ks::kstwo_cdf(t, n);
            ((f(x - 2.0 * h) - 8.0 * f(x - h) + 8.0 * f(x + h) - f(x + 2.0 * h)) / (12.0 * h))
                .max(0.0)
        } else {
            let f = |t: f64| super::ks::kstwo_sf(t, n);
            (-(f(x - 2.0 * h) - 8.0 * f(x - h) + 8.0 * f(x + h) - f(x + 2.0 * h)) / (12.0 * h))
                .max(0.0)
        }
    }
    fn cdf0(&self, x: f64) -> f64 {
        super::ks::kstwo_cdf(x, self.nn())
    }
    fn sf0(&self, x: f64) -> f64 {
        super::ks::kstwo_sf(x, self.nn())
    }
    fn logcdf0(&self, x: f64) -> f64 {
        (-self.sf0(x)).ln_1p()
    }
    fn ppf0(&self, q: f64) -> f64 {
        num_ppf(self, q)
    }
    numeric!();
}

/// `scipy.stats.landau`: the Landau distribution (Boost's scaling, `scale = 1` giving the density
/// `(pi/2) phi(pi/2 x + ln(pi/2))` of the classical `phi`).
///
/// The density and distribution function come from the Laplace inversion integral
/// `phi(l) = 1/(2 pi i) int exp(s ln s + l s) ds`, evaluated along the vertical line through its saddle
/// point `s = exp(-1 - l)`, where nothing cancels, so the left tail keeps full relative accuracy; the
/// right tail of the survival function uses the real integral `int exp(-t ln t - l t) sin(pi t) / (pi t) dt`.
/// SciPy takes these from Boost's rational approximations; the two agree to about 1e-12.
#[derive(Clone, Copy, Debug)]
pub struct Landau;

impl Landau {
    const A: f64 = std::f64::consts::FRAC_PI_2;

    fn lam(x: f64) -> f64 {
        Self::A * x + Self::A.ln()
    }

    /// `phi(l)` (`divide = false`) or the distribution function (`divide = true`) from the contour integral.
    fn contour(lam: f64, divide: bool) -> f64 {
        let c = (-1.0 - lam).exp().clamp(1e-3, 1500.0);
        let f = |y: f64| {
            let r = (c * c + y * y).sqrt();
            let (l, th) = (r.ln(), y.atan2(c));
            let re = c * l - y * th + lam * c;
            let im = c * th + y * l + lam * y;
            let e = re.exp();
            let (vr, vi) = (e * im.cos(), e * im.sin());
            if divide {
                // Re(v / s)
                (vr * c + vi * y) / (r * r)
            } else {
                vr
            }
        };
        let ymax = 40.0 + 12.0 * c.sqrt();
        quad_with(f, 0.0, ymax, 0.0, 1e-13, 2000).value / PI
    }

    /// The survival function from the real integral (accurate for `lam >= 1`).
    fn real_sf(lam: f64) -> f64 {
        let umax = (40.0 * lam).min(800.0);
        let f = |u: f64| {
            if u <= 0.0 {
                return 1.0 / lam; // sin(pi t)/(pi t) -> 1 and exp(-t ln t) -> 1 at t = 0
            }
            let t = u / lam;
            (-u - t * t.ln()).exp() * (PI * t).sin() / (PI * t) / lam
        };
        quad_with(f, 0.0, umax, 0.0, 1e-13, 2000).value
    }
}

impl ContinuousDist for Landau {
    fn pdf0(&self, x: f64) -> f64 {
        Self::A * Self::contour(Self::lam(x), false).max(0.0)
    }
    fn cdf0(&self, x: f64) -> f64 {
        let lam = Self::lam(x);
        if lam < 1.0 {
            Self::contour(lam, true).clamp(0.0, 1.0)
        } else {
            1.0 - Self::real_sf(lam)
        }
    }
    fn sf0(&self, x: f64) -> f64 {
        let lam = Self::lam(x);
        if lam >= 1.0 {
            Self::real_sf(lam).clamp(0.0, 1.0)
        } else {
            1.0 - Self::contour(lam, true)
        }
    }
    fn ppf0(&self, q: f64) -> f64 {
        num_ppf(self, q)
    }
    fn isf0(&self, q: f64) -> f64 {
        if !(0.0..=1.0).contains(&q) || q.is_nan() {
            return f64::NAN;
        }
        if q == 0.0 {
            return f64::INFINITY;
        }
        if q == 1.0 {
            return f64::NEG_INFINITY;
        }
        if q > 0.5 {
            return self.ppf0(1.0 - q);
        }
        let mut hi = 1.0;
        while self.sf0(hi) > q {
            hi *= 2.0;
        }
        let mut lo = -1.0;
        while self.sf0(lo) < q {
            lo *= 2.0;
        }
        brentq(|x| self.sf0(x) - q, lo, hi, 1e-15, 4.0 * f64::EPSILON, 300)
            .map_or(f64::NAN, |r| r.root)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        (f64::NAN, f64::NAN, f64::NAN, f64::NAN)
    }
    fn entropy0(&self) -> f64 {
        2.372_636_440_004_481_8
    }
}

/// `scipy.stats.levy_stable` in the default S1 parameterisation with `loc = 0` and `scale = 1`: the stable
/// distribution with stability `alpha` in `(0, 2]` and skewness `beta` in `[-1, 1]`.
///
/// Density and distribution function follow Nolan's integral representations as SciPy's `'piecewise'` method does,
/// including its rounding of `x` near `zeta`, of `alpha` near 1, and its closed forms for the normal, Levy, Cauchy
/// and symmetric `alpha = 1/2` cases. For `alpha = 1` and a scale other than 1, SciPy shifts the location by
/// `2 beta scale ln(scale) / pi`; that shift is not applied by [`Frozen`].
#[derive(Clone, Copy, Debug)]
pub struct LevyStable {
    /// The stability parameter.
    pub alpha: f64,
    /// The skewness parameter.
    pub beta: f64,
}

/// Nolan's `g(theta)` and constants for `x0 > zeta`.
struct Nolan {
    zeta: f64,
    xi: f64,
    c1: f64,
    c2: f64,
    c3: f64,
    alpha: f64,
    beta: f64,
    x0: f64,
}

impl Nolan {
    fn new(alpha: f64, beta: f64, x0: f64) -> Self {
        let zeta = -beta * (PI * alpha / 2.0).tan();
        if alpha != 1.0 {
            let xi = (-zeta).atan() / alpha;
            Self {
                zeta,
                xi,
                c1: if alpha < 1.0 {
                    (PI / 2.0 - xi) / PI
                } else {
                    1.0
                },
                c2: alpha / (PI * (alpha - 1.0).abs() * (x0 - zeta)),
                c3: (1.0 - alpha).signum() / PI,
                alpha,
                beta,
                x0,
            }
        } else {
            Self {
                zeta,
                xi: PI / 2.0,
                c1: 0.0,
                c2: 1.0 / (2.0 * beta.abs()),
                c3: 1.0 / PI,
                alpha,
                beta,
                x0,
            }
        }
    }

    fn g(&self, t: f64) -> f64 {
        let (alpha, beta) = (self.alpha, self.beta);
        if alpha != 1.0 {
            let cosatt = (alpha * self.xi).cos();
            let v = cosatt.powf(1.0 / (alpha - 1.0))
                * (t.cos() / (alpha * (self.xi + t)).sin()).powf(alpha / (alpha - 1.0))
                * (alpha * self.xi + (alpha - 1.0) * t).cos()
                / t.cos();
            (self.x0 - self.zeta).powf(alpha / (alpha - 1.0)) * v
        } else {
            let v = (2.0 / PI)
                * ((PI / 2.0 + beta * t) / t.cos())
                * ((1.0 / beta) * (PI / 2.0 + beta * t) * t.tan()).exp();
            (-PI * self.x0 / (2.0 * beta)).exp() * v
        }
    }
}

/// The root of `f` in `[a, b]` by bisection, if the signs at the ends differ.
fn bisect_root(f: &dyn Fn(f64) -> f64, mut a: f64, mut b: f64) -> Option<f64> {
    let (mut fa, fb) = (f(a), f(b));
    if fa.is_nan() || fb.is_nan() || fa * fb > 0.0 {
        return None;
    }
    for _ in 0..200 {
        let mid = 0.5 * (a + b);
        let fm = f(mid);
        if fm.is_nan() {
            return None;
        }
        if fm == 0.0 || (b - a) < 1e-15 {
            return Some(mid);
        }
        if fa * fm < 0.0 {
            b = mid;
        } else {
            a = mid;
            fa = fm;
        }
    }
    Some(0.5 * (a + b))
}

fn levy_round(x0: f64, alpha: f64, beta: f64) -> (f64, f64) {
    let zeta = -beta * (PI * alpha / 2.0).tan();
    let alpha = if (alpha - 1.0).abs() < 0.005 {
        1.0
    } else {
        alpha
    };
    let zeta = if alpha == 1.0 {
        -beta * (PI / 2.0).tan()
    } else {
        zeta
    };
    let _ = zeta;
    let zeta2 = -beta * (PI * alpha / 2.0).tan();
    let x0 = if (x0 - zeta2).abs() < 0.005 * alpha.powf(1.0 / alpha) {
        zeta2
    } else {
        x0
    };
    (x0, alpha)
}

fn levy_pdf_z0(x0: f64, alpha: f64, beta: f64) -> f64 {
    let (x0, alpha) = levy_round(x0, alpha, beta);
    if alpha == 2.0 {
        return (-0.25 * x0 * x0).exp() / (2.0 * PI.sqrt());
    }
    if alpha == 0.5 && beta == 1.0 {
        let x = x0 + 1.0;
        return if x <= 0.0 {
            0.0
        } else {
            1.0 / (2.0 * PI * x).sqrt() / x * (-1.0 / (2.0 * x)).exp()
        };
    }
    if alpha == 0.5 && beta == 0.0 && x0 != 0.0 {
        let (s, c) = sp::fresnel(1.0 / (2.0 * PI * x0.abs()).sqrt());
        let arg = 1.0 / (4.0 * x0.abs());
        return (arg.sin() * (0.5 - s) + arg.cos() * (0.5 - c))
            / (2.0 * PI * x0.abs().powi(3)).sqrt();
    }
    if alpha == 1.0 && beta == 0.0 {
        return 1.0 / (1.0 + x0 * x0) / PI;
    }
    levy_pdf_rounded(x0, alpha, beta)
}

fn levy_pdf_rounded(x0: f64, alpha: f64, beta: f64) -> f64 {
    let nol = Nolan::new(alpha, beta, x0);
    let zeta = nol.zeta;
    let x0 = if (x0 - zeta).abs() < 0.005 * alpha.powf(1.0 / alpha) {
        zeta
    } else {
        x0
    };
    if x0 == zeta {
        return sp::gamma(1.0 + 1.0 / alpha) * nol.xi.cos()
            / PI
            / (1.0 + zeta * zeta).powf(1.0 / alpha / 2.0);
    }
    if x0 < zeta {
        return levy_pdf_rounded(-x0, alpha, -beta);
    }
    let nol = Nolan::new(alpha, beta, x0);
    if (-nol.xi - PI / 2.0).abs() <= 1e-14 + 1e-14 * (PI / 2.0) {
        return 0.0;
    }
    let integrand = |t: f64| {
        let g1 = nol.g(t);
        let g1 = if g1.is_finite() && g1 >= 0.0 { g1 } else { 0.0 };
        g1 * (-g1).exp()
    };
    let root_of = |h: f64| bisect_root(&|t: f64| nol.g(t) - h, -nol.xi, PI / 2.0);
    let peak = root_of(1.0);
    let mut pts = vec![-nol.xi, PI / 2.0];
    if beta != -1.0 {
        pts.push(0.0);
    }
    if let Some(p) = peak {
        pts.push(p);
    }
    for h in [100.0, 10.0, 5.0] {
        if let Some(p) = root_of(h) {
            pts.push(p);
        }
    }
    pts.retain(|v| (-nol.xi..=PI / 2.0).contains(v));
    pts.sort_by(f64::total_cmp);
    pts.dedup();
    let total: f64 = pts
        .windows(2)
        .map(|w| quad_with(integrand, w[0], w[1], 0.0, 1.2e-14, 100).value)
        .sum();
    nol.c2 * total
}

fn levy_cdf_z0(x0: f64, alpha: f64, beta: f64) -> f64 {
    let (x0, alpha) = levy_round(x0, alpha, beta);
    if alpha == 2.0 {
        return 0.5 * sp::erfc(-x0 / 2.0);
    }
    if alpha == 0.5 && beta == 1.0 {
        let x = x0 + 1.0;
        return if x <= 0.0 {
            0.0
        } else {
            sp::erfc((0.5 / x).sqrt())
        };
    }
    if alpha == 1.0 && beta == 0.0 {
        return 0.5 + x0.atan() / PI;
    }
    levy_cdf_rounded(x0, alpha, beta)
}

fn levy_cdf_rounded(x0: f64, alpha: f64, beta: f64) -> f64 {
    let nol = Nolan::new(alpha, beta, x0);
    let zeta = nol.zeta;
    let x0 = if (x0 - zeta).abs() < 0.005 * alpha.powf(1.0 / alpha) {
        zeta
    } else {
        x0
    };
    if (alpha == 1.0 && beta < 0.0) || x0 < zeta {
        return 1.0 - levy_cdf_rounded(-x0, alpha, -beta);
    }
    if x0 == zeta {
        return 0.5 - nol.xi / PI;
    }
    let nol = Nolan::new(alpha, beta, x0);
    if (-nol.xi - PI / 2.0).abs() <= 1e-14 + 1e-14 * (PI / 2.0) {
        return nol.c1;
    }
    let integrand = |t: f64| (-nol.g(t)).exp();
    let (mut a, mut b) = (-nol.xi, PI / 2.0);
    // the integrand exp(-g) is monotone between 0 and 1; drop the part where it underflows
    if let Some(cut) = bisect_root(&|t: f64| nol.g(t) - 700.0, a, b) {
        if alpha > 1.0 {
            a = cut;
        } else {
            b = cut;
        }
    }
    let parts = 16;
    let total: f64 = (0..parts)
        .map(|i| {
            let lo = a + (b - a) * i as f64 / parts as f64;
            let hi = a + (b - a) * (i + 1) as f64 / parts as f64;
            quad_with(integrand, lo, hi, 0.0, 1.2e-14, 100).value
        })
        .sum();
    nol.c1 + nol.c3 * total
}

impl ContinuousDist for LevyStable {
    fn args_ok(&self) -> bool {
        self.alpha > 0.0 && self.alpha <= 2.0 && (-1.0..=1.0).contains(&self.beta)
    }
    fn pdf0(&self, x: f64) -> f64 {
        let x0 = if self.alpha != 1.0 {
            x - self.beta * (PI * self.alpha / 2.0).tan()
        } else {
            x
        };
        levy_pdf_z0(x0, self.alpha, self.beta)
    }
    fn cdf0(&self, x: f64) -> f64 {
        let x0 = if self.alpha != 1.0 {
            x - self.beta * (PI * self.alpha / 2.0).tan()
        } else {
            x
        };
        levy_cdf_z0(x0, self.alpha, self.beta).clamp(0.0, 1.0)
    }
    fn ppf0(&self, q: f64) -> f64 {
        num_ppf(self, q)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let a = self.alpha;
        (
            if a > 1.0 { 0.0 } else { f64::NAN },
            if a == 2.0 { 2.0 } else { f64::INFINITY },
            if a == 2.0 { 0.0 } else { f64::NAN },
            if a == 2.0 { 0.0 } else { f64::NAN },
        )
    }
    fn entropy0(&self) -> f64 {
        num_entropy(self)
    }
}
