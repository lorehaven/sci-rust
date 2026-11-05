//! Discrete distributions: `binom`, `bernoulli`, `poisson`, `geom`, `nbinom`, `hypergeom`, `randint`.

use crate::special as sp;

/// A discrete distribution in standard form (location 0).
pub trait DiscreteDist {
    /// Whether the shape parameters are valid.
    fn args_ok(&self) -> bool {
        true
    }
    /// The inclusive support `(a, b)`.
    fn support(&self) -> (f64, f64);
    /// The probability mass at the integer `k`.
    fn pmf0(&self, k: f64) -> f64;
    /// The log of the mass.
    fn logpmf0(&self, k: f64) -> f64 {
        self.pmf0(k).ln()
    }
    /// The distribution function at the integer `k`.
    fn cdf0(&self, k: f64) -> f64;
    /// The survival function at the integer `k`.
    fn sf0(&self, k: f64) -> f64 {
        1.0 - self.cdf0(k)
    }
    /// The smallest integer `k` with `cdf(k) >= q`.
    fn ppf0(&self, q: f64) -> f64 {
        search_ppf(self, q)
    }
    /// Mean, variance, skewness and excess kurtosis.
    fn stats0(&self) -> (f64, f64, f64, f64);
}

/// The smallest `k` in the support with `cdf(k) >= q`, by doubling and bisection.
fn search_ppf<D: DiscreteDist + ?Sized>(d: &D, q: f64) -> f64 {
    let (a, b) = d.support();
    let (m, v, _, _) = d.stats0();
    let mut guess = if m.is_finite() && v.is_finite() {
        m.round()
    } else {
        a.max(0.0)
    };
    guess = guess.clamp(a, if b.is_finite() { b } else { f64::MAX });
    let reached = |k: f64| d.cdf0(k) >= q;
    let (mut lo, mut hi);
    if reached(guess) {
        hi = guess;
        let mut step = 1.0;
        loop {
            lo = hi - step;
            if lo < a {
                lo = a - 1.0;
                break;
            }
            if !reached(lo) {
                break;
            }
            hi = lo;
            step *= 2.0;
        }
    } else {
        lo = guess;
        let mut step = 1.0;
        loop {
            hi = lo + step;
            if b.is_finite() && hi >= b {
                hi = b;
                break;
            }
            if reached(hi) || step > 1e9 {
                break;
            }
            lo = hi;
            step *= 2.0;
        }
    }
    // cdf(lo) < q <= cdf(hi)
    while hi - lo > 1.0 {
        let mid = ((lo + hi) / 2.0).floor();
        if reached(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi
}

/// A discrete distribution with a location (`rv_frozen` for `rv_discrete`).
#[derive(Clone, Copy, Debug)]
pub struct FrozenDiscrete<D> {
    /// The standard distribution.
    pub dist: D,
    /// The location.
    pub loc: f64,
}

impl<D: DiscreteDist> FrozenDiscrete<D> {
    /// The distribution `dist` shifted by `loc`.
    #[must_use]
    pub fn new(dist: D, loc: f64) -> Self {
        Self { dist, loc }
    }

    fn ok(&self) -> bool {
        self.dist.args_ok() && self.loc.is_finite()
    }

    /// The probability mass function.
    #[must_use]
    pub fn pmf(&self, k: f64) -> f64 {
        if !self.ok() || k.is_nan() {
            return f64::NAN;
        }
        let z = k - self.loc;
        let (a, b) = self.dist.support();
        if z < a || z > b || z != z.floor() {
            return 0.0;
        }
        self.dist.pmf0(z).clamp(0.0, 1.0)
    }

    /// The log of the mass function.
    #[must_use]
    pub fn logpmf(&self, k: f64) -> f64 {
        if !self.ok() || k.is_nan() {
            return f64::NAN;
        }
        let z = k - self.loc;
        let (a, b) = self.dist.support();
        if z < a || z > b || z != z.floor() {
            return f64::NEG_INFINITY;
        }
        self.dist.logpmf0(z)
    }

    /// The cumulative distribution function.
    #[must_use]
    pub fn cdf(&self, k: f64) -> f64 {
        if !self.ok() || k.is_nan() {
            return f64::NAN;
        }
        let z = (k - self.loc).floor();
        let (a, b) = self.dist.support();
        if z < a {
            return 0.0;
        }
        if z >= b {
            return 1.0;
        }
        self.dist.cdf0(z).clamp(0.0, 1.0)
    }

    /// The log of the cumulative distribution function.
    #[must_use]
    pub fn logcdf(&self, k: f64) -> f64 {
        self.cdf(k).ln()
    }

    /// The survival function.
    #[must_use]
    pub fn sf(&self, k: f64) -> f64 {
        if !self.ok() || k.is_nan() {
            return f64::NAN;
        }
        let z = (k - self.loc).floor();
        let (a, b) = self.dist.support();
        if z < a {
            return 1.0;
        }
        if z >= b {
            return 0.0;
        }
        self.dist.sf0(z).clamp(0.0, 1.0)
    }

    /// The log of the survival function.
    #[must_use]
    pub fn logsf(&self, k: f64) -> f64 {
        self.sf(k).ln()
    }

    /// The percent point function: the smallest `k` with `cdf(k) >= q` (`a - 1` for `q = 0`).
    #[must_use]
    pub fn ppf(&self, q: f64) -> f64 {
        if !self.ok() || q.is_nan() || !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        let (a, b) = self.dist.support();
        if q == 0.0 {
            return a - 1.0 + self.loc;
        }
        if q == 1.0 {
            return b + self.loc;
        }
        self.dist.ppf0(q) + self.loc
    }

    /// The inverse survival function.
    #[must_use]
    pub fn isf(&self, q: f64) -> f64 {
        if !self.ok() || q.is_nan() || !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        let (a, b) = self.dist.support();
        if q == 1.0 {
            return a - 1.0 + self.loc;
        }
        if q == 0.0 {
            return b + self.loc;
        }
        // the smallest k with sf(k) <= q
        self.dist.ppf0(1.0 - q) + self.loc
    }

    /// Mean, variance, skewness and excess kurtosis.
    #[must_use]
    pub fn stats(&self) -> (f64, f64, f64, f64) {
        if !self.ok() {
            return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
        }
        let (m, v, s, k) = self.dist.stats0();
        (m + self.loc, v, s, k)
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

    /// The entropy `-sum p ln p`.
    #[must_use]
    pub fn entropy(&self) -> f64 {
        if !self.ok() {
            return f64::NAN;
        }
        let (a, b) = self.dist.support();
        let hi = if b.is_finite() {
            b
        } else {
            self.dist.ppf0(1.0 - 1e-12).max(a + 1.0)
        };
        let mut h = 0.0;
        let mut k = if a.is_finite() {
            a
        } else {
            self.dist.ppf0(1e-12).min(hi)
        };
        while k <= hi {
            let p = self.dist.pmf0(k);
            h -= sp::xlogy(p, p);
            k += 1.0;
        }
        h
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

    /// The expected value of `func` over the integers in `[lb, ub]` (the support by default).
    #[must_use]
    pub fn expect(&self, func: impl Fn(f64) -> f64, lb: Option<f64>, ub: Option<f64>) -> f64 {
        let (a, b) = self.dist.support();
        let lo = lb.map_or(a + self.loc, |v| v.max(a + self.loc));
        let hi = ub.map_or_else(
            || {
                if b.is_finite() {
                    b + self.loc
                } else {
                    self.ppf(1.0 - 1e-12)
                }
            },
            |v| v.min(b + self.loc),
        );
        let mut total = 0.0;
        let mut k = lo;
        while k <= hi {
            total += func(k) * self.pmf(k);
            k += 1.0;
        }
        total
    }
}

/// The binomial distribution.
#[derive(Clone, Copy, Debug)]
pub struct Binom {
    /// The number of trials.
    pub n: f64,
    /// The probability of success.
    pub p: f64,
}

impl DiscreteDist for Binom {
    fn args_ok(&self) -> bool {
        self.n >= 0.0 && self.n == self.n.floor() && (0.0..=1.0).contains(&self.p)
    }
    fn support(&self) -> (f64, f64) {
        (0.0, self.n)
    }
    fn pmf0(&self, k: f64) -> f64 {
        self.logpmf0(k).exp()
    }
    fn logpmf0(&self, k: f64) -> f64 {
        let (n, p) = (self.n, self.p);
        let combiln = sp::gammaln(n + 1.0) - (sp::gammaln(k + 1.0) + sp::gammaln(n - k + 1.0));
        combiln + sp::xlogy(k, p) + sp::xlog1py(n - k, -p)
    }
    fn cdf0(&self, k: f64) -> f64 {
        sp::bdtr(k, self.n, self.p)
    }
    fn sf0(&self, k: f64) -> f64 {
        sp::bdtrc(k, self.n, self.p)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let (n, p) = (self.n, self.p);
        let q = 1.0 - p;
        (
            n * p,
            n * p * q,
            (q - p) / (n * p * q).sqrt(),
            (1.0 - 6.0 * p * q) / (n * p * q),
        )
    }
}

/// The Bernoulli distribution.
#[derive(Clone, Copy, Debug)]
pub struct Bernoulli {
    /// The probability of success.
    pub p: f64,
}

impl DiscreteDist for Bernoulli {
    fn args_ok(&self) -> bool {
        (0.0..=1.0).contains(&self.p)
    }
    fn support(&self) -> (f64, f64) {
        (0.0, 1.0)
    }
    fn pmf0(&self, k: f64) -> f64 {
        Binom { n: 1.0, p: self.p }.pmf0(k)
    }
    fn logpmf0(&self, k: f64) -> f64 {
        Binom { n: 1.0, p: self.p }.logpmf0(k)
    }
    fn cdf0(&self, k: f64) -> f64 {
        Binom { n: 1.0, p: self.p }.cdf0(k)
    }
    fn sf0(&self, k: f64) -> f64 {
        Binom { n: 1.0, p: self.p }.sf0(k)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        Binom { n: 1.0, p: self.p }.stats0()
    }
}

/// The Poisson distribution.
#[derive(Clone, Copy, Debug)]
pub struct Poisson {
    /// The rate.
    pub mu: f64,
}

impl DiscreteDist for Poisson {
    fn args_ok(&self) -> bool {
        self.mu >= 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pmf0(&self, k: f64) -> f64 {
        self.logpmf0(k).exp()
    }
    fn logpmf0(&self, k: f64) -> f64 {
        sp::xlogy(k, self.mu) - sp::gammaln(k + 1.0) - self.mu
    }
    fn cdf0(&self, k: f64) -> f64 {
        sp::pdtr(k, self.mu)
    }
    fn sf0(&self, k: f64) -> f64 {
        sp::pdtrc(k, self.mu)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        (self.mu, self.mu, 1.0 / self.mu.sqrt(), 1.0 / self.mu)
    }
}

/// The geometric distribution (number of trials to the first success).
#[derive(Clone, Copy, Debug)]
pub struct Geom {
    /// The probability of success.
    pub p: f64,
}

impl DiscreteDist for Geom {
    fn args_ok(&self) -> bool {
        self.p > 0.0 && self.p <= 1.0
    }
    fn support(&self) -> (f64, f64) {
        (1.0, f64::INFINITY)
    }
    fn pmf0(&self, k: f64) -> f64 {
        (1.0 - self.p).powf(k - 1.0) * self.p
    }
    fn logpmf0(&self, k: f64) -> f64 {
        sp::xlog1py(k - 1.0, -self.p) + self.p.ln()
    }
    fn cdf0(&self, k: f64) -> f64 {
        -(k * (-self.p).ln_1p()).exp_m1()
    }
    fn sf0(&self, k: f64) -> f64 {
        (k * (-self.p).ln_1p()).exp()
    }
    fn ppf0(&self, q: f64) -> f64 {
        let vals = ((-q).ln_1p() / (-self.p).ln_1p()).ceil();
        let temp = self.cdf0(vals - 1.0);
        if vals > 1.0 && temp >= q {
            vals - 1.0
        } else {
            vals
        }
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let p = self.p;
        let q = 1.0 - p;
        (1.0 / p, q / (p * p), (2.0 - p) / q.sqrt(), 6.0 + p * p / q)
    }
}

/// The negative binomial distribution (failures before `n` successes).
#[derive(Clone, Copy, Debug)]
pub struct NBinom {
    /// The number of successes.
    pub n: f64,
    /// The probability of success.
    pub p: f64,
}

impl DiscreteDist for NBinom {
    fn args_ok(&self) -> bool {
        self.n > 0.0 && self.p > 0.0 && self.p <= 1.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pmf0(&self, k: f64) -> f64 {
        self.logpmf0(k).exp()
    }
    fn logpmf0(&self, k: f64) -> f64 {
        let (n, p) = (self.n, self.p);
        let coeff = sp::gammaln(n + k) - sp::gammaln(k + 1.0) - sp::gammaln(n);
        coeff + n * p.ln() + sp::xlog1py(k, -p)
    }
    fn cdf0(&self, k: f64) -> f64 {
        sp::nbdtr(k, self.n, self.p)
    }
    fn sf0(&self, k: f64) -> f64 {
        sp::nbdtrc(k, self.n, self.p)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let (n, p) = (self.n, self.p);
        let q = 1.0 - p;
        (
            n * q / p,
            n * q / (p * p),
            (2.0 - p) / (n * q).sqrt(),
            6.0 / n + p * p / (n * q),
        )
    }
}

/// The hypergeometric distribution: `n` of `M` objects are good, `big_n` are drawn.
#[derive(Clone, Copy, Debug)]
pub struct Hypergeom {
    /// The population size `M`.
    pub m: f64,
    /// The number of good objects `n`.
    pub n: f64,
    /// The number of draws `N`.
    pub big_n: f64,
}

impl DiscreteDist for Hypergeom {
    fn args_ok(&self) -> bool {
        self.m >= 0.0
            && self.n >= 0.0
            && self.big_n >= 0.0
            && self.n <= self.m
            && self.big_n <= self.m
            && self.m == self.m.floor()
            && self.n == self.n.floor()
            && self.big_n == self.big_n.floor()
    }
    fn support(&self) -> (f64, f64) {
        (
            (self.big_n - (self.m - self.n)).max(0.0),
            self.n.min(self.big_n),
        )
    }
    fn pmf0(&self, k: f64) -> f64 {
        self.logpmf0(k).exp()
    }
    fn logpmf0(&self, k: f64) -> f64 {
        let (total, good, draws) = (self.m, self.n, self.big_n);
        let bad = total - good;
        sp::betaln(good + 1.0, 1.0)
            + sp::betaln(bad + 1.0, 1.0)
            + sp::betaln(total - draws + 1.0, draws + 1.0)
            - sp::betaln(k + 1.0, good - k + 1.0)
            - sp::betaln(draws - k + 1.0, bad - draws + k + 1.0)
            - sp::betaln(total + 1.0, 1.0)
    }
    fn cdf0(&self, k: f64) -> f64 {
        let (a, _) = self.support();
        let mut total = 0.0;
        let mut j = a;
        while j <= k {
            total += self.pmf0(j);
            j += 1.0;
        }
        total.min(1.0)
    }
    fn sf0(&self, k: f64) -> f64 {
        let (_, b) = self.support();
        let mut total = 0.0;
        let mut j = b;
        while j > k {
            total += self.pmf0(j);
            j -= 1.0;
        }
        total.min(1.0)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let (m, n, big_n) = (self.m, self.n, self.big_n);
        let mean = big_n * n / m;
        let var = big_n * n * (m - n) * (m - big_n) / (m * m * (m - 1.0));
        let skew = (m - 2.0 * n) * (m - 1.0).sqrt() * (m - 2.0 * big_n)
            / ((m - 2.0) * (big_n * n * (m - n) * (m - big_n)).sqrt());
        let mut g2 = m * (m + 1.0) - 6.0 * big_n * (m - big_n) - 6.0 * n * (m - n);
        g2 *= (m - 1.0) * m * m;
        g2 += 6.0 * n * big_n * (m - big_n) * (m - n) * (5.0 * m - 6.0);
        g2 /= n * big_n * (m - n) * (m - big_n) * (m - 2.0) * (m - 3.0);
        (mean, var, skew, g2)
    }
}

/// The discrete uniform distribution on `low..high` (`high` excluded).
#[derive(Clone, Copy, Debug)]
pub struct Randint {
    /// The lowest value.
    pub low: f64,
    /// One more than the highest value.
    pub high: f64,
}

impl DiscreteDist for Randint {
    fn args_ok(&self) -> bool {
        self.high > self.low
    }
    fn support(&self) -> (f64, f64) {
        (self.low, self.high - 1.0)
    }
    fn pmf0(&self, _k: f64) -> f64 {
        1.0 / (self.high - self.low)
    }
    fn cdf0(&self, k: f64) -> f64 {
        (k - self.low + 1.0) / (self.high - self.low)
    }
    fn ppf0(&self, q: f64) -> f64 {
        (q * (self.high - self.low) + self.low).ceil() - 1.0
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let d = self.high - self.low;
        let mean = (self.high + self.low - 1.0) / 2.0;
        let var = (d * d - 1.0) / 12.0;
        (mean, var, 0.0, -6.0 * (d * d + 1.0) / (5.0 * (d * d - 1.0)))
    }
}

/// `sum_{j = start..=k} pmf(j)`, for the distributions whose distribution function SciPy also sums.
pub(super) fn cumulative<D: DiscreteDist + ?Sized>(d: &D, k: f64) -> f64 {
    let (a, _) = d.support();
    if k < a {
        return 0.0;
    }
    let mut total = 0.0;
    let mut j = a;
    while j <= k {
        total += d.pmf0(j);
        j += 1.0;
    }
    total.min(1.0)
}

/// The mean, variance, skewness and excess kurtosis from the raw moments `m1..m4`.
pub(super) fn from_raw(m1: f64, m2: f64, m3: f64, m4: f64) -> (f64, f64, f64, f64) {
    let var = m2 - m1 * m1;
    let mu3 = m3 - 3.0 * m1 * m2 + 2.0 * m1.powi(3);
    let mu4 = m4 - 4.0 * m1 * m3 + 6.0 * m1 * m1 * m2 - 3.0 * m1.powi(4);
    (m1, var, mu3 / var.powf(1.5), mu4 / (var * var) - 3.0)
}

/// The logarithmic series distribution.
#[derive(Clone, Copy, Debug)]
pub struct Logser {
    /// The shape, in `(0, 1)`.
    pub p: f64,
}

impl DiscreteDist for Logser {
    fn args_ok(&self) -> bool {
        self.p > 0.0 && self.p < 1.0
    }
    fn support(&self) -> (f64, f64) {
        (1.0, f64::INFINITY)
    }
    fn pmf0(&self, k: f64) -> f64 {
        -self.p.powf(k) / (k * (-self.p).ln_1p())
    }
    fn cdf0(&self, k: f64) -> f64 {
        cumulative(self, k)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let p = self.p;
        let r = (-p).ln_1p();
        let mu = p / ((p - 1.0) * r);
        let mu2p = -p / r / (p - 1.0).powi(2);
        let var = mu2p - mu * mu;
        let mu3p = -p / r * (1.0 + p) / (1.0 - p).powi(3);
        let mu3 = mu3p - 3.0 * mu * mu2p + 2.0 * mu.powi(3);
        let mu4p = -p / r
            * (1.0 / (p - 1.0).powi(2) - 6.0 * p / (p - 1.0).powi(3)
                + 6.0 * p * p / (p - 1.0).powi(4));
        let mu4 = mu4p - 4.0 * mu * mu3p + 6.0 * mu * mu * mu2p - 3.0 * mu.powi(4);
        (mu, var, mu3 / var.powf(1.5), mu4 / (var * var) - 3.0)
    }
}

/// The Planck (discrete exponential) distribution.
#[derive(Clone, Copy, Debug)]
pub struct Planck {
    /// The rate.
    pub lambda: f64,
}

impl DiscreteDist for Planck {
    fn args_ok(&self) -> bool {
        self.lambda > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pmf0(&self, k: f64) -> f64 {
        -(-self.lambda).exp_m1() * (-self.lambda * k).exp()
    }
    fn cdf0(&self, k: f64) -> f64 {
        -(-self.lambda * (k + 1.0)).exp_m1()
    }
    fn sf0(&self, k: f64) -> f64 {
        (-self.lambda * (k + 1.0)).exp()
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let l = self.lambda;
        (
            1.0 / l.exp_m1(),
            (-l).exp() / (-l).exp_m1().powi(2),
            2.0 * (l / 2.0).cosh(),
            4.0 + 2.0 * l.cosh(),
        )
    }
}

/// The beta-binomial distribution.
#[derive(Clone, Copy, Debug)]
pub struct BetaBinom {
    /// The number of trials.
    pub n: f64,
    /// The first shape.
    pub a: f64,
    /// The second shape.
    pub b: f64,
}

impl DiscreteDist for BetaBinom {
    fn args_ok(&self) -> bool {
        self.n >= 0.0 && self.n == self.n.floor() && self.a > 0.0 && self.b > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, self.n)
    }
    fn pmf0(&self, k: f64) -> f64 {
        let n = self.n;
        sp::comb(n, k, false)
            * (sp::betaln(k + self.a, n - k + self.b) - sp::betaln(self.a, self.b)).exp()
    }
    fn cdf0(&self, k: f64) -> f64 {
        cumulative(self, k.min(self.n))
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let (mut m1, mut m2, mut m3, mut m4) = (0.0, 0.0, 0.0, 0.0);
        let mut k = 0.0;
        while k <= self.n {
            let p = self.pmf0(k);
            m1 += p * k;
            m2 += p * k * k;
            m3 += p * k.powi(3);
            m4 += p * k.powi(4);
            k += 1.0;
        }
        from_raw(m1, m2, m3, m4)
    }
}

/// The Zipf distribution with exponent `a > 1`.
#[derive(Clone, Copy, Debug)]
pub struct Zipf {
    /// The exponent.
    pub a: f64,
}

impl DiscreteDist for Zipf {
    fn args_ok(&self) -> bool {
        self.a > 1.0
    }
    fn support(&self) -> (f64, f64) {
        (1.0, f64::INFINITY)
    }
    fn pmf0(&self, k: f64) -> f64 {
        k.powf(-self.a) / sp::zeta(self.a)
    }
    fn cdf0(&self, k: f64) -> f64 {
        cumulative(self, k)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let a = self.a;
        let z = sp::zeta(a);
        let m = |n: f64| {
            if a > n + 1.0 {
                sp::zeta(a - n) / z
            } else {
                f64::INFINITY
            }
        };
        let (m1, m2, m3, m4) = (m(1.0), m(2.0), m(3.0), m(4.0));
        if m4.is_finite() {
            from_raw(m1, m2, m3, m4)
        } else if m3.is_finite() {
            (m1, m2 - m1 * m1, from_raw(m1, m2, m3, 0.0).2, f64::NAN)
        } else if m2.is_finite() {
            (m1, m2 - m1 * m1, f64::NAN, f64::NAN)
        } else {
            (m1, f64::NAN, f64::NAN, f64::NAN)
        }
    }
}
