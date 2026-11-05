//! More discrete distributions of `scipy.stats`: `dlaplace`, `boltzmann`, `yulesimon`, `zipfian`, `skellam` and `poisson_binom`.

#![allow(clippy::cast_precision_loss)]

use super::discrete::{DiscreteDist, cumulative, from_raw};
use crate::special as sp;

/// The mean, variance, skewness and excess kurtosis by summing the mass function over a finite support.
fn sum_stats<D: DiscreteDist>(d: &D) -> (f64, f64, f64, f64) {
    let (a, b) = d.support();
    let mut m = [0.0; 4];
    let mut k = a;
    while k <= b {
        let p = d.pmf0(k);
        for (j, mj) in m.iter_mut().enumerate() {
            *mj += k.powi(j as i32 + 1) * p;
        }
        k += 1.0;
    }
    from_raw(m[0], m[1], m[2], m[3])
}

/// `scipy.stats.dlaplace(a)`: the discrete Laplace distribution.
#[derive(Clone, Copy, Debug)]
pub struct DLaplace {
    /// The shape.
    pub a: f64,
}

impl DiscreteDist for DLaplace {
    fn args_ok(&self) -> bool {
        self.a > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (f64::NEG_INFINITY, f64::INFINITY)
    }
    fn pmf0(&self, k: f64) -> f64 {
        (self.a / 2.0).tanh() * (-self.a * k.abs()).exp()
    }
    fn cdf0(&self, k: f64) -> f64 {
        let e = (-self.a).exp();
        if k >= 0.0 {
            1.0 - (-self.a * (k + 1.0)).exp() / (1.0 + e)
        } else {
            (self.a * k).exp() / (1.0 + e)
        }
    }
    fn sf0(&self, k: f64) -> f64 {
        let e = (-self.a).exp();
        if k >= 0.0 {
            (-self.a * (k + 1.0)).exp() / (1.0 + e)
        } else {
            1.0 - (self.a * k).exp() / (1.0 + e)
        }
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let ea = (-self.a).exp();
        let mu2 = 2.0 * ea / (1.0 - ea).powi(2);
        let mu4 = 2.0 * ea * (1.0 + 4.0 * ea + ea * ea) / (1.0 - ea).powi(4);
        // SciPy returns the plain ratio here, not the excess
        (0.0, mu2, 0.0, mu4 / (mu2 * mu2))
    }
}

/// `scipy.stats.boltzmann(lambda, N)`: the truncated discrete exponential on `0..N`.
#[derive(Clone, Copy, Debug)]
pub struct Boltzmann {
    /// The rate.
    pub lambda: f64,
    /// The number of values.
    pub n: f64,
}

impl DiscreteDist for Boltzmann {
    fn args_ok(&self) -> bool {
        self.lambda > 0.0 && self.n > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, self.n - 1.0)
    }
    fn pmf0(&self, k: f64) -> f64 {
        -(-self.lambda).exp_m1() * (-self.lambda * k).exp() / -(-self.lambda * self.n).exp_m1()
    }
    fn cdf0(&self, k: f64) -> f64 {
        (-(-self.lambda * (k + 1.0)).exp_m1()) / -(-self.lambda * self.n).exp_m1()
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        sum_stats(self)
    }
}

/// `scipy.stats.yulesimon(alpha)`: the Yule-Simon distribution on `1, 2, ...`.
#[derive(Clone, Copy, Debug)]
pub struct YuleSimon {
    /// The shape.
    pub alpha: f64,
}

impl DiscreteDist for YuleSimon {
    fn args_ok(&self) -> bool {
        self.alpha > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (1.0, f64::INFINITY)
    }
    fn pmf0(&self, k: f64) -> f64 {
        self.alpha * sp::beta(k, self.alpha + 1.0)
    }
    fn cdf0(&self, k: f64) -> f64 {
        1.0 - k * sp::beta(k, self.alpha + 1.0)
    }
    fn sf0(&self, k: f64) -> f64 {
        k * sp::beta(k, self.alpha + 1.0)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let a = self.alpha;
        let mean = if a > 1.0 {
            a / (a - 1.0)
        } else {
            f64::INFINITY
        };
        let mut mu2 = if a > 2.0 {
            a * a / ((a - 2.0) * (a - 1.0).powi(2))
        } else {
            f64::INFINITY
        };
        if a <= 1.0 {
            mu2 = f64::NAN;
        }
        let mut g1 = if a > 3.0 {
            (a - 2.0).sqrt() * (a + 1.0).powi(2) / (a * (a - 3.0))
        } else {
            f64::INFINITY
        };
        let mut g2 = if a > 4.0 {
            (a + 3.0) + (11.0 * a.powi(3) - 49.0 * a - 22.0) / (a * (a - 4.0) * (a - 3.0))
        } else {
            f64::INFINITY
        };
        if a <= 2.0 {
            g1 = f64::NAN;
            g2 = f64::NAN;
        }
        (mean, mu2, g1, g2)
    }
}

/// `scipy.stats.zipfian(a, n)`: the Zipf distribution truncated to `1..=n`.
#[derive(Clone, Copy, Debug)]
pub struct Zipfian {
    /// The exponent.
    pub a: f64,
    /// The number of values.
    pub n: f64,
}

impl Zipfian {
    fn harmonic(&self) -> f64 {
        (1..=self.n as u64).map(|k| (k as f64).powf(-self.a)).sum()
    }
}

impl DiscreteDist for Zipfian {
    fn args_ok(&self) -> bool {
        self.a >= 0.0 && self.n >= 1.0
    }
    fn support(&self) -> (f64, f64) {
        (1.0, self.n)
    }
    fn pmf0(&self, k: f64) -> f64 {
        k.powf(-self.a) / self.harmonic()
    }
    fn cdf0(&self, k: f64) -> f64 {
        cumulative(self, k)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        sum_stats(self)
    }
}

/// `scipy.stats.skellam(mu1, mu2)`: the difference of two Poisson variables.
#[derive(Clone, Copy, Debug)]
pub struct Skellam {
    /// The first mean.
    pub mu1: f64,
    /// The second mean.
    pub mu2: f64,
}

impl Skellam {
    fn tail_sum(&self, start: f64, step: f64) -> f64 {
        let (mut total, mut k) = (0.0, start);
        for _ in 0..200_000 {
            let p = self.pmf0(k);
            total += p;
            if p < 1e-20 * total.max(1e-300) && (k - (self.mu1 - self.mu2)) * step > 0.0 {
                break;
            }
            k += step;
        }
        total
    }
}

impl DiscreteDist for Skellam {
    fn args_ok(&self) -> bool {
        self.mu1 >= 0.0 && self.mu2 >= 0.0
    }
    fn support(&self) -> (f64, f64) {
        (f64::NEG_INFINITY, f64::INFINITY)
    }
    fn pmf0(&self, k: f64) -> f64 {
        let (m1, m2) = (self.mu1, self.mu2);
        (-(m1 + m2) + 0.5 * k * (m1 / m2).ln()).exp() * sp::iv(k.abs(), 2.0 * (m1 * m2).sqrt())
    }
    fn cdf0(&self, k: f64) -> f64 {
        if k <= self.mu1 - self.mu2 {
            self.tail_sum(k, -1.0).min(1.0)
        } else {
            (1.0 - self.tail_sum(k + 1.0, 1.0)).max(0.0)
        }
    }
    fn sf0(&self, k: f64) -> f64 {
        if k <= self.mu1 - self.mu2 {
            (1.0 - self.tail_sum(k, -1.0)).max(0.0)
        } else {
            self.tail_sum(k + 1.0, 1.0).min(1.0)
        }
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let s = self.mu1 + self.mu2;
        (
            self.mu1 - self.mu2,
            s,
            (self.mu1 - self.mu2) / s.powf(1.5),
            1.0 / s,
        )
    }
}

/// `scipy.stats.poisson_binom(p)`: the number of successes among independent trials with probabilities `p`.
#[derive(Clone, Debug)]
pub struct PoissonBinom {
    /// The success probabilities.
    pub p: Vec<f64>,
}

impl PoissonBinom {
    fn pmf_all(&self) -> Vec<f64> {
        let mut dp = vec![1.0];
        for &pi in &self.p {
            let mut next = vec![0.0; dp.len() + 1];
            for (k, v) in dp.iter().enumerate() {
                next[k] += v * (1.0 - pi);
                next[k + 1] += v * pi;
            }
            dp = next;
        }
        dp
    }
}

impl DiscreteDist for PoissonBinom {
    fn args_ok(&self) -> bool {
        self.p.iter().all(|v| (0.0..=1.0).contains(v))
    }
    fn support(&self) -> (f64, f64) {
        (0.0, self.p.len() as f64)
    }
    fn pmf0(&self, k: f64) -> f64 {
        if k < 0.0 || k > self.p.len() as f64 {
            0.0
        } else {
            self.pmf_all()[k as usize]
        }
    }
    fn cdf0(&self, k: f64) -> f64 {
        if k < 0.0 {
            return 0.0;
        }
        let all = self.pmf_all();
        all[..=(k as usize).min(all.len() - 1)]
            .iter()
            .sum::<f64>()
            .min(1.0)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let mean: f64 = self.p.iter().sum();
        let var: f64 = self.p.iter().map(|p| p * (1.0 - p)).sum();
        let m3: f64 = self.p.iter().map(|p| p * (1.0 - p) * (1.0 - 2.0 * p)).sum();
        let m4: f64 = self
            .p
            .iter()
            .map(|p| p * (1.0 - p) * (1.0 - 6.0 * p * (1.0 - p)))
            .sum();
        (mean, var, m3 / var.powf(1.5), m4 / (var * var))
    }
}

/// `scipy.stats.betanbinom(n, a, b)`: the beta-negative-binomial distribution on `0, 1, ...`.
#[derive(Clone, Copy, Debug)]
pub struct BetaNegBinom {
    /// The (integer) number of successes.
    pub n: f64,
    /// The first beta shape.
    pub a: f64,
    /// The second beta shape.
    pub b: f64,
}

impl DiscreteDist for BetaNegBinom {
    fn args_ok(&self) -> bool {
        self.n >= 0.0 && self.n == self.n.floor() && self.a > 0.0 && self.b > 0.0
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn pmf0(&self, k: f64) -> f64 {
        self.logpmf0(k).exp()
    }
    fn logpmf0(&self, k: f64) -> f64 {
        let (n, a, b) = (self.n, self.a, self.b);
        -(n + k).ln() - sp::betaln(n, k + 1.0) + sp::betaln(a + n, b + k) - sp::betaln(a, b)
    }
    fn cdf0(&self, k: f64) -> f64 {
        cumulative(self, k)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let (n, a, b) = (self.n, self.a, self.b);
        let mu = if a > 1.0 {
            n * b / (a - 1.0)
        } else {
            f64::INFINITY
        };
        let var = if a > 2.0 {
            n * b * (n + a - 1.0) * (a + b - 1.0) / ((a - 2.0) * (a - 1.0).powi(2))
        } else {
            f64::INFINITY
        };
        let g1 = if a > 3.0 {
            (2.0 * n + a - 1.0) * (2.0 * b + a - 1.0)
                / (a - 3.0)
                / (n * b * (n + a - 1.0) * (b + a - 1.0) / (a - 2.0)).sqrt()
        } else {
            f64::INFINITY
        };
        let g2 = if a > 4.0 {
            let term_2 = (a - 1.0).powi(2) * (a * a + a * (6.0 * b - 1.0) + 6.0 * (b - 1.0) * b)
                + 3.0
                    * n
                    * n
                    * ((a + 5.0) * b * b + (a + 5.0) * (a - 1.0) * b + 2.0 * (a - 1.0).powi(2))
                + 3.0
                    * (a - 1.0)
                    * n
                    * ((a + 5.0) * b * b + (a + 5.0) * (a - 1.0) * b + 2.0 * (a - 1.0).powi(2));
            let denominator = (a - 4.0) * (a - 3.0) * b * n * (a + b - 1.0) * (a + n - 1.0);
            (a - 2.0) * term_2 / denominator - 3.0
        } else {
            f64::INFINITY
        };
        (mu, var, g1, g2)
    }
}

/// `scipy.stats.nhypergeom(M, n, r)`: the negative hypergeometric distribution (failures before the `r`-th success).
#[derive(Clone, Copy, Debug)]
pub struct NHypergeom {
    /// The population size.
    pub big_m: f64,
    /// The number of successes in the population... of the type being counted before `r`.
    pub n: f64,
    /// The number of draws of the other type to stop at.
    pub r: f64,
}

impl DiscreteDist for NHypergeom {
    fn args_ok(&self) -> bool {
        let (m, n, r) = (self.big_m, self.n, self.r);
        n >= 0.0 && n <= m && r >= 0.0 && r <= m - n && [m, n, r].iter().all(|v| *v == v.floor())
    }
    fn support(&self) -> (f64, f64) {
        (0.0, self.n)
    }
    fn pmf0(&self, k: f64) -> f64 {
        self.logpmf0(k).exp()
    }
    fn logpmf0(&self, k: f64) -> f64 {
        let (m, n, r) = (self.big_m, self.n, self.r);
        if r == 0.0 && k == 0.0 {
            return 0.0;
        }
        -sp::betaln(k + 1.0, r) + sp::betaln(k + r, 1.0) - sp::betaln(n - k + 1.0, m - r - n + 1.0)
            + sp::betaln(m - r - k + 1.0, 1.0)
            + sp::betaln(n + 1.0, m - n + 1.0)
            - sp::betaln(m + 1.0, 1.0)
    }
    fn cdf0(&self, k: f64) -> f64 {
        cumulative(self, k)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let (m, n, r) = (self.big_m, self.n, self.r);
        let mu = r * n / (m - n + 1.0);
        let var = r * (m + 1.0) * n / ((m - n + 1.0) * (m - n + 2.0)) * (1.0 - r / (m - n + 1.0));
        // SciPy leaves the higher moments to the generic sums over the support
        let (_, _, g1, g2) = sum_stats(self);
        (mu, var, g1, g2)
    }
}
