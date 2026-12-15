//! `numpy.random.RandomState`: the legacy generator (Mersenne Twister), with the algorithms NumPy 1.16 had.

use super::bitgen::{BitGenerator, MT19937};
use super::bounded::interval;
use super::dist;
use super::generator::{RandomInt, bounded_ints, count, kahan_sum, normalized_cdf};
use crate::error::{NumError, Result};
use crate::ndarray::NdArray;

/// `numpy.random.RandomState`.
#[derive(Clone, Debug)]
pub struct RandomState {
    bitgen: MT19937,
    gauss: Option<f64>,
}

fn fill<T>(shape: &[usize], mut f: impl FnMut() -> T) -> NdArray<T> {
    let data: Vec<T> = (0..count(shape)).map(|_| f()).collect();
    NdArray::from_vec(data, shape).unwrap_or_else(|_| unreachable!("sizes agree"))
}

fn check(ok: bool, message: &str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(NumError::value(message))
    }
}

impl RandomState {
    /// `RandomState(seed)` with an integer seed in `[0, 2**32)`.
    ///
    /// # Errors
    /// `ValueError` if the seed is out of range.
    pub fn new(seed: u64) -> Result<Self> {
        Ok(Self {
            bitgen: MT19937::legacy_seed(seed)?,
            gauss: None,
        })
    }

    /// `RandomState(array)` with an array of seeds in `[0, 2**32)`.
    ///
    /// # Errors
    /// `ValueError` for an empty array.
    pub fn from_array(seed: &[u32]) -> Result<Self> {
        Ok(Self {
            bitgen: MT19937::legacy_seed_array(seed)?,
            gauss: None,
        })
    }

    /// `get_state()`: the key, the position, whether a Gaussian is cached and the cached value.
    #[must_use]
    pub fn get_state(&self) -> (Vec<u32>, usize, bool, f64) {
        let (key, pos) = self.bitgen.state();
        (
            key.to_vec(),
            pos,
            self.gauss.is_some(),
            self.gauss.unwrap_or(0.0),
        )
    }

    /// `set_state(state)`.
    ///
    /// # Errors
    /// `ValueError` for a key that is not 624 words.
    pub fn set_state(
        &mut self,
        key: &[u32],
        pos: usize,
        has_gauss: bool,
        cached_gaussian: f64,
    ) -> Result<()> {
        self.bitgen.set_state(key, pos)?;
        self.gauss = has_gauss.then_some(cached_gaussian);
        Ok(())
    }

    /// `seed(seed)`.
    ///
    /// # Errors
    /// `ValueError` if the seed is out of range.
    pub fn seed(&mut self, seed: u64) -> Result<()> {
        *self = Self::new(seed)?;
        Ok(())
    }

    /// `random_sample(size)` (also `random` and `rand`).
    pub fn random_sample(&mut self, shape: &[usize]) -> NdArray<f64> {
        fill(shape, || self.bitgen.next_double())
    }

    /// `standard_normal(size)` (also `randn`): the polar method, two values per pair of draws.
    pub fn standard_normal(&mut self, shape: &[usize]) -> NdArray<f64> {
        fill(shape, || {
            dist::legacy_gauss(&mut self.bitgen, &mut self.gauss)
        })
    }

    /// `normal(loc, scale, size)`.
    ///
    /// # Errors
    /// `ValueError` for a negative scale.
    pub fn normal(&mut self, loc: f64, scale: f64, shape: &[usize]) -> Result<NdArray<f64>> {
        check(scale >= 0.0, "scale < 0")?;
        Ok(fill(shape, || {
            loc + scale * dist::legacy_gauss(&mut self.bitgen, &mut self.gauss)
        }))
    }

    /// `uniform(low, high, size)`.
    ///
    /// # Errors
    /// `OverflowError` if `high - low` is not finite.
    pub fn uniform(&mut self, low: f64, high: f64, shape: &[usize]) -> Result<NdArray<f64>> {
        let range = high - low;
        if !range.is_finite() {
            return Err(NumError::new(
                crate::error::ErrorKind::Overflow,
                "Range exceeds valid bounds",
            ));
        }
        Ok(fill(shape, || low + range * self.bitgen.next_double()))
    }

    /// `randint(low, high, size, dtype)`.
    ///
    /// # Errors
    /// `ValueError` for bounds outside the type or `low >= high`.
    pub fn randint<T: RandomInt>(
        &mut self,
        low: i128,
        high: i128,
        shape: &[usize],
    ) -> Result<NdArray<T>> {
        bounded_ints(&mut self.bitgen, low, high, shape, false, true)
    }

    /// `standard_exponential(size)`.
    pub fn standard_exponential(&mut self, shape: &[usize]) -> NdArray<f64> {
        fill(shape, || {
            dist::legacy_standard_exponential(&mut self.bitgen)
        })
    }

    /// `exponential(scale, size)`.
    ///
    /// # Errors
    /// `ValueError` for a negative scale.
    pub fn exponential(&mut self, scale: f64, shape: &[usize]) -> Result<NdArray<f64>> {
        check(scale >= 0.0, "scale < 0")?;
        Ok(fill(shape, || {
            scale * dist::legacy_standard_exponential(&mut self.bitgen)
        }))
    }

    /// `standard_gamma(shape, size)`.
    ///
    /// # Errors
    /// `ValueError` for a negative shape.
    pub fn standard_gamma(&mut self, k: f64, shape: &[usize]) -> Result<NdArray<f64>> {
        check(k >= 0.0, "shape < 0")?;
        Ok(fill(shape, || {
            dist::legacy_standard_gamma(&mut self.bitgen, &mut self.gauss, k)
        }))
    }

    /// `gamma(shape, scale, size)`.
    ///
    /// # Errors
    /// `ValueError` for a negative shape or scale.
    pub fn gamma(&mut self, k: f64, scale: f64, shape: &[usize]) -> Result<NdArray<f64>> {
        check(k >= 0.0, "shape < 0")?;
        check(scale >= 0.0, "scale < 0")?;
        Ok(fill(shape, || {
            scale * dist::legacy_standard_gamma(&mut self.bitgen, &mut self.gauss, k)
        }))
    }

    /// `chisquare(df, size)`.
    ///
    /// # Errors
    /// `ValueError` unless `df` is positive.
    pub fn chisquare(&mut self, df: f64, shape: &[usize]) -> Result<NdArray<f64>> {
        check(df > 0.0, "df <= 0")?;
        Ok(fill(shape, || {
            2.0 * dist::legacy_standard_gamma(&mut self.bitgen, &mut self.gauss, df / 2.0)
        }))
    }

    /// `standard_cauchy(size)`.
    pub fn standard_cauchy(&mut self, shape: &[usize]) -> NdArray<f64> {
        fill(shape, || {
            let a = dist::legacy_gauss(&mut self.bitgen, &mut self.gauss);
            let b = dist::legacy_gauss(&mut self.bitgen, &mut self.gauss);
            a / b
        })
    }

    /// `lognormal(mean, sigma, size)`.
    ///
    /// # Errors
    /// `ValueError` for a negative sigma.
    pub fn lognormal(&mut self, mean: f64, sigma: f64, shape: &[usize]) -> Result<NdArray<f64>> {
        check(sigma >= 0.0, "sigma < 0")?;
        Ok(fill(shape, || {
            (mean + sigma * dist::legacy_gauss(&mut self.bitgen, &mut self.gauss)).exp()
        }))
    }

    /// `pareto(a, size)`.
    ///
    /// # Errors
    /// `ValueError` unless `a` is positive.
    pub fn pareto(&mut self, a: f64, shape: &[usize]) -> Result<NdArray<f64>> {
        check(a > 0.0, "a <= 0")?;
        Ok(fill(shape, || {
            (dist::legacy_standard_exponential(&mut self.bitgen) / a).exp() - 1.0
        }))
    }

    /// `weibull(a, size)`.
    ///
    /// # Errors
    /// `ValueError` for a negative `a`.
    pub fn weibull(&mut self, a: f64, shape: &[usize]) -> Result<NdArray<f64>> {
        check(a >= 0.0, "a < 0")?;
        Ok(fill(shape, || {
            if a == 0.0 {
                0.0
            } else {
                dist::legacy_standard_exponential(&mut self.bitgen).powf(1.0 / a)
            }
        }))
    }

    /// `power(a, size)`.
    ///
    /// # Errors
    /// `ValueError` unless `a` is positive.
    pub fn power(&mut self, a: f64, shape: &[usize]) -> Result<NdArray<f64>> {
        check(a > 0.0, "a <= 0")?;
        Ok(fill(shape, || {
            (1.0 - (-dist::legacy_standard_exponential(&mut self.bitgen)).exp()).powf(1.0 / a)
        }))
    }

    /// `poisson(lam, size)`.
    ///
    /// # Errors
    /// `ValueError` for a negative or too large `lam`.
    pub fn poisson(&mut self, lam: f64, shape: &[usize]) -> Result<NdArray<i64>> {
        check(lam >= 0.0, "lam < 0 or lam is NaN")?;
        check(lam <= 9.223_372_006_484_771e18, "lam value too large")?;
        Ok(fill(shape, || dist::poisson(&mut self.bitgen, lam)))
    }

    /// `random_integers(low, high, size)`: `randint(low, high + 1)`.
    ///
    /// # Errors
    /// `ValueError` for bounds outside `int64` or `low > high`.
    pub fn random_integers(
        &mut self,
        low: i128,
        high: i128,
        shape: &[usize],
    ) -> Result<NdArray<i64>> {
        self.randint::<i64>(low, high + 1, shape)
    }

    /// `beta(a, b, size)`.
    ///
    /// # Errors
    /// `ValueError` unless both are positive.
    pub fn beta(&mut self, a: f64, b: f64, shape: &[usize]) -> Result<NdArray<f64>> {
        check(a > 0.0, "a <= 0")?;
        check(b > 0.0, "b <= 0")?;
        Ok(fill(shape, || {
            dist::legacy_beta(&mut self.bitgen, &mut self.gauss, a, b)
        }))
    }

    /// `f(dfnum, dfden, size)`.
    ///
    /// # Errors
    /// `ValueError` unless both are positive.
    pub fn f(&mut self, dfnum: f64, dfden: f64, shape: &[usize]) -> Result<NdArray<f64>> {
        check(dfnum > 0.0, "dfnum <= 0")?;
        check(dfden > 0.0, "dfden <= 0")?;
        Ok(fill(shape, || {
            let top = dist::legacy_chisquare(&mut self.bitgen, &mut self.gauss, dfnum) * dfden;
            let bottom = dist::legacy_chisquare(&mut self.bitgen, &mut self.gauss, dfden) * dfnum;
            top / bottom
        }))
    }

    /// `standard_t(df, size)`.
    ///
    /// # Errors
    /// `ValueError` unless `df` is positive.
    pub fn standard_t(&mut self, df: f64, shape: &[usize]) -> Result<NdArray<f64>> {
        check(df > 0.0, "df <= 0")?;
        Ok(fill(shape, || {
            let num = dist::legacy_gauss(&mut self.bitgen, &mut self.gauss);
            let denom = dist::legacy_standard_gamma(&mut self.bitgen, &mut self.gauss, df / 2.0);
            (df / 2.0).sqrt() * num / denom.sqrt()
        }))
    }

    /// `laplace(loc, scale, size)`.
    ///
    /// # Errors
    /// `ValueError` for a negative scale.
    pub fn laplace(&mut self, loc: f64, scale: f64, shape: &[usize]) -> Result<NdArray<f64>> {
        check(scale >= 0.0, "scale < 0")?;
        Ok(fill(shape, || {
            loop {
                let u = self.bitgen.next_double();
                if u > 0.0 {
                    let lo = u + u;
                    let hi = 2.0 - u - u;
                    let sign = if u >= 0.5 { -1.0 } else { 1.0 };
                    break loc + sign * scale * (if lo < hi { lo } else { hi }).ln();
                }
            }
        }))
    }

    /// `gumbel(loc, scale, size)`.
    ///
    /// # Errors
    /// `ValueError` for a negative scale.
    pub fn gumbel(&mut self, loc: f64, scale: f64, shape: &[usize]) -> Result<NdArray<f64>> {
        check(scale >= 0.0, "scale < 0")?;
        Ok(fill(shape, || {
            loop {
                let u = 1.0 - self.bitgen.next_double();
                if u < 1.0 {
                    break loc - scale * (-u.ln()).ln();
                }
            }
        }))
    }

    /// `logistic(loc, scale, size)`.
    ///
    /// # Errors
    /// `ValueError` for a negative scale.
    pub fn logistic(&mut self, loc: f64, scale: f64, shape: &[usize]) -> Result<NdArray<f64>> {
        check(scale >= 0.0, "scale < 0")?;
        Ok(fill(shape, || {
            loop {
                let u = self.bitgen.next_double();
                if u > 0.0 {
                    break loc + scale * (u / (1.0 - u)).ln();
                }
            }
        }))
    }

    /// `rayleigh(scale, size)`.
    ///
    /// # Errors
    /// `ValueError` for a negative scale.
    pub fn rayleigh(&mut self, scale: f64, shape: &[usize]) -> Result<NdArray<f64>> {
        check(scale >= 0.0, "scale < 0")?;
        Ok(fill(shape, || {
            scale * (-2.0 * (-self.bitgen.next_double()).ln_1p()).sqrt()
        }))
    }

    /// `negative_binomial(n, p, size)`.
    ///
    /// # Errors
    /// `ValueError` unless `n > 0` and `0 < p <= 1`.
    pub fn negative_binomial(&mut self, n: f64, p: f64, shape: &[usize]) -> Result<NdArray<i64>> {
        check(n > 0.0, "n <= 0")?;
        check(p > 0.0, "p <= 0, p is NaN")?;
        check(p <= 1.0, "p > 1")?;
        Ok(fill(shape, || {
            let y =
                (1.0 - p) / p * dist::legacy_standard_gamma(&mut self.bitgen, &mut self.gauss, n);
            dist::poisson(&mut self.bitgen, y)
        }))
    }

    /// `noncentral_chisquare(df, nonc, size)`.
    ///
    /// # Errors
    /// `ValueError` unless `df > 0` and `nonc >= 0`.
    pub fn noncentral_chisquare(
        &mut self,
        df: f64,
        nonc: f64,
        shape: &[usize],
    ) -> Result<NdArray<f64>> {
        check(df > 0.0, "df <= 0")?;
        check(nonc >= 0.0, "nonc < 0")?;
        Ok(fill(shape, || {
            dist::legacy_noncentral_chisquare(&mut self.bitgen, &mut self.gauss, df, nonc)
        }))
    }

    /// `noncentral_f(dfnum, dfden, nonc, size)`.
    ///
    /// # Errors
    /// `ValueError` unless `dfnum > 1`... `dfnum > 0`, `dfden > 0` and `nonc >= 0`.
    pub fn noncentral_f(
        &mut self,
        dfnum: f64,
        dfden: f64,
        nonc: f64,
        shape: &[usize],
    ) -> Result<NdArray<f64>> {
        check(dfnum > 0.0, "dfnum <= 0")?;
        check(dfden > 0.0, "dfden <= 0")?;
        check(nonc >= 0.0, "nonc < 0")?;
        Ok(fill(shape, || {
            let t =
                dist::legacy_noncentral_chisquare(&mut self.bitgen, &mut self.gauss, dfnum, nonc)
                    * dfden;
            t / (dist::legacy_chisquare(&mut self.bitgen, &mut self.gauss, dfden) * dfnum)
        }))
    }

    /// `binomial(n, p, size)` (with the original BTPE).
    ///
    /// # Errors
    /// `ValueError` for `n < 0` or `p` outside `[0, 1]`.
    pub fn binomial(&mut self, n: i64, p: f64, shape: &[usize]) -> Result<NdArray<i64>> {
        check(n >= 0, "n < 0")?;
        check((0.0..=1.0).contains(&p), "p < 0, p > 1 or p is NaN")?;
        let mut setup = dist::BinomialSetup::default();
        Ok(fill(shape, || {
            if n == 0 || p == 0.0 {
                0
            } else {
                dist::legacy_binomial(&mut self.bitgen, p, n, &mut setup)
            }
        }))
    }

    /// `hypergeometric(ngood, nbad, nsample, size)`.
    ///
    /// # Errors
    /// `ValueError` for negative counts or `nsample > ngood + nbad`.
    pub fn hypergeometric(
        &mut self,
        ngood: i64,
        nbad: i64,
        nsample: i64,
        shape: &[usize],
    ) -> Result<NdArray<i64>> {
        check(ngood >= 0, "ngood < 0")?;
        check(nbad >= 0, "nbad < 0")?;
        check(nsample >= 0, "nsample < 0")?;
        check(ngood + nbad >= nsample, "ngood + nbad < nsample")?;
        Ok(fill(shape, || {
            dist::legacy_hypergeometric(&mut self.bitgen, ngood, nbad, nsample)
        }))
    }

    /// `geometric(p, size)`.
    ///
    /// # Errors
    /// `ValueError` unless `0 < p <= 1`.
    pub fn geometric(&mut self, p: f64, shape: &[usize]) -> Result<NdArray<i64>> {
        check(p > 0.0 && p <= 1.0, "p <= 0.0 or p > 1.0")?;
        Ok(fill(shape, || dist::legacy_geometric(&mut self.bitgen, p)))
    }

    /// `logseries(p, size)`.
    ///
    /// # Errors
    /// `ValueError` unless `0 < p < 1`.
    pub fn logseries(&mut self, p: f64, shape: &[usize]) -> Result<NdArray<i64>> {
        check(p > 0.0 && p < 1.0, "p <= 0.0 or p >= 1.0")?;
        Ok(fill(shape, || dist::logseries(&mut self.bitgen, p)))
    }

    /// `zipf(a, size)`.
    ///
    /// # Errors
    /// `ValueError` unless `a > 1`.
    pub fn zipf(&mut self, a: f64, shape: &[usize]) -> Result<NdArray<i64>> {
        check(a > 1.0, "a <= 1.0 or a is NaN")?;
        Ok(fill(shape, || dist::legacy_zipf(&mut self.bitgen, a)))
    }

    /// `vonmises(mu, kappa, size)`.
    ///
    /// # Errors
    /// `ValueError` for a negative kappa.
    pub fn vonmises(&mut self, mu: f64, kappa: f64, shape: &[usize]) -> Result<NdArray<f64>> {
        check(kappa >= 0.0, "kappa < 0 or kappa is NaN")?;
        Ok(fill(shape, || {
            dist::legacy_vonmises(&mut self.bitgen, mu, kappa)
        }))
    }

    /// `wald(mean, scale, size)`.
    ///
    /// # Errors
    /// `ValueError` unless both are positive.
    pub fn wald(&mut self, mean: f64, scale: f64, shape: &[usize]) -> Result<NdArray<f64>> {
        check(mean > 0.0, "mean <= 0")?;
        check(scale > 0.0, "scale <= 0")?;
        Ok(fill(shape, || {
            dist::legacy_wald(&mut self.bitgen, &mut self.gauss, mean, scale)
        }))
    }

    /// `triangular(left, mode, right, size)`.
    ///
    /// # Errors
    /// `ValueError` unless `left <= mode <= right` and `left < right`.
    pub fn triangular(
        &mut self,
        left: f64,
        mode: f64,
        right: f64,
        shape: &[usize],
    ) -> Result<NdArray<f64>> {
        check(left <= mode, "left > mode")?;
        check(mode <= right, "mode > right")?;
        check(left != right, "left == right")?;
        Ok(fill(shape, || {
            dist::triangular(&mut self.bitgen, left, mode, right)
        }))
    }

    /// `multinomial(n, pvals, size)`.
    ///
    /// # Errors
    /// `ValueError` for `n < 0`, probabilities outside `[0, 1]` or a sum above 1.
    pub fn multinomial(&mut self, n: i64, pvals: &[f64], shape: &[usize]) -> Result<NdArray<i64>> {
        check(
            pvals.iter().all(|&p| (0.0..=1.0).contains(&p)),
            "pvals < 0, pvals > 1 or pvals contains NaNs",
        )?;
        let d = pvals.len();
        check(
            d == 0 || kahan_sum(&pvals[..d - 1]) <= 1.0 + 1e-12,
            "sum(pvals[:-1]) > 1.0",
        )?;
        check(n >= 0, "n < 0")?;
        let draws = count(shape);
        let mut out = vec![0_i64; draws * d];
        if d > 0 {
            for row in out.chunks_mut(d) {
                let mut remaining_p = 1.0;
                let mut dn = n;
                for j in 0..d - 1 {
                    row[j] = if dn == 0 || pvals[j] / remaining_p == 0.0 {
                        0
                    } else {
                        dist::legacy_binomial(
                            &mut self.bitgen,
                            pvals[j] / remaining_p,
                            dn,
                            &mut dist::BinomialSetup::default(),
                        )
                    };
                    dn -= row[j];
                    if dn <= 0 {
                        break;
                    }
                    remaining_p -= pvals[j];
                }
                if dn > 0 {
                    row[d - 1] = dn;
                }
            }
        }
        let mut full = shape.to_vec();
        full.push(d);
        NdArray::from_vec(out, &full)
    }

    /// `dirichlet(alpha, size)`.
    ///
    /// # Errors
    /// `ValueError` unless every alpha is positive.
    pub fn dirichlet(&mut self, alpha: &[f64], shape: &[usize]) -> Result<NdArray<f64>> {
        check(!alpha.iter().any(|&a| a <= 0.0), "alpha <= 0")?;
        let k = alpha.len();
        let mut full = shape.to_vec();
        full.push(k);
        let mut val = vec![0.0; count(&full)];
        if k > 0 {
            for row in val.chunks_mut(k) {
                let mut acc = 0.0;
                for j in 0..k {
                    row[j] =
                        dist::legacy_standard_gamma(&mut self.bitgen, &mut self.gauss, alpha[j]);
                    acc += row[j];
                }
                let invacc = 1.0 / acc;
                for v in row.iter_mut() {
                    *v *= invacc;
                }
            }
        }
        NdArray::from_vec(val, &full)
    }

    /// `shuffle(x)` of a one-dimensional slice.
    pub fn shuffle<T>(&mut self, x: &mut [T]) {
        for i in (1..x.len()).rev() {
            let j = interval(&mut self.bitgen, i as u64) as usize;
            x.swap(i, j);
        }
    }

    /// `permutation(n)`.
    pub fn permutation(&mut self, n: usize) -> Vec<i64> {
        let mut v: Vec<i64> = (0..n as i64).collect();
        self.shuffle(&mut v);
        v
    }

    /// `choice(a, size, replace, p)` over `0..pop_size`: the indices drawn.
    ///
    /// # Errors
    /// `ValueError` for the same bad arguments as NumPy.
    pub fn choice_indices(
        &mut self,
        pop_size: usize,
        shape: &[usize],
        replace: bool,
        p: Option<&[f64]>,
    ) -> Result<NdArray<i64>> {
        let size = count(shape);
        if pop_size == 0 && size != 0 {
            return Err(NumError::value("a must be non-empty"));
        }
        if let Some(p) = p {
            check(p.len() == pop_size, "a and p must have same size")?;
            let sum = kahan_sum(p);
            check(
                !p.iter().any(|&v| v < 0.0),
                "probabilities are not non-negative",
            )?;
            check(
                (sum - 1.0).abs() <= f64::EPSILON.sqrt(),
                "probabilities do not sum to 1",
            )?;
        }
        if replace {
            if let Some(p) = p {
                let cdf = normalized_cdf(p);
                let u = self.random_sample(shape).to_vec();
                let idx = u
                    .iter()
                    .map(|&x| cdf.partition_point(|&c| c <= x) as i64)
                    .collect();
                return NdArray::from_vec(idx, shape);
            }
            return self.randint::<i64>(0, pop_size as i128, shape);
        }
        if size > pop_size {
            return Err(NumError::value(
                "Cannot take a larger sample than population when 'replace=False'",
            ));
        }
        if let Some(p) = p {
            check(
                p.iter().filter(|&&v| v > 0.0).count() >= size,
                "Fewer non-zero entries in p than size",
            )?;
            let mut p = p.to_vec();
            let mut found: Vec<i64> = Vec::with_capacity(size);
            while found.len() < size {
                let x = self.random_sample(&[size - found.len()]).to_vec();
                for &f in &found {
                    p[f as usize] = 0.0;
                }
                let cdf = normalized_cdf(&p);
                let mut seen = std::collections::HashSet::new();
                for v in x.iter().map(|&v| cdf.partition_point(|&c| c <= v) as i64) {
                    if seen.insert(v) {
                        found.push(v);
                    }
                }
            }
            return NdArray::from_vec(found, shape);
        }
        let idx: Vec<i64> = self.permutation(pop_size).into_iter().take(size).collect();
        NdArray::from_vec(idx, shape)
    }

    /// `bytes(length)`.
    pub fn bytes(&mut self, length: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(length);
        while out.len() < length {
            out.extend_from_slice(&self.bitgen.next_u32().to_le_bytes());
        }
        out.truncate(length);
        out
    }
}

impl RandomState {
    /// `RandomState(None)`: seeded from the operating system's entropy.
    #[must_use]
    pub fn from_os_entropy() -> Self {
        let words = super::bitgen::SeedSequence::from_os_entropy().generate_state_u32(1);
        Self::new(u64::from(words[0])).unwrap_or_else(|_| unreachable!("a 32-bit seed is in range"))
    }

    /// `rand(*shape)`: the same as [`RandomState::random_sample`].
    pub fn rand(&mut self, shape: &[usize]) -> NdArray<f64> {
        self.random_sample(shape)
    }

    /// `randn(*shape)`: the same as [`RandomState::standard_normal`].
    pub fn randn(&mut self, shape: &[usize]) -> NdArray<f64> {
        self.standard_normal(shape)
    }

    /// `ranf(size)` and `sample(size)`: the same as [`RandomState::random_sample`].
    pub fn ranf(&mut self, shape: &[usize]) -> NdArray<f64> {
        self.random_sample(shape)
    }

    /// `multivariate_normal(mean, cov, size)`: standard normals times `sqrt(s) * v` of the SVD of `cov`, plus the mean.
    ///
    /// # Errors
    /// `ValueError` for shapes that do not fit, `LinAlgError` if the SVD fails.
    pub fn multivariate_normal(
        &mut self,
        mean: &[f64],
        cov: &NdArray<f64>,
        shape: &[usize],
    ) -> Result<NdArray<f64>> {
        check(
            cov.ndim() == 2 && cov.shape()[0] == cov.shape()[1],
            "cov must be 2 dimensional and square",
        )?;
        check(
            mean.len() == cov.shape()[0],
            "mean and cov must have same length",
        )?;
        let d = mean.len();
        let mut full = shape.to_vec();
        full.push(d);
        let x = self
            .standard_normal(&full)
            .reshape(&[count(shape) as isize, d as isize])?;
        let s = crate::linalg::svd(cov, true, true, false)?;
        let sv = s.s.to_vec();
        let vh =
            s.vh.ok_or_else(|| NumError::value("svd gave no vh"))?
                .to_vec();
        let factor = NdArray::from_fn(&[d, d], |ix| sv[ix[0]].sqrt() * vh[ix[0] * d + ix[1]]);
        let prod = crate::matmul(&x, &factor)?.to_vec();
        let out = NdArray::from_fn(&[count(shape), d], |ix| {
            prod[ix[0] * d + ix[1]] + mean[ix[1]]
        });
        out.reshape(&full.iter().map(|&v| v as isize).collect::<Vec<_>>())
    }
}
