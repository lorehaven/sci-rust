//! `numpy.random.Generator`.

use super::bitgen::{BitGenerator, PCG64, SeedSequence, Spawnable};
use super::bounded::{self, interval};
use super::dist;
use crate::error::{ErrorKind, NumError, Result};
use crate::ndarray::NdArray;

/// An integer type `Generator::integers` can draw.
pub trait RandomInt: Copy {
    /// The name NumPy gives in its error messages (`int64`, `uint8`, ...).
    const NAME: &'static str;
    /// The smallest value.
    const MIN: i128;
    /// The largest value.
    const MAX: i128;
    #[doc(hidden)]
    fn draw<B: BitGenerator>(
        b: &mut B,
        low: i128,
        rng: u128,
        cnt: usize,
        masked: bool,
    ) -> Vec<Self>;
}

macro_rules! random_int {
    ($($t:ty, $u:ty, $name:literal, $fill:ident;)*) => {$(impl RandomInt for $t {
        const NAME: &'static str = $name;
        const MIN: i128 = <$t>::MIN as i128;
        const MAX: i128 = <$t>::MAX as i128;
        fn draw<B: BitGenerator>(b: &mut B, low: i128, rng: u128, cnt: usize, masked: bool) -> Vec<Self> {
            let off = (low as $t) as $u;
            bounded::$fill(b, off, rng as $u, cnt, masked).into_iter().map(|v| v as $t).collect()
        }
    })*};
}
random_int! {
    i64, u64, "int64", fill_u64;
    u64, u64, "uint64", fill_u64;
    i32, u32, "int32", fill_u32;
    u32, u32, "uint32", fill_u32;
    i16, u16, "int16", fill_u16;
    u16, u16, "uint16", fill_u16;
    i8, u8, "int8", fill_u8;
    u8, u8, "uint8", fill_u8;
}

impl RandomInt for bool {
    const NAME: &'static str = "bool";
    const MIN: i128 = 0;
    const MAX: i128 = 1;
    fn draw<B: BitGenerator>(
        b: &mut B,
        low: i128,
        rng: u128,
        cnt: usize,
        _masked: bool,
    ) -> Vec<Self> {
        bounded::fill_bool(b, low != 0, rng != 0, cnt)
    }
}

pub(super) fn count(shape: &[usize]) -> usize {
    shape.iter().product()
}

/// `integers`/`randint` with its checks, for the bit generator `b`.
pub(super) fn bounded_ints<T: RandomInt, B: BitGenerator>(
    b: &mut B,
    low: i128,
    high: i128,
    shape: &[usize],
    closed: bool,
    masked: bool,
) -> Result<NdArray<T>> {
    let cnt = count(shape);
    let high = if closed { high } else { high - 1 };
    if low < T::MIN {
        return Err(NumError::value(format!(
            "low is out of bounds for {}",
            T::NAME
        )));
    }
    if high > T::MAX {
        return Err(NumError::value(format!(
            "high is out of bounds for {}",
            T::NAME
        )));
    }
    if low > high {
        return Err(NumError::value(if closed {
            "low > high"
        } else {
            "low >= high"
        }));
    }
    if cnt == 0 {
        return NdArray::from_vec(Vec::new(), shape);
    }
    let rng = (high - low) as u128;
    NdArray::from_vec(T::draw(b, low, rng, cnt, masked), shape)
}

/// The factorisation `multivariate_normal` uses for the covariance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CovMethod {
    /// `"svd"` (the default).
    Svd,
    /// `"eigh"`.
    Eigh,
    /// `"cholesky"`.
    Cholesky,
}

/// `numpy.random.Generator`: draws from distributions using a bit generator.
#[derive(Clone, Debug)]
pub struct Generator<B: BitGenerator = PCG64> {
    bitgen: B,
}

/// `numpy.random.default_rng(seed)`: a `Generator` on `PCG64`; `None` takes entropy from the operating system.
#[must_use]
pub fn default_rng(seed: Option<u128>) -> Generator<PCG64> {
    let seq = seed.map_or_else(SeedSequence::from_os_entropy, SeedSequence::new);
    Generator::new(PCG64::new(&seq))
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

impl<B: Spawnable> Generator<B> {
    /// `spawn(n_children)`: new generators with independent streams (from the seed sequence of this one's bit generator).
    ///
    /// # Errors
    /// `TypeError` if the bit generator was not made from a `SeedSequence`.
    pub fn spawn(&mut self, n_children: usize) -> Result<Vec<Self>> {
        Ok(self
            .bitgen
            .spawn(n_children)?
            .into_iter()
            .map(Self::new)
            .collect())
    }
}

impl<B: BitGenerator> Generator<B> {
    /// `Generator(bit_generator)`.
    #[must_use]
    pub const fn new(bitgen: B) -> Self {
        Self { bitgen }
    }

    /// `bit_generator`.
    pub fn bit_generator(&mut self) -> &mut B {
        &mut self.bitgen
    }

    /// `random(size)`: doubles in `[0, 1)`.
    pub fn random(&mut self, shape: &[usize]) -> NdArray<f64> {
        fill(shape, || self.bitgen.next_double())
    }

    /// `random(size, dtype=np.float32)`.
    pub fn random_f32(&mut self, shape: &[usize]) -> NdArray<f32> {
        fill(shape, || self.bitgen.next_float())
    }

    /// `uniform(low, high, size)`.
    ///
    /// # Errors
    /// `OverflowError` if `high - low` is not finite.
    pub fn uniform(&mut self, low: f64, high: f64, shape: &[usize]) -> Result<NdArray<f64>> {
        let range = high - low;
        if !range.is_finite() {
            return Err(NumError::new(
                ErrorKind::Overflow,
                "high - low range exceeds valid bounds",
            ));
        }
        Ok(fill(shape, || low + range * self.bitgen.next_double()))
    }

    /// `integers(low, high, size, dtype, endpoint)`.
    ///
    /// # Errors
    /// `ValueError` for bounds outside the type or `low >= high`.
    pub fn integers<T: RandomInt>(
        &mut self,
        low: i128,
        high: i128,
        shape: &[usize],
        endpoint: bool,
    ) -> Result<NdArray<T>> {
        bounded_ints(&mut self.bitgen, low, high, shape, endpoint, false)
    }

    /// `standard_normal(size)`.
    pub fn standard_normal(&mut self, shape: &[usize]) -> NdArray<f64> {
        fill(shape, || dist::standard_normal(&mut self.bitgen))
    }

    /// `standard_normal(size, dtype=np.float32)`.
    pub fn standard_normal_f32(&mut self, shape: &[usize]) -> NdArray<f32> {
        fill(shape, || dist::standard_normal_f(&mut self.bitgen))
    }

    /// `normal(loc, scale, size)`.
    ///
    /// # Errors
    /// `ValueError` for a negative scale.
    pub fn normal(&mut self, loc: f64, scale: f64, shape: &[usize]) -> Result<NdArray<f64>> {
        check(scale >= 0.0, "scale < 0")?;
        Ok(fill(shape, || {
            loc + scale * dist::standard_normal(&mut self.bitgen)
        }))
    }

    /// `standard_exponential(size)`.
    pub fn standard_exponential(&mut self, shape: &[usize]) -> NdArray<f64> {
        fill(shape, || dist::standard_exponential(&mut self.bitgen))
    }

    /// `standard_exponential(size, dtype=np.float32)`.
    pub fn standard_exponential_f32(&mut self, shape: &[usize]) -> NdArray<f32> {
        fill(shape, || dist::standard_exponential_f(&mut self.bitgen))
    }

    /// `exponential(scale, size)`.
    ///
    /// # Errors
    /// `ValueError` for a negative scale.
    pub fn exponential(&mut self, scale: f64, shape: &[usize]) -> Result<NdArray<f64>> {
        check(scale >= 0.0, "scale < 0")?;
        Ok(fill(shape, || {
            scale * dist::standard_exponential(&mut self.bitgen)
        }))
    }

    /// `standard_gamma(shape, size)`.
    ///
    /// # Errors
    /// `ValueError` for a negative shape.
    pub fn standard_gamma(&mut self, k: f64, shape: &[usize]) -> Result<NdArray<f64>> {
        check(k >= 0.0, "shape < 0")?;
        Ok(fill(shape, || dist::standard_gamma(&mut self.bitgen, k)))
    }

    /// `standard_gamma(shape, size, dtype=np.float32)`.
    ///
    /// # Errors
    /// `ValueError` for a negative shape.
    pub fn standard_gamma_f32(&mut self, k: f32, shape: &[usize]) -> Result<NdArray<f32>> {
        check(k >= 0.0, "shape < 0")?;
        Ok(fill(shape, || dist::standard_gamma_f(&mut self.bitgen, k)))
    }

    /// `gamma(shape, scale, size)`.
    ///
    /// # Errors
    /// `ValueError` for a negative shape or scale.
    pub fn gamma(&mut self, k: f64, scale: f64, shape: &[usize]) -> Result<NdArray<f64>> {
        check(k >= 0.0, "shape < 0")?;
        check(scale >= 0.0, "scale < 0")?;
        Ok(fill(shape, || {
            scale * dist::standard_gamma(&mut self.bitgen, k)
        }))
    }

    /// `beta(a, b, size)`.
    ///
    /// # Errors
    /// `ValueError` unless both are positive.
    pub fn beta(&mut self, a: f64, b: f64, shape: &[usize]) -> Result<NdArray<f64>> {
        check(a > 0.0, "a <= 0")?;
        check(b > 0.0, "b <= 0")?;
        Ok(fill(shape, || dist::beta(&mut self.bitgen, a, b)))
    }

    /// `chisquare(df, size)`.
    ///
    /// # Errors
    /// `ValueError` unless `df` is positive.
    pub fn chisquare(&mut self, df: f64, shape: &[usize]) -> Result<NdArray<f64>> {
        check(df > 0.0, "df <= 0")?;
        Ok(fill(shape, || dist::chisquare(&mut self.bitgen, df)))
    }

    /// `f(dfnum, dfden, size)`.
    ///
    /// # Errors
    /// `ValueError` unless both are positive.
    pub fn f(&mut self, dfnum: f64, dfden: f64, shape: &[usize]) -> Result<NdArray<f64>> {
        check(dfnum > 0.0, "dfnum <= 0")?;
        check(dfden > 0.0, "dfden <= 0")?;
        Ok(fill(shape, || {
            let top = dist::chisquare(&mut self.bitgen, dfnum) * dfden;
            let bottom = dist::chisquare(&mut self.bitgen, dfden) * dfnum;
            top / bottom
        }))
    }

    /// `standard_t(df, size)`.
    ///
    /// # Errors
    /// `ValueError` unless `df` is positive.
    pub fn standard_t(&mut self, df: f64, shape: &[usize]) -> Result<NdArray<f64>> {
        check(df > 0.0, "df <= 0")?;
        Ok(fill(shape, || dist::standard_t(&mut self.bitgen, df)))
    }

    /// `standard_cauchy(size)`.
    pub fn standard_cauchy(&mut self, shape: &[usize]) -> NdArray<f64> {
        fill(shape, || {
            let a = dist::standard_normal(&mut self.bitgen);
            let b = dist::standard_normal(&mut self.bitgen);
            a / b
        })
    }

    /// `pareto(a, size)`.
    ///
    /// # Errors
    /// `ValueError` unless `a` is positive.
    pub fn pareto(&mut self, a: f64, shape: &[usize]) -> Result<NdArray<f64>> {
        check(a > 0.0, "a <= 0")?;
        Ok(fill(shape, || {
            (dist::standard_exponential(&mut self.bitgen) / a).exp_m1()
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
                dist::standard_exponential(&mut self.bitgen).powf(1.0 / a)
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
            (-(-dist::standard_exponential(&mut self.bitgen)).exp_m1()).powf(1.0 / a)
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

    /// `lognormal(mean, sigma, size)`.
    ///
    /// # Errors
    /// `ValueError` for a negative sigma.
    pub fn lognormal(&mut self, mean: f64, sigma: f64, shape: &[usize]) -> Result<NdArray<f64>> {
        check(sigma >= 0.0, "sigma < 0")?;
        Ok(fill(shape, || {
            (mean + sigma * dist::standard_normal(&mut self.bitgen)).exp()
        }))
    }

    /// `rayleigh(scale, size)`.
    ///
    /// # Errors
    /// `ValueError` for a negative scale.
    pub fn rayleigh(&mut self, scale: f64, shape: &[usize]) -> Result<NdArray<f64>> {
        check(scale >= 0.0, "scale < 0")?;
        Ok(fill(shape, || {
            scale * (2.0 * dist::standard_exponential(&mut self.bitgen)).sqrt()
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

    /// `negative_binomial(n, p, size)`.
    ///
    /// # Errors
    /// `ValueError` unless `n > 0` and `0 < p <= 1`.
    pub fn negative_binomial(&mut self, n: f64, p: f64, shape: &[usize]) -> Result<NdArray<i64>> {
        check(n > 0.0, "n <= 0")?;
        check(p > 0.0, "p <= 0, p is NaN")?;
        check(p <= 1.0, "p > 1")?;
        Ok(fill(shape, || {
            let y = (1.0 - p) / p * dist::standard_gamma(&mut self.bitgen, n);
            dist::poisson(&mut self.bitgen, y)
        }))
    }

    /// `binomial(n, p, size)`.
    ///
    /// # Errors
    /// `ValueError` for `n < 0` or `p` outside `[0, 1]`.
    pub fn binomial(&mut self, n: i64, p: f64, shape: &[usize]) -> Result<NdArray<i64>> {
        check(n >= 0, "n < 0")?;
        check(p >= 0.0, "p < 0, p > 1 or p is NaN")?;
        check(p <= 1.0, "p < 0, p > 1 or p is NaN")?;
        let mut setup = dist::BinomialSetup::default();
        Ok(fill(shape, || {
            dist::binomial(&mut self.bitgen, p, n, &mut setup)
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
            dist::hypergeometric(&mut self.bitgen, ngood, nbad, nsample)
        }))
    }

    /// `geometric(p, size)`.
    ///
    /// # Errors
    /// `ValueError` unless `0 < p <= 1`.
    pub fn geometric(&mut self, p: f64, shape: &[usize]) -> Result<NdArray<i64>> {
        check(p > 0.0, "p <= 0, p > 1 or p contains NaNs")?;
        check(p <= 1.0, "p <= 0, p > 1 or p contains NaNs")?;
        Ok(fill(shape, || dist::geometric(&mut self.bitgen, p)))
    }

    /// `logseries(p, size)`.
    ///
    /// # Errors
    /// `ValueError` unless `0 < p < 1`.
    pub fn logseries(&mut self, p: f64, shape: &[usize]) -> Result<NdArray<i64>> {
        check(p > 0.0, "p <= 0.0")?;
        check(p < 1.0, "p >= 1.0")?;
        Ok(fill(shape, || dist::logseries(&mut self.bitgen, p)))
    }

    /// `zipf(a, size)`.
    ///
    /// # Errors
    /// `ValueError` unless `a > 1`.
    pub fn zipf(&mut self, a: f64, shape: &[usize]) -> Result<NdArray<i64>> {
        check(a > 1.0, "a <= 1.0 or a is NaN")?;
        Ok(fill(shape, || dist::zipf(&mut self.bitgen, a)))
    }

    /// `vonmises(mu, kappa, size)`.
    ///
    /// # Errors
    /// `ValueError` for a negative kappa.
    pub fn vonmises(&mut self, mu: f64, kappa: f64, shape: &[usize]) -> Result<NdArray<f64>> {
        check(kappa >= 0.0, "kappa < 0 or kappa is NaN")?;
        Ok(fill(shape, || dist::vonmises(&mut self.bitgen, mu, kappa)))
    }

    /// `wald(mean, scale, size)`.
    ///
    /// # Errors
    /// `ValueError` unless both are positive.
    pub fn wald(&mut self, mean: f64, scale: f64, shape: &[usize]) -> Result<NdArray<f64>> {
        check(mean > 0.0, "mean <= 0")?;
        check(scale > 0.0, "scale <= 0")?;
        Ok(fill(shape, || dist::wald(&mut self.bitgen, mean, scale)))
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
            dist::noncentral_chisquare(&mut self.bitgen, df, nonc)
        }))
    }

    /// `noncentral_f(dfnum, dfden, nonc, size)`.
    ///
    /// # Errors
    /// `ValueError` unless `dfnum > 0`, `dfden > 0` and `nonc >= 0`.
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
            let t = dist::noncentral_chisquare(&mut self.bitgen, dfnum, nonc) * dfden;
            t / (dist::chisquare(&mut self.bitgen, dfden) * dfnum)
        }))
    }

    /// `multinomial(n, pvals, size)`: draws of shape `size + (len(pvals),)`.
    ///
    /// # Errors
    /// `ValueError` for `n < 0`, probabilities outside `[0, 1]` or a sum above 1.
    pub fn multinomial(&mut self, n: i64, pvals: &[f64], shape: &[usize]) -> Result<NdArray<i64>> {
        check(
            !pvals.is_empty(),
            "pvals must have at least 1 dimension and the last dimension of pvals must be greater than 0.",
        )?;
        check(
            pvals.iter().all(|&p| (0.0..=1.0).contains(&p)),
            "pvals < 0, pvals > 1 or pvals contains NaNs",
        )?;
        let d = pvals.len();
        check(
            kahan_sum(&pvals[..d - 1]) <= 1.0 + 1e-12,
            "sum(pvals[:-1]) > 1.0",
        )?;
        check(n >= 0, "n < 0")?;
        let draws = count(shape);
        let mut out = vec![0_i64; draws * d];
        for row in out.chunks_mut(d) {
            let mut remaining_p = 1.0;
            let mut dn = n;
            for j in 0..d - 1 {
                row[j] = dist::binomial(
                    &mut self.bitgen,
                    pvals[j] / remaining_p,
                    dn,
                    &mut dist::BinomialSetup::default(),
                );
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
        let mut full = shape.to_vec();
        full.push(d);
        NdArray::from_vec(out, &full)
    }

    /// `multivariate_hypergeometric(colors, nsample, size, method)`; `count` is the `"count"` method, else `"marginals"`.
    ///
    /// # Errors
    /// `ValueError` for `nsample > sum(colors)` or a total too large for the method.
    pub fn multivariate_hypergeometric(
        &mut self,
        colors: &[i64],
        nsample: i64,
        shape: &[usize],
        count_method: bool,
    ) -> Result<NdArray<i64>> {
        check(nsample >= 0, "nsample must be nonnegative.")?;
        check(
            colors.iter().all(|&c| c >= 0),
            "colors must be a one-dimensional sequence of nonnegative integers not exceeding 9223372036854775807.",
        )?;
        let total: i64 = colors.iter().sum();
        if !count_method {
            check(
                total < 1_000_000_000,
                "When method is \"marginals\", sum(colors) must be less than 1000000000.",
            )?;
        }
        check(nsample <= total, "nsample > sum(colors)")?;
        let nc = colors.len();
        let mut full = shape.to_vec();
        full.push(nc);
        let variates_n = count(shape);
        let mut variates = vec![0_i64; variates_n * nc];
        if nc == 0 || total == 0 || nsample == 0 || variates_n == 0 {
            return NdArray::from_vec(variates, &full);
        }
        let more_than_half = nsample > total / 2;
        let ns = if more_than_half {
            total - nsample
        } else {
            nsample
        };
        let mut choices: Vec<usize> = if count_method {
            colors
                .iter()
                .enumerate()
                .flat_map(|(i, &c)| std::iter::repeat_n(i, c as usize))
                .collect()
        } else {
            Vec::new()
        };
        for row in variates.chunks_mut(nc) {
            if count_method {
                for j in 0..ns as usize {
                    let k =
                        j + interval(&mut self.bitgen, (total as usize - j - 1) as u64) as usize;
                    choices.swap(k, j);
                }
                for &c in &choices[..ns as usize] {
                    row[c] += 1;
                }
            } else {
                let mut num_to_sample = ns;
                let mut remaining = total;
                let mut j = 0;
                while num_to_sample > 0 && j + 1 < nc {
                    remaining -= colors[j];
                    let r =
                        dist::hypergeometric(&mut self.bitgen, colors[j], remaining, num_to_sample);
                    row[j] = r;
                    num_to_sample -= r;
                    j += 1;
                }
                if num_to_sample > 0 {
                    row[nc - 1] = num_to_sample;
                }
            }
            if more_than_half {
                for k in 0..nc {
                    row[k] = colors[k] - row[k];
                }
            }
        }
        NdArray::from_vec(variates, &full)
    }

    /// `dirichlet(alpha, size)`.
    ///
    /// # Errors
    /// `ValueError` for a negative alpha.
    pub fn dirichlet(&mut self, alpha: &[f64], shape: &[usize]) -> Result<NdArray<f64>> {
        check(!alpha.iter().any(|&a| a < 0.0), "alpha < 0")?;
        let k = alpha.len();
        let mut full = shape.to_vec();
        full.push(k);
        let total = count(&full);
        let mut val = vec![0.0; total];
        let max = alpha.iter().copied().fold(f64::MIN, f64::max);
        if k > 0 && max < 0.1 {
            let mut csum = vec![0.0; k];
            let mut c = 0.0;
            for j in (0..k).rev() {
                c += alpha[j];
                csum[j] = c;
            }
            if c > 0.0 {
                for row in val.chunks_mut(k) {
                    let mut acc = 1.0;
                    for j in 0..k - 1 {
                        let v = dist::beta(&mut self.bitgen, alpha[j], csum[j + 1]);
                        row[j] = acc * v;
                        acc *= 1.0 - v;
                        if csum[j + 1] == 0.0 {
                            break;
                        }
                    }
                    row[k - 1] = acc;
                }
            }
        } else if k > 0 {
            for row in val.chunks_mut(k) {
                let mut acc = 0.0;
                for j in 0..k {
                    row[j] = dist::standard_gamma(&mut self.bitgen, alpha[j]);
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

    /// `multivariate_normal(mean, cov, size, method="svd")`.
    ///
    /// # Errors
    /// `ValueError` for shapes that do not fit, `LinAlgError` if the decomposition fails.
    pub fn multivariate_normal(
        &mut self,
        mean: &[f64],
        cov: &NdArray<f64>,
        shape: &[usize],
        method: CovMethod,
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
        let factor = match method {
            CovMethod::Svd => {
                let s = crate::linalg::svd(cov, true, true, false)?;
                let u =
                    s.u.ok_or_else(|| NumError::value("svd gave no u"))?
                        .to_vec();
                let sv = s.s.to_vec();
                NdArray::from_fn(&[d, d], |ix| u[ix[0] * d + ix[1]] * sv[ix[1]].sqrt())
            }
            CovMethod::Eigh => {
                let (w, v) = crate::linalg::eigh(cov, 'L')?;
                let (w, v) = (w.to_vec(), v.to_vec());
                NdArray::from_fn(&[d, d], |ix| v[ix[0] * d + ix[1]] * w[ix[1]].abs().sqrt())
            }
            CovMethod::Cholesky => crate::linalg::cholesky(cov, false)?,
        };
        let prod = crate::matmul(&x, &factor.t())?;
        let pd = prod.to_vec();
        let out = NdArray::from_fn(prod.shape(), |ix| mean[ix[1]] + pd[ix[0] * d + ix[1]]);
        out.reshape(&full.iter().map(|&v| v as isize).collect::<Vec<_>>())
    }

    /// `permuted(x, axis)`: every lane along `axis` shuffled on its own (`axis` None: all elements shuffled, shape kept).
    ///
    /// # Errors
    /// `AxisError` for a bad axis.
    pub fn permuted<T: Clone>(
        &mut self,
        x: &NdArray<T>,
        axis: Option<isize>,
    ) -> Result<NdArray<T>> {
        let out = x.copy();
        match axis {
            None => {
                let mut flat = out.to_vec();
                if out.ndim() > 1 {
                    // `out.ravel(order='A')` of a C-contiguous copy is C order.
                }
                self.shuffle(&mut flat);
                NdArray::from_vec(flat, out.shape())
            }
            Some(ax) => {
                let ax = crate::ndarray::normalize_axis_public(ax, out.ndim())?;
                let moved = out.moveaxis(&[ax as isize], &[-1])?.copy();
                let len = moved.shape()[moved.ndim() - 1];
                let mut data = moved.to_vec();
                if len > 0 {
                    for lane in data.chunks_mut(len) {
                        for i in (0..len).rev() {
                            let j = interval(&mut self.bitgen, i as u64) as usize;
                            lane.swap(i, j);
                        }
                    }
                }
                let back = NdArray::from_vec(data, moved.shape())?;
                Ok(back.moveaxis(&[-1], &[ax as isize])?.copy())
            }
        }
    }

    /// `shuffle(x)` of a one-dimensional slice.
    pub fn shuffle<T>(&mut self, x: &mut [T]) {
        for i in (1..x.len()).rev() {
            let j = interval(&mut self.bitgen, i as u64) as usize;
            x.swap(i, j);
        }
    }

    /// `shuffle(x, axis)` of an array along an axis.
    ///
    /// # Errors
    /// `AxisError` for a bad axis, `ValueError` for a read-only array.
    pub fn shuffle_axis<T: Clone>(&mut self, x: &NdArray<T>, axis: isize) -> Result<()> {
        if !x.flags().writeable {
            return Err(NumError::value("array is read-only"));
        }
        let ax = crate::ndarray::normalize_axis_public(axis, x.ndim())?;
        let n = x.shape()[ax];
        let moved = x.swapaxes(0, ax as isize)?;
        for i in (1..n).rev() {
            let j = interval(&mut self.bitgen, i as u64) as usize;
            if i == j {
                continue;
            }
            let a = moved.slice(&[crate::ndarray::Idx::At(i as isize)])?;
            let b = moved.slice(&[crate::ndarray::Idx::At(j as isize)])?;
            let tmp = a.copy();
            a.assign(&b)?;
            b.assign(&tmp)?;
        }
        Ok(())
    }

    /// `permutation(n)`: a shuffled `arange(n)`.
    pub fn permutation(&mut self, n: usize) -> Vec<i64> {
        let mut v: Vec<i64> = (0..n as i64).collect();
        self.shuffle(&mut v);
        v
    }

    /// `choice(a, size, replace, p, shuffle)` over `0..pop_size`: the indices drawn.
    ///
    /// # Errors
    /// `ValueError` for the same bad arguments as NumPy.
    pub fn choice_indices(
        &mut self,
        pop_size: usize,
        shape: &[usize],
        replace: bool,
        p: Option<&[f64]>,
        shuffle: bool,
    ) -> Result<NdArray<i64>> {
        let size = count(shape);
        if pop_size == 0 && size != 0 {
            return Err(NumError::value(
                "a cannot be empty unless no samples are taken",
            ));
        }
        if let Some(p) = p {
            check(p.len() == pop_size, "a and p must have same size")?;
            let sum = kahan_sum(p);
            check(!sum.is_nan(), "Probabilities contain NaN")?;
            check(
                !p.iter().any(|&v| v < 0.0),
                "Probabilities are not non-negative",
            )?;
            check(
                (sum - 1.0).abs() <= f64::EPSILON.sqrt(),
                "Probabilities do not sum to 1. See Notes section of docstring for more information.",
            )?;
        }
        if replace {
            if let Some(p) = p {
                let cdf = normalized_cdf(p);
                let u = self.random(shape).to_vec();
                let idx = u
                    .iter()
                    .map(|&x| cdf.partition_point(|&c| c <= x) as i64)
                    .collect();
                return NdArray::from_vec(idx, shape);
            }
            return self.integers::<i64>(0, pop_size as i128, shape, false);
        }
        if size > pop_size {
            return Err(NumError::value(
                "Cannot take a larger sample than population when replace is False",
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
                let x = self.random(&[size - found.len()]).to_vec();
                for &f in &found {
                    p[f as usize] = 0.0;
                }
                let cdf = normalized_cdf(&p);
                let new: Vec<i64> = x
                    .iter()
                    .map(|&v| cdf.partition_point(|&c| c <= v) as i64)
                    .collect();
                let mut seen = std::collections::HashSet::new();
                for v in new {
                    if seen.insert(v) {
                        found.push(v);
                    }
                }
            }
            return NdArray::from_vec(found, shape);
        }
        let cutoff = if shuffle { 50 } else { 20 };
        let idx: Vec<i64> = if pop_size > 10_000 && size > pop_size / cutoff {
            let mut idx: Vec<i64> = (0..pop_size as i64).collect();
            let first = (pop_size - size).max(1);
            for i in (first..pop_size).rev() {
                let j = bounded::one_u64(&mut self.bitgen, 0, i as u64, false) as usize;
                idx.swap(i, j);
            }
            idx[pop_size - size..].to_vec()
        } else {
            let mut idx = vec![0_i64; size];
            let mask = bounded::gen_mask((1.2 * size as f64) as u64);
            let set_size = (1 + mask) as usize;
            let mut hash_set = vec![u64::MAX; set_size];
            for j in pop_size - size..pop_size {
                let val = bounded::one_u64(&mut self.bitgen, 0, j as u64, false);
                let mut loc = (val & mask) as usize;
                while hash_set[loc] != u64::MAX && hash_set[loc] != val {
                    loc = (loc + 1) & mask as usize;
                }
                if hash_set[loc] == u64::MAX {
                    hash_set[loc] = val;
                    idx[j + size - pop_size] = val as i64;
                } else {
                    let mut loc = j & mask as usize;
                    while hash_set[loc] != u64::MAX {
                        loc = (loc + 1) & mask as usize;
                    }
                    hash_set[loc] = j as u64;
                    idx[j + size - pop_size] = j as i64;
                }
            }
            if shuffle {
                for i in (1..size).rev() {
                    let j = bounded::one_u64(&mut self.bitgen, 0, i as u64, false) as usize;
                    idx.swap(i, j);
                }
            }
            idx
        };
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

pub(super) fn kahan_sum(p: &[f64]) -> f64 {
    let (mut sum, mut c) = (0.0, 0.0);
    for &v in p {
        let y = v - c;
        let t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    sum
}

pub(super) fn normalized_cdf(p: &[f64]) -> Vec<f64> {
    let mut acc = 0.0;
    let mut cdf: Vec<f64> = p
        .iter()
        .map(|&v| {
            acc += v;
            acc
        })
        .collect();
    let last = cdf[cdf.len() - 1];
    for v in &mut cdf {
        *v /= last;
    }
    cdf
}
