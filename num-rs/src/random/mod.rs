//! `numpy.random`: bit generators (`PCG64`, `MT19937`), `SeedSequence`, `Generator` and the legacy `RandomState`.
//!
//! The streams are NumPy's, bit for bit: the same seed gives the same numbers as `numpy.random.default_rng(seed)`,
//! `numpy.random.Generator(MT19937(seed))` and `numpy.random.RandomState(seed)`.

mod bitgen;
mod bounded;
mod dist;
mod generator;
mod legacy;
mod mt_poly;
mod ziggurat;

pub use bitgen::{BitGenerator, MT19937, PCG64, PCG64DXSM, Philox, SFC64, SeedSequence, Spawnable};
pub use generator::{CovMethod, Generator, RandomInt, default_rng};
pub use legacy::RandomState;

// ---------------------------------------------------------------------------------------------------------------------
// The module-level functions of `numpy.random` (`numpy.random.rand`, `numpy.random.seed`, ...): the methods of one global
// `RandomState`, kept per thread.
// ---------------------------------------------------------------------------------------------------------------------

use std::cell::RefCell;

use crate::error::Result;
use crate::ndarray::NdArray;

thread_local! {
    static GLOBAL: RefCell<RandomState> = RefCell::new(RandomState::from_os_entropy());
}

fn global<R>(f: impl FnOnce(&mut RandomState) -> R) -> R {
    GLOBAL.with(|g| f(&mut g.borrow_mut()))
}

/// `numpy.random.seed(seed)`: reseeds the global `RandomState`.
///
/// # Errors
/// `ValueError` if the seed does not fit 32 bits.
pub fn seed(seed: u64) -> Result<()> {
    global(|g| g.seed(seed))
}

/// `numpy.random.get_state()`: the state of the global `RandomState`.
#[must_use]
pub fn get_state() -> (Vec<u32>, usize, bool, f64) {
    global(|g| g.get_state())
}

/// `numpy.random.set_state(state)`.
///
/// # Errors
/// `ValueError` for a key that is not 624 words.
pub fn set_state(key: &[u32], pos: usize, has_gauss: bool, cached_gaussian: f64) -> Result<()> {
    global(|g| g.set_state(key, pos, has_gauss, cached_gaussian))
}

macro_rules! global_function {
    ($($(#[$doc:meta])* $name:ident($($arg:ident: $ty:ty),*) -> $ret:ty;)*) => {$(
        $(#[$doc])*
        pub fn $name($($arg: $ty),*) -> $ret {
            global(|g| g.$name($($arg),*))
        }
    )*};
}

global_function! {
    /// `numpy.random.random_sample(size)`.
    random_sample(shape: &[usize]) -> NdArray<f64>;
    /// `numpy.random.random(size)`.
    rand(shape: &[usize]) -> NdArray<f64>;
    /// `numpy.random.randn(*shape)`.
    randn(shape: &[usize]) -> NdArray<f64>;
    /// `numpy.random.ranf(size)`.
    ranf(shape: &[usize]) -> NdArray<f64>;
    /// `numpy.random.standard_normal(size)`.
    standard_normal(shape: &[usize]) -> NdArray<f64>;
    /// `numpy.random.standard_exponential(size)`.
    standard_exponential(shape: &[usize]) -> NdArray<f64>;
    /// `numpy.random.standard_cauchy(size)`.
    standard_cauchy(shape: &[usize]) -> NdArray<f64>;
    /// `numpy.random.normal(loc, scale, size)`.
    normal(loc: f64, scale: f64, shape: &[usize]) -> Result<NdArray<f64>>;
    /// `numpy.random.uniform(low, high, size)`.
    uniform(low: f64, high: f64, shape: &[usize]) -> Result<NdArray<f64>>;
    /// `numpy.random.exponential(scale, size)`.
    exponential(scale: f64, shape: &[usize]) -> Result<NdArray<f64>>;
    /// `numpy.random.standard_gamma(shape, size)`.
    standard_gamma(k: f64, shape: &[usize]) -> Result<NdArray<f64>>;
    /// `numpy.random.gamma(shape, scale, size)`.
    gamma(k: f64, scale: f64, shape: &[usize]) -> Result<NdArray<f64>>;
    /// `numpy.random.beta(a, b, size)`.
    beta(a: f64, b: f64, shape: &[usize]) -> Result<NdArray<f64>>;
    /// `numpy.random.chisquare(df, size)`.
    chisquare(df: f64, shape: &[usize]) -> Result<NdArray<f64>>;
    /// `numpy.random.f(dfnum, dfden, size)`.
    f(dfnum: f64, dfden: f64, shape: &[usize]) -> Result<NdArray<f64>>;
    /// `numpy.random.standard_t(df, size)`.
    standard_t(df: f64, shape: &[usize]) -> Result<NdArray<f64>>;
    /// `numpy.random.lognormal(mean, sigma, size)`.
    lognormal(mean: f64, sigma: f64, shape: &[usize]) -> Result<NdArray<f64>>;
    /// `numpy.random.pareto(a, size)`.
    pareto(a: f64, shape: &[usize]) -> Result<NdArray<f64>>;
    /// `numpy.random.weibull(a, size)`.
    weibull(a: f64, shape: &[usize]) -> Result<NdArray<f64>>;
    /// `numpy.random.power(a, size)`.
    power(a: f64, shape: &[usize]) -> Result<NdArray<f64>>;
    /// `numpy.random.laplace(loc, scale, size)`.
    laplace(loc: f64, scale: f64, shape: &[usize]) -> Result<NdArray<f64>>;
    /// `numpy.random.gumbel(loc, scale, size)`.
    gumbel(loc: f64, scale: f64, shape: &[usize]) -> Result<NdArray<f64>>;
    /// `numpy.random.logistic(loc, scale, size)`.
    logistic(loc: f64, scale: f64, shape: &[usize]) -> Result<NdArray<f64>>;
    /// `numpy.random.rayleigh(scale, size)`.
    rayleigh(scale: f64, shape: &[usize]) -> Result<NdArray<f64>>;
    /// `numpy.random.vonmises(mu, kappa, size)`.
    vonmises(mu: f64, kappa: f64, shape: &[usize]) -> Result<NdArray<f64>>;
    /// `numpy.random.wald(mean, scale, size)`.
    wald(mean: f64, scale: f64, shape: &[usize]) -> Result<NdArray<f64>>;
    /// `numpy.random.triangular(left, mode, right, size)`.
    triangular(left: f64, mode: f64, right: f64, shape: &[usize]) -> Result<NdArray<f64>>;
    /// `numpy.random.noncentral_chisquare(df, nonc, size)`.
    noncentral_chisquare(df: f64, nonc: f64, shape: &[usize]) -> Result<NdArray<f64>>;
    /// `numpy.random.noncentral_f(dfnum, dfden, nonc, size)`.
    noncentral_f(dfnum: f64, dfden: f64, nonc: f64, shape: &[usize]) -> Result<NdArray<f64>>;
    /// `numpy.random.poisson(lam, size)`.
    poisson(lam: f64, shape: &[usize]) -> Result<NdArray<i64>>;
    /// `numpy.random.negative_binomial(n, p, size)`.
    negative_binomial(n: f64, p: f64, shape: &[usize]) -> Result<NdArray<i64>>;
    /// `numpy.random.binomial(n, p, size)`.
    binomial(n: i64, p: f64, shape: &[usize]) -> Result<NdArray<i64>>;
    /// `numpy.random.hypergeometric(ngood, nbad, nsample, size)`.
    hypergeometric(ngood: i64, nbad: i64, nsample: i64, shape: &[usize]) -> Result<NdArray<i64>>;
    /// `numpy.random.geometric(p, size)`.
    geometric(p: f64, shape: &[usize]) -> Result<NdArray<i64>>;
    /// `numpy.random.logseries(p, size)`.
    logseries(p: f64, shape: &[usize]) -> Result<NdArray<i64>>;
    /// `numpy.random.zipf(a, size)`.
    zipf(a: f64, shape: &[usize]) -> Result<NdArray<i64>>;
    /// `numpy.random.multinomial(n, pvals, size)`.
    multinomial(n: i64, pvals: &[f64], shape: &[usize]) -> Result<NdArray<i64>>;
    /// `numpy.random.dirichlet(alpha, size)`.
    dirichlet(alpha: &[f64], shape: &[usize]) -> Result<NdArray<f64>>;
    /// `numpy.random.multivariate_normal(mean, cov, size)`.
    multivariate_normal(mean: &[f64], cov: &NdArray<f64>, shape: &[usize]) -> Result<NdArray<f64>>;
    /// `numpy.random.random_integers(low, high, size)`.
    random_integers(low: i128, high: i128, shape: &[usize]) -> Result<NdArray<i64>>;
    /// `numpy.random.permutation(n)`.
    permutation(n: usize) -> Vec<i64>;
    /// `numpy.random.bytes(length)`.
    bytes(length: usize) -> Vec<u8>;
}

/// `numpy.random.sample(size)`: the same as [`random_sample`].
#[must_use]
pub fn sample(shape: &[usize]) -> NdArray<f64> {
    random_sample(shape)
}

/// `numpy.random.randint(low, high, size, dtype)`.
///
/// # Errors
/// `ValueError` for bounds outside the type or `low >= high`.
pub fn randint<T: RandomInt>(low: i128, high: i128, shape: &[usize]) -> Result<NdArray<T>> {
    global(|g| g.randint::<T>(low, high, shape))
}

/// `numpy.random.shuffle(x)` of a one-dimensional slice.
pub fn shuffle<T>(x: &mut [T]) {
    global(|g| g.shuffle(x));
}

/// `numpy.random.choice(a, size, replace, p)` over `0..pop_size`: the indices drawn.
///
/// # Errors
/// `ValueError` for the same bad arguments as NumPy.
pub fn choice(
    pop_size: usize,
    shape: &[usize],
    replace: bool,
    p: Option<&[f64]>,
) -> Result<NdArray<i64>> {
    global(|g| g.choice_indices(pop_size, shape, replace, p))
}
