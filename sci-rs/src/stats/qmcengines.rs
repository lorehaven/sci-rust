//! The quasi-Monte Carlo engines of `scipy.stats.qmc`: `QMCEngine` (a trait), `LatinHypercube`, `Sobol`, `PoissonDisk`,
//! `MultinomialQMC` and `MultivariateNormalQMC`, drawing from a NumPy-compatible generator in the order SciPy does so that a
//! seed gives the same points.

#![allow(clippy::cast_precision_loss, clippy::needless_range_loop)]

use num_rs::random::{Generator, PCG64, default_rng};

use super::sobol_data::{DIMENSIONS, POLY, VINIT};
use crate::{ErrorKind, NumError, Result};

/// The generator an engine owns for an integer seed: `default_rng(seed)` spawns one child, as SciPy's `rng=` handling does.
fn seeded(seed: u128) -> Generator<PCG64> {
    let mut parent = default_rng(Some(seed));
    parent
        .spawn(1)
        .ok()
        .and_then(|mut v| v.pop())
        .unwrap_or(parent)
}

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// `scipy.stats.qmc.QMCEngine`: a source of points in the unit hypercube.
pub trait QmcEngine {
    /// The dimension of the points.
    fn dim(&self) -> usize;
    /// The number of points drawn so far.
    fn num_generated(&self) -> usize;
    /// `random(n)`: the next `n` points.
    ///
    /// # Errors
    /// `ValueError` if the engine cannot supply that many.
    fn random(&mut self, n: usize) -> Result<Vec<Vec<f64>>>;
    /// `reset()`: restarts the sequence from the beginning.
    fn reset(&mut self);
    /// `fast_forward(n)`: skips `n` points.
    ///
    /// # Errors
    /// As [`QmcEngine::random`].
    fn fast_forward(&mut self, n: usize) -> Result<()> {
        self.random(n).map(|_| ())
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Latin hypercube

/// `scipy.stats.qmc.LatinHypercube(d, scramble, strength=1, rng=seed)`.
#[derive(Clone, Debug)]
pub struct LatinHypercube {
    d: usize,
    scramble: bool,
    rng: Generator<PCG64>,
    rng_seed: Generator<PCG64>,
    generated: usize,
}

impl LatinHypercube {
    /// A strength-1 Latin hypercube sampler seeded like `numpy.random.default_rng(seed)`.
    #[must_use]
    pub fn new(d: usize, scramble: bool, seed: u128) -> Self {
        let rng = seeded(seed);
        Self {
            d,
            scramble,
            rng_seed: rng.clone(),
            rng,
            generated: 0,
        }
    }
}

impl QmcEngine for LatinHypercube {
    fn dim(&self) -> usize {
        self.d
    }
    fn num_generated(&self) -> usize {
        self.generated
    }
    fn random(&mut self, n: usize) -> Result<Vec<Vec<f64>>> {
        let d = self.d;
        let jitter: Vec<f64> = if self.scramble {
            self.rng.uniform(0.0, 1.0, &[n, d])?.to_vec()
        } else {
            vec![0.5; n * d]
        };
        let mut perms: Vec<Vec<usize>> = (0..d).map(|_| (1..=n).collect()).collect();
        for p in &mut perms {
            self.rng.shuffle(p);
        }
        self.generated += n;
        Ok((0..n)
            .map(|i| {
                (0..d)
                    .map(|j| (perms[j][i] as f64 - jitter[i * d + j]) / n as f64)
                    .collect()
            })
            .collect())
    }
    fn reset(&mut self) {
        self.rng = self.rng_seed.clone();
        self.generated = 0;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Sobol'

/// `scipy.stats.qmc.Sobol(d, scramble, bits, rng=seed)`: Sobol' points with Joe and Kuo's direction numbers (up to 1000
/// dimensions here), optionally with Owen-style linear matrix scrambling and a digital shift.
#[derive(Clone, Debug)]
pub struct Sobol {
    d: usize,
    bits: usize,
    scramble_flag: bool,
    sv: Vec<Vec<u64>>,
    shift: Vec<u64>,
    quasi: Vec<u64>,
    scale: f64,
    rng: Generator<PCG64>,
    rng_seed: Generator<PCG64>,
    generated: usize,
}

impl Sobol {
    /// A Sobol' engine; `bits` defaults to 30.
    ///
    /// # Errors
    /// `ValueError` for more than 1000 dimensions or `bits` outside `1..=63`.
    pub fn new(d: usize, scramble: bool, bits: Option<usize>, seed: u128) -> Result<Self> {
        let bits = bits.unwrap_or(30);
        if d > DIMENSIONS {
            return Err(value_error(format!(
                "Maximum supported dimensionality is {DIMENSIONS}."
            )));
        }
        if bits == 0 || bits > 64 {
            return Err(value_error("Maximum supported 'bits' is 64"));
        }
        Self::from_generator(d, scramble, Some(bits), seeded(seed))
    }

    /// A Sobol' engine drawing its scrambling from the given generator (used as is, not spawned from).
    ///
    /// # Errors
    /// As [`Sobol::new`].
    pub fn from_generator(
        d: usize,
        scramble: bool,
        bits: Option<usize>,
        rng: Generator<PCG64>,
    ) -> Result<Self> {
        let bits = bits.unwrap_or(30);
        if d > DIMENSIONS {
            return Err(value_error(format!(
                "Maximum supported dimensionality is {DIMENSIONS}."
            )));
        }
        if bits == 0 || bits > 64 {
            return Err(value_error("Maximum supported 'bits' is 64"));
        }
        let mut s = Self {
            d,
            bits,
            scramble_flag: scramble,
            sv: initial_directions(d, bits),
            shift: vec![0; d],
            quasi: vec![0; d],
            scale: 0.5_f64.powi(i32::try_from(bits).unwrap_or(30)),
            rng_seed: rng.clone(),
            rng,
            generated: 0,
        };
        if scramble {
            s.scramble()?;
        }
        s.quasi = s.shift.clone();
        Ok(s)
    }

    fn scramble(&mut self) -> Result<()> {
        let (d, bits) = (self.d, self.bits);
        // SciPy draws unsigned 32-bit integers up to 32 bits and 64-bit ones beyond
        let mut draw = |shape: &[usize]| -> Result<Vec<u64>> {
            Ok(if bits <= 32 {
                self.rng
                    .integers::<u32>(0, 2, shape, false)?
                    .to_vec()
                    .into_iter()
                    .map(u64::from)
                    .collect()
            } else {
                self.rng.integers::<u64>(0, 2, shape, false)?.to_vec()
            })
        };
        let shift_bits = draw(&[d, bits])?;
        for i in 0..d {
            self.shift[i] = (0..bits).map(|k| shift_bits[i * bits + k] << k).sum();
        }
        let ltm = draw(&[d, bits, bits])?;
        for i in 0..d {
            for j in 0..bits {
                let v = self.sv[i][j];
                let mut new = 0u64;
                for l in 0..bits {
                    let mut parity = 0u64;
                    for p in 0..=l {
                        let bit = (v >> (bits - 1 - p)) & 1;
                        // the matrix is lower triangular with a unit diagonal
                        let entry = if p == l {
                            1
                        } else {
                            ltm[(i * bits + l) * bits + p]
                        };
                        parity ^= entry & bit;
                    }
                    if parity == 1 {
                        new |= 1 << (bits - 1 - l);
                    }
                }
                self.sv[i][j] = new;
            }
        }
        Ok(())
    }

    fn step(&mut self, index: usize) {
        let c = (!index).trailing_zeros() as usize;
        for i in 0..self.d {
            self.quasi[i] ^= self.sv[i][c];
        }
    }

    fn point(&self) -> Vec<f64> {
        self.quasi.iter().map(|&q| q as f64 * self.scale).collect()
    }

    /// `random_base2(m)`: `2^m` points.
    ///
    /// # Errors
    /// `ValueError` if the total drawn would not be a power of two.
    pub fn random_base2(&mut self, m: u32) -> Result<Vec<Vec<f64>>> {
        let n = 1usize << m;
        let total = self.generated + n;
        if !total.is_power_of_two() {
            return Err(value_error(
                "The balance properties of Sobol' points require n to be a power of 2.",
            ));
        }
        self.random(n)
    }
}

/// The direction numbers `v[i][j] = m_j * 2^(bits - 1 - j)` of dimension `i`.
fn initial_directions(d: usize, bits: usize) -> Vec<Vec<u64>> {
    (0..d)
        .map(|i| {
            let mut m = vec![1u64; bits];
            if i > 0 {
                let poly = u64::from(POLY[i]);
                let s = 63 - poly.leading_zeros() as usize;
                for j in 0..bits {
                    if j < s {
                        m[j] = u64::from(VINIT[i][j]);
                    } else {
                        let mut x = m[j - s] ^ (m[j - s] << s);
                        for k in 1..s {
                            if (poly >> (s - k)) & 1 == 1 {
                                x ^= m[j - k] << k;
                            }
                        }
                        m[j] = x;
                    }
                }
            }
            (0..bits).map(|j| m[j] << (bits - 1 - j)).collect()
        })
        .collect()
}

impl QmcEngine for Sobol {
    fn dim(&self) -> usize {
        self.d
    }
    fn num_generated(&self) -> usize {
        self.generated
    }
    fn random(&mut self, n: usize) -> Result<Vec<Vec<f64>>> {
        if n == 0 {
            return Ok(Vec::new());
        }
        let maxn = 1u128 << self.bits;
        if (self.generated + n) as u128 > maxn {
            return Err(value_error(format!(
                "At most 2**{}={maxn} distinct points can be generated.",
                self.bits
            )));
        }
        let mut out = Vec::with_capacity(n);
        let start;
        if self.generated == 0 {
            out.push(self.shift.iter().map(|&q| q as f64 * self.scale).collect());
            start = 0;
            for i in 0..n - 1 {
                self.step(start + i);
                out.push(self.point());
            }
        } else {
            start = self.generated - 1;
            for i in 0..n {
                self.step(start + i);
                out.push(self.point());
            }
        }
        self.generated += n;
        Ok(out)
    }
    fn reset(&mut self) {
        self.rng = self.rng_seed.clone();
        self.quasi = self.shift.clone();
        self.generated = 0;
    }
    fn fast_forward(&mut self, n: usize) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        if self.generated == 0 {
            for i in 0..n - 1 {
                self.step(i);
            }
        } else {
            for i in 0..n {
                self.step(self.generated - 1 + i);
            }
        }
        self.generated += n;
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Poisson disk

/// `scipy.stats.qmc.PoissonDisk(d, radius, hypersphere, ncandidates, rng=seed)`: points at least `radius` apart, by Bridson's
/// algorithm.
#[derive(Clone, Debug)]
pub struct PoissonDisk {
    d: usize,
    radius: f64,
    radius_factor: f64,
    surface: bool,
    ncandidates: usize,
    l_bounds: Vec<f64>,
    u_bounds: Vec<f64>,
    cell_size: f64,
    grid_size: Vec<usize>,
    grid: Vec<f32>,
    pool: Vec<Vec<f64>>,
    rng: Generator<PCG64>,
    rng_seed: Generator<PCG64>,
    generated: usize,
}

impl PoissonDisk {
    /// A Poisson-disk sampler in the unit cube; `surface` chooses `hypersphere='surface'`.
    #[must_use]
    pub fn new(d: usize, radius: f64, surface: bool, ncandidates: usize, seed: u128) -> Self {
        let rng = seeded(seed);
        let cell_size = radius / (d as f64).sqrt();
        let grid_size: Vec<usize> = (0..d).map(|_| (1.0 / cell_size).ceil() as usize).collect();
        let cells: usize = grid_size.iter().product::<usize>() * d;
        Self {
            d,
            radius,
            radius_factor: if surface { 1.001 } else { 2.0 },
            surface,
            ncandidates,
            l_bounds: vec![0.0; d],
            u_bounds: vec![1.0; d],
            cell_size,
            grid_size,
            grid: vec![f32::NAN; cells],
            pool: Vec::new(),
            rng_seed: rng.clone(),
            rng,
            generated: 0,
        }
    }

    fn cell_index(&self, indices: &[usize]) -> usize {
        let mut flat = 0;
        for (k, &i) in indices.iter().enumerate() {
            flat = flat * self.grid_size[k] + i;
        }
        flat * self.d
    }

    fn indices(&self, p: &[f64]) -> Vec<usize> {
        (0..self.d)
            .map(|i| ((p[i] - self.l_bounds[i]) / self.cell_size) as usize)
            .collect()
    }

    fn in_limits(&self, p: &[f64]) -> bool {
        (0..self.d).all(|i| !(p[i] > self.u_bounds[i] || p[i] < self.l_bounds[i]))
    }

    fn in_neighborhood(&self, p: &[f64]) -> bool {
        let idx = self.indices(p);
        if !self.grid[self.cell_index(&idx)].is_nan() {
            return true;
        }
        let lo: Vec<usize> = idx.iter().map(|&i| i.saturating_sub(2)).collect();
        let hi: Vec<usize> = (0..self.d)
            .map(|k| (idx[k] + 3).min(self.grid_size[k]))
            .collect();
        let mut cur = lo.clone();
        loop {
            let base = self.cell_index(&cur);
            let cell = &self.grid[base..base + self.d];
            if !cell[0].is_nan() {
                let ssq: f64 = (0..self.d)
                    .map(|k| (p[k] - f64::from(cell[k])).powi(2))
                    .sum();
                if ssq < self.radius * self.radius {
                    return true;
                }
            }
            // odometer over the window
            let mut k = self.d;
            loop {
                if k == 0 {
                    return false;
                }
                k -= 1;
                cur[k] += 1;
                if cur[k] < hi[k] {
                    break;
                }
                cur[k] = lo[k];
            }
        }
    }

    fn add_sample(&mut self, p: &[f64], current: &mut Vec<Vec<f64>>) {
        self.pool.push(p.to_vec());
        let idx = self.indices(p);
        let base = self.cell_index(&idx);
        for k in 0..self.d {
            self.grid[base + k] = p[k] as f32;
        }
        current.push(p.to_vec());
    }

    fn candidates(&mut self, center: &[f64], radius: f64) -> Result<Vec<Vec<f64>>> {
        let (nc, d) = (self.ncandidates, self.d);
        let x = self.rng.standard_normal(&[nc, d]).to_vec();
        Ok((0..nc)
            .map(|c| {
                let row = &x[c * d..(c + 1) * d];
                let ssq: f64 = row.iter().map(|v| v * v).sum();
                let factor = if self.surface {
                    radius / ssq.sqrt()
                } else {
                    radius
                        * crate::special::gammainc(d as f64 / 2.0, ssq / 2.0).powf(1.0 / d as f64)
                        / ssq.sqrt()
                };
                (0..d).map(|k| center[k] + row[k] * factor).collect()
            })
            .collect())
    }

    /// `fill_space()`: draws until no more points fit.
    ///
    /// # Errors
    /// Never in practice; propagated from the generator.
    pub fn fill_space(&mut self) -> Result<Vec<Vec<f64>>> {
        self.random(usize::MAX)
    }
}

impl QmcEngine for PoissonDisk {
    fn dim(&self) -> usize {
        self.d
    }
    fn num_generated(&self) -> usize {
        self.generated
    }
    fn random(&mut self, n: usize) -> Result<Vec<Vec<f64>>> {
        if n == 0 || self.d == 0 {
            return Ok(Vec::new());
        }
        let mut current = Vec::new();
        let mut drawn = 0usize;
        if self.pool.is_empty() {
            let mut first = Vec::with_capacity(self.d);
            for k in 0..self.d {
                first.push(
                    self.rng
                        .uniform(self.l_bounds[k], self.u_bounds[k], &[1])?
                        .to_vec()[0],
                );
            }
            self.add_sample(&first, &mut current);
            drawn = 1;
        }
        while !self.pool.is_empty() && drawn < n {
            let len = i128::try_from(self.pool.len()).unwrap_or(i128::MAX);
            let idx = self.rng.integers::<i64>(0, len, &[1], false)?.to_vec()[0] as usize;
            let center = self.pool.remove(idx);
            let cands = self.candidates(&center, self.radius * self.radius_factor)?;
            for c in cands {
                if self.in_limits(&c) && !self.in_neighborhood(&c) {
                    self.add_sample(&c, &mut current);
                    drawn += 1;
                    if drawn >= n {
                        break;
                    }
                }
            }
        }
        self.generated += drawn;
        Ok(current)
    }
    fn reset(&mut self) {
        self.rng = self.rng_seed.clone();
        self.generated = 0;
        self.pool.clear();
        self.grid.fill(f32::NAN);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Multinomial and multivariate normal

/// `scipy.stats.qmc.MultinomialQMC(pvals, n_trials, engine)`: multinomial counts from a one-dimensional engine.
#[derive(Debug)]
pub struct MultinomialQmc<E: QmcEngine> {
    pvals: Vec<f64>,
    n_trials: usize,
    engine: E,
}

impl<E: QmcEngine> MultinomialQmc<E> {
    /// Counts with probabilities `pvals` over `n_trials` trials.
    ///
    /// # Errors
    /// `ValueError` for negative `pvals`, a sum other than one or an engine that is not one-dimensional.
    pub fn new(pvals: &[f64], n_trials: usize, engine: E) -> Result<Self> {
        if pvals.iter().any(|&p| p < 0.0) {
            return Err(value_error("Elements of pvals must be non-negative."));
        }
        if (pvals.iter().sum::<f64>() - 1.0).abs() > 1e-8 + 1e-5 {
            return Err(value_error("Elements of pvals must sum to 1."));
        }
        if engine.dim() != 1 {
            return Err(value_error("Dimension of `engine` must be 1."));
        }
        Ok(Self {
            pvals: pvals.to_vec(),
            n_trials,
            engine,
        })
    }

    /// `random(n)`: `n` count vectors.
    ///
    /// # Errors
    /// As [`QmcEngine::random`].
    pub fn random(&mut self, n: usize) -> Result<Vec<Vec<f64>>> {
        let mut cumulative = Vec::with_capacity(self.pvals.len());
        let mut acc = 0.0;
        for p in &self.pvals {
            acc += p;
            cumulative.push(acc);
        }
        if let Some(last) = cumulative.last_mut() {
            *last = 1.0;
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let draws = self.engine.random(self.n_trials)?;
            let mut counts = vec![0.0; self.pvals.len()];
            for row in &draws {
                let v = row[0];
                let idx = cumulative
                    .partition_point(|&c| c < v)
                    .min(self.pvals.len() - 1);
                counts[idx] += 1.0;
            }
            out.push(counts);
        }
        Ok(out)
    }
}

/// `scipy.stats.qmc.MultivariateNormalQMC(mean, cov, inv_transform, engine)`: normal points from a Sobol'-like engine.
#[derive(Debug)]
pub struct MultivariateNormalQmc<E: QmcEngine> {
    mean: Vec<f64>,
    root: Option<Vec<Vec<f64>>>,
    inv_transform: bool,
    engine: E,
}

impl<E: QmcEngine> MultivariateNormalQmc<E> {
    /// Points with the given mean and covariance (`None` for the identity); `engine` must have dimension `d` (or `2 ceil(d/2)`
    /// without `inv_transform`).
    ///
    /// # Errors
    /// `ValueError` for a covariance of the wrong shape, not symmetric or not positive semi-definite, or an engine of the wrong
    /// dimension.
    pub fn new(
        mean: &[f64],
        cov: Option<&[Vec<f64>]>,
        inv_transform: bool,
        engine: E,
    ) -> Result<Self> {
        let d = mean.len();
        let root = match cov {
            None => None,
            Some(c) => {
                if c.len() != d || c.iter().any(|r| r.len() != d) {
                    return Err(value_error(
                        "Dimension mismatch between mean and covariance.",
                    ));
                }
                for i in 0..d {
                    for j in 0..d {
                        if (c[i][j] - c[j][i]).abs() > 1e-8 + 1e-5 * c[j][i].abs() {
                            return Err(value_error("Covariance matrix is not symmetric."));
                        }
                    }
                }
                Some(cholesky_upper(c)?)
            }
        };
        let engine_dim = if inv_transform { d } else { 2 * d.div_ceil(2) };
        if engine.dim() != engine_dim {
            return Err(value_error(
                "Dimension of `engine` must be consistent with dimensions of mean and covariance.",
            ));
        }
        Ok(Self {
            mean: mean.to_vec(),
            root,
            inv_transform,
            engine,
        })
    }

    /// `random(n)`: `n` points.
    ///
    /// # Errors
    /// As [`QmcEngine::random`].
    pub fn random(&mut self, n: usize) -> Result<Vec<Vec<f64>>> {
        let d = self.mean.len();
        let base = self.engine.random(n)?;
        let samples: Vec<Vec<f64>> = if self.inv_transform {
            base.iter()
                .map(|r| {
                    r.iter()
                        .map(|&u| crate::special::ndtri(0.5 + (1.0 - 1e-10) * (u - 0.5)))
                        .collect()
                })
                .collect()
        } else {
            base.iter()
                .map(|r| {
                    let mut out = Vec::new();
                    for k in (0..r.len()).step_by(2) {
                        let rad = (-2.0 * r[k].ln()).sqrt();
                        let th = 2.0 * std::f64::consts::PI * r[k + 1];
                        out.push(rad * th.cos());
                        out.push(rad * th.sin());
                    }
                    out.truncate(d);
                    out
                })
                .collect()
        };
        Ok(samples
            .into_iter()
            .map(|s| match &self.root {
                Some(r) => (0..d)
                    .map(|j| (0..d).map(|i| s[i] * r[i][j]).sum::<f64>() + self.mean[j])
                    .collect(),
                None => s.iter().zip(&self.mean).map(|(a, m)| a + m).collect(),
            })
            .collect())
    }
}

/// The upper Cholesky factor `R` with `R^T R = c`, falling back to the symmetric eigendecomposition root when `c` is singular.
fn cholesky_upper(c: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    let d = c.len();
    let mut l = vec![vec![0.0; d]; d];
    let mut ok = true;
    'outer: for i in 0..d {
        for j in 0..=i {
            let s: f64 = (0..j).map(|k| l[i][k] * l[j][k]).sum();
            if i == j {
                let v = c[i][i] - s;
                if v <= 0.0 {
                    ok = false;
                    break 'outer;
                }
                l[i][i] = v.sqrt();
            } else {
                l[i][j] = (c[i][j] - s) / l[j][j];
            }
        }
    }
    if ok {
        return Ok((0..d).map(|i| (0..d).map(|j| l[j][i]).collect()).collect());
    }
    let flat: Vec<f64> = c.iter().flatten().copied().collect();
    let a = num_rs::ndarray::NdArray::from_vec(flat, &[d, d])?;
    let (w, v) = crate::linalg::eigh(&a, true)?;
    let w = w.to_vec();
    if w.iter().any(|&x| x < -1e-8) {
        return Err(value_error("Covariance matrix not PSD."));
    }
    let v = v.to_vec();
    // (eigvec * sqrt(eigval)).T
    Ok((0..d)
        .map(|i| {
            (0..d)
                .map(|j| v[j * d + i] * w[i].max(0.0).sqrt())
                .collect()
        })
        .collect())
}

/// A function of the rows of an array of inputs returning rows of outputs.
pub type VectorFunction<'a> = &'a dyn Fn(&[Vec<f64>]) -> Vec<Vec<f64>>;

/// The first- and total-order Sobol' indices of [`sobol_indices`], each indexed `[output][input]` (SciPy squeezes a single output away).
#[derive(Clone, Debug, PartialEq)]
pub struct SobolIndices {
    /// First-order indices.
    pub first_order: Vec<Vec<f64>>,
    /// Total-order indices.
    pub total_order: Vec<Vec<f64>>,
}

/// `scipy.stats.sobol_indices(func=, n=, dists=, method='saltelli_2010', rng=seed)`: variance-based sensitivity indices of
/// `func`, which takes the `d x m` array of inputs (as rows) and returns the `s x m` array of outputs. The inputs are
/// `ppfs[k]` applied to the points of a scrambled 64-bit Sobol' sequence.
///
/// # Errors
/// `ValueError` if `n` is not a power of two, or the function returns the wrong shape.
pub fn sobol_indices(
    func: VectorFunction<'_>,
    n: usize,
    ppfs: &[&dyn Fn(f64) -> f64],
    seed: u128,
) -> Result<SobolIndices> {
    if !n.is_power_of_two() {
        return Err(value_error(
            "The balance properties of Sobol' points require 'n' to be a power of 2.",
        ));
    }
    let d = ppfs.len();
    let mut engine = Sobol::new(2 * d, true, Some(64), seed)?;
    let pts = engine.random(n)?;
    // A = first d columns, B = last d columns, as d x n
    let col = |k: usize| -> Vec<f64> { (0..n).map(|r| ppfs[k % d](pts[r][k])).collect() };
    let a: Vec<Vec<f64>> = (0..d).map(&col).collect();
    let b: Vec<Vec<f64>> = (d..2 * d).map(&col).collect();
    let f_a = func(&a);
    let f_b = func(&b);
    if f_a.is_empty() || f_a[0].len() != n {
        return Err(value_error(
            "'func' output should have a shape ``(s, -1)`` with ``s`` the number of output.",
        ));
    }
    let outputs = f_a.len();
    // AB_i = A with row i replaced by B's
    let f_ab: Vec<Vec<Vec<f64>>> = (0..d)
        .map(|i| {
            let mut ab = a.clone();
            ab[i] = b[i].clone();
            func(&ab)
        })
        .collect();
    let mut first = vec![vec![0.0; d]; outputs];
    let mut total = vec![vec![0.0; d]; outputs];
    for o in 0..outputs {
        let mean = f_a[o].iter().chain(&f_b[o]).sum::<f64>() / (2 * n) as f64;
        let fa: Vec<f64> = f_a[o].iter().map(|v| v - mean).collect();
        let fb: Vec<f64> = f_b[o].iter().map(|v| v - mean).collect();
        let var = fa.iter().chain(&fb).map(|v| v * v).sum::<f64>() / (2 * n) as f64
            - (fa.iter().chain(&fb).sum::<f64>() / (2 * n) as f64).powi(2);
        for i in 0..d {
            let fab: Vec<f64> = f_ab[i][o].iter().map(|v| v - mean).collect();
            let s = (0..n).map(|r| fb[r] * (fab[r] - fa[r])).sum::<f64>() / n as f64 / var;
            let st = 0.5 * (0..n).map(|r| (fa[r] - fab[r]).powi(2)).sum::<f64>() / n as f64 / var;
            first[o][i] = if s.is_finite() { s } else { 0.0 };
            total[o][i] = if st.is_finite() { st } else { 0.0 };
        }
    }
    Ok(SobolIndices {
        first_order: first,
        total_order: total,
    })
}

/// An engine that [`crate::integrate::qmc_quad`] can restart with an independent scrambling.
pub trait QuadEngine: QmcEngine + Sized {
    /// Spawns `n` independent generators from this engine's own generator.
    ///
    /// # Errors
    /// Propagated from the generator.
    fn spawn_rngs(&mut self, n: usize) -> Result<Vec<Generator<PCG64>>>;
    /// A new engine of the same kind and settings drawing from `rng`.
    ///
    /// # Errors
    /// As the engine's constructor.
    fn rebuild(&self, rng: Generator<PCG64>) -> Result<Self>;
}

impl QuadEngine for Sobol {
    fn spawn_rngs(&mut self, n: usize) -> Result<Vec<Generator<PCG64>>> {
        self.rng.spawn(n)
    }
    fn rebuild(&self, mut rng: Generator<PCG64>) -> Result<Self> {
        // an engine handed a generator spawns its own child from it
        let child = rng.spawn(1)?.pop().unwrap_or(rng);
        Self::from_generator(self.d, self.scramble_flag, Some(self.bits), child)
    }
}

impl QuadEngine for LatinHypercube {
    fn spawn_rngs(&mut self, n: usize) -> Result<Vec<Generator<PCG64>>> {
        self.rng.spawn(n)
    }
    fn rebuild(&self, mut rng: Generator<PCG64>) -> Result<Self> {
        let child = rng.spawn(1)?.pop().unwrap_or(rng);
        Ok(Self {
            d: self.d,
            scramble: true,
            rng_seed: child.clone(),
            rng: child,
            generated: 0,
        })
    }
}
