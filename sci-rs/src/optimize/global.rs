//! Global optimisation: `differential_evolution` with the `best1bin` strategy. A run is reproducible for a seed, but the numbers are
//! drawn differently from NumPy's, so only the quality of the result (not the path) is comparable with SciPy's.

#![allow(clippy::needless_range_loop)]

use super::minimize::{Bounds, OptimizeResult};
use crate::{ErrorKind, NumError, Result};

/// A small seeded generator (splitmix64).
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform on `[0, 1)`.
    fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn below(&mut self, n: usize) -> usize {
        (self.uniform() * n as f64) as usize
    }
}

/// The options of [`differential_evolution`].
#[derive(Clone, Debug)]
pub struct DeOptions {
    /// The seed of the generator.
    pub seed: u64,
    /// The population is `popsize * n` members (`15`).
    pub popsize: usize,
    /// The largest number of generations (`1000`).
    pub maxiter: usize,
    /// Stop when `std(energies) <= atol + tol * |mean(energies)|` (`0.01`).
    pub tol: f64,
    /// Absolute tolerance of that test (`0`).
    pub atol: f64,
    /// The range of the mutation constant, dithered per generation (`(0.5, 1.0)`).
    pub mutation: (f64, f64),
    /// The probability of taking a parameter from the mutant (`0.7`).
    pub recombination: f64,
}

impl Default for DeOptions {
    fn default() -> Self {
        Self {
            seed: 0,
            popsize: 15,
            maxiter: 1000,
            tol: 0.01,
            atol: 0.0,
            mutation: (0.5, 1.0),
            recombination: 0.7,
        }
    }
}

/// `scipy.optimize.differential_evolution(fun, bounds)` with the `best1bin` strategy.
///
/// # Errors
/// `ValueError` for empty or reversed bounds.
pub fn differential_evolution(
    mut fun: impl FnMut(&[f64]) -> f64,
    bounds: &Bounds,
    options: &DeOptions,
) -> Result<OptimizeResult> {
    let n = bounds.lb.len();
    if n == 0
        || bounds.ub.len() != n
        || bounds
            .lb
            .iter()
            .zip(&bounds.ub)
            .any(|(l, u)| l.partial_cmp(u) != Some(std::cmp::Ordering::Less))
    {
        return Err(NumError::new(
            ErrorKind::Value,
            "bounds must be finite (lb, ub) pairs with lb < ub",
        ));
    }
    let size = (options.popsize * n).max(5);
    let mut rng = Rng(options.seed);
    // Latin hypercube sampling of the initial population
    let mut pop: Vec<Vec<f64>> = vec![vec![0.0; n]; size];
    for j in 0..n {
        let mut perm: Vec<usize> = (0..size).collect();
        for i in (1..size).rev() {
            perm.swap(i, rng.below(i + 1));
        }
        for i in 0..size {
            let u = (perm[i] as f64 + rng.uniform()) / size as f64;
            pop[i][j] = bounds.lb[j] + u * (bounds.ub[j] - bounds.lb[j]);
        }
    }
    let mut nfev = 0usize;
    let mut energy: Vec<f64> = pop
        .iter()
        .map(|m| {
            nfev += 1;
            fun(m)
        })
        .collect();
    let mut nit = 0usize;
    let mut converged = false;
    for generation in 0..options.maxiter {
        nit = generation + 1;
        let best = (0..size)
            .min_by(|&a, &b| energy[a].total_cmp(&energy[b]))
            .unwrap_or(0);
        let f_scale =
            options.mutation.0 + rng.uniform() * (options.mutation.1 - options.mutation.0);
        for i in 0..size {
            let (r1, r2) = loop {
                let (a, b) = (rng.below(size), rng.below(size));
                if a != b && a != i && b != i {
                    break (a, b);
                }
            };
            let forced = rng.below(n);
            let trial: Vec<f64> = (0..n)
                .map(|j| {
                    if j == forced || rng.uniform() < options.recombination {
                        let v = pop[best][j] + f_scale * (pop[r1][j] - pop[r2][j]);
                        if v < bounds.lb[j] || v > bounds.ub[j] {
                            bounds.lb[j] + rng.uniform() * (bounds.ub[j] - bounds.lb[j])
                        } else {
                            v
                        }
                    } else {
                        pop[i][j]
                    }
                })
                .collect();
            nfev += 1;
            let e = fun(&trial);
            if e < energy[i] {
                energy[i] = e;
                pop[i] = trial;
            }
        }
        let mean = energy.iter().sum::<f64>() / size as f64;
        let std = (energy.iter().map(|e| (e - mean).powi(2)).sum::<f64>() / size as f64).sqrt();
        if std <= options.atol + options.tol * mean.abs() {
            converged = true;
            break;
        }
    }
    let best = (0..size)
        .min_by(|&a, &b| energy[a].total_cmp(&energy[b]))
        .unwrap_or(0);
    Ok(OptimizeResult {
        x: pop[best].clone(),
        fun: energy[best],
        jac: None,
        hess_inv: None,
        nit,
        nfev,
        njev: 0,
        status: i32::from(!converged),
        success: converged,
        message: if converged {
            "Optimization terminated successfully.".to_string()
        } else {
            "Maximum number of iterations has been exceeded.".to_string()
        },
        final_simplex: None,
    })
}
