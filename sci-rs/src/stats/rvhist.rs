//! `scipy.stats.rv_histogram`: the distribution with a piecewise-constant density given by a histogram.

use super::dist::ContinuousDist;
use crate::{ErrorKind, NumError, Result};

/// A distribution defined by a histogram: constant density within each bin (`scipy.stats.rv_histogram`).
#[derive(Clone, Debug)]
pub struct RvHistogram {
    bins: Vec<f64>,
    /// The density of each bin, normalised to integrate to one.
    hpdf: Vec<f64>,
    /// The distribution function at each bin edge.
    hcdf: Vec<f64>,
}

impl RvHistogram {
    /// Builds the distribution from bin contents and the `n + 1` increasing bin edges (the return value of `numpy.histogram`).
    /// With `density` false the contents are counts and are divided by the bin widths; with `None` the contents are taken as a
    /// density, as SciPy does (with a warning when the widths vary).
    ///
    /// # Errors
    /// `ValueError` if the lengths do not match, the edges do not increase or the total weight is not positive.
    pub fn new(hist: &[f64], bins: &[f64], density: Option<bool>) -> Result<Self> {
        let bad = |m: &str| NumError::new(ErrorKind::Value, m.to_string());
        if hist.len() + 1 != bins.len() || hist.is_empty() {
            return Err(bad(
                "Number of elements in histogram content and histogram boundaries do not match, expected n and n+1.",
            ));
        }
        let widths: Vec<f64> = bins.windows(2).map(|w| w[1] - w[0]).collect();
        if widths.iter().any(|&w| w.is_nan() || w <= 0.0) {
            return Err(bad("the bin edges must increase"));
        }
        let mut pdf = hist.to_vec();
        if density == Some(false) {
            for (p, w) in pdf.iter_mut().zip(&widths) {
                *p /= w;
            }
        }
        let total: f64 = pdf.iter().zip(&widths).map(|(p, w)| p * w).sum();
        if total.is_nan() || total <= 0.0 {
            return Err(bad("the histogram must have positive weight"));
        }
        for p in &mut pdf {
            *p /= total;
        }
        let mut hcdf = vec![0.0];
        let mut acc = 0.0;
        for (p, w) in pdf.iter().zip(&widths) {
            acc += p * w;
            hcdf.push(acc);
        }
        Ok(Self {
            bins: bins.to_vec(),
            hpdf: pdf,
            hcdf,
        })
    }

    fn raw_moment(&self, n: i32) -> f64 {
        let m = f64::from(n + 1);
        self.hpdf
            .iter()
            .enumerate()
            .map(|(i, p)| p * (self.bins[i + 1].powf(m) - self.bins[i].powf(m)) / m)
            .sum()
    }
}

/// `numpy.interp(x, xp, fp)` for increasing `xp` (flat extension outside).
fn interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    if x <= xp[0] {
        return fp[0];
    }
    let last = xp.len() - 1;
    if x >= xp[last] {
        return fp[last];
    }
    let j = xp.partition_point(|&v| v <= x) - 1;
    let slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    fp[j] + slope * (x - xp[j])
}

impl ContinuousDist for RvHistogram {
    fn support(&self) -> (f64, f64) {
        (self.bins[0], self.bins[self.bins.len() - 1])
    }
    fn pdf0(&self, x: f64) -> f64 {
        let k = self.bins.partition_point(|&b| b <= x);
        if k == 0 || k > self.hpdf.len() {
            0.0
        } else {
            self.hpdf[k - 1]
        }
    }
    fn cdf0(&self, x: f64) -> f64 {
        interp(x, &self.bins, &self.hcdf)
    }
    fn ppf0(&self, q: f64) -> f64 {
        interp(q, &self.hcdf, &self.bins)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let m = [
            self.raw_moment(1),
            self.raw_moment(2),
            self.raw_moment(3),
            self.raw_moment(4),
        ];
        let var = m[1] - m[0] * m[0];
        let c3 = m[2] - 3.0 * m[0] * m[1] + 2.0 * m[0].powi(3);
        let c4 = m[3] - 4.0 * m[0] * m[2] + 6.0 * m[0] * m[0] * m[1] - 3.0 * m[0].powi(4);
        (m[0], var, c3 / var.powf(1.5), c4 / (var * var) - 3.0)
    }
    fn entropy0(&self) -> f64 {
        -self
            .hpdf
            .iter()
            .enumerate()
            .filter(|&(_, &p)| p > 0.0)
            .map(|(i, &p)| p * p.ln() * (self.bins[i + 1] - self.bins[i]))
            .sum::<f64>()
    }
}
