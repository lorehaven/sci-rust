//! `scipy.stats.CensoredData`: a sample with left-, right- and interval-censored values.

use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// A sample in which some values are known only to lie below, above or between bounds (`scipy.stats.CensoredData`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CensoredData {
    /// The exactly observed values.
    pub uncensored: Vec<f64>,
    /// Upper bounds of left-censored values.
    pub left: Vec<f64>,
    /// Lower bounds of right-censored values.
    pub right: Vec<f64>,
    /// Finite intervals `[low, high]` with `low < high`.
    pub interval: Vec<[f64; 2]>,
}

fn finite(a: &[f64], name: &str, allow_inf: bool) -> Result<()> {
    if a.iter().any(|v| v.is_nan()) {
        return Err(value_error(format!("`{name}` must not contain nan.")));
    }
    if !allow_inf && a.iter().any(|v| v.is_infinite()) {
        return Err(value_error(format!(
            "`{name}` must contain only finite values."
        )));
    }
    Ok(())
}

impl CensoredData {
    /// `CensoredData(uncensored, left=, right=, interval=)`; intervals with equal ends are exact values, with an infinite end
    /// they are one-sided.
    ///
    /// # Errors
    /// `ValueError` for NaNs, infinite values outside `interval`, an interval with both ends infinite or reversed.
    pub fn new(
        uncensored: &[f64],
        left: &[f64],
        right: &[f64],
        interval: &[[f64; 2]],
    ) -> Result<Self> {
        finite(uncensored, "uncensored", false)?;
        finite(left, "left", false)?;
        finite(right, "right", false)?;
        let mut d = Self {
            uncensored: uncensored.to_vec(),
            left: left.to_vec(),
            right: right.to_vec(),
            interval: Vec::new(),
        };
        for iv in interval {
            if iv[0].is_nan() || iv[1].is_nan() {
                return Err(value_error("`interval` must not contain nan."));
            }
            if iv[0].is_infinite() && iv[1].is_infinite() {
                return Err(value_error(
                    "In each row in `interval`, both values must not be infinite.",
                ));
            }
            if iv[0] > iv[1] {
                return Err(value_error(
                    "In each row of `interval`, the left value must not exceed the right value.",
                ));
            }
        }
        for iv in interval {
            if iv[0] == iv[1] {
                d.uncensored.push(iv[0]);
            }
        }
        for iv in interval {
            if iv[0].is_infinite() {
                d.left.push(iv[1]);
            }
        }
        for iv in interval {
            if iv[1].is_infinite() {
                d.right.push(iv[0]);
            }
        }
        d.interval = interval
            .iter()
            .filter(|iv| iv[0].is_finite() && iv[1].is_finite() && iv[0] != iv[1])
            .copied()
            .collect();
        Ok(d)
    }

    fn split(x: &[f64], censored: &[bool]) -> Result<(Vec<f64>, Vec<f64>)> {
        if x.iter().any(|v| !v.is_finite()) {
            return Err(value_error("`x` must not contain nan or inf."));
        }
        if x.len() != censored.len() {
            return Err(value_error("`x` and `censored` must have the same length."));
        }
        let keep = x
            .iter()
            .zip(censored)
            .filter(|&(_, &c)| !c)
            .map(|(&v, _)| v)
            .collect();
        let cens = x
            .iter()
            .zip(censored)
            .filter(|&(_, &c)| c)
            .map(|(&v, _)| v)
            .collect();
        Ok((keep, cens))
    }

    /// `CensoredData.right_censored(x, censored)`.
    ///
    /// # Errors
    /// `ValueError` for non-finite `x` or mismatched lengths.
    pub fn right_censored(x: &[f64], censored: &[bool]) -> Result<Self> {
        let (u, c) = Self::split(x, censored)?;
        Self::new(&u, &[], &c, &[])
    }

    /// `CensoredData.left_censored(x, censored)`.
    ///
    /// # Errors
    /// `ValueError` for non-finite `x` or mismatched lengths.
    pub fn left_censored(x: &[f64], censored: &[bool]) -> Result<Self> {
        let (u, c) = Self::split(x, censored)?;
        Self::new(&u, &c, &[], &[])
    }

    /// `CensoredData.interval_censored(low, high)`.
    ///
    /// # Errors
    /// `ValueError` for NaNs, mismatched lengths or invalid intervals.
    pub fn interval_censored(low: &[f64], high: &[f64]) -> Result<Self> {
        finite(low, "low", true)?;
        finite(high, "high", true)?;
        if low.len() != high.len() {
            return Err(value_error("`low` and `high` must have the same length."));
        }
        let iv: Vec<[f64; 2]> = low.iter().zip(high).map(|(&a, &b)| [a, b]).collect();
        Self::new(&[], &[], &[], &iv)
    }

    /// The number of values.
    #[must_use]
    pub fn len(&self) -> usize {
        self.uncensored.len() + self.left.len() + self.right.len() + self.interval.len()
    }

    /// Whether there are no values.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// `num_censored()`.
    #[must_use]
    pub fn num_censored(&self) -> usize {
        self.left.len() + self.right.len() + self.interval.len()
    }

    /// `_uncensor()`: the data with every censored value replaced by its bound (the midpoint for intervals).
    #[must_use]
    pub fn uncensor(&self) -> Vec<f64> {
        let mut out = self.uncensored.clone();
        out.extend(&self.left);
        out.extend(&self.right);
        out.extend(self.interval.iter().map(|iv| 0.5 * (iv[0] + iv[1])));
        out
    }

    /// `_supported(a, b)`: the part of the data that can lie in the open interval `(a, b)`.
    #[must_use]
    pub fn supported(&self, a: f64, b: f64) -> Self {
        Self {
            uncensored: self
                .uncensored
                .iter()
                .copied()
                .filter(|&v| a < v && v < b)
                .collect(),
            left: self.left.iter().copied().filter(|&v| a < v).collect(),
            right: self.right.iter().copied().filter(|&v| v < b).collect(),
            interval: self
                .interval
                .iter()
                .copied()
                .filter(|iv| a < iv[1] && iv[0] < b)
                .collect(),
        }
    }

    /// `data - c`.
    #[must_use]
    pub fn sub(&self, c: f64) -> Self {
        self.map(|v| v - c)
    }

    /// `data / c`.
    #[must_use]
    pub fn div(&self, c: f64) -> Self {
        self.map(|v| v / c)
    }

    fn map(&self, f: impl Fn(f64) -> f64) -> Self {
        Self {
            uncensored: self.uncensored.iter().map(|&v| f(v)).collect(),
            left: self.left.iter().map(|&v| f(v)).collect(),
            right: self.right.iter().map(|&v| f(v)).collect(),
            interval: self
                .interval
                .iter()
                .map(|iv| [f(iv[0]), f(iv[1])])
                .collect(),
        }
    }
}
