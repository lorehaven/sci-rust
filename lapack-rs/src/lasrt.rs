//! Sorts a vector of numbers into increasing or decreasing order.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lasrt` sorts `d(1..n)` in place, using Quick Sort with an explicit stack
//! (reverting to insertion sort on partitions of at most 20 elements).
//!
//! # Arguments
//! - `id`: [`SortOrder::Increasing`] or [`SortOrder::Decreasing`].
//! - `n`: The length of the array. Must be `>= 0`.
//! - `d`: `[in,out]` - the array to be sorted, dimension `n`.
//!
//! # Errors
//! Argument 2 (`n`) is rejected when negative. The reference's `ID` check
//! (`INFO = -1`) cannot occur, since [`SortOrder`] has no invalid value.
//!
//! # Note
//! The pivot choice (median of first, middle and last) and the stack
//! discipline follow the reference exactly, so the result for inputs with
//! ties or NaNs matches it. This function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::options::SortOrder;

/// Real Single Precision implementation of lasrt
///
/// # Errors
///
/// This function validates its arguments.
pub fn slasrt(id: SortOrder, n: i32, d: &mut FortranArray<f32>) -> Result<()> {
    lasrt(id, n, d)
}

/// Real Double Precision implementation of lasrt
///
/// # Errors
///
/// This function validates its arguments.
pub fn dlasrt(id: SortOrder, n: i32, d: &mut FortranArray<f64>) -> Result<()> {
    lasrt(id, n, d)
}

/// Partitions at most this long are finished with insertion sort.
const SELECT: i32 = 20;

fn lasrt<T: RealScalar>(id: SortOrder, n: i32, d: &mut FortranArray<T>) -> Result<()> {
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    }
    if n <= 1 {
        return Ok(());
    }
    let decreasing = id == SortOrder::Decreasing;

    let mut stack: Vec<(i32, i32)> = Vec::with_capacity(32);
    stack.push((1, n));

    while let Some((start, endd)) = stack.pop() {
        if endd - start <= SELECT && endd - start > 0 {
            // Insertion sort on d(start..endd).
            for i in (start + 1)..=endd {
                let mut j = i;
                while j > start {
                    let out_of_order = if decreasing {
                        d[j] > d[j - 1]
                    } else {
                        d[j] < d[j - 1]
                    };
                    if !out_of_order {
                        break;
                    }
                    let t = d[j];
                    d[j] = d[j - 1];
                    d[j - 1] = t;
                    j -= 1;
                }
            }
        } else if endd - start > SELECT {
            // Median-of-three pivot.
            let d1 = d[start];
            let d2 = d[endd];
            let d3 = d[i32::midpoint(start, endd)];
            let dmnmx = if d1 < d2 {
                if d3 < d1 {
                    d1
                } else if d3 < d2 {
                    d3
                } else {
                    d2
                }
            } else if d3 < d2 {
                d2
            } else if d3 < d1 {
                d3
            } else {
                d1
            };

            let mut i = start - 1;
            let mut j = endd + 1;
            loop {
                loop {
                    j -= 1;
                    let keep = if decreasing {
                        d[j] < dmnmx
                    } else {
                        d[j] > dmnmx
                    };
                    if !keep {
                        break;
                    }
                }
                loop {
                    i += 1;
                    let keep = if decreasing {
                        d[i] > dmnmx
                    } else {
                        d[i] < dmnmx
                    };
                    if !keep {
                        break;
                    }
                }
                if i < j {
                    let t = d[i];
                    d[i] = d[j];
                    d[j] = t;
                } else {
                    break;
                }
            }

            // Push the larger partition first so the smaller is handled next.
            if j - start > endd - j - 1 {
                stack.push((start, j));
                stack.push((j + 1, endd));
            } else {
                stack.push((j + 1, endd));
                stack.push((start, j));
            }
        }
    }
    Ok(())
}
