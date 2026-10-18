//! Merges two sorted lists into one sorted permutation.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lamrg` creates a permutation `index` that merges two already-sorted
//! sub-sequences of `a` into a single sorted sequence, without moving any
//! elements of `a` itself.
//!
//! `a` holds `n1 + n2` elements: the first sub-sequence occupies its first
//! `n1` entries, the second the remaining `n2`. Each sub-sequence is sorted
//! ascending if its stride (`dtrd1`/`dtrd2`) is positive, descending if
//! negative — `lamrg` reads each accordingly (starting from the low end for
//! an ascending run, the high end for a descending one) so both are walked
//! in ascending order regardless of which way they're stored.
//!
//! # Arguments
//! - `n1`, `n2`: The lengths of the first and second sub-sequences.
//! - `a`: The array holding both sub-sequences, dimension `n1 + n2`.
//! - `dtrd1`, `dtrd2`: The stride (sign gives the sort direction) of each
//!   sub-sequence.
//! - `index`: Output permutation (out), dimension `n1 + n2`. `a[index[i]]`
//!   for `i = 0..n1+n2` visits every element of `a` in sorted order.
//!
//! # Note
//! Real only — there is no complex form in the reference, since sorting is
//! not a meaningful operation on complex numbers. This function is part of
//! the LAPACK library.

use fortran_array::prelude::*;

/// Real Single Precision implementation of lamrg
pub fn slamrg(
    n1: i32,
    n2: i32,
    a: &FortranArray<f32>,
    dtrd1: i32,
    dtrd2: i32,
    index: &mut FortranArray<i32>,
) {
    lamrg_slices(n1, n2, a.get_data(), dtrd1, dtrd2, index.get_data_mut());
}

/// Real Double Precision implementation of lamrg
pub fn dlamrg(
    n1: i32,
    n2: i32,
    a: &FortranArray<f64>,
    dtrd1: i32,
    dtrd2: i32,
    index: &mut FortranArray<i32>,
) {
    lamrg_slices(n1, n2, a.get_data(), dtrd1, dtrd2, index.get_data_mut());
}

/// Generic kernel, shared by both precisions.
#[allow(clippy::cast_sign_loss)]
pub(crate) fn lamrg_slices<T: RealScalar>(
    n1: i32,
    n2: i32,
    a: &[T],
    dtrd1: i32,
    dtrd2: i32,
    index: &mut [i32],
) {
    let at = |k: i32| a[(k - 1) as usize];
    let mut n1sv = n1;
    let mut n2sv = n2;
    let mut ind1 = if dtrd1 > 0 { 1 } else { n1 };
    let mut ind2 = if dtrd2 > 0 { 1 + n1 } else { n1 + n2 };
    let mut i = 1;

    while n1sv > 0 && n2sv > 0 {
        if at(ind1) <= at(ind2) {
            index[(i - 1) as usize] = ind1;
            i += 1;
            ind1 += dtrd1;
            n1sv -= 1;
        } else {
            index[(i - 1) as usize] = ind2;
            i += 1;
            ind2 += dtrd2;
            n2sv -= 1;
        }
    }

    if n1sv == 0 {
        for _ in 1..=n2sv {
            index[(i - 1) as usize] = ind2;
            i += 1;
            ind2 += dtrd2;
        }
    } else {
        for _ in 1..=n1sv {
            index[(i - 1) as usize] = ind1;
            i += 1;
            ind1 += dtrd1;
        }
    }
}
