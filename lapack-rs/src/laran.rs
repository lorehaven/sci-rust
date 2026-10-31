//! Returns a random real number from a uniform `(0, 1)` distribution.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `laran` is the test-matrix generators' linear congruential generator
//! (`TESTING/MATGEN`), the one [`crate::larnd`] and every `lat*`/`lag*`
//! routine draw from. It multiplies the 48-bit seed, held as four 12-bit
//! integers, by a fixed multiplier modulo 2^48 and converts the result to a
//! real in `(0, 1)`; when rounding would produce exactly `1.0` it iterates
//! again, as the reference does. The forms are `slaran` and `dlaran`.
//! (This is a different generator from [`crate::laruv`], which `larnv`
//! uses.)
//!
//! # Arguments
//! - `iseed`: `[in,out]` the seed, four integers in `0..=4095` with
//!   `iseed[3]` odd; updated in place. At least four elements.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::suboptimal_flops
)]

use fortran_array::prelude::*;

const M1: i32 = 494;
const M2: i32 = 322;
const M3: i32 = 2508;
const M4: i32 = 2549;
const IPW2: i32 = 4096;

/// One step of the generator; returns the new seed and `R * (it1 + R * (...))`
/// as exact integers for the caller to scale.
fn step(iseed: &mut [i32]) -> [i32; 4] {
    let mut it4 = iseed[3] * M4;
    let mut it3 = it4 / IPW2;
    it4 -= IPW2 * it3;
    it3 = it3 + iseed[2] * M4 + iseed[3] * M3;
    let mut it2 = it3 / IPW2;
    it3 -= IPW2 * it2;
    it2 = it2 + iseed[1] * M4 + iseed[2] * M3 + iseed[3] * M2;
    let mut it1 = it2 / IPW2;
    it2 -= IPW2 * it1;
    it1 = it1 + iseed[0] * M4 + iseed[1] * M3 + iseed[2] * M2 + iseed[3] * M1;
    it1 %= IPW2;
    iseed[..4].copy_from_slice(&[it1, it2, it3, it4]);
    [it1, it2, it3, it4]
}

macro_rules! laran {
    ($(#[$doc:meta])* $name:ident, $t:ty) => {
        $(#[$doc])*
        #[must_use]
        pub fn $name(iseed: &mut FortranArray<i32>) -> $t {
            let r: $t = 1.0 / (IPW2 as $t);
            loop {
                let [it1, it2, it3, it4] = step(iseed.get_data_mut());
                let out = r
                    * (f64::from(it1) as $t
                        + r * (f64::from(it2) as $t
                            + r * (f64::from(it3) as $t + r * (f64::from(it4) as $t))));
                if out != 1.0 {
                    return out;
                }
            }
        }
    };
}

laran!(
    /// Real Single Precision implementation of `laran`
    slaran,
    f32
);
laran!(
    /// Real Double Precision implementation of `laran`
    dlaran,
    f64
);
