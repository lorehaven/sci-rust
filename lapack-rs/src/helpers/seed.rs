//! The test-matrix generators thread their 4-element seed through as a
//! `FortranArray`; `larnv` takes it as `[i32; 4]`.

use fortran_array::prelude::*;

/// `*LARNV` with the seed held in a `FortranArray`, updated in place.
pub fn larnv_seed<T: Number>(
    f: impl Fn(i32, &mut [i32; 4], i32, &mut FortranArray<T>),
    idist: i32,
    iseed: &mut FortranArray<i32>,
    n: i32,
    x: &mut FortranArray<T>,
) {
    let d = iseed.get_data_mut();
    let mut s = [d[0], d[1], d[2], d[3]];
    f(idist, &mut s, n, x);
    d[..4].copy_from_slice(&s);
}
