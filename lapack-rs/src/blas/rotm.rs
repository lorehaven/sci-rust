//! Modified Givens rotations (`srotm`, `drotm`, `srotmg`, `drotmg`).

#![allow(
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::imprecise_flops,
    clippy::suboptimal_flops,
    clippy::unreadable_literal
)]

use fortran_array::prelude::*;

macro_rules! rotm_impl {
    ($(#[$doc:meta])* $name:ident, $t:ty) => {
        $(#[$doc])*
        pub fn $name(
            n: i32, dx: &mut FortranArray<$t>, incx: i32, dy: &mut FortranArray<$t>, incy: i32,
            dparam: &FortranArray<$t>,
        ) {
            let zero = 0.0 as $t;
            let dflag = dparam[1];
            if n <= 0 || dflag + (2.0 as $t) == zero {
                return;
            }
            let (h11, h12, h21, h22) = (dparam[2], dparam[4], dparam[3], dparam[5]);
            let step = |w: $t, z: $t| -> ($t, $t) {
                if dflag < zero {
                    (w * h11 + z * h12, w * h21 + z * h22)
                } else if dflag == zero {
                    (w + z * h12, w * h21 + z)
                } else {
                    (w * h11 + z, -w + h22 * z)
                }
            };
            if incx == incy && incx > 0 {
                let nsteps = n * incx;
                let mut i = 1;
                while i <= nsteps {
                    let (w, z) = (dx[i], dy[i]);
                    let (a, b) = step(w, z);
                    dx[i] = a;
                    dy[i] = b;
                    i += incx;
                }
            } else {
                let mut kx = 1;
                let mut ky = 1;
                if incx < 0 {
                    kx = 1 + (1 - n) * incx;
                }
                if incy < 0 {
                    ky = 1 + (1 - n) * incy;
                }
                for _ in 1..=n {
                    let (w, z) = (dx[kx], dy[ky]);
                    let (a, b) = step(w, z);
                    dx[kx] = a;
                    dy[ky] = b;
                    kx += incx;
                    ky += incy;
                }
            }
        }
    };
}
rotm_impl!(
    /// Real Single Precision implementation of rotm
    srotm,
    f32
);
rotm_impl!(
    /// Real Double Precision implementation of rotm
    drotm,
    f64
);

macro_rules! rotmg_impl {
    ($(#[$doc:meta])* $name:ident, $t:ty, $gamsq:expr, $rgamsq:expr) => {
        $(#[$doc])*
        pub fn $name(dd1: &mut $t, dd2: &mut $t, dx1: &mut $t, dy1: $t, dparam: &mut FortranArray<$t>) {
            let (zero, one, two) = (0.0 as $t, 1.0 as $t, 2.0 as $t);
            let gam = 4096.0 as $t;
            let gamsq = $gamsq as $t;
            let rgamsq = $rgamsq as $t;
            let mut dflag;
            let mut dh11 = zero;
            let mut dh12 = zero;
            let mut dh21 = zero;
            let mut dh22 = zero;
            if *dd1 < zero {
                dflag = -one;
                dh11 = zero;
                dh12 = zero;
                dh21 = zero;
                dh22 = zero;
                *dd1 = zero;
                *dd2 = zero;
                *dx1 = zero;
            } else {
                let dp2 = *dd2 * dy1;
                if dp2 == zero {
                    dflag = -two;
                    dparam[1] = dflag;
                    return;
                }
                let dp1 = *dd1 * *dx1;
                let dq2 = dp2 * dy1;
                let dq1 = dp1 * *dx1;
                if dq1.abs() > dq2.abs() {
                    dh21 = -dy1 / *dx1;
                    dh12 = dp2 / dp1;
                    let du = one - dh12 * dh21;
                    if du > zero {
                        dflag = zero;
                        *dd1 /= du;
                        *dd2 /= du;
                        *dx1 *= du;
                    } else {
                        dflag = -one;
                        dh11 = zero;
                        dh12 = zero;
                        dh21 = zero;
                        dh22 = zero;
                        *dd1 = zero;
                        *dd2 = zero;
                        *dx1 = zero;
                    }
                } else if dq2 < zero {
                    dflag = -one;
                    dh11 = zero;
                    dh12 = zero;
                    dh21 = zero;
                    dh22 = zero;
                    *dd1 = zero;
                    *dd2 = zero;
                    *dx1 = zero;
                } else {
                    dflag = one;
                    dh11 = dp1 / dp2;
                    dh22 = *dx1 / dy1;
                    let du = one + dh11 * dh22;
                    let dtemp = *dd2 / du;
                    *dd2 = *dd1 / du;
                    *dd1 = dtemp;
                    *dx1 = dy1 * du;
                }
                if *dd1 != zero {
                    while *dd1 <= rgamsq || *dd1 >= gamsq {
                        if dflag == zero {
                            dh11 = one;
                            dh22 = one;
                            dflag = -one;
                        } else if dflag == one {
                            dh21 = -one;
                            dh12 = one;
                            dflag = -one;
                        }
                        if *dd1 <= rgamsq {
                            *dd1 *= gam * gam;
                            *dx1 /= gam;
                            dh11 /= gam;
                            dh12 /= gam;
                        } else {
                            *dd1 /= gam * gam;
                            *dx1 *= gam;
                            dh11 *= gam;
                            dh12 *= gam;
                        }
                    }
                }
                if *dd2 != zero {
                    while dd2.abs() <= rgamsq || dd2.abs() >= gamsq {
                        if dflag == zero {
                            dh11 = one;
                            dh22 = one;
                            dflag = -one;
                        } else if dflag == one {
                            dh21 = -one;
                            dh12 = one;
                            dflag = -one;
                        }
                        if dd2.abs() <= rgamsq {
                            *dd2 *= gam * gam;
                            dh21 /= gam;
                            dh22 /= gam;
                        } else {
                            *dd2 /= gam * gam;
                            dh21 *= gam;
                            dh22 *= gam;
                        }
                    }
                }
            }
            if dflag < zero {
                dparam[2] = dh11;
                dparam[3] = dh21;
                dparam[4] = dh12;
                dparam[5] = dh22;
            } else if dflag == zero {
                dparam[3] = dh21;
                dparam[4] = dh12;
            } else {
                dparam[2] = dh11;
                dparam[5] = dh22;
            }
            dparam[1] = dflag;
        }
    };
}
rotmg_impl!(
    /// Real Single Precision implementation of rotmg
    srotmg,
    f32,
    1.67772e7_f32,
    5.96046e-8_f32
);
rotmg_impl!(
    /// Real Double Precision implementation of rotmg
    drotmg,
    f64,
    16_777_216.0_f64,
    5.9604645e-8_f64
);
