//! Generates an elementary reflector with a non-negative `beta` (`slarfgp`,
//! `dlarfgp`, `clarfgp`, `zlarfgp`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `larfgp` generates `H = I - tau·v·vᴴ` with `Hᴴ·(alpha; x) = (beta; 0)`
//! and `beta` real and non-negative.
//!
//! # Arguments
//! - `n`: The order of `H`.
//! - `alpha`: `[in,out]` on exit `beta`.
//! - `x`, `incx`: `[in,out]` the vector, on exit `v(2:n)`.
//! - `tau`: `[out]` the scalar factor.

#![allow(
    clippy::assign_op_pattern,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::manual_memcpy,
    clippy::needless_range_loop,
    clippy::ptr_arg,
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_cast,
    clippy::similar_names,
    clippy::many_single_char_names
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::nrm2::{dnrm2, dznrm2, scnrm2, snrm2};
use crate::blas::scal::{cscal, csscal, dscal, sscal, zdscal, zscal};
use crate::ladiv::{cladiv, zladiv};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lapy2::{dlapy2, slapy2};
use crate::lapy3::{dlapy3, slapy3};

macro_rules! larfgp_real {
    ($(#[$doc:meta])* $name:ident, $t:ty, $lamch:ident, $nrm2:ident, $lapy2:ident, $scal:ident) => {
        $(#[$doc])*
        pub fn $name(n: i32,
    alpha: &mut $t,
    x: &mut impl AsMatMut<$t>,
    incx: i32,
    tau: &mut $t,
) {
    let x = &mut x.as_mat_mut();
            let (zero, one, two) = (0.0 as $t, 1.0 as $t, 2.0 as $t);
            if n <= 0 {
                *tau = zero;
                return;
            }
            let eps = $lamch(MachineParam::Precision);
            let mut xnorm = $nrm2(n - 1, x, incx);
            let zero_x = |x: &mut MatMut<'_, $t>| {
                for j in 0..(n - 1) {
                    x.get_data_mut()[(j * incx) as usize] = zero;
                }
            };
            if xnorm <= eps * alpha.abs() {
                if *alpha >= zero {
                    *tau = zero;
                } else {
                    *tau = two;
                    zero_x(x);
                    *alpha = -*alpha;
                }
            } else {
                let mut beta = $lapy2(*alpha, xnorm).copysign(*alpha);
                let smlnum = $lamch(MachineParam::SafeMin) / $lamch(MachineParam::Eps);
                let mut knt = 0;
                if beta.abs() < smlnum {
                    let bignum = one / smlnum;
                    loop {
                        knt += 1;
                        $scal(n - 1, bignum, x, incx);
                        beta *= bignum;
                        *alpha *= bignum;
                        if !(beta.abs() < smlnum && knt < 20) {
                            break;
                        }
                    }
                    xnorm = $nrm2(n - 1, x, incx);
                    beta = $lapy2(*alpha, xnorm).copysign(*alpha);
                }
                let savealpha = *alpha;
                *alpha += beta;
                if beta < zero {
                    beta = -beta;
                    *tau = -(*alpha / beta);
                } else {
                    *alpha = xnorm * (xnorm / *alpha);
                    *tau = *alpha / beta;
                    *alpha = -*alpha;
                }
                if tau.abs() <= smlnum {
                    if savealpha >= zero {
                        *tau = zero;
                    } else {
                        *tau = two;
                        zero_x(x);
                        beta = -savealpha;
                    }
                } else if alpha.abs() < smlnum {
                    $scal(n - 1, one / smlnum, x, incx);
                    $scal(n - 1, smlnum / *alpha, x, incx);
                } else {
                    $scal(n - 1, one / *alpha, x, incx);
                }
                for _ in 0..knt {
                    beta *= smlnum;
                }
                *alpha = beta;
            }
        }
    };
}

larfgp_real!(
    /// Real Single Precision implementation of larfgp
    slarfgp,
    f32,
    slamch,
    snrm2,
    slapy2,
    sscal
);
larfgp_real!(
    /// Real Double Precision implementation of larfgp
    dlarfgp,
    f64,
    dlamch,
    dnrm2,
    dlapy2,
    dscal
);

macro_rules! larfgp_complex {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lamch:ident, $nrm2:ident, $lapy2:ident, $lapy3:ident, $rscal:ident,
     $cscal:ident, $ladiv:ident) => {
        $(#[$doc])*
        pub fn $name(n: i32,
    alpha: &mut Complex<$r>,
    x: &mut impl AsMatMut<Complex<$r>>,
    incx: i32,
    tau: &mut Complex<$r>,
) {
    let x = &mut x.as_mat_mut();
            let (zero, one, two) = (0.0 as $r, 1.0 as $r, 2.0 as $r);
            let czero = Complex::new(zero, zero);
            if n <= 0 {
                *tau = czero;
                return;
            }
            let eps = $lamch(MachineParam::Precision);
            let mut xnorm = $nrm2(n - 1, x, incx);
            let mut alphr = alpha.re;
            let mut alphi = alpha.im;
            let zero_x = |x: &mut MatMut<'_, Complex<$r>>| {
                for j in 0..(n - 1) {
                    x.get_data_mut()[(j * incx) as usize] = czero;
                }
            };
            if xnorm <= eps * alpha.norm() && alphi == zero {
                if alphr >= zero {
                    *tau = czero;
                } else {
                    *tau = Complex::new(two, zero);
                    zero_x(x);
                    *alpha = Complex::new(-alpha.re, -alpha.im);
                }
            } else {
                let mut beta = $lapy3(alphr, alphi, xnorm).copysign(alphr);
                let smlnum = $lamch(MachineParam::SafeMin) / $lamch(MachineParam::Eps);
                let bignum = one / smlnum;
                let mut knt = 0;
                if beta.abs() < smlnum {
                    loop {
                        knt += 1;
                        $rscal(n - 1, bignum, x, incx);
                        beta *= bignum;
                        alphi *= bignum;
                        alphr *= bignum;
                        if !(beta.abs() < smlnum && knt < 20) {
                            break;
                        }
                    }
                    xnorm = $nrm2(n - 1, x, incx);
                    *alpha = Complex::new(alphr, alphi);
                    beta = $lapy3(alphr, alphi, xnorm).copysign(alphr);
                }
                let savealpha = *alpha;
                *alpha = Complex::new(alpha.re + beta, alpha.im + zero);
                if beta < zero {
                    beta = -beta;
                    *tau = Complex::new(-(alpha.re / beta), -(alpha.im / beta));
                } else {
                    alphr = alphi * (alphi / alpha.re);
                    alphr += xnorm * (xnorm / alpha.re);
                    *tau = Complex::new(alphr / beta, -alphi / beta);
                    *alpha = Complex::new(-alphr, alphi);
                }
                *alpha = $ladiv(Complex::new(one, zero), *alpha);
                if tau.norm() <= smlnum {
                    alphr = savealpha.re;
                    alphi = savealpha.im;
                    if alphi == zero {
                        if alphr >= zero {
                            *tau = czero;
                        } else {
                            *tau = Complex::new(two, zero);
                            zero_x(x);
                            beta = -savealpha.re;
                        }
                    } else {
                        xnorm = $lapy2(alphr, alphi);
                        *tau = Complex::new(one - alphr / xnorm, -alphi / xnorm);
                        zero_x(x);
                        beta = xnorm;
                    }
                } else {
                    $cscal(n - 1, *alpha, x, incx);
                }
                for _ in 0..knt {
                    beta *= smlnum;
                }
                *alpha = Complex::new(beta, zero);
            }
        }
    };
}

larfgp_complex!(
    /// Complex Single Precision implementation of larfgp
    clarfgp,
    f32,
    slamch,
    scnrm2,
    slapy2,
    slapy3,
    csscal,
    cscal,
    cladiv
);
larfgp_complex!(
    /// Complex Double Precision implementation of larfgp
    zlarfgp,
    f64,
    dlamch,
    dznrm2,
    dlapy2,
    dlapy3,
    zdscal,
    zscal,
    zladiv
);
