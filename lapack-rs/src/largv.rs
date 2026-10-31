//! Plane rotation generation and application on vectors (`largv`, `lartv`, `lar2v`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `largv` generates a vector of plane rotations with real cosines and real
//! (or complex) sines that zero `y` against `x`; `lartv` applies a vector of
//! such rotations to pairs of vectors; `lar2v` applies a vector of rotations
//! from both sides to a sequence of 2-by-2 symmetric (Hermitian) matrices.
//!
//! # Arguments
//! - `n`: The number of rotations.
//! - `x`, `incx`, `y`, `incy` (`z`): The strided vectors.
//! - `c`, `s`, `incc`: The cosines and sines, with stride `incc`.
//!
//! # Errors
//! These routines do not validate their arguments (as in the reference).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::float_cmp,
    clippy::suboptimal_flops,
    clippy::assign_op_pattern,
    clippy::needless_else,
    clippy::imprecise_flops,
    clippy::needless_late_init,
    clippy::useless_let_if_seq,
    clippy::manual_swap
)]

use crate::helpers::GfMaxMin;
use fortran_array::prelude::*;
use num::complex::Complex;

use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lapy2::{dlapy2, slapy2};

macro_rules! real_rot {
    ($largv:ident, $lartv:ident, $lar2v:ident, $t:ty) => {
        /// Generates a vector of real plane rotations.
        pub fn $largv(
            n: i32,
            x: &mut FortranArray<$t>,
            incx: i32,
            y: &mut FortranArray<$t>,
            incy: i32,
            c: &mut FortranArray<$t>,
            incc: i32,
        ) {
            let (zero, one) = (0.0 as $t, 1.0 as $t);
            let (mut ix, mut iy, mut ic) = (1i32, 1i32, 1i32);
            for _ in 0..n.max(0) {
                let f = x[ix];
                let g = y[iy];
                if g == zero {
                    c[ic] = one;
                } else if f == zero {
                    c[ic] = zero;
                    y[iy] = one;
                    x[ix] = g;
                } else if f.abs() > g.abs() {
                    let t = g / f;
                    let tt = (one + t * t).sqrt();
                    c[ic] = one / tt;
                    y[iy] = t * c[ic];
                    x[ix] = f * tt;
                } else {
                    let t = f / g;
                    let tt = (one + t * t).sqrt();
                    y[iy] = one / tt;
                    c[ic] = t * y[iy];
                    x[ix] = g * tt;
                }
                ic += incc;
                iy += incy;
                ix += incx;
            }
        }

        /// Applies a vector of real plane rotations to elements of two vectors.
        pub fn $lartv(
            n: i32,
            x: &mut FortranArray<$t>,
            incx: i32,
            y: &mut FortranArray<$t>,
            incy: i32,
            c: &FortranArray<$t>,
            s: &FortranArray<$t>,
            incc: i32,
        ) {
            let (mut ix, mut iy, mut ic) = (1i32, 1i32, 1i32);
            for _ in 0..n.max(0) {
                let xi = x[ix];
                let yi = y[iy];
                x[ix] = c[ic] * xi + s[ic] * yi;
                y[iy] = c[ic] * yi - s[ic] * xi;
                ix += incx;
                iy += incy;
                ic += incc;
            }
        }

        /// Applies a vector of real plane rotations from both sides to 2-by-2 symmetric matrices.
        pub fn $lar2v(
            n: i32,
            x: &mut FortranArray<$t>,
            y: &mut FortranArray<$t>,
            z: &mut FortranArray<$t>,
            incx: i32,
            c: &FortranArray<$t>,
            s: &FortranArray<$t>,
            incc: i32,
        ) {
            let (mut ix, mut ic) = (1i32, 1i32);
            for _ in 0..n.max(0) {
                let xi = x[ix];
                let yi = y[ix];
                let zi = z[ix];
                let ci = c[ic];
                let si = s[ic];
                let t1 = si * zi;
                let t2 = ci * zi;
                let t3 = t2 - si * xi;
                let t4 = t2 + si * yi;
                let t5 = ci * xi + t1;
                let t6 = ci * yi - t1;
                x[ix] = ci * t5 + si * t4;
                y[ix] = ci * t6 - si * t3;
                z[ix] = ci * t4 - si * t5;
                ix += incx;
                ic += incc;
            }
        }
    };
}

real_rot!(slargv, slartv, slar2v, f32);
real_rot!(dlargv, dlartv, dlar2v, f64);

macro_rules! cplx_rot {
    ($largv:ident, $lartv:ident, $lar2v:ident, $r:ty, $lam:ident, $lapy2:ident) => {
        /// Generates a vector of complex plane rotations with real cosines.
        pub fn $largv(
            n: i32,
            x: &mut FortranArray<Complex<$r>>,
            incx: i32,
            y: &mut FortranArray<Complex<$r>>,
            incy: i32,
            c: &mut FortranArray<$r>,
            incc: i32,
        ) {
            type C = Complex<$r>;
            let (zero, one, two) = (0.0 as $r, 1.0 as $r, 2.0 as $r);
            let czero = C::new(zero, zero);
            let cr = |v: $r| C::new(v, zero);
            let cabsmax = |f: C| f.re.abs().gmax(f.im.abs());
            let abssq = |f: C| f.re * f.re + f.im * f.im;
            let safmin = $lam(MachineParam::SafeMin);
            let eps = $lam(MachineParam::Eps);
            let base = $lam(MachineParam::Base);
            let expo = ((safmin / eps).ln() / base.ln() / two) as i32;
            let safmn2 = base.powi(expo);
            let safmx2 = one / safmn2;
            let (mut ix, mut iy, mut ic) = (1i32, 1i32, 1i32);
            for _ in 0..n.max(0) {
                let f = x[ix];
                let g = y[iy];
                let mut scale = cabsmax(f).max(cabsmax(g));
                let mut fs = f;
                let mut gs = g;
                let mut count = 0i32;
                let (cs, sn, r);
                'blk: {
                    if scale >= safmx2 {
                        loop {
                            count += 1;
                            fs = fs * cr(safmn2);
                            gs = gs * cr(safmn2);
                            scale = scale * safmn2;
                            if !(scale >= safmx2 && count < 20) {
                                break;
                            }
                        }
                    } else if scale <= safmn2 {
                        if g == czero {
                            cs = one;
                            sn = czero;
                            r = f;
                            break 'blk;
                        }
                        loop {
                            count -= 1;
                            fs = fs * cr(safmx2);
                            gs = gs * cr(safmx2);
                            scale = scale * safmx2;
                            if scale > safmn2 {
                                break;
                            }
                        }
                    }
                    let f2 = abssq(fs);
                    let g2 = abssq(gs);
                    if f2 <= g2.max(one) * safmin {
                        if f == czero {
                            cs = zero;
                            r = cr($lapy2(g.re, g.im));
                            let d = $lapy2(gs.re, gs.im);
                            sn = C::new(gs.re / d, -gs.im / d);
                            break 'blk;
                        }
                        let f2s = $lapy2(fs.re, fs.im);
                        let g2s = g2.sqrt();
                        cs = f2s / g2s;
                        let ff;
                        if cabsmax(f) > one {
                            let d = $lapy2(f.re, f.im);
                            ff = C::new(f.re / d, f.im / d);
                        } else {
                            let dr = safmx2 * f.re;
                            let di = safmx2 * f.im;
                            let d = $lapy2(dr, di);
                            ff = C::new(dr / d, di / d);
                        }
                        sn = ff * C::new(gs.re / g2s, -gs.im / g2s);
                        r = cr(cs) * f + sn * g;
                    } else {
                        let f2s = (one + g2 / f2).sqrt();
                        let mut rr = C::new(f2s * fs.re, f2s * fs.im);
                        cs = one / f2s;
                        let d = f2 + g2;
                        let mut s2 = C::new(rr.re / d, rr.im / d);
                        s2 = s2 * gs.conj();
                        sn = s2;
                        if count != 0 {
                            if count > 0 {
                                for _ in 1..=count {
                                    rr = rr * cr(safmx2);
                                }
                            } else {
                                for _ in 1..=(-count) {
                                    rr = rr * cr(safmn2);
                                }
                            }
                        }
                        r = rr;
                    }
                }
                c[ic] = cs;
                y[iy] = sn;
                x[ix] = r;
                ic += incc;
                iy += incy;
                ix += incx;
            }
        }

        /// Applies a vector of complex plane rotations to elements of two vectors.
        pub fn $lartv(
            n: i32,
            x: &mut FortranArray<Complex<$r>>,
            incx: i32,
            y: &mut FortranArray<Complex<$r>>,
            incy: i32,
            c: &FortranArray<$r>,
            s: &FortranArray<Complex<$r>>,
            incc: i32,
        ) {
            let (mut ix, mut iy, mut ic) = (1i32, 1i32, 1i32);
            for _ in 0..n.max(0) {
                let xi = x[ix];
                let yi = y[iy];
                let cc = Complex::new(c[ic], 0.0 as $r);
                x[ix] = cc * xi + s[ic] * yi;
                y[iy] = cc * yi - s[ic].conj() * xi;
                ix += incx;
                iy += incy;
                ic += incc;
            }
        }

        /// Applies a vector of complex plane rotations from both sides to 2-by-2 Hermitian matrices.
        pub fn $lar2v(
            n: i32,
            x: &mut FortranArray<Complex<$r>>,
            y: &mut FortranArray<Complex<$r>>,
            z: &mut FortranArray<Complex<$r>>,
            incx: i32,
            c: &FortranArray<$r>,
            s: &FortranArray<Complex<$r>>,
            incc: i32,
        ) {
            type C = Complex<$r>;
            let cr = |v: $r| C::new(v, 0.0 as $r);
            let (mut ix, mut ic) = (1i32, 1i32);
            for _ in 0..n.max(0) {
                let xi = x[ix].re;
                let yi = y[ix].re;
                let zi = z[ix];
                let (zir, zii) = (zi.re, zi.im);
                let ci = c[ic];
                let si = s[ic];
                let (sir, sii) = (si.re, si.im);
                let t1r = sir * zir - sii * zii;
                let t1i = sir * zii + sii * zir;
                let t2 = cr(ci) * zi;
                let t3 = t2 - si.conj() * cr(xi);
                let t4 = t2.conj() + si * cr(yi);
                let t5 = ci * xi + t1r;
                let t6 = ci * yi - t1r;
                x[ix] = cr(ci * t5 + (sir * t4.re + sii * t4.im));
                y[ix] = cr(ci * t6 - (sir * t3.re - sii * t3.im));
                z[ix] = cr(ci) * t3 + si.conj() * C::new(t6, t1i);
                ix += incx;
                ic += incc;
            }
        }
    };
}

cplx_rot!(clargv, clartv, clar2v, f32, slamch, slapy2);
cplx_rot!(zlargv, zlartv, zlar2v, f64, dlamch, dlapy2);
