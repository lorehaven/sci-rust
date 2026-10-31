//! Construction of Givens plane rotations (`srotg`, `drotg`, `crotg`, `zrotg`).

#![allow(
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::imprecise_flops,
    clippy::suboptimal_flops,
    clippy::unreadable_literal,
    unused_assignments,
    clippy::assign_op_pattern
)]

use crate::helpers::GfMaxMin;
use num_core::complex::Complex;

macro_rules! rotg_real {
    ($(#[$doc:meta])* $name:ident, $t:ty, $safmax_exp:expr) => {
        $(#[$doc])*
        ///
        /// On exit `a` holds `r`, `b` holds `z`, and `(c, s)` the rotation.
        pub fn $name(a: &mut $t, b: &mut $t, c: &mut $t, s: &mut $t) {
            let (zero, one) = (0.0 as $t, 1.0 as $t);
            let safmin = <$t>::MIN_POSITIVE;
            let safmax = (2.0 as $t).powi($safmax_exp);
            let anorm = a.abs();
            let bnorm = b.abs();
            if bnorm == zero {
                *c = one;
                *s = zero;
                *b = zero;
            } else if anorm == zero {
                *c = zero;
                *s = one;
                *a = *b;
                *b = one;
            } else {
                let scl = safmax.min(safmin.max(anorm).max(bnorm));
                let sigma = if anorm > bnorm { one.copysign(*a) } else { one.copysign(*b) };
                let ra = *a / scl;
                let rb = *b / scl;
                let r = sigma * (scl * (ra * ra + rb * rb).sqrt());
                *c = *a / r;
                *s = *b / r;
                let z = if anorm > bnorm {
                    *s
                } else if *c != zero {
                    one / *c
                } else {
                    one
                };
                *a = r;
                *b = z;
            }
        }
    };
}
rotg_real!(
    /// Real Single Precision implementation of rotg
    srotg,
    f32,
    127
);
rotg_real!(
    /// Real Double Precision implementation of rotg
    drotg,
    f64,
    1023
);

macro_rules! rotg_cplx {
    ($(#[$doc:meta])* $name:ident, $r:ty, $safmax_exp:expr, $fdiv:ident) => {
        $(#[$doc])*
        ///
        /// On exit `a` holds `r`; `b` is unchanged; `(c, s)` is the rotation.
        pub fn $name(a: &mut Complex<$r>, b: Complex<$r>, c: &mut $r, s: &mut Complex<$r>) {
            type C = Complex<$r>;
            let (zero, one) = (0.0 as $r, 1.0 as $r);
            let czero = C::new(zero, zero);
            let cr = |v: $r| C::new(v, zero);
            let safmin = <$r>::MIN_POSITIVE;
            let safmax = (2.0 as $r).powi($safmax_exp);
            let rtmin = safmin.sqrt();
            let abssq = |t: C| t.re * t.re + t.im * t.im;
            let div_r = |z: C, d: $r| C::new(z.re / d, z.im / d);
            let f = *a;
            let g = b;
            let r: C;
            if g == czero {
                *c = one;
                *s = czero;
                r = f;
            } else if f == czero {
                *c = zero;
                if g.re == zero {
                    let rr = cr(g.im.abs());
                    *s = $fdiv(g.conj(), rr);
                    r = rr;
                } else if g.im == zero {
                    let rr = cr(g.re.abs());
                    *s = $fdiv(g.conj(), rr);
                    r = rr;
                } else {
                    let g1 = g.re.abs().gmax(g.im.abs());
                    let rtmax = (safmax / 2.0).sqrt();
                    if g1 > rtmin && g1 < rtmax {
                        let g2 = abssq(g);
                        let d = g2.sqrt();
                        *s = div_r(g.conj(), d);
                        r = cr(d);
                    } else {
                        let u = safmax.min(safmin.max(g1));
                        let gs = div_r(g, u);
                        let g2 = abssq(gs);
                        let d = g2.sqrt();
                        *s = div_r(gs.conj(), d);
                        r = cr(d * u);
                    }
                }
            } else {
                let f1 = f.re.abs().gmax(f.im.abs());
                let g1 = g.re.abs().gmax(g.im.abs());
                let mut rtmax = (safmax / 4.0).sqrt();
                if f1 > rtmin && f1 < rtmax && g1 > rtmin && g1 < rtmax {
                    let f2 = abssq(f);
                    let g2 = abssq(g);
                    let h2 = f2 + g2;
                    if f2 >= h2 * safmin {
                        *c = (f2 / h2).sqrt();
                        let rr = div_r(f, *c);
                        rtmax *= 2.0;
                        if f2 > rtmin && h2 < rtmax {
                            *s = g.conj() * div_r(f, (f2 * h2).sqrt());
                        } else {
                            *s = g.conj() * div_r(rr, h2);
                        }
                        r = rr;
                    } else {
                        let d = (f2 * h2).sqrt();
                        *c = f2 / d;
                        let rr = if *c >= safmin { div_r(f, *c) } else { f * cr(h2 / d) };
                        *s = g.conj() * div_r(f, d);
                        r = rr;
                    }
                } else {
                    let u = safmax.min(safmin.max(f1).max(g1));
                    let gs = div_r(g, u);
                    let g2 = abssq(gs);
                    let (w, fs, f2, h2);
                    if f1 / u < rtmin {
                        let v = safmax.min(safmin.max(f1));
                        w = v / u;
                        fs = div_r(f, v);
                        f2 = abssq(fs);
                        h2 = f2 * (w * w) + g2;
                    } else {
                        w = one;
                        fs = div_r(f, u);
                        f2 = abssq(fs);
                        h2 = f2 + g2;
                    }
                    let mut rr;
                    if f2 >= h2 * safmin {
                        *c = (f2 / h2).sqrt();
                        rr = div_r(fs, *c);
                        rtmax *= 2.0;
                        if f2 > rtmin && h2 < rtmax {
                            *s = gs.conj() * div_r(fs, (f2 * h2).sqrt());
                        } else {
                            *s = gs.conj() * div_r(rr, h2);
                        }
                    } else {
                        let d = (f2 * h2).sqrt();
                        *c = f2 / d;
                        rr = if *c >= safmin { div_r(fs, *c) } else { fs * cr(h2 / d) };
                        *s = gs.conj() * div_r(fs, d);
                    }
                    *c *= w;
                    rr = rr * cr(u);
                    r = rr;
                }
            }
            *a = r;
        }
    };
}
rotg_cplx!(
    /// Complex Single Precision implementation of rotg
    crotg,
    f32,
    127,
    c_fdiv
);
rotg_cplx!(
    /// Complex Double Precision implementation of rotg
    zrotg,
    f64,
    1023,
    z_fdiv
);

fn c_fdiv(a: Complex<f32>, b: Complex<f32>) -> Complex<f32> {
    use fortran_array::prelude::Scalar;
    a.fortran_div(b)
}
fn z_fdiv(a: Complex<f64>, b: Complex<f64>) -> Complex<f64> {
    use fortran_array::prelude::Scalar;
    a.fortran_div(b)
}
