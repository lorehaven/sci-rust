//! Singular value decomposition of a real 2-by-2 triangular matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lasv2` computes the singular value decomposition of the 2-by-2 upper
//! triangular matrix
//!
//! ```text
//! [ f  g ]
//! [ 0  h ]
//! ```
//!
//! On return `|ssmax|` is the larger singular value, `|ssmin|` is the smaller,
//! and `(csl, snl)` and `(csr, snr)` are the left and right singular vectors for
//! `|ssmax|`, giving the decomposition
//!
//! ```text
//! [ csl  snl ] [ f  g ] [ csr -snr ]   [ ssmax   0   ]
//! [-snl  csl ] [ 0  h ] [ snr  csr ] = [   0   ssmin ]
//! ```
//!
//! It is the full companion of [`crate::las2`], which returns only the singular
//! values.
//!
//! # Arguments
//! - `f`: The `(1, 1)` element.
//! - `g`: The `(1, 2)` element.
//! - `h`: The `(2, 2)` element.
//! - `ssmin`: On exit, `|ssmin|` is the smaller singular value.
//! - `ssmax`: On exit, `|ssmax|` is the larger singular value.
//! - `snr`, `csr`: On exit, the unit right singular vector for `|ssmax|`.
//! - `snl`, `csl`: On exit, the unit left singular vector for `|ssmax|`.
//!
//! # Note
//! The algorithm is arranged so that no intermediate overflows or underflows for
//! representable inputs, and it works correctly in IEEE arithmetic even if one
//! matrix element is infinite. This function is part of the LAPACK library.

/// Fortran `SIGN(a, b)`: `|a|` carrying the sign of `b` (with `-0.0` counting as
/// negative, matching gfortran).
fn fsign<T: num_core::traits::Float>(a: T, b: T) -> T {
    a.abs().copysign(b)
}

/// Real Single Precision implementation of lasv2
#[allow(clippy::too_many_arguments)]
pub fn slasv2(
    f: f32,
    g: f32,
    h: f32,
    ssmin: &mut f32,
    ssmax: &mut f32,
    snr: &mut f32,
    csr: &mut f32,
    snl: &mut f32,
    csl: &mut f32,
) {
    let (mn, mx, sr, cr, sl, cl) = lasv2(f, g, h);
    *ssmin = mn;
    *ssmax = mx;
    *snr = sr;
    *csr = cr;
    *snl = sl;
    *csl = cl;
}

/// Real Double Precision implementation of lasv2
#[allow(clippy::too_many_arguments)]
pub fn dlasv2(
    f: f64,
    g: f64,
    h: f64,
    ssmin: &mut f64,
    ssmax: &mut f64,
    snr: &mut f64,
    csr: &mut f64,
    snl: &mut f64,
    csl: &mut f64,
) {
    let (mn, mx, sr, cr, sl, cl) = lasv2(f, g, h);
    *ssmin = mn;
    *ssmax = mx;
    *snr = sr;
    *csr = cr;
    *snl = sl;
    *csl = cl;
}

/// Returns `(ssmin, ssmax, snr, csr, snl, csl)`.
#[allow(clippy::suboptimal_flops)]
pub(crate) fn lasv2<T: num_core::traits::Float>(f: T, g: T, h: T) -> (T, T, T, T, T, T) {
    let zero = T::zero();
    let one = T::one();
    let two = one + one;
    let four = two + two;
    let half = one / two;
    // LAPACK's SLAMCH('EPS') is the rounding unit: half the machine epsilon.
    let eps = T::epsilon() * half;

    let mut ft = f;
    let mut fa = ft.abs();
    let mut ht = h;
    let mut ha = h.abs();

    // PMAX points to the maximum absolute element of the matrix:
    //   1 if F largest, 2 if G largest, 3 if H largest.
    let mut pmax = 1;
    let swap = ha > fa;
    if swap {
        pmax = 3;
        core::mem::swap(&mut ft, &mut ht);
        core::mem::swap(&mut fa, &mut ha);
        // Now fa >= ha.
    }
    let gt = g;
    let ga = gt.abs();

    let (mut ssmin, mut ssmax, mut clt, mut crt, mut slt, mut srt);
    if ga == zero {
        // Diagonal matrix.
        ssmin = ha;
        ssmax = fa;
        clt = one;
        crt = one;
        slt = zero;
        srt = zero;
    } else {
        let mut gasmal = true;
        // Placeholders overwritten on every reachable path below.
        ssmin = zero;
        ssmax = zero;
        clt = zero;
        crt = zero;
        slt = zero;
        srt = zero;
        if ga > fa {
            pmax = 2;
            if (fa / ga) < eps {
                // Case of very large GA.
                gasmal = false;
                ssmax = ga;
                ssmin = if ha > one {
                    fa / (ga / ha)
                } else {
                    (fa / ga) * ha
                };
                clt = one;
                slt = ht / gt;
                srt = one;
                crt = ft / gt;
            }
        }
        if gasmal {
            // Normal case.
            let d = fa - ha;
            // L copes with infinite F or H: D == FA means HA is negligible.
            let mut l = if d == fa { one } else { d / fa };
            // Note 0 <= L <= 1.
            let m = gt / ft;
            // Note abs(M) <= 1/macheps.
            let mut t = two - l;
            // Note T >= 1.
            let mm = m * m;
            let tt = t * t;
            let s = (tt + mm).sqrt();
            // Note 1 <= S <= 1 + 1/macheps.
            let r = if l == zero {
                m.abs()
            } else {
                (l * l + mm).sqrt()
            };
            // Note 0 <= R <= 1 + 1/macheps.
            let a = half * (s + r);
            // Note 1 <= A <= 1 + abs(M).
            ssmin = ha / a;
            ssmax = fa * a;
            if mm == zero {
                // M is very tiny.
                if l == zero {
                    t = fsign(two, ft) * fsign(one, gt);
                } else {
                    t = gt / fsign(d, ft) + m / t;
                }
            } else {
                t = (m / (s + t) + m / (r + l)) * (one + a);
            }
            l = (t * t + four).sqrt();
            crt = two / l;
            srt = t / l;
            clt = (crt + srt * m) / a;
            slt = (ht / ft) * srt / a;
        }
    }

    let (csl, snl, csr, snr) = if swap {
        (srt, crt, slt, clt)
    } else {
        (clt, slt, crt, srt)
    };

    // Correct signs of SSMAX and SSMIN.
    let tsign = match pmax {
        1 => fsign(one, csr) * fsign(one, csl) * fsign(one, f),
        2 => fsign(one, snr) * fsign(one, csl) * fsign(one, g),
        _ => fsign(one, snr) * fsign(one, snl) * fsign(one, h),
    };
    ssmax = fsign(ssmax, tsign);
    ssmin = fsign(ssmin, tsign * fsign(one, f) * fsign(one, h));

    (ssmin, ssmax, snr, csr, snl, csl)
}
