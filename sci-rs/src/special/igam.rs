//! The regularised incomplete gamma functions `gammainc` (`igam`), `gammaincc` (`igamc`) and their inverses (`igami`, `igamci`), as
//! Cephes has them in SciPy's `xsf`: a power series, a continued fraction and the uniform asymptotic expansion of Temme and Didonato
//! and Morris, chosen by the region, and a Halley iteration from a closed-form start for the inverses. Coefficients are in
//! [`super::cephes_tables`].

use std::f64::consts::{FRAC_1_SQRT_2, PI, SQRT_2};

use super::cephes::{
    EULER, MACHEP, MAXLOG, erfc, gamma, lanczos_sum_expg_scaled, lgam, p1evl, polevl, zeta_hurwitz,
};
use super::cephes_tables as t;

const MAXITER: usize = 2000;
const SMALL: f64 = 20.0;
const LARGE: f64 = 200.0;
const SMALLRATIO: f64 = 0.3;
const LARGERATIO: f64 = 4.5;
const BIG: f64 = 4.503_599_627_370_496e15;
const BIGINV: f64 = f64::EPSILON; // 2^-52, as the C constant

/// `log(1 + x)`, Cephes' version.
fn log1p(x: f64) -> f64 {
    let z = 1.0 + x;
    if z < FRAC_1_SQRT_2 || z > SQRT_2 {
        return z.ln();
    }
    let z = x * x;
    let z = -0.5 * z + x * (z * polevl(x, &t::UNITY_LP) / p1evl(x, &t::UNITY_LQ));
    x + z
}

/// `log(1 + x) - x`, without the cancellation for small `x`.
fn log1pmx(x: f64) -> f64 {
    if x.abs() < 0.5 {
        let mut xfac = x;
        let mut res = 0.0;
        for n in 2..500 {
            xfac *= -x;
            let term = xfac / f64::from(n);
            res += term;
            if term.abs() < MACHEP * res.abs() {
                break;
            }
        }
        res
    } else {
        log1p(x) - x
    }
}

/// `exp(x) - 1`, Cephes' version.
fn expm1(x: f64) -> f64 {
    if !x.is_finite() {
        return if x.is_nan() || x > 0.0 { x } else { -1.0 };
    }
    if !(-0.5..=0.5).contains(&x) {
        return x.exp() - 1.0;
    }
    let xx = x * x;
    let mut r = x * polevl(xx, &t::UNITY_EP);
    r /= polevl(xx, &t::UNITY_EQ) - r;
    r + r
}

/// `log Gamma(1 + x)` for small `x`, by the Taylor series with the zeta values.
fn lgam1p_taylor(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    let mut res = -EULER * x;
    let mut xfac = -x;
    for n in 2..42 {
        xfac *= -x;
        let coeff = zeta_hurwitz(f64::from(n), 1.0) * xfac / f64::from(n);
        res += coeff;
        if coeff.abs() < MACHEP * res.abs() {
            break;
        }
    }
    res
}

/// `log Gamma(1 + x)`, accurate near 0 and 1.
fn lgam1p(x: f64) -> f64 {
    if x.abs() <= 0.5 {
        lgam1p_taylor(x)
    } else if (x - 1.0).abs() < 0.5 {
        x.ln() + lgam1p_taylor(x - 1.0)
    } else {
        lgam(x + 1.0)
    }
}

/// `x^a e^-x / Gamma(a)`, computed so that it keeps its digits for `x` near `a`.
pub(super) fn igam_fac(a: f64, x: f64) -> f64 {
    if (a - x).abs() > 0.4 * a.abs() {
        let ax = a * x.ln() - x - lgam(a);
        if ax < -MAXLOG {
            return 0.0;
        }
        return ax.exp();
    }
    let fac = a + t::LANCZOS_G - 0.5;
    let mut res = (fac / 1.0_f64.exp()).sqrt() / lanczos_sum_expg_scaled(a);
    if a < 200.0 && x < 200.0 {
        res *= (a - x).exp() * (x / fac).powf(a);
    } else {
        let num = x - a - t::LANCZOS_G + 0.5;
        res *= (a * log1pmx(num / fac) + x * (0.5 - t::LANCZOS_G) / fac).exp();
    }
    res
}

/// The upper function by its continued fraction.
fn igamc_continued_fraction(a: f64, x: f64) -> f64 {
    let ax = igam_fac(a, x);
    if ax == 0.0 {
        return 0.0;
    }
    let mut y = 1.0 - a;
    let mut z = x + y + 1.0;
    let mut c = 0.0;
    let (mut pkm2, mut qkm2) = (1.0, x);
    let (mut pkm1, mut qkm1) = (x + 1.0, z * x);
    let mut ans = pkm1 / qkm1;
    for _ in 0..MAXITER {
        c += 1.0;
        y += 1.0;
        z += 2.0;
        let yc = y * c;
        let pk = pkm1 * z - pkm2 * yc;
        let qk = qkm1 * z - qkm2 * yc;
        let tt;
        if qk != 0.0 {
            let r = pk / qk;
            tt = ((ans - r) / r).abs();
            ans = r;
        } else {
            tt = 1.0;
        }
        pkm2 = pkm1;
        pkm1 = pk;
        qkm2 = qkm1;
        qkm1 = qk;
        if pk.abs() > BIG {
            pkm2 *= BIGINV;
            pkm1 *= BIGINV;
            qkm2 *= BIGINV;
            qkm1 *= BIGINV;
        }
        if tt <= MACHEP {
            break;
        }
    }
    ans * ax
}

/// The lower function by its power series.
fn igam_series(a: f64, x: f64) -> f64 {
    let ax = igam_fac(a, x);
    if ax == 0.0 {
        return 0.0;
    }
    let mut r = a;
    let mut c = 1.0;
    let mut ans = 1.0;
    for _ in 0..MAXITER {
        r += 1.0;
        c *= x / r;
        ans += c;
        if c <= MACHEP * ans {
            break;
        }
    }
    ans * ax / a
}

/// The upper function as `1 - ` the power series, with the pieces kept apart so that it stays accurate for small `x`.
fn igamc_series(a: f64, x: f64) -> f64 {
    let mut fac = 1.0;
    let mut sum = 0.0;
    for n in 1..MAXITER {
        let nf = n as f64;
        fac *= -x / nf;
        let term = fac / (a + nf);
        sum += term;
        if term.abs() <= MACHEP * sum.abs() {
            break;
        }
    }
    let logx = x.ln();
    let term = -expm1(a * logx - lgam1p(a));
    term - (a * logx - lgam(a)).exp() * sum
}

/// The uniform asymptotic expansion for `a` large and `x` near `a`; `lower` selects `igam`, else `igamc`.
fn asymptotic_series(a: f64, x: f64, lower: bool) -> f64 {
    const N: usize = 25;
    let lambda = x / a;
    let sigma = (x - a) / a;
    let sgn = if lower { -1.0 } else { 1.0 };
    let eta = if lambda > 1.0 {
        (-2.0 * log1pmx(sigma)).sqrt()
    } else if lambda < 1.0 {
        -(-2.0 * log1pmx(sigma)).sqrt()
    } else {
        0.0
    };
    let mut res = 0.5 * erfc(sgn * eta * (a / 2.0).sqrt());
    let mut etapow = [0.0_f64; N];
    etapow[0] = 1.0;
    let mut maxpow = 0;
    let mut sum = 0.0;
    let mut afac = 1.0;
    let mut absoldterm = f64::INFINITY;
    for row in &t::IGAM_ASYMP_COEFF_D {
        let mut ck = row[0];
        for n in 1..N {
            if n > maxpow {
                etapow[n] = eta * etapow[n - 1];
                maxpow += 1;
            }
            let ckterm = row[n] * etapow[n];
            ck += ckterm;
            if ckterm.abs() < MACHEP * ck.abs() {
                break;
            }
        }
        let term = ck * afac;
        let absterm = term.abs();
        if absterm > absoldterm {
            break;
        }
        sum += term;
        if absterm < MACHEP * sum.abs() {
            break;
        }
        absoldterm = absterm;
        afac /= a;
    }
    res += sgn * (-0.5 * a * eta * eta).exp() * sum / (2.0 * PI * a).sqrt();
    res
}

/// `gammainc(a, x)`: the regularised lower incomplete gamma function.
pub(super) fn igam(a: f64, x: f64) -> f64 {
    if a.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    if x < 0.0 || a < 0.0 {
        return f64::NAN;
    } else if a == 0.0 {
        return if x > 0.0 { 1.0 } else { f64::NAN };
    } else if x == 0.0 {
        return 0.0;
    } else if a.is_infinite() {
        return if x.is_infinite() { f64::NAN } else { 0.0 };
    } else if x.is_infinite() {
        return 1.0;
    }
    let absxma_a = (x - a).abs() / a;
    if (a > SMALL && a < LARGE && absxma_a < SMALLRATIO)
        || (a > LARGE && absxma_a < LARGERATIO / a.sqrt())
    {
        return asymptotic_series(a, x, true);
    }
    if x > 1.0 && x > a {
        return 1.0 - igamc(a, x);
    }
    igam_series(a, x)
}

/// `gammaincc(a, x)`: the regularised upper incomplete gamma function.
pub(super) fn igamc(a: f64, x: f64) -> f64 {
    if a.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    if x < 0.0 || a < 0.0 {
        return f64::NAN;
    } else if a == 0.0 {
        return if x > 0.0 { 0.0 } else { f64::NAN };
    } else if x == 0.0 {
        return 1.0;
    } else if a.is_infinite() {
        return if x.is_infinite() { f64::NAN } else { 1.0 };
    } else if x.is_infinite() {
        return 0.0;
    }
    let absxma_a = (x - a).abs() / a;
    if (a > SMALL && a < LARGE && absxma_a < SMALLRATIO)
        || (a > LARGE && absxma_a < LARGERATIO / a.sqrt())
    {
        return asymptotic_series(a, x, false);
    }
    if x > 1.1 {
        if x < a {
            1.0 - igam_series(a, x)
        } else {
            igamc_continued_fraction(a, x)
        }
    } else if x <= 0.5 {
        if -0.4 / x.ln() < a {
            1.0 - igam_series(a, x)
        } else {
            igamc_series(a, x)
        }
    } else if x * 1.1 < a {
        1.0 - igam_series(a, x)
    } else {
        igamc_series(a, x)
    }
}

/// A start for the inverse, from the normal approximation (Didonato and Morris).
fn find_inverse_s(p: f64, q: f64) -> f64 {
    const A: [f64; 4] = [
        0.213_623_493_715_853,
        4.283_421_559_671_04,
        11.661_672_028_896_8,
        3.311_259_221_087_41,
    ];
    const B: [f64; 5] = [
        0.361_170_810_188_420_3e-1,
        1.273_644_897_822_23,
        6.406_915_977_600_39,
        6.610_537_656_254_62,
        1.0,
    ];
    let tt = if p < 0.5 {
        (-2.0 * p.ln()).sqrt()
    } else {
        (-2.0 * q.ln()).sqrt()
    };
    let s = tt - polevl(tt, &A) / polevl(tt, &B);
    if p < 0.5 { -s } else { s }
}

/// The partial sum `S_N(a, x)` of Didonato and Morris.
fn didonato_sn(a: f64, x: f64, n: u32, tolerance: f64) -> f64 {
    let mut sum = 1.0;
    if n >= 1 {
        let mut partial = x / (a + 1.0);
        sum += partial;
        for i in 2..=n {
            partial *= x / (a + f64::from(i));
            sum += partial;
            if partial < tolerance {
                break;
            }
        }
    }
    sum
}

/// The asymptotic inverse series in `1/y` shared by two branches of [`find_inverse_gamma`].
fn inverse_series(a: f64, y: f64) -> f64 {
    let c1 = (a - 1.0) * y.ln();
    let c1_2 = c1 * c1;
    let c1_3 = c1_2 * c1;
    let c1_4 = c1_2 * c1_2;
    let a_2 = a * a;
    let a_3 = a_2 * a;
    let c2 = (a - 1.0) * (1.0 + c1);
    let c3 = (a - 1.0) * (-(c1_2 / 2.0) + (a - 2.0) * c1 + (3.0 * a - 5.0) / 2.0);
    let c4 = (a - 1.0)
        * ((c1_3 / 3.0) - (3.0 * a - 5.0) * c1_2 / 2.0
            + (a_2 - 6.0 * a + 7.0) * c1
            + (11.0 * a_2 - 46.0 * a + 47.0) / 6.0);
    let c5 = (a - 1.0)
        * (-(c1_4 / 4.0)
            + (11.0 * a - 17.0) * c1_3 / 6.0
            + (-3.0 * a_2 + 13.0 * a - 13.0) * c1_2
            + (2.0 * a_3 - 25.0 * a_2 + 72.0 * a - 61.0) * c1 / 2.0
            + (25.0 * a_3 - 195.0 * a_2 + 477.0 * a - 379.0) / 12.0);
    let y_2 = y * y;
    let y_3 = y_2 * y;
    let y_4 = y_2 * y_2;
    y + c1 + (c2 / y) + (c3 / y_2) + (c4 / y_3) + (c5 / y_4)
}

/// A start for the Halley iteration of the inverse.
fn find_inverse_gamma(a: f64, p: f64, q: f64) -> f64 {
    if a == 1.0 {
        return if q > 0.9 { -log1p(-p) } else { -q.ln() };
    }
    if a < 1.0 {
        let g = gamma(a);
        let b = q * g;
        if b > 0.6 || (b >= 0.45 && a >= 0.3) {
            let u = if b * q > 1e-8 && q > 1e-5 {
                (p * g * a).powf(1.0 / a)
            } else {
                ((-q / a) - EULER).exp()
            };
            u / (1.0 - (u / (a + 1.0)))
        } else if a < 0.3 && b >= 0.35 {
            let tt = (-EULER - b).exp();
            let u = tt * tt.exp();
            tt * u.exp()
        } else if b > 0.15 || a >= 0.3 {
            let y = -b.ln();
            let u = y - (1.0 - a) * y.ln();
            y - (1.0 - a) * u.ln() - (1.0 + (1.0 - a) / (1.0 + u)).ln()
        } else if b > 0.1 {
            let y = -b.ln();
            let u = y - (1.0 - a) * y.ln();
            y - (1.0 - a) * u.ln()
                - ((u * u + 2.0 * (3.0 - a) * u + (2.0 - a) * (3.0 - a))
                    / (u * u + (5.0 - a) * u + 2.0))
                    .ln()
        } else {
            inverse_series(a, -b.ln())
        }
    } else {
        let s = find_inverse_s(p, q);
        let s_2 = s * s;
        let s_3 = s_2 * s;
        let s_4 = s_2 * s_2;
        let s_5 = s_4 * s;
        let ra = a.sqrt();
        let mut w = a + s * ra + (s_2 - 1.0) / 3.0;
        w += (s_3 - 7.0 * s) / (36.0 * ra);
        w -= (3.0 * s_4 + 7.0 * s_2 - 16.0) / (810.0 * a);
        w += (9.0 * s_5 + 256.0 * s_3 - 433.0 * s) / (38880.0 * a * ra);
        if a >= 500.0 && (1.0 - w / a).abs() < 1e-6 {
            w
        } else if p > 0.5 {
            if w < 3.0 * a {
                w
            } else {
                let d = 2.0_f64.max(a * (a - 1.0));
                let lg = lgam(a);
                let lb = q.ln() + lg;
                if lb < -d * 2.3 {
                    inverse_series(a, -lb)
                } else {
                    let u = -lb + (a - 1.0) * w.ln() - (1.0 + (1.0 - a) / (1.0 + w)).ln();
                    -lb + (a - 1.0) * u.ln() - (1.0 + (1.0 - a) / (1.0 + u)).ln()
                }
            }
        } else {
            let mut z = w;
            let ap1 = a + 1.0;
            let ap2 = a + 2.0;
            if w < 0.15 * ap1 {
                let v = p.ln() + lgam(ap1);
                z = ((v + w) / a).exp();
                let mut s = log1p(z / ap1 * (1.0 + z / ap2));
                z = ((v + z - s) / a).exp();
                s = log1p(z / ap1 * (1.0 + z / ap2));
                z = ((v + z - s) / a).exp();
                s = log1p(z / ap1 * (1.0 + z / ap2 * (1.0 + z / (a + 3.0))));
                z = ((v + z - s) / a).exp();
            }
            if z <= 0.01 * ap1 || z > 0.7 * ap1 {
                z
            } else {
                let ls = didonato_sn(a, z, 100, 1e-4).ln();
                let v = p.ln() + lgam(ap1);
                z = ((v + z - ls) / a).exp();
                z * (1.0 - (a * z.ln() - z - v + ls) / (a - z))
            }
        }
    }
}

/// `gammaincinv(a, p)`: the `x` with `gammainc(a, x) = p`.
pub(super) fn igami(a: f64, p: f64) -> f64 {
    if a.is_nan() || p.is_nan() {
        return f64::NAN;
    }
    if a < 0.0 || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.0 {
        return 0.0;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    if p > 0.9 {
        return igamci(a, 1.0 - p);
    }
    let mut x = find_inverse_gamma(a, p, 1.0 - p);
    for _ in 0..3 {
        let fac = igam_fac(a, x);
        if fac == 0.0 {
            return x;
        }
        let f_fp = (igam(a, x) - p) * x / fac;
        let fpp_fp = -1.0 + (a - 1.0) / x;
        x = if fpp_fp.is_infinite() {
            x - f_fp
        } else {
            x - f_fp / (1.0 - 0.5 * f_fp * fpp_fp)
        };
    }
    x
}

/// `gammainccinv(a, q)`: the `x` with `gammaincc(a, x) = q`.
pub(super) fn igamci(a: f64, q: f64) -> f64 {
    if a.is_nan() || q.is_nan() {
        return f64::NAN;
    }
    if a < 0.0 || !(0.0..=1.0).contains(&q) {
        return f64::NAN;
    }
    if q == 0.0 {
        return f64::INFINITY;
    }
    if q == 1.0 {
        return 0.0;
    }
    if q > 0.9 {
        return igami(a, 1.0 - q);
    }
    let mut x = find_inverse_gamma(a, 1.0 - q, q);
    for _ in 0..3 {
        let fac = igam_fac(a, x);
        if fac == 0.0 {
            return x;
        }
        let f_fp = (igamc(a, x) - q) * x / (-fac);
        let fpp_fp = -1.0 + (a - 1.0) / x;
        x = if fpp_fp.is_infinite() {
            x - f_fp
        } else {
            x - f_fp / (1.0 - 0.5 * f_fp * fpp_fp)
        };
    }
    x
}
