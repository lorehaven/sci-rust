//! Bessel functions of real order and argument: `jv`, `yv`, `iv`, `kv` (and the exponentially scaled `jve`, `yve`, `ive`, `kve`), the
//! integer-order and order-0 and 1 forms, derivatives, spherical Bessel functions and the Airy functions.
//!
//! `J` and `Y` are computed by Temme's method with Steed's continued fractions (the algorithm of Numerical Recipes' `bessjy`),
//! `I` and `K` likewise (`bessik`), and for large arguments from Hankel's asymptotic series; the gamma-function quantities
//! the method needs come from Taylor series in the zeta values, so there is no table of fitted coefficients.

use std::f64::consts::{FRAC_1_PI, FRAC_2_PI, PI};
use std::sync::OnceLock;

use super::gamma::{gamma, hurwitz_zeta};

const EPS: f64 = 1e-16;
const TINY: f64 = 1e-300;

/// Taylor coefficients of `1 / Gamma(1 + z)` about zero.
fn rgamma1p_coefficients() -> &'static [f64; 48] {
    static C: OnceLock<[f64; 48]> = OnceLock::new();
    C.get_or_init(|| {
        // 1/Gamma(1+z) = exp(S(z)), S(z) = gamma z - sum_{k>=2} (-1)^k zeta(k) z^k / k
        let mut s = [0.0; 48];
        s[1] = std::f64::consts::EULER_GAMMA;
        for (k, slot) in s.iter_mut().enumerate().skip(2) {
            let z = hurwitz_zeta(k as f64, 1.0);
            *slot = -(if k % 2 == 0 { 1.0 } else { -1.0 }) * z / k as f64;
        }
        let mut a = [0.0; 48];
        a[0] = 1.0;
        for n in 1..48 {
            let mut acc = 0.0;
            for k in 1..=n {
                acc += k as f64 * s[k] * a[n - k];
            }
            a[n] = acc / n as f64;
        }
        a
    })
}

/// `(gam1, gam2, 1/Gamma(1 + mu), 1/Gamma(1 - mu))` for `|mu| <= 1/2`.
fn beschb(mu: f64) -> (f64, f64, f64, f64) {
    let a = rgamma1p_coefficients();
    let (mut odd, mut even) = (0.0, 0.0);
    let mut p = 1.0;
    for (k, &c) in a.iter().enumerate() {
        if k % 2 == 0 {
            even += c * p;
        } else {
            odd += c * p;
        }
        p *= mu;
        if p.abs() < 1e-40 && k > 4 {
            break;
        }
    }
    // odd = mu * sum_{odd k} a_k mu^(k-1): gam1 = -odd / mu
    let gam1 = if mu == 0.0 { -a[1] } else { -odd / mu };
    (gam1, even, even + odd, even - odd)
}

/// `(J_nu(x), Y_nu(x), J'_nu(x), Y'_nu(x))` for `x > 0`, `nu >= 0` (Temme's method).
fn bessjy(x: f64, xnu: f64) -> (f64, f64, f64, f64) {
    let nl = if x < 2.0 {
        (xnu + 0.5) as i64
    } else {
        ((xnu - x + 1.5) as i64).max(0)
    };
    let xmu = xnu - nl as f64;
    let xmu2 = xmu * xmu;
    let xi = 1.0 / x;
    let xi2 = 2.0 * xi;
    let w = xi2 / PI;
    let mut isign = 1.0;
    let mut h = (xnu * xi).max(TINY);
    let mut b = xi2 * xnu;
    let mut d = 0.0;
    let mut c = h;
    for _ in 0..1_000_000 {
        b += xi2;
        d = b - d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = b - 1.0 / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let del = c * d;
        h *= del;
        if d < 0.0 {
            isign = -isign;
        }
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    let mut rjl = isign * TINY;
    let mut rjpl = h * rjl;
    let (rjl1, rjp1) = (rjl, rjpl);
    let mut fact = xnu * xi;
    for _ in 0..nl {
        let rjtemp = fact * rjl + rjpl;
        fact -= xi;
        rjpl = fact * rjtemp - rjl;
        rjl = rjtemp;
    }
    if rjl == 0.0 {
        rjl = EPS;
    }
    let f = rjpl / rjl;
    let (rjmu, rymu0, rymup, ry1_0);
    if x < 2.0 {
        let x2 = 0.5 * x;
        let pimu = PI * xmu;
        let fact = if pimu.abs() < EPS {
            1.0
        } else {
            pimu / pimu.sin()
        };
        let d = -x2.ln();
        let e = xmu * d;
        let fact2 = if e.abs() < EPS { 1.0 } else { e.sinh() / e };
        let (gam1, gam2, gampl, gammi) = beschb(xmu);
        let mut ff = 2.0 / PI * fact * (gam1 * e.cosh() + gam2 * fact2 * d);
        let e = e.exp();
        let mut p = e / (gampl * PI);
        let mut q = 1.0 / (e * PI * gammi);
        let pimu2 = 0.5 * pimu;
        let fact3 = if pimu2.abs() < EPS {
            1.0
        } else {
            pimu2.sin() / pimu2
        };
        let r = PI * pimu2 * fact3 * fact3;
        let mut c = 1.0;
        let d = -x2 * x2;
        let mut sum = ff + r * q;
        let mut sum1 = p;
        for i in 1..100_000 {
            let fi = i as f64;
            ff = (fi * ff + p + q) / (fi * fi - xmu2);
            c *= d / fi;
            p /= fi - xmu;
            q /= fi + xmu;
            let del = c * (ff + r * q);
            sum += del;
            let del1 = c * p - fi * del;
            sum1 += del1;
            if del.abs() < (1.0 + sum.abs()) * EPS {
                break;
            }
        }
        rymu0 = -sum;
        ry1_0 = -sum1 * xi2;
        rymup = xmu * xi * rymu0 - ry1_0;
        rjmu = w / (rymup - f * rymu0);
    } else {
        let mut a = 0.25 - xmu2;
        let mut p = -0.5 * xi;
        let mut q = 1.0;
        let br = 2.0 * x;
        let mut bi = 2.0;
        let mut fact = a * xi / (p * p + q * q);
        let mut cr = br + q * fact;
        let mut ci = bi + p * fact;
        let mut den = br * br + bi * bi;
        let mut dr = br / den;
        let mut di = -bi / den;
        let mut dlr = cr * dr - ci * di;
        let mut dli = cr * di + ci * dr;
        let mut temp = p * dlr - q * dli;
        q = p * dli + q * dlr;
        p = temp;
        for i in 2..1_000_000 {
            a += 2.0 * (i - 1) as f64;
            bi += 2.0;
            dr = a * dr + br;
            di = a * di + bi;
            if dr.abs() + di.abs() < TINY {
                dr = TINY;
            }
            fact = a / (cr * cr + ci * ci);
            cr = br + cr * fact;
            ci = bi - ci * fact;
            if cr.abs() + ci.abs() < TINY {
                cr = TINY;
            }
            den = dr * dr + di * di;
            dr /= den;
            di /= -den;
            dlr = cr * dr - ci * di;
            dli = cr * di + ci * dr;
            temp = p * dlr - q * dli;
            q = p * dli + q * dlr;
            p = temp;
            if (dlr - 1.0).abs() + dli.abs() < EPS {
                break;
            }
        }
        let gam = (p - f) / q;
        let mut rj = (w / ((p - f) * gam + q)).sqrt();
        if rjl < 0.0 {
            rj = -rj;
        }
        rjmu = rj;
        rymu0 = rjmu * gam;
        rymup = rymu0 * (p + q / gam);
        ry1_0 = xmu * xi * rymu0 - rymup;
    }
    let fact = rjmu / rjl;
    let (rj, rjp) = (rjl1 * fact, rjp1 * fact);
    let (mut rymu, mut ry1) = (rymu0, ry1_0);
    for i in 1..=nl {
        let rytemp = (xmu + i as f64) * xi2 * ry1 - rymu;
        rymu = ry1;
        ry1 = rytemp;
    }
    (rj, rymu, rjp, xnu * xi * rymu - ry1)
}

/// `(e^-x I_nu(x), e^x K_nu(x))` for `x > 0`, `nu >= 0` (Temme's method; the exponentials are kept out of the sums).
fn bessik_scaled(x: f64, xnu: f64) -> (f64, f64) {
    let nl = (xnu + 0.5) as i64;
    let xmu = xnu - nl as f64;
    let xmu2 = xmu * xmu;
    let xi = 1.0 / x;
    let xi2 = 2.0 * xi;
    let mut h = (xnu * xi).max(TINY);
    let mut b = xi2 * xnu;
    let mut d = 0.0;
    let mut c = h;
    for _ in 0..10_000_000 {
        b += xi2;
        d = 1.0 / (b + d);
        c = b + 1.0 / c;
        let del = c * d;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    let mut ril = TINY;
    let mut ripl = h * ril;
    let ril1 = ril;
    let mut fact = xnu * xi;
    for _ in 0..nl {
        let ritemp = fact * ril + ripl;
        fact -= xi;
        ripl = fact * ritemp + ril;
        ril = ritemp;
    }
    let f = ripl / ril;
    let (rkmu0, rk1_0);
    if x < 2.0 {
        let x2 = 0.5 * x;
        let pimu = PI * xmu;
        let fact = if pimu.abs() < EPS {
            1.0
        } else {
            pimu / pimu.sin()
        };
        let d = -x2.ln();
        let e = xmu * d;
        let fact2 = if e.abs() < EPS { 1.0 } else { e.sinh() / e };
        let (gam1, gam2, gampl, gammi) = beschb(xmu);
        let mut ff = fact * (gam1 * e.cosh() + gam2 * fact2 * d);
        let mut sum = ff;
        let e = e.exp();
        let mut p = 0.5 * e / gampl;
        let mut q = 0.5 / (e * gammi);
        let mut c = 1.0;
        let d = x2 * x2;
        let mut sum1 = p;
        for i in 1..100_000 {
            let fi = i as f64;
            ff = (fi * ff + p + q) / (fi * fi - xmu2);
            c *= d / fi;
            p /= fi - xmu;
            q /= fi + xmu;
            let del = c * ff;
            sum += del;
            let del1 = c * (p - fi * ff);
            sum1 += del1;
            if del.abs() < sum.abs() * EPS {
                break;
            }
        }
        let ex = x.exp();
        rkmu0 = sum * ex;
        rk1_0 = sum1 * xi2 * ex;
    } else {
        let mut b = 2.0 * (1.0 + x);
        let mut d = 1.0 / b;
        let mut h = d;
        let mut delh = d;
        let mut q1 = 0.0;
        let mut q2 = 1.0;
        let a1 = 0.25 - xmu2;
        let mut q = a1;
        let mut c = a1;
        let mut a = -a1;
        let mut s = 1.0 + q * delh;
        for i in 2..1_000_000 {
            a -= 2.0 * (i - 1) as f64;
            c = -a * c / i as f64;
            let qnew = (q1 - b * q2) / a;
            q1 = q2;
            q2 = qnew;
            q += c * qnew;
            b += 2.0;
            d = 1.0 / (b + a * d);
            delh *= b * d - 1.0;
            h += delh;
            let dels = q * delh;
            s += dels;
            if (dels / s).abs() < EPS {
                break;
            }
        }
        h *= a1;
        rkmu0 = (PI / (2.0 * x)).sqrt() / s;
        rk1_0 = rkmu0 * (xmu + x + 0.5 - h) * xi;
    }
    let rkmup = xmu * xi * rkmu0 - rk1_0;
    let rimu = xi / (f * rkmu0 - rkmup);
    let ri = (rimu * ril1) / ril;
    let (mut rkmu, mut rk1) = (rkmu0, rk1_0);
    for i in 1..=nl {
        let rktemp = (xmu + i as f64) * xi2 * rk1 + rkmu;
        rkmu = rk1;
        rk1 = rktemp;
    }
    (ri, rkmu)
}

/// Hankel's asymptotic expansion of `(J_nu, Y_nu)` for large `x`.
fn jy_asymptotic(x: f64, nu: f64) -> (f64, f64) {
    let mu = 4.0 * nu * nu;
    let (mut p, mut q) = (1.0, 0.0);
    let mut term = 1.0;
    let mut last = f64::INFINITY;
    for k in 1..200 {
        let kf = k as f64;
        term *= (mu - (2.0 * kf - 1.0).powi(2)) / (kf * 8.0 * x);
        if term.abs() >= last {
            break;
        }
        last = term.abs();
        match k % 4 {
            1 => q += term,
            2 => p -= term,
            3 => q -= term,
            _ => p += term,
        }
        if term.abs() < 1e-17 {
            break;
        }
    }
    // sin and cos of x - (nu / 2 + 1/4) pi by the angle-difference formulas: the phase itself, a large number, would carry an
    // error of the size of its last digit
    let (sx, cx) = x.sin_cos();
    let (sa, ca) = ((0.5 * nu + 0.25) * PI).sin_cos();
    let (s, c) = (sx * ca - cx * sa, cx * ca + sx * sa);
    let r = (2.0 / (PI * x)).sqrt();
    (r * (p * c - q * s), r * (p * s + q * c))
}

/// `sin(pi v)` and `cos(pi v)` of a real order, exact at integers and half integers.
fn sincos_pi(v: f64) -> (f64, f64) {
    (super::gamma::sinpi(v), super::gamma::cospi(v))
}

/// `jv(v, x)`, `yv(v, x)` for any real order and positive `x`.
fn jy(v: f64, x: f64) -> (f64, f64) {
    if v < 0.0 {
        let nu = -v;
        let (j, y) = jy(nu, x);
        let (s, c) = sincos_pi(nu);
        // J_-nu = cos(nu pi) J_nu - sin(nu pi) Y_nu; Y_-nu = sin(nu pi) J_nu + cos(nu pi) Y_nu
        let jm = if nu == nu.floor() {
            if (nu as i64) % 2 == 0 { j } else { -j }
        } else {
            c * j - s * y
        };
        let ym = if nu == nu.floor() {
            if (nu as i64) % 2 == 0 { y } else { -y }
        } else {
            s * j + c * y
        };
        return (jm, ym);
    }
    if x > 25.0 && x > 0.5 * v * v {
        return jy_asymptotic(x, v);
    }
    if v > 2.0 && x * x < 4.0 * (v + 1.0) {
        // far below the turning point: J by its power series (underflowing gracefully), Y from the recurrence, minus infinity on overflow
        let (_, y, _, _) = bessjy(x, v);
        return (
            j_series(x, v),
            if y.is_finite() { y } else { f64::NEG_INFINITY },
        );
    }
    let (j, y, _, _) = bessjy(x, v);
    (j, y)
}

/// `J_nu(x)` by its power series, for `x^2 < 4 (nu + 1)`.
fn j_series(x: f64, nu: f64) -> f64 {
    let q = -0.25 * x * x;
    let mut term = 1.0;
    let mut sum = 1.0;
    for k in 1..1000 {
        let kf = f64::from(k);
        term *= q / (kf * (nu + kf));
        sum += term;
        if term.abs() < 1e-17 * sum.abs() {
            break;
        }
    }
    let log_pre = nu * (0.5 * x).ln() - super::gamma::gammaln(nu + 1.0);
    log_pre.exp() * sum
}

/// `jv(v, x)`: the Bessel function of the first kind of real order `v`.
#[must_use]
pub fn jv(v: f64, x: f64) -> f64 {
    if v.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return f64::NAN;
    }
    if x < 0.0 {
        // J_v(-x) = (-1)^v J_v(x): real only for integer order
        if v == v.floor() {
            let j = jv(v, -x);
            return if (v as i64) % 2 == 0 { j } else { -j };
        }
        return f64::NAN;
    }
    if x == 0.0 {
        return if v == 0.0 {
            1.0
        } else if v > 0.0 || v == v.floor() {
            0.0
        } else {
            f64::INFINITY
        };
    }
    jy(v, x).0
}

/// `yv(v, x)`: the Bessel function of the second kind of real order `v`.
#[must_use]
pub fn yv(v: f64, x: f64) -> f64 {
    if v.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    if x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        // Y_-nu = sin(nu pi) J_nu + cos(nu pi) Y_nu: the sign follows the floating-point cosine, as SciPy's
        return if v < 0.0 && (PI * v).cos() < 0.0 {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };
    }
    if x.is_infinite() {
        return f64::NAN;
    }
    jy(v, x).1
}

/// `j0(x)`.
#[must_use]
pub fn j0(x: f64) -> f64 {
    super::cephes::j0(x)
}

/// `j1(x)`.
#[must_use]
pub fn j1(x: f64) -> f64 {
    super::cephes::j1(x)
}

/// `y0(x)`.
#[must_use]
pub fn y0(x: f64) -> f64 {
    super::cephes::y0(x)
}

/// `y1(x)`.
#[must_use]
pub fn y1(x: f64) -> f64 {
    super::cephes::y1(x)
}

/// `jn(n, x)`: the Bessel function of the first kind of integer order.
#[must_use]
pub fn jn(n: i32, x: f64) -> f64 {
    jv(f64::from(n), x)
}

/// `yn(n, x)`: the Bessel function of the second kind of integer order.
#[must_use]
pub fn yn(n: i32, x: f64) -> f64 {
    yv(f64::from(n), x)
}

/// `jve(v, x) = jv(v, x) exp(-|Im x|)`: for real `x` this is `jv`.
#[must_use]
pub fn jve(v: f64, x: f64) -> f64 {
    if x == 0.0 && v < 0.0 && v != v.floor() {
        return f64::NAN;
    }
    jv(v, x)
}

/// `yve(v, x) = yv(v, x) exp(-|Im x|)`: for real `x` this is `yv`.
#[must_use]
pub fn yve(v: f64, x: f64) -> f64 {
    if x == 0.0 {
        return f64::NAN;
    }
    yv(v, x)
}

/// `(e^-|x| I_v(x), e^x K_v(x))` for `x > 0` and any real `v` (the reflection formulas for a negative order).
fn ik_scaled(v: f64, x: f64) -> (f64, f64) {
    let nu = v.abs();
    let (i, k) = if x > 50.0 && x > 5.0 * nu * nu {
        ik_asymptotic(x, nu)
    } else if x * x < 4.0 * (nu + 1.0) && nu > 2.0 {
        // far below the turning point: the power series for I, whose prefactor underflows gracefully
        let k = bessik_scaled(x, nu).1;
        (
            i_series_scaled(x, nu),
            if k.is_finite() { k } else { f64::INFINITY },
        )
    } else {
        bessik_scaled(x, nu)
    };
    if v < 0.0 && nu != nu.floor() {
        // I_-nu = I_nu + (2/pi) sin(nu pi) K_nu, with the scalings e^-x I and e^x K: the K term picks up e^-2x
        let (s, _) = sincos_pi(nu);
        return (i + FRAC_2_PI * s * k * (-2.0 * x).exp(), k);
    }
    (i, k)
}

/// `e^-x I_nu(x)` by its power series, for `x^2 < 4 (nu + 1)`.
fn i_series_scaled(x: f64, nu: f64) -> f64 {
    let q = 0.25 * x * x;
    let mut term = 1.0;
    let mut sum = 1.0;
    for k in 1..1000 {
        let kf = f64::from(k);
        term *= q / (kf * (nu + kf));
        sum += term;
        if term < 1e-17 * sum {
            break;
        }
    }
    let log_pre = nu * (0.5 * x).ln() - super::gamma::gammaln(nu + 1.0) - x;
    log_pre.exp() * sum
}

/// The asymptotic expansion of the scaled `I` and `K` for large `x`.
fn ik_asymptotic(x: f64, nu: f64) -> (f64, f64) {
    let mu = 4.0 * nu * nu;
    let (mut si, mut sk) = (1.0, 1.0);
    let mut ti = 1.0;
    let mut tk = 1.0;
    let mut last = f64::INFINITY;
    for k in 1..200 {
        let kf = k as f64;
        let f = (mu - (2.0 * kf - 1.0).powi(2)) / (kf * 8.0 * x);
        ti *= -f;
        tk *= f;
        if tk.abs() >= last {
            break;
        }
        last = tk.abs();
        si += ti;
        sk += tk;
        if tk.abs() < 1e-17 {
            break;
        }
    }
    (
        (1.0 / (2.0 * PI * x).sqrt()) * si,
        (PI / (2.0 * x)).sqrt() * sk,
    )
}

/// `ive(v, x) = iv(v, x) exp(-|x|)`.
#[must_use]
pub fn ive(v: f64, x: f64) -> f64 {
    if v.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    if x < 0.0 {
        if v == v.floor() {
            let i = ive(v, -x);
            return if (v as i64) % 2 == 0 { i } else { -i };
        }
        return f64::NAN;
    }
    if x == 0.0 {
        return if v == 0.0 {
            1.0
        } else if v > 0.0 || v == v.floor() {
            0.0
        } else {
            f64::NAN
        };
    }
    if x.is_infinite() {
        return f64::NAN;
    }
    ik_scaled(v, x).0
}

/// `iv(v, x)`: the modified Bessel function of the first kind.
#[must_use]
pub fn iv(v: f64, x: f64) -> f64 {
    if v.is_nan() || x.is_nan() || x.is_infinite() {
        return f64::NAN;
    }
    if x == 0.0 {
        return if v == 0.0 {
            1.0
        } else if v > 0.0 || v == v.floor() {
            0.0
        } else {
            f64::INFINITY
        };
    }
    let e = ive(v, x);
    if e.is_nan() {
        return f64::NAN;
    }
    e * x.abs().exp()
}

/// `kve(v, x) = kv(v, x) exp(x)`.
#[must_use]
pub fn kve(v: f64, x: f64) -> f64 {
    if v.is_nan() || x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::INFINITY;
    }
    if x.is_infinite() {
        return f64::NAN;
    }
    ik_scaled(v, x).1
}

/// `kv(v, x)`: the modified Bessel function of the second kind.
#[must_use]
pub fn kv(v: f64, x: f64) -> f64 {
    if x == f64::INFINITY && !v.is_nan() {
        return 0.0;
    }
    kve(v, x) * (-x).exp()
}

/// `i0(x)`.
#[must_use]
pub fn i0(x: f64) -> f64 {
    super::cephes::i0(x)
}

/// `i0e(x) = exp(-|x|) i0(x)`.
#[must_use]
pub fn i0e(x: f64) -> f64 {
    super::cephes::i0e(x)
}

/// `i1(x)`.
#[must_use]
pub fn i1(x: f64) -> f64 {
    super::cephes::i1(x)
}

/// `i1e(x) = exp(-|x|) i1(x)`.
#[must_use]
pub fn i1e(x: f64) -> f64 {
    super::cephes::i1e(x)
}

/// `k0(x)`.
#[must_use]
pub fn k0(x: f64) -> f64 {
    super::cephes::k0(x)
}

/// `k0e(x) = exp(x) k0(x)`.
#[must_use]
pub fn k0e(x: f64) -> f64 {
    super::cephes::k0e(x)
}

/// `k1(x)`.
#[must_use]
pub fn k1(x: f64) -> f64 {
    super::cephes::k1(x)
}

/// `k1e(x) = exp(x) k1(x)`.
#[must_use]
pub fn k1e(x: f64) -> f64 {
    super::cephes::k1e(x)
}

/// The `n`-th derivative of a cylinder function `c(v, x)` by `c^(n) = 2^-n sum_k (-1)^k binom(n, k) c(v - n + 2k, x)`.
fn cyl_derivative(c: impl Fn(f64, f64) -> f64, sign_flip: bool, v: f64, x: f64, n: u32) -> f64 {
    if n == 0 {
        return c(v, x);
    }
    let mut sum = 0.0;
    let mut binom = 1.0;
    for k in 0..=n {
        let term = binom * c(v - f64::from(n) + 2.0 * f64::from(k), x);
        let sign = if sign_flip || k % 2 == 0 { 1.0 } else { -1.0 };
        sum += sign * term;
        binom = binom * f64::from(n - k) / f64::from(k + 1);
    }
    sum / 2.0_f64.powi(n as i32)
}

/// `jvp(v, x, n)`: the `n`-th derivative of `jv` with respect to `x`.
#[must_use]
pub fn jvp(v: f64, x: f64, n: u32) -> f64 {
    cyl_derivative(jv, false, v, x, n)
}

/// `yvp(v, x, n)`: the `n`-th derivative of `yv` with respect to `x`.
#[must_use]
pub fn yvp(v: f64, x: f64, n: u32) -> f64 {
    cyl_derivative(yv, false, v, x, n)
}

/// `ivp(v, x, n)`: the `n`-th derivative of `iv` with respect to `x`.
#[must_use]
pub fn ivp(v: f64, x: f64, n: u32) -> f64 {
    cyl_derivative(iv, true, v, x, n)
}

/// `kvp(v, x, n)`: the `n`-th derivative of `kv` with respect to `x`.
#[must_use]
pub fn kvp(v: f64, x: f64, n: u32) -> f64 {
    if n == 0 {
        return kv(v, x);
    }
    // K'_v = -(K_{v-1} + K_{v+1}) / 2, repeated: (-1)^n 2^-n sum binom(n, k) K_{v - n + 2k}
    let mut sum = 0.0;
    let mut binom = 1.0;
    for k in 0..=n {
        sum += binom * kv(v - f64::from(n) + 2.0 * f64::from(k), x);
        binom = binom * f64::from(n - k) / f64::from(k + 1);
    }
    let sign = if n.is_multiple_of(2) { 1.0 } else { -1.0 };
    sign * sum / 2.0_f64.powi(n as i32)
}

// ---------------------------------------------------------------------------------------------------------------------
// spherical Bessel functions

/// `spherical_jn(n, x)`: the spherical Bessel function of the first kind, `sqrt(pi / 2x) J_{n + 1/2}(x)`.
#[must_use]
pub fn spherical_jn(n: i32, x: f64) -> f64 {
    if n < 0 || x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return 0.0;
    }
    if x == 0.0 {
        return if n == 0 { 1.0 } else { 0.0 };
    }
    if x < 0.0 {
        let j = spherical_jn(n, -x);
        return if n % 2 == 0 { j } else { -j };
    }
    if n == 0 {
        return x.sin() / x;
    }
    if x < f64::from(n) {
        return (PI / (2.0 * x)).sqrt() * jv(f64::from(n) + 0.5, x);
    }
    // upward recurrence from j0, j1 is stable for x > n
    let (mut a, mut b) = (x.sin() / x, (x.sin() / x - x.cos()) / x);
    for k in 1..n {
        let c = (2 * k + 1) as f64 / x * b - a;
        a = b;
        b = c;
    }
    b
}

/// `spherical_yn(n, x)`: the spherical Bessel function of the second kind.
#[must_use]
pub fn spherical_yn(n: i32, x: f64) -> f64 {
    if n < 0 || x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x.is_infinite() {
        return 0.0;
    }
    if x < 0.0 {
        let y = spherical_yn(n, -x);
        return if n % 2 == 0 { -y } else { y };
    }
    let (mut a, mut b) = (-x.cos() / x, -x.cos() / (x * x) - x.sin() / x);
    if n == 0 {
        return a;
    }
    for k in 1..n {
        let c = (2 * k + 1) as f64 / x * b - a;
        a = b;
        b = c;
    }
    b
}

/// `spherical_in(n, x)`: the modified spherical Bessel function of the first kind.
#[must_use]
pub fn spherical_in(n: i32, x: f64) -> f64 {
    if n < 0 || x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return if n == 0 { 1.0 } else { 0.0 };
    }
    if x.is_infinite() {
        return if x > 0.0 || n % 2 == 0 {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };
    }
    if x < 0.0 {
        let i = spherical_in(n, -x);
        return if n % 2 == 0 { i } else { -i };
    }
    (PI / (2.0 * x)).sqrt() * iv(f64::from(n) + 0.5, x)
}

/// `spherical_kn(n, x)`: the modified spherical Bessel function of the second kind (continued to negative `x` by the same formulas).
#[must_use]
pub fn spherical_kn(n: i32, x: f64) -> f64 {
    if n < 0 || x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::INFINITY;
    }
    if x.is_infinite() {
        return if x > 0.0 {
            0.0
        } else if n % 2 == 0 {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    // k_0 = pi e^-x / (2x), k_1 = pi e^-x (x + 1) / (2 x^2), k_(m+1) = k_(m-1) + (2m + 1) / x k_m
    let e = PI * (-x).exp() / 2.0;
    let (mut a, mut b) = (e / x, e * (x + 1.0) / (x * x));
    if n == 0 {
        return a;
    }
    for m in 1..n {
        let c = a + (2 * m + 1) as f64 / x * b;
        a = b;
        b = c;
    }
    b
}

// ---------------------------------------------------------------------------------------------------------------------
// Airy functions

const AI0: f64 = 0.355_028_053_887_817_2;
const AIP0: f64 = -0.258_819_403_792_806_8;

/// `(Ai, Ai', Bi, Bi')` at `x`, from the Maclaurin series for small `|x|` and Bessel functions of order 1/3 and 2/3 beyond.
fn airy_all(x: f64) -> (f64, f64, f64, f64) {
    if x.abs() < 2.0 {
        // Ai = c1 f - c2 g, Bi = sqrt(3) (c1 f + c2 g), f = sum a_k x^(3k), g = sum b_k x^(3k+1),
        // a_(k+1) = a_k / ((3k+2)(3k+3)), b_(k+1) = b_k / ((3k+3)(3k+4))
        let x3 = x * x * x;
        let (mut ta, mut tb) = (1.0, 1.0); // a_k x^(3k), b_k x^(3k)
        let (mut f, mut g) = (1.0, x);
        let (mut df, mut dg) = (0.0, 1.0);
        let mut u = x * x; // a_k x^(3k-1) for k = 1 (before the 1/6)
        let mut k = 0.0_f64;
        for _ in 0..100 {
            let (a2, a3, b3, b4) = (3.0 * k + 2.0, 3.0 * k + 3.0, 3.0 * k + 3.0, 3.0 * k + 4.0);
            ta *= x3 / (a2 * a3);
            tb *= x3 / (b3 * b4);
            f += ta;
            g += tb * x;
            // f' = sum 3(k+1) a_(k+1) x^(3k+2); g' = sum (3(k+1)+1) b_(k+1) x^(3(k+1))
            let a_next_over_x = u / (a2 * a3);
            df += 3.0 * (k + 1.0) * a_next_over_x;
            dg += (3.0 * (k + 1.0) + 1.0) * tb;
            u = a_next_over_x * x3;
            k += 1.0;
            if ta.abs() < 1e-19 && (tb * x).abs() < 1e-19 && a_next_over_x.abs() < 1e-19 {
                break;
            }
        }
        let (c1, c2) = (AI0, -AIP0);
        let sqrt3 = 3.0_f64.sqrt();
        return (
            c1 * f - c2 * g,
            c1 * df - c2 * dg,
            sqrt3 * (c1 * f + c2 * g),
            sqrt3 * (c1 * df + c2 * dg),
        );
    }
    let ax = x.abs();
    let zeta = 2.0 / 3.0 * ax * ax.sqrt();
    let sqrt3 = 3.0_f64.sqrt();
    if x > 0.0 {
        let (i13, k13) = ik_scaled(1.0 / 3.0, zeta);
        let (im13, _) = ik_scaled(-1.0 / 3.0, zeta);
        let (i23, k23) = ik_scaled(2.0 / 3.0, zeta);
        let (im23, _) = ik_scaled(-2.0 / 3.0, zeta);
        let e = (-zeta).exp();
        let ez = zeta.exp();
        let ai = FRAC_1_PI * (ax / 3.0).sqrt() * k13 * e;
        let aip = -ax / (PI * sqrt3) * k23 * e;
        let bi = (ax / 3.0).sqrt() * (im13 + i13) * ez;
        let bip = ax / sqrt3 * (im23 + i23) * ez;
        (ai, aip, bi, bip)
    } else {
        let (j13, _) = jy(1.0 / 3.0, zeta);
        let (jm13, _) = jy(-1.0 / 3.0, zeta);
        let (j23, _) = jy(2.0 / 3.0, zeta);
        let (jm23, _) = jy(-2.0 / 3.0, zeta);
        let ai = ax.sqrt() / 3.0 * (j13 + jm13);
        let aip = ax / 3.0 * (j23 - jm23);
        let bi = (ax / 3.0).sqrt() * (jm13 - j13);
        let bip = ax / sqrt3 * (jm23 + j23);
        (ai, aip, bi, bip)
    }
}

/// `airy(x)`: the Airy functions and their derivatives `(Ai, Ai', Bi, Bi')`.
#[must_use]
pub fn airy(x: f64) -> (f64, f64, f64, f64) {
    if x.is_nan() {
        return (x, x, x, x);
    }
    if x.is_infinite() {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    // as SciPy: Cephes for small arguments, AMOS (here: the series and asymptotics of `airy_all`) for large ones
    if x.abs() <= 10.0 {
        return super::cephes::airy(x);
    }
    if x <= -1_048_575.999_674_478_4 {
        // AMOS gives up for arguments this negative (found by bisection, about -2^20)
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    if x >= 103.282_779_946_005_22 {
        // Bi overflows and Ai underflows: where AMOS gives up (found by bisection; Cephes' MAXAIRY, 103.892, is further out)
        return (0.0, 0.0, f64::NAN, f64::NAN);
    }
    airy_all(x)
}

/// `airye(x)`: the exponentially scaled Airy functions: `Ai` and `Ai'` times `exp(2/3 x^(3/2))`, `Bi` and `Bi'` times
/// `exp(-|2/3 x^(3/2)|)`.
#[must_use]
pub fn airye(x: f64) -> (f64, f64, f64, f64) {
    if x.is_nan() {
        return (x, x, x, x);
    }
    if x.is_infinite() {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    let zeta = 2.0 / 3.0 * x.abs() * x.abs().sqrt();
    if x < 0.0 {
        // the scale factor of Ai is complex there: SciPy returns NaN for Ai and Ai', Bi unscaled
        let (_, _, bi, bip) = airy_all(x);
        return (f64::NAN, f64::NAN, bi, bip);
    }
    if x > 2.0 && x < 1e300 {
        let sqrt3 = 3.0_f64.sqrt();
        let (i13, k13) = ik_scaled(1.0 / 3.0, zeta);
        let (im13, _) = ik_scaled(-1.0 / 3.0, zeta);
        let (i23, k23) = ik_scaled(2.0 / 3.0, zeta);
        let (im23, _) = ik_scaled(-2.0 / 3.0, zeta);
        return (
            FRAC_1_PI * (x / 3.0).sqrt() * k13,
            -x / (PI * sqrt3) * k23,
            (x / 3.0).sqrt() * (im13 + i13),
            x / sqrt3 * (im23 + i23),
        );
    }
    let (ai, aip, bi, bip) = airy_all(x);
    let (sa, sb) = if x > 0.0 {
        (zeta.exp(), (-zeta).exp())
    } else {
        (1.0, 1.0)
    };
    (ai * sa, aip * sa, bi * sb, bip * sb)
}

/// `gamma` re-exported for the callers that need `Gamma(1 + v)` next to the Bessel functions.
#[must_use]
pub fn gamma_1p(v: f64) -> f64 {
    gamma(1.0 + v)
}

fn zeros_of(f: impl Fn(f64) -> f64, start: f64, count: usize) -> Vec<f64> {
    let step = 0.05;
    let mut out = Vec::with_capacity(count);
    let (mut a, mut fa) = (start, f(start));
    while out.len() < count {
        let b = a + step;
        let fb = f(b);
        if fa == 0.0 {
            out.push(a);
        } else if fa * fb < 0.0 {
            let (mut lo, mut hi, mut flo) = (a, b, fa);
            for _ in 0..100 {
                let mid = 0.5 * (lo + hi);
                let fm = f(mid);
                if fm == 0.0 {
                    lo = mid;
                    hi = mid;
                    break;
                }
                if flo * fm < 0.0 {
                    hi = mid;
                } else {
                    lo = mid;
                    flo = fm;
                }
            }
            out.push(0.5 * (lo + hi));
        }
        a = b;
        fa = fb;
    }
    out
}

/// `jn_zeros(n, nt)`: the first `nt` positive zeros of `J_n`.
#[must_use]
pub fn jn_zeros(n: i32, nt: usize) -> Vec<f64> {
    zeros_of(|x| jn(n, x), f64::from(n.abs()) + 0.01, nt)
}

/// `jnp_zeros(n, nt)`: the first `nt` positive zeros of `J_n'`.
#[must_use]
pub fn jnp_zeros(n: i32, nt: usize) -> Vec<f64> {
    zeros_of(|x| jvp(f64::from(n), x, 1), 0.01, nt)
}

/// `yn_zeros(n, nt)`: the first `nt` positive zeros of `Y_n`.
#[must_use]
pub fn yn_zeros(n: i32, nt: usize) -> Vec<f64> {
    zeros_of(|x| yn(n, x), 0.01, nt)
}

/// `ynp_zeros(n, nt)`: the first `nt` positive zeros of `Y_n'`.
#[must_use]
pub fn ynp_zeros(n: i32, nt: usize) -> Vec<f64> {
    zeros_of(|x| yvp(f64::from(n), x, 1), 0.01, nt)
}
