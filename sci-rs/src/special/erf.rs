//! The error function and its relatives: `erf`, `erfc`, `erfcx`, `erfi`, `erfinv`, `erfcinv`, `dawsn`, `fresnel`, and the normal
//! distribution's `ndtr`, `log_ndtr`, `ndtri`.
//!
//! The error function is summed from a series of positive terms for small arguments and from Laplace's continued fraction for
//! large ones; the inverses are Newton or Halley iterations on those.

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI, PI, SQRT_2};

use num_core::Complex;

const SQRT_PI: f64 = 1.772_453_850_905_516;

/// `sqrt(pi) e^{x^2} erfc(x)` for `x >= 2`, by Laplace's continued fraction evaluated backwards from a fixed depth.
fn erfcx_cf(x: f64) -> f64 {
    // x + (1/2)/(x + (2/2)/(x + (3/2)/(x + ...)))
    let depth = if x >= 8.0 {
        20
    } else if x >= 4.0 {
        60
    } else {
        200
    };
    let mut tail = x;
    for k in (1..=depth).rev() {
        tail = x + (k as f64 / 2.0) / tail;
    }
    1.0 / tail
}

/// `erfcx(x) = e^{x^2} erfc(x)`.
#[must_use]
pub fn erfcx(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    if x == f64::NEG_INFINITY {
        return f64::INFINITY;
    }
    if x < 0.0 {
        if x < -26.7 {
            return f64::INFINITY;
        }
        return 2.0 * (x * x).exp() - erfcx(-x);
    }
    if x >= 2.0 {
        return erfcx_cf(x) / SQRT_PI;
    }
    (x * x).exp() * (1.0 - erf(x))
}

/// `1 / sqrt(pi)`.
const FRAC_1_SQRT_PI: f64 = 0.564_189_583_547_756_3;

#[allow(clippy::excessive_precision)]
const CODY_A: [f64; 5] = [
    3.161_123_743_870_565_6e0,
    1.138_641_541_510_501_56e2,
    3.774_852_376_853_020_21e2,
    3.209_377_589_138_469_47e3,
    1.857_777_061_846_031_53e-1,
];
#[allow(clippy::excessive_precision)]
const CODY_B: [f64; 4] = [
    2.360_129_095_234_412_09e1,
    2.440_246_379_344_441_73e2,
    1.282_616_526_077_372_28e3,
    2.844_236_833_439_170_62e3,
];
#[allow(clippy::excessive_precision)]
const CODY_C: [f64; 9] = [
    5.641_884_969_886_700_89e-1,
    8.883_149_794_388_375_94e0,
    6.611_919_063_714_162_95e1,
    2.986_351_381_974_001_31e2,
    8.819_522_212_417_690_90e2,
    1.712_047_612_634_070_58e3,
    2.051_078_377_826_071_47e3,
    1.230_339_354_797_997_25e3,
    2.153_115_354_744_038_46e-8,
];
#[allow(clippy::excessive_precision)]
const CODY_D: [f64; 8] = [
    1.574_492_611_070_983_47e1,
    1.176_939_508_913_124_99e2,
    5.371_811_018_620_098_58e2,
    1.621_389_574_566_690_19e3,
    3.290_799_235_733_459_63e3,
    4.362_619_090_143_247_16e3,
    3.439_367_674_143_721_64e3,
    1.230_339_354_803_749_42e3,
];
#[allow(clippy::excessive_precision)]
const CODY_P: [f64; 6] = [
    3.053_266_349_612_323_44e-1,
    3.603_448_999_498_044_39e-1,
    1.257_817_261_112_292_46e-1,
    1.608_378_514_874_227_66e-2,
    6.587_491_615_298_378_03e-4,
    1.631_538_713_730_209_78e-2,
];
#[allow(clippy::excessive_precision)]
const CODY_Q: [f64; 5] = [
    2.568_520_192_289_822_42e0,
    1.872_952_849_923_467_25e0,
    5.279_051_029_514_284_12e-1,
    6.051_834_131_244_131_91e-2,
    2.335_204_976_268_691_85e-3,
];

/// W. J. Cody's rational Chebyshev approximations (`calerf`): `erf(x)` or, with `want_erfc`, `erfc(x)`.
fn calerf(x: f64, want_erfc: bool) -> f64 {
    let y = x.abs();
    if y <= 0.468_75 {
        let ysq = y * y;
        let mut xnum = CODY_A[4] * ysq;
        let mut xden = ysq;
        for i in 0..3 {
            xnum = (xnum + CODY_A[i]) * ysq;
            xden = (xden + CODY_B[i]) * ysq;
        }
        let r = x * (xnum + CODY_A[3]) / (xden + CODY_B[3]);
        return if want_erfc { 1.0 - r } else { r };
    }
    let r = if y <= 4.0 {
        let mut xnum = CODY_C[8] * y;
        let mut xden = y;
        for i in 0..7 {
            xnum = (xnum + CODY_C[i]) * y;
            xden = (xden + CODY_D[i]) * y;
        }
        (xnum + CODY_C[7]) / (xden + CODY_D[7])
    } else {
        let ysq = 1.0 / (y * y);
        let mut xnum = CODY_P[5] * ysq;
        let mut xden = ysq;
        for i in 0..4 {
            xnum = (xnum + CODY_P[i]) * ysq;
            xden = (xden + CODY_Q[i]) * ysq;
        }
        let r = ysq * (xnum + CODY_P[4]) / (xden + CODY_Q[4]);
        (FRAC_1_SQRT_PI - r) / y
    };
    let ysq = (y * 16.0).trunc() / 16.0;
    let del = (y - ysq) * (y + ysq);
    // SciPy flushes the subnormal tail of erfc to zero
    let erfc_y = if y * y > 709.0 {
        0.0
    } else {
        (-ysq * ysq).exp() * (-del).exp() * r
    };
    match (want_erfc, x > 0.0) {
        (false, true) => 1.0 - erfc_y,
        (false, false) => erfc_y - 1.0,
        (true, true) => erfc_y,
        (true, false) => 2.0 - erfc_y,
    }
}

/// `erf(x)`: the error function.
#[must_use]
pub fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x.is_infinite() {
        return x.signum();
    }
    calerf(x, false)
}

/// `erfc(x) = 1 - erf(x)`, without the cancellation for large `x`.
#[must_use]
pub fn erfc(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    if x == f64::NEG_INFINITY {
        return 2.0;
    }
    calerf(x, true)
}

/// `dawsn(x)`: Dawson's integral `e^{-x^2} int_0^x e^{t^2} dt`.
#[must_use]
pub fn dawsn(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x < 0.0 {
        return -dawsn(-x);
    }
    if x == 0.0 {
        return x;
    }
    if x < 8.0 {
        // e^{-x^2} sum x^(2n+1) / (n! (2n+1)), all terms positive
        let x2 = x * x;
        let mut power = x;
        let mut sum = x;
        let mut n = 0.0;
        loop {
            n += 1.0;
            power *= x2 / n;
            let term = power / (2.0 * n + 1.0);
            sum += term;
            if term < 1e-17 * sum {
                break;
            }
        }
        return (-x2).exp() * sum;
    }
    // the asymptotic series 1/(2x) sum (2k-1)!! / (2 x^2)^k, summed while its terms shrink
    let r = 1.0 / (2.0 * x * x);
    let mut term = 1.0;
    let mut sum = 1.0;
    for k in 1..200 {
        let next = term * (2 * k - 1) as f64 * r;
        if next >= term {
            break;
        }
        term = next;
        sum += term;
        if term < 1e-17 {
            break;
        }
    }
    sum / (2.0 * x)
}

/// `erfi(x) = -i erf(i x)`: the imaginary error function.
#[must_use]
pub fn erfi(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x.is_infinite() {
        return x;
    }
    if x.abs() > 26.7 {
        return if x > 0.0 {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };
    }
    FRAC_2_SQRT_PI * (x * x).exp() * dawsn(x)
}

/// The initial approximation of Winitzki for `erfinv`.
fn erfinv_start(y: f64) -> f64 {
    let a = 0.147;
    let l = (1.0 - y * y).ln();
    let t = 2.0 / (PI * a) + l / 2.0;
    y.signum() * ((t * t - l / a).sqrt() - t).sqrt()
}

/// `erfinv(y)`: the inverse of `erf`, on `(-1, 1)`; `+-inf` at `+-1`, NaN outside.
#[must_use]
pub fn erfinv(y: f64) -> f64 {
    if y.is_nan() || y.abs() > 1.0 {
        return f64::NAN;
    }
    if y == 1.0 {
        return f64::INFINITY;
    }
    if y == -1.0 {
        return f64::NEG_INFINITY;
    }
    if y == 0.0 {
        return y;
    }
    if y.abs() > 0.9 {
        return y.signum() * erfcinv(1.0 - y.abs());
    }
    let mut x = erfinv_start(y);
    for _ in 0..6 {
        let f = erf(x) - y;
        let d = FRAC_2_SQRT_PI * (-x * x).exp();
        // Halley's step
        let dx = f / (d + x * f);
        x -= dx;
        if dx.abs() <= 1e-16 * x.abs() {
            break;
        }
    }
    x
}

/// `erfcinv(y)`: the inverse of `erfc`, on `(0, 2)`; `inf` at 0, `-inf` at 2, NaN outside.
#[must_use]
pub fn erfcinv(y: f64) -> f64 {
    if y.is_nan() || !(0.0..=2.0).contains(&y) {
        return f64::NAN;
    }
    if y == 0.0 {
        return f64::INFINITY;
    }
    if y == 2.0 {
        return f64::NEG_INFINITY;
    }
    if y == 1.0 {
        return -0.0;
    }
    if y > 1.0 {
        return -erfcinv(2.0 - y);
    }
    if y > 0.1 {
        return erfinv(1.0 - y);
    }
    // solve ln erfcx(x) - x^2 = ln y by Newton's method, from the asymptotic start x ~ sqrt(-ln(y sqrt(pi) x))
    let ly = y.ln();
    let mut x = (-ly - 0.5 * (-ly).max(1.0).ln() - 0.5 * PI.ln())
        .max(0.2)
        .sqrt();
    for _ in 0..30 {
        let ex = erfcx(x);
        let g = ex.ln() - x * x - ly;
        let dg = -FRAC_2_SQRT_PI / ex;
        let dx = g / dg;
        x -= dx;
        if dx.abs() <= 1e-16 * x.abs() {
            break;
        }
    }
    x
}

/// `ndtr(x)`: the standard normal distribution function.
#[must_use]
pub fn ndtr(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    0.5 * erfc(-x * FRAC_1_SQRT_2)
}

/// `log_ndtr(x)`: the logarithm of the standard normal distribution function, accurate in the far tails.
#[must_use]
pub fn log_ndtr(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x == f64::NEG_INFINITY {
        return x;
    }
    if x > 0.0 {
        return (-ndtr(-x)).ln_1p();
    }
    if x > -1.0 {
        return ndtr(x).ln();
    }
    // ln(erfc(t)/2) = ln(erfcx(t) / 2) - t^2 with t = -x / sqrt(2)
    let t = -x * FRAC_1_SQRT_2;
    (0.5 * erfcx(t)).ln() - t * t
}

/// `ndtri(p)`: the inverse of `ndtr`, the standard normal quantile.
#[must_use]
pub fn ndtri(p: f64) -> f64 {
    if p.is_nan() || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::NEG_INFINITY;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    -SQRT_2 * erfcinv(2.0 * p)
}

/// `fresnel(x)`: the Fresnel integrals `(S(x), C(x))`.
#[must_use]
pub fn fresnel(x: f64) -> (f64, f64) {
    if x.is_nan() {
        return (x, x);
    }
    if x.is_infinite() {
        let h = 0.5_f64.copysign(x);
        return (h, h);
    }
    let ax = x.abs();
    let (s, c) = if ax <= 1.5 {
        // power series: C = sum (-1)^n t^(2n) ax / ((2n)! (4n+1)), S = sum (-1)^n t^(2n+1) ax / ((2n+1)! (4n+3)), t = pi ax^2 / 2
        let t = PI / 2.0 * ax * ax;
        let (mut c, mut s) = (0.0, 0.0);
        let mut term = ax; // t^k / k! * ax
        for k in 0..60_usize {
            let sign = if (k / 2) % 2 == 0 { 1.0 } else { -1.0 };
            if k % 2 == 0 {
                c += sign * term / (2 * k + 1) as f64;
            } else {
                s += sign * term / (2 * k + 1) as f64;
            }
            term *= t / (k + 1) as f64;
            if term < 1e-18 * (c.abs() + s.abs()).max(1e-300) && k > 4 {
                break;
            }
        }
        (s, c)
    } else {
        // Lentz's continued fraction for the auxiliary functions
        let pix2 = PI * ax * ax;
        let mut b = Complex::new(1.0, -pix2);
        let mut cc = Complex::new(1e300, 0.0);
        let mut d = Complex::new(1.0, 0.0) / b;
        let mut h = d;
        let mut n = -1.0;
        for _ in 2..2000 {
            n += 2.0;
            let a = -n * (n + 1.0);
            b += Complex::new(4.0, 0.0);
            d = Complex::new(1.0, 0.0) / (Complex::new(a, 0.0) * d + b);
            cc = b + Complex::new(a, 0.0) / cc;
            let del = cc * d;
            h *= del;
            if (del.re - 1.0).abs() + del.im.abs() < 1e-16 {
                break;
            }
        }
        h *= Complex::new(ax, -ax);
        let cs = Complex::new(0.5, 0.5)
            * (Complex::new(1.0, 0.0) - Complex::new((0.5 * pix2).cos(), (0.5 * pix2).sin()) * h);
        (cs.im, cs.re)
    };
    if x < 0.0 { (-s, -c) } else { (s, c) }
}
