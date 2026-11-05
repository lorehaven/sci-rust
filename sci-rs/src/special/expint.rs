//! Exponential integrals and related functions: `exp1`, `expi`, `expn`, `sici`, `shichi`, `spence`, `lambertw`.

use std::f64::consts::PI;

use num_core::Complex;

const EULER: f64 = 0.577_215_664_901_532_9;
const EPS: f64 = 1e-16;
const TINY: f64 = 1e-300;

/// `E_1(x)` for `x > 0`.
fn e1_positive(x: f64) -> f64 {
    if x <= 1.0 {
        // -gamma - ln x - sum_{k>=1} (-x)^k / (k k!)
        let mut sum = 0.0;
        let mut term = 1.0;
        for k in 1..200 {
            let kf = f64::from(k);
            term *= -x / kf;
            let t = term / kf;
            sum += t;
            if t.abs() < 1e-18 * sum.abs() {
                break;
            }
        }
        return -EULER - x.ln() - sum;
    }
    // Lentz's continued fraction
    let mut b = x + 1.0;
    let mut c = 1.0 / TINY;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..100_000 {
        let a = -f64::from(i) * f64::from(i);
        b += 2.0;
        d = 1.0 / (a * d + b);
        c = b + a / c;
        let del = c * d;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    h * (-x).exp()
}

/// `exp1(x)`: the exponential integral `E_1(x)`, NaN for negative `x` (real input).
#[must_use]
pub fn exp1(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::INFINITY;
    }
    if x.is_infinite() {
        return 0.0;
    }
    e1_positive(x)
}

/// `expi(x)`: the exponential integral `Ei(x)`.
#[must_use]
pub fn expi(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x == f64::INFINITY {
        return x;
    }
    if x == f64::NEG_INFINITY {
        return 0.0;
    }
    if x < 0.0 {
        return -e1_positive(-x);
    }
    if x > 710.0 {
        return f64::INFINITY;
    }
    if x > 40.0 {
        // asymptotic: e^x / x sum k! / x^k, summed while the terms shrink
        let mut term = 1.0;
        let mut sum = 1.0;
        for k in 1..200 {
            let next = term * f64::from(k) / x;
            if next >= term {
                break;
            }
            term = next;
            sum += term;
            if term < 1e-17 * sum {
                break;
            }
        }
        return x.exp() / x * sum;
    }
    // gamma + ln x + sum x^k / (k k!), positive terms
    let mut sum = 0.0;
    let mut term = 1.0;
    for k in 1..500 {
        let kf = f64::from(k);
        term *= x / kf;
        let t = term / kf;
        sum += t;
        if t < 1e-18 * sum {
            break;
        }
    }
    EULER + x.ln() + sum
}

/// `expn(n, x)`: the generalised exponential integral `E_n(x) = int_1^inf e^(-x t) / t^n dt`.
#[must_use]
pub fn expn(n: u32, x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if n == 0 {
        if x == 0.0 {
            return f64::INFINITY;
        }
        let v = (-x).exp() / x;
        return if v < f64::MIN_POSITIVE { 0.0 } else { v };
    }
    if x == 0.0 {
        return if n > 1 {
            1.0 / f64::from(n - 1)
        } else {
            f64::INFINITY
        };
    }
    if x.is_infinite() {
        return 0.0;
    }
    if n == 1 {
        let v = exp1(x);
        return if v < f64::MIN_POSITIVE { 0.0 } else { v };
    }
    let nm1 = f64::from(n - 1);
    if x > 1.0 {
        let mut b = x + f64::from(n);
        let mut c = 1.0 / TINY;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..100_000 {
            let a = -f64::from(i) * (nm1 + f64::from(i));
            b += 2.0;
            d = 1.0 / (a * d + b);
            c = b + a / c;
            let del = c * d;
            h *= del;
            if (del - 1.0).abs() < EPS {
                break;
            }
        }
        let v = h * (-x).exp();
        return if v < f64::MIN_POSITIVE { 0.0 } else { v };
    }
    // the series
    let mut ans = if nm1 != 0.0 {
        1.0 / nm1
    } else {
        -x.ln() - EULER
    };
    let mut fact = 1.0;
    for i in 1..=100_000_u32 {
        fact *= -x / f64::from(i);
        let del = if f64::from(i) != nm1 {
            -fact / (f64::from(i) - nm1)
        } else {
            let psi = (1..=n - 1).map(|k| 1.0 / f64::from(k)).sum::<f64>() - EULER;
            fact * (-x.ln() + psi)
        };
        ans += del;
        if del.abs() < ans.abs() * EPS {
            break;
        }
    }
    ans
}

/// `sici(x)`: the sine and cosine integrals `(Si(x), Ci(x))`.
#[must_use]
pub fn sici(x: f64) -> (f64, f64) {
    if x.is_nan() {
        return (x, x);
    }
    if x.is_infinite() {
        return (PI / 2.0 * x.signum(), if x > 0.0 { 0.0 } else { f64::NAN });
    }
    if x == 0.0 {
        return (0.0, f64::NEG_INFINITY);
    }
    let t = x.abs();
    let (si, ci);
    if t <= 2.0 {
        // Si = sum (-1)^k t^(2k+1) / ((2k+1)(2k+1)!), Ci = gamma + ln t + sum (-1)^k t^(2k) / (2k (2k)!)
        let (mut s, mut c) = (0.0, 0.0);
        let mut term = t; // t^j / j!
        let mut j = 1.0_f64;
        let mut sign_s = 1.0;
        let mut sign_c = -1.0;
        for _ in 0..200 {
            s += sign_s * term / j;
            sign_s = -sign_s;
            term *= t / (j + 1.0);
            j += 1.0;
            c += sign_c * term / j;
            sign_c = -sign_c;
            term *= t / (j + 1.0);
            j += 1.0;
            if term < 1e-19 {
                break;
            }
        }
        si = s;
        ci = EULER + t.ln() + c;
    } else {
        // the complex continued fraction
        let mut b = Complex::new(1.0, t);
        let mut c = Complex::new(1.0 / TINY, 0.0);
        let mut d = Complex::new(1.0, 0.0) / b;
        let mut h = d;
        for i in 2..100_000 {
            let a = -f64::from(i - 1) * f64::from(i - 1);
            b += Complex::new(2.0, 0.0);
            d = Complex::new(1.0, 0.0) / (Complex::new(a, 0.0) * d + b);
            c = b + Complex::new(a, 0.0) / c;
            let del = c * d;
            h *= del;
            if (del.re - 1.0).abs() + del.im.abs() < EPS {
                break;
            }
        }
        h *= Complex::new(t.cos(), -t.sin());
        ci = -h.re;
        si = PI / 2.0 + h.im;
    }
    if x < 0.0 { (-si, ci) } else { (si, ci) }
}

/// `shichi(x)`: the hyperbolic sine and cosine integrals `(Shi(x), Chi(x))`.
#[must_use]
pub fn shichi(x: f64) -> (f64, f64) {
    if x.is_nan() {
        return (x, x);
    }
    if x.is_infinite() {
        return (x, f64::INFINITY);
    }
    if x == 0.0 {
        return (0.0, f64::NEG_INFINITY);
    }
    let t = x.abs();
    let (shi, chi);
    if t < 8.0 {
        let (mut s, mut c) = (0.0, 0.0);
        let mut term = t; // t^j / j!
        let mut j = 1.0_f64;
        for _ in 0..200 {
            s += term / j;
            term *= t / (j + 1.0);
            j += 1.0;
            c += term / j;
            term *= t / (j + 1.0);
            j += 1.0;
            if term < 1e-19 {
                break;
            }
        }
        shi = s;
        chi = EULER + t.ln() + c;
    } else {
        let (ei, e1) = (expi(t), exp1(t));
        shi = 0.5 * (ei + e1);
        chi = 0.5 * (ei - e1);
    }
    if x < 0.0 { (-shi, chi) } else { (shi, chi) }
}

/// `Li_2(y)` for real `y <= 1`.
fn dilog(y: f64) -> f64 {
    if y == 1.0 {
        return PI * PI / 6.0;
    }
    if y == 0.0 {
        return 0.0;
    }
    if y > 1.0 {
        return f64::NAN;
    }
    if y < -1.0 {
        // inversion: Li2(y) = -pi^2/6 - ln^2(-y) / 2 - Li2(1/y)
        let l = (-y).ln();
        return -PI * PI / 6.0 - 0.5 * l * l - dilog(1.0 / y);
    }
    if y < -0.5 {
        // Landen: Li2(y) = -Li2(y / (y - 1)) - ln^2(1 - y) / 2
        let l = (1.0 - y).ln();
        return -dilog(y / (y - 1.0)) - 0.5 * l * l;
    }
    if y > 0.5 {
        // reflection: Li2(y) = pi^2/6 - ln y ln(1 - y) - Li2(1 - y)
        return PI * PI / 6.0 - y.ln() * (1.0 - y).ln() - dilog(1.0 - y);
    }
    let mut sum = 0.0;
    let mut p = y;
    for k in 1..200 {
        let kf = f64::from(k);
        sum += p / (kf * kf);
        p *= y;
        if p.abs() < 1e-18 {
            break;
        }
    }
    sum
}

/// `spence(z)`: Spence's function `int_1^z ln(t) / (1 - t) dt = Li_2(1 - z)`, for `z >= 0` (NaN below, as SciPy's real ufunc).
#[must_use]
pub fn spence(z: f64) -> f64 {
    if z.is_nan() || z < 0.0 {
        return f64::NAN;
    }
    if z == 0.0 {
        return PI * PI / 6.0;
    }
    if z.is_infinite() {
        return f64::NAN;
    }
    dilog(1.0 - z)
}

/// `lambertw(z, k)`: the branch `k` of the Lambert W function, the solution of `w e^w = z`.
#[must_use]
pub fn lambertw(z: Complex<f64>, k: i32) -> Complex<f64> {
    let nan = Complex::new(f64::NAN, f64::NAN);
    if z.re.is_nan() || z.im.is_nan() {
        return nan;
    }
    let zero = Complex::new(0.0, 0.0);
    if z.im == 0.0 && z.re == -0.367_879_441_171_442_33 && k <= 0 {
        // SciPy returns NaN at the double nearest to the branch point
        return nan;
    }
    if z == zero {
        return if k == 0 {
            zero
        } else {
            Complex::new(f64::NEG_INFINITY, 0.0)
        };
    }
    if z.re.is_infinite() || z.im.is_infinite() {
        return Complex::new(f64::INFINITY, 0.0);
    }
    let e = std::f64::consts::E;
    let ez1 = z * Complex::new(e, 0.0) + Complex::new(1.0, 0.0);
    let kf = f64::from(k);
    let two_pi_i_k = Complex::new(0.0, 2.0 * PI * kf);
    // a starting value: the branch-point series, or the logarithmic asymptotics
    let mut w;
    let near_branch = ez1.norm() < 0.3;
    if near_branch && (k == 0 || (k == -1 && z.im <= 0.0) || (k == 1 && z.im > 0.0)) {
        let sign = if k == 0 && z.im >= 0.0 && !(z.im == 0.0 && z.re < -1.0 / e) || k == 1 {
            1.0
        } else {
            -1.0
        };
        let p = (Complex::new(2.0, 0.0) * ez1).sqrt() * Complex::new(sign, 0.0);
        let p2 = p * p;
        w = Complex::new(-1.0, 0.0) + p - p2 / Complex::new(3.0, 0.0)
            + p2 * p * Complex::new(11.0 / 72.0, 0.0);
    } else if k == 0 && z.norm() < 3.0 && (Complex::new(1.0, 0.0) + z).norm() > 0.3 {
        // Winitzki's approximation
        let l = (Complex::new(1.0, 0.0) + z).ln();
        w = l
            * (Complex::new(1.0, 0.0)
                - (Complex::new(1.0, 0.0) + l).ln() / (Complex::new(2.0, 0.0) + l));
    } else {
        let lg = z.ln() + two_pi_i_k;
        w = lg - lg.ln();
    }
    for _ in 0..100 {
        let ew = w.exp();
        let wew = w * ew;
        let f = wew - z;
        let wp1 = w + Complex::new(1.0, 0.0);
        if wp1.norm() < 1e-300 {
            break;
        }
        // Halley's step
        let dw = f / (ew * wp1 - (w + Complex::new(2.0, 0.0)) * f / (Complex::new(2.0, 0.0) * wp1));
        w -= dw;
        if dw.norm() <= 1e-16 * w.norm().max(1e-300) {
            break;
        }
    }
    if z.im == 0.0 && z.re >= -1.0 / e && (k == 0 || (k == -1 && z.re < 0.0)) {
        // the real branches: the iteration may leave a rounding residue in the imaginary part
        w.im = 0.0;
    }
    w
}
