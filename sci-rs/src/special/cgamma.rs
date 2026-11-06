//! `loggamma` for complex arguments (the branch of `log Gamma` that is analytic off the negative real axis).

use num_core::Complex;

type C = Complex<f64>;

fn mul(a: C, b: C) -> C {
    C {
        re: a.re * b.re - a.im * b.im,
        im: a.re * b.im + a.im * b.re,
    }
}

fn div(a: C, b: C) -> C {
    let d = b.re * b.re + b.im * b.im;
    C {
        re: (a.re * b.re + a.im * b.im) / d,
        im: (a.im * b.re - a.re * b.im) / d,
    }
}

fn ln(a: C) -> C {
    C {
        re: a.re.hypot(a.im).ln(),
        im: a.im.atan2(a.re),
    }
}

/// `scipy.special.loggamma(z)` for a complex `z` with `Re z > -15` or so: Stirling's series after shifting the argument to
/// `Re z >= 0, |z| >= 15` with the recurrence `log Gamma(z) = log Gamma(z + 1) - log z` (principal logarithms, which are the analytic ones
/// in the right half-plane).
#[must_use]
pub fn loggamma_complex(z: C) -> C {
    let mut shifted = z;
    let mut acc = C { re: 0.0, im: 0.0 };
    // Stirling's series (these terms) is accurate to a few 1e-17 for Re z >= 0 and |z| >= 15, so a large imaginary part needs no shift
    while shifted.re < 0.0 || shifted.re * shifted.re + shifted.im * shifted.im < 225.0 {
        let l = ln(shifted);
        acc.re += l.re;
        acc.im += l.im;
        shifted.re += 1.0;
    }
    let l = ln(shifted);
    let inv = div(C { re: 1.0, im: 0.0 }, shifted);
    let inv2 = mul(inv, inv);
    // 1/(12 z) - 1/(360 z^3) + 1/(1260 z^5) - 1/(1680 z^7) + 1/(1188 z^9) - 691/(360360 z^11) + 1/(156 z^13)
    let coeffs = [
        1.0 / 12.0,
        -1.0 / 360.0,
        1.0 / 1260.0,
        -1.0 / 1680.0,
        1.0 / 1188.0,
        -691.0 / 360_360.0,
        1.0 / 156.0,
    ];
    let mut series = C { re: 0.0, im: 0.0 };
    let mut power = inv;
    for c in coeffs {
        series.re += c * power.re;
        series.im += c * power.im;
        power = mul(power, inv2);
    }
    let half = C {
        re: shifted.re - 0.5,
        im: shifted.im,
    };
    let main = mul(half, l);
    C {
        re: main.re - shifted.re + 0.5 * (2.0 * std::f64::consts::PI).ln() + series.re - acc.re,
        im: main.im - shifted.im + series.im - acc.im,
    }
}
