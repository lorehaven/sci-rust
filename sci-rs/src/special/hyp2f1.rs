//! The Gauss hypergeometric function `2F1(a, b; c; x)` for real arguments, as in Cephes (the version in SciPy's `xsf`): the power
//! series where it converges well, the transformations of Abramowitz and Stegun 15.3 elsewhere, and a series with a psi-function
//! expansion when `c - a - b` is an integer. Each `goto` of the C code is an early return here.

use super::cephes::{MACHEP, gamma, lgam_sgn, psi, rgamma};

const EPS: f64 = 1.0e-13;
const ETHRESH: f64 = 1.0e-12;
const MAXITER: u64 = 10_000;

/// The power series, with the loss of precision it suffered, reduced by recurrence when `|a|` is much larger than `|c|`.
fn hys2f1(mut a: f64, mut b: f64, c: f64, x: f64) -> (f64, f64) {
    let mut intflag = false;
    if b.abs() > a.abs() {
        std::mem::swap(&mut a, &mut b);
    }
    let ib = b.round();
    if (b - ib).abs() < EPS && ib <= 0.0 && b.abs() < a.abs() {
        std::mem::swap(&mut a, &mut b);
        intflag = true;
    }
    if (a.abs() > c.abs() + 1.0 || intflag) && (c - a).abs() > 2.0 && a.abs() > 2.0 {
        // |a| >> |c| implies large cancellation error, reduced by the recurrence
        return hyp2f1ra(a, b, c, x);
    }
    let (f, g, h) = (a, b, c);
    let mut i: u64 = 0;
    let mut umax = 0.0;
    let mut s = 1.0;
    let mut u = 1.0;
    let mut k = 0.0;
    loop {
        if h.abs() < EPS {
            return (f64::INFINITY, 1.0);
        }
        let m = k + 1.0;
        u *= (f + k) * (g + k) * x / ((h + k) * m);
        s += u;
        k = u.abs();
        if k > umax {
            umax = k;
        }
        k = m;
        i += 1;
        if i > MAXITER {
            return (s, 1.0);
        }
        if !(s == 0.0 || (u / s).abs() > MACHEP) {
            break;
        }
    }
    (s, (MACHEP * umax) / s.abs() + (MACHEP * i as f64))
}

/// `2F1` by the transformations of A&S 15.3, with its loss of precision.
fn hyt2f1(a: f64, b: f64, c: f64, x: f64) -> (f64, f64) {
    let ia = a.round();
    let ib = b.round();
    let neg_int_a = a <= 0.0 && (a - ia).abs() < EPS;
    let neg_int_b = b <= 0.0 && (b - ib).abs() < EPS;
    let s = 1.0 - x;
    if x < -0.5 && !(neg_int_a || neg_int_b) {
        return if b > a {
            let (h, err) = hys2f1(a, c - b, c, -x / s);
            (s.powf(-a) * h, err)
        } else {
            let (h, err) = hys2f1(c - a, b, c, -x / s);
            (s.powf(-b) * h, err)
        };
    }
    let d = c - a - b;
    let id = d.round();
    if x > 0.9 && !(neg_int_a || neg_int_b) {
        if (d - id).abs() > MACHEP {
            let (mut y, mut err) = hys2f1(a, b, c, x);
            if err < ETHRESH {
                return (y, err);
            }
            let (mut q, e1) = hys2f1(a, b, 1.0 - d, s);
            err = e1;
            let mut sign = 1;
            let (mut w, sg) = lgam_sgn(d);
            sign *= sg;
            let (l, sg) = lgam_sgn(c - a);
            w -= l;
            sign *= sg;
            let (l, sg) = lgam_sgn(c - b);
            w -= l;
            sign *= sg;
            q *= f64::from(sign) * w.exp();
            let (h, err1) = hys2f1(c - a, c - b, d + 1.0, s);
            let mut r = s.powf(d) * h;
            sign = 1;
            let (mut w, sg) = lgam_sgn(-d);
            sign *= sg;
            let (l, sg) = lgam_sgn(a);
            w -= l;
            sign *= sg;
            let (l, sg) = lgam_sgn(b);
            w -= l;
            sign *= sg;
            r *= f64::from(sign) * w.exp();
            y = q + r;
            q = q.abs(); // an estimate of the cancellation error
            r = r.abs();
            if q > r {
                r = q;
            }
            err += err1 + (MACHEP * r) / y;
            y *= gamma(c);
            return (y, err);
        }
        // c - a - b is an integer: the psi-function expansion, A&S 15.3.10 to 15.3.12 (it fails for negative integer a or b)
        let (e, d1, d2, aid) = if id >= 0.0 {
            (d, d, 0.0, id as i32)
        } else {
            (-d, 0.0, d, (-id) as i32)
        };
        let ax = s.ln();
        let mut y = psi(1.0) + psi(1.0 + e) - psi(a + d1) - psi(b + d1) - ax;
        y *= rgamma(e + 1.0);
        let mut p = (a + d1) * (b + d1) * s * rgamma(e + 2.0);
        let mut t = 1.0;
        loop {
            let r = psi(1.0 + t) + psi(1.0 + t + e) - psi(a + t + d1) - psi(b + t + d1) - ax;
            let q = p * r;
            y += q;
            p *= s * (a + t + d1) / (t + 1.0);
            p *= (b + t + d1) / (t + 1.0 + e);
            t += 1.0;
            if t > MAXITER as f64 {
                return (f64::NAN, 1.0);
            }
            if !(y == 0.0 || (q / y).abs() > EPS) {
                break;
            }
        }
        if id == 0.0 {
            y *= gamma(c) / (gamma(a) * gamma(b));
            return (y, 0.0);
        }
        let mut y1 = 1.0;
        if aid != 1 {
            let mut t = 0.0;
            let mut p = 1.0;
            for _ in 1..aid {
                let r = 1.0 - e + t;
                p *= s * (a + t + d2) * (b + t + d2) / r;
                t += 1.0;
                p /= t;
                y1 += p;
            }
        }
        let p = gamma(c);
        y1 *= gamma(e) * p * (rgamma(a + d1) * rgamma(b + d1));
        y *= p * (rgamma(a + d2) * rgamma(b + d2));
        if (aid & 1) != 0 {
            y = -y;
        }
        let q = s.powf(id);
        if id > 0.0 {
            y *= q;
        } else {
            y1 *= q;
        }
        y += y1;
        return (y, 0.0);
    }
    hys2f1(a, b, c, x)
}

/// A&S 15.4.2: `c = b` a negative integer.
fn neg_c_equal_bc(a: f64, b: f64, x: f64) -> f64 {
    if b.abs() >= 1e5 || b.is_nan() {
        return f64::NAN;
    }
    let mut collector = 1.0;
    let mut sum = 1.0;
    let mut collector_max = 1.0_f64;
    let mut k = 1.0;
    while k <= -b {
        collector *= (a + k - 1.0) * x / k;
        collector_max = collector.abs().max(collector_max);
        sum += collector;
        k += 1.0;
    }
    if 1e-16 * (1.0 + collector_max / sum.abs()) > 1e-7 {
        return f64::NAN;
    }
    sum
}

/// `2F1` by a two-term recurrence in `a` (A&S 15.2.10), which avoids some of the loss of precision of the alternating series.
fn hyp2f1ra(a: f64, b: f64, c: f64, x: f64) -> (f64, f64) {
    let da = if (c < 0.0 && a <= c) || (c >= 0.0 && a >= c) {
        (a - c).round()
    } else {
        a.round()
    };
    let mut t = a - da;
    let mut loss = 0.0;
    if da.abs() > MAXITER as f64 {
        return (f64::NAN, 1.0);
    }
    let (mut f2, mut f1, mut f0);
    if da < 0.0 {
        let (v, err) = hys2f1(t, b, c, x);
        f1 = v;
        loss += err;
        let (v, err) = hys2f1(t - 1.0, b, c, x);
        f0 = v;
        loss += err;
        t -= 1.0;
        let mut n = 1.0;
        while n < -da {
            f2 = f1;
            f1 = f0;
            f0 = -(2.0 * t - c - t * x + b * x) / (c - t) * f1 - t * (x - 1.0) / (c - t) * f2;
            t -= 1.0;
            n += 1.0;
        }
    } else {
        let (v, err) = hys2f1(t, b, c, x);
        f1 = v;
        loss += err;
        let (v, err) = hys2f1(t + 1.0, b, c, x);
        f0 = v;
        loss += err;
        t += 1.0;
        let mut n = 1.0;
        while n < da {
            f2 = f1;
            f1 = f0;
            f0 = -((2.0 * t - c - t * x + b * x) * f1 + (c - t) * f2) / (t * (x - 1.0));
            t += 1.0;
            n += 1.0;
        }
    }
    (f0, loss)
}

/// `hyp2f1(a, b, c, x)`.
pub(super) fn hyp2f1(a: f64, b: f64, c: f64, x: f64) -> f64 {
    let ax = x.abs();
    let s = 1.0 - x;
    let mut ia = a.round();
    let mut ib = b.round();
    if x == 0.0 {
        return 1.0;
    }
    let d = c - a - b;
    let mut id = d.round();
    if (a == 0.0 || b == 0.0) && c != 0.0 {
        return 1.0;
    }
    if a == -1.0 && c != 0.0 {
        let result = 1.0 - (b / c) * x;
        return if result.abs() < 1e-15 { 0.0 } else { result };
    }
    let neg_int_a = a <= 0.0 && (a - ia).abs() < EPS;
    let neg_int_b = b <= 0.0 && (b - ib).abs() < EPS;
    if d <= -1.0 && !((d - id).abs() > EPS && s < 0.0) && !(neg_int_a || neg_int_b) {
        return s.powf(d) * hyp2f1(c - a, c - b, c, x);
    }
    // hypdiv: the series diverges
    let diverges = f64::INFINITY;
    if d <= 0.0 && x == 1.0 && !(neg_int_a || neg_int_b) {
        return diverges;
    }
    if ax < 1.0 || x == -1.0 {
        if (b - c).abs() < EPS {
            return if neg_int_b {
                neg_c_equal_bc(a, b, x)
            } else {
                s.powf(-a)
            };
        }
        if (a - c).abs() < EPS {
            return s.powf(-b);
        }
    }
    // hypok: the transformations of hyt2f1
    let ok = || hyt2f1(a, b, c, x).0;
    if c <= 0.0 {
        let ic = c.round();
        if (c - ic).abs() < EPS {
            if neg_int_a && ia > ic {
                return ok();
            }
            if neg_int_b && ib > ic {
                return ok();
            }
            return diverges;
        }
    }
    if neg_int_a || neg_int_b {
        return ok();
    }
    // hypf: the transformation for c - a or c - b a negative integer, A&S 15.3.3
    let hypf = || s.powf(d) * hys2f1(c - a, c - b, c, x).0;
    let t1 = (b - a).abs();
    if x < -2.0 && (t1 - t1.round()).abs() > EPS {
        // this transform has a pole for b - a an integer, and large cancellation for |1/x| near 1
        let mut p = hyp2f1(a, 1.0 - c + a, 1.0 - b + a, 1.0 / x);
        let mut q = hyp2f1(b, 1.0 - c + b, 1.0 - a + b, 1.0 / x);
        p *= (-x).powf(-a);
        q *= (-x).powf(-b);
        let t1 = gamma(c);
        let s2 = t1 * gamma(b - a) * (rgamma(b) * rgamma(c - a));
        let y = t1 * gamma(a - b) * (rgamma(a) * rgamma(c - b));
        return s2 * p + y * q;
    } else if x < -1.0 {
        return if a.abs() < b.abs() {
            s.powf(-a) * hyp2f1(a, c - b, c, x / (x - 1.0))
        } else {
            s.powf(-b) * hyp2f1(b, c - a, c, x / (x - 1.0))
        };
    }
    if ax > 1.0 {
        return diverges;
    }
    let p = c - a;
    ia = p.round();
    let mut neg_int_ca_or_cb = false;
    if ia <= 0.0 && (p - ia).abs() < EPS {
        neg_int_ca_or_cb = true;
    }
    let r = c - b;
    ib = r.round();
    if ib <= 0.0 && (r - ib).abs() < EPS {
        neg_int_ca_or_cb = true;
    }
    id = d.round();
    if (ax - 1.0).abs() < EPS {
        if x > 0.0 {
            if neg_int_ca_or_cb {
                return if d >= 0.0 { hypf() } else { diverges };
            }
            if d <= 0.0 {
                return diverges;
            }
            return gamma(c) * gamma(d) * (rgamma(p) * rgamma(r));
        }
        if d <= -1.0 {
            return diverges;
        }
    }
    // make d > 0 by recurrence on c (A&S 15.2.27)
    if d < 0.0 {
        let (mut y, err) = hyt2f1(a, b, c, x);
        if err < ETHRESH {
            return y;
        }
        let aid = (2.0 - id) as i32;
        let mut e = c + f64::from(aid);
        let mut d2 = hyp2f1(a, b, e, x);
        let mut d1 = hyp2f1(a, b, e + 1.0, x);
        let q = a + b + 1.0;
        for _ in 0..aid {
            let r = e - 1.0;
            y = (e * (r - (2.0 * e - q) * x) * d2 + (e - a) * (e - b) * x * d1) / (e * r * s);
            e = r;
            d1 = d2;
            d2 = y;
        }
        return y;
    }
    if neg_int_ca_or_cb {
        return hypf();
    }
    ok()
}
