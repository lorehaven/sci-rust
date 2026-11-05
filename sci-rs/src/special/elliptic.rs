//! Elliptic integrals and functions: the complete `ellipk`, `ellipkm1`, `ellipe`, the incomplete `ellipkinc`, `ellipeinc`, the Jacobi
//! functions `ellipj`, and Carlson's symmetric integrals `elliprc`, `elliprd`, `elliprf`, `elliprg`, `elliprj`.
//!
//! Carlson's integrals are computed by his duplication algorithm with the fifth-order series (Carlson 1995); the complete integrals
//! by the arithmetic-geometric mean.

use std::f64::consts::{FRAC_PI_2, PI};

/// `ellipkm1(p) = K(1 - p)`, the complete elliptic integral of the first kind of the complementary parameter `p`.
#[must_use]
pub fn ellipkm1(p: f64) -> f64 {
    if p.is_nan() {
        return p;
    }
    if p < 0.0 || p > 1.0 + f64::MAX.min(1e300) {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::INFINITY;
    }
    if p.is_infinite() {
        return 0.0;
    }
    FRAC_PI_2 / agm(1.0, p.sqrt())
}

/// `ellipk(m) = K(m)`: the complete elliptic integral of the first kind of the parameter `m` (`m < 1`).
#[must_use]
pub fn ellipk(m: f64) -> f64 {
    if m.is_nan() {
        return m;
    }
    if m > 1.0 {
        return f64::NAN;
    }
    if m == 1.0 {
        return f64::INFINITY;
    }
    if m == f64::NEG_INFINITY {
        return 0.0;
    }
    ellipkm1(1.0 - m)
}

/// The arithmetic-geometric mean of two positive numbers.
fn agm(mut a: f64, mut b: f64) -> f64 {
    for _ in 0..60 {
        if (a - b).abs() <= 1e-16 * a.abs() {
            break;
        }
        let (na, nb) = (0.5 * (a + b), (a * b).sqrt());
        a = na;
        b = nb;
    }
    0.5 * (a + b)
}

/// `ellipe(m) = E(m)`: the complete elliptic integral of the second kind of the parameter `m` (`m <= 1`).
#[must_use]
pub fn ellipe(m: f64) -> f64 {
    if m.is_nan() {
        return m;
    }
    if m > 1.0 {
        return f64::NAN;
    }
    if m == 1.0 {
        return 1.0;
    }
    if m == 0.0 {
        return FRAC_PI_2;
    }
    if m == f64::NEG_INFINITY {
        return f64::INFINITY;
    }
    // E = K (1 - sum 2^(n-1) c_n^2), c_0^2 = m, with the AGM of 1 and sqrt(1 - m)
    let (mut a, mut b) = (1.0, (1.0 - m).sqrt());
    let mut c2 = m;
    let mut sum = 0.5 * c2;
    let mut pow = 0.5;
    for _ in 0..60 {
        let c = 0.5 * (a - b);
        let (na, nb) = (0.5 * (a + b), (a * b).sqrt());
        a = na;
        b = nb;
        pow *= 2.0;
        c2 = c * c;
        sum += pow * c2;
        if c.abs() <= 1e-17 * a {
            break;
        }
    }
    let k = FRAC_PI_2 / a;
    k * (1.0 - sum)
}

// ---------------------------------------------------------------------------------------------------------------------
// Carlson's integrals

const TOL: f64 = 0.002;

/// `RF(x, y, z)`: `1/2 int_0^inf dt / sqrt((t + x)(t + y)(t + z))`.
#[must_use]
pub fn elliprf(x: f64, y: f64, z: f64) -> f64 {
    if x.is_nan() || y.is_nan() || z.is_nan() || x < 0.0 || y < 0.0 || z < 0.0 {
        return f64::NAN;
    }
    let zeros = [x, y, z].iter().filter(|&&v| v == 0.0).count();
    if zeros >= 2 {
        return f64::INFINITY;
    }
    if x.is_infinite() || y.is_infinite() || z.is_infinite() {
        return 0.0;
    }
    if zeros == 1 {
        // one zero argument: Gauss' AGM form, RF(0, y, z) = pi / (2 AGM(sqrt y, sqrt z))
        let (p, q) = if x == 0.0 {
            (y, z)
        } else if y == 0.0 {
            (x, z)
        } else {
            (x, y)
        };
        return PI / (2.0 * agm(p.sqrt(), q.sqrt()));
    }
    let (mut x, mut y, mut z) = (x, y, z);
    let mut a;
    let (mut dx, mut dy, mut dz);
    loop {
        a = (x + y + z) / 3.0;
        dx = (a - x) / a;
        dy = (a - y) / a;
        dz = (a - z) / a;
        if dx.abs().max(dy.abs()).max(dz.abs()) < TOL {
            break;
        }
        let (sx, sy, sz) = (x.sqrt(), y.sqrt(), z.sqrt());
        let lam = sx * sy + sx * sz + sy * sz;
        x = 0.25 * (x + lam);
        y = 0.25 * (y + lam);
        z = 0.25 * (z + lam);
    }
    let e2 = dx * dy - dz * dz;
    let e3 = dx * dy * dz;
    (1.0 - e2 / 10.0 + e3 / 14.0 + e2 * e2 / 24.0 - 3.0 * e2 * e3 / 44.0) / a.sqrt()
}

/// `RD(x, y, z)`: `3/2 int_0^inf dt / (sqrt((t + x)(t + y)) (t + z)^(3/2))`.
#[must_use]
pub fn elliprd(x: f64, y: f64, z: f64) -> f64 {
    if x.is_nan()
        || y.is_nan()
        || z.is_nan()
        || x < 0.0
        || y < 0.0
        || z <= 0.0
        || (x == 0.0 && y == 0.0)
    {
        return if z == 0.0 || (x == 0.0 && y == 0.0 && z >= 0.0) {
            f64::INFINITY
        } else {
            f64::NAN
        };
    }
    if x.is_infinite() || y.is_infinite() || z.is_infinite() {
        return 0.0;
    }
    let (mut x, mut y, mut z) = (x, y, z);
    let mut sum = 0.0;
    let mut fac = 1.0;
    let (mut a, mut dx, mut dy, mut dz);
    loop {
        a = (x + y + 3.0 * z) / 5.0;
        dx = (a - x) / a;
        dy = (a - y) / a;
        dz = (a - z) / a;
        if dx.abs().max(dy.abs()).max(dz.abs()) < TOL {
            break;
        }
        let (sx, sy, sz) = (x.sqrt(), y.sqrt(), z.sqrt());
        let lam = sx * sy + sx * sz + sy * sz;
        sum += fac / (sz * (z + lam));
        fac *= 0.25;
        x = 0.25 * (x + lam);
        y = 0.25 * (y + lam);
        z = 0.25 * (z + lam);
    }
    let ea = dx * dy;
    let eb = dz * dz;
    let ec = ea - eb;
    let ed = ea - 6.0 * eb;
    let ee = ed + ec + ec;
    let series = 1.0
        + ed * (-3.0 / 14.0 + 9.0 / 88.0 * ed - 9.0 / 52.0 * dz * ee)
        + dz * (ee / 6.0 + dz * (-9.0 / 22.0 * ec + dz * 3.0 / 26.0 * ea));
    3.0 * sum + fac * series / (a * a.sqrt())
}

/// `RC(x, y)`: `1/2 int_0^inf dt / ((t + y) sqrt(t + x))`; the elementary Carlson integral.
#[must_use]
pub fn elliprc(x: f64, y: f64) -> f64 {
    if x.is_nan() || y.is_nan() || x < 0.0 || y == 0.0 {
        return f64::NAN;
    }
    if x.is_infinite() || y.is_infinite() {
        return 0.0;
    }
    if y < 0.0 {
        // the Cauchy principal value
        let (xn, yn) = (x - y, -y);
        return (x / xn).sqrt() * elliprc(xn, yn);
    }
    if x == 0.0 {
        return FRAC_PI_2 / y.sqrt();
    }
    let (mut x, mut y) = (x, y);
    let (mut mu, mut s);
    loop {
        mu = (x + y + y) / 3.0;
        s = (y - mu) / mu;
        if s.abs() < 0.0012 {
            break;
        }
        let lam = 2.0 * x.sqrt() * y.sqrt() + y;
        x = 0.25 * (x + lam);
        y = 0.25 * (y + lam);
    }
    (1.0 + s
        * s
        * (0.3
            + s * (1.0 / 7.0
                + s * (0.375 + s * (9.0 / 22.0 + s * (159.0 / 208.0 + s * 9.0 / 8.0))))))
        / mu.sqrt()
}

/// `RJ(x, y, z, p)`: `3/2 int_0^inf dt / (sqrt((t + x)(t + y)(t + z)) (t + p))`.
#[must_use]
pub fn elliprj(x: f64, y: f64, z: f64, p: f64) -> f64 {
    if x.is_nan()
        || y.is_nan()
        || z.is_nan()
        || p.is_nan()
        || x < 0.0
        || y < 0.0
        || z < 0.0
        || p == 0.0
    {
        return f64::NAN;
    }
    if [x, y, z].iter().filter(|&&v| v == 0.0).count() >= 2 {
        return f64::INFINITY;
    }
    // a negative p: the Cauchy principal value, from RJ at a positive p (Numerical Recipes)
    let (mut xt, mut yt, mut zt, mut pt) = (x, y, z, p);
    let mut negative = None;
    if p < 0.0 {
        let lo = x.min(y).min(z);
        let hi = x.max(y).max(z);
        let mid = x + y + z - lo - hi;
        let a = 1.0 / (mid - p);
        let b = a * (hi - mid) * (mid - lo);
        let pp = mid + b;
        let rho = lo * hi / mid;
        let tau = p * pp / mid;
        negative = Some((a, b, elliprc(rho, tau), lo, mid, hi));
        xt = lo;
        yt = mid;
        zt = hi;
        pt = pp;
    }
    let mut sum = 0.0;
    let mut fac = 1.0;
    let (mut a, mut dx, mut dy, mut dz, mut dp);
    loop {
        a = (xt + yt + zt + pt + pt) / 5.0;
        dx = (a - xt) / a;
        dy = (a - yt) / a;
        dz = (a - zt) / a;
        dp = (a - pt) / a;
        if dx.abs().max(dy.abs()).max(dz.abs()).max(dp.abs()) < TOL {
            break;
        }
        let (sx, sy, sz) = (xt.sqrt(), yt.sqrt(), zt.sqrt());
        let lam = sx * sy + sx * sz + sy * sz;
        let alpha = (pt * (sx + sy + sz) + sx * sy * sz).powi(2);
        let beta = pt * (pt + lam) * (pt + lam);
        sum += fac * elliprc(alpha, beta);
        fac *= 0.25;
        xt = 0.25 * (xt + lam);
        yt = 0.25 * (yt + lam);
        zt = 0.25 * (zt + lam);
        pt = 0.25 * (pt + lam);
    }
    let (c1, c2, c3, c4) = (3.0 / 14.0, 1.0 / 3.0, 3.0 / 22.0, 3.0 / 26.0);
    let (c5, c6, c7, c8) = (0.75 * c3, 1.5 * c4, 0.5 * c2, c3 + c3);
    let ea = dx * (dy + dz) + dy * dz;
    let eb = dx * dy * dz;
    let ec = dp * dp;
    let ed = ea - 3.0 * ec;
    let ee = eb + 2.0 * dp * (ea - ec);
    let series = 1.0
        + ed * (-c1 + c5 * ed - c6 * ee)
        + eb * (c7 + dp * (-c8 + dp * c4))
        + dp * ea * (c2 - dp * c3)
        - c2 * dp * ec;
    let value = 3.0 * sum + fac * series / (a * a.sqrt());
    match negative {
        None => value,
        Some((a, b, rcx, lo, mid, hi)) => a * (b * value + 3.0 * (rcx - elliprf(lo, mid, hi))),
    }
}

/// `RG(x, y, z)`: Carlson's completely symmetric integral of the second kind.
#[must_use]
pub fn elliprg(x: f64, y: f64, z: f64) -> f64 {
    if x.is_nan() || y.is_nan() || z.is_nan() || x < 0.0 || y < 0.0 || z < 0.0 {
        return f64::NAN;
    }
    // put the largest argument last so that z is not zero when any argument is positive
    let mut v = [x, y, z];
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let (x, y, z) = (v[0], v[1], v[2]);
    if z == 0.0 {
        return 0.0;
    }
    if x == 0.0 && y == 0.0 {
        return 0.5 * z.sqrt();
    }
    let term_f = if x == 0.0 && y == 0.0 {
        0.0
    } else {
        z * elliprf(x, y, z)
    };
    let term_d = if x == z && y == z {
        0.0
    } else {
        (x - z) * (y - z) * elliprd(x, y, z) / 3.0
    };
    0.5 * (term_f - term_d + (x * y / z).sqrt())
}

// ---------------------------------------------------------------------------------------------------------------------
// incomplete integrals

/// `ellipkinc(phi, m) = F(phi | m)`: the incomplete elliptic integral of the first kind.
#[must_use]
pub fn ellipkinc(phi: f64, m: f64) -> f64 {
    if phi.is_nan() || m.is_nan() {
        return f64::NAN;
    }
    if phi.is_infinite() {
        return phi;
    }
    if m == 0.0 {
        return phi;
    }
    // phi = n pi + r with |r| <= pi / 2
    let n = (phi / PI).round();
    let r = phi - n * PI;
    let (s, c) = r.sin_cos();
    let base = if m > 1.0 && (m * s * s) > 1.0 {
        // beyond the first singularity: only defined for |sin phi| <= 1 / sqrt(m)
        f64::NAN
    } else {
        s * elliprf(c * c, 1.0 - m * s * s, 1.0)
    };
    if n == 0.0 {
        return base;
    }
    if m == 1.0 {
        return f64::INFINITY * n.signum();
    }
    base + 2.0 * n * ellipk(m)
}

/// `ellipeinc(phi, m) = E(phi | m)`: the incomplete elliptic integral of the second kind.
#[must_use]
pub fn ellipeinc(phi: f64, m: f64) -> f64 {
    if phi.is_nan() || m.is_nan() {
        return f64::NAN;
    }
    if phi.is_infinite() {
        return phi;
    }
    if m == 0.0 {
        return phi;
    }
    let n = (phi / PI).round();
    let r = phi - n * PI;
    let (s, c) = r.sin_cos();
    let d = 1.0 - m * s * s;
    let base = if d < 0.0 {
        f64::NAN
    } else if m == 1.0 {
        s
    } else {
        s * elliprf(c * c, d, 1.0) - m / 3.0 * s * s * s * elliprd(c * c, d, 1.0)
    };
    if n == 0.0 {
        return base;
    }
    base + 2.0 * n * ellipe(m)
}

/// `ellipj(u, m)`: the Jacobi elliptic functions `(sn, cn, dn)` and the amplitude `ph` for `0 <= m <= 1` (cephes' `ellpj`).
#[must_use]
pub fn ellipj(u: f64, m: f64) -> (f64, f64, f64, f64) {
    const MACHEP: f64 = 1.11e-16;
    let nan = (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    if u.is_nan() || m.is_nan() || !(0.0..=1.0).contains(&m) || u.is_infinite() {
        return nan;
    }
    if m < 1e-12 {
        let t = u.sin();
        let b = u.cos();
        let ai = 0.25 * m * (u - t * b);
        return (t - ai * b, b + ai * t, 1.0 - 0.5 * m * t * t, u - ai);
    }
    if m >= 1.0 - 1e-12 {
        let ai = 0.25 * (1.0 - m);
        let b = u.cosh();
        let t = u.tanh();
        let phi = 1.0 / b;
        let twon = b * u.sinh();
        let sn = t + ai * (twon - u) / (b * b);
        let ph = 2.0 * u.exp().atan() - FRAC_PI_2 + ai * (twon - u) / b;
        let ai = ai * t * phi;
        return (sn, phi - ai * (twon - u), phi + ai * (twon + u), ph);
    }
    // the arithmetic-geometric mean scale
    let mut a = [0.0; 20];
    let mut c = [0.0; 20];
    a[0] = 1.0;
    let mut b = (1.0 - m).sqrt();
    c[0] = m.sqrt();
    let mut twon = 1.0;
    let mut i = 0;
    while (c[i] / a[i]).abs() > MACHEP {
        if i > 17 {
            break;
        }
        let ai = a[i];
        i += 1;
        c[i] = (ai - b) / 2.0;
        let t = (ai * b).sqrt();
        a[i] = (ai + b) / 2.0;
        b = t;
        twon *= 2.0;
    }
    // the backward recurrence
    let mut phi = twon * a[i] * u;
    let mut prev = phi;
    while i > 0 {
        let t = c[i] * phi.sin() / a[i];
        prev = phi;
        phi = (t.asin() + phi) / 2.0;
        i -= 1;
    }
    let sn = phi.sin();
    let cn = phi.cos();
    let dn = cn / (phi - prev).cos();
    (sn, cn, dn, phi)
}
