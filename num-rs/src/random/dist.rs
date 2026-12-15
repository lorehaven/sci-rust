//! The distributions of `distributions.c`, one draw at a time.

use super::bitgen::BitGenerator;
use super::ziggurat::{
    FE_DOUBLE, FE_FLOAT, FI_DOUBLE, FI_FLOAT, KE_DOUBLE, KE_FLOAT, KI_DOUBLE, KI_FLOAT, WE_DOUBLE,
    WE_FLOAT, WI_DOUBLE, WI_FLOAT, ZIGGURAT_EXP_R, ZIGGURAT_EXP_R_F, ZIGGURAT_NOR_INV_R,
    ZIGGURAT_NOR_INV_R_F, ZIGGURAT_NOR_R, ZIGGURAT_NOR_R_F,
};

/// `log1pf` and `expf` through `f64`, rounded once: the results do not depend on which C library the build links.
fn ln_1p_f(x: f32) -> f32 {
    f64::from(x).ln_1p() as f32
}

fn exp_f(x: f32) -> f32 {
    f64::from(x).exp() as f32
}

pub(super) fn standard_exponential<B: BitGenerator>(b: &mut B) -> f64 {
    let mut ri = b.next_u64();
    ri >>= 3;
    let idx = (ri & 0xFF) as usize;
    ri >>= 8;
    let x = ri as f64 * WE_DOUBLE[idx];
    if ri < KE_DOUBLE[idx] {
        return x;
    }
    if idx == 0 {
        return ZIGGURAT_EXP_R - (-b.next_double()).ln_1p();
    }
    if (FE_DOUBLE[idx - 1] - FE_DOUBLE[idx]) * b.next_double() + FE_DOUBLE[idx] < (-x).exp() {
        return x;
    }
    standard_exponential(b)
}

pub(super) fn standard_exponential_f<B: BitGenerator>(b: &mut B) -> f32 {
    let mut ri = b.next_u32();
    ri >>= 1;
    let idx = (ri & 0xFF) as usize;
    ri >>= 8;
    let x = ri as f32 * WE_FLOAT[idx];
    if ri < KE_FLOAT[idx] {
        return x;
    }
    if idx == 0 {
        return ZIGGURAT_EXP_R_F - ln_1p_f(-b.next_float());
    }
    if (FE_FLOAT[idx - 1] - FE_FLOAT[idx]) * b.next_float() + FE_FLOAT[idx] < exp_f(-x) {
        return x;
    }
    standard_exponential_f(b)
}

pub(super) fn standard_normal<B: BitGenerator>(b: &mut B) -> f64 {
    loop {
        let mut r = b.next_u64();
        let idx = (r & 0xff) as usize;
        r >>= 8;
        let rabs = (r >> 1) & 0x000f_ffff_ffff_ffff;
        let sign = if r & 1 == 1 { -1.0 } else { 1.0 };
        let x = rabs as f64 * WI_DOUBLE[idx] * sign;
        if rabs < KI_DOUBLE[idx] {
            return x;
        }
        if idx == 0 {
            loop {
                let xx = -ZIGGURAT_NOR_INV_R * (-b.next_double()).ln_1p();
                let yy = -(-b.next_double()).ln_1p();
                if yy + yy > xx * xx {
                    return if (rabs >> 8) & 1 == 1 {
                        -(ZIGGURAT_NOR_R + xx)
                    } else {
                        ZIGGURAT_NOR_R + xx
                    };
                }
            }
        } else if (FI_DOUBLE[idx - 1] - FI_DOUBLE[idx]) * b.next_double() + FI_DOUBLE[idx]
            < (-0.5 * x * x).exp()
        {
            return x;
        }
    }
}

pub(super) fn standard_normal_f<B: BitGenerator>(b: &mut B) -> f32 {
    loop {
        let r = b.next_u32();
        let idx = (r & 0xff) as usize;
        let rabs = (r >> 9) & 0x007f_ffff;
        let sign = if (r >> 8) & 1 == 1 { -1.0_f32 } else { 1.0 };
        let x = rabs as f32 * WI_FLOAT[idx] * sign;
        if rabs < KI_FLOAT[idx] {
            return x;
        }
        if idx == 0 {
            loop {
                let xx = -ZIGGURAT_NOR_INV_R_F * ln_1p_f(-b.next_float());
                let yy = -ln_1p_f(-b.next_float());
                if yy + yy > xx * xx {
                    return if (rabs >> 8) & 1 == 1 {
                        -(ZIGGURAT_NOR_R_F + xx)
                    } else {
                        ZIGGURAT_NOR_R_F + xx
                    };
                }
            }
        } else if f64::from((FI_FLOAT[idx - 1] - FI_FLOAT[idx]) * b.next_float() + FI_FLOAT[idx])
            < (-0.5 * f64::from(x) * f64::from(x)).exp()
        {
            return x;
        }
    }
}

pub(super) fn standard_gamma<B: BitGenerator>(b: &mut B, shape: f64) -> f64 {
    if shape == 1.0 {
        return standard_exponential(b);
    }
    if shape == 0.0 {
        return 0.0;
    }
    if shape < 1.0 {
        loop {
            let u = b.next_double();
            let v = standard_exponential(b);
            if u <= 1.0 - shape {
                let x = u.powf(1.0 / shape);
                if x <= v {
                    return x;
                }
            } else {
                let y = -((1.0 - u) / shape).ln();
                let x = (1.0 - shape + shape * y).powf(1.0 / shape);
                if x <= v + y {
                    return x;
                }
            }
        }
    }
    let bb = shape - 1.0 / 3.0;
    let c = 1.0 / (9.0 * bb).sqrt();
    loop {
        let (mut x, mut v);
        loop {
            x = standard_normal(b);
            v = 1.0 + c * x;
            if v > 0.0 {
                break;
            }
        }
        v = v * v * v;
        let u = b.next_double();
        if u < 1.0 - 0.0331 * (x * x) * (x * x) {
            return bb * v;
        }
        if u.ln() < 0.5 * x * x + bb * (1.0 - v + v.ln()) {
            return bb * v;
        }
    }
}

pub(super) fn standard_gamma_f<B: BitGenerator>(b: &mut B, shape: f32) -> f32 {
    if shape == 1.0 {
        return standard_exponential_f(b);
    }
    if shape == 0.0 {
        return 0.0;
    }
    if shape < 1.0 {
        loop {
            let u = b.next_float();
            let v = standard_exponential_f(b);
            if u <= 1.0 - shape {
                let x = u.powf(1.0 / shape);
                if x <= v {
                    return x;
                }
            } else {
                let y = -((1.0 - u) / shape).ln();
                let x = (1.0 - shape + shape * y).powf(1.0 / shape);
                if x <= v + y {
                    return x;
                }
            }
        }
    }
    let bb = shape - 1.0 / 3.0;
    let c = 1.0 / (9.0 * bb).sqrt();
    loop {
        let (mut x, mut v);
        loop {
            x = standard_normal_f(b);
            v = 1.0 + c * x;
            if v > 0.0 {
                break;
            }
        }
        v = v * v * v;
        let u = b.next_float();
        if u < 1.0 - 0.0331 * (x * x) * (x * x) {
            return bb * v;
        }
        if u.ln() < 0.5 * x * x + bb * (1.0 - v + v.ln()) {
            return bb * v;
        }
    }
}

#[allow(clippy::excessive_precision)]
pub(super) fn loggam(x: f64) -> f64 {
    const A: [f64; 10] = [
        8.333_333_333_333_333e-02,
        -2.777_777_777_777_778e-03,
        7.936_507_936_507_937e-04,
        -5.952_380_952_380_952e-04,
        8.417_508_417_508_418e-04,
        -1.917_526_917_526_918e-03,
        6.410_256_410_256_410e-03,
        -2.955_065_359_477_124e-02,
        1.796_443_723_688_307e-01,
        -1.392_432_216_905_90,
    ];
    if x == 1.0 || x == 2.0 {
        return 0.0;
    }
    let n = if x < 7.0 { (7.0 - x) as i64 } else { 0 };
    let mut x0 = x + n as f64;
    let x2 = (1.0 / x0) * (1.0 / x0);
    let lg2pi = 1.837_877_066_409_345_3;
    let mut gl0 = A[9];
    for k in (0..=8).rev() {
        gl0 *= x2;
        gl0 += A[k];
    }
    let mut gl = gl0 / x0 + 0.5 * lg2pi + (x0 - 0.5) * x0.ln() - x0;
    if x < 7.0 {
        for _ in 1..=n {
            gl -= (x0 - 1.0).ln();
            x0 -= 1.0;
        }
    }
    gl
}

pub(super) fn beta<B: BitGenerator>(b: &mut B, a: f64, bb: f64) -> f64 {
    if a <= 1.0 && bb <= 1.0 {
        if a < 3e-103 && bb < 3e-103 {
            let u = b.next_double();
            return f64::from(u8::from((a + bb) * u < a));
        }
        loop {
            let u = b.next_double();
            let v = b.next_double();
            let x = u.powf(1.0 / a);
            let y = v.powf(1.0 / bb);
            let xpy = x + y;
            if xpy <= 1.0 && u + v > 0.0 {
                if x > 0.0 && y > 0.0 {
                    return x / xpy;
                }
                let log_x = u.ln() / a;
                let log_y = v.ln() / bb;
                let delta = log_x - log_y;
                return if delta > 0.0 {
                    (-(-delta).exp().ln_1p()).exp()
                } else {
                    (delta - delta.exp().ln_1p()).exp()
                };
            }
        }
    }
    let ga = standard_gamma(b, a);
    let gb = standard_gamma(b, bb);
    ga / (ga + gb)
}

pub(super) fn chisquare<B: BitGenerator>(b: &mut B, df: f64) -> f64 {
    2.0 * standard_gamma(b, df / 2.0)
}

pub(super) fn standard_t<B: BitGenerator>(b: &mut B, df: f64) -> f64 {
    let num = standard_normal(b);
    let denom = standard_gamma(b, df / 2.0);
    (df / 2.0).sqrt() * num / denom.sqrt()
}

pub(super) fn poisson<B: BitGenerator>(b: &mut B, lam: f64) -> i64 {
    if lam >= 10.0 {
        poisson_ptrs(b, lam)
    } else if lam == 0.0 {
        0
    } else {
        poisson_mult(b, lam)
    }
}

fn poisson_mult<B: BitGenerator>(b: &mut B, lam: f64) -> i64 {
    let enlam = (-lam).exp();
    let (mut x, mut prod) = (0_i64, 1.0);
    loop {
        let u = b.next_double();
        prod *= u;
        if prod > enlam {
            x += 1;
        } else {
            return x;
        }
    }
}

fn poisson_ptrs<B: BitGenerator>(b: &mut B, lam: f64) -> i64 {
    let slam = lam.sqrt();
    let loglam = lam.ln();
    let bb = 0.931 + 2.53 * slam;
    let a = -0.059 + 0.02483 * bb;
    let invalpha = 1.1239 + 1.1328 / (bb - 3.4);
    let vr = 0.9277 - 3.6224 / (bb - 2.0);
    loop {
        let u = b.next_double() - 0.5;
        let v = b.next_double();
        let us = 0.5 - u.abs();
        let k = ((2.0 * a / us + bb) * u + lam + 0.43).floor() as i64;
        if us >= 0.07 && v <= vr {
            return k;
        }
        if k < 0 || (us < 0.013 && v > us) {
            continue;
        }
        if v.ln() + invalpha.ln() - (a / (us * us) + bb).ln()
            <= -lam + k as f64 * loglam - loggam(k as f64 + 1.0)
        {
            return k;
        }
    }
}

pub(super) fn legacy_gauss<B: BitGenerator>(b: &mut B, cache: &mut Option<f64>) -> f64 {
    if let Some(g) = cache.take() {
        return g;
    }
    loop {
        let x1 = 2.0 * b.next_double() - 1.0;
        let x2 = 2.0 * b.next_double() - 1.0;
        let r2 = x1 * x1 + x2 * x2;
        if r2 < 1.0 && r2 != 0.0 {
            let f = (-2.0 * r2.ln() / r2).sqrt();
            *cache = Some(f * x1);
            return f * x2;
        }
    }
}

pub(super) fn legacy_standard_exponential<B: BitGenerator>(b: &mut B) -> f64 {
    -(1.0 - b.next_double()).ln()
}

pub(super) fn legacy_standard_gamma<B: BitGenerator>(
    b: &mut B,
    cache: &mut Option<f64>,
    shape: f64,
) -> f64 {
    if shape == 1.0 {
        return legacy_standard_exponential(b);
    }
    if shape == 0.0 {
        return 0.0;
    }
    if shape < 1.0 {
        loop {
            let u = b.next_double();
            let v = legacy_standard_exponential(b);
            if u <= 1.0 - shape {
                let x = u.powf(1.0 / shape);
                if x <= v {
                    return x;
                }
            } else {
                let y = -((1.0 - u) / shape).ln();
                let x = (1.0 - shape + shape * y).powf(1.0 / shape);
                if x <= v + y {
                    return x;
                }
            }
        }
    }
    let bb = shape - 1.0 / 3.0;
    let c = 1.0 / (9.0 * bb).sqrt();
    loop {
        let (mut x, mut v);
        loop {
            x = legacy_gauss(b, cache);
            v = 1.0 + c * x;
            if v > 0.0 {
                break;
            }
        }
        v = v * v * v;
        let u = b.next_double();
        if u < 1.0 - 0.0331 * (x * x) * (x * x) {
            return bb * v;
        }
        if u.ln() < 0.5 * x * x + bb * (1.0 - v + v.ln()) {
            return bb * v;
        }
    }
}

#[allow(
    clippy::excessive_precision,
    clippy::unreadable_literal,
    clippy::approx_constant
)]
const LOGFACT: [f64; 126] = [
    0.0,
    0.0,
    0.69314718055994529,
    1.791759469228055,
    3.1780538303479458,
    4.7874917427820458,
    6.5792512120101012,
    8.5251613610654147,
    10.604602902745251,
    12.801827480081469,
    15.104412573075516,
    17.502307845873887,
    19.987214495661885,
    22.552163853123425,
    25.19122118273868,
    27.89927138384089,
    30.671860106080672,
    33.505073450136891,
    36.395445208033053,
    39.339884187199495,
    42.335616460753485,
    45.380138898476908,
    48.471181351835227,
    51.606675567764377,
    54.784729398112319,
    58.003605222980518,
    61.261701761002001,
    64.557538627006338,
    67.88974313718154,
    71.257038967168015,
    74.658236348830158,
    78.092223553315307,
    81.557959456115043,
    85.054467017581516,
    88.580827542197682,
    92.136175603687093,
    95.719694542143202,
    99.330612454787428,
    102.96819861451381,
    106.63176026064346,
    110.32063971475739,
    114.03421178146171,
    117.77188139974507,
    121.53308151543864,
    125.3172711493569,
    129.12393363912722,
    132.95257503561632,
    136.80272263732635,
    140.67392364823425,
    144.5657439463449,
    148.47776695177302,
    152.40959258449735,
    156.3608363030788,
    160.3311282166309,
    164.32011226319517,
    168.32744544842765,
    172.35279713916279,
    176.39584840699735,
    180.45629141754378,
    184.53382886144948,
    188.6281734236716,
    192.7390472878449,
    196.86618167289001,
    201.00931639928152,
    205.1681994826412,
    209.34258675253685,
    213.53224149456327,
    217.73693411395422,
    221.95644181913033,
    226.1905483237276,
    230.43904356577696,
    234.70172344281826,
    238.97838956183432,
    243.26884900298271,
    247.57291409618688,
    251.89040220972319,
    256.22113555000954,
    260.56494097186322,
    264.92164979855278,
    269.29109765101981,
    273.67312428569369,
    278.06757344036612,
    282.4742926876304,
    286.89313329542699,
    291.32395009427029,
    295.76660135076065,
    300.22094864701415,
    304.68685676566872,
    309.1641935801469,
    313.65282994987905,
    318.1526396202093,
    322.66349912672615,
    327.1852877037752,
    331.71788719692847,
    336.26118197919845,
    340.81505887079902,
    345.37940706226686,
    349.95411804077025,
    354.53908551944079,
    359.1342053695754,
    363.73937555556347,
    368.35449607240474,
    372.97946888568902,
    377.61419787391867,
    382.25858877306001,
    386.91254912321756,
    391.57598821732961,
    396.24881705179155,
    400.93094827891576,
    405.6222961611449,
    410.32277652693733,
    415.03230672824964,
    419.75080559954472,
    424.47819341825709,
    429.21439186665157,
    433.95932399501481,
    438.71291418612117,
    443.47508812091894,
    448.24577274538461,
    453.02489623849613,
    457.81238798127816,
    462.60817852687489,
    467.4121995716082,
    472.22438392698058,
    477.04466549258564,
    481.87297922988796,
];

fn logfactorial(k: i64) -> f64 {
    const HALFLN2PI: f64 = 0.918_938_533_204_672_8;
    if (k as usize) < LOGFACT.len() {
        return LOGFACT[k as usize];
    }
    let kf = k as f64;
    (kf + 0.5) * kf.ln() - kf + (HALFLN2PI + (1.0 / kf) * (1.0 / 12.0 - 1.0 / (360.0 * kf * kf)))
}

/// What the inversion sampler works out from `n` and `p` before it draws, kept for the next draw with the same ones (as
/// NumPy's `binomial_t` is).
#[derive(Default)]
pub(super) struct BinomialSetup {
    key: Option<(i64, u64, bool)>,
    qn: f64,
    bound: i64,
}

pub(super) fn binomial<B: BitGenerator>(
    b: &mut B,
    p: f64,
    n: i64,
    setup: &mut BinomialSetup,
) -> i64 {
    binomial_with(b, p, n, false, setup)
}

pub(super) fn legacy_binomial<B: BitGenerator>(
    b: &mut B,
    p: f64,
    n: i64,
    setup: &mut BinomialSetup,
) -> i64 {
    binomial_with(b, p, n, true, setup)
}

fn binomial_with<B: BitGenerator>(
    b: &mut B,
    p: f64,
    n: i64,
    legacy: bool,
    setup: &mut BinomialSetup,
) -> i64 {
    if n == 0 || p == 0.0 {
        return 0;
    }
    if p <= 0.5 {
        if p * n as f64 <= 30.0 {
            binomial_inversion(b, n, p, legacy, setup)
        } else {
            binomial_btpe(b, n, p, legacy)
        }
    } else {
        let q = 1.0 - p;
        if q * n as f64 <= 30.0 {
            n - binomial_inversion(b, n, q, legacy, setup)
        } else {
            n - binomial_btpe(b, n, q, legacy)
        }
    }
}

fn binomial_inversion<B: BitGenerator>(
    b: &mut B,
    n: i64,
    p: f64,
    legacy: bool,
    setup: &mut BinomialSetup,
) -> i64 {
    let q = 1.0 - p;
    let key = Some((n, p.to_bits(), legacy));
    if setup.key != key {
        let np = n as f64 * p;
        setup.key = key;
        setup.qn = (n as f64 * if legacy { q.ln() } else { (-p).ln_1p() }).exp();
        setup.bound = (n as f64).min(np + 10.0 * (np * q + 1.0).sqrt()) as i64;
    }
    let (qn, bound) = (setup.qn, setup.bound);
    let mut x = 0_i64;
    let mut px = qn;
    let mut u = b.next_double();
    while u > px {
        x += 1;
        if x > bound {
            x = 0;
            px = qn;
            u = b.next_double();
        } else {
            u -= px;
            px = ((n - x + 1) as f64 * p * px) / (x as f64 * q);
        }
    }
    x
}

#[allow(clippy::many_single_char_names, clippy::too_many_lines)]
fn binomial_btpe<B: BitGenerator>(b: &mut B, n: i64, p: f64, legacy: bool) -> i64 {
    let r = p.min(1.0 - p);
    let q = 1.0 - r;
    let nf = n as f64;
    let fm = nf * r + r;
    let m = fm.floor() as i64;
    let p1 = (2.195 * (nf * r * q).sqrt() - 4.6 * q).floor() + 0.5;
    let xm = m as f64 + 0.5;
    let xl = xm - p1;
    let xr = xm + p1;
    let c = 0.134 + 20.5 / (15.3 + m as f64);
    let mut a = (fm - xl) / (fm - xl * r);
    let laml = a * (1.0 + a / 2.0);
    a = (xr - fm) / (xr * q);
    let lamr = a * (1.0 + a / 2.0);
    let p2 = p1 * (1.0 + 2.0 * c);
    let p3 = p2 + c / laml;
    let p4 = p3 + c / lamr;
    let nrq = nf * r * q;
    loop {
        let u = b.next_double() * p4;
        let mut v = b.next_double();
        let y: i64;
        if u > p1 {
            if u > p2 {
                if u > p3 {
                    y = (xr - v.ln() / lamr).floor() as i64;
                    if y > n || v == 0.0 {
                        continue;
                    }
                    v = v * (u - p3) * lamr;
                } else {
                    y = (xl + v.ln() / laml).floor() as i64;
                    if y < 0 || v == 0.0 {
                        continue;
                    }
                    v = v * (u - p2) * laml;
                }
            } else {
                let x = xl + (u - p1) / c;
                v = v * c + 1.0 - (m as f64 - x + 0.5).abs() / p1;
                if v > 1.0 {
                    continue;
                }
                y = x.floor() as i64;
            }
        } else {
            let y0 = (xm - p1 * v + u).floor() as i64;
            return if p > 0.5 { n - y0 } else { y0 };
        }
        let k = (y - m).abs();
        let accept = if k > 20 && (k as f64) < nrq / 2.0 - 1.0 {
            let kf = k as f64;
            let rho =
                (kf / nrq) * ((kf * (kf / 3.0 + 0.625) + 0.166_666_666_666_666_66) / nrq + 0.5);
            let t = -kf * kf / (2.0 * nrq);
            let aa = v.ln();
            if aa < t - rho {
                true
            } else if aa > t + rho {
                false
            } else {
                let x1 = y as f64 + 1.0;
                let f1 = m as f64 + 1.0;
                let z = nf + 1.0 - m as f64;
                let w = nf - y as f64 + 1.0;
                let (x2, f2, z2, w2) = (x1 * x1, f1 * f1, z * z, w * w);
                let k0 = if legacy { 13680. } else { 13860. };
                let stirling = |s: f64, s2: f64| {
                    (k0 - (462. - (132. - (99. - 140. / s2) / s2) / s2) / s2) / s / 166_320.
                };
                let sign = if legacy { 1.0 } else { -1.0 };
                let bound = xm * (f1 / x1).ln()
                    + (nf - m as f64 + 0.5) * (z / w).ln()
                    + (y - m) as f64 * (w * r / (x1 * q)).ln()
                    + stirling(f1, f2)
                    + stirling(z, z2)
                    + sign * stirling(x1, x2)
                    + sign * stirling(w, w2);
                aa <= bound
            }
        } else {
            let s = r / q;
            let aa = s * (nf + 1.0);
            let mut f = 1.0;
            if m < y {
                for i in m + 1..=y {
                    f *= aa / i as f64 - s;
                }
            } else if m > y {
                for i in y + 1..=m {
                    f /= aa / i as f64 - s;
                }
            }
            v <= f
        };
        if accept {
            return if p > 0.5 { n - y } else { y };
        }
    }
}

fn hypergeometric_sample<B: BitGenerator>(b: &mut B, good: i64, bad: i64, sample: i64) -> i64 {
    let total = good + bad;
    let computed = if sample > total / 2 {
        total - sample
    } else {
        sample
    };
    let (mut remaining_total, mut remaining_good, mut computed_sample) = (total, good, computed);
    while computed_sample > 0 && remaining_good > 0 && remaining_total > remaining_good {
        remaining_total -= 1;
        if (super::bounded::interval(b, remaining_total as u64) as i64) < remaining_good {
            remaining_good -= 1;
        }
        computed_sample -= 1;
    }
    if remaining_total == remaining_good {
        remaining_good -= computed_sample;
    }
    if sample > total / 2 {
        remaining_good
    } else {
        good - remaining_good
    }
}

fn hypergeometric_hrua<B: BitGenerator>(b: &mut B, good: i64, bad: i64, sample: i64) -> i64 {
    const D1: f64 = 1.715_527_769_921_413_5;
    const D2: f64 = 0.898_916_162_058_898_8;
    let popsize = good + bad;
    let computed = sample.min(popsize - sample);
    let mingoodbad = good.min(bad);
    let maxgoodbad = good.max(bad);
    let p = mingoodbad as f64 / popsize as f64;
    let q = maxgoodbad as f64 / popsize as f64;
    let mu = computed as f64 * p;
    let a = mu + 0.5;
    let var = (popsize - computed) as f64 * computed as f64 * p * q / (popsize - 1) as f64;
    let c = (var + 0.5).sqrt();
    let h = D1 * c + D2;
    let m = ((computed + 1) as f64 * (mingoodbad + 1) as f64 / (popsize + 2) as f64).floor() as i64;
    let g = logfactorial(m)
        + logfactorial(mingoodbad - m)
        + logfactorial(computed - m)
        + logfactorial(maxgoodbad - computed + m);
    let bound = ((computed.min(mingoodbad) + 1) as f64).min((a + 16.0 * c).floor());
    let mut k;
    loop {
        let u = b.next_double();
        let v = b.next_double();
        let x = a + h * (v - 0.5) / u;
        if x < 0.0 || x >= bound {
            continue;
        }
        k = x.floor() as i64;
        let gp = logfactorial(k)
            + logfactorial(mingoodbad - k)
            + logfactorial(computed - k)
            + logfactorial(maxgoodbad - computed + k);
        let t = g - gp;
        if u * (4.0 - u) - 3.0 <= t {
            break;
        }
        if u * (u - t) >= 1.0 {
            continue;
        }
        if 2.0 * u.ln() <= t {
            break;
        }
    }
    if good > bad {
        k = computed - k;
    }
    if computed < sample {
        k = good - k;
    }
    k
}

pub(super) fn hypergeometric<B: BitGenerator>(b: &mut B, good: i64, bad: i64, sample: i64) -> i64 {
    if sample >= 10 && sample <= good + bad - 10 {
        hypergeometric_hrua(b, good, bad, sample)
    } else {
        hypergeometric_sample(b, good, bad, sample)
    }
}

pub(super) fn noncentral_chisquare<B: BitGenerator>(b: &mut B, df: f64, nonc: f64) -> f64 {
    if nonc.is_nan() {
        return f64::NAN;
    }
    if nonc == 0.0 {
        return chisquare(b, df);
    }
    if 1.0 < df {
        let chi2 = chisquare(b, df - 1.0);
        let n = standard_normal(b) + nonc.sqrt();
        chi2 + n * n
    } else {
        let i = poisson(b, nonc / 2.0);
        chisquare(b, df + 2.0 * i as f64)
    }
}

pub(super) fn wald<B: BitGenerator>(b: &mut B, mean: f64, scale: f64) -> f64 {
    let mut y = standard_normal(b);
    y = mean * y * y;
    let d = 1.0 + (1.0 + 4.0 * scale / y).sqrt();
    let x = mean * (1.0 - 2.0 / d);
    let u = b.next_double();
    if u <= mean / (mean + x) {
        x
    } else {
        mean * mean / x
    }
}

pub(super) fn vonmises<B: BitGenerator>(b: &mut B, mu: f64, kappa: f64) -> f64 {
    use std::f64::consts::PI;
    if kappa.is_nan() {
        return f64::NAN;
    }
    if kappa < 1e-8 {
        return PI * (2.0 * b.next_double() - 1.0);
    }
    let s = if kappa < 1e-5 {
        1.0 / kappa + kappa
    } else if kappa <= 1e6 {
        let r = 1.0 + (1.0 + 4.0 * kappa * kappa).sqrt();
        let rho = (r - (2.0 * r).sqrt()) / (2.0 * kappa);
        (1.0 + rho * rho) / (2.0 * rho)
    } else {
        let mut result = mu + (1.0 / kappa).sqrt() * standard_normal(b);
        if result < -PI {
            result += 2.0 * PI;
        }
        if result > PI {
            result -= 2.0 * PI;
        }
        return result;
    };
    let w = loop {
        let u = b.next_double();
        let z = (PI * u).cos();
        let w = (1.0 + s * z) / (s + z);
        let y = kappa * (s - w);
        let v = b.next_double();
        if y * (2.0 - y) - v >= 0.0 || (y / v).ln() + 1.0 - y >= 0.0 {
            break w;
        }
    };
    let u = b.next_double();
    let mut result = w.acos();
    if u < 0.5 {
        result = -result;
    }
    result += mu;
    let neg = result < 0.0;
    let mut modulo = result.abs();
    modulo = ((modulo + PI) % (2.0 * PI)) - PI;
    if neg { -modulo } else { modulo }
}

pub(super) fn logseries<B: BitGenerator>(b: &mut B, p: f64) -> i64 {
    let r = (-p).ln_1p();
    loop {
        let v = b.next_double();
        if v >= p {
            return 1;
        }
        let u = b.next_double();
        let q = -(r * u).exp_m1();
        if v <= q * q {
            let result = (1.0 + v.ln() / q.ln()).floor() as i64;
            if result < 1 || v == 0.0 {
                continue;
            }
            return result;
        }
        if v >= q {
            return 1;
        }
        return 2;
    }
}

pub(super) fn geometric<B: BitGenerator>(b: &mut B, p: f64) -> i64 {
    if p >= 1.0 / 3.0 {
        let mut x = 1_i64;
        let (mut sum, mut prod) = (p, p);
        let q = 1.0 - p;
        let u = b.next_double();
        while u > sum {
            prod *= q;
            sum += prod;
            x += 1;
        }
        x
    } else {
        let z = (-standard_exponential(b) / (-p).ln_1p()).ceil();
        if z >= 9.223_372_036_854_776e18 {
            i64::MAX
        } else {
            z as i64
        }
    }
}

pub(super) fn zipf<B: BitGenerator>(b: &mut B, a: f64) -> i64 {
    if a >= 1025.0 {
        return 1;
    }
    let am1 = a - 1.0;
    let bb = 2.0_f64.powf(am1);
    let umin = (i64::MAX as f64).powf(-am1);
    loop {
        let u01 = b.next_double();
        let u = u01 * umin + (1.0 - u01);
        let v = b.next_double();
        let x = u.powf(-1.0 / am1).floor();
        if x > i64::MAX as f64 || x < 1.0 {
            continue;
        }
        let t = (1.0 + 1.0 / x).powf(am1);
        if v * x * (t - 1.0) / (bb - 1.0) <= t / bb {
            return x as i64;
        }
    }
}

pub(super) fn triangular<B: BitGenerator>(b: &mut B, left: f64, mode: f64, right: f64) -> f64 {
    let base = right - left;
    let leftbase = mode - left;
    let ratio = leftbase / base;
    let leftprod = leftbase * base;
    let rightprod = (right - mode) * base;
    let u = b.next_double();
    if u <= ratio {
        left + (u * leftprod).sqrt()
    } else {
        right - ((1.0 - u) * rightprod).sqrt()
    }
}

pub(super) fn legacy_hypergeometric<B: BitGenerator>(
    b: &mut B,
    good: i64,
    bad: i64,
    sample: i64,
) -> i64 {
    if sample > 10 {
        legacy_hrua(b, good, bad, sample)
    } else if sample > 0 {
        let d1 = bad + good - sample;
        let d2 = bad.min(good) as f64;
        let mut y = d2;
        let mut k = sample;
        while y > 0.0 {
            let u = b.next_double();
            y -= (u + y / (d1 + k) as f64).floor();
            k -= 1;
            if k == 0 {
                break;
            }
        }
        let mut z = (d2 - y) as i64;
        if good > bad {
            z = sample - z;
        }
        z
    } else {
        0
    }
}

fn legacy_hrua<B: BitGenerator>(b: &mut B, good: i64, bad: i64, sample: i64) -> i64 {
    const D1: f64 = 1.715_527_769_921_413_5;
    const D2: f64 = 0.898_916_162_058_898_8;
    let mingoodbad = good.min(bad);
    let popsize = good + bad;
    let maxgoodbad = good.max(bad);
    let m = sample.min(popsize - sample);
    let d4 = mingoodbad as f64 / popsize as f64;
    let d5 = 1.0 - d4;
    let d6 = m as f64 * d4 + 0.5;
    let d7 = ((popsize - m) as f64 * sample as f64 * d4 * d5 / (popsize - 1) as f64 + 0.5).sqrt();
    let d8 = D1 * d7 + D2;
    let d9 = ((m + 1) as f64 * (mingoodbad + 1) as f64 / (popsize + 2) as f64).floor() as i64;
    let lg = |k: i64| loggam(k as f64 + 1.0);
    let d10 = lg(d9) + lg(mingoodbad - d9) + lg(m - d9) + lg(maxgoodbad - m + d9);
    let d11 = ((m.min(mingoodbad) as f64) + 1.0).min((d6 + 16.0 * d7).floor());
    let mut z;
    loop {
        let x = b.next_double();
        let y = b.next_double();
        let w = d6 + d8 * (y - 0.5) / x;
        if w < 0.0 || w >= d11 {
            continue;
        }
        z = w.floor() as i64;
        let t = d10 - (lg(z) + lg(mingoodbad - z) + lg(m - z) + lg(maxgoodbad - m + z));
        if x * (4.0 - x) - 3.0 <= t {
            break;
        }
        if x * (x - t) >= 1.0 {
            continue;
        }
        if 2.0 * x.ln() <= t {
            break;
        }
    }
    if good > bad {
        z = m - z;
    }
    if m < sample {
        z = good - z;
    }
    z
}

pub(super) fn legacy_zipf<B: BitGenerator>(b: &mut B, a: f64) -> i64 {
    let am1 = a - 1.0;
    let bb = 2.0_f64.powf(am1);
    loop {
        let u = 1.0 - b.next_double();
        let v = b.next_double();
        let x = u.powf(-1.0 / am1).floor();
        if x > i64::MAX as f64 || x < 1.0 {
            continue;
        }
        let t = (1.0 + 1.0 / x).powf(am1);
        if v * x * (t - 1.0) / (bb - 1.0) <= t / bb {
            return x as i64;
        }
    }
}

pub(super) fn legacy_geometric<B: BitGenerator>(b: &mut B, p: f64) -> i64 {
    if p >= 1.0 / 3.0 {
        let mut x = 1_i64;
        let (mut sum, mut prod) = (p, p);
        let q = 1.0 - p;
        let u = b.next_double();
        while u > sum {
            prod *= q;
            sum += prod;
            x += 1;
        }
        x
    } else {
        ((-b.next_double()).ln_1p() / (1.0 - p).ln()).ceil() as i64
    }
}

pub(super) fn legacy_vonmises<B: BitGenerator>(b: &mut B, mu: f64, kappa: f64) -> f64 {
    use std::f64::consts::PI;
    if kappa.is_nan() {
        return f64::NAN;
    }
    if kappa < 1e-8 {
        return PI * (2.0 * b.next_double() - 1.0);
    }
    let s = if kappa < 1e-5 {
        1.0 / kappa + kappa
    } else {
        let r = 1.0 + (1.0 + 4.0 * kappa * kappa).sqrt();
        let rho = (r - (2.0 * r).sqrt()) / (2.0 * kappa);
        (1.0 + rho * rho) / (2.0 * rho)
    };
    let w = loop {
        let u = b.next_double();
        let z = (PI * u).cos();
        let w = (1.0 + s * z) / (s + z);
        let y = kappa * (s - w);
        let v = b.next_double();
        if y * (2.0 - y) - v >= 0.0 || (y / v).ln() + 1.0 - y >= 0.0 {
            break w;
        }
    };
    let u = b.next_double();
    let mut result = w.acos();
    if u < 0.5 {
        result = -result;
    }
    result += mu;
    let neg = result < 0.0;
    let modulo = ((result.abs() + PI) % (2.0 * PI)) - PI;
    if neg { -modulo } else { modulo }
}

pub(super) fn legacy_wald<B: BitGenerator>(
    b: &mut B,
    cache: &mut Option<f64>,
    mean: f64,
    scale: f64,
) -> f64 {
    let mu_2l = mean / (2.0 * scale);
    let mut y = legacy_gauss(b, cache);
    y = mean * y * y;
    let x = mean + mu_2l * (y - (4.0 * scale * y + y * y).sqrt());
    let u = b.next_double();
    if u <= mean / (mean + x) {
        x
    } else {
        mean * mean / x
    }
}

pub(super) fn legacy_chisquare<B: BitGenerator>(
    b: &mut B,
    cache: &mut Option<f64>,
    df: f64,
) -> f64 {
    2.0 * legacy_standard_gamma(b, cache, df / 2.0)
}

pub(super) fn legacy_noncentral_chisquare<B: BitGenerator>(
    b: &mut B,
    cache: &mut Option<f64>,
    df: f64,
    nonc: f64,
) -> f64 {
    if nonc == 0.0 {
        return legacy_chisquare(b, cache, df);
    }
    if 1.0 < df {
        let chi2 = legacy_chisquare(b, cache, df - 1.0);
        let n = legacy_gauss(b, cache) + nonc.sqrt();
        chi2 + n * n
    } else {
        let i = poisson(b, nonc / 2.0);
        let out = legacy_chisquare(b, cache, df + 2.0 * i as f64);
        if nonc.is_nan() { f64::NAN } else { out }
    }
}

pub(super) fn legacy_beta<B: BitGenerator>(
    b: &mut B,
    cache: &mut Option<f64>,
    a: f64,
    bb: f64,
) -> f64 {
    if a <= 1.0 && bb <= 1.0 {
        loop {
            let u = b.next_double();
            let v = b.next_double();
            let x = u.powf(1.0 / a);
            let y = v.powf(1.0 / bb);
            if x + y <= 1.0 {
                if x + y > 0.0 {
                    return x / (x + y);
                }
                let mut log_x = u.ln() / a;
                let mut log_y = v.ln() / bb;
                let log_m = if log_x > log_y { log_x } else { log_y };
                log_x -= log_m;
                log_y -= log_m;
                return (log_x - (log_x.exp() + log_y.exp()).ln()).exp();
            }
        }
    }
    let ga = legacy_standard_gamma(b, cache, a);
    let gb = legacy_standard_gamma(b, cache, bb);
    ga / (ga + gb)
}

#[cfg(test)]
mod binomial_setup_tests {
    use super::*;
    use crate::random::PCG64;

    #[test]
    fn a_kept_setup_draws_what_a_fresh_one_does() {
        let (mut a, mut b) = (
            PCG64::from_state_and_stream(7, 3),
            PCG64::from_state_and_stream(7, 3),
        );
        let mut kept = BinomialSetup::default();
        for i in 0..3000_i64 {
            let (n, p) = [(10, 0.5), (10, 0.9), (40, 0.1), (500, 0.4)][(i / 7 % 4) as usize];
            let legacy = i % 2 == 0;
            let fresh = binomial_with(&mut a, p, n, legacy, &mut BinomialSetup::default());
            assert_eq!(binomial_with(&mut b, p, n, legacy, &mut kept), fresh);
        }
    }
}
