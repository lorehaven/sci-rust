//! The benchmark catalog of sci-rs: the same cases as `catalog.py`, on the same inputs, timed the same way (the best of several
//! runs). Prints `name<TAB>seconds` lines. `cargo bench -p scirust-sci --bench catalog [-- filter]`.

use std::hint::black_box;
use std::time::Instant;

use num_rs::ndarray::NdArray;
use sci_rs::cluster::{self as sc, Linkage};
use sci_rs::integrate::{self as si, IvpOptions};
use sci_rs::interpolate as ip;
use sci_rs::linalg;
use sci_rs::ndimage::{self as nd, BoundaryMode};
use sci_rs::optimize as so;
use sci_rs::signal as ss;
use sci_rs::sparse as sx;
use sci_rs::spatial::{self as sp, KdTree, Metric};
use sci_rs::special;
use sci_rs::stats::{Frozen, Norm};

type Case = (&'static str, Box<dyn FnMut()>);

/// The best of `runs` timings of `f`, each averaging over enough repeats to last about 20 ms.
fn time(mut f: impl FnMut()) -> f64 {
    f();
    let t0 = Instant::now();
    f();
    let one = t0.elapsed().as_secs_f64().max(1e-9);
    let reps = ((0.02 / one) as usize).clamp(1, 1000);
    let mut best = f64::INFINITY;
    for _ in 0..7 {
        let t = Instant::now();
        for _ in 0..reps {
            f();
        }
        best = best.min(t.elapsed().as_secs_f64() / reps as f64);
    }
    best
}

fn signal(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| (0.01 * i as f64).sin() + 0.3 * (0.37 * i as f64).cos())
        .collect()
}

fn points(n: usize, d: usize) -> Vec<Vec<f64>> {
    (0..n)
        .map(|i| {
            (0..d)
                .map(|j| ((i * 7919 + j * 104_729) % 1009) as f64 / 1009.0)
                .collect()
        })
        .collect()
}

fn main() {
    let filter: Vec<String> = std::env::args()
        .skip(1)
        .filter(|a| !a.starts_with('-'))
        .collect();
    let mut cases: Vec<Case> = Vec::new();
    let xs: Vec<f64> = (1..=100_000).map(|i| f64::from(i) * 1e-4 + 0.1).collect();
    {
        let x = xs.clone();
        cases.push((
            "special.gammaln 1e5",
            Box::new(move || {
                black_box(x.iter().map(|&v| special::gammaln(v)).sum::<f64>());
            }),
        ));
        let x = xs.clone();
        cases.push((
            "special.erf 1e5",
            Box::new(move || {
                black_box(x.iter().map(|&v| special::erf(v)).sum::<f64>());
            }),
        ));
        let x = xs.clone();
        cases.push((
            "special.jv 1e5",
            Box::new(move || {
                black_box(x.iter().map(|&v| special::jv(2.5, v)).sum::<f64>());
            }),
        ));
        let x = xs.clone();
        cases.push((
            "special.betainc 1e5",
            Box::new(move || {
                let q: Vec<f64> = x.iter().map(|v| (v / 11.0).min(1.0)).collect();
                black_box(
                    q.iter()
                        .map(|&v| special::betainc(2.0, 3.0, v))
                        .sum::<f64>(),
                );
            }),
        ));
        let x = xs.clone();
        cases.push((
            "stats.norm.cdf 1e5",
            Box::new(move || {
                let d = Frozen::new(Norm, 0.0, 1.0);
                black_box(x.iter().map(|&v| d.cdf(v - 5.0)).sum::<f64>());
            }),
        ));
    }
    {
        let y = NdArray::from_values(signal(100_000));
        cases.push((
            "fft.dct 1e5",
            Box::new(move || {
                black_box(sci_rs::fft::dct(&y, 2, -1, num_rs::fft::Norm::Backward).unwrap());
            }),
        ));
    }
    cases.push((
        "integrate.quad sin",
        Box::new(|| {
            black_box(si::quad(|x| (x * x).sin() * (-x).exp(), 0.0, 50.0));
        }),
    ));
    cases.push((
        "integrate.solve_ivp RK45",
        Box::new(|| {
            let o = IvpOptions {
                rtol: 1e-8,
                atol: 1e-10,
                ..IvpOptions::default()
            };
            black_box(
                si::solve_ivp(
                    |_, y| vec![1.5 * y[0] - y[0] * y[1], -3.0 * y[1] + y[0] * y[1]],
                    (0.0, 40.0),
                    &[10.0, 5.0],
                    &o,
                )
                .unwrap(),
            );
        }),
    ));
    {
        let a = signal(1_000_000);
        let b = vec![0.2, 0.4, 0.3, 0.1];
        let den = vec![1.0, -0.5, 0.2];
        cases.push((
            "signal.lfilter 1e6",
            Box::new(move || {
                black_box(ss::lfilter(&b, &den, &a, None).unwrap());
            }),
        ));
        let a = signal(100_000);
        let k = signal(1000);
        cases.push((
            "signal.fftconvolve 1e5x1e3",
            Box::new(move || {
                black_box(ss::fftconvolve(&a, &k, ss::Mode::Full).unwrap());
            }),
        ));
        cases.push((
            "signal.butter sos order 8",
            Box::new(|| {
                black_box(
                    ss::iirfilter_sos(
                        8,
                        ss::Wn::One(0.3),
                        ss::BandType::Lowpass,
                        false,
                        ss::FilterType::Butter,
                        None,
                    )
                    .unwrap(),
                );
            }),
        ));
        let a = signal(20_000);
        cases.push((
            "signal.welch 2e4",
            Box::new(move || {
                black_box(
                    ss::welch(
                        &a,
                        1.0,
                        ss::Window::Hann,
                        Some(256),
                        None,
                        None,
                        ss::SegmentDetrend::Constant,
                        ss::Scaling::Density,
                    )
                    .unwrap(),
                );
            }),
        ));
    }
    {
        let x: Vec<f64> = (0..2000).map(f64::from).collect();
        let y = signal(2000);
        let q: Vec<f64> = (0..100_000).map(|i| f64::from(i) * 0.01995).collect();
        cases.push((
            "interpolate.CubicSpline 2000 eval 1e5",
            Box::new(move || {
                let cs =
                    ip::cubic_spline(&x, &y, (ip::CubicBc::NotAKnot, ip::CubicBc::NotAKnot), None)
                        .unwrap();
                black_box(cs.eval_all(&q));
            }),
        ));
    }
    {
        let p = points(500, 3);
        cases.push((
            "spatial.pdist 500x3",
            Box::new(move || {
                black_box(sp::pdist(&p, &Metric::Euclidean).unwrap());
            }),
        ));
        let p = points(3000, 3);
        let q = points(300, 3);
        cases.push((
            "spatial.KDTree query 300 of 3000",
            Box::new(move || {
                let t = KdTree::new(p.clone()).unwrap();
                for r in &q {
                    black_box(t.query(r, 3, 2.0, f64::INFINITY).unwrap());
                }
            }),
        ));
        let p = points(300, 3);
        cases.push((
            "cluster.linkage ward 300",
            Box::new(move || {
                let y = sp::pdist(&p, &Metric::Euclidean).unwrap();
                black_box(sc::linkage(&y, Linkage::Ward).unwrap());
            }),
        ));
    }
    {
        let img = NdArray::from_vec(
            (0..512 * 512).map(|i| f64::from(i % 97) * 0.1).collect(),
            &[512, 512],
        )
        .unwrap();
        let i2 = img.copy();
        cases.push((
            "ndimage.gaussian_filter 512x512",
            Box::new(move || {
                black_box(
                    nd::gaussian_filter(&img, 2.0, 0, BoundaryMode::Reflect, 0.0, 4.0).unwrap(),
                );
            }),
        ));
        cases.push((
            "ndimage.uniform_filter 512x512",
            Box::new(move || {
                black_box(nd::uniform_filter(&i2, 5, BoundaryMode::Reflect, 0.0).unwrap());
            }),
        ));
    }
    {
        let n = 2000;
        let d: Vec<f64> = vec![4.0; n];
        let a = sx::diags(
            &[vec![-1.0; n - 1], d, vec![-1.0; n - 1]],
            &[-1, 0, 1],
            (n, n),
        )
        .unwrap();
        let b = vec![1.0; n];
        let a2 = a.clone();
        cases.push((
            "sparse.spsolve tridiagonal 2000",
            Box::new(move || {
                black_box(sx::spsolve(&a2, &b).unwrap());
            }),
        ));
        let rhs = vec![1.0; n];
        cases.push((
            "sparse.cg tridiagonal 2000",
            Box::new(move || {
                black_box(sx::cg(&a, &rhs, None, 1e-10, 0.0, None).unwrap());
            }),
        ));
    }
    cases.push((
        "optimize.BFGS rosen 10",
        Box::new(|| {
            black_box(
                so::bfgs(
                    so::rosen,
                    None,
                    &[1.3, 0.7, 0.8, 1.9, 1.2, 0.5, 1.1, 0.9, 1.4, 0.6],
                    &so::GradientOptions::bfgs(),
                )
                .unwrap(),
            );
        }),
    ));
    cases.push((
        "optimize.brentq",
        Box::new(|| {
            black_box(so::brentq(|x| x.cos() - x, 0.0, 1.0, 2e-12, 8.9e-16, 100).unwrap());
        }),
    ));
    {
        let a = NdArray::from_fn(&[200, 200], |ix| {
            if ix[0] == ix[1] {
                200.0
            } else {
                ((ix[0] * 31 + ix[1] * 17) % 23) as f64 / 23.0 - 0.5
            }
        });
        cases.push((
            "linalg.expm 200",
            Box::new(move || {
                black_box(linalg::expm(&a).unwrap());
            }),
        ));
    }
    special_cases(&mut cases);
    stats_cases(&mut cases);
    linalg_cases(&mut cases);
    fft_cases(&mut cases);
    fftpack_cases(&mut cases);
    differentiate_cases(&mut cases);
    integrate_cases(&mut cases);
    signal_cases(&mut cases);
    ndimage_cases(&mut cases);
    spatial_cases(&mut cases);
    cluster_cases(&mut cases);
    interpolate_cases(&mut cases);
    optimize_cases(&mut cases);
    sparse_cases(&mut cases);
    for (name, f) in &mut cases {
        if !filter.is_empty() && !filter.iter().any(|p| name.contains(p.as_str())) {
            continue;
        }
        println!("{name}\t{:.9}", time(f));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The widened catalog: deterministic inputs shared (by formula) with `catalog.py`.
// ---------------------------------------------------------------------------------------------------------------------

const E3: usize = 1_000;
const E4: usize = 10_000;
const E5: usize = 100_000;
const E6: usize = 1_000_000;

fn leak(s: String) -> &'static str {
    Box::leak(s.into_boxed_str())
}

/// `1e3`, `1e5`, ... for powers of ten, else the plain number.
fn tag(n: usize) -> String {
    let mut k = 0;
    let mut m = n;
    while m > 1 && m.is_multiple_of(10) {
        m /= 10;
        k += 1;
    }
    if m == 1 && k >= 3 {
        format!("1e{k}")
    } else {
        n.to_string()
    }
}

fn add(cases: &mut Vec<Case>, name: String, f: impl FnMut() + 'static) {
    cases.push((leak(name), Box::new(f)));
}

/// `n` points in `(0.1, 10.1]`.
fn lin(n: usize) -> Vec<f64> {
    let h = 10.0 / n as f64;
    (1..=n).map(|i| i as f64 * h + 0.1).collect()
}

/// A noisy-looking deterministic sample, shifted by `s`.
fn samp(n: usize, s: f64) -> Vec<f64> {
    (0..n)
        .map(|i| (0.7 * i as f64 + s).sin() + 0.5 * (0.013 * i as f64).cos())
        .collect()
}

fn pos(n: usize, s: f64) -> Vec<f64> {
    samp(n, s).into_iter().map(|v| v + 3.0).collect()
}

/// Pseudo-random values in `[0, 1)` (an integer hash).
fn hashed(n: usize) -> Vec<f64> {
    (0..n as u64)
        .map(|i| ((i * 2_654_435_761) % 1000) as f64 / 1000.0)
        .collect()
}

fn rimage(n: usize) -> NdArray<f64> {
    NdArray::from_vec(hashed(n * n), &[n, n]).unwrap()
}

fn binary_image(n: usize) -> NdArray<f64> {
    NdArray::from_vec(
        hashed(n * n)
            .into_iter()
            .map(|v| if v > 0.45 { 1.0 } else { 0.0 })
            .collect(),
        &[n, n],
    )
    .unwrap()
}

fn kernel2d(k: usize) -> NdArray<f64> {
    NdArray::from_vec(
        (0..k * k).map(|i| 1.0 + (i % 5) as f64 * 0.25).collect(),
        &[k, k],
    )
    .unwrap()
}

/// Quasi-random points in the unit cube (no lattice degeneracy), `n` of dimension `d`.
fn rpoints(n: usize, d: usize) -> Vec<Vec<f64>> {
    const PRIMES: [f64; 10] = [2.0, 3.0, 5.0, 7.0, 11.0, 13.0, 17.0, 19.0, 23.0, 29.0];
    (0..n)
        .map(|i| {
            (0..d)
                .map(|j| ((i + 1) as f64 * (PRIMES[j].sqrt() % 1.0)) % 1.0)
                .collect()
        })
        .collect()
}

fn base(i: usize, j: usize) -> f64 {
    ((i * 31 + j * 17) % 23) as f64 / 23.0 - 0.5
}

/// A diagonally dominant square matrix of order `n`.
fn mat(n: usize) -> NdArray<f64> {
    NdArray::from_fn(&[n, n], |ix| {
        if ix[0] == ix[1] {
            n as f64
        } else {
            base(ix[0], ix[1])
        }
    })
}

/// A symmetric positive definite matrix of order `n`.
fn spd(n: usize) -> NdArray<f64> {
    NdArray::from_fn(&[n, n], |ix| {
        if ix[0] == ix[1] {
            n as f64
        } else {
            (base(ix[0], ix[1]) + base(ix[1], ix[0])) / 2.0
        }
    })
}

fn tall(m: usize, n: usize) -> NdArray<f64> {
    NdArray::from_fn(&[m, n], |ix| {
        if ix[0] == ix[1] {
            n as f64
        } else {
            base(ix[0], ix[1])
        }
    })
}

fn rhs(n: usize) -> NdArray<f64> {
    NdArray::from_values((0..n).map(|i| 1.0 + (i % 7) as f64).collect())
}

#[derive(Clone, Copy)]
enum Dom {
    /// `(0.1, 10.1]`.
    X,
    /// `(0, 0.92)`.
    U,
    /// `(1.1, 11.1]`.
    Z,
    /// `(-4.9, 5.1]`.
    C,
}

fn dom(n: usize, d: Dom) -> Vec<f64> {
    let x = lin(n);
    match d {
        Dom::X => x,
        Dom::U => x.iter().map(|v| v / 11.0).collect(),
        Dom::Z => x.iter().map(|v| v + 1.0).collect(),
        Dom::C => x.iter().map(|v| v - 5.0).collect(),
    }
}

type Row = (&'static str, fn(f64) -> f64, Dom, &'static [usize]);

fn row(name: &'static str, f: fn(f64) -> f64, d: Dom, sizes: &'static [usize]) -> Row {
    (name, f, d, sizes)
}

fn special_cases(cases: &mut Vec<Case>) {
    let table: Vec<Row> = vec![
        row("gamma", special::gamma, Dom::X, &[E3, E5]),
        row("gammaln", special::gammaln, Dom::X, &[E3, E6]),
        row("loggamma", special::loggamma, Dom::X, &[E5]),
        row("psi", special::psi, Dom::X, &[E5]),
        row("erf", special::erf, Dom::X, &[E3, E6]),
        row("erfc", special::erfc, Dom::X, &[E5]),
        row("erfcx", special::erfcx, Dom::X, &[E5]),
        row("erfi", special::erfi, Dom::X, &[E5]),
        row("erfinv", special::erfinv, Dom::U, &[E5]),
        row("erfcinv", special::erfcinv, Dom::U, &[E5]),
        row("ndtr", special::ndtr, Dom::X, &[E5]),
        row("ndtri", special::ndtri, Dom::U, &[E5]),
        row("log_ndtr", special::log_ndtr, Dom::X, &[E5]),
        row("dawsn", special::dawsn, Dom::X, &[E5]),
        row("expit", special::expit, Dom::X, &[E5]),
        row("logit", special::logit, Dom::U, &[E5]),
        row("exp1", special::exp1, Dom::X, &[E5]),
        row("expi", special::expi, Dom::X, &[E5]),
        row("spence", special::spence, Dom::X, &[E5]),
        row("j0", special::j0, Dom::X, &[E5]),
        row("j1", special::j1, Dom::X, &[E5]),
        row("y0", special::y0, Dom::X, &[E5]),
        row("y1", special::y1, Dom::X, &[E5]),
        row("i0", special::i0, Dom::X, &[E5]),
        row("i0e", special::i0e, Dom::X, &[E5]),
        row("i1", special::i1, Dom::X, &[E5]),
        row("k0", special::k0, Dom::X, &[E5]),
        row("k1", special::k1, Dom::X, &[E5]),
        row("ellipk", special::ellipk, Dom::U, &[E5]),
        row("ellipe", special::ellipe, Dom::U, &[E5]),
        row("zeta", special::zeta, Dom::Z, &[E5]),
        row("zetac", special::zetac, Dom::Z, &[E5]),
        row("airy", |v| special::airy(v).0, Dom::X, &[E5]),
        row("fresnel", |v| special::fresnel(v).0, Dom::X, &[E5]),
        row("sici", |v| special::sici(v).0, Dom::X, &[E5]),
        row("jv(2.5)", |v| special::jv(2.5, v), Dom::X, &[E3]),
        row("yv(1.5)", |v| special::yv(1.5, v), Dom::X, &[E5]),
        row("iv(2.5)", |v| special::iv(2.5, v), Dom::X, &[E5]),
        row("kv(2.5)", |v| special::kv(2.5, v), Dom::X, &[E5]),
        row("struve(1.5)", |v| special::struve(1.5, v), Dom::X, &[E5]),
        row(
            "gammainc(2.5)",
            |v| special::gammainc(2.5, v),
            Dom::X,
            &[E5, E6],
        ),
        row(
            "gammaincc(2.5)",
            |v| special::gammaincc(2.5, v),
            Dom::X,
            &[E5],
        ),
        row(
            "gammaincinv(2.5)",
            |v| special::gammaincinv(2.5, v),
            Dom::U,
            &[E5],
        ),
        row(
            "betainc(2,3)",
            |v| special::betainc(2.0, 3.0, v),
            Dom::U,
            &[E3, E6],
        ),
        row(
            "betaincinv(2,3)",
            |v| special::betaincinv(2.0, 3.0, v),
            Dom::U,
            &[E5],
        ),
        row("polygamma(2)", |v| special::polygamma(2, v), Dom::X, &[E5]),
        row(
            "hyp1f1(1.5,2.5)",
            |v| special::hyp1f1(1.5, 2.5, v),
            Dom::X,
            &[E5],
        ),
        row(
            "hyp2f1(1.5,2.5,3.5)",
            |v| special::hyp2f1(1.5, 2.5, 3.5, v),
            Dom::U,
            &[E5],
        ),
        row(
            "voigt_profile(1,0.5)",
            |v| special::voigt_profile(v, 1.0, 0.5),
            Dom::X,
            &[E5],
        ),
        row("stdtr(5)", |v| special::stdtr(5.0, v), Dom::X, &[E5]),
        row("expn(2)", |v| special::expn(2, v), Dom::X, &[E5]),
        row("beta(2.5)", |v| special::beta(2.5, v), Dom::X, &[E5]),
    ];
    for (name, f, d, sizes) in table {
        for &n in sizes {
            let x = dom(n, d);
            add(cases, format!("special.{name} {}", tag(n)), move || {
                black_box(x.iter().map(|&v| f(v)).sum::<f64>());
            });
        }
    }
    for n in [100, 1000] {
        add(cases, format!("special.roots_legendre {n}"), move || {
            black_box(special::roots_legendre(n).unwrap());
        });
    }
    for n in [100, 500] {
        add(cases, format!("special.roots_hermite {n}"), move || {
            black_box(special::roots_hermite(n).unwrap());
        });
        add(cases, format!("special.roots_laguerre {n}"), move || {
            black_box(special::roots_laguerre(n).unwrap());
        });
    }
    add(cases, "special.roots_jacobi 200".to_string(), || {
        black_box(special::roots_jacobi(200, 0.5, -0.5).unwrap());
    });
    add(cases, "special.jn_zeros 200".to_string(), || {
        black_box(special::jn_zeros(0, 200));
    });
    for n in [E5, E6] {
        let x = samp(n, 0.0);
        add(cases, format!("special.logsumexp {}", tag(n)), move || {
            black_box(special::logsumexp(&x));
        });
        let x = samp(n, 0.0);
        add(cases, format!("special.softmax {}", tag(n)), move || {
            black_box(special::softmax(&x));
        });
    }
    let x = samp(E5, 0.0);
    add(cases, "special.log_softmax 1e5".to_string(), move || {
        black_box(special::log_softmax(&x));
    });
}

macro_rules! frozen {
    ($cases:expr, $name:literal, $n:expr, $dom:expr, $dist:expr, $method:ident) => {{
        let x = dom($n, $dom);
        let d = Frozen::new($dist, 0.0, 1.0);
        add(
            $cases,
            format!(concat!("stats.", $name, " {}"), tag($n)),
            move || {
                black_box(x.iter().map(|&v| d.$method(v)).sum::<f64>());
            },
        );
    }};
}

fn stats_cases(cases: &mut Vec<Case>) {
    use sci_rs::stats as st;
    frozen!(cases, "norm.cdf", E3, Dom::C, Norm, cdf);
    frozen!(cases, "norm.cdf", E6, Dom::C, Norm, cdf);
    frozen!(cases, "norm.pdf", E5, Dom::C, Norm, pdf);
    frozen!(cases, "norm.logpdf", E5, Dom::C, Norm, logpdf);
    frozen!(cases, "norm.ppf", E5, Dom::U, Norm, ppf);
    frozen!(cases, "norm.sf", E5, Dom::C, Norm, sf);
    frozen!(cases, "t.pdf(5)", E5, Dom::C, st::StudentT { df: 5.0 }, pdf);
    frozen!(cases, "t.cdf(5)", E5, Dom::C, st::StudentT { df: 5.0 }, cdf);
    frozen!(cases, "t.ppf(5)", E5, Dom::U, st::StudentT { df: 5.0 }, ppf);
    frozen!(
        cases,
        "gamma.pdf(2.5)",
        E5,
        Dom::X,
        st::Gamma { a: 2.5 },
        pdf
    );
    frozen!(
        cases,
        "gamma.cdf(2.5)",
        E5,
        Dom::X,
        st::Gamma { a: 2.5 },
        cdf
    );
    frozen!(
        cases,
        "gamma.ppf(2.5)",
        E5,
        Dom::U,
        st::Gamma { a: 2.5 },
        ppf
    );
    frozen!(
        cases,
        "beta.cdf(2,3)",
        E5,
        Dom::U,
        st::Beta { a: 2.0, b: 3.0 },
        cdf
    );
    frozen!(
        cases,
        "beta.ppf(2,3)",
        E5,
        Dom::U,
        st::Beta { a: 2.0, b: 3.0 },
        ppf
    );
    frozen!(cases, "chi2.cdf(4)", E5, Dom::X, st::Chi2 { df: 4.0 }, cdf);
    frozen!(cases, "chi2.ppf(4)", E5, Dom::U, st::Chi2 { df: 4.0 }, ppf);
    frozen!(
        cases,
        "f.cdf(4,6)",
        E5,
        Dom::X,
        st::FDist { dfn: 4.0, dfd: 6.0 },
        cdf
    );
    frozen!(
        cases,
        "lognorm.cdf(0.5)",
        E5,
        Dom::X,
        st::Lognorm { s: 0.5 },
        cdf
    );
    frozen!(
        cases,
        "weibull_min.cdf(1.5)",
        E5,
        Dom::X,
        st::WeibullMin { c: 1.5 },
        cdf
    );
    frozen!(cases, "expon.ppf", E5, Dom::U, st::Expon, ppf);
    frozen!(cases, "logistic.cdf", E5, Dom::C, st::Logistic, cdf);
    frozen!(cases, "laplace.pdf", E5, Dom::C, st::Laplace, pdf);

    // descriptive statistics
    macro_rules! desc {
        ($name:literal, $n:expr, $data:expr, |$a:ident| $e:expr) => {{
            let $a = $data;
            add(
                cases,
                format!(concat!("stats.", $name, " {}"), tag($n)),
                move || {
                    black_box($e);
                },
            );
        }};
    }
    desc!("skew", E5, samp(E5, 0.0), |a| st::skew(&a, true));
    desc!("skew", E6, samp(E6, 0.0), |a| st::skew(&a, true));
    desc!("kurtosis", E5, samp(E5, 0.0), |a| st::kurtosis(
        &a, true, true
    ));
    desc!("zscore", E5, samp(E5, 0.0), |a| st::zscore(&a, 0));
    desc!("zscore", E6, samp(E6, 0.0), |a| st::zscore(&a, 0));
    desc!("rankdata", E5, samp(E5, 0.0), |a| st::rankdata(
        &a,
        st::RankMethod::Average
    ));
    desc!("iqr", E5, samp(E5, 0.0), |a| st::iqr(&a, (25.0, 75.0), 1.0));
    desc!("median_abs_deviation", E5, samp(E5, 0.0), |a| {
        st::median_abs_deviation(&a, 1.0)
    });
    desc!("gmean", E5, pos(E5, 0.0), |a| st::gmean(&a));
    desc!("hmean", E5, pos(E5, 0.0), |a| st::hmean(&a));
    desc!("trim_mean", E5, samp(E5, 0.0), |a| st::trim_mean(&a, 0.1)
        .unwrap());
    desc!("sem", E5, samp(E5, 0.0), |a| st::sem(&a, 1));
    desc!("variation", E5, pos(E5, 0.0), |a| st::variation(&a, 0));
    desc!("describe", E5, samp(E5, 0.0), |a| st::describe(&a, 1, true)
        .unwrap());

    // hypothesis tests
    macro_rules! test2 {
        ($name:literal, $n:expr, |$a:ident, $b:ident| $e:expr) => {{
            let $a = samp($n, 0.0);
            let $b = samp($n, 1.3);
            add(
                cases,
                format!(concat!("stats.", $name, " {}"), tag($n)),
                move || {
                    black_box($e);
                },
            );
        }};
    }
    let two = st::Alternative::TwoSided;
    test2!("ttest_ind", E5, |a, b| st::ttest_ind(&a, &b, true, two)
        .unwrap());
    test2!("ttest_ind welch", E5, |a, b| st::ttest_ind(
        &a, &b, false, two
    )
    .unwrap());
    test2!("ttest_rel", E5, |a, b| st::ttest_rel(&a, &b, two).unwrap());
    test2!("ttest_1samp", E5, |a, b| {
        let _ = &b;
        st::ttest_1samp(&a, 0.1, two).unwrap()
    });
    test2!("mannwhitneyu", E5, |a, b| st::mannwhitneyu(
        &a, &b, two, true
    )
    .unwrap());
    test2!("wilcoxon", E3, |a, b| st::wilcoxon(
        &a,
        Some(&b),
        two,
        false,
        st::WilcoxonMethod::Auto
    )
    .unwrap());
    test2!("ks_2samp", E5, |a, b| st::ks_2samp(
        &a,
        &b,
        st::KsMethod::Auto
    )
    .unwrap());
    test2!("ks_1samp", E5, |a, b| {
        let _ = &b;
        let d = Frozen::new(Norm, 0.0, 1.0);
        st::ks_1samp(&a, |v| d.cdf(v), st::KsMethod::Auto).unwrap()
    });
    test2!("pearsonr", E5, |a, b| st::pearsonr(&a, &b).unwrap());
    test2!("spearmanr", E5, |a, b| st::spearmanr(&a, &b).unwrap());
    test2!("kendalltau", 2000, |a, b| st::kendalltau(&a, &b).unwrap());
    test2!("linregress", E5, |a, b| st::linregress(&a, &b).unwrap());
    test2!("mood", E4, |a, b| st::mood(&a, &b).unwrap());
    test2!("ranksums", E5, |a, b| st::ranksums(&a, &b).unwrap());
    test2!("wasserstein_distance", E5, |a, b| st::wasserstein_distance(
        &a, &b
    )
    .unwrap());
    test2!("energy_distance", E5, |a, b| st::energy_distance(&a, &b)
        .unwrap());
    test2!("theilslopes", E3, |a, b| {
        let _ = &b;
        st::theilslopes(&a, None, 0.95).unwrap()
    });
    test2!("siegelslopes", E3, |a, b| {
        let _ = &b;
        st::siegelslopes(&a, None).unwrap()
    });
    macro_rules! test1 {
        ($name:literal, $n:expr, $data:expr, |$a:ident| $e:expr) => {{
            let $a = $data;
            add(
                cases,
                format!(concat!("stats.", $name, " {}"), tag($n)),
                move || {
                    black_box($e);
                },
            );
        }};
    }
    test1!("shapiro", E3, samp(E3, 0.0), |a| st::shapiro(&a).unwrap());
    test1!("shapiro", 4000, samp(4000, 0.0), |a| st::shapiro(&a)
        .unwrap());
    test1!("normaltest", E5, samp(E5, 0.0), |a| st::normaltest(&a)
        .unwrap());
    test1!("jarque_bera", E5, samp(E5, 0.0), |a| st::jarque_bera(&a)
        .unwrap());
    test1!("boxcox", E4, pos(E4, 0.0), |a| st::boxcox(&a).unwrap());
    test1!("yeojohnson", E4, samp(E4, 0.0), |a| st::yeojohnson(&a)
        .unwrap());
    test1!("sigmaclip", E5, samp(E5, 0.0), |a| st::sigmaclip(
        &a, 4.0, 4.0
    )
    .unwrap());
    test1!("ecdf", E5, samp(E5, 0.0), |a| st::ecdf(&a).unwrap());
    {
        let (a, b, c) = (samp(E4, 0.0), samp(E4, 1.3), samp(E4, 2.6));
        let (a2, b2, c2) = (a.clone(), b.clone(), c.clone());
        let (a3, b3, c3) = (a.clone(), b.clone(), c.clone());
        let (a4, b4, c4) = (a.clone(), b.clone(), c.clone());
        add(cases, "stats.kruskal 1e4".to_string(), move || {
            black_box(st::kruskal(&[&a, &b, &c]).unwrap());
        });
        add(cases, "stats.f_oneway 1e4".to_string(), move || {
            black_box(st::f_oneway(&[&a2, &b2, &c2]).unwrap());
        });
        add(cases, "stats.bartlett 1e4".to_string(), move || {
            black_box(st::bartlett(&[&a3, &b3, &c3]).unwrap());
        });
        add(cases, "stats.levene 1e4".to_string(), move || {
            black_box(st::levene(&[&a4, &b4, &c4], st::LeveneCenter::Median).unwrap());
        });
        let (a, b, c) = (samp(E3, 0.0), samp(E3, 1.3), samp(E3, 2.6));
        add(cases, "stats.tukey_hsd 1e3".to_string(), move || {
            black_box(st::tukey_hsd(&[&a, &b, &c]).unwrap());
        });
    }
    {
        let x = samp(E5, 0.0);
        let v = samp(E5, 1.3);
        add(cases, "stats.binned_statistic 1e5".to_string(), move || {
            black_box(st::binned_statistic(&x, &v, st::BinStat::Mean, 20).unwrap());
        });
    }
    {
        let data = vec![samp(E3, 0.0)];
        let q = vec![lin(E3).iter().map(|v| v / 5.0 - 1.0).collect::<Vec<f64>>()];
        add(cases, "stats.gaussian_kde 1000".to_string(), move || {
            let k = st::GaussianKde::new(&data, None, st::Bandwidth::Scott).unwrap();
            black_box(k.evaluate(&q).unwrap());
        });
        let data = vec![samp(500, 0.0), samp(500, 1.3)];
        let q = vec![
            lin(500).iter().map(|v| v / 5.0 - 1.0).collect::<Vec<f64>>(),
            lin(500).iter().map(|v| v / 8.0 - 0.5).collect::<Vec<f64>>(),
        ];
        add(cases, "stats.gaussian_kde 500x2".to_string(), move || {
            let k = st::GaussianKde::new(&data, None, st::Bandwidth::Scott).unwrap();
            black_box(k.evaluate(&q).unwrap());
        });
    }
}

fn linalg_cases(cases: &mut Vec<Case>) {
    use sci_rs::linalg::{self as la, AssumeA, PolarSide, QrMode};
    for n in [50, 200, 500] {
        let (a, b) = (mat(n), rhs(n));
        add(cases, format!("linalg.solve {n}"), move || {
            black_box(la::solve(&a, &b, AssumeA::General, false, false).unwrap());
        });
        let a = mat(n);
        add(cases, format!("linalg.inv {n}"), move || {
            black_box(la::inv(&a).unwrap());
        });
    }
    for n in [200, 500] {
        let (a, b) = (spd(n), rhs(n));
        add(cases, format!("linalg.solve pos {n}"), move || {
            black_box(la::solve(&a, &b, AssumeA::PositiveDefinite, false, false).unwrap());
        });
        let a = mat(n);
        add(cases, format!("linalg.det {n}"), move || {
            black_box(la::det(&a).unwrap());
        });
        let a = mat(n);
        add(cases, format!("linalg.lu_factor {n}"), move || {
            black_box(la::lu_factor(&a).unwrap());
        });
        let a = spd(n);
        add(cases, format!("linalg.cholesky {n}"), move || {
            black_box(la::cholesky(&a, false).unwrap());
        });
        let a = mat(n);
        add(cases, format!("linalg.qr {n}"), move || {
            black_box(la::qr(&a, QrMode::Economic).unwrap());
        });
        let a = mat(n);
        add(cases, format!("linalg.svdvals {n}"), move || {
            black_box(la::svdvals(&a).unwrap());
        });
        let a = spd(n);
        add(cases, format!("linalg.eigh {n}"), move || {
            black_box(la::eigh(&a, true).unwrap());
        });
        let a = spd(n);
        add(cases, format!("linalg.eigvalsh {n}"), move || {
            black_box(la::eigvalsh(&a, true).unwrap());
        });
        let (a, b) = (mat(n), rhs(n));
        let _ = &b;
        add(cases, format!("linalg.norm {n}"), move || {
            black_box(la::norm(&a, None).unwrap());
        });
    }
    for n in [50, 200, 500] {
        let a = mat(n);
        add(cases, format!("linalg.svd {n}"), move || {
            black_box(la::svd(&a, true, true).unwrap());
        });
    }
    for n in [50, 200] {
        let a = mat(n);
        add(cases, format!("linalg.eig {n}"), move || {
            black_box(la::eig(&a).unwrap());
        });
    }
    {
        let a = mat(200);
        add(cases, "linalg.eigvals 200".to_string(), move || {
            black_box(la::eigvals(&a).unwrap());
        });
        let a = mat(200);
        add(cases, "linalg.pinv 200".to_string(), move || {
            black_box(la::pinv(&a, None, None).unwrap());
        });
        let a = mat(200);
        add(cases, "linalg.null_space 200".to_string(), move || {
            black_box(la::null_space(&a, None).unwrap());
        });
        let a = mat(200);
        add(cases, "linalg.schur 200".to_string(), move || {
            black_box(la::schur(&a).unwrap());
        });
        let a = mat(200);
        add(cases, "linalg.hessenberg 200".to_string(), move || {
            black_box(la::hessenberg(&a, true).unwrap());
        });
        let a = mat(200);
        add(cases, "linalg.polar 200".to_string(), move || {
            black_box(la::polar(&a, PolarSide::Right).unwrap());
        });
        let (a, b) = (tall(400, 200), rhs(400));
        add(cases, "linalg.lstsq 400x200".to_string(), move || {
            black_box(la::lstsq(&a, &b, None).unwrap());
        });
        let (a, b) = (mat(500), rhs(500));
        add(
            cases,
            "linalg.solve_triangular 500".to_string(),
            move || {
                black_box(la::solve_triangular(&a, &b, 0, true, false).unwrap());
            },
        );
    }
    for n in [100, 200] {
        let a = mat(n);
        add(cases, format!("linalg.sqrtm {n}"), move || {
            black_box(la::sqrtm(&a).unwrap());
        });
    }
    {
        let a = mat(100);
        add(cases, "linalg.logm 100".to_string(), move || {
            black_box(la::logm(&a).unwrap());
        });
        let a = mat(50);
        add(cases, "linalg.expm 50".to_string(), move || {
            black_box(la::expm(&a).unwrap());
        });
        let a = mat(500);
        add(cases, "linalg.expm 500".to_string(), move || {
            black_box(la::expm(&a).unwrap());
        });
        let a = mat(100);
        add(cases, "linalg.sinm 100".to_string(), move || {
            black_box(la::sinm(&a).unwrap());
        });
        let (a, b, q) = (mat(100), mat(100), spd(100));
        add(cases, "linalg.solve_sylvester 100".to_string(), move || {
            black_box(la::solve_sylvester(&a, &b, &q).unwrap());
        });
        let (a, q) = (mat(100), spd(100));
        add(
            cases,
            "linalg.solve_continuous_lyapunov 100".to_string(),
            move || {
                black_box(la::solve_continuous_lyapunov(&a, &q).unwrap());
            },
        );
        let a = NdArray::from_fn(&[100, 100], |ix| {
            if ix[0] == ix[1] {
                0.5
            } else {
                base(ix[0], ix[1]) / 200.0
            }
        });
        let q = spd(100);
        add(
            cases,
            "linalg.solve_discrete_lyapunov 100".to_string(),
            move || {
                black_box(la::solve_discrete_lyapunov(&a, &q, la::LyapunovMethod::Auto).unwrap());
            },
        );
    }
    for n in [E3, 5000] {
        let c = NdArray::from_values(
            (0..n)
                .map(|i| {
                    if i == 0 {
                        4.0
                    } else {
                        1.0 / ((1 + i) * (1 + i)) as f64
                    }
                })
                .collect(),
        );
        let b = rhs(n);
        add(cases, format!("linalg.solve_toeplitz {n}"), move || {
            black_box(la::solve_toeplitz(&c, None, &b).unwrap());
        });
    }
    for n in [E3, E5] {
        let mut ab = vec![-1.0; 3 * n];
        for v in &mut ab[n..2 * n] {
            *v = 4.0;
        }
        let ab = NdArray::from_vec(ab, &[3, n]).unwrap();
        let b = rhs(n);
        add(
            cases,
            format!("linalg.solve_banded {}", tag(n)),
            move || {
                black_box(la::solve_banded((1, 1), &ab, &b).unwrap());
            },
        );
    }
}

fn fft_cases(cases: &mut Vec<Case>) {
    use num_rs::fft::Norm;
    use sci_rs::fft as f;
    for n in [E3, 10_007, E5, E6] {
        let y = NdArray::from_values(signal(n));
        add(cases, format!("fft.fft {}", tag(n)), move || {
            black_box(f::fft(&y, None, -1, Norm::Backward).unwrap());
        });
    }
    for n in [E3, E5, E6] {
        let y = NdArray::from_values(signal(n));
        add(cases, format!("fft.rfft {}", tag(n)), move || {
            black_box(f::rfft(&y, None, -1, Norm::Backward).unwrap());
        });
    }
    {
        let y = NdArray::from_values(signal(E5));
        let spec = f::fft(&y, None, -1, Norm::Backward).unwrap();
        add(cases, "fft.ifft 1e5".to_string(), move || {
            black_box(f::ifft(&spec, None, -1, Norm::Backward).unwrap());
        });
        let spec = f::rfft(&y, None, -1, Norm::Backward).unwrap();
        add(cases, "fft.irfft 1e5".to_string(), move || {
            black_box(f::irfft(&spec, None, -1, Norm::Backward).unwrap());
        });
    }
    for n in [256, 512, 1024] {
        let img = NdArray::from_vec(signal(n * n), &[n, n]).unwrap();
        let img2 = img.copy();
        add(cases, format!("fft.fft2 {n}x{n}"), move || {
            black_box(f::fft2(&img, None, None, Norm::Backward).unwrap());
        });
        add(cases, format!("fft.rfft2 {n}x{n}"), move || {
            black_box(f::rfft2(&img2, None, None, Norm::Backward).unwrap());
        });
    }
    {
        let v = NdArray::from_vec(signal(64 * 64 * 64), &[64, 64, 64]).unwrap();
        add(cases, "fft.fftn 64x64x64".to_string(), move || {
            black_box(f::fftn(&v, None, None, Norm::Backward).unwrap());
        });
    }
    for (ty, n) in [(2, E3), (2, E6), (1, E5), (3, E5), (4, E5)] {
        let y = NdArray::from_values(signal(n));
        add(cases, format!("fft.dct type{ty} {}", tag(n)), move || {
            black_box(f::dct(&y, ty, -1, Norm::Backward).unwrap());
        });
    }
    {
        let y = NdArray::from_values(signal(E5));
        add(cases, "fft.dst type2 1e5".to_string(), move || {
            black_box(f::dst(&y, 2, -1, Norm::Backward).unwrap());
        });
        let y = NdArray::from_values(signal(E5));
        add(cases, "fft.idct type2 1e5".to_string(), move || {
            black_box(f::idct(&y, 2, -1, Norm::Backward).unwrap());
        });
        let img = NdArray::from_vec(signal(512 * 512), &[512, 512]).unwrap();
        add(cases, "fft.dctn 512x512".to_string(), move || {
            black_box(f::dctn(&img, 2, None, Norm::Backward).unwrap());
        });
        let y = signal(E4);
        add(cases, "fft.fht 1e4".to_string(), move || {
            black_box(f::fht(&y, 0.01, 0.5, 0.0, 0.0).unwrap());
        });
    }
}

fn fftpack_cases(cases: &mut Vec<Case>) {
    use num_rs::fft::Norm;
    use sci_rs::fftpack as fp;
    let tau = std::f64::consts::TAU;
    for n in [E5, E6] {
        let y = signal(n);
        add(cases, format!("fftpack.rfft {}", tag(n)), move || {
            black_box(fp::rfft(&y).unwrap());
        });
    }
    {
        let y = signal(E5);
        let spec = fp::rfft(&y).unwrap();
        add(cases, "fftpack.irfft 1e5".to_string(), move || {
            black_box(fp::irfft(&spec).unwrap());
        });
        let y = NdArray::from_values(signal(E5));
        add(cases, "fftpack.fft 1e5".to_string(), move || {
            black_box(fp::fft(&y, None, -1, Norm::Backward).unwrap());
        });
        let y = NdArray::from_values(signal(E5));
        add(cases, "fftpack.dct 1e5".to_string(), move || {
            black_box(fp::dct(&y, 2, -1, Norm::Backward).unwrap());
        });
        let y = NdArray::from_values(signal(E5));
        add(cases, "fftpack.dst 1e5".to_string(), move || {
            black_box(fp::dst(&y, 2, -1, Norm::Backward).unwrap());
        });
        let y = signal(E5);
        add(cases, "fftpack.diff 1e5".to_string(), move || {
            black_box(fp::diff(&y, 1, tau).unwrap());
        });
        let y = signal(E5);
        add(cases, "fftpack.hilbert 1e5".to_string(), move || {
            black_box(fp::hilbert(&y).unwrap());
        });
        let y = signal(E5);
        add(cases, "fftpack.tilbert 1e5".to_string(), move || {
            black_box(fp::tilbert(&y, 1.0, tau).unwrap());
        });
        let y = signal(E5);
        add(cases, "fftpack.cs_diff 1e5".to_string(), move || {
            black_box(fp::cs_diff(&y, 1.0, 2.0, tau).unwrap());
        });
        let y = signal(E5);
        add(cases, "fftpack.shift 1e5".to_string(), move || {
            black_box(fp::shift(&y, 0.5, tau).unwrap());
        });
    }
}

fn differentiate_cases(cases: &mut Vec<Case>) {
    use sci_rs::differentiate as df;
    let o = df::DerivativeOptions::default();
    add(
        cases,
        "differentiate.derivative sin 1".to_string(),
        move || {
            black_box(df::derivative(|x| (x * x).sin() * x.exp(), 0.7, &o).unwrap());
        },
    );
    let o = df::DerivativeOptions::default();
    let xs = lin(E3);
    add(
        cases,
        "differentiate.derivative sin 1e3".to_string(),
        move || {
            for &x in &xs {
                black_box(df::derivative(|t| (t * t).sin() * t.exp(), x, &o).unwrap());
            }
        },
    );
    let o = df::DerivativeOptions::default();
    let x0 = vec![0.3, 0.5, 0.7, 0.9, 1.1];
    add(cases, "differentiate.jacobian 5".to_string(), move || {
        black_box(
            df::jacobian(
                |x| {
                    let s: f64 = x.iter().sum();
                    x.iter().map(|v| (v * s).sin() + v * v).collect()
                },
                &x0,
                &o,
            )
            .unwrap(),
        );
    });
    let o = df::DerivativeOptions::default();
    let x0 = vec![0.3, 0.5, 0.7, 0.9];
    add(cases, "differentiate.hessian 4".to_string(), move || {
        black_box(
            df::hessian(
                |x| {
                    x.iter()
                        .enumerate()
                        .map(|(i, v)| (v * (i + 1) as f64).sin() * x[(i + 1) % 4].exp())
                        .sum::<f64>()
                },
                &x0,
                &o,
            )
            .unwrap(),
        );
    });
}

fn integrate_cases(cases: &mut Vec<Case>) {
    use sci_rs::integrate::{self as it, Method, Spacing};
    add(cases, "integrate.quad oscillatory".to_string(), || {
        black_box(it::quad(|x| (50.0 * x).cos() * (-x).exp(), 0.0, 10.0));
    });
    add(cases, "integrate.dblquad exp".to_string(), || {
        black_box(it::dblquad(
            |y, x| (-x * y).exp() * (x + y).sin(),
            0.0,
            1.0,
            |_| 0.0,
            |x| x,
        ));
    });
    add(cases, "integrate.fixed_quad 100".to_string(), || {
        black_box(it::fixed_quad(|x| (3.0 * x).sin() * x.exp(), 0.0, 2.0, 100).unwrap());
    });
    add(cases, "integrate.quad_vec 3".to_string(), || {
        black_box(
            it::quad_vec(
                |x| vec![x.sin(), (2.0 * x).cos(), x.exp() * (-x * x).exp()],
                0.0,
                5.0,
                1e-200,
                1e-8,
                10_000,
            )
            .unwrap(),
        );
    });
    add(cases, "integrate.tanhsinh exp".to_string(), || {
        black_box(it::tanhsinh(|x| (-x * x).exp() * x.cos(), 0.0, 6.0, 1e-12, 10).unwrap());
    });
    for n in [E5, E6] {
        let y = NdArray::from_values(signal(n));
        let y2 = y.copy();
        let y3 = y.copy();
        add(
            cases,
            format!("integrate.trapezoid {}", tag(n)),
            move || {
                black_box(it::trapezoid(&y, Spacing::Dx(1e-3), -1).unwrap());
            },
        );
        add(cases, format!("integrate.simpson {}", tag(n)), move || {
            black_box(it::simpson(&y2, Spacing::Dx(1e-3), -1).unwrap());
        });
        add(
            cases,
            format!("integrate.cumulative_trapezoid {}", tag(n)),
            move || {
                black_box(it::cumulative_trapezoid(&y3, Spacing::Dx(1e-3), -1, true).unwrap());
            },
        );
    }
    {
        let y = NdArray::from_values(signal(65_537));
        add(cases, "integrate.romb 65537".to_string(), move || {
            black_box(it::romb(&y, 1e-3, -1).unwrap());
        });
    }
    let lv = |_: f64, y: &[f64]| vec![1.5 * y[0] - y[0] * y[1], -3.0 * y[1] + y[0] * y[1]];
    for (name, method, rtol, atol) in [
        ("RK23", Method::Rk23, 1e-6, 1e-8),
        ("DOP853", Method::Dop853, 1e-10, 1e-12),
    ] {
        add(cases, format!("integrate.solve_ivp {name}"), move || {
            let o = it::IvpOptions {
                method,
                rtol,
                atol,
                ..it::IvpOptions::default()
            };
            black_box(it::solve_ivp(lv, (0.0, 40.0), &[10.0, 5.0], &o).unwrap());
        });
    }
    for (name, method) in [("Radau", Method::Radau), ("BDF", Method::Bdf)] {
        add(
            cases,
            format!("integrate.solve_ivp {name} vdp"),
            move || {
                let o = it::IvpOptions {
                    method,
                    rtol: 1e-6,
                    atol: 1e-8,
                    ..it::IvpOptions::default()
                };
                black_box(
                    it::solve_ivp(
                        |_, y| vec![y[1], 20.0 * (1.0 - y[0] * y[0]) * y[1] - y[0]],
                        (0.0, 40.0),
                        &[2.0, 0.0],
                        &o,
                    )
                    .unwrap(),
                );
            },
        );
    }
    let t: Vec<f64> = (0..200).map(|i| i as f64 * 0.2).collect();
    add(cases, "integrate.odeint 200".to_string(), move || {
        black_box(
            it::odeint(
                |y, _| vec![1.5 * y[0] - y[0] * y[1], -3.0 * y[1] + y[0] * y[1]],
                &[10.0, 5.0],
                &t,
                1e-8,
                1e-10,
                false,
            )
            .unwrap(),
        );
    });
}

fn signal_cases(cases: &mut Vec<Case>) {
    use sci_rs::signal::{
        self as s, BandType, Boundary, FilterType, Mode, Scaling, SegmentDetrend, SpectralOptions,
        Window, Wn,
    };
    let b = vec![0.2, 0.4, 0.3, 0.1];
    let den = vec![1.0, -0.5, 0.2];
    let sos = s::iirfilter_sos(
        8,
        Wn::One(0.3),
        BandType::Lowpass,
        false,
        FilterType::Butter,
        None,
    )
    .unwrap();
    for n in [E3, E5] {
        let (a, b, d) = (signal(n), b.clone(), den.clone());
        add(cases, format!("signal.lfilter {}", tag(n)), move || {
            black_box(s::lfilter(&b, &d, &a, None).unwrap());
        });
    }
    {
        let (a, b2, d) = (signal(E5), b.clone(), den.clone());
        add(cases, "signal.filtfilt 1e5".to_string(), move || {
            black_box(s::filtfilt(&b2, &d, &a, None).unwrap());
        });
        let (a, so) = (signal(E5), sos.clone());
        add(cases, "signal.sosfilt 1e5".to_string(), move || {
            black_box(s::sosfilt(&so, &a, None).unwrap());
        });
        let (a, so) = (signal(E5), sos.clone());
        add(cases, "signal.sosfiltfilt 1e5".to_string(), move || {
            black_box(s::sosfiltfilt(&so, &a, None).unwrap());
        });
    }
    {
        let (a, k) = (signal(E4), signal(100));
        let (a2, k2) = (a.clone(), k.clone());
        add(cases, "signal.convolve 1e4x1e2".to_string(), move || {
            black_box(s::convolve(&a, &k, Mode::Full).unwrap());
        });
        add(cases, "signal.correlate 1e4x1e2".to_string(), move || {
            black_box(s::correlate(&a2, &k2, Mode::Full).unwrap());
        });
        let (a, k) = (signal(E3), signal(100));
        add(cases, "signal.fftconvolve 1e3x1e2".to_string(), move || {
            black_box(s::fftconvolve(&a, &k, Mode::Full).unwrap());
        });
        let (a, k) = (signal(E6), signal(E3));
        add(cases, "signal.oaconvolve 1e6x1e3".to_string(), move || {
            black_box(s::oaconvolve(&a, &k, Mode::Full).unwrap());
        });
    }
    for n in [128, 512] {
        let img: Vec<Vec<f64>> = hashed(n * n).chunks(n).map(<[f64]>::to_vec).collect();
        let k: Vec<Vec<f64>> = (0..5)
            .map(|i| {
                (0..5)
                    .map(|j| 1.0 + ((i * 5 + j) % 5) as f64 * 0.25)
                    .collect()
            })
            .collect();
        add(cases, format!("signal.convolve2d {n}x{n}"), move || {
            black_box(s::convolve2d(&img, &k, Mode::Full, Boundary::Fill, 0.0).unwrap());
        });
    }
    {
        let img: Vec<Vec<f64>> = hashed(256 * 256).chunks(256).map(<[f64]>::to_vec).collect();
        add(cases, "signal.medfilt2d 256x256".to_string(), move || {
            black_box(s::medfilt2d(&img, (5, 5)).unwrap());
        });
        let a = signal(E5);
        add(cases, "signal.medfilt 1e5".to_string(), move || {
            black_box(s::medfilt(&a, 11).unwrap());
        });
        let a = signal(E5);
        add(cases, "signal.savgol_filter 1e5".to_string(), move || {
            black_box(s::savgol_filter(&a, 21, 3, 0, 1.0, s::SavgolMode::Interp, 0.0).unwrap());
        });
        let a = signal(E4);
        add(cases, "signal.wiener 1e4".to_string(), move || {
            black_box(s::wiener(&a, 11, None).unwrap());
        });
        let a = signal(E5);
        add(cases, "signal.detrend 1e5".to_string(), move || {
            black_box(s::detrend(&a, s::Trend::Linear).unwrap());
        });
        let a = signal(E5);
        add(cases, "signal.hilbert 1e5".to_string(), move || {
            black_box(s::hilbert(&a).unwrap());
        });
        let a = signal(E5);
        add(cases, "signal.resample 1e5".to_string(), move || {
            black_box(s::resample(&a, 50_000).unwrap());
        });
        let a = signal(E4);
        add(cases, "signal.resample_poly 1e4".to_string(), move || {
            black_box(s::resample_poly(&a, 3, 2).unwrap());
        });
        let a = signal(E5);
        add(cases, "signal.decimate 1e5".to_string(), move || {
            black_box(s::decimate(&a, 4).unwrap());
        });
        let (a, h) = (signal(E4), signal(31));
        add(cases, "signal.upfirdn 1e4".to_string(), move || {
            black_box(s::upfirdn(&h, &a, 3, 2).unwrap());
        });
    }
    for n in [101, 1001] {
        add(cases, format!("signal.firwin {n}"), move || {
            black_box(s::firwin(n, &[0.3], Window::Hamming, true, true, None).unwrap());
        });
    }
    add(cases, "signal.remez 101".to_string(), || {
        black_box(
            s::remez(
                101,
                &[0.0, 0.2, 0.3, 0.5],
                &[1.0, 0.0],
                None,
                s::RemezType::Bandpass,
                25,
                16,
                None,
            )
            .unwrap(),
        );
    });
    for (name, ft) in [
        ("cheby1", FilterType::Cheby1(1.0)),
        ("cheby2", FilterType::Cheby2(40.0)),
        ("ellip", FilterType::Ellip(1.0, 40.0)),
        ("bessel", FilterType::Bessel(s::BesselNorm::Phase)),
    ] {
        add(cases, format!("signal.{name} sos order 8"), move || {
            black_box(
                s::iirfilter_sos(8, Wn::One(0.3), BandType::Lowpass, false, ft, None).unwrap(),
            );
        });
    }
    add(cases, "signal.butter ba order 8".to_string(), || {
        black_box(s::butter(8, Wn::One(0.3), BandType::Lowpass, false).unwrap());
    });
    add(
        cases,
        "signal.butter bandpass sos order 4".to_string(),
        || {
            black_box(
                s::iirfilter_sos(
                    4,
                    Wn::Two(0.2, 0.4),
                    BandType::Bandpass,
                    false,
                    FilterType::Butter,
                    None,
                )
                .unwrap(),
            );
        },
    );
    {
        let (b2, d) = (b.clone(), den.clone());
        add(cases, "signal.freqz 8192".to_string(), move || {
            black_box(s::freqz(&b2, &d, 8192, false).unwrap());
        });
        let so = sos.clone();
        add(cases, "signal.sosfreqz 8192".to_string(), move || {
            black_box(s::sosfreqz(&so, 8192, false).unwrap());
        });
    }
    let o = |nperseg: usize, noverlap: Option<usize>| SpectralOptions {
        nperseg: Some(nperseg),
        noverlap,
        ..SpectralOptions::default()
    };
    {
        let a = signal(E6);
        add(cases, "signal.welch 1e6".to_string(), move || {
            black_box(
                s::welch(
                    &a,
                    1.0,
                    Window::Hann,
                    Some(1024),
                    None,
                    None,
                    SegmentDetrend::Constant,
                    Scaling::Density,
                )
                .unwrap(),
            );
        });
        let a = signal(E5);
        add(cases, "signal.periodogram 1e5".to_string(), move || {
            black_box(
                s::periodogram(
                    &a,
                    1.0,
                    Window::Boxcar,
                    None,
                    SegmentDetrend::Constant,
                    Scaling::Density,
                )
                .unwrap(),
            );
        });
        let (a, op) = (signal(E5), o(256, Some(128)));
        add(cases, "signal.spectrogram 1e5".to_string(), move || {
            black_box(s::spectrogram(&a, &op).unwrap());
        });
        let (x, y, op) = (signal(E5), samp(E5, 1.3), o(256, None));
        let (x2, y2, op2) = (x.clone(), y.clone(), o(256, None));
        add(cases, "signal.csd 1e5".to_string(), move || {
            black_box(s::csd(&x, &y, &op).unwrap());
        });
        add(cases, "signal.coherence 1e5".to_string(), move || {
            black_box(s::coherence(&x2, &y2, &op2).unwrap());
        });
        let a = samp(E5, 0.0);
        let cond = s::PeakConditions {
            height: Some((Some(0.5), None)),
            distance: Some(5.0),
            ..s::PeakConditions::default()
        };
        add(cases, "signal.find_peaks 1e5".to_string(), move || {
            black_box(s::find_peaks(&a, &cond).unwrap());
        });
    }
}

fn ndimage_cases(cases: &mut Vec<Case>) {
    use sci_rs::ndimage::{self as n, BoundaryMode as B, InterpOptions};
    let r = B::Reflect;
    for sz in [128, 1024] {
        let img = rimage(sz);
        add(
            cases,
            format!("ndimage.gaussian_filter {sz}x{sz}"),
            move || {
                black_box(n::gaussian_filter(&img, 2.0, 0, r, 0.0, 4.0).unwrap());
            },
        );
    }
    {
        let img = rimage(1024);
        add(
            cases,
            "ndimage.uniform_filter 1024x1024".to_string(),
            move || {
                black_box(n::uniform_filter(&img, 5, r, 0.0).unwrap());
            },
        );
        let img = rimage(512);
        add(
            cases,
            "ndimage.gaussian_filter1d 512x512".to_string(),
            move || {
                black_box(n::gaussian_filter1d(&img, 3.0, -1, 0, r, 0.0, 4.0).unwrap());
            },
        );
        let img = rimage(512);
        add(
            cases,
            "ndimage.correlate1d 512x512".to_string(),
            move || {
                black_box(
                    n::correlate1d(
                        &img,
                        &[0.1, 0.2, 0.4, 0.2, 0.1, 0.05, 0.05, 0.1, 0.1],
                        -1,
                        r,
                        0.0,
                        0,
                    )
                    .unwrap(),
                );
            },
        );
        let img = rimage(512);
        add(cases, "ndimage.sobel 512x512".to_string(), move || {
            black_box(n::sobel(&img, 0, r, 0.0).unwrap());
        });
        let img = rimage(512);
        add(cases, "ndimage.laplace 512x512".to_string(), move || {
            black_box(n::laplace(&img, r, 0.0).unwrap());
        });
        let img = rimage(512);
        add(cases, "ndimage.prewitt 512x512".to_string(), move || {
            black_box(n::prewitt(&img, 1, r, 0.0).unwrap());
        });
        let img = rimage(512);
        add(
            cases,
            "ndimage.maximum_filter 512x512".to_string(),
            move || {
                black_box(n::maximum_filter(&img, &[5, 5], r, 0.0).unwrap());
            },
        );
        let img = rimage(512);
        add(
            cases,
            "ndimage.minimum_filter 512x512".to_string(),
            move || {
                black_box(n::minimum_filter(&img, &[5, 5], r, 0.0).unwrap());
            },
        );
    }
    for (sz, k) in [(128, 3), (512, 3), (256, 5)] {
        let img = rimage(sz);
        add(
            cases,
            format!("ndimage.median_filter {sz}x{sz} k{k}"),
            move || {
                black_box(n::median_filter(&img, &[k, k], r, 0.0).unwrap());
            },
        );
    }
    {
        let img = rimage(256);
        add(
            cases,
            "ndimage.rank_filter 256x256".to_string(),
            move || {
                black_box(n::rank_filter(&img, 12, &[5, 5], r, 0.0).unwrap());
            },
        );
        let img = rimage(256);
        add(
            cases,
            "ndimage.percentile_filter 256x256".to_string(),
            move || {
                black_box(n::percentile_filter(&img, 30.0, &[5, 5], r, 0.0).unwrap());
            },
        );
        let img = rimage(256);
        add(
            cases,
            "ndimage.gaussian_laplace 256x256".to_string(),
            move || {
                black_box(n::gaussian_laplace(&img, 2.0, r, 0.0, 4.0).unwrap());
            },
        );
        let img = rimage(256);
        add(
            cases,
            "ndimage.gaussian_gradient_magnitude 256x256".to_string(),
            move || {
                black_box(n::gaussian_gradient_magnitude(&img, 2.0, r, 0.0, 4.0).unwrap());
            },
        );
        let (img, w) = (rimage(256), kernel2d(5));
        let (img2, w2) = (img.copy(), w.copy());
        add(cases, "ndimage.convolve 256x256".to_string(), move || {
            black_box(n::convolve(&img, &w, r, 0.0).unwrap());
        });
        add(cases, "ndimage.correlate 256x256".to_string(), move || {
            black_box(n::correlate(&img2, &w2, r, 0.0).unwrap());
        });
        let img = rimage(256);
        add(
            cases,
            "ndimage.grey_erosion 256x256".to_string(),
            move || {
                black_box(n::grey_erosion(&img, &[5, 5], r, 0.0).unwrap());
            },
        );
        let img = rimage(256);
        add(
            cases,
            "ndimage.grey_opening 256x256".to_string(),
            move || {
                black_box(n::grey_opening(&img, &[5, 5], r, 0.0).unwrap());
            },
        );
        let img = rimage(256);
        add(
            cases,
            "ndimage.morphological_gradient 256x256".to_string(),
            move || {
                black_box(n::morphological_gradient(&img, &[3, 3], r, 0.0).unwrap());
            },
        );
        let img = rimage(256);
        add(
            cases,
            "ndimage.white_tophat 256x256".to_string(),
            move || {
                black_box(n::white_tophat(&img, &[5, 5], r, 0.0).unwrap());
            },
        );
    }
    {
        let o = InterpOptions::default();
        let img = rimage(128);
        add(cases, "ndimage.zoom 128x128 x2".to_string(), move || {
            black_box(n::zoom(&img, &[2.0, 2.0], &o, false).unwrap());
        });
        let o1 = InterpOptions {
            order: 1,
            ..InterpOptions::default()
        };
        let img = rimage(256);
        add(
            cases,
            "ndimage.zoom order1 256x256 x2".to_string(),
            move || {
                black_box(n::zoom(&img, &[2.0, 2.0], &o1, false).unwrap());
            },
        );
        let img = rimage(128);
        add(cases, "ndimage.rotate 128x128".to_string(), move || {
            black_box(n::rotate(&img, 15.0, true, &InterpOptions::default()).unwrap());
        });
        let img = rimage(256);
        add(cases, "ndimage.shift 256x256".to_string(), move || {
            black_box(n::shift(&img, &[2.5, -1.5], &InterpOptions::default()).unwrap());
        });
        let img = rimage(256);
        add(
            cases,
            "ndimage.affine_transform 256x256".to_string(),
            move || {
                black_box(
                    n::affine_transform(
                        &img,
                        &[vec![0.9, 0.1], vec![-0.1, 0.9]],
                        &[1.0, 2.0],
                        None,
                        &InterpOptions::default(),
                    )
                    .unwrap(),
                );
            },
        );
        let img = rimage(256);
        add(
            cases,
            "ndimage.spline_filter 256x256".to_string(),
            move || {
                black_box(n::spline_filter(&img, 3, B::Mirror).unwrap());
            },
        );
        let img = rimage(128);
        let m = 20_000usize;
        let mut c = vec![0.0; 2 * m];
        for k in 0..m {
            c[k] = ((k * 37) % 997) as f64 / 997.0 * 127.0;
            c[m + k] = ((k * 91) % 991) as f64 / 991.0 * 127.0;
        }
        let coords = NdArray::from_vec(c, &[2, m]).unwrap();
        add(
            cases,
            "ndimage.map_coordinates 128x128 2e4".to_string(),
            move || {
                black_box(n::map_coordinates(&img, &coords, &InterpOptions::default()).unwrap());
            },
        );
    }
    {
        let bin = binary_image(512);
        let b2 = bin.copy();
        let b3 = bin.copy();
        let b4 = bin.copy();
        add(cases, "ndimage.label 512x512".to_string(), move || {
            black_box(n::label(&bin, 1).unwrap());
        });
        add(
            cases,
            "ndimage.binary_erosion 512x512".to_string(),
            move || {
                black_box(n::binary_erosion(&b2, 1).unwrap());
            },
        );
        add(
            cases,
            "ndimage.binary_dilation 512x512".to_string(),
            move || {
                black_box(n::binary_dilation(&b3, 1).unwrap());
            },
        );
        add(
            cases,
            "ndimage.binary_opening 512x512".to_string(),
            move || {
                black_box(n::binary_opening(&b4, 1).unwrap());
            },
        );
        let bin = binary_image(256);
        let b_edt = binary_image(128);
        add(
            cases,
            "ndimage.binary_fill_holes 256x256".to_string(),
            move || {
                black_box(n::binary_fill_holes(&bin).unwrap());
            },
        );
        add(
            cases,
            "ndimage.distance_transform_edt 128x128".to_string(),
            move || {
                black_box(n::distance_transform_edt(&b_edt).unwrap());
            },
        );
        let img = rimage(256);
        let bin = binary_image(256);
        let (lab, count) = n::label(&bin, 1).unwrap();
        let idx: Vec<usize> = (1..=count.min(500)).collect();
        add(cases, "ndimage.sum_labels 256x256".to_string(), move || {
            black_box(n::sum_labels(&img, &lab, &idx).unwrap());
        });
    }
}

fn spatial_cases(cases: &mut Vec<Case>) {
    use sci_rs::spatial::{self as sd, ConvexHull, Delaunay, KdTree, Metric, Voronoi};
    for (name, m) in [
        ("sqeuclidean", Metric::SqEuclidean),
        ("cityblock", Metric::CityBlock),
        ("chebyshev", Metric::Chebyshev),
        ("cosine", Metric::Cosine),
        ("correlation", Metric::Correlation),
        ("minkowski3", Metric::Minkowski(3.0)),
    ] {
        let p = rpoints(1000, 10);
        add(cases, format!("spatial.pdist {name} 1000x10"), move || {
            black_box(sd::pdist(&p, &m).unwrap());
        });
    }
    {
        let p = rpoints(E3 * 2, 3);
        add(
            cases,
            "spatial.pdist euclidean 2000x3".to_string(),
            move || {
                black_box(sd::pdist(&p, &Metric::Euclidean).unwrap());
            },
        );
        let (a, b) = (rpoints(500, 3), rpoints(400, 3));
        add(
            cases,
            "spatial.cdist euclidean 500x400".to_string(),
            move || {
                black_box(sd::cdist(&a, &b, &Metric::Euclidean).unwrap());
            },
        );
        let (a, b) = (rpoints(1000, 10), rpoints(800, 10));
        add(
            cases,
            "spatial.cdist cityblock 1000x800".to_string(),
            move || {
                black_box(sd::cdist(&a, &b, &Metric::CityBlock).unwrap());
            },
        );
        let (a, b) = (rpoints(500, 3), rpoints(400, 3));
        add(
            cases,
            "spatial.distance_matrix 500x400".to_string(),
            move || {
                black_box(sd::distance_matrix(&a, &b, 2.0).unwrap());
            },
        );
        let y = sd::pdist(&rpoints(E3, 3), &Metric::Euclidean).unwrap();
        add(cases, "spatial.squareform 1000".to_string(), move || {
            black_box(sd::squareform(&y).unwrap());
        });
        let (a, b) = (
            rpoints(E3, 3),
            rpoints(E3, 3).into_iter().rev().collect::<Vec<_>>(),
        );
        add(cases, "spatial.procrustes 1000x3".to_string(), move || {
            black_box(sd::procrustes(&a, &b).unwrap());
        });
    }
    {
        let p = rpoints(E4, 3);
        add(cases, "spatial.KDTree build 1e4".to_string(), move || {
            black_box(KdTree::new(p.clone()).unwrap());
        });
        let (p, q) = (
            rpoints(E4, 3),
            rpoints(E4, 3).into_iter().rev().collect::<Vec<_>>(),
        );
        let t = KdTree::new(p).unwrap();
        add(
            cases,
            "spatial.KDTree query 1e4 of 1e4".to_string(),
            move || {
                for r in &q {
                    black_box(t.query(r, 5, 2.0, f64::INFINITY).unwrap());
                }
            },
        );
        let (p, q) = (rpoints(E4, 3), rpoints(E3, 3));
        let t = KdTree::new(p).unwrap();
        add(
            cases,
            "spatial.KDTree query_ball_point 1e3 of 1e4".to_string(),
            move || {
                for r in &q {
                    black_box(t.query_ball_point(r, 0.05, 2.0).unwrap());
                }
            },
        );
        let t = KdTree::new(rpoints(2000, 3)).unwrap();
        add(
            cases,
            "spatial.KDTree query_pairs 2000".to_string(),
            move || {
                black_box(t.query_pairs(0.05, 2.0));
            },
        );
        let t1 = KdTree::new(rpoints(2000, 3)).unwrap();
        let t2 = KdTree::new(rpoints(1500, 3).into_iter().rev().collect()).unwrap();
        add(
            cases,
            "spatial.KDTree count_neighbors 2000".to_string(),
            move || {
                black_box(t1.count_neighbors(&t2, 0.05, 2.0));
            },
        );
    }
    for n in [200, 2000] {
        let p = rpoints(n, 2);
        add(cases, format!("spatial.Delaunay {n}"), move || {
            black_box(Delaunay::new(&p).unwrap());
        });
    }
    {
        let p = rpoints(1000, 2);
        add(cases, "spatial.Voronoi 1000".to_string(), move || {
            black_box(Voronoi::new(&p).unwrap());
        });
    }
    for n in [E4, E5] {
        let p = rpoints(n, 2);
        add(cases, format!("spatial.ConvexHull {}", tag(n)), move || {
            black_box(ConvexHull::new(&p).unwrap());
        });
    }
}

fn cluster_cases(cases: &mut Vec<Case>) {
    use sci_rs::spatial::{self as sd, Metric};
    for (name, m) in [
        ("single", Linkage::Single),
        ("complete", Linkage::Complete),
        ("average", Linkage::Average),
        ("ward", Linkage::Ward),
        ("centroid", Linkage::Centroid),
    ] {
        let y = sd::pdist(&rpoints(1000, 3), &Metric::Euclidean).unwrap();
        add(cases, format!("cluster.linkage {name} 1000"), move || {
            black_box(sc::linkage(&y, m).unwrap());
        });
    }
    {
        let y = sd::pdist(&rpoints(500, 3), &Metric::Euclidean).unwrap();
        let z = sc::linkage(&y, Linkage::Average).unwrap();
        let z2 = z.clone();
        let z3 = z.clone();
        add(
            cases,
            "cluster.fcluster maxclust 500".to_string(),
            move || {
                black_box(sc::fcluster_maxclust(&z, 8));
            },
        );
        add(cases, "cluster.cophenet 500".to_string(), move || {
            black_box(sc::cophenet(&z2));
        });
        add(cases, "cluster.leaves_list 500".to_string(), move || {
            black_box(sc::leaves_list(&z3));
        });
        let y = sd::pdist(&rpoints(200, 3), &Metric::Euclidean).unwrap();
        let z = sc::linkage(&y, Linkage::Average).unwrap();
        add(
            cases,
            "cluster.optimal_leaf_ordering 200".to_string(),
            move || {
                black_box(sc::optimal_leaf_ordering(&z, &y).unwrap());
            },
        );
    }
    {
        let data = rpoints(E4, 3);
        let guess: Vec<Vec<f64>> = data[..8].to_vec();
        let (d2, g2) = (data.clone(), guess.clone());
        add(cases, "cluster.kmeans2 1e4".to_string(), move || {
            black_box(sc::kmeans2(&data, &guess, 10).unwrap());
        });
        add(cases, "cluster.kmeans 1e4".to_string(), move || {
            black_box(sc::kmeans(&d2, &g2, 1e-5).unwrap());
        });
        let obs = rpoints(E5, 3);
        let book = rpoints(16, 3);
        add(cases, "cluster.vq 1e5".to_string(), move || {
            black_box(sc::vq(&obs, &book).unwrap());
        });
        let obs = rpoints(E5, 3);
        add(cases, "cluster.whiten 1e5".to_string(), move || {
            black_box(sc::whiten(&obs));
        });
    }
}

fn interpolate_cases(cases: &mut Vec<Case>) {
    use sci_rs::interpolate::{self as ipo, GridMethod, RbfKernel, SplineBc};
    let ramp = |n: usize| -> Vec<f64> { (0..n).map(|i| i as f64).collect() };
    let queries =
        |n: usize, hi: f64| -> Vec<f64> { (0..n).map(|i| i as f64 * (hi / n as f64)).collect() };
    {
        let (x, y) = (ramp(E5), signal(E5));
        add(
            cases,
            "interpolate.CubicSpline construct 1e5".to_string(),
            move || {
                black_box(
                    ip::cubic_spline(&x, &y, (ip::CubicBc::NotAKnot, ip::CubicBc::NotAKnot), None)
                        .unwrap(),
                );
            },
        );
        let (x, y) = (ramp(E4), signal(E4));
        let cs =
            ip::cubic_spline(&x, &y, (ip::CubicBc::NotAKnot, ip::CubicBc::NotAKnot), None).unwrap();
        let q = queries(E6, 9999.0);
        add(
            cases,
            "interpolate.CubicSpline eval 1e6".to_string(),
            move || {
                black_box(cs.eval_all(&q));
            },
        );
        let (x, y) = (ramp(E5), signal(E5));
        add(
            cases,
            "interpolate.pchip construct 1e5".to_string(),
            move || {
                black_box(ip::pchip(&x, &y, None).unwrap());
            },
        );
        let (x, y) = (ramp(E5), signal(E5));
        add(
            cases,
            "interpolate.akima construct 1e5".to_string(),
            move || {
                black_box(ip::akima(&x, &y, false, None).unwrap());
            },
        );
        let (x, y) = (ramp(1000), signal(1000));
        add(
            cases,
            "interpolate.make_interp_spline 1000".to_string(),
            move || {
                black_box(
                    ip::make_interp_spline(
                        &x,
                        &y,
                        3,
                        None,
                        (&SplineBc::NotAKnot, &SplineBc::NotAKnot),
                    )
                    .unwrap(),
                );
            },
        );
        let (x, y) = (ramp(1000), signal(1000));
        let bs =
            ip::make_interp_spline(&x, &y, 3, None, (&SplineBc::NotAKnot, &SplineBc::NotAKnot))
                .unwrap();
        let q = queries(E5, 999.0);
        add(
            cases,
            "interpolate.BSpline eval 1e5".to_string(),
            move || {
                black_box(bs.eval_all(&q));
            },
        );
        let (x, y) = (ramp(1000), signal(1000));
        add(cases, "interpolate.splrep 1000".to_string(), move || {
            black_box(ip::splrep(&x, &y, 3, 0.0).unwrap());
        });
        let (x, y) = (ramp(1000), signal(1000));
        let tck = ip::splrep(&x, &y, 3, 0.0).unwrap();
        let q = queries(E5, 999.0);
        add(cases, "interpolate.splev 1e5".to_string(), move || {
            black_box(ip::splev(&q, &tck, 0).unwrap());
        });
        let (x, y) = (ramp(500), signal(500));
        add(
            cases,
            "interpolate.UnivariateSpline 500".to_string(),
            move || {
                black_box(
                    ip::UnivariateSpline::new(&x, &y, None, (None, None), 3, Some(0.2)).unwrap(),
                );
            },
        );
        let (x, y) = (ramp(300), signal(300));
        add(
            cases,
            "interpolate.make_smoothing_spline 300".to_string(),
            move || {
                black_box(ip::make_smoothing_spline(&x, &y, None, 1.0).unwrap());
            },
        );
        let (x, y) = (ramp(E5), signal(E5));
        let f = ip::Interp1d::new(&x, &y, ip::Kind::Linear, ip::Fill::Nan, None, true).unwrap();
        let q = queries(E6, 99_999.0);
        add(
            cases,
            "interpolate.interp1d linear eval 1e6".to_string(),
            move || {
                black_box(f.eval(&q).unwrap());
            },
        );
        let (x, y) = (ramp(1000), signal(1000));
        let q = queries(E5, 999.0);
        add(
            cases,
            "interpolate.interp1d cubic 1000 eval 1e5".to_string(),
            move || {
                let f = ip::Interp1d::new(&x, &y, ip::Kind::Spline(3), ip::Fill::Nan, None, true)
                    .unwrap();
                black_box(f.eval(&q).unwrap());
            },
        );
    }
    {
        let cheb = |n: usize| -> Vec<f64> {
            (0..n)
                .map(|k| (std::f64::consts::PI * k as f64 / (n - 1) as f64).cos())
                .collect()
        };
        let xi = cheb(200);
        let yi: Vec<f64> = xi.iter().map(|v| v.exp() * (3.0 * v).sin()).collect();
        let q = queries(E4, 1.0);
        add(
            cases,
            "interpolate.BarycentricInterpolator 200".to_string(),
            move || {
                let f = ip::BarycentricInterpolator::new(&xi, &yi).unwrap();
                black_box(q.iter().map(|&v| f.eval(v)).sum::<f64>());
            },
        );
    }
    {
        let g: Vec<f64> = (0..50).map(|i| i as f64 / 49.0).collect();
        let vals = NdArray::from_fn(&[50, 50, 50], |ix| {
            g[ix[0]].sin() + (g[ix[1]] * g[ix[2]]).cos()
        });
        let pts: Vec<Vec<f64>> = (0..E5)
            .map(|k| {
                vec![
                    ((k * 37) % 997) as f64 / 997.0,
                    ((k * 91) % 991) as f64 / 991.0,
                    ((k * 53) % 983) as f64 / 983.0,
                ]
            })
            .collect();
        for (name, m) in [
            ("linear", GridMethod::Linear),
            ("nearest", GridMethod::Nearest),
        ] {
            let f =
                ipo::RegularGridInterpolator::new(vec![g.clone(); 3], vals.copy(), m, true, None)
                    .unwrap();
            let p = pts.clone();
            add(
                cases,
                format!("interpolate.RegularGridInterpolator {name} 50^3 eval 1e5"),
                move || {
                    black_box(f.eval(&p).unwrap());
                },
            );
        }
    }
    {
        let scat = |n: usize| -> (Vec<Vec<f64>>, Vec<f64>) {
            let p = rpoints(n, 2);
            let v: Vec<f64> = p
                .iter()
                .map(|r| (3.0 * r[0]).sin() + (2.0 * r[1]).cos())
                .collect();
            (p, v)
        };
        let q: Vec<Vec<f64>> = rpoints(E4, 2)
            .into_iter()
            .map(|r| vec![0.1 + 0.8 * r[0], 0.1 + 0.8 * r[1]])
            .collect();
        let (p, v) = scat(2000);
        let (p2, v2) = (p.clone(), v.clone());
        let (p3, v3) = (p.clone(), v.clone());
        let (q1, q2, q3) = (q.clone(), q.clone(), q.clone());
        add(
            cases,
            "interpolate.griddata linear 2000 eval 1e4".to_string(),
            move || {
                black_box(ip::griddata(&p, &v, &q1, ip::GridDataMethod::Linear, f64::NAN).unwrap());
            },
        );
        add(
            cases,
            "interpolate.griddata nearest 2000 eval 1e4".to_string(),
            move || {
                black_box(
                    ip::griddata(&p2, &v2, &q2, ip::GridDataMethod::Nearest, f64::NAN).unwrap(),
                );
            },
        );
        add(
            cases,
            "interpolate.LinearNDInterpolator 2000 eval 1e4".to_string(),
            move || {
                let f = ip::LinearNDInterpolator::new(p3.clone(), v3.clone(), f64::NAN).unwrap();
                black_box(f.eval(&q3).unwrap());
            },
        );
        for n in [500, 2000] {
            let (p, v) = scat(n);
            let q = q.clone();
            add(
                cases,
                format!("interpolate.RBFInterpolator {n} eval 1e4"),
                move || {
                    let f = ip::RbfInterpolator::new(
                        &p,
                        &v,
                        RbfKernel::ThinPlateSpline,
                        None,
                        None,
                        0.0,
                    )
                    .unwrap();
                    black_box(f.eval(&q).unwrap());
                },
            );
        }
    }
    {
        let x = ramp(60);
        let y = ramp(60);
        let z: Vec<Vec<f64>> = (0..60)
            .map(|i| {
                (0..60)
                    .map(|j| ((i as f64) * 0.05).sin() * ((j as f64) * 0.03).cos())
                    .collect()
            })
            .collect();
        let (xs, ys) = (queries(120, 59.0), queries(120, 59.0));
        add(
            cases,
            "interpolate.RectBivariateSpline 60x60 grid 120x120".to_string(),
            move || {
                let s = ip::RectBivariateSpline::new(&x, &y, &z, 3, 3).unwrap();
                black_box(s.grid(&xs, &ys));
            },
        );
    }
}

fn optimize_cases(cases: &mut Vec<Case>) {
    use sci_rs::optimize::{
        self as o, Brack, LinearProgram, LsqOptions, NelderMeadOptions, PowellOptions,
    };
    let x10 = vec![1.3, 0.7, 0.8, 1.9, 1.2, 0.5, 1.1, 0.9, 1.4, 0.6];
    {
        let x0 = x10.clone();
        add(cases, "optimize.BFGS rosen_der 10".to_string(), move || {
            let mut g = |x: &[f64]| o::rosen_der(x);
            black_box(o::bfgs(o::rosen, Some(&mut g), &x0, &o::GradientOptions::bfgs()).unwrap());
        });
        let x0 = x10.clone();
        add(cases, "optimize.CG rosen 10".to_string(), move || {
            black_box(o::cg(o::rosen, None, &x0, &o::GradientOptions::cg()).unwrap());
        });
        let x0 = x10.clone();
        add(cases, "optimize.L-BFGS-B rosen 10".to_string(), move || {
            black_box(o::lbfgsb(o::rosen, None, &x0, &o::LbfgsbOptions::default()).unwrap());
        });
        let x0 = x10[..5].to_vec();
        add(
            cases,
            "optimize.Nelder-Mead rosen 5".to_string(),
            move || {
                black_box(o::nelder_mead(o::rosen, &x0, &NelderMeadOptions::default()).unwrap());
            },
        );
        let x0 = x10[..5].to_vec();
        add(cases, "optimize.Powell rosen 5".to_string(), move || {
            black_box(o::powell(o::rosen, &x0, &PowellOptions::default()).unwrap());
        });
    }
    let f = |x: f64| x.cos() - x;
    add(cases, "optimize.brenth".to_string(), move || {
        black_box(o::brenth(f, 0.0, 1.0, 2e-12, 8.9e-16, 100).unwrap());
    });
    add(cases, "optimize.bisect".to_string(), move || {
        black_box(o::bisect(f, 0.0, 1.0, 2e-12, 8.9e-16, 100).unwrap());
    });
    add(cases, "optimize.ridder".to_string(), move || {
        black_box(o::ridder(f, 0.0, 1.0, 2e-12, 8.9e-16, 100).unwrap());
    });
    add(cases, "optimize.newton".to_string(), || {
        let mut d = |x: f64| -x.sin() - 1.0;
        black_box(
            o::newton(
                |x| x.cos() - x,
                0.5,
                Some(&mut d as &mut dyn FnMut(f64) -> f64),
                None,
                None,
                1.48e-8,
                0.0,
                50,
            )
            .unwrap(),
        );
    });
    add(cases, "optimize.fminbound".to_string(), || {
        black_box(
            o::fminbound(
                |x| (x - 1.5).powi(2) * (x + 2.0).cos() + x.sin(),
                0.0,
                4.0,
                1e-5,
                500,
            )
            .unwrap(),
        );
    });
    add(cases, "optimize.minimize_scalar brent".to_string(), || {
        black_box(
            o::brent(
                |x| (x - 1.5).powi(2) + x.sin(),
                Brack::Default,
                1.48e-8,
                500,
            )
            .unwrap(),
        );
    });
    for n in [10, 50] {
        let x0 = vec![0.5; n];
        add(cases, format!("optimize.root hybr {n}"), move || {
            black_box(
                o::root(
                    move |x| {
                        (0..n)
                            .map(|i| {
                                x[i].powi(3) + 2.0 * x[i] - 1.0
                                    + 0.1 * (x[(i + n - 1) % n] + x[(i + 1) % n])
                            })
                            .collect()
                    },
                    &x0,
                    None,
                )
                .unwrap(),
            );
        });
    }
    {
        let t: Vec<f64> = (0..E3).map(|i| i as f64 * 0.005).collect();
        let y: Vec<f64> = t
            .iter()
            .map(|&v| 2.5 * (-1.3 * v).exp() + 0.5 + 0.05 * (40.0 * v).sin())
            .collect();
        let (t2, y2) = (t.clone(), y.clone());
        add(
            cases,
            "optimize.least_squares exp 1000".to_string(),
            move || {
                let lo = LsqOptions {
                    ftol: 1e-8,
                    xtol: 1e-8,
                    gtol: 1e-8,
                    ..LsqOptions::default()
                };
                black_box(
                    o::least_squares(
                        |p| {
                            t.iter()
                                .zip(&y)
                                .map(|(&tv, &yv)| p[0] * (-p[1] * tv).exp() + p[2] - yv)
                                .collect()
                        },
                        None,
                        &[2.0, 1.0, 1.0],
                        &lo,
                    )
                    .unwrap(),
                );
            },
        );
        add(
            cases,
            "optimize.curve_fit exp 1000".to_string(),
            move || {
                black_box(
                    o::curve_fit(
                        |x, p| {
                            x.iter()
                                .map(|&tv| p[0] * (-p[1] * tv).exp() + p[2])
                                .collect()
                        },
                        &t2,
                        &y2,
                        &[2.0, 1.0, 1.0],
                        None,
                        false,
                        None,
                    )
                    .unwrap(),
                );
            },
        );
    }
    for (m, n) in [(30, 50), (100, 200)] {
        let lp = LinearProgram {
            c: (0..n).map(|j| -(1.0 + ((j * 7) % 5) as f64)).collect(),
            a_ub: (0..m)
                .map(|i| {
                    (0..n)
                        .map(|j| ((i * 3 + j * 5) % 7) as f64 / 7.0 + 0.1)
                        .collect()
                })
                .collect(),
            b_ub: (0..m).map(|i| 10.0 + i as f64).collect(),
            a_eq: Vec::new(),
            b_eq: Vec::new(),
            bounds: None,
        };
        add(cases, format!("optimize.linprog {m}x{n}"), move || {
            black_box(o::linprog(&lp).unwrap());
        });
    }
    for n in [100, 500] {
        let cost: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| (((i * 7 + j * 13) % 31) * ((i + j) % 11 + 1)) as f64)
                    .collect()
            })
            .collect();
        add(
            cases,
            format!("optimize.linear_sum_assignment {n}"),
            move || {
                black_box(o::linear_sum_assignment(&cost, false).unwrap());
            },
        );
    }
    {
        let a: Vec<Vec<f64>> = (0..200)
            .map(|i| {
                (0..100)
                    .map(|j| base(i, j) + if i % 100 == j { 1.0 } else { 0.0 })
                    .collect()
            })
            .collect();
        let b: Vec<f64> = (0..200).map(|i| 1.0 + (i % 7) as f64).collect();
        let (a2, b2) = (a.clone(), b.clone());
        add(cases, "optimize.nnls 200x100".to_string(), move || {
            black_box(o::nnls(&a, &b).unwrap());
        });
        add(
            cases,
            "optimize.lsq_linear 200x100".to_string(),
            move || {
                black_box(o::lsq_linear(&a2, &b2, None).unwrap());
            },
        );
    }
    {
        let y = samp(E5, 0.0);
        add(
            cases,
            "optimize.isotonic_regression 1e5".to_string(),
            move || {
                black_box(o::isotonic_regression(&y, None, true).unwrap());
            },
        );
    }
    add(cases, "optimize.direct rosen 2".to_string(), || {
        black_box(o::direct(o::rosen, &[(-2.0, 2.0), (-1.0, 3.0)]).unwrap());
    });
}

fn sparse_cases(cases: &mut Vec<Case>) {
    use sci_rs::sparse::{self as sx, CooMatrix, CsrMatrix};
    let lap1 = |m: usize| -> CsrMatrix {
        sx::diags(
            &[vec![-1.0; m - 1], vec![2.0; m], vec![-1.0; m - 1]],
            &[-1, 0, 1],
            (m, m),
        )
        .unwrap()
    };
    let lap2 = move |m: usize| -> CsrMatrix {
        let t = lap1(m);
        let i = sx::eye(m, m, 0);
        sx::kron(&i, &t).add_scaled(&sx::kron(&t, &i), 1.0).unwrap()
    };
    let graph = |n: usize| -> CsrMatrix {
        let offs = [1usize, 7, 31, 101];
        let (mut row, mut col, mut data) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..n {
            for (k, s) in offs.iter().enumerate() {
                row.push(i);
                col.push((i + s) % n);
                data.push(((i * 13 + (k + 1) * 7) % 17 + 1) as f64);
            }
        }
        CooMatrix::new((n, n), row, col, data).unwrap().tocsr()
    };
    {
        let a = lap2(100);
        let x = signal(10_000);
        add(cases, "sparse.csr matvec 1e4".to_string(), move || {
            black_box(a.matvec(&x).unwrap());
        });
        let a = lap2(100);
        add(cases, "sparse.csr matmul 1e4".to_string(), move || {
            black_box(a.matmul(&a).unwrap());
        });
        let a = lap2(100);
        add(cases, "sparse.csr transpose 1e4".to_string(), move || {
            black_box(a.transpose());
        });
        let a = lap2(100);
        add(cases, "sparse.csr tocsc 1e4".to_string(), move || {
            black_box(a.tocsc());
        });
        add(cases, "sparse.kron 100".to_string(), move || {
            let t = lap1(100);
            black_box(sx::kron(&sx::eye(100, 100, 0), &t));
        });
        add(cases, "sparse.diags 1e5".to_string(), || {
            let n = E5;
            black_box(
                sx::diags(
                    &[vec![-1.0; n - 1], vec![4.0; n], vec![-1.0; n - 1]],
                    &[-1, 0, 1],
                    (n, n),
                )
                .unwrap(),
            );
        });
        let n = 20_000;
        let offs = [1usize, 7, 31, 101];
        let (mut row, mut col, mut data) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..n {
            for (k, s) in offs.iter().enumerate() {
                row.push(i);
                col.push((i + s) % n);
                data.push(((i * 13 + (k + 1) * 7) % 17 + 1) as f64);
            }
        }
        let coo = CooMatrix::new((n, n), row, col, data).unwrap();
        add(cases, "sparse.coo tocsr 8e4".to_string(), move || {
            black_box(coo.tocsr());
        });
    }
    for m in [30, 60] {
        let (a, b) = (lap2(m), vec![1.0; m * m]);
        add(cases, format!("sparse.spsolve 2d {m}x{m}"), move || {
            black_box(sx::spsolve(&a, &b).unwrap());
        });
    }
    {
        let a = lap2(30);
        let b = vec![1.0; 900];
        add(cases, "sparse.splu 2d 30x30".to_string(), move || {
            black_box(sx::splu(&a).unwrap().solve(&b).unwrap());
        });
        let (a, b) = (lap2(100), vec![1.0; 10_000]);
        let (a2, b2) = (a.clone(), b.clone());
        let (a3, b3) = (a.clone(), b.clone());
        let (a4, b4) = (a.clone(), b.clone());
        add(cases, "sparse.cg 2d 100x100".to_string(), move || {
            black_box(sx::cg(&a, &b, None, 1e-8, 0.0, None).unwrap());
        });
        add(cases, "sparse.bicgstab 2d 100x100".to_string(), move || {
            black_box(sx::bicgstab(&a2, &b2, None, 1e-8, 0.0, None).unwrap());
        });
        add(cases, "sparse.gmres 2d 100x100".to_string(), move || {
            black_box(sx::gmres(&a3, &b3, None, 1e-8, 0.0, 30, 20).unwrap());
        });
        add(cases, "sparse.minres 2d 100x100".to_string(), move || {
            black_box(sx::minres(&a4, &b4, None, 1e-8, None).unwrap());
        });
        let a = lap2(30);
        add(cases, "sparse.eigsh 2d 30x30".to_string(), move || {
            black_box(sx::eigsh(&a, 6, sx::Which::LargestAlgebraic, 1e-8).unwrap());
        });
        let a = lap2(30);
        add(cases, "sparse.svds 2d 30x30".to_string(), move || {
            black_box(sx::svds(&a, 5, 1e-6).unwrap());
        });
        let a = lap2(100);
        add(
            cases,
            "sparse.reverse_cuthill_mckee 1e4".to_string(),
            move || {
                black_box(sx::reverse_cuthill_mckee(&a, true).unwrap());
            },
        );
    }
    {
        use sx::csgraph as cg;
        let g = graph(1000);
        add(
            cases,
            "sparse.csgraph.dijkstra all 1000".to_string(),
            move || {
                black_box(cg::dijkstra(&g, true, None, false, f64::INFINITY).unwrap());
            },
        );
        let g = graph(300);
        add(
            cases,
            "sparse.csgraph.floyd_warshall 300".to_string(),
            move || {
                black_box(cg::floyd_warshall(&g, true, false).unwrap());
            },
        );
        let g = graph(300);
        add(cases, "sparse.csgraph.johnson 300".to_string(), move || {
            black_box(cg::johnson(&g, true, None, false).unwrap());
        });
        let g = graph(E4);
        add(
            cases,
            "sparse.csgraph.connected_components 1e4".to_string(),
            move || {
                black_box(cg::connected_components(&g, true, true).unwrap());
            },
        );
        let g = graph(E4);
        add(
            cases,
            "sparse.csgraph.minimum_spanning_tree 1e4".to_string(),
            move || {
                black_box(cg::minimum_spanning_tree(&g).unwrap());
            },
        );
        let g = graph(E4);
        add(
            cases,
            "sparse.csgraph.breadth_first_order 1e4".to_string(),
            move || {
                black_box(cg::breadth_first_order(&g, 0, true).unwrap());
            },
        );
    }
}
