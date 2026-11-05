//! The benchmark catalog of sci-rs: the same cases as `catalog.py`, on the same inputs, timed the same way (the best of several
//! runs). Prints `name<TAB>seconds` lines. `cargo bench -p sci-rs --bench catalog [-- filter]`.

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
    for (name, f) in &mut cases {
        if !filter.is_empty() && !filter.iter().any(|p| name.contains(p.as_str())) {
            continue;
        }
        println!("{name}\t{:.9}", time(f));
    }
}
