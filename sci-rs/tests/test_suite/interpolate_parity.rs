//! `sci_rs::interpolate` against `scipy.interpolate`.

use num_rs::ndarray::NdArray;
use python_array::prelude::PyRepr;
use sci_rs::interpolate::{
    self as ip, BSpline, CubicBc, Extrapolate, Fill, GridMethod, Interp1d, Kind, PPoly, RbfKernel,
    SplineBc,
};

use super::golden::{Case, check_by};

const X: [f64; 9] = [0.0, 0.4, 1.1, 1.5, 2.7, 3.0, 3.8, 5.0, 5.2];
const Y: [f64; 9] = [1.0, 0.5, -0.3, 0.8, 1.9, 1.2, -0.5, 0.1, 0.7];

fn case(name: impl Into<String>, run: impl Fn() -> String + 'static) -> Case {
    (name.into(), Box::new(run))
}

fn list(values: &[f64]) -> String {
    format!(
        "[{}]",
        values
            .iter()
            .map(PyRepr::py_repr)
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn grid(x: &[f64]) -> Vec<f64> {
    let a = x[0] - 0.5;
    let b = x[x.len() - 1] + 0.5;
    let step = (b - a) / 16.0;
    let mut t: Vec<f64> = (0..16).map(|i| a + f64::from(i) * step).collect();
    t.push(b);
    t
}

fn at(p: &PPoly, t: &[f64], nu: usize) -> String {
    list(&t.iter().map(|&v| p.eval_nu(v, nu)).collect::<Vec<_>>())
}

fn bcs() -> Vec<(&'static str, (CubicBc, CubicBc))> {
    vec![
        ("nak", (CubicBc::NotAKnot, CubicBc::NotAKnot)),
        ("natural", (CubicBc::Natural, CubicBc::Natural)),
        ("clamped", (CubicBc::Clamped, CubicBc::Clamped)),
        ("mixed", (CubicBc::First(0.5), CubicBc::Second(-1.0))),
        ("mixed2", (CubicBc::Second(0.3), CubicBc::First(-2.0))),
        ("periodic", (CubicBc::Periodic, CubicBc::Periodic)),
    ]
}

fn err<T>(r: sci_rs::Result<T>) -> String {
    r.map_or_else(|e| e.kind().name().to_string(), |_| String::new())
}

const BX: [f64; 8] = [0.0, 0.4, 1.1, 1.5, 2.7, 3.0, 3.8, 5.0];
const BY: [f64; 8] = [1.0, 0.5, -0.3, 0.8, 1.9, 1.2, -0.5, 0.1];

fn bgrid(x0: f64, x1: f64) -> Vec<f64> {
    let a = x0 - 0.6;
    let b = x1 + 0.6;
    let step = (b - a) / 20.0;
    let mut t: Vec<f64> = (0..20).map(|i| a + f64::from(i) * step).collect();
    t.push(b);
    t
}

fn bat(b: &BSpline, t: &[f64], nu: usize) -> String {
    list(&t.iter().map(|&v| b.eval_nu(v, nu)).collect::<Vec<_>>())
}

fn nak() -> (SplineBc, SplineBc) {
    (SplineBc::NotAKnot, SplineBc::NotAKnot)
}

fn bspline_cases(cases: &mut Vec<Case>) {
    cases.push(case("ip.n_bspline", || {
        let b = BSpline::new(
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 2.5, 4.0, 4.0, 4.0, 4.0],
            vec![1.0, -0.5, 2.0, 0.3, 1.5, -1.0],
            3,
            sci_rs::interpolate::Extrapolate::Yes,
        )
        .expect("bspline");
        let t: Vec<f64> = (0..13).map(|i| -0.5 + 5.0 * f64::from(i) / 12.0).collect();
        let (d, a) = (b.derivative(1), b.antiderivative(1));
        let int = |lo: f64, hi: f64| b.integrate(lo, hi, None).expect("integral").py_repr();
        format!(
            "[{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}]",
            list(&b.t),
            list(&b.c),
            b.k,
            bat(&b, &t, 0),
            bat(&b, &t, 1),
            bat(&b, &t, 2),
            list(&d.c[..5]),
            bat(&d, &t, 0),
            list(&a.t),
            bat(&a, &t, 0),
            int(0.3, 3.5),
            int(-1.0, 5.0),
            int(3.5, 0.3)
        )
    }));
    for k in 0..=5usize {
        for n in [8usize, 6] {
            cases.push(case(format!("ip.bs_k{k}_{n}"), move || {
                let x = &BX[..n];
                let (l, r) = nak();
                let b = ip::make_interp_spline(x, &BY[..n], k, None, (&l, &r)).expect("spline");
                let t = bgrid(x[0], x[n - 1]);
                let d1 = if k > 0 {
                    bat(&b, &t, 1)
                } else {
                    "[]".to_string()
                };
                let dd = if k > 0 {
                    list(
                        &t.iter()
                            .map(|&v| b.derivative(1).eval(v))
                            .collect::<Vec<_>>(),
                    )
                } else {
                    "[]".to_string()
                };
                let anti = b.antiderivative(1);
                // SciPy's integral and antiderivative of a piecewise constant spline are not meaningful at its last knot
                let (whole, part, anti_values) = if k == 0 {
                    ("0.0".to_string(), "0.0".to_string(), "[]".to_string())
                } else {
                    (
                        b.integrate(x[0], x[n - 1], None)
                            .expect("integral")
                            .py_repr(),
                        b.integrate(0.3, 2.2, None).expect("integral").py_repr(),
                        list(&t.iter().map(|&v| anti.eval(v)).collect::<Vec<_>>()),
                    )
                };
                format!(
                    "[{}, {}, {}, {}, {}, {}, {}, {}]",
                    list(&b.t),
                    list(&b.c),
                    bat(&b, &t, 0),
                    d1,
                    whole,
                    part,
                    anti_values,
                    dd
                )
            }));
        }
    }
    let spec = |name: &'static str, l: SplineBc, r: SplineBc, k: usize, what: &'static [usize]| {
        case(format!("ip.{name}"), move || {
            let b = ip::make_interp_spline(&BX, &BY, k, None, (&l, &r)).expect("spline");
            let t = bgrid(BX[0], BX[7]);
            let mut parts = vec![list(&b.c)];
            for &nu in what {
                parts.push(bat(&b, &t, nu));
            }
            format!("[{}]", parts.join(", "))
        })
    };
    cases.push(spec(
        "bs_natural",
        SplineBc::Natural,
        SplineBc::Natural,
        3,
        &[0, 2],
    ));
    cases.push(spec(
        "bs_clamped",
        SplineBc::Clamped,
        SplineBc::Clamped,
        3,
        &[0, 1],
    ));
    cases.push(spec(
        "bs_deriv_bc",
        SplineBc::Derivatives(vec![(1, 0.5)]),
        SplineBc::Derivatives(vec![(2, -1.0)]),
        3,
        &[0],
    ));
    cases.push(spec(
        "bs_k5_deriv_bc",
        SplineBc::Derivatives(vec![(1, 0.5), (2, 0.0)]),
        SplineBc::Derivatives(vec![(1, -1.0), (2, 0.5)]),
        5,
        &[0],
    ));
    let lsq_data = || {
        let x: Vec<f64> = (0..12).map(|i| f64::from(i) * 5.0 / 11.0).collect();
        let y = vec![
            0.1, 0.9, 1.2, 0.7, -0.2, -0.6, 0.1, 0.8, 1.3, 0.9, 0.2, -0.4,
        ];
        let t = vec![0.0, 0.0, 0.0, 0.0, 1.5, 3.0, 5.0, 5.0, 5.0, 5.0];
        (x, y, t)
    };
    cases.push(case("ip.bivariate_lsq", || {
        let mut g = num_rs::random::default_rng(Some(0));
        let x: Vec<f64> = g.random(&[120]).to_vec().iter().map(|v| v * 4.0).collect();
        let y: Vec<f64> = g.random(&[120]).to_vec().iter().map(|v| v * 3.0).collect();
        let noise = g.standard_normal(&[120]).to_vec();
        let z: Vec<f64> = (0..120)
            .map(|i| x[i].sin() * y[i].cos() + 0.01 * noise[i])
            .collect();
        let w: Vec<f64> = g.random(&[120]).to_vec().iter().map(|v| 0.5 + v).collect();
        let pts = [
            (1.5, 1.2),
            (0.3, 2.7),
            (3.9, 0.1),
            (2.0, 2.0),
            (-0.5, 1.0),
            (4.5, 3.5),
        ];
        type Run<'a> = (&'a [f64], &'a [f64], usize, usize, Option<&'a [f64]>);
        let runs: [Run<'_>; 5] = [
            (&[1.0, 2.0, 3.0], &[1.0, 2.0], 3, 3, None),
            (&[1.5, 2.5], &[1.0, 2.0], 3, 3, Some(&w)),
            (&[2.0], &[1.5], 2, 2, None),
            (&[1.0, 2.0, 3.0], &[1.0, 2.0], 1, 1, None),
            (&[1.3, 2.6], &[0.8, 1.6, 2.3], 4, 3, None),
        ];
        let rows: Vec<String> = runs
            .iter()
            .map(|&(tx, ty, kx, ky, ww)| {
                let s = ip::BivariateSpline::lsq(
                    &x,
                    &y,
                    &z,
                    tx,
                    ty,
                    ww,
                    Some([0.0, 4.0, 0.0, 3.0]),
                    kx,
                    ky,
                )
                .expect("lsq");
                let (kxs, kys) = s.get_knots();
                let ev = |dx: usize, dy: usize| {
                    list(
                        &pts.iter()
                            .map(|&(a, b)| s.ev(a, b, dx, dy).expect("ev"))
                            .collect::<Vec<_>>(),
                    )
                };
                format!(
                    "[[{}, {}], {}, {}, {}, {}, {}, {}, {}, {}]",
                    list(&kxs),
                    list(&kys),
                    list(&s.get_coeffs()),
                    s.get_residual().py_repr(),
                    ev(0, 0),
                    if kx > 1 { ev(1, 0) } else { "[]".to_string() },
                    if ky > 1 { ev(0, 1) } else { "[]".to_string() },
                    s.integral(0.5, 3.5, 0.2, 2.5).expect("integral").py_repr(),
                    ev(0, 0),
                    if kx > 1 && ky > 1 {
                        ev(1, 1)
                    } else {
                        "[]".to_string()
                    }
                )
            })
            .collect();
        format!("[{}]", rows.join(", "))
    }));
    cases.push(case("ip.surfit", || {
        let mut g = num_rs::random::default_rng(Some(21));
        let x: Vec<f64> = g.random(&[150]).to_vec().iter().map(|v| v * 4.0).collect();
        let y: Vec<f64> = g.random(&[150]).to_vec().iter().map(|v| v * 3.0).collect();
        let noise = g.standard_normal(&[150]).to_vec();
        let z: Vec<f64> = (0..150)
            .map(|i| x[i].sin() * y[i].cos() + 0.02 * noise[i])
            .collect();
        let w: Vec<f64> = g.random(&[150]).to_vec().iter().map(|v| 0.5 + v).collect();
        let pts = [(1.5, 1.2), (0.3, 2.7), (3.9, 0.1), (2.0, 2.0)];
        let row = |s: &ip::BivariateSpline, kx: usize| {
            let (tx, ty) = s.get_knots();
            let ev = |dx: usize| {
                list(
                    &pts.iter()
                        .map(|&(a, b)| s.ev(a, b, dx, 0).expect("ev"))
                        .collect::<Vec<_>>(),
                )
            };
            format!(
                "[{}, {}, {}, {}, {}, {}, {}]",
                list(&tx),
                list(&ty),
                list(&s.get_coeffs()),
                s.get_residual().py_repr(),
                s.ier(),
                ev(0),
                if kx > 1 { ev(1) } else { "[]".to_string() }
            )
        };
        let mut rows = Vec::new();
        type Smooth<'a> = (usize, usize, Option<f64>, Option<&'a [f64]>);
        let smooth_runs: [Smooth<'_>; 9] = [
            (3, 3, None, None),
            (3, 3, Some(0.5), None),
            (3, 3, Some(0.1), None),
            (3, 3, Some(0.05), Some(&w)),
            (2, 4, Some(0.15), None),
            (4, 2, Some(0.15), None),
            (1, 1, Some(0.6), None),
            (5, 3, Some(0.08), None),
            (3, 3, Some(0.0), None),
        ];
        for (kx, ky, s, ww) in smooth_runs {
            let sp = ip::SmoothBivariateSpline::smooth(&x, &y, &z, ww, None, kx, ky, s, 1e-16)
                .expect("smooth");
            rows.push(row(&sp, kx));
        }
        type Rep<'a> = (
            usize,
            usize,
            Option<f64>,
            Option<&'a [f64]>,
            Option<[f64; 4]>,
            Option<(usize, usize)>,
        );
        let reps: [Rep<'_>; 7] = [
            (3, 3, None, None, None, None),
            (3, 3, Some(0.3), None, None, None),
            (2, 4, Some(0.2), None, None, None),
            (4, 2, Some(0.2), None, None, Some((14, 12))),
            (3, 3, Some(0.0), None, None, None),
            (3, 3, Some(0.1), Some(&w), None, None),
            (3, 3, Some(0.3), None, Some([-0.5, 4.5, -0.2, 3.3]), None),
        ];
        for (kx, ky, s, ww, bb, est) in reps {
            let sp = ip::bisplrep(
                &x,
                &y,
                &z,
                ww,
                bb,
                kx,
                ky,
                0,
                s,
                1e-16,
                None,
                None,
                est.map(|e| e.0),
                est.map(|e| e.1),
            )
            .expect("bisplrep");
            rows.push(row(&sp, kx));
        }
        let xx: Vec<f64> = x.iter().map(|v| v + 1.0).collect();
        let yy: Vec<f64> = y.iter().map(|v| v + 2.0).collect();
        for (tx, ty, kx, ky) in [
            (&[1.5, 2.5, 3.5][..], &[2.8, 3.5, 4.2][..], 3, 3),
            (&[2.0, 3.0][..], &[3.0, 4.0][..], 2, 3),
        ] {
            let sp =
                ip::BivariateSpline::lsq(&xx, &yy, &z, tx, ty, None, None, kx, ky).expect("lsq");
            let (a, b) = sp.get_knots();
            rows.push(format!(
                "[{}, {}, {}, {}]",
                list(&a),
                list(&b),
                list(&sp.get_coeffs()),
                sp.get_residual().py_repr()
            ));
        }
        let gx: Vec<f64> = (0..8).map(|i| f64::from(i) / 7.0).collect();
        let mut gxs = Vec::new();
        let mut gys = Vec::new();
        for &b in &gx {
            for &a in &gx {
                gxs.push(a);
                gys.push(b);
            }
        }
        let gz: Vec<f64> = gxs
            .iter()
            .zip(&gys)
            .map(|(a, b)| (3.0 * a).sin() + b * b)
            .collect();
        let sp = ip::BivariateSpline::lsq(
            &gxs,
            &gys,
            &gz,
            &[0.18, 0.2, 0.22],
            &[0.55, 0.6, 0.65],
            None,
            None,
            3,
            3,
        )
        .expect("lsq");
        let (a, b) = sp.get_knots();
        rows.push(format!(
            "[{}, {}, {}, {}, {}]",
            list(&a),
            list(&b),
            list(&sp.get_coeffs()),
            sp.get_residual().py_repr(),
            list(
                &pts.iter()
                    .map(|&(p, q)| sp.ev(p, q, 0, 0).expect("ev"))
                    .collect::<Vec<_>>()
            )
        ));
        format!("[{}]", rows.join(", "))
    }));
    cases.push(case("ip.sphere_fit", || {
        use std::f64::consts::PI;
        let mut g = num_rs::random::default_rng(Some(31));
        let n = 120;
        let u = g.random(&[n]).to_vec();
        let th: Vec<f64> = u.iter().map(|v| (1.0 - 2.0 * v).acos()).collect();
        let ph: Vec<f64> = g
            .random(&[n])
            .to_vec()
            .iter()
            .map(|v| 2.0 * PI * v)
            .collect();
        let noise = g.standard_normal(&[n]).to_vec();
        let r: Vec<f64> = (0..n)
            .map(|i| {
                1.0 + 0.3 * th[i].cos()
                    + 0.2 * th[i].sin() * ph[i].cos()
                    + 0.1 * (2.0 * th[i]).sin() * (2.0 * ph[i]).sin()
                    + 0.01 * noise[i]
            })
            .collect();
        let w: Vec<f64> = g.random(&[n]).to_vec().iter().map(|v| 0.5 + v).collect();
        let pts = [(0.5, 1.0), (1.2, 3.0), (2.0, 5.5), (2.9, 0.2), (1.57, 6.0)];
        let row = |s: &ip::SphereBivariateSpline| {
            let (tt, tp) = s.get_knots();
            let ev = |a: usize, b: usize| {
                list(
                    &pts.iter()
                        .map(|&(x, y)| s.ev(x, y, a, b).expect("ev"))
                        .collect::<Vec<_>>(),
                )
            };
            format!(
                "[{}, {}, {}, {}, {}, {}, {}]",
                list(&tt),
                list(&tp),
                list(&s.get_coeffs()),
                s.get_residual().py_repr(),
                s.ier(),
                ev(0, 0),
                ev(1, 1)
            )
        };
        let mut rows = Vec::new();
        let smooth_runs: [(f64, Option<&[f64]>); 6] = [
            (50.0, None),
            (1.0, None),
            (0.2, None),
            (0.05, None),
            (0.05, Some(&w)),
            (0.0, None),
        ];
        for (s, ww) in smooth_runs {
            rows.push(
                ip::SphereBivariateSpline::smooth(&th, &ph, &r, ww, s, 1e-16)
                    .map_or_else(|_| "'error'".to_string(), |sp| row(&sp)),
            );
        }
        type Lsq<'a> = (&'a [f64], &'a [f64], Option<&'a [f64]>);
        let lsq_runs: [Lsq<'_>; 4] = [
            (&[1.0, 2.0], &[1.5, 3.1, 4.7], None),
            (&[1.57], &[1.0, 2.5, 4.0, 5.5], Some(&w)),
            (&[], &[1.5, 3.1, 4.7], None),
            (&[0.8, 1.6, 2.4], &[1.0, 2.0, 3.0, 4.0, 5.0], None),
        ];
        for (tt, tp, ww) in lsq_runs {
            let sp = ip::SphereBivariateSpline::lsq(&th, &ph, &r, tt, tp, ww, 1e-16).expect("lsq");
            rows.push(row(&sp));
        }
        format!("[{}]", rows.join(", "))
    }));
    cases.push(case("ip.sphere_rect", || {
        use std::f64::consts::PI;
        let mut g = num_rs::random::default_rng(Some(41));
        let u: Vec<f64> = (0..9)
            .map(|i| 0.15 + (PI - 0.3) * f64::from(i) / 8.0)
            .collect();
        let v: Vec<f64> = (0..14)
            .map(|i| (-PI + 0.1) + ((PI - 0.3) - (-PI + 0.1)) * f64::from(i) / 13.0)
            .collect();
        let noise = g.standard_normal(&[9 * 14]).to_vec();
        let mut r = Vec::new();
        for (i, &a) in u.iter().enumerate() {
            for (j, &b) in v.iter().enumerate() {
                r.push(
                    1.0 + 0.3 * a.cos()
                        + 0.2 * a.sin() * b.cos()
                        + 0.1 * (2.0 * a).sin() * (2.0 * b).sin()
                        + 0.01 * noise[i * 14 + j],
                );
            }
        }
        let pts = [(0.5, 1.0), (1.2, -2.0), (2.0, 2.5), (2.9, 0.2), (1.57, 3.0)];
        let t = |a: bool, b: bool| (a, b);
        let base = ip::RectSphereOptions::default();
        let runs = [
            ip::RectSphereOptions { s: 0.0, ..base },
            ip::RectSphereOptions { s: 0.5, ..base },
            ip::RectSphereOptions { s: 0.05, ..base },
            ip::RectSphereOptions { s: 0.02, ..base },
            ip::RectSphereOptions {
                s: 0.05,
                pole_values: (Some(1.3), Some(0.7)),
                ..base
            },
            ip::RectSphereOptions {
                s: 0.05,
                pole_values: (Some(1.3), Some(0.7)),
                pole_exact: t(true, true),
                ..base
            },
            ip::RectSphereOptions {
                s: 0.0,
                pole_values: (Some(1.3), Some(1.3)),
                pole_exact: t(true, true),
                ..base
            },
            ip::RectSphereOptions {
                s: 0.05,
                pole_flat: t(true, true),
                ..base
            },
        ];
        let rows: Vec<String> = runs
            .iter()
            .map(|o| {
                ip::RectSphereBivariateSpline::new(&u, &v, &r, o).map_or_else(
                    |_| "'error'".to_string(),
                    |sp| {
                        let (tu, tv) = sp.get_knots();
                        let ev = |a: usize, b: usize| {
                            list(
                                &pts.iter()
                                    .map(|&(x, y)| sp.ev(x, y, a, b).expect("ev"))
                                    .collect::<Vec<_>>(),
                            )
                        };
                        format!(
                            "[{}, {}, {}, {}, {}, {}]",
                            list(&tu),
                            list(&tv),
                            list(&sp.get_coeffs()),
                            sp.get_residual().py_repr(),
                            ev(0, 0),
                            ev(1, 1)
                        )
                    },
                )
            })
            .collect();
        format!("[{}]", rows.join(", "))
    }));
    cases.push(case("ip.clough_tocher", || {
        let mut rows = Vec::new();
        for (seed, n) in [(1_u128, 30_usize), (2, 60), (5, 12)] {
            let mut g = num_rs::random::default_rng(Some(seed));
            let flat = g.random(&[n * 2]).to_vec();
            let pts: Vec<Vec<f64>> = flat.chunks(2).map(<[f64]>::to_vec).collect();
            let vals: Vec<f64> = pts
                .iter()
                .map(|p| (3.0 * p[0]).sin() * (2.0 * p[1]).cos() + 0.2 * p[0] * p[1])
                .collect();
            let ct = ip::CloughTocher2DInterpolator::new(&pts, &vals, f64::NAN).expect("ct");
            let q = g.random(&[160]).to_vec();
            let vals_q: Vec<f64> = q
                .chunks(2)
                .map(|c| ct.eval(c[0] * 1.2 - 0.1, c[1] * 1.2 - 0.1))
                .collect();
            let grad = format!(
                "[{}]",
                ct.grad
                    .iter()
                    .map(|g| list(g))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            rows.push(format!("[{}, {}]", grad, list(&vals_q)));
        }
        format!("[{}]", rows.join(", "))
    }));
    cases.push(case("ip.univariate_spline", || {
        let mut g = num_rs::random::default_rng(Some(8));
        let mut x = g.random(&[45]).to_vec();
        x.sort_by(f64::total_cmp);
        let x: Vec<f64> = x.iter().map(|v| v * 4.0).collect();
        let noise = g.standard_normal(&[45]).to_vec();
        let y: Vec<f64> = x
            .iter()
            .zip(&noise)
            .map(|(a, n)| (2.0 * a).sin() * (-a / 3.0).exp() + 0.04 * n)
            .collect();
        let w: Vec<f64> = g.random(&[45]).to_vec().iter().map(|v| 0.5 + v).collect();
        let grid: Vec<f64> = (0..9).map(|i| 0.1 + 3.7 * f64::from(i) / 8.0).collect();
        let row = |u: &ip::UnivariateSpline| {
            format!(
                "[{}, {}, {}, {}, {}, {}]",
                list(&u.get_knots()),
                list(&u.get_coeffs()),
                u.get_residual().py_repr(),
                list(&grid.iter().map(|&v| u.eval(v)).collect::<Vec<_>>()),
                list(&grid.iter().map(|&v| u.eval_nu(v, 1)).collect::<Vec<_>>()),
                u.integral(0.3, 2.9).expect("integral").py_repr()
            )
        };
        let none = (None, None);
        let mut rows = Vec::new();
        type Smooth<'a> = (usize, Option<f64>, Option<&'a [f64]>);
        type Lsq<'a> = (&'a [f64], usize, Option<&'a [f64]>);
        let smooth: [Smooth<'_>; 9] = [
            (3, None, None),
            (3, Some(0.05), None),
            (3, Some(0.01), None),
            (3, Some(0.2), Some(&w)),
            (2, Some(0.03), None),
            (4, Some(0.05), None),
            (1, Some(0.1), None),
            (3, Some(0.0), None),
            (5, Some(0.02), None),
        ];
        for (k, s, ww) in smooth {
            rows.push(row(
                &ip::UnivariateSpline::new(&x, &y, ww, none, k, s).expect("us")
            ));
        }
        let lsq: [Lsq<'_>; 4] = [
            (&[0.8, 1.5, 2.2, 3.0], 3, None),
            (&[1.0, 2.0], 2, Some(&w)),
            (&[0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5], 3, None),
            (&[2.0], 1, None),
        ];
        for (t, k, ww) in lsq {
            rows.push(row(
                &ip::UnivariateSpline::lsq(&x, &y, t, ww, none, k).expect("lsq")
            ));
        }
        format!("[{}]", rows.join(", "))
    }));
    cases.push(case("ip.splprep", || {
        let mut g = num_rs::random::default_rng(Some(2));
        let th: Vec<f64> = (0..30)
            .map(|i| 2.0 * std::f64::consts::PI * f64::from(i) / 29.0)
            .collect();
        let mut noise = |sd: f64| -> Vec<f64> {
            g.standard_normal(&[30])
                .to_vec()
                .iter()
                .map(|v| sd * v)
                .collect()
        };
        let (n1, n2) = (noise(0.05), noise(0.05));
        let px: Vec<Vec<f64>> = (0..30)
            .map(|i| vec![th[i].cos() + n1[i], th[i].sin() * 1.5 + n2[i]])
            .collect();
        let (m1, m2, m3) = (noise(0.03), noise(0.03), noise(0.03));
        let pz: Vec<Vec<f64>> = (0..30)
            .map(|i| {
                vec![
                    (2.0 * th[i]).cos() * th[i] + m1[i],
                    th[i].sin() + m2[i],
                    th[i] * 0.3 + m3[i],
                ]
            })
            .collect();
        let grid: Vec<f64> = (0..7).map(|i| f64::from(i) / 6.0).collect();
        type Curve<'a> = (&'a [Vec<f64>], usize, Option<f64>);
        let runs: [Curve<'_>; 9] = [
            (&px, 3, None),
            (&px, 3, Some(0.05)),
            (&px, 3, Some(0.1)),
            (&px, 3, Some(0.3)),
            (&px, 3, Some(0.0)),
            (&px, 2, Some(0.08)),
            (&pz, 3, Some(0.05)),
            (&pz, 4, Some(0.2)),
            (&pz, 3, None),
        ];
        let rows: Vec<String> = runs
            .iter()
            .map(|&(x, k, s)| {
                let r = ip::splprep(x, None, None, (None, None), k, s, None).expect("splprep");
                let d = x[0].len();
                let coef = (0..d)
                    .map(|j| list(&r.curve.c.iter().map(|row| row[j]).collect::<Vec<_>>()))
                    .collect::<Vec<_>>()
                    .join(", ");
                let pts: Vec<Vec<f64>> = grid
                    .iter()
                    .map(|&u| r.curve.eval(u).expect("eval"))
                    .collect();
                let curve = (0..d)
                    .map(|j| list(&pts.iter().map(|row| row[j]).collect::<Vec<_>>()))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!(
                    "[{}, [{}], {}, [{}]]",
                    list(&r.curve.t),
                    coef,
                    list(&r.u),
                    curve
                )
            })
            .collect();
        format!("[{}]", rows.join(", "))
    }));
    cases.push(case("ip.splrep_repro", || {
        let mut g = num_rs::random::default_rng(Some(4));
        let normal = |g: &mut num_rs::random::Generator<num_rs::random::PCG64>, n: usize| {
            g.standard_normal(&[n]).to_vec()
        };
        let uniform = |g: &mut num_rs::random::Generator<num_rs::random::PCG64>, n: usize| {
            g.random(&[n]).to_vec()
        };
        let x: Vec<f64> = (0..25).map(|i| 3.0 * f64::from(i) / 24.0).collect();
        let noise = normal(&mut g, 25);
        let y: Vec<f64> = x
            .iter()
            .zip(&noise)
            .map(|(a, n)| a.sin() + 0.05 * n)
            .collect();
        let mut x2 = uniform(&mut g, 40);
        x2.sort_by(f64::total_cmp);
        let x2: Vec<f64> = x2.iter().map(|v| v * 5.0).collect();
        let noise2 = normal(&mut g, 40);
        let y2: Vec<f64> = x2
            .iter()
            .zip(&noise2)
            .map(|(a, n)| a.cos() * (-a / 4.0).exp() + 0.03 * n)
            .collect();
        let w2: Vec<f64> = uniform(&mut g, 40).iter().map(|v| 0.5 + v).collect();
        let none = (None, None);
        let mut rows = Vec::new();
        type Run<'a> = (&'a [f64], &'a [f64], Option<&'a [f64]>, usize, f64);
        let runs: [Run<'_>; 9] = [
            (&x, &y, None, 3, 0.05),
            (&x, &y, None, 3, 0.01),
            (&x, &y, None, 3, 0.2),
            (&x2, &y2, None, 3, 0.02),
            (&x2, &y2, Some(&w2), 3, 0.5),
            (&x2, &y2, None, 2, 0.03),
            (&x2, &y2, None, 4, 0.02),
            (&x2, &y2, None, 1, 0.05),
            (&x, &y, None, 3, 0.0),
        ];
        for (xx, yy, ww, k, s) in runs {
            let b = ip::make_splrep(xx, yy, ww, none, k, s, None, None).expect("splrep");
            let knots = ip::generate_knots(xx, yy, ww, none, k, s, None).expect("knots");
            rows.push(format!(
                "[{}, {}, [{}]]",
                list(&b.t),
                list(&b.c),
                knots.iter().map(|t| list(t)).collect::<Vec<_>>().join(", ")
            ));
        }
        let th: Vec<f64> = (0..30)
            .map(|i| 2.0 * std::f64::consts::PI * f64::from(i) / 29.0)
            .collect();
        let n1 = normal(&mut g, 30);
        let n2 = normal(&mut g, 30);
        let pts: Vec<Vec<f64>> = th
            .iter()
            .enumerate()
            .map(|(i, t)| vec![t.cos() + 0.05 * n1[i], t.sin() * 1.5 + 0.05 * n2[i]])
            .collect();
        for s in [0.0, 0.1, 0.5] {
            let (sp, u) =
                ip::make_splprep(&pts, None, None, none, 3, s, None, None).expect("splprep");
            let grid: Vec<f64> = (0..7).map(|i| f64::from(i) / 6.0).collect();
            let vals: Vec<Vec<f64>> = grid.iter().map(|&v| sp.eval(v).expect("eval")).collect();
            let curve = (0..2)
                .map(|d| list(&vals.iter().map(|r| r[d]).collect::<Vec<_>>()))
                .collect::<Vec<_>>()
                .join(", ");
            let c = sp.c.iter().map(|r| list(r)).collect::<Vec<_>>().join(", ");
            rows.push(format!(
                "[{}, [{}], {}, [{}]]",
                list(&sp.t),
                c,
                list(&u),
                curve
            ));
        }
        format!("[{}]", rows.join(", "))
    }));
    cases.push(case("ip.bs_lsq", move || {
        let (x, y, t) = lsq_data();
        let b = ip::make_lsq_spline(&x, &y, &t, 3, None).expect("lsq");
        let g = bgrid(0.0, 5.0);
        format!("[{}, {}]", list(&b.c), bat(&b, &g, 0))
    }));
    cases.push(case("ip.bs_lsq_w", move || {
        let (x, y, t) = lsq_data();
        let w: Vec<f64> = (0..12).map(|i| 1.0 + f64::from(i % 3)).collect();
        let b = ip::make_lsq_spline(&x, &y, &t, 3, Some(&w)).expect("lsq");
        format!("[{}]", list(&b.c))
    }));
    cases.push(case("ip.bs_extrap", || {
        let (l, r) = nak();
        let mut b = ip::make_interp_spline(&BX, &BY, 3, None, (&l, &r)).expect("spline");
        b.extrapolate = Extrapolate::No;
        bat(&b, &bgrid(BX[0], BX[7]), 0)
    }));
}

const IKX: [f64; 6] = [3.0, 0.0, 1.2, 2.0, 4.5, 5.0];
const IKY: [f64; 6] = [1.5, 0.2, -0.7, 0.9, 2.1, 1.1];
const IKN: [f64; 8] = [0.0, 0.1, 1.2, 1.6, 2.5, 3.9, 4.55, 5.0];

fn interp1d_cases(cases: &mut Vec<Case>) {
    let kinds = [
        ("linear", Kind::Linear),
        ("nearest", Kind::Nearest),
        ("nearest-up", Kind::NearestUp),
        ("previous", Kind::Previous),
        ("next", Kind::Next),
        ("zero", Kind::Spline(0)),
        ("slinear", Kind::Spline(1)),
        ("quadratic", Kind::Spline(2)),
        ("cubic", Kind::Spline(3)),
    ];
    for (name, kind) in kinds {
        let mk = move |fill: Fill, be: Option<bool>| {
            Interp1d::new(&IKX, &IKY, kind, fill, be, false).expect("interp1d")
        };
        let wide = || {
            let mut v = IKN.to_vec();
            v.extend([-1.0, 6.0]);
            v
        };
        cases.push(case(format!("ip.i1d_{name}"), move || {
            mk(Fill::Nan, None)
                .eval(&IKN)
                .map_or_else(|e| format!("'{}'", e.kind().name()), |v| list(&v))
        }));
        cases.push(case(format!("ip.i1d_{name}_fill"), move || {
            mk(Fill::Value(-9.0), Some(false))
                .eval(&wide())
                .map_or_else(|e| format!("'{}'", e.kind().name()), |v| list(&v))
        }));
        cases.push(case(format!("ip.i1d_{name}_pair"), move || {
            mk(Fill::Pair(-1.0, 7.0), Some(false))
                .eval(&wide())
                .map_or_else(|e| format!("'{}'", e.kind().name()), |v| list(&v))
        }));
        cases.push(case(format!("ip.i1d_{name}_extrap"), move || {
            mk(Fill::Extrapolate, None)
                .eval(&wide())
                .map_or_else(|e| format!("'{}'", e.kind().name()), |v| list(&v))
        }));
        cases.push(case(format!("ip.i1d_{name}_oob"), move || {
            err(mk(Fill::Nan, None).eval(&[-1.0, 2.0]))
        }));
    }
    cases.push(case("ip.i1d_nan", || {
        let f = Interp1d::new(&IKX, &IKY, Kind::Linear, Fill::Nan, None, false).expect("interp1d");
        f.eval(&[f64::NAN, 2.0])
            .map_or_else(|e| format!("'{}'", e.kind().name()), |v| list(&v))
    }));
    let xs = [0.0, 1.0, 2.5, 4.0, 5.5];
    let ys = [1.0, -0.5, 2.0, 0.3, 1.1];
    let pts = [0.0, 0.5, 1.0, 3.3, 5.5, 6.0, -1.0];
    cases.push(case("ip.lagrange", || {
        list(&ip::lagrange(&[0.0, 1.0, 2.5, 4.0], &[1.0, -0.5, 2.0, 0.3]))
    }));
    cases.push(case("ip.barycentric", move || {
        let p = ip::BarycentricInterpolator::new(&xs, &ys).expect("barycentric");
        list(&pts.iter().map(|&v| p.eval(v)).collect::<Vec<_>>())
    }));
    cases.push(case("ip.krogh", move || {
        let p = ip::KroghInterpolator::new(&xs, &ys).expect("krogh");
        list(&pts.iter().map(|&v| p.eval(v)).collect::<Vec<_>>())
    }));
}

fn rgi_grid() -> (Vec<Vec<f64>>, NdArray<f64>) {
    let gx = vec![0.0, 1.0, 2.5, 4.0];
    let gy = vec![0.5, 1.0, 2.0, 3.5, 5.0];
    let vals: Vec<f64> = gx
        .iter()
        .flat_map(|&a| gy.iter().map(move |&b| a * b + a * a - 0.3 * b))
        .collect();
    (
        vec![gx, gy],
        NdArray::from_vec(vals, &[4, 5]).expect("shape"),
    )
}

const RP: [[f64; 2]; 6] = [
    [0.5, 0.7],
    [1.0, 1.0],
    [2.0, 3.0],
    [3.9, 4.9],
    [0.0, 5.0],
    [1.7, 2.2],
];

fn points(extra: &[[f64; 2]]) -> Vec<Vec<f64>> {
    RP.iter().chain(extra).map(|p| p.to_vec()).collect()
}

fn grid_cases(cases: &mut Vec<Case>) {
    let run = |method: GridMethod, be: bool, fill: Option<f64>, extra: &'static [[f64; 2]]| {
        move || {
            let (g, v) = rgi_grid();
            ip::RegularGridInterpolator::new(g, v, method, be, fill)
                .and_then(|f| f.eval(&points(extra)))
                .map_or_else(|e| format!("'{}'", e.kind().name()), |v| list(&v))
        }
    };
    let out: &'static [[f64; 2]] = &[[-1.0, 2.0], [2.0, 9.0]];
    cases.push(case(
        "ip.rgi_linear",
        run(GridMethod::Linear, true, Some(f64::NAN), &[]),
    ));
    cases.push(case(
        "ip.rgi_nearest",
        run(GridMethod::Nearest, true, Some(f64::NAN), &[]),
    ));
    cases.push(case(
        "ip.rgi_fill",
        run(GridMethod::Linear, false, Some(-7.0), out),
    ));
    cases.push(case(
        "ip.rgi_extrap",
        run(GridMethod::Linear, false, None, out),
    ));
    cases.push(case("ip.rgi_oob", || {
        let (g, v) = rgi_grid();
        err(
            ip::RegularGridInterpolator::new(g, v, GridMethod::Linear, true, Some(f64::NAN))
                .and_then(|f| f.eval(&[vec![9.0, 1.0]])),
        )
    }));
    cases.push(case("ip.rgi_3d", || {
        let g3 = vec![
            vec![0.0, 1.0, 2.0],
            vec![0.0, 0.5, 1.5, 2.0],
            vec![1.0, 3.0],
        ];
        let mut vals = Vec::new();
        for &a in &g3[0] {
            for &b in &g3[1] {
                for &c in &g3[2] {
                    vals.push(a + 2.0 * b - 0.5 * c * a);
                }
            }
        }
        let v = NdArray::from_vec(vals, &[3, 4, 2]).expect("shape");
        let f = ip::RegularGridInterpolator::new(g3, v, GridMethod::Linear, true, Some(f64::NAN))
            .expect("rgi");
        f.eval(&[
            vec![0.5, 0.7, 2.0],
            vec![1.9, 1.9, 1.1],
            vec![1.0, 0.5, 3.0],
        ])
        .map_or_else(|e| format!("'{}'", e.kind().name()), |v| list(&v))
    }));
    let rbx: Vec<Vec<f64>> = vec![
        vec![0.0, 0.1],
        vec![1.0, 0.3],
        vec![0.4, 1.2],
        vec![1.5, 1.4],
        vec![0.9, 0.8],
        vec![0.2, 0.55],
        vec![1.2, 0.0],
        vec![0.7, 0.35],
    ];
    let rbd: Vec<f64> = rbx
        .iter()
        .map(|p| p[0] * 2.0 - p[1] + p[0] * p[1])
        .collect();
    let rbq: Vec<Vec<f64>> = vec![
        vec![0.5, 0.5],
        vec![1.0, 1.0],
        vec![0.1, 1.3],
        vec![0.9, 0.3],
    ];
    let kernels = [
        ("linear", RbfKernel::Linear, None),
        ("thin_plate_spline", RbfKernel::ThinPlateSpline, None),
        ("cubic", RbfKernel::Cubic, None),
        ("quintic", RbfKernel::Quintic, None),
        ("multiquadric", RbfKernel::Multiquadric, Some(1.5)),
        (
            "inverse_multiquadric",
            RbfKernel::InverseMultiquadric,
            Some(1.5),
        ),
        ("inverse_quadratic", RbfKernel::InverseQuadratic, Some(1.5)),
        ("gaussian", RbfKernel::Gaussian, Some(1.5)),
    ];
    for (name, kernel, eps) in kernels {
        for (suffix, smoothing, degree) in [
            ("", 0.0, None),
            ("_smooth", 0.1, None),
            ("_deg", 0.0, Some(2)),
        ] {
            let (rbx, rbd, rbq) = (rbx.clone(), rbd.clone(), rbq.clone());
            cases.push(case(format!("ip.rbf_{name}{suffix}"), move || {
                ip::RbfInterpolator::new(&rbx, &rbd, kernel, eps, degree, smoothing)
                    .and_then(|f| f.eval(&rbq))
                    .map_or_else(|e| format!("'{}'", e.kind().name()), |v| list(&v))
            }));
        }
    }
    cases.push(case("ip.rbf_no_eps", || {
        err(ip::RbfInterpolator::new(
            &[vec![0.0, 0.0], vec![1.0, 0.5], vec![0.3, 1.0]],
            &[1.0, 2.0, 3.0],
            RbfKernel::Gaussian,
            None,
            None,
            0.0,
        ))
    }));
}

const SPX: [f64; 10] = [0.0, 0.5, 1.1, 1.7, 2.2, 3.0, 3.4, 4.1, 5.0, 5.6];
const SPY: [f64; 10] = [0.3, -0.4, 0.9, 0.2, -0.7, 0.5, 1.2, -0.3, -1.1, 0.6];

fn fitpack(cases: &mut Vec<Case>) {
    use sci_rs::interpolate::{splantider, splder, splev, splint, splrep, sproot};
    for k in 1..=5_usize {
        cases.push(case(format!("ip.splrep_{k}"), move || {
            let tck = splrep(&SPX, &SPY, k, 0.0).expect("splrep");
            let q = [-0.5, 0.0, 0.3, 1.1, 2.5, 4.4, 5.6, 6.1];
            let evals: Vec<String> = (0..=k)
                .map(|d| list(&splev(&q, &tck, d).expect("splev")))
                .collect();
            let der = splder(&tck, 1).expect("splder");
            let anti = splantider(&tck, 1).expect("splantider");
            format!(
                "[{}, {}, {k}, [{}], {}, [{}, {}], [{}, {}, {}]]",
                list(&tck.t),
                list(&tck.c),
                evals.join(", "),
                splint(0.4, 4.9, &tck).expect("splint").py_repr(),
                list(&der.t),
                list(&der.c),
                list(&anti.t),
                list(&anti.c),
                anti.k
            )
        }));
    }
    cases.push(case("ip.ius", || {
        use sci_rs::interpolate::InterpolatedUnivariateSpline as Ius;
        let q = [-0.5, 0.0, 0.3, 1.1, 2.5, 4.4, 5.6, 6.1];
        let one = |k: usize| {
            let f = Ius::new(&SPX, &SPY, k).expect("ius");
            let roots = if k == 3 {
                f.roots().expect("roots")
            } else {
                Vec::new()
            };
            format!(
                "[{}, {}, {}, {}, {}, {}, {}, {}]",
                list(&f.eval(&q).expect("e")),
                list(&f.get_knots()),
                list(&f.get_coeffs()),
                list(&f.derivative(1).expect("d").eval(&q).expect("e")),
                if k >= 2 {
                    list(&f.derivative(2).expect("d").eval(&q).expect("e"))
                } else {
                    "[]".to_string()
                },
                f.integral(0.3, 4.9).expect("i").py_repr(),
                list(&f.antiderivative(1).expect("a").eval(&q).expect("e")),
                list(&roots)
            )
        };
        format!("[[{}]]", (1..=5).map(one).collect::<Vec<_>>().join(", "))
    }));
    cases.push(case("ip.spalde", || {
        let tck = ip::splrep(&SPX, &SPY, 3, 0.0).expect("splrep");
        format!(
            "[{}]",
            [0.0, 1.0, 2.5, 5.6]
                .iter()
                .map(|&x| list(&ip::spalde(x, &tck).expect("spalde")))
                .collect::<Vec<_>>()
                .join(", ")
        )
    }));
    cases.push(case("ip.interp_misc", || {
        let q = [-0.5, 0.0, 0.3, 1.1, 2.5, 4.4, 5.6, 6.1];
        let rx = [0.0, 0.5, 1.2, 2.0, 2.6, 3.5, 4.0];
        let ry = [0.0, 1.0, 1.5, 2.7, 3.0, 4.4];
        let z: Vec<f64> = rx
            .iter()
            .flat_map(|x: &f64| {
                ry.iter()
                    .map(move |y: &f64| x.sin() * (0.7 * y).cos() + 0.1 * x * y)
            })
            .collect();
        let zv = NdArray::from_vec(z, &[7, 6]).expect("z");
        let pts = vec![rx.to_vec(), ry.to_vec()];
        let xi = |n: usize| -> Vec<Vec<f64>> {
            [
                vec![0.3, 0.2],
                vec![1.7, 2.2],
                vec![3.9, 4.0],
                vec![5.0, 1.0],
            ][..n]
                .to_vec()
        };
        format!(
            "[{}, {}, {}, {}, {}, {}]",
            list(&ip::pchip_interpolate(&SPX, &SPY, &q, 0).expect("p")),
            list(&ip::pchip_interpolate(&SPX, &SPY, &q, 1).expect("p")),
            list(&ip::barycentric_interpolate(&SPX[..6], &SPY[..6], &q).expect("b")),
            list(&ip::krogh_interpolate(&SPX[..6], &SPY[..6], &q).expect("k")),
            list(
                &ip::interpn(
                    pts.clone(),
                    zv.clone(),
                    &xi(4),
                    ip::GridMethod::Linear,
                    false,
                    Some(f64::NAN)
                )
                .expect("i")
            ),
            list(&ip::interpn(pts, zv, &xi(3), ip::GridMethod::Nearest, true, None).expect("i"))
        )
    }));
    cases.push(case("ip.nd_interp", || {
        let pts: Vec<Vec<f64>> = [
            [0.12, 0.83],
            [0.91, 0.27],
            [0.38, 0.52],
            [0.77, 0.94],
            [0.05, 0.14],
            [0.62, 0.41],
            [0.29, 0.68],
            [0.84, 0.05],
            [0.47, 0.36],
            [0.96, 0.79],
            [0.21, 0.97],
            [0.58, 0.11],
            [0.33, 0.21],
            [0.71, 0.63],
            [0.52, 0.88],
            [0.15, 0.49],
        ]
        .iter()
        .map(|p| p.to_vec())
        .collect();
        let vals: Vec<f64> = pts
            .iter()
            .map(|p| (3.0 * p[0]).sin() + (2.0 * p[1]).cos() + p[0] * p[1])
            .collect();
        let q: Vec<Vec<f64>> = [
            [0.5, 0.5],
            [0.2, 0.2],
            [0.8, 0.7],
            [0.45, 0.9],
            [0.99, 0.99],
            [0.02, 0.5],
            [0.6, 0.3],
        ]
        .iter()
        .map(|p| p.to_vec())
        .collect();
        let a = ip::LinearNDInterpolator::new(pts.clone(), vals.clone(), f64::NAN)
            .expect("l")
            .eval(&q)
            .expect("e");
        let b = ip::LinearNDInterpolator::new(pts.clone(), vals.clone(), -1.0)
            .expect("l")
            .eval(&q)
            .expect("e");
        let c = ip::NearestNDInterpolator::new(pts, vals)
            .expect("n")
            .eval(&q)
            .expect("e");
        format!("[{}, {}, {}]", list(&a), list(&b), list(&c))
    }));
    cases.push(case("ip.sproot", || {
        let tck = splrep(&SPX, &SPY, 3, 0.0).expect("splrep");
        list(&sproot(&tck).expect("sproot"))
    }));
}

fn scatter(cases: &mut Vec<Case>) {
    use sci_rs::interpolate::{GridDataMethod, RectBivariateSpline, griddata};
    let rx: [f64; 7] = [0.0, 0.5, 1.2, 2.0, 2.6, 3.5, 4.0];
    let ry: [f64; 6] = [0.0, 1.0, 1.5, 2.7, 3.0, 4.4];
    let z: Vec<Vec<f64>> = rx
        .iter()
        .map(|x| {
            ry.iter()
                .map(|y| x.sin() * (0.7 * y).cos() + 0.1 * x * y)
                .collect()
        })
        .collect();
    for (kx, ky) in [(3, 3), (1, 1), (2, 3), (5, 4), (3, 1)] {
        let z = z.clone();
        cases.push(case(format!("ip.rbs_{kx}{ky}"), move || {
            let r = RectBivariateSpline::new(&rx, &ry, &z, kx, ky).expect("rbs");
            let g = r.grid(&[-0.5, 0.3, 1.7, 3.9, 4.0], &[0.2, 2.2, 4.0, 5.0]);
            let ev = |dx, dy, n: usize| {
                let (xs, ys) = ([0.3, 1.7, 3.9], [0.2, 2.2, 4.0]);
                (0..n)
                    .map(|i| r.ev(xs[i], ys[i], dx, dy))
                    .collect::<sci_rs::Result<Vec<f64>>>()
                    .map_or_else(|e| format!("'{}'", e.kind().name()), |v| list(&v))
            };
            format!(
                "[[{}], {}, {}, {}, {}]",
                g.iter().map(|row| list(row)).collect::<Vec<_>>().join(", "),
                ev(0, 0, 3),
                ev(1, 0, 2),
                ev(0, 1, 2),
                ev(1, 1, 2)
            )
        }));
    }
    cases.push(case("ip.griddata", || {
        let pts: Vec<Vec<f64>> = [
            [0.12, 0.83],
            [0.91, 0.27],
            [0.38, 0.52],
            [0.77, 0.94],
            [0.05, 0.14],
            [0.62, 0.41],
            [0.29, 0.68],
            [0.84, 0.05],
            [0.47, 0.36],
            [0.96, 0.79],
            [0.21, 0.97],
            [0.58, 0.11],
            [0.33, 0.21],
            [0.71, 0.63],
            [0.52, 0.88],
            [0.15, 0.49],
        ]
        .iter()
        .map(|p| p.to_vec())
        .collect();
        let vals: Vec<f64> = pts
            .iter()
            .map(|p| (3.0 * p[0]).sin() + (2.0 * p[1]).cos() + p[0] * p[1])
            .collect();
        let q: Vec<Vec<f64>> = [
            [0.5, 0.5],
            [0.2, 0.2],
            [0.8, 0.7],
            [0.45, 0.9],
            [0.99, 0.99],
            [0.02, 0.5],
            [0.6, 0.3],
        ]
        .iter()
        .map(|p| p.to_vec())
        .collect();
        let a = griddata(&pts, &vals, &q, GridDataMethod::Linear, f64::NAN).expect("griddata");
        let b = griddata(&pts, &vals, &q, GridDataMethod::Linear, -1.0).expect("griddata");
        let c = griddata(&pts, &vals, &q, GridDataMethod::Nearest, f64::NAN).expect("griddata");
        format!("[{}, {}, {}]", list(&a), list(&b), list(&c))
    }));
}

fn smoothing_cases(cases: &mut Vec<Case>) {
    let sx = vec![0.0, 0.4, 1.1, 1.5, 2.3, 3.0, 3.2, 4.1, 4.4, 5.0, 5.9, 6.5];
    let sy = vec![
        0.1, 0.9, 1.2, 0.7, -0.2, -0.6, 0.1, 0.8, 1.3, 0.9, 0.2, -0.4,
    ];
    for lam in [1e-4, 1e-2, 1.0, 100.0] {
        let (x, y) = (sx.clone(), sy.clone());
        cases.push(case(format!("ip.smooth_{}", lam.py_repr()), move || {
            let b = ip::make_smoothing_spline(&x, &y, None, lam).expect("smooth");
            let g = bgrid(0.0, 6.5);
            format!("[{}, {}, {}]", list(&b.c), bat(&b, &g, 0), bat(&b, &g, 2))
        }));
    }
    cases.push(case("ip.smooth_w", move || {
        let w: Vec<f64> = (0..12).map(|i| 1.0 + f64::from(i % 3)).collect();
        let b = ip::make_smoothing_spline(&sx, &sy, Some(&w), 0.05).expect("smooth");
        format!("[{}]", list(&b.c))
    }));
    let xi = vec![0.0, 1.0, 2.5, 4.0];
    let sets: [(&str, Vec<Vec<f64>>); 3] = [
        (
            "2",
            vec![
                vec![1.0, 2.0],
                vec![0.0, -1.0],
                vec![3.0, 0.5],
                vec![2.0, 1.0],
            ],
        ),
        (
            "3",
            vec![
                vec![1.0, 2.0, 0.5],
                vec![0.0, -1.0, 1.0],
                vec![3.0, 0.5, -2.0],
                vec![2.0, 1.0, 0.0],
            ],
        ),
        ("1", vec![vec![1.0], vec![0.0], vec![3.0], vec![2.0]]),
    ];
    for (nm, yi) in sets {
        let xi = xi.clone();
        cases.push(case(format!("ip.bpoly_deriv{nm}"), move || {
            let p = ip::BPoly::from_derivatives(&xi, &yi, Extrapolate::Yes).expect("bpoly");
            let g = bgrid(0.0, 4.0);
            let d = p.derivative(1);
            let rows: Vec<String> = p.c.iter().map(|r| list(r)).collect();
            format!(
                "[[{}], {}, {}, {}, {}]",
                rows.join(", "),
                list(&p.eval_all(&g)),
                list(&d.eval_all(&g)),
                p.integrate(0.3, 3.7).expect("int").py_repr(),
                p.integrate(-1.0, 5.0).expect("int").py_repr()
            )
        }));
    }
    cases.push(case("ip.bpoly_power", || {
        let pp = PPoly::new(
            vec![
                vec![1.0, -0.5, 2.0],
                vec![0.3, 0.2, -1.0],
                vec![2.0, 1.0, 0.0],
                vec![-1.0, 0.5, 1.0],
            ],
            vec![0.0, 1.0, 2.5, 4.0],
            Extrapolate::Yes,
        )
        .expect("pp");
        let p = ip::BPoly::from_power_basis(&pp).expect("bpoly");
        let g = bgrid(0.0, 4.0);
        let rows: Vec<String> = p.c.iter().map(|r| list(r)).collect();
        format!(
            "[[{}], {}, {}]",
            rows.join(", "),
            list(&p.eval_all(&g)),
            list(&pp.eval_all(&g))
        )
    }));
}

fn rational_cases(cases: &mut Vec<Case>) {
    use ip::RbfFunction;
    let fhx = vec![0.0, 0.35, 0.8, 1.1, 1.9, 2.4, 3.0, 3.3, 4.1, 4.6, 5.2, 6.0];
    let fhy: Vec<f64> = fhx
        .iter()
        .map(|x: &f64| (-x / 3.0).exp() * (1.5 * x).sin())
        .collect();
    let (fx, fy) = (fhx.clone(), fhy.clone());
    cases.push(case("ip.floater_hormann", move || {
        let q = [-0.5, 0.0, 0.2, 1.1, 2.7, 3.3, 5.5, 6.0, 7.0];
        let mut out: Vec<String> = [0usize, 1, 3, 5, 11]
            .iter()
            .map(|&d| list(&ip::floater_hormann(&fx, &fy, d).unwrap().eval_all(&q)))
            .collect();
        out.push(list(&ip::floater_hormann(&fx, &fy, 3).unwrap().weights));
        format!("[{}]", out.join(", "))
    }));
    cases.push(case("ip.aaa", || {
        let z: Vec<f64> = (0..61).map(|i| -1.0 + 2.0 * f64::from(i) / 60.0).collect();
        let q = [-0.95, -0.5, -0.123, 0.0, 0.37, 0.81, 1.0];
        let runge: Vec<f64> = z.iter().map(|x| x.exp() / (1.0 + 25.0 * x * x)).collect();
        let kink: Vec<f64> = z.iter().map(|x| x.abs() + 0.1).collect();
        let tanh: Vec<f64> = z.iter().map(|x| (5.0 * x).tanh()).collect();
        let runs: [(&[f64], Option<f64>, usize); 4] = [
            (&runge, None, 100),
            (&runge, Some(1e-6), 100),
            (&kink, None, 12),
            (&tanh, Some(1e-9), 100),
        ];
        let out: Vec<String> = runs
            .iter()
            .map(|(f, rtol, mt)| {
                let a = ip::aaa(&z, f, *rtol, *mt).unwrap();
                format!(
                    "[{}, {}, {}, {}]",
                    list(&a.rational.support_points),
                    list(&a.rational.support_values),
                    list(&a.rational.eval_all(&q)),
                    list(&a.errors)
                )
            })
            .collect();
        format!("[{}]", out.join(", "))
    }));
    cases.push(case("ip.rbf_legacy", || {
        let x1 = [0.0, 0.5, 1.2, 2.0, 2.9, 3.5, 4.4];
        let d1: Vec<f64> = x1.iter().map(|x: &f64| x.sin() + 0.2 * x).collect();
        let p1: Vec<Vec<f64>> = x1.iter().map(|x| vec![*x]).collect();
        let q1 = [0.25, 1.0, 2.5, 4.0, -0.5];
        let p2: Vec<Vec<f64>> = [
            [0.0, 0.0],
            [1.0, 0.2],
            [0.4, 1.1],
            [1.5, 1.4],
            [0.7, 0.5],
            [-0.3, 0.9],
            [1.1, -0.4],
            [0.2, -0.6],
        ]
        .iter()
        .map(|r| r.to_vec())
        .collect();
        let v2 = [0.5, 1.3, -0.4, 0.9, 2.0, -1.1, 0.3, 0.7];
        let q2 = [[0.5, 0.5], [1.0, 1.0], [-0.1, 0.3], [0.9, -0.2]];
        let mut out = Vec::new();
        for f in [
            RbfFunction::Multiquadric,
            RbfFunction::Inverse,
            RbfFunction::Gaussian,
            RbfFunction::Linear,
            RbfFunction::Cubic,
            RbfFunction::Quintic,
            RbfFunction::ThinPlate,
        ] {
            for (eps, smooth) in [(None, 0.0), (Some(1.3), 0.0), (None, 0.1)] {
                let r1 = ip::Rbf::new(&p1, &d1, f, eps, smooth).unwrap();
                let r2 = ip::Rbf::new(&p2, &v2, f, eps, smooth).unwrap();
                out.push(format!(
                    "[{}, {}, {}]",
                    list(&q1.iter().map(|&x| r1.eval(&[x])).collect::<Vec<_>>()),
                    list(&q2.iter().map(|q| r2.eval(q)).collect::<Vec<_>>()),
                    r1.epsilon.py_repr()
                ));
            }
        }
        format!("[{}]", out.join(", "))
    }));
    cases.push(case("ip.insert", || {
        let x = [0.0, 0.7, 1.4, 2.2, 3.1, 3.8, 4.5, 5.3, 6.0];
        let y: Vec<f64> = x.iter().map(|v: &f64| v.cos() + 0.1 * v).collect();
        let mut out = Vec::new();
        for k in 1..=4usize {
            let t = ip::splrep(&x, &y, k, 0.0).unwrap();
            let jobs = [
                (2.5, 1usize),
                (2.5, 2),
                (1.4, 1),
                (4.0, if k > 3 { 3 } else { 1 }),
                (0.3, 1),
                (5.9, if k > 2 { 2 } else { 1 }),
            ];
            for (x0, m) in jobs {
                out.push(match ip::insert(x0, &t, m) {
                    Ok(n) => {
                        let used = n.t.len() - k - 1;
                        format!("[{}, {}, {}]", list(&n.t), list(&n.c[..used]), n.k)
                    }
                    Err(e) => e.kind().name().to_string(),
                });
            }
        }
        format!("[{}]", out.join(", "))
    }));
}

fn nd_cases(cases: &mut Vec<Case>) {
    use sci_rs::interpolate::{NdBSpline, NdPPoly};
    cases.push(case("ip.nd_splines", || {
        let t = vec![
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 3.0, 3.0, 3.0],
            vec![0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 2.0],
        ];
        let c: Vec<f64> = (0..24)
            .map(|i| f64::from(i) * 0.1 + f64::from(i).sin())
            .collect();
        let b = NdBSpline::new(t, c, vec![3, 2]).expect("b");
        let pts = [
            [0.5, 0.3],
            [2.5, 1.7],
            [1.0, 1.0],
            [3.0, 2.0],
            [0.0, 0.0],
            [3.5, 2.5],
            [-0.5, 1.0],
        ];
        let bs = |nu: Option<[usize; 2]>| {
            list(
                &pts.iter()
                    .map(|p| {
                        b.eval(p, nu.as_ref().map(<[usize; 2]>::as_slice))
                            .expect("e")
                    })
                    .collect::<Vec<_>>(),
            )
        };
        let cp: Vec<f64> = (0..36).map(|i| f64::from(i) * 0.3 - 1.0).collect();
        let xs = vec![vec![0.0, 1.0, 2.0], vec![0.0, 1.0, 3.0, 4.0]];
        let p = NdPPoly::new(cp.clone(), vec![3, 2], xs.clone(), true).expect("p");
        let q = NdPPoly::new(cp, vec![3, 2], xs, false).expect("q");
        let ppts = [
            [0.5, 0.3],
            [1.5, 3.2],
            [2.0, 4.0],
            [0.0, 0.0],
            [2.5, 1.0],
            [-1.0, 5.0],
        ];
        let ps = |d: &NdPPoly, nu: Option<[usize; 2]>| {
            list(
                &ppts
                    .iter()
                    .map(|p| {
                        d.eval(p, nu.as_ref().map(<[usize; 2]>::as_slice))
                            .expect("e")
                    })
                    .collect::<Vec<_>>(),
            )
        };
        format!(
            "[{}]",
            [
                bs(None),
                bs(Some([1, 0])),
                bs(Some([0, 2])),
                bs(Some([2, 1])),
                ps(&p, None),
                ps(&p, Some([1, 0])),
                ps(&p, Some([1, 1])),
                ps(&p, Some([0, 1])),
                ps(&q, None),
            ]
            .join(", ")
        )
    }));
}

fn all_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    nd_cases(&mut cases);
    smoothing_cases(&mut cases);
    rational_cases(&mut cases);
    bspline_cases(&mut cases);
    interp1d_cases(&mut cases);
    grid_cases(&mut cases);
    fitpack(&mut cases);
    scatter(&mut cases);
    for n in [2usize, 3, 4, 6, 9] {
        for (name, bc) in bcs() {
            if name == "periodic" && n < 3 {
                continue;
            }
            cases.push(case(format!("ip.cs_{n}_{name}"), move || {
                let x = &X[..n];
                let mut y = Y[..n].to_vec();
                if name == "periodic" {
                    y[n - 1] = y[0];
                }
                let cs = ip::cubic_spline(x, &y, bc, None).expect("spline");
                let t = grid(x);
                let (a, b) = (x[0], x[n - 1]);
                let roots = cs.roots(true, Some(Extrapolate::No)).expect("roots");
                format!(
                    "[{}, {}, {}, {}, {}, {}, {}, {}, {}, {}]",
                    at(&cs, &t, 0),
                    at(&cs, &t, 1),
                    at(&cs, &t, 2),
                    at(&cs, &t, 3),
                    cs.integrate(a, b, None).expect("integral").py_repr(),
                    cs.integrate(a + 0.1, b - 0.2, None)
                        .expect("integral")
                        .py_repr(),
                    cs.integrate(b + 0.3, a - 0.4, None)
                        .expect("integral")
                        .py_repr(),
                    at(&cs.antiderivative(1), &t, 0),
                    at(&cs.derivative(2), &t, 0),
                    list(&roots)
                )
            }));
        }
        cases.push(case(format!("ip.pchip_{n}"), move || {
            let x = &X[..n];
            let p = ip::pchip(x, &Y[..n], None).expect("pchip");
            let t = grid(x);
            format!(
                "[{}, {}, {}]",
                at(&p, &t, 0),
                at(&p, &t, 1),
                p.integrate(x[0], x[n - 1], None)
                    .expect("integral")
                    .py_repr()
            )
        }));
        cases.push(case(format!("ip.akima_{n}"), move || {
            let x = &X[..n];
            let p = ip::akima(x, &Y[..n], false, None).expect("akima");
            let t = grid(x);
            format!("[{}, {}]", at(&p, &t, 0), at(&p, &t, 1))
        }));
        cases.push(case(format!("ip.makima_{n}"), move || {
            let x = &X[..n];
            let p = ip::akima(x, &Y[..n], true, Some(Extrapolate::Yes)).expect("makima");
            let t = grid(x);
            format!("[{}, {}]", at(&p, &t, 0), at(&p, &t, 1))
        }));
        cases.push(case(format!("ip.hermite_{n}"), move || {
            let x = &X[..n];
            let d: Vec<f64> = Y[..n].iter().map(|v| 0.5 * v).collect();
            let p = ip::cubic_hermite_spline(x, &Y[..n], &d, Extrapolate::Yes).expect("hermite");
            let t = grid(x);
            format!("[{}, {}]", at(&p, &t, 0), at(&p, &t, 2))
        }));
    }
    cases.push(case("ip.cs_bad_x", || {
        err(ip::cubic_spline(
            &[0.0, 1.0, 1.0],
            &[1.0, 2.0, 3.0],
            (CubicBc::NotAKnot, CubicBc::NotAKnot),
            None,
        ))
    }));
    cases.push(case("ip.cs_bad_periodic", || {
        err(ip::cubic_spline(
            &[0.0, 1.0, 2.0],
            &[1.0, 2.0, 3.0],
            (CubicBc::Periodic, CubicBc::Periodic),
            None,
        ))
    }));
    cases.push(case("ip.cs_bad_len", || {
        err(ip::cubic_spline(
            &[0.0, 1.0, 2.0],
            &[1.0, 2.0],
            (CubicBc::NotAKnot, CubicBc::NotAKnot),
            None,
        ))
    }));
    cases
}

#[test]
fn matches_scipy() {
    check_by(|n| n.starts_with("ip."), &all_cases());
}
