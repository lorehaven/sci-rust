//! `sci_rs::integrate` against `scipy.integrate`: adaptive quadrature, multiple integrals, integration of sampled data.

use std::f64::consts::PI;

use num_rs::ndarray::NdArray;
use python_array::prelude::PyRepr;
use sci_rs::integrate::{self as si, IvpOptions, Method, Spacing};

use super::golden::{Case, arr, check_by};

type Integrand = (&'static str, fn(f64) -> f64, f64, f64);

const INF: f64 = f64::INFINITY;

fn case(name: impl Into<String>, run: impl Fn() -> String + 'static) -> Case {
    (name.into(), Box::new(run))
}

const QUADS: [Integrand; 16] = [
    ("sin", f64::sin, 0.0, PI),
    ("gauss", |x| (-x * x).exp(), -INF, INF),
    ("invsqrt", |x| 1.0 / x.sqrt(), 0.0, 1.0),
    ("log", f64::ln, 0.0, 1.0),
    ("xexp", |x| x * (-x).exp(), 0.0, INF),
    ("expneg", f64::exp, -INF, 0.0),
    ("cos100", |x| (100.0 * x).cos(), 0.0, 1.0),
    ("kink", |x| (x - 0.3).abs(), 0.0, 1.0),
    ("lorentz", |x| 1.0 / (1.0 + x * x), -INF, INF),
    ("reversed", f64::sin, PI, 0.0),
    ("pow09", |x| x.powf(-0.9), 0.0, 1.0),
    ("expsin", |x| (-x).exp() * x.sin(), 0.0, INF),
    ("peak", |x| 1.0 / ((x - 0.3).powi(2) + 0.0001), 0.0, 1.0),
    ("poly", |x| x.powi(5) - 3.0 * x * x + 1.0, -1.0, 2.0),
    ("sqrtsing", |x| (x - 0.5).abs().sqrt(), 0.0, 1.0),
    ("zero", f64::sin, 1.0, 1.0),
];

const IY: [f64; 11] = [0.3, -1.2, 2.5, 0.0, 1.1, -0.7, 3.3, 0.9, 1.7, -2.2, 0.4];
const IX: [f64; 11] = [0.0, 0.3, 0.5, 1.1, 1.2, 2.0, 2.4, 3.1, 3.3, 4.0, 4.1];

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

fn lane(n: usize) -> NdArray<f64> {
    NdArray::from_values(IY[..n].to_vec())
}

fn flat(a: sci_rs::Result<NdArray<f64>>) -> String {
    a.map_or_else(
        |e| e.kind().name().to_string(),
        |v| v.to_vec().first().copied().unwrap_or(f64::NAN).py_repr(),
    )
}

fn grid() -> NdArray<f64> {
    NdArray::from_vec((0..12).map(|i| f64::from(i * i)).collect(), &[3, 4]).expect("shape")
}

type Rhs = fn(f64, &[f64]) -> Vec<f64>;
type Problem = (&'static str, Rhs, (f64, f64), Vec<f64>);

fn odes() -> Vec<Problem> {
    vec![
        ("decay", |_, y| vec![-0.5 * y[0]], (0.0, 5.0), vec![2.0]),
        ("osc", |_, y| vec![y[1], -y[0]], (0.0, 10.0), vec![1.0, 0.0]),
        (
            "lv",
            |_, y| vec![1.5 * y[0] - y[0] * y[1], -3.0 * y[1] + y[0] * y[1]],
            (0.0, 8.0),
            vec![10.0, 5.0],
        ),
        (
            "vdp",
            |_, y| vec![y[1], (1.0 - y[0] * y[0]) * y[1] - y[0]],
            (0.0, 12.0),
            vec![2.0, 0.0],
        ),
        ("back", |t, y| vec![-y[0] + t.sin()], (6.0, 0.0), vec![1.0]),
        (
            "lorenz",
            |_, y| {
                vec![
                    10.0 * (y[1] - y[0]),
                    y[0] * (28.0 - y[2]) - y[1],
                    y[0] * y[1] - 8.0 / 3.0 * y[2],
                ]
            },
            (0.0, 2.0),
            vec![1.0, 1.0, 1.0],
        ),
        (
            "robertson",
            |_, y| {
                vec![
                    -0.04 * y[0] + 1e4 * y[1] * y[2],
                    0.04 * y[0] - 1e4 * y[1] * y[2] - 3e7 * y[1] * y[1],
                    3e7 * y[1] * y[1],
                ]
            },
            (0.0, 40.0),
            vec![1.0, 0.0, 0.0],
        ),
        (
            "stiffvdp",
            |_, y| vec![y[1], 50.0 * (1.0 - y[0] * y[0]) * y[1] - y[0]],
            (0.0, 30.0),
            vec![2.0, 0.0],
        ),
    ]
}

fn ivp_text(r: &si::OdeResult, with_status: bool) -> String {
    let rows: Vec<String> = (0..r.y.shape()[0])
        .map(|i| {
            let nt = r.y.shape()[1];
            let v = r.y.to_vec();
            format!(
                "[{}]",
                v[i * nt..(i + 1) * nt]
                    .iter()
                    .map(PyRepr::py_repr)
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })
        .collect();
    let t = format!(
        "[{}]",
        r.t.iter()
            .map(PyRepr::py_repr)
            .collect::<Vec<_>>()
            .join(", ")
    );
    if with_status {
        format!("[{t}, [{}], {}, {}]", rows.join(", "), r.nfev, r.status)
    } else {
        format!("[{t}, [{}], {}]", rows.join(", "), r.nfev)
    }
}

fn odeint_cases(cases: &mut Vec<Case>) {
    let rows = |m: Vec<Vec<f64>>| {
        format!(
            "[{}]",
            m.iter()
                .map(|r| {
                    format!(
                        "[{}]",
                        r.iter().map(PyRepr::py_repr).collect::<Vec<_>>().join(", ")
                    )
                })
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    cases.push(case("it.lebedev", || {
        let list = |v: &[f64]| {
            format!(
                "[{}]",
                v.iter().map(PyRepr::py_repr).collect::<Vec<_>>().join(", ")
            )
        };
        let mut parts: Vec<String> = [3usize, 5, 7, 9, 15, 23, 29, 41, 59, 89, 131]
            .iter()
            .map(|&n| {
                let (x, w) = si::lebedev_rule(n).expect("lebedev");
                let cols = |r: std::ops::Range<usize>| {
                    format!(
                        "[{}]",
                        (0..3)
                            .map(|c| list(&x[r.clone()].iter().map(|p| p[c]).collect::<Vec<_>>()))
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                };
                let q: f64 = x
                    .iter()
                    .zip(&w)
                    .map(|(p, w)| w * (p[0] * p[0] + p[1] * p[1] - p[2] * p[2]))
                    .sum();
                let q4: f64 = x.iter().zip(&w).map(|(p, w)| w * p[0].powi(4)).sum();
                let k = x.len();
                format!(
                    "[{}, {}, {}, {}, {}, {}, {}, {}]",
                    k,
                    w.iter().sum::<f64>().py_repr(),
                    cols(0..4),
                    cols(k - 3..k),
                    list(&w[..4]),
                    list(&w[k - 2..]),
                    q.py_repr(),
                    q4.py_repr()
                )
            })
            .collect();
        parts.push(if si::lebedev_rule(4).is_err() {
            "'NotImplementedError'".to_string()
        } else {
            "'ok'".to_string()
        });
        format!("[{}]", parts.join(", "))
    }));
    cases.push(case("it.qmc_quad", || {
        use sci_rs::stats::Sobol;
        let run = |f: &dyn Fn(&[Vec<f64>]) -> Vec<f64>,
                   a: &[f64],
                   b: &[f64],
                   ne: usize,
                   np: usize,
                   d: usize,
                   seed: u128| {
            let q = si::qmc_quad(
                f,
                a,
                b,
                ne,
                np,
                Sobol::new(d, true, None, seed).expect("sobol"),
            )
            .expect("qmc_quad");
            format!("[{}, {}]", q.integral.py_repr(), q.standard_error.py_repr())
        };
        let f1 = |x: &[Vec<f64>]| -> Vec<f64> {
            (0..x[0].len())
                .map(|k| (-x[0][k].powi(2) - x[1][k].powi(2)).exp())
                .collect()
        };
        let f2 = |x: &[Vec<f64>]| -> Vec<f64> {
            (0..x[0].len()).map(|k| x[0][k].sin() * x[1][k]).collect()
        };
        let f3 = |x: &[Vec<f64>]| -> Vec<f64> {
            (0..x[0].len())
                .map(|k| x[0][k].powi(2) + x[1][k] * x[2][k])
                .collect()
        };
        format!(
            "[{}, {}, {}]",
            run(&f1, &[0.0, 0.0], &[1.0, 2.0], 4, 256, 2, 3),
            run(&f2, &[2.0, 0.0], &[0.0, 3.0], 3, 128, 2, 9),
            run(&f3, &[0.0; 3], &[1.0; 3], 5, 64, 3, 1)
        )
    }));
    cases.push(case("it.cubature", || {
        use si::{CubatureRule, cubature};
        let inf = f64::INFINITY;
        let go = |f: &dyn Fn(&[f64]) -> f64,
                  a: &[f64],
                  b: &[f64],
                  rule: CubatureRule,
                  rtol: f64,
                  max: Option<usize>,
                  pts: &[Vec<f64>]| {
            let r = cubature(f, a, b, rule, rtol, 0.0, max, pts).expect("cubature");
            format!(
                "[{}, {}, '{}', {}]",
                r.estimate.py_repr(),
                r.error.py_repr(),
                r.status,
                r.subdivisions
            )
        };
        let gk = CubatureRule::Gk21;
        let parts = [
            go(
                &|x| x[0].sin() * x[0].exp(),
                &[0.0],
                &[3.0],
                gk,
                1e-8,
                Some(10000),
                &[],
            ),
            go(
                &|x| x[0].sin() * x[1],
                &[0.0, 0.0],
                &[2.0, 3.0],
                CubatureRule::GenzMalik,
                1e-8,
                Some(10000),
                &[],
            ),
            go(
                &|x| (-x[0] * x[0] - x[1] * x[1]).exp(),
                &[0.0, 0.0],
                &[inf, inf],
                gk,
                1e-8,
                Some(10000),
                &[],
            ),
            go(
                &|x| (-x[0] * x[0]).exp(),
                &[-inf],
                &[inf],
                gk,
                1e-8,
                Some(10000),
                &[],
            ),
            go(
                &|x| 1.0 / (1.0 + x[0] * x[0] + x[1] * x[1] + x[2] * x[2]),
                &[0.0; 3],
                &[1.0; 3],
                CubatureRule::Gk15,
                1e-8,
                Some(10000),
                &[],
            ),
            go(
                &|x| (x[0] - 0.3).abs(),
                &[0.0],
                &[1.0],
                gk,
                1e-8,
                Some(10000),
                &[vec![0.3]],
            ),
            go(
                &|x| x[0] * x[1],
                &[1.0, 3.0],
                &[0.0, 1.0],
                gk,
                1e-8,
                Some(10000),
                &[],
            ),
            go(
                &|x| x[0].ln() * x[1].ln(),
                &[0.0, 0.0],
                &[1.0, 1.0],
                gk,
                1e-6,
                Some(40),
                &[],
            ),
        ];
        format!("[{}]", parts.join(", "))
    }));
    cases.push(case("it.solve_bvp", || {
        use sci_rs::integrate::{BvpOptions, BvpResult, Mat, solve_bvp};
        let pack = |r: &BvpResult, xs: &[f64]| -> String {
            let mat = |m: &Mat| {
                format!(
                    "[{}]",
                    m.iter().map(|row| list(row)).collect::<Vec<_>>().join(", ")
                )
            };
            let at = |d: usize| {
                let n = r.y.len();
                let cols: Vec<Vec<f64>> = xs.iter().map(|&x| r.sol.eval(x, d)).collect();
                format!(
                    "[{}]",
                    (0..n)
                        .map(|i| list(&cols.iter().map(|c| c[i]).collect::<Vec<_>>()))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            };
            format!(
                "[{}, {}, {}, {}, {}, {}, {}, {}, {}]",
                list(&r.x),
                mat(&r.y),
                mat(&r.yp),
                list(&r.rms_residuals),
                r.niter,
                r.status,
                r.p.as_ref().map_or_else(|| "None".to_string(), |p| list(p)),
                at(0),
                at(1)
            )
        };
        let f1 = |_x: &[f64], y: &Mat, _p: &[f64]| -> Mat {
            vec![y[1].clone(), y[0].iter().map(|v| -v.exp()).collect()]
        };
        let b1 = |ya: &[f64], yb: &[f64], _p: &[f64]| vec![ya[0], yb[0]];
        let x: Vec<f64> = (0..5).map(|i| f64::from(i) / 4.0).collect();
        let xs: Vec<f64> = (0..9).map(|i| f64::from(i) / 8.0).collect();
        let zero = vec![vec![0.0; 5]; 2];
        let mut rows = Vec::new();
        let o = BvpOptions::default();
        rows.push(pack(
            &solve_bvp(&f1, &b1, &x, &zero, None, None, &o).expect("a"),
            &xs,
        ));
        let mut y3 = zero.clone();
        y3[0] = vec![3.0; 5];
        rows.push(pack(
            &solve_bvp(&f1, &b1, &x, &y3, None, None, &o).expect("b"),
            &xs,
        ));
        let f2 = |_x: &[f64], y: &Mat, p: &[f64]| -> Mat {
            vec![
                y[1].clone(),
                y[0].iter().map(|v| -p[0] * p[0] * v).collect(),
            ]
        };
        let b2 = |ya: &[f64], yb: &[f64], p: &[f64]| vec![ya[0], yb[0], ya[1] - p[0]];
        let mut y2 = zero.clone();
        y2[0] = vec![1.0; 5];
        rows.push(pack(
            &solve_bvp(&f2, &b2, &x, &y2, Some(&[6.0]), None, &o).expect("c"),
            &xs,
        ));
        let f3 = |_x: &[f64], y: &Mat, _p: &[f64]| -> Mat {
            vec![y[1].clone(), y[0].iter().map(|v| -v).collect()]
        };
        let b3 = |ya: &[f64], yb: &[f64], _p: &[f64]| vec![ya[1], yb[0] - 0.5];
        let x3: Vec<f64> = (0..7).map(|i| f64::from(i) / 6.0).collect();
        let mut y3b = vec![vec![0.0; 7]; 2];
        y3b[0] = vec![1.0; 7];
        let sm = vec![vec![0.0, 0.0], vec![0.0, -1.0]];
        let o6 = BvpOptions {
            tol: 1e-6,
            ..BvpOptions::default()
        };
        rows.push(pack(
            &solve_bvp(&f3, &b3, &x3, &y3b, None, Some(&sm), &o6).expect("d"),
            &xs,
        ));
        rows.push(pack(
            &solve_bvp(&f1, &b1, &x, &zero, None, None, &o6).expect("e"),
            &xs,
        ));
        let o8 = BvpOptions {
            tol: 1e-8,
            max_nodes: 20,
            bc_tol: None,
        };
        let r = solve_bvp(&f1, &b1, &x, &zero, None, None, &o8).expect("f");
        rows.push(format!("[{}, {}, {}]", r.status, list(&r.x), r.niter));
        format!("[{}]", rows.join(", "))
    }));
    cases.push(case("it.ode_solver", || {
        use si::{IvpOptions, Lsoda, Method, OdeSolver, SolverStatus};
        let f = |_t: f64, y: &[f64]| vec![y[1], -y[0] - 0.1 * y[1]];
        let list = |v: &[f64]| {
            format!(
                "[{}]",
                v.iter().map(PyRepr::py_repr).collect::<Vec<_>>().join(", ")
            )
        };
        let opts = |m: Method| IvpOptions {
            method: m,
            rtol: 1e-6,
            atol: 1e-9,
            ..IvpOptions::default()
        };
        let run = |m: Method| {
            let mut s = OdeSolver::new(f, 0.0, &[1.0, 0.0], 5.0, &opts(m)).expect("s");
            let mut rows: Vec<String> = Vec::new();
            while s.status() == SolverStatus::Running {
                s.step();
                let d = s.dense_output().expect("d");
                let mid = d.call(0.5 * (d.t_old() + d.t()));
                rows.push(format!(
                    "[{}, {}, {}]",
                    s.t().py_repr(),
                    list(&s.y()),
                    list(&mid)
                ));
            }
            let n = rows.len();
            format!(
                "['finished', [{}], [{}], {}]",
                rows[..6].join(", "),
                rows[n - 2..].join(", "),
                n
            )
        };
        let mut parts: Vec<String> = [
            Method::Rk45,
            Method::Rk23,
            Method::Dop853,
            Method::Radau,
            Method::Bdf,
        ]
        .map(run)
        .to_vec();
        let o = IvpOptions {
            method: Method::Dop853,
            rtol: 1e-6,
            atol: 1e-9,
            dense_output: true,
            ..IvpOptions::default()
        };
        let sol = si::solve_ivp(f, (0.0, 5.0), &[1.0, 0.0], &o)
            .expect("sol")
            .sol
            .expect("dense");
        parts.push(format!(
            "[{}]",
            [0.0, 0.7, 2.5, 4.99, 5.0]
                .iter()
                .map(|&t| list(&sol.call(t)))
                .collect::<Vec<_>>()
                .join(", ")
        ));
        let o2 = IvpOptions {
            method: Method::Rk45,
            rtol: 1e-6,
            atol: 1e-9,
            dense_output: true,
            ..IvpOptions::default()
        };
        let sol2 = si::solve_ivp(f, (5.0, 0.0), &[0.3, -0.2], &o2)
            .expect("sol2")
            .sol
            .expect("dense");
        parts.push(format!(
            "[{}]",
            [5.0, 3.3, 0.1, 0.0]
                .iter()
                .map(|&t| list(&sol2.call(t)))
                .collect::<Vec<_>>()
                .join(", ")
        ));
        let lo = IvpOptions {
            rtol: 1e-9,
            atol: 1e-12,
            ..IvpOptions::default()
        };
        let mut l = Lsoda::new(f, 0.0, &[1.0, 0.0], 5.0, &lo).expect("l");
        while l.status() == SolverStatus::Running {
            l.step();
        }
        parts.push(format!("['finished', {}]", list(&l.y())));
        format!("[{}]", parts.join(", "))
    }));
    cases.push(case("it.ode_class", || {
        use num_core::Complex;
        let list = |v: &[f64]| {
            format!(
                "[{}]",
                v.iter().map(PyRepr::py_repr).collect::<Vec<_>>().join(", ")
            )
        };
        use si::{ComplexOde, Integrator, Ode};
        let rhs = |_t: f64, y: &[f64]| vec![y[1], -y[0]];
        let mut o = Ode::new(rhs)
            .set_integrator(Integrator::Dopri5, 1e-11, 1e-12)
            .set_initial_value(&[1.0, 0.0], 0.0);
        let a: Vec<String> = [1.0, 2.5, 4.0, 10.0]
            .iter()
            .map(|&t| list(&o.integrate(t).expect("a")))
            .collect();
        let mut o = Ode::new(rhs)
            .set_integrator(Integrator::Dop853, 1e-12, 1e-13)
            .set_initial_value(&[0.5, 1.0], 2.0);
        let b: Vec<String> = [1.0, 0.0, -1.5]
            .iter()
            .map(|&t| list(&o.integrate(t).expect("b")))
            .collect();
        let mut c = ComplexOde::new(|_t, y: &[Complex<f64>]| {
            vec![
                Complex::new(0.0, 1.0) * y[0],
                Complex::new(0.0, -2.0) * y[1],
            ]
        })
        .set_integrator(Integrator::Dopri5, 1e-11, 1e-12)
        .set_initial_value(&[Complex::new(1.0, 0.0), Complex::new(1.0, 1.0)], 0.0);
        let d: Vec<String> = [0.5, 1.0, 3.0]
            .iter()
            .map(|&t| {
                let z = c.integrate(t).expect("c");
                format!(
                    "[{}]",
                    z.iter()
                        .map(|w| list(&[w.re, w.im]))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            })
            .collect();
        format!(
            "[[{}], [{}], [{}], {}]",
            a.join(", "),
            b.join(", "),
            d.join(", "),
            if o.successful() { "True" } else { "False" }
        )
    }));
    cases.push(case("it.odeint_osc", move || {
        rows(
            si::odeint(
                |y, _| vec![y[1], -y[0]],
                &[1.0, 0.0],
                &[0.0, 1.0, 2.5, 4.0, 10.0],
                1e-12,
                1e-12,
                false,
            )
            .expect("odeint"),
        )
    }));
    cases.push(case("it.odeint_lv", move || {
        rows(
            si::odeint(
                |y, _| vec![1.5 * y[0] - y[0] * y[1], -3.0 * y[1] + y[0] * y[1]],
                &[10.0, 5.0],
                &[0.0, 0.5, 1.0, 3.0, 8.0],
                1e-12,
                1e-12,
                false,
            )
            .expect("odeint"),
        )
    }));
    cases.push(case("it.odeint_back", move || {
        rows(
            si::odeint(
                |y, t| vec![-y[0] + t.sin()],
                &[1.0],
                &[6.0, 4.0, 1.0, 0.0],
                1e-12,
                1e-12,
                false,
            )
            .expect("odeint"),
        )
    }));
    cases.push(case("it.odeint_stiff", move || {
        rows(
            si::odeint(
                |y, _| {
                    vec![
                        -0.04 * y[0] + 1e4 * y[1] * y[2],
                        0.04 * y[0] - 1e4 * y[1] * y[2] - 3e7 * y[1] * y[1],
                        3e7 * y[1] * y[1],
                    ]
                },
                &[1.0, 0.0, 0.0],
                &[0.0, 0.4, 4.0, 40.0],
                1e-10,
                1e-12,
                true,
            )
            .expect("odeint"),
        )
    }));
}

fn ivp_cases(cases: &mut Vec<Case>) {
    let methods = [
        ("RK23", Method::Rk23),
        ("RK45", Method::Rk45),
        ("DOP853", Method::Dop853),
        ("Radau", Method::Radau),
        ("BDF", Method::Bdf),
    ];
    for (name, f, span, y0) in odes() {
        for (mname, m) in methods {
            if matches!(name, "robertson" | "stiffvdp") && !matches!(m, Method::Radau | Method::Bdf)
            {
                continue;
            }
            let y = y0.clone();
            cases.push(case(format!("it.ivp_{name}_{mname}"), move || {
                let o = IvpOptions {
                    method: m,
                    ..IvpOptions::default()
                };
                ivp_text(&si::solve_ivp(f, span, &y, &o).expect("ivp"), true)
            }));
            let y = y0.clone();
            if m == Method::Radau && matches!(name, "osc" | "vdp" | "lorenz" | "stiffvdp") {
                // the error estimates are at the level of rounding here: the steps depend on the order of the operations
            } else {
                cases.push(case(format!("it.ivp_{name}_{mname}_tight"), move || {
                    let o = IvpOptions {
                        method: m,
                        rtol: 1e-9,
                        atol: 1e-12,
                        ..IvpOptions::default()
                    };
                    ivp_text(&si::solve_ivp(f, span, &y, &o).expect("ivp"), true)
                }));
            }
            let y = y0.clone();
            cases.push(case(format!("it.ivp_{name}_{mname}_teval"), move || {
                let te: Vec<f64> = (0..8)
                    .map(|k| {
                        let v = span.0 + (span.1 - span.0) * f64::from(k) / 7.0;
                        (v * 1e6).round() / 1e6
                    })
                    .collect();
                let o = IvpOptions {
                    method: m,
                    t_eval: Some(te),
                    rtol: 1e-6,
                    atol: 1e-9,
                    ..IvpOptions::default()
                };
                ivp_text(&si::solve_ivp(f, span, &y, &o).expect("ivp"), false)
            }));
        }
    }
    cases.push(case("it.ivp_first_step", || {
        let o = IvpOptions {
            first_step: Some(0.1),
            max_step: 0.5,
            ..IvpOptions::default()
        };
        ivp_text(
            &si::solve_ivp(|_, y| vec![-y[0]], (0.0, 4.0), &[1.0], &o).expect("ivp"),
            false,
        )
    }));
    cases.push(case("it.ivp_bad_teval", || {
        let o = IvpOptions {
            t_eval: Some(vec![5.0]),
            ..IvpOptions::default()
        };
        si::solve_ivp(|_, y| vec![-y[0]], (0.0, 4.0), &[1.0], &o)
            .map_or_else(|e| e.kind().name().to_string(), |_| String::new())
    }));
    cases.push(case("it.ivp_zero_span", || {
        ivp_text(
            &si::solve_ivp(
                |_, y| vec![-y[0]],
                (1.0, 1.0),
                &[1.0],
                &IvpOptions::default(),
            )
            .expect("ivp"),
            true,
        )
    }));
}

fn all_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    ivp_cases(&mut cases);
    odeint_cases(&mut cases);
    for (name, f, a, b) in QUADS {
        cases.push(case(format!("it.quad_{name}"), move || {
            si::quad(f, a, b).value.py_repr()
        }));
    }
    cases.push(case("it.dblquad", || {
        si::dblquad(
            |y, x| x * y * (-x * y).exp(),
            0.0,
            1.0,
            |_| 0.0,
            |x| 1.0 + x,
        )
        .value
        .py_repr()
    }));
    cases.push(case("it.tplquad", || {
        si::tplquad(
            |z, y, x| x * y * z + z.sin(),
            0.0,
            1.0,
            |_| 0.0,
            |_| 1.0,
            |_, _| 0.0,
            |x, y| x + y,
        )
        .value
        .py_repr()
    }));
    cases.push(case("it.nquad", || {
        si::nquad(
            &|p: &[f64]| (-p[0] * p[1]).exp() * p[2],
            &[(0.0, 1.0), (0.0, 2.0), (1.0, 3.0)],
        )
        .py_repr()
    }));
    for n in [1usize, 2, 3, 4, 5, 8, 11] {
        let x = IX[..n].to_vec();
        let (x1, x2, x3, x4) = (x.clone(), x.clone(), x.clone(), x);
        cases.push(case(format!("it.trapezoid_{n}"), move || {
            flat(si::trapezoid(&lane(n), Spacing::X(&x1), -1))
        }));
        cases.push(case(format!("it.trapezoid_dx_{n}"), move || {
            flat(si::trapezoid(&lane(n), Spacing::Dx(0.25), -1))
        }));
        cases.push(case(format!("it.simpson_{n}"), move || {
            flat(si::simpson(&lane(n), Spacing::X(&x2), -1))
        }));
        cases.push(case(format!("it.simpson_dx_{n}"), move || {
            flat(si::simpson(&lane(n), Spacing::Dx(0.25), -1))
        }));
        cases.push(case(format!("it.cumtrapz_{n}"), move || {
            arr(si::cumulative_trapezoid(
                &lane(n),
                Spacing::X(&x3),
                -1,
                true,
            ))
        }));
        cases.push(case(format!("it.cumtrapz_dx_{n}"), move || {
            arr(si::cumulative_trapezoid(
                &lane(n),
                Spacing::Dx(0.5),
                -1,
                false,
            ))
        }));
        cases.push(case(format!("it.cumsimps_{n}"), move || {
            arr(si::cumulative_simpson(&lane(n), Spacing::X(&x4), -1, true))
        }));
        cases.push(case(format!("it.cumsimps_dx_{n}"), move || {
            arr(si::cumulative_simpson(
                &lane(n),
                Spacing::Dx(0.5),
                -1,
                false,
            ))
        }));
    }
    for n in [1usize, 2, 3, 5, 9, 17, 4, 6] {
        cases.push(case(format!("it.romb_{n}"), move || {
            let y: Vec<f64> = (0..n)
                .map(|i| (2.0 * i as f64 / (n as f64 - 1.0).max(1.0)).sin())
                .collect();
            let dx = if n > 1 { 2.0 / (n as f64 - 1.0) } else { 1.0 };
            flat(si::romb(&NdArray::from_values(y), dx, -1))
        }));
    }
    cases.push(case("it.simpson_2d", || {
        arr(si::simpson(&grid(), Spacing::Dx(1.0), 1))
    }));
    cases.push(case("it.trapezoid_axis0", || {
        arr(si::trapezoid(&grid(), Spacing::Dx(1.0), 0))
    }));
    for k in [1usize, 2, 5, 10] {
        cases.push(case(format!("it.fixed_quad_{k}"), move || {
            si::fixed_quad(|x| x.exp() * (3.0 * x).cos(), 0.2, 1.7, k)
                .map_or_else(|e| e.kind().name().to_string(), |v| v.py_repr())
        }));
    }
    extras_cases(&mut cases);
    cases
}

fn vl(v: &[f64]) -> String {
    format!(
        "[{}]",
        v.iter().map(PyRepr::py_repr).collect::<Vec<_>>().join(", ")
    )
}

fn extras_cases(cases: &mut Vec<Case>) {
    for n in 2..=7usize {
        cases.push(case(format!("it.newton_cotes_{n}"), move || {
            let rn: Vec<f64> = (0..=n).map(|i| i as f64).collect();
            let (an, bn) = si::newton_cotes(&rn, true).unwrap();
            format!("[{}, {}]", vl(&an), bn.py_repr())
        }));
    }
    cases.push(case("it.newton_cotes_free", || {
        let (an, bn) = si::newton_cotes(&[0.0, 0.5, 2.0, 3.0], false).unwrap();
        format!("[{}, {}]", vl(&an), bn.py_repr())
    }));
    cases.push(case("it.q_quad_vec", || {
        let (v, _) = si::quad_vec(
            |x| vec![x.sin(), (-x).exp(), x * x],
            0.0,
            3.0,
            1e-12,
            1e-12,
            500,
        )
        .unwrap();
        vl(&v)
    }));
    cases.push(case("it.q_quad_vec_osc", || {
        let (v, _) = si::quad_vec(
            |x| vec![(20.0 * x).cos(), x.sqrt()],
            0.0,
            2.0,
            1e-12,
            1e-12,
            500,
        )
        .unwrap();
        vl(&v)
    }));
    let ts = |f: fn(f64) -> f64, a: f64, b: f64| {
        si::tanhsinh(f, a, b, 1e-13, 12).unwrap().integral.py_repr()
    };
    cases.push(case("it.q_tanhsinh_sqrt", move || {
        ts(|x| 1.0 / x.sqrt(), 0.0, 1.0)
    }));
    cases.push(case("it.q_tanhsinh_log", move || ts(f64::ln, 0.0, 1.0)));
    cases.push(case("it.q_tanhsinh_smooth", move || {
        ts(|x| (-x * x).exp(), -2.0, 3.0)
    }));
    cases.push(case("it.q_tanhsinh_inf", move || {
        ts(|x| (-x).exp(), 0.0, f64::INFINITY)
    }));
    cases.push(case("it.q_tanhsinh_both", move || {
        ts(|x| 1.0 / (1.0 + x * x), f64::NEG_INFINITY, f64::INFINITY)
    }));
    cases.push(case("it.q_nsum_finite", || {
        si::nsum(|k| 1.0 / (k * k), 1.0, 50.0, 1.0, 1_000_000)
            .unwrap()
            .py_repr()
    }));
    cases.push(case("it.q_nsum_inf", || {
        si::nsum(|k| 1.0 / (k * k), 1.0, f64::INFINITY, 1.0, 1_000_000)
            .unwrap()
            .py_repr()
    }));
    cases.push(case("it.q_nsum_geo", || {
        si::nsum(|k| 0.5f64.powf(k), 0.0, f64::INFINITY, 1.0, 1_000_000)
            .unwrap()
            .py_repr()
    }));
}

#[test]
fn matches_scipy() {
    check_by(|n| n.starts_with("it."), &all_cases());
}
