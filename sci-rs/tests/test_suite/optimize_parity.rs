//! `sci_rs::optimize` against `scipy.optimize`.

use python_array::prelude::PyRepr;
use sci_rs::optimize::{
    self as so, Bounds, Brack, GradientOptions, LbfgsbOptions, LinearProgram, LsqOptions,
    NelderMeadOptions, OptimizeResult, PowellOptions, RootResults,
};

use super::golden::{Case, check_by};

type Scalar = fn(f64) -> f64;
type Solver = fn(Scalar, f64, f64, f64, f64, usize) -> sci_rs::Result<RootResults>;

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

fn roots(r: sci_rs::Result<RootResults>) -> String {
    r.map_or_else(
        |e| e.kind().name().to_string(),
        |r| {
            format!(
                "[{}, {}, {}]",
                r.root.py_repr(),
                r.iterations,
                r.function_calls
            )
        },
    )
}

const XTOL: f64 = 2e-12;
const RTOL: f64 = 8.881_784_197_001_252e-16;

fn root_functions() -> Vec<(&'static str, Scalar, f64, f64)> {
    vec![
        ("cubic", |x| x.powi(3) - 2.0 * x - 5.0, 2.0, 3.0),
        ("cosx", |x| x.cos() - x, 0.0, 1.0),
        ("expm2", |x| x.exp() - 2.0, 0.0, 3.0),
        ("shift", |x| (x - 1.5).powi(3), 0.0, 4.0),
        ("steep", |x| (10.0 * (x - 0.3)).atan(), -1.0, 2.0),
        ("wide", |x| x.powi(5) - 100.0, 0.0, 100.0),
        ("endroot", |x| x * (x - 1.0), 0.5, 3.0),
        ("tanh", |x| x / (1.0 + x.abs()) - 0.4, -3.0, 5.0),
        ("negrev", |x| 1.0 - x * x, 3.0, 0.0),
    ]
}

fn newton_functions() -> Vec<(&'static str, Scalar, Scalar, Scalar, f64)> {
    vec![
        (
            "cubic",
            |x| x.powi(3) - 2.0 * x - 5.0,
            |x| 3.0 * x * x - 2.0,
            |x| 6.0 * x,
            2.0,
        ),
        (
            "cosx",
            |x| x.cos() - x,
            |x| -x.sin() - 1.0,
            |x| -x.cos(),
            1.0,
        ),
        ("expm2", |x| x.exp() - 2.0, f64::exp, f64::exp, 3.0),
    ]
}

fn min_functions() -> Vec<(&'static str, Scalar)> {
    vec![
        ("quad", |x| (x - 2.0).powi(2) + 1.0),
        ("quart", |x| x * x * x * x - 3.0 * x * x * x + 2.0),
        ("cosh", |x| {
            (x - 0.7) * (x - 0.7) * (1.0 + (x - 0.7) * (x - 0.7)) + 0.1 * x
        }),
        ("sinx", |x| x.sin() + 0.1 * x * x),
        ("abs", |x| (x - 1.3).abs() + 0.5),
    ]
}

fn newton_text(
    f: Scalar,
    d: Option<Scalar>,
    d2: Option<Scalar>,
    x0: f64,
    x1: Option<f64>,
) -> String {
    let mut fp = d.map(|d| move |x: f64| d(x));
    let mut fp2 = d2.map(|d| move |x: f64| d(x));
    let r = so::newton(
        f,
        x0,
        fp.as_mut().map(|g| g as &mut dyn FnMut(f64) -> f64),
        fp2.as_mut().map(|g| g as &mut dyn FnMut(f64) -> f64),
        x1,
        1.48e-8,
        0.0,
        50,
    );
    roots(r)
}

fn rosen(x: &[f64]) -> f64 {
    let mut s = 0.0;
    for i in 0..x.len() - 1 {
        let a = x[i + 1] - x[i] * x[i];
        let b = 1.0 - x[i];
        s += 100.0 * a * a + b * b;
    }
    s
}

fn rosen_der(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let mut g = vec![0.0; n];
    for i in 0..n - 1 {
        let a = x[i + 1] - x[i] * x[i];
        g[i] += -400.0 * a * x[i] - 2.0 * (1.0 - x[i]);
        g[i + 1] += 200.0 * a;
    }
    g
}

fn quad3(x: &[f64]) -> f64 {
    (x[0] - 1.0) * (x[0] - 1.0)
        + 2.0 * (x[1] + 2.0) * (x[1] + 2.0)
        + 3.0 * (x[2] - 0.5) * (x[2] - 0.5)
        + x[0] * x[1]
}

fn quad3_der(x: &[f64]) -> Vec<f64> {
    vec![
        2.0 * (x[0] - 1.0) + x[1],
        4.0 * (x[1] + 2.0) + x[0],
        6.0 * (x[2] - 0.5),
    ]
}

fn beale(x: &[f64]) -> f64 {
    let a = 1.5 - x[0] + x[0] * x[1];
    let b = 2.25 - x[0] + x[0] * x[1] * x[1];
    let c = 2.625 - x[0] + x[0] * x[1] * x[1] * x[1];
    a * a + b * b + c * c
}

fn booth(x: &[f64]) -> f64 {
    let a = x[0] + 2.0 * x[1] - 7.0;
    let b = 2.0 * x[0] + x[1] - 5.0;
    a * a + b * b
}

fn himmel(x: &[f64]) -> f64 {
    let a = x[0] * x[0] + x[1] - 11.0;
    let b = x[0] + x[1] * x[1] - 7.0;
    a * a + b * b
}

type Objective = fn(&[f64]) -> f64;
type Gradient = fn(&[f64]) -> Vec<f64>;
type Problem = (&'static str, Objective, Option<Gradient>, Vec<f64>);

fn problems() -> Vec<Problem> {
    vec![
        ("rosen2", rosen, Some(rosen_der), vec![-1.2, 1.0]),
        (
            "rosen5",
            rosen,
            Some(rosen_der),
            vec![1.3, 0.7, 0.8, 1.9, 1.2],
        ),
        ("quad3", quad3, Some(quad3_der), vec![0.0, 0.0, 0.0]),
        ("beale", beale, None, vec![1.0, 1.0]),
        ("booth", booth, None, vec![0.0, 0.0]),
        ("himmel", himmel, None, vec![0.0, 0.0]),
    ]
}

fn report(r: sci_rs::Result<OptimizeResult>, njev: bool, jac: bool) -> String {
    r.map_or_else(
        |e| e.kind().name().to_string(),
        |r| {
            let mut out = format!(
                "[{}, {}, {}, {}, {}",
                list(&r.x),
                r.fun.py_repr(),
                r.nit,
                r.nfev,
                r.status
            );
            if njev {
                out.push_str(&format!(", {}", r.njev));
            }
            out.push(']');
            if jac {
                // the Python case appends the gradient to the list
                out.pop();
                out.push_str(&format!(", {}]", list(r.jac.as_deref().unwrap_or(&[]))));
            }
            out
        },
    )
}

fn minimize_cases(cases: &mut Vec<Case>) {
    for (name, f, d, x0) in problems() {
        let x = x0.clone();
        cases.push(case(format!("op.nm_{name}"), move || {
            report(
                so::nelder_mead(f, &x, &NelderMeadOptions::default()),
                false,
                false,
            )
        }));
        let x = x0.clone();
        cases.push(case(format!("op.nm_adaptive_{name}"), move || {
            let o = NelderMeadOptions {
                adaptive: true,
                ..NelderMeadOptions::default()
            };
            report(so::nelder_mead(f, &x, &o), false, false)
        }));
        let x = x0.clone();
        cases.push(case(format!("op.nm_tight_{name}"), move || {
            let o = NelderMeadOptions {
                xatol: 1e-9,
                fatol: 1e-9,
                maxiter: Some(5000),
                maxfev: Some(5000),
                ..NelderMeadOptions::default()
            };
            report(so::nelder_mead(f, &x, &o), false, false)
        }));
        let x = x0.clone();
        cases.push(case(format!("op.powell_{name}"), move || {
            report(so::powell(f, &x, &PowellOptions::default()), false, false)
        }));
        let x = x0.clone();
        cases.push(case(format!("op.bfgs_{name}"), move || {
            report(so::bfgs(f, None, &x, &GradientOptions::bfgs()), true, true)
        }));
        let x = x0.clone();
        cases.push(case(format!("op.cg_{name}"), move || {
            report(so::cg(f, None, &x, &GradientOptions::cg()), true, false)
        }));
        if let Some(d) = d {
            let x = x0.clone();
            cases.push(case(format!("op.bfgs_jac_{name}"), move || {
                let mut jac = d;
                report(
                    so::bfgs(f, Some(&mut jac), &x, &GradientOptions::bfgs()),
                    true,
                    true,
                )
            }));
            let x = x0.clone();
            cases.push(case(format!("op.cg_jac_{name}"), move || {
                let mut jac = d;
                report(
                    so::cg(f, Some(&mut jac), &x, &GradientOptions::cg()),
                    true,
                    false,
                )
            }));
        }
    }
    cases.push(case("op.nm_bounds", || {
        let o = NelderMeadOptions {
            bounds: Some(Bounds {
                lb: vec![-2.0, -1.0],
                ub: vec![0.5, 2.0],
            }),
            ..NelderMeadOptions::default()
        };
        report(so::nelder_mead(rosen, &[-1.2, 1.0], &o), false, false)
    }));
    cases.push(case("op.powell_bounds", || {
        let o = PowellOptions {
            bounds: Some(Bounds {
                lb: vec![-1.0, -1.0, 0.0],
                ub: vec![0.5, 3.0, 2.0],
            }),
            ..PowellOptions::default()
        };
        report(so::powell(quad3, &[0.0, 0.0, 0.0], &o), false, false)
    }));
    cases.push(case("op.nm_simplex", || {
        let o = NelderMeadOptions {
            initial_simplex: Some(vec![vec![0.0, 0.0], vec![1.0, 0.0], vec![0.0, 1.0]]),
            ..NelderMeadOptions::default()
        };
        report(so::nelder_mead(booth, &[0.0, 0.0], &o), false, false)
    }));
    {
        use so::{
            ConstrainedOptions, Constraint,
            ConstraintKind::{Eq, Ineq},
        };
        let run = |f: fn(&[f64]) -> f64,
                   x0: &'static [f64],
                   mut cons: Vec<Constraint<'static>>,
                   bounds: Option<Bounds>| {
            let o = ConstrainedOptions {
                bounds,
                ..ConstrainedOptions::default()
            };
            let r = so::minimize_constrained(f, x0, &mut cons, &o).expect("constrained");
            format!("[{}, {}]", list(&r.x), r.fun.py_repr())
        };
        cases.push(case("op.x_classes", || {
            use so::{
                ApproxType, Bfgs, HessianUpdateStrategy, LbfgsInvHessProduct, LinearConstraint,
                NonlinearConstraint, Sr1,
            };
            let mat = |a: &[Vec<f64>]| {
                format!(
                    "[{}]",
                    a.iter().map(|r| list(r)).collect::<Vec<_>>().join(", ")
                )
            };
            let run = |m: &mut dyn HessianUpdateStrategy,
                       n: usize,
                       t: ApproxType,
                       pairs: &[(&[f64], &[f64])]| {
                m.initialize(n, t);
                for (a, b) in pairs {
                    m.update(a, b);
                }
                mat(&m.get_matrix())
            };
            let (u, v, u2, v2, v3) = ([0.5, 0.2], [1.0, 0.1], [0.3, -0.1], [0.4, 0.2], [-1.0, 0.1]);
            let (u3, v3b, u4, v4) = (
                [0.5, 0.2, 0.1],
                [1.0, 0.1, 0.4],
                [0.3, -0.1, 0.7],
                [0.4, 0.2, 0.9],
            );
            let lc = LinearConstraint::new(
                &[vec![1.0, 2.0], vec![3.0, 4.0]],
                &[f64::NEG_INFINITY, 0.5],
                &[3.0, f64::INFINITY],
            )
            .unwrap();
            let nc = NonlinearConstraint::new(
                |x| vec![x[0] * x[0] + x[1], x[0] - x[1]],
                &[0.0, -1.0],
                &[2.0, f64::INFINITY],
            );
            let mut b = Bfgs::new(false, None, None);
            b.initialize(2, ApproxType::Hess);
            b.update(&u, &v);
            b.update(&u2, &v2);
            let lb = LbfgsInvHessProduct::new(
                &[vec![0.5, 0.2], vec![0.3, -0.1], vec![0.2, 0.4]],
                &[vec![1.0, 0.1], vec![0.4, 0.2], vec![0.5, 0.9]],
            )
            .unwrap();
            format!(
                "[[{}, {}], [{}, {}], {}, {}, {}, {}, {}, {}, {}, {}, {}, [{}, {}]]",
                list(&lc.residual(&[1.0, 0.5]).unwrap().0),
                list(&lc.residual(&[1.0, 0.5]).unwrap().1),
                list(&lc.residual(&[-2.0, 0.1]).unwrap().0),
                list(&lc.residual(&[-2.0, 0.1]).unwrap().1),
                run(
                    &mut Bfgs::new(false, None, None),
                    2,
                    ApproxType::Hess,
                    &[(&u, &v), (&u2, &v2)]
                ),
                list(&b.dot(&[1.0, 2.0])),
                run(
                    &mut Bfgs::new(true, None, None),
                    2,
                    ApproxType::InvHess,
                    &[(&u, &v3), (&u2, &v2)]
                ),
                run(
                    &mut Bfgs::new(false, None, None),
                    2,
                    ApproxType::InvHess,
                    &[(&u, &v), (&u2, &v2)]
                ),
                run(
                    &mut Bfgs::new(false, None, Some(2.0)),
                    2,
                    ApproxType::Hess,
                    &[(&u, &v3), (&u2, &v2)]
                ),
                run(
                    &mut Sr1::new(1e-8, None),
                    3,
                    ApproxType::Hess,
                    &[(&u3, &v3b), (&u4, &v4)]
                ),
                run(
                    &mut Sr1::new(1e-8, None),
                    3,
                    ApproxType::InvHess,
                    &[(&u3, &v3b), (&u4, &v4)]
                ),
                mat(&lb.todense()),
                list(&lb.matvec(&[1.0, 2.0])),
                list(&nc.residual(&[0.5, 0.2]).0),
                list(&nc.residual(&[0.5, 0.2]).1),
            )
        }));
        cases.push(case("op.x_elementwise", || {
            use so::elementwise as el;
            let f = |x: f64| x.powi(3) - 2.0 * x - 5.0;
            let g = |x: f64| x.exp() - 100.0;
            let h = |x: f64| (x - 3.0).powi(2);
            let k = |x: f64| (x - 3.0).powi(2) + x.sin();
            let br = |r: el::BracketRoot| {
                format!(
                    "[[{}, {}], [{}, {}], {}, {}, {}]",
                    r.bracket.0.py_repr(),
                    r.bracket.1.py_repr(),
                    r.f_bracket.0.py_repr(),
                    r.f_bracket.1.py_repr(),
                    r.nit,
                    r.nfev,
                    r.status
                )
            };
            let bm = |r: el::BracketMinimum| {
                format!(
                    "[[{}, {}, {}], [{}, {}, {}], {}, {}, {}]",
                    r.bracket.0.py_repr(),
                    r.bracket.1.py_repr(),
                    r.bracket.2.py_repr(),
                    r.f_bracket.0.py_repr(),
                    r.f_bracket.1.py_repr(),
                    r.f_bracket.2.py_repr(),
                    r.nit,
                    r.nfev,
                    r.status
                )
            };
            let roots = [
                el::find_root(f, (2.0, 3.0)).unwrap().x,
                el::find_root(|x: f64| x.cos() - x, (0.0, 1.0)).unwrap().x,
                el::find_root(g, (0.0, 10.0)).unwrap().x,
            ];
            let mins = [
                el::find_minimum(|x| (x - 1.5).powi(2) + 0.3, (0.0, 1.0, 4.0))
                    .unwrap()
                    .x,
                el::find_minimum(|x: f64| x.cos() + x / 5.0, (1.0, 3.0, 5.0))
                    .unwrap()
                    .x,
                el::find_minimum(|x| (x - 1.5).powi(2) + 0.3, (0.0, 1.0, 4.0))
                    .unwrap()
                    .f_x,
            ];
            format!(
                "[{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, [{}, {}], [{}]]",
                br(el::bracket_root(f, 2.0, Some(3.0), None, None, None, 1000).unwrap()),
                br(el::bracket_root(f, 0.0, None, None, None, None, 1000).unwrap()),
                br(el::bracket_root(
                    |x| x * x + 1.0,
                    0.0,
                    None,
                    Some(-3.0),
                    Some(4.0),
                    None,
                    1000
                )
                .unwrap()),
                br(el::bracket_root(g, -1.0, Some(0.5), None, Some(3.0), Some(1.5), 1000).unwrap()),
                br(el::bracket_root(g, 10.0, None, None, None, None, 1000).unwrap()),
                br(el::bracket_root(f, 1.0, Some(1.5), Some(0.5), Some(2.0), None, 1000).unwrap()),
                bm(el::bracket_minimum(h, 0.0, None, None, None, None, None, 1000).unwrap()),
                bm(
                    el::bracket_minimum(k, 5.0, None, None, Some(0.5), Some(9.0), None, 1000)
                        .unwrap()
                ),
                bm(el::bracket_minimum(h, 8.0, None, None, Some(1.0), None, None, 1000).unwrap()),
                bm(el::bracket_minimum(
                    h,
                    0.0,
                    Some(-0.5),
                    Some(0.25),
                    None,
                    None,
                    Some(3.0),
                    1000
                )
                .unwrap()),
                bm(
                    el::bracket_minimum(|x| x, 1.0, None, None, Some(-5.0), Some(5.0), None, 1000)
                        .unwrap()
                ),
                list(&roots),
                el::find_root(|x| x * x + 1.0, (0.0, 3.0)).unwrap().status,
                list(&mins),
            )
        }));
        cases.push(case("op.cons_newton_krylov", || {
            let o = so::NonlinOptions {
                f_tol: 1e-12,
                ..so::NonlinOptions::default()
            };
            let ff = |x: &[f64]| {
                vec![
                    2.0 * x[0] + x[1].powi(3) - 3.0,
                    x[0].powi(3) + 2.0 * x[1] - 3.0,
                ]
            };
            let circle = |x: &[f64]| vec![x[0] * x[0] + x[1] * x[1] - 4.0, x[0] - x[1]];
            let cosx = |x: &[f64]| vec![x[0].cos() - x[0]];
            format!(
                "[{}, {}, {}]",
                list(&so::newton_krylov(ff, &[0.0, 0.0], &o).unwrap()),
                list(&so::newton_krylov(circle, &[1.0, 0.5], &o).unwrap()),
                list(&so::newton_krylov(cosx, &[0.5], &o).unwrap())
            )
        }));
        cases.push(case("op.cons_legacy", || {
            type Sc = so::ScalarConstraint<'static>;
            let a = so::fmin_slsqp(
                |x| (x[0] - 1.0).powi(2) + (x[1] - 2.5).powi(2),
                &[2.0, 0.0],
                vec![],
                vec![
                    Box::new(|x: &[f64]| x[0] - 2.0 * x[1] + 2.0) as Sc,
                    Box::new(|x: &[f64]| -x[0] - 2.0 * x[1] + 6.0),
                    Box::new(|x: &[f64]| -x[0] + 2.0 * x[1] + 2.0),
                ],
                Some(Bounds {
                    lb: vec![0.0, 0.0],
                    ub: vec![f64::INFINITY, f64::INFINITY],
                }),
            )
            .unwrap();
            let b = so::fmin_slsqp(
                |x| x[0] * x[0] + x[1] * x[1],
                &[2.0, 0.0],
                vec![Box::new(|x: &[f64]| x[0] + x[1] - 1.0) as Sc],
                vec![],
                None,
            )
            .unwrap();
            let c = so::fmin_cobyla(
                |x| (x[0] - 2.0).powi(2) + (x[1] - 2.0).powi(2),
                &[0.0, 0.0],
                vec![Box::new(|x: &[f64]| 1.5 - x[0] - x[1]) as Sc],
            )
            .unwrap();
            let d = so::fmin_tnc(
                |x| (x[0] - 3.0).powi(2) + (x[1] + 1.0).powi(2) + x[0] * x[1],
                &[0.0, 0.0],
                None,
                Some(Bounds {
                    lb: vec![0.0, -0.5],
                    ub: vec![2.0, 4.0],
                }),
                so::DEFAULT_EPS,
                1000,
                1e-10,
            )
            .unwrap();
            let mut grad = so::rosen_der;
            let e = so::fmin_ncg(
                so::rosen,
                &[-1.2, 1.0, 0.8],
                Some(&mut grad),
                1e-10,
                so::DEFAULT_EPS,
                None,
            )
            .unwrap();
            let roots = [
                so::toms748(
                    |x| x.powi(3) - 2.0 * x - 5.0,
                    2.0,
                    3.0,
                    2e-12,
                    4.0 * f64::EPSILON,
                    100,
                )
                .unwrap()
                .root,
                so::toms748(|x| x.cos() - x, 0.0, 1.0, 2e-12, 4.0 * f64::EPSILON, 100)
                    .unwrap()
                    .root,
                so::toms748(|x| x.exp() - 3.0, 0.0, 3.0, 2e-12, 4.0 * f64::EPSILON, 100)
                    .unwrap()
                    .root,
            ];
            format!(
                "[{}, {}, {}, {}, {}, {}]",
                list(&a.x),
                list(&b.x),
                list(&c.x),
                list(&d.x),
                list(&e.x),
                list(&roots)
            )
        }));
        cases.push(case("op.cons_docs", move || {
            run(
                |x| (x[0] - 1.0).powi(2) + (x[1] - 2.5).powi(2),
                &[2.0, 0.0],
                vec![Constraint {
                    fun: Box::new(|x| {
                        vec![
                            x[0] - 2.0 * x[1] + 2.0,
                            -x[0] - 2.0 * x[1] + 6.0,
                            -x[0] + 2.0 * x[1] + 2.0,
                        ]
                    }),
                    kind: Ineq,
                }],
                Some(Bounds {
                    lb: vec![0.0, 0.0],
                    ub: vec![f64::INFINITY, f64::INFINITY],
                }),
            )
        }));
        cases.push(case("op.cons_eq", move || {
            run(
                |x| x[0] * x[0] + x[1] * x[1],
                &[2.0, 0.0],
                vec![Constraint {
                    fun: Box::new(|x| vec![x[0] + x[1] - 1.0]),
                    kind: Eq,
                }],
                None,
            )
        }));
        cases.push(case("op.cons_box", move || {
            run(
                |x| -x[0] * x[1] * x[2],
                &[1.0, 1.0, 1.0],
                vec![Constraint {
                    fun: Box::new(|x| vec![2.0 * (x[0] * x[1] + x[1] * x[2] + x[0] * x[2]) - 6.0]),
                    kind: Eq,
                }],
                None,
            )
        }));
        cases.push(case("op.cons_disc", move || {
            run(
                |x| (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0] * x[0]).powi(2),
                &[0.0, 0.0],
                vec![Constraint {
                    fun: Box::new(|x| vec![1.0 - x[0] * x[0] - x[1] * x[1]]),
                    kind: Ineq,
                }],
                None,
            )
        }));
        cases.push(case("op.cons_mixed", move || {
            run(
                |x| (x[0] - 1.0).powi(2) + (x[1] - 2.0).powi(2) + (x[2] - 3.0).powi(2),
                &[0.0, 0.0, 0.0],
                vec![
                    Constraint {
                        fun: Box::new(|x| vec![x[0] + x[1] + x[2] - 3.0]),
                        kind: Eq,
                    },
                    Constraint {
                        fun: Box::new(|x| vec![x[0] - 1.5]),
                        kind: Ineq,
                    },
                ],
                Some(Bounds {
                    lb: vec![0.0; 3],
                    ub: vec![5.0; 3],
                }),
            )
        }));
    }
    {
        use so::{MinimizeMethod, RootMethod, ScalarMethod};
        for (name, m, tol) in [
            ("Nelder-Mead", MinimizeMethod::NelderMead, 1e-8),
            ("Powell", MinimizeMethod::Powell, 1e-9),
            ("CG", MinimizeMethod::Cg, 1e-7),
            ("BFGS", MinimizeMethod::Bfgs, 1e-8),
        ] {
            cases.push(case(format!("op.fe_min_{name}"), move || {
                let mut g = rosen_der;
                let jac = Some(&mut g as &mut dyn FnMut(&[f64]) -> Vec<f64>);
                let jac = if matches!(m, MinimizeMethod::Cg | MinimizeMethod::Bfgs) {
                    None
                } else {
                    jac
                };
                let r =
                    so::minimize(rosen, &[-1.2, 1.0], m, jac, None, Some(tol)).expect("minimize");
                format!(
                    "[{}, {}, {}, {}]",
                    list(&r.x),
                    r.fun.py_repr(),
                    r.nit,
                    r.nfev
                )
            }));
        }
        cases.push(case("op.lbfgsb_fe_min", || {
            let mut g = rosen_der;
            let r = so::minimize(
                rosen,
                &[-1.2, 1.0],
                MinimizeMethod::Lbfgsb,
                Some(&mut g as &mut dyn FnMut(&[f64]) -> Vec<f64>),
                Some(Bounds {
                    lb: vec![-2.0, -1.0],
                    ub: vec![0.5, 2.0],
                }),
                Some(1e-10),
            )
            .expect("minimize");
            format!("[{}, {}]", list(&r.x), r.fun.py_repr())
        }));
        cases.push(case("op.fe_scalar", || {
            let pair = |r: so::ScalarMin| list(&[r.x, r.fun]);
            let a = so::minimize_scalar(
                |x| (x - 1.3).powi(2) * (x + 2.0).powi(2) + x,
                ScalarMethod::Brent(so::Brack::Pair(0.0, 2.0)),
                None,
            )
            .expect("brent");
            let b = so::minimize_scalar(
                |x| x.sin() + 0.1 * x * x,
                ScalarMethod::Bounded(-4.0, 1.0),
                None,
            )
            .expect("bounded");
            let c = so::minimize_scalar(
                |x| (x - 0.7).powi(4) + x,
                ScalarMethod::Golden(so::Brack::Pair(-1.0, 2.0)),
                None,
            )
            .expect("golden");
            format!("[{}, {}, {}]", pair(a), pair(b), pair(c))
        }));
        cases.push(case("op.fe_root_scalar", || {
            let one = |r: so::RootResults| format!("[{}, {}]", r.root.py_repr(), r.iterations);
            let mut d = |x: f64| 3.0 * x * x;
            let parts = [
                so::root_scalar(
                    |x| x.powi(3) - 2.0 * x - 5.0,
                    RootMethod::Brentq(2.0, 3.0),
                    None,
                    None,
                    None,
                ),
                so::root_scalar(
                    |x| x.cos() - x,
                    RootMethod::Bisect(0.0, 1.0),
                    None,
                    None,
                    None,
                ),
                so::root_scalar(
                    |x| x.exp() - 3.0,
                    RootMethod::Ridder(0.0, 2.0),
                    Some(1e-10),
                    None,
                    None,
                ),
                so::root_scalar(
                    |x| x * x - 2.0,
                    RootMethod::Brenth(0.0, 3.0),
                    None,
                    None,
                    None,
                ),
                so::root_scalar(
                    |x| x.powi(3) - 2.0,
                    RootMethod::Newton(1.0, Some(&mut d)),
                    None,
                    None,
                    None,
                ),
                so::root_scalar(
                    |x| x.powi(3) - 2.0,
                    RootMethod::Secant(1.0, 2.0),
                    None,
                    None,
                    None,
                ),
            ];
            format!(
                "[{}]",
                parts.map(|r| one(r.expect("root_scalar"))).join(", ")
            )
        }));
        cases.push(case("op.fe_root", || {
            let r = so::root(
                |x| vec![x[0] * x[0] + x[1] * x[1] - 4.0, x[0] - x[1] - 1.0],
                &[2.0, 0.5],
                None,
            )
            .expect("root");
            format!(
                "[{}, {}]",
                list(&r.x),
                if r.success { "True" } else { "False" }
            )
        }));
    }
    let lb = |f: Objective, d: Option<Gradient>, x0: &'static [f64], bounds: Option<Bounds>| {
        move || {
            let o = LbfgsbOptions {
                gtol: 1e-9,
                ftol: 1e-14,
                bounds: bounds.clone(),
                ..LbfgsbOptions::default()
            };
            let mut jac = d;
            let r = so::lbfgsb(
                f,
                jac.as_mut()
                    .map(|g| g as &mut dyn FnMut(&[f64]) -> Vec<f64>),
                x0,
                &o,
            );
            r.map_or_else(
                |e| e.kind().name().to_string(),
                |r| format!("[{}, {}]", list(&r.x), r.fun.py_repr()),
            )
        }
    };
    cases.push(case(
        "op.lbfgsb_rosen2",
        lb(rosen, Some(rosen_der), &[-1.2, 1.0], None),
    ));
    cases.push(case(
        "op.lbfgsb_quad3_bounded",
        lb(
            quad3,
            Some(quad3_der),
            &[0.0, 0.0, 0.0],
            Some(Bounds {
                lb: vec![-1.0, -1.0, 0.0],
                ub: vec![0.5, 3.0, 0.3],
            }),
        ),
    ));
    cases.push(case(
        "op.lbfgsb_himmel_bounded",
        lb(
            himmel,
            None,
            &[0.0, 0.0],
            Some(Bounds {
                lb: vec![0.0, 0.0],
                ub: vec![2.0, 2.0],
            }),
        ),
    ));
    cases.push(case(
        "op.lbfgsb_booth_fd",
        lb(booth, None, &[-3.0, 4.0], None),
    ));
}

const CX: [f64; 10] = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5];
const CY: [f64; 10] = [3.02, 2.46, 1.98, 1.67, 1.41, 1.28, 1.13, 1.09, 0.98, 0.96];
const CS: [f64; 10] = [0.1, 0.1, 0.2, 0.2, 0.1, 0.3, 0.1, 0.2, 0.1, 0.4];

fn expmodel(x: &[f64], p: &[f64]) -> Vec<f64> {
    x.iter().map(|x| p[0] * (-p[1] * x).exp() + p[2]).collect()
}

fn polymodel(x: &[f64], p: &[f64]) -> Vec<f64> {
    x.iter().map(|x| p[0] * x * x + p[1] * x + p[2]).collect()
}

fn matrix_text(m: &[Vec<f64>]) -> String {
    format!(
        "[{}]",
        m.iter().map(|r| list(r)).collect::<Vec<_>>().join(", ")
    )
}

type Model = fn(&[f64], &[f64]) -> Vec<f64>;

fn fit(
    model: Model,
    sigma: Option<&[f64]>,
    abs: bool,
    bounds: Option<(Vec<f64>, Vec<f64>)>,
) -> String {
    so::curve_fit(model, &CX, &CY, &[2.0, 1.0, 1.0], sigma, abs, bounds).map_or_else(
        |e| e.kind().name().to_string(),
        |f| format!("[{}, {}]", list(&f.popt), matrix_text(&f.pcov)),
    )
}

const NA: [[f64; 3]; 5] = [
    [1.0, 0.5, 0.2],
    [0.3, 1.2, 0.1],
    [0.7, 0.4, 1.5],
    [0.2, 0.9, 0.6],
    [1.1, 0.3, 0.8],
];

fn na() -> Vec<Vec<f64>> {
    NA.iter().map(|r| r.to_vec()).collect()
}

fn nnls_text(b: &[f64]) -> String {
    so::nnls(&na(), b).map_or_else(
        |e| e.kind().name().to_string(),
        |(x, n)| format!("[{}, {}]", list(&x), n.py_repr()),
    )
}

fn lsq_cases(cases: &mut Vec<Case>) {
    cases.push(case("op.lsq_curve_fit_exp", || {
        fit(expmodel, None, false, None)
    }));
    cases.push(case("op.lsq_curve_fit_poly", || {
        fit(polymodel, None, false, None)
    }));
    cases.push(case("op.lsq_curve_fit_sigma", || {
        fit(expmodel, Some(&CS), false, None)
    }));
    cases.push(case("op.lsq_curve_fit_abs", || {
        fit(expmodel, Some(&CS), true, None)
    }));
    cases.push(case("op.lsq_curve_fit_bounds", || {
        fit(
            expmodel,
            None,
            false,
            Some((vec![0.0, 0.0, 0.0], vec![2.5, 3.0, 5.0])),
        )
    }));
    cases.push(case("op.lsq_leastsq_rosen", || {
        so::leastsq(
            |p| vec![10.0 * (p[1] - p[0] * p[0]), 1.0 - p[0]],
            &[-1.2, 1.0],
            None,
        )
        .map_or_else(|e| e.kind().name().to_string(), |r| list(&r.x))
    }));
    cases.push(case("op.lsq_least_squares_bounded", || {
        let o = LsqOptions {
            bounds: Some((vec![-2.0, -2.0], vec![0.5, 2.0])),
            ..LsqOptions::default()
        };
        so::least_squares(
            |p| vec![10.0 * (p[1] - p[0] * p[0]), 1.0 - p[0]],
            None,
            &[-1.2, 1.0],
            &o,
        )
        .map_or_else(
            |e| e.kind().name().to_string(),
            |r| format!("[{}, {}]", list(&r.x), r.cost.py_repr()),
        )
    }));
    cases.push(case("op.lsq_least_squares_trf", || {
        so::least_squares(
            |p| {
                expmodel(&CX, p)
                    .iter()
                    .zip(&CY)
                    .map(|(m, y)| m - y)
                    .collect()
            },
            None,
            &[2.0, 1.0, 1.0],
            &LsqOptions::default(),
        )
        .map_or_else(
            |e| e.kind().name().to_string(),
            |r| format!("[{}, {}]", list(&r.x), r.cost.py_repr()),
        )
    }));
    cases.push(case("op.lsq_fsolve_2", || {
        so::fsolve(
            |x| {
                vec![
                    x[0] + 0.5 * (x[0] - x[1]).powi(3) - 1.0,
                    0.5 * (x[1] - x[0]).powi(3) + x[1],
                ]
            },
            &[1.0, 1.0],
            None,
            1.49012e-8,
        )
        .map_or_else(|e| e.kind().name().to_string(), |r| list(&r.x))
    }));
    cases.push(case("op.lsq_fsolve_3", || {
        so::fsolve(
            |x| {
                vec![
                    3.0 * x[0] - (x[1] * x[2]).cos() - 0.5,
                    x[0].powi(2) - 81.0 * (x[1] + 0.1).powi(2) + x[2].sin() + 1.06,
                    (-x[0] * x[1]).exp() + 20.0 * x[2] + (10.0 * std::f64::consts::PI - 3.0) / 3.0,
                ]
            },
            &[0.1, 0.1, -0.1],
            None,
            1.49012e-8,
        )
        .map_or_else(|e| e.kind().name().to_string(), |r| list(&r.x))
    }));
    cases.push(case("op.lsq_root_hybr", || {
        so::fsolve(
            |x| vec![x[0] * x[0] - x[1] - 1.0, x[0] + x[1] * x[1] - 3.0],
            &[1.0, 1.0],
            None,
            1.49012e-8,
        )
        .map_or_else(
            |e| e.kind().name().to_string(),
            |r| {
                format!(
                    "[{}, {}]",
                    list(&r.x),
                    if r.success { "True" } else { "False" }
                )
            },
        )
    }));
    cases.push(case("op.nnls_a", || nnls_text(&[1.0, 2.0, 0.5, 1.5, 0.3])));
    cases.push(case("op.nnls_b", || nnls_text(&[1.0, 2.0, 3.0, 4.0, 5.0])));
    cases.push(case("op.nnls_c", || {
        nnls_text(&[-1.0, -2.0, 0.5, -1.5, 0.3])
    }));
    cases.push(case("op.lsq_lsq_linear", || {
        so::lsq_linear(&na(), &[1.0, 2.0, 0.5, 1.5, 0.3], None).map_or_else(
            |e| e.kind().name().to_string(),
            |r| format!("[{}, {}]", list(&r.x), r.cost.py_repr()),
        )
    }));
    cases.push(case("op.lsq_lsq_linear_bounded", || {
        so::lsq_linear(
            &na(),
            &[1.0, 2.0, 0.5, 1.5, 0.3],
            Some((vec![0.0, 0.0, -1.0], vec![0.4, 2.0, 0.3])),
        )
        .map_or_else(
            |e| e.kind().name().to_string(),
            |r| format!("[{}, {}]", list(&r.x), r.cost.py_repr()),
        )
    }));
}

const INF: f64 = f64::INFINITY;

struct Lp {
    name: &'static str,
    c: Vec<f64>,
    a_ub: Vec<Vec<f64>>,
    b_ub: Vec<f64>,
    a_eq: Vec<Vec<f64>>,
    b_eq: Vec<f64>,
    bounds: Option<Vec<(f64, f64)>>,
}

fn lps() -> Vec<Lp> {
    let lp = |name,
              c: &[f64],
              a_ub: &[&[f64]],
              b_ub: &[f64],
              a_eq: &[&[f64]],
              b_eq: &[f64],
              bounds: Option<Vec<(f64, f64)>>| Lp {
        name,
        c: c.to_vec(),
        a_ub: a_ub.iter().map(|r| r.to_vec()).collect(),
        b_ub: b_ub.to_vec(),
        a_eq: a_eq.iter().map(|r| r.to_vec()).collect(),
        b_eq: b_eq.to_vec(),
        bounds,
    };
    vec![
        lp(
            "classic",
            &[-1.0, -2.0],
            &[&[1.0, 1.0], &[1.0, -1.0], &[-1.0, 2.0]],
            &[4.0, 2.0, 6.0],
            &[],
            &[],
            None,
        ),
        lp(
            "bounds",
            &[1.0, 1.0],
            &[&[-1.0, -2.0]],
            &[-3.0],
            &[],
            &[],
            Some(vec![(0.0, 4.0), (0.0, 4.0)]),
        ),
        lp(
            "eq",
            &[1.0, 2.0, 3.0],
            &[&[1.0, 0.0, 1.0]],
            &[4.0],
            &[&[1.0, 1.0, 1.0]],
            &[5.0],
            Some(vec![(0.0, INF), (0.0, INF), (0.0, INF)]),
        ),
        lp(
            "free",
            &[1.0, -2.0],
            &[&[1.0, 1.0], &[-1.0, 1.0]],
            &[5.0, 3.0],
            &[],
            &[],
            Some(vec![(-INF, INF), (0.0, 4.0)]),
        ),
        lp(
            "infeasible",
            &[1.0, 1.0],
            &[&[1.0, 1.0], &[-1.0, -1.0]],
            &[1.0, -3.0],
            &[],
            &[],
            None,
        ),
        lp(
            "unbounded",
            &[-1.0, -1.0],
            &[&[1.0, -1.0]],
            &[1.0],
            &[],
            &[],
            None,
        ),
        lp(
            "negb",
            &[2.0, 3.0],
            &[&[-1.0, -1.0], &[-1.0, 2.0]],
            &[-4.0, 2.0],
            &[],
            &[],
            None,
        ),
        lp(
            "diet",
            &[2.0, 3.5, 8.0, 1.5],
            &[
                &[-0.5, -0.3, -0.1, -0.4],
                &[-0.1, -0.5, -0.4, -0.2],
                &[-0.2, -0.2, -0.5, -0.1],
            ],
            &[-1.0, -0.8, -0.9],
            &[],
            &[],
            None,
        ),
        lp(
            "ub_only",
            &[-3.0, -2.0],
            &[&[2.0, 1.0]],
            &[10.0],
            &[],
            &[],
            Some(vec![(-INF, 3.0), (0.0, 5.0)]),
        ),
    ]
}

fn lp_cases(cases: &mut Vec<Case>) {
    for l in lps() {
        let name = l.name;
        cases.push(case(format!("op.linprog_{name}"), move || {
            let p = LinearProgram {
                c: l.c.clone(),
                a_ub: l.a_ub.clone(),
                b_ub: l.b_ub.clone(),
                a_eq: l.a_eq.clone(),
                b_eq: l.b_eq.clone(),
                bounds: l.bounds.clone(),
            };
            so::linprog(&p).map_or_else(
                |e| e.kind().name().to_string(),
                |r| {
                    if r.status == 0 {
                        format!("[0, {}, {}]", list(&r.x), r.fun.py_repr())
                    } else {
                        format!("[{}, None, None]", r.status)
                    }
                },
            )
        }));
    }
    let matrices: Vec<(&str, Vec<Vec<f64>>)> = vec![
        (
            "sq",
            vec![
                vec![4.0, 1.0, 3.0],
                vec![2.0, 0.0, 5.0],
                vec![3.0, 2.0, 2.0],
            ],
        ),
        (
            "tall",
            vec![
                vec![4.0, 1.0],
                vec![2.0, 0.0],
                vec![3.0, 2.0],
                vec![1.0, 5.0],
            ],
        ),
        (
            "wide",
            vec![vec![4.0, 1.0, 3.0, 7.0], vec![2.0, 0.0, 5.0, 1.0]],
        ),
        (
            "five",
            vec![
                vec![7.0, 5.0, 9.0, 8.0, 11.0],
                vec![9.0, 12.0, 7.0, 11.0, 9.0],
                vec![8.0, 5.0, 4.0, 6.0, 9.0],
                vec![7.0, 3.0, 10.0, 6.0, 8.0],
                vec![10.0, 6.0, 12.0, 8.0, 7.0],
            ],
        ),
    ];
    for (name, m) in matrices {
        for mx in [false, true] {
            let m = m.clone();
            cases.push(case(
                format!("op.lsa_{name}_{}", if mx { "max" } else { "min" }),
                move || {
                    so::linear_sum_assignment(&m, mx).map_or_else(
                        |e| e.kind().name().to_string(),
                        |(r, c)| {
                            let f = |v: &[usize]| {
                                format!(
                                    "[{}]",
                                    v.iter()
                                        .map(ToString::to_string)
                                        .collect::<Vec<_>>()
                                        .join(", ")
                                )
                            };
                            format!("[{}, {}]", f(&r), f(&c))
                        },
                    )
                },
            ));
        }
    }
    let isos: [&[f64]; 5] = [
        &[1.0, 3.0, 2.0, 4.0, 3.5, 5.0],
        &[5.0, 4.0, 3.0, 2.0, 1.0],
        &[1.0, 2.0, 3.0],
        &[3.0, 1.0, 2.0, 1.5, 4.0, 3.9, 6.0],
        &[2.0],
    ];
    for (k, y) in isos.iter().enumerate() {
        let y = y.to_vec();
        let w: Vec<f64> = (0..y.len()).map(|i| 1.0 + (i % 3) as f64).collect();
        let (y1, y2, w2) = (y.clone(), y.clone(), w);
        cases.push(case(format!("op.isotonic_{k}"), move || {
            so::isotonic_regression(&y, None, true)
                .map_or_else(|e| e.kind().name().to_string(), |v| list(&v))
        }));
        cases.push(case(format!("op.isotonic_dec_{k}"), move || {
            so::isotonic_regression(&y1, None, false)
                .map_or_else(|e| e.kind().name().to_string(), |v| list(&v))
        }));
        cases.push(case(format!("op.isotonic_w_{k}"), move || {
            so::isotonic_regression(&y2, Some(&w2), true)
                .map_or_else(|e| e.kind().name().to_string(), |v| list(&v))
        }));
    }
    let pts: [&[f64]; 3] = [&[1.0, 1.0], &[-1.2, 1.0, 0.5, 2.0], &[0.3, 0.2]];
    cases.push(case("op.rosen", move || {
        format!(
            "[{}]",
            pts.iter()
                .map(|p| so::rosen(p).py_repr())
                .collect::<Vec<_>>()
                .join(", ")
        )
    }));
    cases.push(case("op.rosen_der", move || {
        format!(
            "[{}]",
            pts.iter()
                .map(|p| list(&so::rosen_der(p)))
                .collect::<Vec<_>>()
                .join(", ")
        )
    }));
    cases.push(case("op.rosen_hess", move || {
        format!(
            "[{}]",
            pts.iter()
                .map(|p| matrix_text(&so::rosen_hess(p)))
                .collect::<Vec<_>>()
                .join(", ")
        )
    }));
}

fn legacy_cases(cases: &mut Vec<Case>) {
    use so::{FixedPointMethod, NonlinOptions};
    cases.push(case("op.leg_fmin", move || {
        let a = so::fmin(rosen, &[-1.2, 1.0, 0.8], 1e-4, 1e-4, None, None).unwrap();
        let b = so::fmin(rosen, &[1.3, 0.7], 1e-8, 1e-8, None, None).unwrap();
        let c = so::fmin_powell(rosen, &[-1.2, 1.0], 1e-4, 1e-4, None, None).unwrap();
        // fmin returns the warning flag: 0 on success, 1 or 2 for the limits
        let flag = |r: &OptimizeResult| if r.success { 0 } else { r.status };
        format!(
            "[[{}, {}, {}, {}, {}], [{}, {}, {}, {}, {}], [{}, {}]]",
            list(&a.x),
            a.fun.py_repr(),
            a.nit,
            a.nfev,
            flag(&a),
            list(&b.x),
            b.fun.py_repr(),
            b.nit,
            b.nfev,
            flag(&b),
            list(&c.x),
            c.fun.py_repr()
        )
    }));

    cases.push(case("op.leg_fmin_grad", || {
        let mut g = rosen_der;
        let a = so::fmin_bfgs(
            rosen,
            &[-1.2, 1.0, 0.8],
            Some(&mut g),
            1e-8,
            so::DEFAULT_EPS,
            None,
        )
        .unwrap();
        let b = so::fmin_bfgs(rosen, &[-1.2, 1.0], None, 1e-5, so::DEFAULT_EPS, None).unwrap();
        let mut g2 = rosen_der;
        let c = so::fmin_cg(
            rosen,
            &[-1.2, 1.0],
            Some(&mut g2),
            1e-8,
            so::DEFAULT_EPS,
            None,
        )
        .unwrap();
        let d = so::fmin_cg(rosen, &[1.3, 0.7], None, 1e-5, so::DEFAULT_EPS, None).unwrap();
        format!(
            "[{}, {}, {}, {}]",
            list(&a.x),
            list(&b.x),
            list(&c.x),
            list(&d.x)
        )
    }));
    cases.push(case("op.lbfgsb_leg", || {
        let mut g = rosen_der;
        let a = so::fmin_l_bfgs_b(
            rosen,
            &[-1.2, 1.0],
            Some(&mut g),
            None,
            10,
            10.0,
            1e-9,
            1e-8,
            15000,
            15000,
        )
        .unwrap();
        let bounds = Bounds {
            lb: vec![-2.0, -1.0],
            ub: vec![0.5, 2.0],
        };
        let b = so::fmin_l_bfgs_b(
            rosen,
            &[-1.2, 1.0],
            None,
            Some(bounds),
            10,
            10.0,
            1e-9,
            1e-8,
            15000,
            15000,
        )
        .unwrap();
        format!(
            "[[{}, {}], [{}, {}]]",
            list(&a.x),
            a.fun.py_repr(),
            list(&b.x),
            b.fun.py_repr()
        )
    }));
    cases.push(case("op.leg_grad", || {
        let x = [-1.2, 1.0, 0.7];
        format!(
            "[{}, {}, {}, {}, {}]",
            list(&so::approx_fprime(&x, rosen, so::APPROX_EPSILON)),
            list(&so::approx_fprime(&x, rosen, 1e-6)),
            so::check_grad(rosen, rosen_der, &x, so::APPROX_EPSILON).py_repr(),
            so::check_grad(
                rosen,
                |v| rosen_der(v).iter().map(|g| 2.0 * g).collect(),
                &x,
                so::APPROX_EPSILON
            )
            .py_repr(),
            list(&so::rosen_hess_prod(&x, &[0.3, -1.0, 2.0]).unwrap())
        )
    }));
    cases.push(case("op.leg_linesearch", || {
        let x = [-1.2, 1.0];
        let pk: Vec<f64> = rosen_der(&x).iter().map(|g| -g).collect();
        let show = |r: so::LineSearchResult| {
            format!(
                "[{}, {}, {}, {}, {}, {}]",
                r.alpha.map_or("None".to_string(), |v| v.py_repr()),
                (r.fc as f64).py_repr(),
                (r.gc as f64).py_repr(),
                r.new_fval.map_or("None".to_string(), |v| v.py_repr()),
                r.old_fval.py_repr(),
                r.new_grad.map_or("None".to_string(), |g| list(&g))
            )
        };
        let a = so::line_search(rosen, rosen_der, &x, &pk, None, None, None, 1e-4, 0.9, None);
        let b = so::line_search(
            rosen,
            rosen_der,
            &x,
            &pk,
            None,
            None,
            None,
            1e-4,
            0.5,
            Some(1.0),
        );
        let c = so::line_search(
            |v| v.iter().map(|t| t * t).sum(),
            |v| v.iter().map(|t| 2.0 * t).collect(),
            &[3.0, -1.0],
            &[-1.0, 0.5],
            None,
            None,
            None,
            1e-4,
            0.9,
            None,
        );
        format!("[{}, {}, {}]", show(a), show(b), show(c))
    }));
    cases.push(case("op.leg_fixed_point", || {
        let f = |x: &[f64]| vec![(10.0 / (x[0] + 3.0)).sqrt()];
        let g = |x: &[f64]| vec![(10.0 / (x[1] + 3.0)).sqrt(), (10.0 / (x[0] + 3.0)).sqrt()];
        format!(
            "[{}, {}, {}, {}]",
            list(&so::fixed_point(f, &[1.0], 1e-8, 500, FixedPointMethod::Del2).unwrap()),
            list(&so::fixed_point(f, &[1.0], 1e-10, 500, FixedPointMethod::Iteration).unwrap()),
            list(&so::fixed_point(g, &[1.0, 2.0], 1e-8, 500, FixedPointMethod::Del2).unwrap()),
            list(
                &so::fixed_point(
                    |x| vec![x[0].cos()],
                    &[0.5],
                    1e-12,
                    500,
                    FixedPointMethod::Del2
                )
                .unwrap()
            )
        )
    }));
    cases.push(case("op.leg_fixed_point_fail", || {
        so::fixed_point(
            |x| vec![2.0 * x[0] + 1.0],
            &[1.0],
            1e-8,
            20,
            FixedPointMethod::Iteration,
        )
        .map_or_else(|e| e.kind().name().to_string(), |v| list(&v))
    }));
    cases.push(case("op.leg_brute", || {
        let r2 = [(-2.0, 2.0), (-1.0, 3.0)];
        let a = so::brute(rosen, &r2, 11, true).unwrap();
        let b = so::brute(rosen, &r2, 11, false).unwrap();
        let c = so::brute(|x| (x[0] - 0.3).powi(2), &[(-1.0, 1.0)], 9, false).unwrap();
        format!(
            "[[{}, {}], [{}, {}], [{}, {}]]",
            list(&a.x),
            a.fun.py_repr(),
            list(&b.x),
            b.fun.py_repr(),
            list(&c.x),
            c.fun.py_repr()
        )
    }));
    cases.push(case("op.leg_nonlin", || {
        let ff = |x: &[f64]| {
            vec![
                x[0] + 0.5 * (x[0] - x[1]).powi(3) - 1.0,
                0.5 * (x[1] - x[0]).powi(3) + x[1],
            ]
        };
        let gg = |x: &[f64]| ff(x).iter().map(|v| -v).collect::<Vec<_>>();
        let o = NonlinOptions {
            f_tol: 1e-12,
            ..NonlinOptions::default()
        };
        let z = [0.0, 0.0];
        format!(
            "[{}, {}, {}, {}, {}, {}, {}, {}, {}, {}]",
            list(&so::broyden1(ff, &z, &o).unwrap()),
            list(&so::broyden2(ff, &z, &o).unwrap()),
            list(&so::anderson(ff, &z, 5, 0.01, &o).unwrap()),
            list(&so::anderson(ff, &z, 3, 0.1, &o).unwrap()),
            list(&so::diagbroyden(ff, &z, &o).unwrap()),
            list(
                &so::linearmixing(
                    ff,
                    &z,
                    &NonlinOptions {
                        alpha: Some(-0.5),
                        ..o
                    }
                )
                .unwrap()
            ),
            list(
                &so::excitingmixing(
                    gg,
                    &z,
                    1.0,
                    &NonlinOptions {
                        alpha: Some(0.3),
                        ..o
                    }
                )
                .unwrap()
            ),
            list(&so::linearmixing(gg, &z, &o).unwrap()),
            list(&so::broyden1(gg, &z, &o).unwrap()),
            list(
                &so::broyden1(
                    ff,
                    &[2.0, -1.0],
                    &NonlinOptions {
                        alpha: Some(0.1),
                        ..o
                    }
                )
                .unwrap()
            )
        )
    }));
    cases.push(case("op.leg_nonlin_fail", || {
        let o = NonlinOptions {
            maxiter: Some(5),
            ..NonlinOptions::default()
        };
        // SciPy's NoConvergence is a runtime failure here
        so::linearmixing(|x| vec![x[0] * x[0] + 1.0], &[1.0], &o)
            .map_or_else(|_| "NoConvergence".to_string(), |v| list(&v))
    }));
}

#[derive(Clone, Copy)]
struct DenseJ;

impl so::Jacobian for DenseJ {
    fn matvec(&self, v: &[f64]) -> Vec<f64> {
        vec![2.0 * v[0] + v[1], 0.5 * v[0] + 3.0 * v[1]]
    }
    fn solve(&self, v: &[f64]) -> Vec<f64> {
        let det = 2.0 * 3.0 - 1.0 * 0.5;
        vec![(3.0 * v[0] - v[1]) / det, (-0.5 * v[0] + 2.0 * v[1]) / det]
    }
}

fn all_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    cases.push(case("op.x_qap", || {
        use so::{QapMethod, QapOptions, QapStart};
        let mut g = num_rs::random::default_rng(Some(9));
        let a0 = g.integers::<i64>(0, 6, &[8, 8], false).expect("a").to_vec();
        let b0 = g.integers::<i64>(0, 6, &[8, 8], false).expect("b").to_vec();
        let sym = |v: &[i64]| -> Vec<Vec<f64>> {
            (0..8)
                .map(|i| {
                    (0..8)
                        .map(|j| (v[i * 8 + j] + v[j * 8 + i]) as f64)
                        .collect()
                })
                .collect()
        };
        let (a, b) = (sym(&a0), sym(&b0));
        let show = |r: so::QapResult| {
            format!(
                "[[{}], {}, {}]",
                r.col_ind
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", "),
                r.fun.py_repr(),
                r.nit
            )
        };
        let rng = |s: u128| num_rs::random::default_rng(Some(s));
        let run = |m: QapMethod, o: QapOptions, s: u128| {
            show(so::quadratic_assignment(&a, &b, m, &o, &mut rng(s)).expect("qap"))
        };
        let d = QapOptions::default;
        let parts = [
            run(QapMethod::Faq, d(), 0),
            run(
                QapMethod::Faq,
                QapOptions {
                    maximize: true,
                    ..d()
                },
                0,
            ),
            run(
                QapMethod::Faq,
                QapOptions {
                    partial_match: vec![(0, 3), (4, 1)],
                    ..d()
                },
                0,
            ),
            run(
                QapMethod::Faq,
                QapOptions {
                    p0: QapStart::Randomized,
                    ..d()
                },
                5,
            ),
            run(
                QapMethod::Faq,
                QapOptions {
                    tol: 1e-6,
                    maxiter: 100,
                    ..d()
                },
                0,
            ),
            run(QapMethod::TwoOpt, d(), 2),
            run(
                QapMethod::TwoOpt,
                QapOptions {
                    maximize: true,
                    partial_match: vec![(1, 1)],
                    partial_guess: vec![(0, 5), (2, 2)],
                    ..d()
                },
                3,
            ),
        ];
        format!("[{}]", parts.join(", "))
    }));
    cases.push(case("op.x_milp", || {
        let inf = f64::INFINITY;
        let run =
            |c: &[f64], integ: &[bool], rows: &[(Vec<f64>, f64, f64)], b: Option<&[(f64, f64)]>| {
                let r = so::milp(c, integ, b, rows).expect("milp");
                if r.success {
                    format!("[{}, {}, {}]", r.status, list(&r.x), r.fun.py_repr())
                } else {
                    format!("[{}, None, None]", r.status)
                }
            };
        let parts = [
            run(
                &[-1.0, -1.5],
                &[true, true],
                &[(vec![-1.0, 1.0], -inf, 1.0), (vec![8.0, 2.0], -inf, 19.0)],
                None,
            ),
            run(
                &[-8.0, -5.0, -3.0],
                &[true, true, false],
                &[
                    (vec![1.0, 1.0, 1.0], -inf, 6.5),
                    (vec![3.0, 2.0, 0.0], -inf, 12.5),
                ],
                None,
            ),
            run(
                &[3.0, 2.0],
                &[true, false],
                &[(vec![1.0, 1.0], 2.5, inf), (vec![1.0, -1.0], -1.0, 4.0)],
                None,
            ),
            run(
                &[-1.0, -2.0],
                &[true, true],
                &[(vec![1.0, 1.0], -inf, 2.5)],
                Some(&[(0.0, 3.0), (0.0, 3.0)]),
            ),
            run(
                &[1.0, 1.0],
                &[true, true],
                &[(vec![2.0, 2.0], 3.0, 3.0)],
                None,
            ),
            run(&[-1.0], &[false], &[(vec![1.0], -inf, inf)], None),
            run(
                &[2.0, 3.0, 4.0],
                &[true, true, true],
                &[
                    (vec![3.0, 2.0, 1.0], 10.0, inf),
                    (vec![2.0, 5.0, 3.0], 15.0, inf),
                ],
                None,
            ),
        ];
        format!("[{}]", parts.join(", "))
    }));
    cases.push(case("op.x_inverse_jacobian", || {
        let inv = so::InverseJacobian::new(DenseJ);
        format!("[{}, [2, 2]]", list(&inv.matvec(&[1.0, 2.0])))
    }));
    lsq_cases(&mut cases);
    lp_cases(&mut cases);
    minimize_cases(&mut cases);
    legacy_cases(&mut cases);
    let solvers: [(&str, Solver); 4] = [
        ("bisect", |f, a, b, x, r, m| so::bisect(f, a, b, x, r, m)),
        ("ridder", |f, a, b, x, r, m| so::ridder(f, a, b, x, r, m)),
        ("brentq", |f, a, b, x, r, m| so::brentq(f, a, b, x, r, m)),
        ("brenth", |f, a, b, x, r, m| so::brenth(f, a, b, x, r, m)),
    ];
    for (name, f, a, b) in root_functions() {
        for (m, solver) in solvers {
            cases.push(case(format!("op.root_{name}_{m}"), move || {
                roots(solver(f, a, b, XTOL, RTOL, 100))
            }));
        }
    }
    cases.push(case("op.global_min", || {
        use std::f64::consts::PI;
        let ras = |x: &[f64]| {
            20.0 + x[0] * x[0] + x[1] * x[1]
                - 10.0 * ((2.0 * PI * x[0]).cos() + (2.0 * PI * x[1]).cos())
        };
        let sh = |x: &[f64]| {
            (x[0] - 1.3).powi(2) + (x[1] + 0.7).powi(2) + 0.3 * (3.0 * x[0]).sin().powi(2)
        };
        let b = [(-5.12, 5.12), (-5.12, 5.12)];
        let bh = so::basinhopping(
            |x| (14.5 * x[0] - 0.3).cos() + (x[0] + 0.2) * x[0],
            &[1.0],
            &so::BasinhoppingOptions {
                seed: 1,
                ..so::BasinhoppingOptions::default()
            },
        )
        .expect("bh");
        let da = so::dual_annealing(ras, &b, 1).expect("da");
        let di = so::direct(ras, &b).expect("direct");
        let sg = so::shgo(ras, &b, 64).expect("shgo");
        let sg2 = so::shgo(sh, &[(-3.0, 3.0), (-3.0, 3.0)], 64).expect("shgo2");
        let row = |x: &[f64], f: f64| {
            let mut v = x.to_vec();
            v.push(f);
            list(&v)
        };
        format!(
            "[{}, {}, {}, {}, {}]",
            row(&bh.x[..1], bh.fun),
            row(&da.x, da.fun),
            row(&di.x, di.fun),
            row(&sg.x, sg.fun),
            row(&sg2.x, sg2.fun)
        )
    }));
    cases.push(case("op.root_samesign", || {
        roots(so::brentq(|x| x * x + 1.0, -1.0, 1.0, XTOL, RTOL, 100))
    }));
    cases.push(case("op.root_nonconv", || {
        roots(so::brentq(|x| x.powi(3) - 2.0, 0.0, 5.0, XTOL, RTOL, 2))
    }));
    for (name, f, d, d2, x0) in newton_functions() {
        cases.push(case(format!("op.newton_{name}"), move || {
            newton_text(f, Some(d), None, x0, None)
        }));
        cases.push(case(format!("op.halley_{name}"), move || {
            newton_text(f, Some(d), Some(d2), x0, None)
        }));
        cases.push(case(format!("op.secant_{name}"), move || {
            newton_text(f, None, None, x0, None)
        }));
        cases.push(case(format!("op.secant_x1_{name}"), move || {
            newton_text(f, None, None, x0, Some(x0 + 0.5))
        }));
    }
    for (name, f) in min_functions() {
        cases.push(case(format!("op.brent_{name}"), move || {
            so::brent(f, Brack::Default, 1.48e-8, 500).map_or_else(
                |e| e.kind().name().to_string(),
                |r| {
                    format!(
                        "[{}, {}, {}, {}]",
                        r.x.py_repr(),
                        r.fun.py_repr(),
                        r.nit,
                        r.nfev
                    )
                },
            )
        }));
        cases.push(case(format!("op.brent_pair_{name}"), move || {
            so::brent(f, Brack::Pair(-1.0, 2.0), 1.48e-8, 500).map_or_else(
                |e| e.kind().name().to_string(),
                |r| {
                    format!(
                        "[{}, {}, {}, {}]",
                        r.x.py_repr(),
                        r.fun.py_repr(),
                        r.nit,
                        r.nfev
                    )
                },
            )
        }));
        cases.push(case(format!("op.golden_{name}"), move || {
            so::golden(f, Brack::Default, 1.4901161193847656e-8, 5000).map_or_else(
                |e| e.kind().name().to_string(),
                |r| format!("[{}, {}, {}]", r.x.py_repr(), r.fun.py_repr(), r.nfev),
            )
        }));
        cases.push(case(format!("op.golden_pair_{name}"), move || {
            so::golden(f, Brack::Pair(-1.0, 2.0), 1.4901161193847656e-8, 5000).map_or_else(
                |e| e.kind().name().to_string(),
                |r| format!("[{}, {}, {}]", r.x.py_repr(), r.fun.py_repr(), r.nfev),
            )
        }));
        cases.push(case(format!("op.fminbound_{name}"), move || {
            so::fminbound(f, -3.0, 4.0, 1e-5, 500).map_or_else(
                |e| e.kind().name().to_string(),
                |r| {
                    format!(
                        "[{}, {}, {}, {}]",
                        r.x.py_repr(),
                        r.fun.py_repr(),
                        i32::from(!r.success),
                        r.nfev
                    )
                },
            )
        }));
        cases.push(case(format!("op.bracket_{name}"), move || {
            so::bracket(f, 0.0, 1.0, 110.0, 1000).map_or_else(
                |e| e.kind().name().to_string(),
                |b| {
                    let mut v = list(&[b.xa, b.xb, b.xc, b.fa, b.fb, b.fc]);
                    v.truncate(v.len() - 1);
                    format!("{v}, {}]", b.funcalls)
                },
            )
        }));
    }
    cases.push(case("op.brent_triple", || {
        so::brent(
            |x| (x - 1.0).powi(2),
            Brack::Triple(-2.0, 0.5, 3.0),
            1.48e-8,
            500,
        )
        .map_or_else(
            |e| e.kind().name().to_string(),
            |r| {
                format!(
                    "[{}, {}, {}, {}]",
                    r.x.py_repr(),
                    r.fun.py_repr(),
                    r.nit,
                    r.nfev
                )
            },
        )
    }));
    cases.push(case("op.brent_bad_triple", || {
        so::brent(
            |x| (x - 1.0).powi(2),
            Brack::Triple(-2.0, 1.5, 0.5),
            1.48e-8,
            500,
        )
        .map_or_else(|e| e.kind().name().to_string(), |_| String::new())
    }));
    cases.push(case("op.fminbound_bad", || {
        so::fminbound(|x| x * x, 2.0, 1.0, 1e-5, 500)
            .map_or_else(|e| e.kind().name().to_string(), |_| String::new())
    }));
    cases
}

#[test]
fn matches_scipy() {
    check_by(|n| n.starts_with("op."), &all_cases());
}
