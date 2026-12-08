//! The names that no other parity test called: the cases `gap.*` of `tests/golden/generate.py`. Where SciPy's random streams are not
//! reproducible here (the UNU.RAN samplers) the case compares properties of a sample (its size, mean and variance within a margin).

use num_rs::ma::MaskedArray;
use num_rs::ndarray::NdArray;
use python_array::prelude::PyRepr;
use sci_rs::interpolate as ip;
use sci_rs::io;
use sci_rs::optimize::{
    self as so, ApproxType, Bfgs, HessianUpdateStrategy, MinimizeMethod, NonlinMethod,
    NonlinOptions, OptimizeResult, RootResults, Sr1,
};
use sci_rs::sparse as sx;
use sci_rs::spatial::KdTree;
use sci_rs::stats as st;
use sci_rs::stats::distribution::{Abs, Distribution, Normal};
use sci_rs::stats::{
    Alternative, BootstrapKind, BootstrapMethod, ContinuousDist, DiscreteDist, Frozen,
    FrozenDiscrete, Gamma, Logistic, MonteCarloMethod, QmcEngine, Uniform,
};

use super::golden::{Case, check};

fn case(name: impl Into<String>, run: impl Fn() -> String + 'static) -> Case {
    (name.into(), Box::new(run))
}

fn f(v: f64) -> String {
    v.py_repr()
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

fn ints(values: &[usize]) -> String {
    format!(
        "[{}]",
        values
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn nested(parts: &[String]) -> String {
    format!("[{}]", parts.join(", "))
}

fn boolean(b: bool) -> String {
    (if b { "True" } else { "False" }).to_string()
}

/// `isinstance(x, Class)` is true in Rust when the value has the type: the function only compiles for that type.
fn is<T>(_: &T) -> String {
    boolean(true)
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

fn var(v: &[f64]) -> f64 {
    let m = mean(v);
    v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / v.len() as f64
}

const XS: [f64; 4] = [-3.0, -0.4, 0.3, 1.7];
const PS: [f64; 4] = [0.1, 0.5, 0.7, 0.95];

/// pdf, cdf, ppf, mean, variance, entropy and support of a distribution with a location and a scale.
fn rep_frozen<D: ContinuousDist + Copy>(d: D, loc: f64, scale: f64) -> String {
    let fr = Frozen::new(d, loc, scale);
    let (a, b) = d.support();
    nested(&[
        list(&XS.map(|x| fr.pdf(x))),
        list(&XS.map(|x| fr.cdf(x))),
        list(&PS.map(|p| fr.ppf(p))),
        f(fr.mean()),
        f(fr.var()),
        f(fr.entropy()),
        list(&[loc + scale * a, loc + scale * b]),
    ])
}

fn rep_dist(d: &dyn Distribution) -> String {
    let (a, b) = d.support();
    nested(&[
        list(&XS.map(|x| d.pdf(x))),
        list(&XS.map(|x| d.cdf(x))),
        list(&PS.map(|p| d.icdf(p))),
        f(d.mean()),
        f(d.variance()),
        f(d.entropy()),
        list(&[a, b]),
    ])
}

fn std_normal_pdf(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt()
}

fn std_normal_cdf(x: f64) -> f64 {
    sci_rs::special::ndtr(x)
}

/// A sample of a standard normal: its size, and whether its mean, variance and range are what they should be.
fn sample_report(v: &[f64]) -> String {
    nested(&[
        ints(&[v.len()]),
        boolean(mean(v).abs() < 0.15),
        boolean((var(v) - 1.0).abs() < 0.2),
        boolean(
            v.iter().copied().fold(f64::INFINITY, f64::min) > -9.0
                && v.iter().copied().fold(f64::NEG_INFINITY, f64::max) < 9.0,
        ),
    ])
}

fn ma(data: &[f64], mask: &[u8]) -> MaskedArray<f64> {
    let n = data.len();
    MaskedArray::new(
        NdArray::from_vec(data.to_vec(), &[n]).unwrap(),
        Some(NdArray::from_vec(mask.iter().map(|m| *m != 0).collect(), &[n]).unwrap()),
    )
    .unwrap()
}

fn ol(v: &MaskedArray<f64>) -> String {
    format!(
        "[{}]",
        v.tolist()
            .iter()
            .map(|x| x.map_or("None".to_string(), |v| v.py_repr()))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// `rv_continuous` subclass with `_pdf(x) = 2 x` on `[0, 1]`.
#[derive(Clone, Copy, Debug)]
struct Tri;

impl ContinuousDist for Tri {
    fn support(&self) -> (f64, f64) {
        (0.0, 1.0)
    }
    fn pdf0(&self, x: f64) -> f64 {
        2.0 * x
    }
    fn cdf0(&self, x: f64) -> f64 {
        x * x
    }
    fn ppf0(&self, q: f64) -> f64 {
        q.sqrt()
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        (2.0 / 3.0, 1.0 / 18.0, -0.565_685_424_949_238_1, -0.6)
    }
    fn entropy0(&self) -> f64 {
        0.5 - std::f64::consts::LN_2
    }
}

/// `rv_discrete(values=([1, 2, 4, 7], [0.1, 0.2, 0.3, 0.4]))`.
#[derive(Clone, Copy, Debug)]
struct Table;

const KS: [f64; 4] = [1.0, 2.0, 4.0, 7.0];
const PK: [f64; 4] = [0.1, 0.2, 0.3, 0.4];

impl DiscreteDist for Table {
    fn support(&self) -> (f64, f64) {
        (1.0, 7.0)
    }
    fn pmf0(&self, k: f64) -> f64 {
        KS.iter().position(|&v| v == k).map_or(0.0, |i| PK[i])
    }
    fn cdf0(&self, k: f64) -> f64 {
        let mut s = 0.0;
        for (v, p) in KS.iter().zip(PK) {
            if *v <= k {
                s += p;
            }
        }
        s
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let m: f64 = KS.iter().zip(PK).map(|(k, p)| k * p).sum();
        let v: f64 = KS.iter().zip(PK).map(|(k, p)| (k - m).powi(2) * p).sum();
        (m, v, f64::NAN, f64::NAN)
    }
}

fn mvs_rep<D: ContinuousDist>(g: &Frozen<D>) -> String {
    let (lo, hi) = g.interval(0.9);
    nested(&[
        f(g.mean()),
        f(g.std_dev()),
        list(&[lo, hi]),
        f(g.pdf(2.0)),
        f(g.cdf(3.0)),
    ])
}

fn mvs(data: &[f64]) -> String {
    match st::mvsdist(data).expect("mvsdist") {
        st::MvsDist::Large { mean, std, var } => {
            nested(&[mvs_rep(&mean), mvs_rep(&var), mvs_rep(&std)])
        }
        st::MvsDist::Small { mean, std, var } => {
            nested(&[mvs_rep(&mean), mvs_rep(&var), mvs_rep(&std)])
        }
    }
}

fn nonlin_f(x: &[f64]) -> Vec<f64> {
    vec![
        2.0 * x[0] + x[1].powi(3) - 3.0,
        x[0].powi(3) + 2.0 * x[1] - 3.0,
    ]
}

fn stats_cases(cases: &mut Vec<Case>) {
    cases.push(case("gap.st_methods", || {
        let x = [1.2, 3.4, 2.2, 5.1, 4.4, 3.9, 2.8];
        let g = || num_rs::random::default_rng(Some(31));
        let bm = BootstrapMethod {
            n_resamples: 300,
            method: BootstrapKind::Percentile,
        };
        let bd = BootstrapMethod::default();
        let mm = MonteCarloMethod { n_resamples: 400 };
        let md = MonteCarloMethod::default();
        let name = |k: BootstrapKind| {
            match k {
                BootstrapKind::Bca => "BCa",
                BootstrapKind::Percentile => "percentile",
                BootstrapKind::Basic => "basic",
            }
            .py_repr()
        };
        let b = st::bootstrap(
            &[&x],
            &|p: &[&[f64]]| mean(p[0]),
            bm,
            false,
            0.95,
            Alternative::TwoSided,
            &mut g(),
        )
        .expect("bootstrap");
        let mut rg = g();
        let mut rvs = |r: usize, c: usize| rg.normal(3.0, 1.5, &[r * c]).expect("n").to_vec();
        let mc = st::monte_carlo_test(
            &[&x],
            &mut [&mut rvs],
            &|p: &[&[f64]]| mean(p[0]),
            mm.n_resamples,
            Alternative::TwoSided,
        )
        .expect("mc");
        nested(&[
            format!(
                "[{}, {}, {}, {}, {}, {}]",
                bm.n_resamples,
                name(bm.method),
                bd.n_resamples,
                name(bd.method),
                mm.n_resamples,
                md.n_resamples
            ),
            list(&[b.low, b.high, b.standard_error]),
            list(&[mc.statistic, mc.pvalue]),
        ])
    }));
    cases.push(case("gap.st_logistic_uniform", || {
        nested(&[
            rep_frozen(Logistic, 0.0, 1.0),
            rep_frozen(Uniform, -1.0, 4.0),
        ])
    }));
    cases.push(case("gap.st_abs", || {
        let a = Abs(Box::new(Normal {
            mu: 1.0,
            sigma: 2.0,
        }));
        let b = Abs(Box::new(Normal {
            mu: -0.5,
            sigma: 1.5,
        }));
        nested(&[rep_dist(&a), rep_dist(&b)])
    }));
    cases.push(case("gap.st_erlang", || {
        let e = Frozen::new(Gamma { a: 3.0 }, 0.5, 2.0);
        let xs = [-1.0, 0.5, 1.0, 3.0, 8.0];
        let q = [0.05, 0.3, 0.5, 0.9];
        let (m, v, s, k) = e.stats();
        nested(&[
            list(&xs.map(|x| e.pdf(x))),
            list(&xs.map(|x| e.cdf(x))),
            list(&xs.map(|x| e.sf(x))),
            list(&q.map(|p| e.ppf(p))),
            list(&q.map(|p| e.isf(p))),
            list(&[m, v, s, k]),
            f(Frozen::new(Gamma { a: 2.0 }, 0.0, 1.5).entropy()),
        ])
    }));
    cases.push(case("gap.st_mvsdist", || {
        let n = [1.5, 2.5, 2.0, 4.5, 3.1, 3.9, 2.2, 5.0];
        let b: Vec<f64> = (0..1100)
            .map(|i| f64::from((i * 37) % 101) / 10.0)
            .collect();
        nested(&[mvs(&n), mvs(&b)])
    }));
    cases.push(case("gap.st_rv_continuous", || {
        let t = Frozen::new(Tri, 0.0, 1.0);
        let xs = [-0.5, 0.2, 0.5, 0.9, 1.5];
        let q = [0.1, 0.5, 0.7, 0.95];
        nested(&[
            list(&xs.map(|x| t.pdf(x))),
            list(&xs.map(|x| t.cdf(x))),
            list(&xs.map(|x| t.sf(x))),
            list(&[0.3, 0.8].map(|x| t.logpdf(x))),
            list(&q.map(|p| t.ppf(p))),
            list(&q.map(|p| t.isf(p))),
            f(t.mean()),
            f(t.var()),
            list(&[0.0, 1.0]),
        ])
    }));
    cases.push(case("gap.st_rv_discrete", || {
        let d = FrozenDiscrete::new(Table, 0.0);
        let k = [0.0, 1.0, 2.0, 3.0, 4.0, 7.0, 8.0];
        let (a, b) = Table.support();
        nested(&[
            list(&k.map(|x| d.pmf(x))),
            list(&k.map(|x| d.cdf(x))),
            list(&k.map(|x| d.sf(x))),
            list(&[0.05, 0.1, 0.3, 0.31, 0.6, 0.61, 0.99].map(|q| d.ppf(q))),
            f(d.mean()),
            f(d.var()),
            list(&[a, b]),
        ])
    }));
}

fn sampling_cases(cases: &mut Vec<Case>) {
    use st::sampling::{
        DiscreteAliasUrn, FastGeneratorInversion, NumericalInversePolynomial, SimpleRatioUniforms,
        TransformedDensityRejection,
    };
    let us = [0.001, 0.01, 0.2, 0.5, 0.77, 0.9, 0.999];
    cases.push(case("gap.sm_numinvpoly", move || {
        let s = NumericalInversePolynomial::new(std_normal_pdf, std_normal_cdf, (-9.0, 9.0), 1e-12)
            .expect("s");
        let err = us
            .iter()
            .map(|&u| (std_normal_cdf(s.ppf(u)) - u).abs())
            .fold(0.0, f64::max);
        nested(&[
            list(&us.map(|u| s.ppf(u))),
            list(&[-2.0, 0.0, 0.5, 3.0].map(|x| s.cdf(x))),
            boolean(err < 1e-9),
        ])
    }));
    cases.push(case("gap.sm_tdr", || {
        let s =
            TransformedDensityRejection::new(std_normal_pdf, std_normal_cdf, (-9.0, 9.0), 1e-10)
                .expect("s");
        let v = s
            .rvs(2000, &mut num_rs::random::default_rng(Some(3)))
            .expect("rvs");
        sample_report(&v)
    }));
    cases.push(case("gap.sm_sru", || {
        let s = SimpleRatioUniforms::new(std_normal_pdf, 0.0, (-9.0, 9.0)).expect("s");
        let v = s
            .rvs(2000, &mut num_rs::random::default_rng(Some(4)))
            .expect("rvs");
        sample_report(&v)
    }));
    cases.push(case("gap.sm_alias", || {
        let pv = [0.1, 0.25, 0.05, 0.4, 0.2];
        let s = DiscreteAliasUrn::new(&pv).expect("s");
        let k = s
            .rvs(5000, &mut num_rs::random::default_rng(Some(5)))
            .expect("rvs");
        let mut counts = [0.0_f64; 5];
        for &i in &k {
            counts[i] += 1.0;
        }
        let worst = counts
            .iter()
            .zip(pv)
            .map(|(c, p)| (c / 5000.0 - p).abs())
            .fold(0.0, f64::max);
        nested(&[
            ints(&[k.len()]),
            k.iter().min().unwrap().to_string(),
            k.iter().max().unwrap().to_string(),
            boolean(worst < 0.03),
        ])
    }));
    cases.push(case("gap.sm_fgi", move || {
        let (loc, scale) = (1.0, 2.0);
        let pdf = move |x: f64| std_normal_pdf((x - loc) / scale) / scale;
        let cdf = move |x: f64| std_normal_cdf((x - loc) / scale);
        let s = FastGeneratorInversion::new(pdf, cdf, (-17.0, 19.0), 1e-12).expect("s");
        let v = s
            .rvs(2000, &mut num_rs::random::default_rng(Some(6)))
            .expect("rvs");
        let err = us
            .iter()
            .map(|&u| (cdf(s.ppf(u)) - u).abs())
            .fold(0.0, f64::max);
        nested(&[
            list(&us.map(|u| s.ppf(u))),
            f(loc),
            f(scale),
            boolean((mean(&v) - 1.0).abs() < 0.3),
            boolean((var(&v).sqrt() - 2.0).abs() < 0.3),
            boolean(err < 1e-8),
        ])
    }));
}

fn optimize_cases(cases: &mut Vec<Case>) {
    cases.push(case("gap.op_broyden_krylov", || {
        let o = NonlinOptions {
            f_tol: 1e-12,
            ..NonlinOptions::default()
        };
        let broyden = |x0: &[f64], opts: &NonlinOptions| {
            list(&so::nonlin_solve(nonlin_f, x0, NonlinMethod::Broyden1, opts).expect("broyden"))
        };
        nested(&[
            broyden(&[0.0, 0.0], &o),
            list(&so::newton_krylov(nonlin_f, &[0.0, 0.0], &o).expect("krylov")),
            broyden(
                &[2.0, -1.0],
                &NonlinOptions {
                    alpha: Some(0.1),
                    ..o
                },
            ),
        ])
    }));
    cases.push(case("gap.op_result_classes", || {
        let o = OptimizeResult {
            x: vec![1.0, 2.0],
            fun: 3.0,
            jac: None,
            hess_inv: None,
            nit: 4,
            nfev: 9,
            njev: 2,
            status: 0,
            success: true,
            message: "ok".to_string(),
            final_simplex: None,
        };
        let rr: RootResults = so::brentq(
            |x| x.powi(3) - 2.0,
            0.0,
            5.0,
            2e-12,
            8.881_784_197_001_252e-16,
            100,
        )
        .expect("brentq");
        let r2 = RootResults {
            root: 1.5,
            iterations: 3,
            function_calls: 7,
            converged: true,
        };
        let m: OptimizeResult = so::minimize(
            |x: &[f64]| (x[0] - 1.0).powi(2) + (x[1] + 2.0).powi(2),
            &[0.0, 0.0],
            MinimizeMethod::Bfgs,
            None,
            None,
            None,
        )
        .expect("minimize");
        nested(&[
            nested(&[
                list(&o.x),
                f(o.fun),
                o.nit.to_string(),
                o.nfev.to_string(),
                o.njev.to_string(),
                o.status.to_string(),
                boolean(o.success),
                o.message.py_repr(),
                o.jac.as_ref().map_or("None".to_string(), |j| list(j)),
                boolean(o.success),
            ]),
            nested(&[
                is(&rr),
                f(rr.root),
                rr.iterations.to_string(),
                rr.function_calls.to_string(),
                boolean(rr.converged),
            ]),
            nested(&[
                f(r2.root),
                r2.iterations.to_string(),
                r2.function_calls.to_string(),
                boolean(r2.converged),
            ]),
            nested(&[
                is(&m),
                boolean(m.success),
                list(
                    &m.x.iter()
                        .map(|v| (v * 1e6).round() / 1e6)
                        .collect::<Vec<_>>(),
                ),
            ]),
        ])
    }));
    cases.push(case("gap.op_hessian_update", || {
        fn strategy_matrix(s: &impl HessianUpdateStrategy) -> String {
            nested(&s.get_matrix().iter().map(|r| list(r)).collect::<Vec<_>>())
        }
        let mut h = Bfgs::new(false, None, None);
        h.initialize(2, ApproxType::Hess);
        h.update(&[0.5, 0.2], &[1.0, 0.1]);
        h.update(&[-0.3, 0.4], &[0.2, 0.9]);
        let mut i = Bfgs::new(false, None, None);
        i.initialize(2, ApproxType::InvHess);
        i.update(&[0.5, 0.2], &[1.0, 0.1]);
        fn implements<T: HessianUpdateStrategy>(_: &T) -> String {
            boolean(true)
        }
        nested(&[
            implements(&h),
            strategy_matrix(&h),
            list(&h.dot(&[1.0, 2.0])),
            strategy_matrix(&i),
            implements(&Sr1::new(1e-8, None)),
        ])
    }));
}

fn integrate_cases(cases: &mut Vec<Case>) {
    cases.push(case("gap.it_ode_classes", || {
        use sci_rs::integrate::{IvpOptions, Method, OdeSolution, OdeSolver};
        let rhs = |_t: f64, y: &[f64]| vec![y[1], -y[0] - 0.1 * y[1]];
        let o = IvpOptions {
            method: Method::Rk45,
            rtol: 1e-6,
            atol: 1e-9,
            ..IvpOptions::default()
        };
        let mut s = OdeSolver::new(rhs, 0.0, &[1.0, 0.0], 5.0, &o).expect("solver");
        let mut ts = vec![s.t()];
        let mut ints_ = Vec::new();
        for _ in 0..6 {
            s.step();
            ints_.push(s.dense_output().expect("dense"));
            ts.push(s.t());
        }
        let d = ints_.last().expect("last").clone();
        let sol = OdeSolution::from_parts(ts.clone(), ints_).expect("sol");
        let mid = 0.5 * (ts[3] + ts[4]);
        let at = [0.1, 0.2, ts[5] + 0.01].map(|t| sol.call(t));
        nested(&[
            is(&s),
            is(&d),
            is(&sol),
            list(&ts),
            list(&[d.t_old(), d.t()]),
            list(&d.call(0.5 * (d.t_old() + d.t()))),
            nested(&[0.0, ts[2], mid, ts[6]].map(|t| list(&sol.call(t)))),
            nested(&[
                list(&at.iter().map(|v| v[0]).collect::<Vec<_>>()),
                list(&at.iter().map(|v| v[1]).collect::<Vec<_>>()),
            ]),
        ])
    }));
}

fn mstats_cases(cases: &mut Vec<Case>) {
    cases.push(case("gap.ms_aliases", || {
        use st::mstats as ms;
        let a = ma(
            &[1.2, 3.4, 2.2, 5.1, 4.4, 3.9, 2.8, 6.0],
            &[0, 0, 1, 0, 0, 0, 0, 0],
        );
        let b = ma(&[2.5, 6.1, 4.9, 5.5, 7.2, 6.6, 3.0], &[0, 0, 0, 1, 0, 0, 0]);
        let t = |alt| {
            let r = ms::ttest_1samp(&a, 3.0, alt).expect("t");
            list(&[r.statistic, r.pvalue])
        };
        let k = ms::kruskal(&[&a, &b]).expect("kruskal");
        nested(&[
            t(Alternative::TwoSided),
            t(Alternative::Less),
            list(&[k.statistic, k.pvalue]),
            ol(&ms::plotting_positions(&a, 0.4, 0.4).expect("pp")),
            ol(&ms::plotting_positions(&a, 0.3, 0.7).expect("pp")),
        ])
    }));
}

fn other_cases(cases: &mut Vec<Case>) {
    cases.push(case("gap.ip_bivariate", || {
        let k = ip::BivariateSpline::from_tck(
            vec![0.0, 0.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            vec![0.0, 1.0, 2.0, 4.0],
            1,
            1,
        )
        .expect("k");
        let c = ip::BivariateSpline::from_tck(
            vec![0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0],
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            (0..20).map(|i| f64::from(i) / 7.0).collect(),
            3,
            3,
        )
        .expect("c");
        let ev = |s: &ip::BivariateSpline, pts: &[(f64, f64)], dx: usize| {
            list(
                &pts.iter()
                    .map(|&(a, b)| s.ev(a, b, dx, 0).expect("ev"))
                    .collect::<Vec<_>>(),
            )
        };
        let (kx, ky) = k.get_knots();
        nested(&[
            ev(&k, &[(0.3, 0.6), (0.0, 1.0), (1.0, 0.2)], 0),
            f(k.integral(0.0, 1.0, 0.0, 1.0).expect("int")),
            nested(&[list(&kx), list(&ky)]),
            list(&k.get_coeffs()),
            ev(&c, &[(0.3, 0.6), (0.7, 0.2)], 0),
            ev(&c, &[(0.3, 0.6), (0.7, 0.2)], 1),
            f(c.integral(0.1, 0.8, 0.2, 0.9).expect("int")),
            is(&k),
        ])
    }));
    cases.push(case("gap.io_netcdf_variable", || {
        use io::netcdf::{NcType, NetcdfFile};
        let mut n = NetcdfFile::new(1).expect("n");
        n.create_dimension("t", None).expect("t");
        n.create_dimension("x", Some(3)).expect("x");
        n.create_dimension("y", Some(2)).expect("y");
        let six: Vec<f64> = (0..6).map(f64::from).collect();
        n.create_variable("a", NcType::Double, &["y", "x"], six.clone())
            .expect("a");
        n.create_variable("r", NcType::Float, &["t", "x"], six)
            .expect("r");
        n.create_variable("b", NcType::Int, &["x"], vec![1.0, 2.0, 3.0])
            .expect("b");
        let m = NetcdfFile::from_bytes(&n.to_bytes()).expect("read");
        let rows: Vec<String> = ["a", "r", "b"]
            .iter()
            .map(|name| {
                let v = m.variables.iter().find(|v| v.name == *name).expect("var");
                nested(&[
                    is(v),
                    v.typ.typecode().to_string().py_repr(),
                    nested(&v.dimensions.iter().map(|d| d.py_repr()).collect::<Vec<_>>()),
                    ints(&v.shape),
                    boolean(v.isrec),
                    list(&v.data),
                ])
            })
            .collect();
        nested(&rows)
    }));
    cases.push(case("gap.io_arff_metadata", || {
        let text = "% comment\n@RELATION foo\n@ATTRIBUTE width  NUMERIC\n@ATTRIBUTE height REAL\n@ATTRIBUTE color  {red,green,blue}\n@ATTRIBUTE n INTEGER\n@ATTRIBUTE when DATE \"yyyy-MM-dd\"\n@DATA\n5.0,3.25,blue,1,2020-01-05\n4.5,?,green,2,2021-12-31\n?,1,red,?,2022-03-04\n";
        let (_, meta) = io::loadarff(text).expect("arff");
        let kind = |t: &io::ArffType| {
            match t {
                io::ArffType::Numeric => "numeric",
                io::ArffType::Date => "date",
                io::ArffType::Nominal(_) => "nominal",
            }
            .py_repr()
        };
        let attr = |name: &str| {
            meta.attributes
                .iter()
                .find(|a| a.0 == name)
                .map(|a| a.1.clone())
                .expect("attribute")
        };
        let values = match attr("color") {
            io::ArffType::Nominal(v) => v,
            _ => Vec::new(),
        };
        nested(&[
            is(&meta),
            meta.name.py_repr(),
            nested(
                &meta
                    .attributes
                    .iter()
                    .map(|a| a.0.py_repr())
                    .collect::<Vec<_>>(),
            ),
            nested(
                &meta
                    .attributes
                    .iter()
                    .map(|a| kind(&a.1))
                    .collect::<Vec<_>>(),
            ),
            nested(&values.iter().map(|v| v.py_repr()).collect::<Vec<_>>()),
            kind(&attr("width")),
            kind(&attr("when")),
        ])
    }));
    cases.push(case("gap.sx_superlu", || {
        let a = sx::CsrMatrix::from_dense(&[
            vec![4.0, 1.0, 0.0, 0.0],
            vec![1.0, 3.0, 1.0, 0.0],
            vec![0.0, 1.0, 2.0, 1.0],
            vec![0.0, 0.0, 1.0, 5.0],
        ]);
        let lu = sx::splu(&a).expect("splu");
        let b = [1.0, 2.0, 3.0, 4.0];
        let x = lu.solve(&b).expect("solve");
        let (m, n) = lu.shape();
        nested(&[
            is(&lu),
            ints(&[m, n]),
            list(&x),
            list(&lu.solve(&[0.0, 0.0, 1.0, 0.0]).expect("solve")),
            list(&a.matvec(&x).expect("matvec")),
        ])
    }));
    cases.push(case("gap.sd_ckdtree", || {
        let data = vec![
            vec![0.1, 0.2],
            vec![0.9, 0.4],
            vec![0.5, 0.5],
            vec![0.3, 0.8],
            vec![0.7, 0.1],
            vec![0.45, 0.95],
            vec![0.05, 0.6],
        ];
        let t = KdTree::new(data.clone()).expect("tree");
        let q = [[0.52, 0.437], [0.013, 0.021], [1.0, 0.973]];
        let queries: Vec<String> = [(1, 2.0), (3, 2.0), (4, 1.0), (2, f64::INFINITY)]
            .iter()
            .map(|&(k, p)| {
                nested(
                    &q.iter()
                        .map(|x| {
                            let r = t.query(x, k, p, f64::INFINITY).expect("query");
                            nested(&[list(&r.distances), ints(&r.indices)])
                        })
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        let balls: Vec<String> = q
            .iter()
            .map(|x| {
                let mut v = t.query_ball_point(x, 0.4, 2.0).expect("ball");
                v.sort_unstable();
                ints(&v)
            })
            .collect();
        let pairs: Vec<String> = t
            .query_pairs(0.52, 2.0)
            .iter()
            .map(|&(i, j)| ints(&[i, j]))
            .collect();
        let u = KdTree::new(q.iter().map(|x| x.to_vec()).collect()).expect("tree");
        nested(&[
            nested(&queries),
            nested(&balls),
            nested(&pairs),
            t.count_neighbors(&u, 0.8, 2.0).to_string(),
            t.n().to_string(),
            data[0].len().to_string(),
        ])
    }));
    cases.push(case("gap.st_qmc_engine", || {
        fn rows(m: &[Vec<f64>]) -> String {
            nested(&m.iter().map(|r| list(r)).collect::<Vec<_>>())
        }
        fn engine<E: QmcEngine>(_: &E) -> String {
            boolean(true)
        }
        let mut so = st::Sobol::new(3, false, None, 0).expect("sobol");
        let a = so.random(5).expect("a");
        so.reset();
        so.fast_forward(2).expect("ff");
        let b = so.random(3).expect("b");
        let mut lh = st::LatinHypercube::new(2, true, 11);
        let c = lh.random(4).expect("c");
        lh.reset();
        let d = lh.random(4).expect("d");
        let strata: Vec<String> = (0..2)
            .map(|j| {
                let mut s: Vec<usize> = c.iter().map(|r| (r[j] * 4.0).floor() as usize).collect();
                s.sort_unstable();
                ints(&s)
            })
            .collect();
        nested(&[
            engine(&so),
            engine(&lh),
            rows(&a),
            rows(&b),
            ints(&[so.num_generated(), lh.num_generated()]),
            boolean(c == d),
            nested(&strata),
        ])
    }));
    cases.push(case("gap.la_linalgerror", || {
        use sci_rs::linalg as sl;
        let m = |v: [f64; 4]| NdArray::from_vec(v.to_vec(), &[2, 2]).expect("m");
        let name = |r: sci_rs::Result<NdArray<f64>>| -> String {
            // `LinAlgError` is the error type of the module
            let e: Option<sl::LinAlgError> = r.err();
            e.map_or("none".to_string(), |e| e.kind().name().to_string())
        };
        let b = NdArray::from_vec(vec![1.0, 2.0], &[2]).expect("b");
        nested(&[
            name(sl::inv(&m([0.0; 4]))).py_repr(),
            name(sl::solve(
                &m([1.0, 2.0, 2.0, 4.0]),
                &b,
                sl::AssumeA::General,
                false,
                false,
            ))
            .py_repr(),
            name(sl::cholesky(&m([1.0, 2.0, 2.0, 1.0]), false)).py_repr(),
            name(sl::inv(&m([1.0, 0.0, 0.0, 1.0]))).py_repr(),
        ])
    }));
}

#[test]
fn matches_scipy() {
    let mut cases = Vec::new();
    stats_cases(&mut cases);
    sampling_cases(&mut cases);
    optimize_cases(&mut cases);
    integrate_cases(&mut cases);
    mstats_cases(&mut cases);
    other_cases(&mut cases);
    check("gap.", &cases);
}
