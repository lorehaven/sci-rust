//! `sci_rs::stats` against `scipy.stats`: the distributions.

use python_array::prelude::PyRepr;
use sci_rs::stats::{
    Alpha, Anglit, Arcsine, Argus, Bernoulli, Beta, BetaBinom, BetaPrime, Binom, Boltzmann,
    Bradford, Burr, Burr12, Cauchy, Chi, Chi2, ContinuousDist, Cosine, DGamma, DLaplace, DWeibull,
    DiscreteDist, Expon, ExponNorm, ExponPow, ExponWeib, FDist, FatigueLife, Fisk, FoldCauchy,
    FoldNorm, Frozen, FrozenDiscrete, Gamma, GenExpon, GenExtreme, GenGamma, GenHalfLogistic,
    GenLogistic, GenNorm, GenPareto, Geom, Gibrat, Gompertz, GumbelL, GumbelR, HalfCauchy,
    HalfGenNorm, HalfLogistic, HalfNorm, HypSecant, Hypergeom, InvGamma, InvGauss, InvWeibull,
    JohnsonSb, JohnsonSu, Kappa3, Laplace, LaplaceAsymmetric, Levy, LevyL, LogGamma, LogLaplace,
    LogUniform, Logistic, Lognorm, Logser, Lomax, Maxwell, Mielke, Moyal, NBinom, Nakagami, NcF,
    NcX2, Norm, Pareto, Planck, Poisson, PoissonBinom, PowerLaw, PowerLogNorm, PowerNorm, RDist,
    Randint, Rayleigh, RecipInvGauss, Rice, Semicircular, Skellam, SkewCauchy, SkewNorm, StudentT,
    Trapezoid, Triang, TruncExpon, TruncNorm, TruncPareto, TruncWeibullMin, TukeyLambda, Uniform,
    VonMises, Wald, WeibullMax, WeibullMin, WrapCauchy, YuleSimon, Zipf, Zipfian,
};

use super::golden::{Case, check_by};
use sci_rs::stats::{
    BetaNegBinom, CrystalBall, DparetoLognorm, GaussHyper, GenHyperbolic, GenInvGauss, IrwinHall,
    JfSkewT, Kappa4, KsOne, KsTwo, KsTwoBign, Landau, NHypergeom, NcHypergeomFisher,
    NcHypergeomWallenius, Nct, NormInvGauss, Pearson3, RelBreitWigner, VonMisesLine,
};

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

fn grid(name: &str) -> &'static [f64] {
    match name {
        "real" => &[-4.0, -2.0, -1.0, -0.3, 0.0, 0.4, 1.2, 3.0],
        "pos" => &[-1.0, 0.05, 0.2, 0.5, 1.0, 1.5, 2.5, 4.0, 7.0],
        "unit" => &[-0.2, 0.02, 0.1, 0.3, 0.5, 0.7, 0.9, 0.98, 1.2],
        "ks" => &[-0.2, 0.05, 0.13, 0.27, 0.43, 0.61, 0.77, 0.93, 1.2],
        "wrap" => &[-1.0, 0.2, 1.0, 2.0, 3.1, 4.0, 5.5, 6.2, 7.0],
        "mid" => &[-1.0, 0.3, 0.5, 1.0, 1.5, 2.5, 4.0, 7.0],
        "neg" => &[1.0, -4.0, -2.0, -1.0, -0.5, -0.1],
        "landau" => &[-4.5, -3.0, -1.5, -0.3, 0.0, 0.7, 2.0, 12.0, 300.0],
        _ => &[0.5, 1.0001, 1.2, 1.7, 2.5, 4.0, 9.0],
    }
}

const QS: [f64; 10] = [0.0, 0.001, 0.05, 0.3, 0.5, 0.8, 0.99, 0.9999, 1.0, 1.5];

fn map(f: impl Fn(f64) -> f64, xs: &[f64]) -> String {
    list(&xs.iter().map(|&x| f(x)).collect::<Vec<_>>())
}

/// The four reports of a continuous distribution: functions, statistics, entropy, moments.
fn continuous<D: ContinuousDist>(d: D, loc: f64, scale: f64, grid_name: &str) -> [String; 4] {
    let f = Frozen::new(d, loc, scale);
    let xs: Vec<f64> = grid(grid_name).iter().map(|z| loc + scale * z).collect();
    let funcs = format!(
        "[{}, {}, {}, {}, {}, {}, {}, {}]",
        map(|x| f.pdf(x), &xs),
        map(|x| f.logpdf(x), &xs),
        map(|x| f.cdf(x), &xs),
        map(|x| f.logcdf(x), &xs),
        map(|x| f.sf(x), &xs),
        map(|x| f.logsf(x), &xs),
        map(|q| f.ppf(q), &QS),
        map(|q| f.isf(q), &QS)
    );
    let (m, v, s, k) = f.stats();
    let (lo, hi) = f.interval(0.9);
    let stats = format!(
        "[{}, {}, {}]",
        list(&[m, v, s, k]),
        f.median().py_repr(),
        list(&[lo, hi])
    );
    let entropy = f.entropy().py_repr();
    let moments = list(&(1..=4).map(|n| f.moment(n)).collect::<Vec<_>>());
    [funcs, stats, entropy, moments]
}

macro_rules! row {
    ($label:literal, $make:expr, $grid:literal) => {
        (
            $label,
            (|loc: f64, scale: f64| continuous($make, loc, scale, $grid))
                as fn(f64, f64) -> [String; 4],
        )
    };
}

fn discrete<D: DiscreteDist>(d: D, loc: f64, ks: &[f64]) -> [String; 3] {
    let f = FrozenDiscrete::new(d, loc);
    let kk: Vec<f64> = ks.iter().map(|k| k + loc).collect();
    let funcs = format!(
        "[{}, {}, {}, {}, {}, {}, {}, {}]",
        map(|k| f.pmf(k), &kk),
        map(|k| f.logpmf(k), &kk),
        map(|k| f.cdf(k), &kk),
        map(|k| f.logcdf(k), &kk),
        map(|k| f.sf(k), &kk),
        map(|k| f.logsf(k), &kk),
        map(|q| f.ppf(q), &QS),
        map(|q| f.isf(q), &QS)
    );
    let (m, v, s, k) = f.stats();
    let (lo, hi) = f.interval(0.9);
    let stats = format!(
        "[{}, {}, {}]",
        list(&[m, v, s, k]),
        f.median().py_repr(),
        list(&[lo, hi])
    );
    [funcs, stats, f.entropy().py_repr()]
}

type Row = (&'static str, fn(f64, f64) -> [String; 4]);

fn all_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    let table: Vec<Row> = vec![
        row!("norm", Norm, "real"),
        row!("expon", Expon, "pos"),
        row!("uniform", Uniform, "unit"),
        row!("lognorm", Lognorm { s: 0.8 }, "pos"),
        row!("gamma", Gamma { a: 2.5 }, "pos"),
        row!("gamma_small", Gamma { a: 0.6 }, "pos"),
        row!("chi2", Chi2 { df: 4.5 }, "pos"),
        row!("beta", Beta { a: 2.0, b: 3.5 }, "unit"),
        row!("beta_u", Beta { a: 0.5, b: 0.7 }, "unit"),
        row!("t", StudentT { df: 5.3 }, "real"),
        row!("t_heavy", StudentT { df: 1.5 }, "real"),
        row!("t_big", StudentT { df: 120.0 }, "real"),
        row!("f", FDist { dfn: 5.0, dfd: 8.5 }, "pos"),
        row!(
            "f2",
            FDist {
                dfn: 3.0,
                dfd: 12.0
            },
            "pos"
        ),
        row!("cauchy", Cauchy, "real"),
        row!("laplace", Laplace, "real"),
        row!("logistic", Logistic, "real"),
        row!("gumbel_r", GumbelR, "real"),
        row!("gumbel_l", GumbelL, "real"),
        row!("weibull_min", WeibullMin { c: 1.7 }, "pos"),
        row!("weibull_max", WeibullMax { c: 1.7 }, "neg"),
        row!("pareto", Pareto { b: 5.2 }, "pareto"),
        row!("rayleigh", Rayleigh, "pos"),
        row!("halfnorm", HalfNorm, "pos"),
        row!("invgamma", InvGamma { a: 3.4 }, "pos"),
        row!("maxwell", Maxwell, "pos"),
        row!("chi", Chi { df: 3.3 }, "pos"),
        row!("lomax", Lomax { c: 5.5 }, "pos"),
        row!("powerlaw", PowerLaw { a: 1.7 }, "unit"),
        row!("triang", Triang { c: 0.3 }, "unit"),
        row!("arcsine", Arcsine, "unit"),
        row!("cosine", Cosine, "real"),
        row!("anglit", Anglit, "unit"),
        row!("semicircular", Semicircular, "unit"),
        row!("gompertz", Gompertz { c: 0.8 }, "pos"),
        row!("fisk", Fisk { c: 3.2 }, "pos"),
        row!("burr", Burr { c: 10.5, d: 4.3 }, "pos"),
        row!("burr12", Burr12 { c: 10.0, d: 4.0 }, "mid"),
        row!("invweibull", InvWeibull { c: 5.5 }, "pos"),
        row!("halfcauchy", HalfCauchy, "pos"),
        row!("halflogistic", HalfLogistic, "pos"),
        row!("hypsecant", HypSecant, "real"),
        row!("levy", Levy, "pos"),
        row!("invgauss", InvGauss { mu: 0.6 }, "pos"),
        row!("wald", Wald, "pos"),
        row!("exponpow", ExponPow { b: 2.7 }, "pos"),
        row!("fatiguelife", FatigueLife { c: 0.9 }, "pos"),
        row!("foldnorm", FoldNorm { c: 1.2 }, "pos"),
        row!("dgamma", DGamma { a: 1.1 }, "real"),
        row!("dweibull", DWeibull { c: 2.07 }, "real"),
        row!("loglaplace", LogLaplace { c: 3.25 }, "pos"),
        row!("truncexpon", TruncExpon { b: 4.7 }, "pos"),
        row!("gennorm", GenNorm { beta: 1.3 }, "real"),
        row!("genpareto", GenPareto { c: 0.3 }, "pos"),
        row!("genpareto_neg", GenPareto { c: -0.3 }, "pos"),
        row!("powernorm", PowerNorm { c: 4.5 }, "real"),
        row!("moyal", Moyal, "real"),
        row!("nakagami", Nakagami { nu: 4.97 }, "pos"),
        row!("mielke", Mielke { k: 10.4, s: 3.6 }, "pos"),
        row!("recipinvgauss", RecipInvGauss { mu: 0.63 }, "mid"),
        row!("genextreme", GenExtreme { c: 0.3 }, "real"),
        row!("genextreme_neg", GenExtreme { c: -0.4 }, "real"),
        row!("gengamma", GenGamma { a: 4.42, c: 3.12 }, "pos"),
        row!("gengamma_neg", GenGamma { a: 4.42, c: -3.12 }, "pos"),
        row!("exponweib", ExponWeib { a: 2.89, c: 1.95 }, "pos"),
        row!("genlogistic", GenLogistic { c: 0.41 }, "real"),
        row!("genhalflogistic", GenHalfLogistic { c: 0.77 }, "pos"),
        row!("halfgennorm", HalfGenNorm { beta: 0.68 }, "pos"),
        row!("loggamma", LogGamma { c: 0.414 }, "real"),
        row!("johnsonsu", JohnsonSu { a: 2.55, b: 2.25 }, "real"),
        row!("johnsonsb", JohnsonSb { a: 4.32, b: 3.18 }, "unit"),
        row!("skewnorm", SkewNorm { a: 4.0 }, "real"),
        row!("truncnorm", TruncNorm { a: -1.2, b: 2.0 }, "real"),
        row!("vonmises", VonMises { kappa: 3.99 }, "real"),
        row!("wrapcauchy", WrapCauchy { c: 0.4 }, "wrap"),
        row!("rdist", RDist { c: 3.8 }, "unit"),
        row!("loguniform", LogUniform { a: 0.2, b: 5.0 }, "pos"),
        row!("powerlognorm", PowerLogNorm { c: 2.14, s: 0.446 }, "pos"),
        row!("exponnorm", ExponNorm { k: 1.5 }, "real"),
        row!("bradford", Bradford { c: 0.299 }, "unit"),
        row!("gibrat", Gibrat, "pos"),
        row!(
            "laplace_asymmetric",
            LaplaceAsymmetric { kappa: 2.0 },
            "real"
        ),
        row!("trapezoid", Trapezoid { c: 0.3, d: 0.8 }, "unit"),
        row!("alpha", Alpha { a: 3.57 }, "pos"),
        row!("betaprime", BetaPrime { a: 5.0, b: 6.5 }, "pos"),
        row!("levy_l", LevyL, "neg"),
        row!("foldcauchy", FoldCauchy { c: 4.7 }, "pos"),
        row!("skewcauchy", SkewCauchy { a: 0.5 }, "real"),
        row!("kappa3", Kappa3 { a: 1.5 }, "pos"),
        row!("truncpareto", TruncPareto { b: 2.1, c: 5.0 }, "pos"),
        row!(
            "truncweibull_min",
            TruncWeibullMin {
                c: 2.5,
                a: 0.4,
                b: 4.0
            },
            "pos"
        ),
        row!(
            "genexpon",
            GenExpon {
                a: 9.1,
                b: 16.2,
                c: 3.3
            },
            "pos"
        ),
        row!("ncx2", NcX2 { df: 21.0, nc: 1.06 }, "pos"),
        row!("rice", Rice { b: 0.77 }, "pos"),
        row!(
            "ncf",
            NcF {
                dfn: 27.0,
                dfd: 27.0,
                nc: 0.416
            },
            "pos"
        ),
        row!("tukeylambda", TukeyLambda { lam: 3.13 }, "real"),
        row!("argus", Argus { chi: 1.0 }, "unit"),
        row!("pearson3", Pearson3 { skew: 0.5 }, "real"),
        row!("norminvgauss", NormInvGauss { a: 2.0, b: 0.5 }, "real"),
        row!("crystalball", CrystalBall { beta: 2.0, m: 3.0 }, "real"),
        row!("nct", Nct { df: 14.0, nc: 0.24 }, "real"),
        row!("kstwobign", KsTwoBign, "pos"),
        row!("landau", Landau, "landau"),
        row!("irwinhall", IrwinHall { n: 5.0 }, "pos"),
        row!("vonmises_line", VonMisesLine { kappa: 3.99 }, "real"),
        row!("ksone", KsOne { n: 10.0 }, "ks"),
        row!("ksone_big", KsOne { n: 50.0 }, "ks"),
        row!("kstwo", KsTwo { n: 10.0 }, "ks"),
        row!("kstwo_b", KsTwo { n: 37.0 }, "ks"),
        row!("kappa4", Kappa4 { h: 0.5, k: -0.3 }, "real"),
        row!("kappa4_b", Kappa4 { h: 0.7, k: 0.5 }, "real"),
        row!("kappa4_c", Kappa4 { h: -0.4, k: 0.6 }, "real"),
        row!("jf_skew_t", JfSkewT { a: 2.5, b: 3.0 }, "real"),
        row!("jf_skew_t_b", JfSkewT { a: 0.8, b: 1.5 }, "real"),
        row!(
            "dpareto_lognorm",
            DparetoLognorm {
                u: 0.3,
                s: 0.7,
                a: 3.5,
                b: 2.0
            },
            "pos"
        ),
        row!(
            "dpareto_lognorm_b",
            DparetoLognorm {
                u: -0.2,
                s: 0.5,
                a: 1.5,
                b: 0.8
            },
            "pos"
        ),
        row!(
            "genhyperbolic",
            GenHyperbolic {
                p: 0.5,
                a: 2.0,
                b: 1.0
            },
            "real"
        ),
        row!(
            "genhyperbolic_b",
            GenHyperbolic {
                p: -1.5,
                a: 1.2,
                b: -0.4
            },
            "real"
        ),
        row!(
            "genhyperbolic_c",
            GenHyperbolic {
                p: 2.0,
                a: 3.0,
                b: 0.0
            },
            "real"
        ),
        row!(
            "gausshyper",
            GaussHyper {
                a: 1.5,
                b: 2.0,
                c: 0.8,
                z: 0.5
            },
            "unit"
        ),
        row!(
            "gausshyper_b",
            GaussHyper {
                a: 2.0,
                b: 1.2,
                c: -0.5,
                z: 2.0
            },
            "unit"
        ),
        row!("geninvgauss", GenInvGauss { p: 0.7, b: 1.3 }, "pos"),
        row!("geninvgauss_neg", GenInvGauss { p: -1.4, b: 2.2 }, "pos"),
        row!("rel_breitwigner", RelBreitWigner { rho: 36.5 }, "pos"),
        row!("rel_breitwigner_small", RelBreitWigner { rho: 0.8 }, "pos"),
        row!("irwinhall_small", IrwinHall { n: 2.0 }, "mid"),
    ];
    for (label, make) in table {
        for (suffix, loc, scale) in [("", 0.0, 1.0), ("_ls", 0.3, 1.7)] {
            let pick = move |i: usize| move || make(loc, scale)[i].clone();
            cases.push(case(format!("st.c_{label}{suffix}"), pick(0)));
            cases.push(case(format!("st.s_{label}{suffix}"), pick(1)));
            cases.push(case(format!("st.e_{label}{suffix}"), pick(2)));
            cases.push(case(format!("st.m_{label}{suffix}"), pick(3)));
        }
    }
    type Maker = fn(f64, &[f64]) -> [String; 3];
    let discrete_table: Vec<(&str, Maker, Vec<f64>)> = vec![
        (
            "binom",
            |l, k| discrete(Binom { n: 12.0, p: 0.35 }, l, k),
            vec![-1.0, 0.0, 1.0, 2.5, 4.0, 7.0, 12.0, 13.0],
        ),
        (
            "binom_sparse",
            |l, k| discrete(Binom { n: 50.0, p: 0.02 }, l, k),
            vec![0.0, 1.0, 2.0, 5.0, 9.0, 50.0],
        ),
        (
            "bernoulli",
            |l, k| discrete(Bernoulli { p: 0.3 }, l, k),
            vec![-1.0, 0.0, 1.0, 2.0],
        ),
        (
            "poisson",
            |l, k| discrete(Poisson { mu: 3.7 }, l, k),
            vec![-1.0, 0.0, 1.0, 3.0, 3.5, 6.0, 12.0, 30.0],
        ),
        (
            "poisson_big",
            |l, k| discrete(Poisson { mu: 40.0 }, l, k),
            vec![10.0, 30.0, 40.0, 41.0, 55.0, 80.0],
        ),
        (
            "geom",
            |l, k| discrete(Geom { p: 0.23 }, l, k),
            vec![0.0, 1.0, 2.0, 5.0, 11.0, 40.0],
        ),
        (
            "nbinom",
            |l, k| discrete(NBinom { n: 4.5, p: 0.4 }, l, k),
            vec![-1.0, 0.0, 1.0, 5.0, 9.0, 25.0],
        ),
        (
            "hypergeom",
            |l, k| {
                discrete(
                    Hypergeom {
                        m: 30.0,
                        n: 12.0,
                        big_n: 9.0,
                    },
                    l,
                    k,
                )
            },
            vec![-1.0, 0.0, 1.0, 3.0, 5.0, 9.0, 10.0],
        ),
        (
            "randint",
            |l, k| {
                discrete(
                    Randint {
                        low: 3.0,
                        high: 11.0,
                    },
                    l,
                    k,
                )
            },
            vec![2.0, 3.0, 4.0, 7.5, 10.0, 11.0],
        ),
        (
            "logser",
            |l, k| discrete(Logser { p: 0.65 }, l, k),
            vec![0.0, 1.0, 2.0, 4.0, 7.0, 20.0],
        ),
        (
            "planck",
            |l, k| discrete(Planck { lambda: 0.45 }, l, k),
            vec![-1.0, 0.0, 1.0, 3.0, 8.0, 25.0],
        ),
        (
            "betabinom",
            |l, k| {
                discrete(
                    BetaBinom {
                        n: 12.0,
                        a: 2.5,
                        b: 1.5,
                    },
                    l,
                    k,
                )
            },
            vec![-1.0, 0.0, 1.0, 4.0, 8.0, 12.0, 13.0],
        ),
        (
            "zipf",
            |l, k| discrete(Zipf { a: 6.5 }, l, k),
            vec![0.0, 1.0, 2.0, 3.0, 6.0, 15.0],
        ),
        (
            "dlaplace",
            |l, k| discrete(DLaplace { a: 0.8 }, l, k),
            vec![-6.0, -3.0, -1.0, 0.0, 1.0, 2.0, 5.0, 9.0],
        ),
        (
            "boltzmann",
            |l, k| {
                discrete(
                    Boltzmann {
                        lambda: 1.4,
                        n: 19.0,
                    },
                    l,
                    k,
                )
            },
            vec![-1.0, 0.0, 1.0, 3.0, 7.0, 18.0, 19.0],
        ),
        (
            "yulesimon",
            |l, k| discrete(YuleSimon { alpha: 11.5 }, l, k),
            vec![0.0, 1.0, 2.0, 3.0, 7.0, 30.0],
        ),
        (
            "zipfian",
            |l, k| discrete(Zipfian { a: 1.25, n: 10.0 }, l, k),
            vec![0.0, 1.0, 2.0, 5.0, 10.0, 11.0],
        ),
        (
            "skellam",
            |l, k| {
                discrete(
                    Skellam {
                        mu1: 15.0,
                        mu2: 8.0,
                    },
                    l,
                    k,
                )
            },
            vec![-12.0, -5.0, -1.0, 0.0, 3.0, 8.0, 20.0],
        ),
        (
            "poisson_binom",
            |l, k| {
                discrete(
                    PoissonBinom {
                        p: vec![0.1, 0.4, 0.7, 0.2, 0.9],
                    },
                    l,
                    k,
                )
            },
            vec![-1.0, 0.0, 1.0, 2.0, 3.0, 5.0, 6.0],
        ),
        (
            "nchypergeom_wallenius",
            |l, k| {
                discrete(
                    NcHypergeomWallenius {
                        big_m: 140.0,
                        n: 80.0,
                        big_n: 60.0,
                        odds: 0.5,
                    },
                    l,
                    k,
                )
            },
            vec![10.0, 20.0, 28.0, 32.0, 36.0, 40.0, 44.0, 60.0],
        ),
        (
            "nchypergeom_wallenius_b",
            |l, k| {
                discrete(
                    NcHypergeomWallenius {
                        big_m: 30.0,
                        n: 10.0,
                        big_n: 15.0,
                        odds: 2.5,
                    },
                    l,
                    k,
                )
            },
            vec![0.0, 2.0, 4.0, 6.0, 7.0, 10.0, 11.0],
        ),
        (
            "nchypergeom_fisher",
            |l, k| {
                discrete(
                    NcHypergeomFisher {
                        big_m: 140.0,
                        n: 80.0,
                        big_n: 60.0,
                        odds: 0.5,
                    },
                    l,
                    k,
                )
            },
            vec![10.0, 20.0, 28.0, 32.0, 36.0, 40.0, 44.0, 60.0],
        ),
        (
            "betanbinom",
            |l, k| {
                discrete(
                    BetaNegBinom {
                        n: 5.0,
                        a: 5.5,
                        b: 3.0,
                    },
                    l,
                    k,
                )
            },
            vec![-1.0, 0.0, 1.0, 3.0, 6.0, 12.0, 30.0],
        ),
        (
            "betanbinom_b",
            |l, k| {
                discrete(
                    BetaNegBinom {
                        n: 4.0,
                        a: 4.5,
                        b: 2.0,
                    },
                    l,
                    k,
                )
            },
            vec![0.0, 1.0, 2.0, 5.0, 10.0, 25.0],
        ),
        (
            "nhypergeom",
            |l, k| {
                discrete(
                    NHypergeom {
                        big_m: 30.0,
                        n: 12.0,
                        r: 4.0,
                    },
                    l,
                    k,
                )
            },
            vec![-1.0, 0.0, 1.0, 3.0, 5.0, 9.0, 12.0, 13.0],
        ),
    ];
    for (label, make, ks) in discrete_table {
        for (suffix, loc) in [("", 0.0), ("_loc", 2.0)] {
            let ks = ks.clone();
            let pick = move |i: usize| {
                let ks = ks.clone();
                move || make(loc, &ks)[i].clone()
            };
            cases.push(case(format!("st.d_{label}{suffix}"), pick(0)));
            cases.push(case(format!("st.ds_{label}{suffix}"), pick(1)));
            cases.push(case(format!("st.de_{label}{suffix}"), pick(2)));
        }
    }
    cases
}

#[test]
fn matches_scipy() {
    check_by(
        |n| n.starts_with("st.") && !n.starts_with("st.f_") && !n.starts_with("st.t_"),
        &all_cases(),
    );
}
