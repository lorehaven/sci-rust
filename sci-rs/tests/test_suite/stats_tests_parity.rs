//! `sci_rs::stats` against `scipy.stats`: descriptive statistics and tests.

use python_array::prelude::PyRepr;
use sci_rs::stats as st;
use sci_rs::stats::{Alternative, PercentileInterpolation, RankMethod, ScoreKind};

use super::golden::{Case, check_by};

const SA: [f64; 12] = [2.1, 3.4, 1.9, 5.6, 4.4, 3.8, 2.7, 6.1, 4.9, 3.3, 2.2, 5.0];
const SB: [f64; 10] = [3.0, 4.2, 5.1, 6.3, 4.8, 5.7, 3.9, 6.8, 5.2, 4.6];
const ST: [f64; 11] = [1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 4.0, 4.0, 5.0, 7.0, 7.0];
const SC: [f64; 12] = [2.5, 3.1, 2.4, 5.2, 4.9, 3.5, 3.3, 5.8, 5.3, 3.0, 2.9, 5.5];
const SL: [f64; 25] = [
    1.2, 0.4, 2.2, 1.7, 3.1, 2.4, 0.9, 1.5, 2.8, 3.6, 1.1, 2.0, 0.3, 1.8, 2.6, 3.3, 1.4, 0.7, 2.9,
    2.1, 1.6, 0.8, 2.3, 1.0, 3.0,
];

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

fn nested(parts: &[String]) -> String {
    format!("[{}]", parts.join(", "))
}

fn chi2_contingency_text() -> String {
    let tables: Vec<(Vec<Vec<f64>>, bool)> = vec![
        (vec![vec![10.0, 20.0], vec![25.0, 15.0]], true),
        (vec![vec![10.0, 20.0], vec![25.0, 15.0]], false),
        (
            vec![
                vec![10.0, 20.0, 30.0],
                vec![6.0, 9.0, 17.0],
                vec![5.0, 8.0, 20.0],
            ],
            true,
        ),
        (vec![vec![3.0, 4.0]], true),
    ];
    let parts: Vec<String> = tables
        .iter()
        .map(|(t, c)| {
            let r = st::chi2_contingency(t, *c).expect("chi2");
            let rows: Vec<String> = r.expected_freq.iter().map(|row| list(row)).collect();
            format!(
                "[{}, {}, {}, {}]",
                f(r.statistic),
                f(r.pvalue),
                r.dof,
                nested(&rows)
            )
        })
        .collect();
    nested(&parts)
}

fn pair(r: st::TestResult) -> String {
    list(&[r.statistic, r.pvalue])
}

fn tt(r: st::TTest) -> String {
    list(&[r.statistic, r.pvalue, r.df])
}

fn try_pair(r: sci_rs::Result<st::TestResult>) -> String {
    r.map_or_else(|e| e.kind().name().to_string(), pair)
}

const ALTS: [Alternative; 3] = [
    Alternative::TwoSided,
    Alternative::Less,
    Alternative::Greater,
];

type MvSet = (Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>);

fn mv_sets() -> Vec<MvSet> {
    vec![
        (
            vec![0.0, 1.0],
            vec![vec![2.0, 0.3], vec![0.3, 1.0]],
            vec![vec![0.0, 0.0], vec![1.0, 2.0], vec![-1.5, 0.5]],
        ),
        (
            vec![1.0, -1.0, 0.5],
            vec![
                vec![2.0, 0.5, 0.1],
                vec![0.5, 1.5, 0.3],
                vec![0.1, 0.3, 1.0],
            ],
            vec![
                vec![1.0, -1.0, 0.5],
                vec![0.0, 0.0, 0.0],
                vec![2.0, -2.0, 1.0],
            ],
        ),
        (vec![2.0], vec![vec![0.7]], vec![vec![1.0], vec![2.5]]),
    ]
}

fn descriptive(cases: &mut Vec<Case>) {
    cases.push(case("st.f_describe", || {
        let d = st::describe(&SA, 1, true).expect("describe");
        format!(
            "[{}, {}, {}, {}, {}, {}]",
            d.nobs,
            list(&[d.minmax.0, d.minmax.1]),
            f(d.mean),
            f(d.variance),
            f(d.skewness),
            f(d.kurtosis)
        )
    }));
    cases.push(case("st.f_describe_unbiased", || {
        let d = st::describe(&SA, 0, false).expect("describe");
        format!(
            "[{}, {}, {}, {}, {}]",
            d.nobs,
            f(d.mean),
            f(d.variance),
            f(d.skewness),
            f(d.kurtosis)
        )
    }));
    cases.push(case("st.f_skew", || {
        list(&[
            st::skew(&SA, true),
            st::skew(&SA, false),
            st::skew(&ST, true),
            st::skew(&SB, false),
        ])
    }));
    cases.push(case("st.f_kurtosis", || {
        list(&[
            st::kurtosis(&SA, true, true),
            st::kurtosis(&SA, false, true),
            st::kurtosis(&SA, true, false),
            st::kurtosis(&ST, false, false),
        ])
    }));
    cases.push(case("st.f_moment", || {
        let mut v: Vec<f64> = (0..=6).map(|m| st::moment(&SA, m, None)).collect();
        v.push(st::moment(&SA, 3, Some(2.0)));
        list(&v)
    }));
    cases.push(case("st.f_mode", || {
        let (m, c) = st::mode(&ST).expect("mode");
        format!("[{}, {c}]", f(m))
    }));
    cases.push(case("st.f_variation", || {
        list(&[st::variation(&SA, 0), st::variation(&SA, 1)])
    }));
    cases.push(case("st.f_sem", || {
        list(&[st::sem(&SA, 1), st::sem(&SA, 0)])
    }));
    cases.push(case("st.f_zscore", || {
        nested(&[list(&st::zscore(&SA, 0)), list(&st::zscore(&SA, 1))])
    }));
    cases.push(case("st.f_means", || {
        list(&[
            st::gmean(&SA),
            st::hmean(&SA),
            st::pmean(&SA, 2.0),
            st::pmean(&SA, -1.5),
            st::pmean(&SA, 0.0),
        ])
    }));
    cases.push(case("st.f_tstats", || {
        let lim = (Some(2.5), Some(5.5));
        list(&[
            st::tmean(&SA, lim, (true, true)).expect("tmean"),
            st::tvar(&SA, lim, (true, true), 1).expect("tvar"),
            st::tstd(&SA, lim, (true, true), 1).expect("tstd"),
            st::tsem(&SA, lim, (true, true), 1).expect("tsem"),
            st::tmin(&SA, Some(2.5), true),
            st::tmax(&SA, Some(5.5), true),
            st::tmean(&SA, (Some(2.1), Some(5.0)), (false, false)).expect("tmean"),
        ])
    }));
    cases.push(case("st.f_trim", || {
        nested(&[
            f(st::trim_mean(&SA, 0.1).expect("trim")),
            f(st::trim_mean(&SA, 0.25).expect("trim")),
            {
                let mut v = st::trimboth(&SA, 0.1).expect("trimboth");
                v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                list(&v)
            },
        ])
    }));
    cases.push(case("st.f_iqr", || {
        list(&[
            st::iqr(&SA, (25.0, 75.0), 1.0),
            st::iqr(&SA, (10.0, 90.0), 1.0),
            st::iqr(&SA, (25.0, 75.0), 1.348_979_500_392_163_4),
            st::iqr(&SL, (25.0, 75.0), 1.0),
        ])
    }));
    cases.push(case("st.f_mad", || {
        list(&[
            st::median_abs_deviation(&SA, 1.0),
            st::median_abs_deviation(&SA, 1.0 / 1.482_602_218_505_602),
            st::median_abs_deviation(&ST, 1.0),
        ])
    }));
    cases.push(case("st.f_scoreatpercentile", || {
        let mut v: Vec<f64> = [0.0, 10.0, 33.3, 50.0, 90.0, 100.0]
            .iter()
            .map(|&p| {
                st::scoreatpercentile(&SA, p, PercentileInterpolation::Fraction)
                    .expect("percentile")
            })
            .collect();
        v.push(
            st::scoreatpercentile(&SA, 33.3, PercentileInterpolation::Lower).expect("percentile"),
        );
        v.push(
            st::scoreatpercentile(&SA, 33.3, PercentileInterpolation::Higher).expect("percentile"),
        );
        list(&v)
    }));
    cases.push(case("st.f_percentileofscore", || {
        let mut v = Vec::new();
        for s in [0.5, 3.0, 4.0, 7.0, 8.0] {
            for k in [
                ScoreKind::Rank,
                ScoreKind::Strict,
                ScoreKind::Weak,
                ScoreKind::Mean,
            ] {
                v.push(st::percentileofscore(&ST, s, k));
            }
        }
        list(&v)
    }));
    cases.push(case("st.f_rankdata", || {
        nested(
            &[
                RankMethod::Average,
                RankMethod::Min,
                RankMethod::Max,
                RankMethod::Dense,
                RankMethod::Ordinal,
            ]
            .map(|m| list(&st::rankdata(&ST, m))),
        )
    }));
    cases.push(case("st.f_tiecorrect", || {
        list(&[
            st::tiecorrect(&st::rankdata(&ST, RankMethod::Average)),
            st::tiecorrect(&st::rankdata(&SA, RankMethod::Average)),
        ])
    }));
    cases.push(case("st.f_entropy", || {
        list(&[
            st::entropy(&[0.2, 0.3, 0.5], None, None).expect("entropy"),
            st::entropy(&[1.0, 2.0, 3.0, 4.0], None, Some(2.0)).expect("entropy"),
            st::entropy(&[0.2, 0.3, 0.5], Some(&[0.4, 0.4, 0.2]), None).expect("entropy"),
            st::entropy(&[0.0, 1.0], None, None).expect("entropy"),
        ])
    }));
    cases.push(case("st.f_circ", || {
        list(&[
            st::circmean(&SA, 7.0, 0.0),
            st::circvar(&SA, 7.0, 0.0),
            st::circstd(&SA, 7.0, 0.0),
            st::circmean(&[0.1, 6.2, 0.2], std::f64::consts::TAU, 0.0),
        ])
    }));
    cases.push(case("st.f_gstd", || {
        list(&[st::gstd(&SA, 1), st::gstd(&SB, 0)])
    }));
    cases.push(case("st.f_kstat", || {
        list(
            &(1..=4)
                .map(|n| st::kstat(&SA, n).expect("kstat"))
                .collect::<Vec<_>>(),
        )
    }));
}

fn tests(cases: &mut Vec<Case>) {
    cases.push(case("st.t_ttest_1samp", || {
        nested(&ALTS.map(|a| tt(st::ttest_1samp(&SA, 3.0, a).expect("t"))))
    }));
    cases.push(case("st.t_ttest_ind", || {
        let mut parts = Vec::new();
        for eq in [true, false] {
            for a in ALTS {
                parts.push(tt(st::ttest_ind(&SA, &SB, eq, a).expect("t")));
            }
        }
        nested(&parts)
    }));
    cases.push(case("st.t_ttest_rel", || {
        nested(&ALTS.map(|a| tt(st::ttest_rel(&SA, &SC, a).expect("t"))))
    }));
    cases.push(case("st.t_ttest_from_stats", || {
        let x = st::ttest_ind_from_stats(3.2, 1.1, 12.0, 4.1, 1.6, 10.0, false);
        let y = st::ttest_ind_from_stats(3.2, 1.1, 12.0, 4.1, 1.6, 10.0, true);
        list(&[x.statistic, x.pvalue, y.statistic, y.pvalue])
    }));
    cases.push(case("st.t_chisquare", || {
        let o = [16.0, 18.0, 16.0, 14.0, 12.0, 12.0];
        let parts = vec![
            pair(st::chisquare(&o, None, 0).expect("chisq")),
            pair(st::chisquare(&o, Some(&[16.0, 16.0, 16.0, 16.0, 16.0, 8.0]), 0).expect("chisq")),
            pair(st::chisquare(&[5.0, 10.0, 25.0], Some(&[10.0, 10.0, 20.0]), 0).expect("chisq")),
            pair(st::chisquare(&o, None, 1).expect("chisq")),
        ];
        nested(&parts)
    }));
    cases.push(case("st.t_power_divergence", || {
        let o = [16.0, 18.0, 16.0, 14.0, 12.0, 12.0];
        let e = [16.0, 16.0, 16.0, 16.0, 16.0, 8.0];
        nested(
            &[0.0, -1.0, 2.0 / 3.0, -0.5, 2.0, 1.0]
                .map(|l| pair(st::power_divergence(&o, Some(&e), 0, l).expect("pd"))),
        )
    }));
    cases.push(case("st.t_chi2_contingency", chi2_contingency_text));
    cases.push(case("st.t_contingency_chi2", chi2_contingency_text));
    cases.push(case("st.t_kstest", || {
        let norm = st::Frozen::new(st::Norm, 2.0, 1.0);
        let cdf = |x: f64| norm.cdf(x);
        let x = [1.2, 2.9, 0.4, 3.3, 2.1, 1.8, 4.2, 2.6, 1.1, 3.8, 2.35, 0.9];
        nested(
            &[st::KsMethod::Auto, st::KsMethod::Exact, st::KsMethod::Asymp]
                .map(|m| pair(st::kstest(&x, cdf, m).expect("kstest"))),
        )
    }));
    cases.push(case("st.t_fisher_exact", || {
        let tables = [
            [[8, 2], [1, 5]],
            [[10, 3], [4, 12]],
            [[0, 5], [4, 1]],
            [[6, 6], [6, 6]],
        ];
        let mut parts = Vec::new();
        for t in tables {
            for a in ALTS {
                parts.push(pair(st::fisher_exact(t, a).expect("fisher")));
            }
        }
        nested(&parts)
    }));
    cases.push(case("st.t_pearsonr", || {
        let mut sb = SB[..10].to_vec();
        sb.extend([0.0, 0.0]);
        nested(&[
            pair(st::pearsonr(&SA, &SC).expect("r")),
            pair(st::pearsonr(&SA, &sb).expect("r")),
            pair(st::pearsonr(&[1.0, 2.0, 3.0, 4.5], &[2.0, 4.1, 6.3, 9.0]).expect("r")),
            pair(st::pearsonr(&[1.0, 2.0], &[3.0, 5.0]).expect("r")),
        ])
    }));
    cases.push(case("st.t_spearmanr", || {
        let mut sb = SB[..10].to_vec();
        sb.extend([1.0, 9.0]);
        let rev: Vec<f64> = ST.iter().rev().copied().collect();
        nested(&[
            pair(st::spearmanr(&SA, &SC).expect("rho")),
            pair(st::spearmanr(&ST, &rev).expect("rho")),
            pair(st::spearmanr(&SA, &sb).expect("rho")),
        ])
    }));
    cases.push(case("st.t_kendalltau", || {
        let rev: Vec<f64> = ST.iter().rev().copied().collect();
        let mut rot = SL[1..].to_vec();
        rot.push(SL[0]);
        nested(&[
            pair(st::kendalltau(&SA, &SC).expect("tau")),
            pair(st::kendalltau(&ST, &rev).expect("tau")),
            pair(st::kendalltau(&SL, &rot).expect("tau")),
            pair(
                st::kendalltau(&[1.0, 2.0, 3.0, 4.0, 5.0], &[1.0, 3.0, 2.0, 5.0, 4.0])
                    .expect("tau"),
            ),
        ])
    }));
    cases.push(case("st.t_linregress", || {
        let l = |r: st::LinregressResult| {
            list(&[
                r.slope,
                r.intercept,
                r.rvalue,
                r.pvalue,
                r.stderr,
                r.intercept_stderr,
            ])
        };
        let mut sb = SB[..10].to_vec();
        sb.extend([1.0, 9.0]);
        nested(&[
            l(st::linregress(&SA, &SC).expect("lr")),
            l(st::linregress(&SA, &sb).expect("lr")),
        ])
    }));
    cases.push(case("st.t_mannwhitneyu", || {
        let a1 = [1.1, 2.3, 3.7, 4.2, 5.9];
        let b1 = [2.8, 6.1, 7.4, 8.0, 9.9, 3.3];
        let b3 = [2.0, 3.0, 5.0, 6.0, 6.0, 9.0];
        let mut parts = Vec::new();
        for (x, y) in [(&a1[..], &b1[..]), (&SA[..], &SB[..]), (&ST[..], &b3[..])] {
            for a in ALTS {
                parts.push(pair(st::mannwhitneyu(x, y, a, true).expect("u")));
            }
        }
        parts.push(pair(
            st::mannwhitneyu(&SA, &SB, Alternative::TwoSided, false).expect("u"),
        ));
        nested(&parts)
    }));
    cases.push(case("st.t_wilcoxon", || {
        let mut parts = Vec::new();
        for (x, y) in [
            (&SA[..], &SC[..]),
            (&SA[..8], &SB[..8]),
            (&SL[..12], &SL[12..24]),
        ] {
            for a in ALTS {
                parts.push(pair(
                    st::wilcoxon(x, Some(y), a, false, st::WilcoxonMethod::Auto).expect("w"),
                ));
            }
        }
        parts.push(pair(
            st::wilcoxon(
                &SA,
                Some(&SC),
                Alternative::TwoSided,
                true,
                st::WilcoxonMethod::Asymptotic,
            )
            .expect("w"),
        ));
        parts.push(pair(
            st::wilcoxon(
                &SA,
                Some(&SC),
                Alternative::TwoSided,
                false,
                st::WilcoxonMethod::Asymptotic,
            )
            .expect("w"),
        ));
        parts.push(pair(
            st::wilcoxon(
                &[1.5, 2.5, 0.5, 3.5, -0.5, 4.0, 0.0, 2.0, 1.0, 3.0, -1.0],
                None,
                Alternative::TwoSided,
                false,
                st::WilcoxonMethod::Auto,
            )
            .expect("w"),
        ));
        nested(&parts)
    }));
    cases.push(case("st.t_kruskal", || {
        nested(&[
            pair(st::kruskal(&[&SA, &SB]).expect("h")),
            pair(st::kruskal(&[&SA, &SB, &ST]).expect("h")),
            pair(st::kruskal(&[&SL[..8], &SL[8..16], &SL[16..]]).expect("h")),
        ])
    }));
    cases.push(case("st.t_f_oneway", || {
        nested(&[
            pair(st::f_oneway(&[&SA, &SB]).expect("f")),
            pair(st::f_oneway(&[&SA, &SB, &ST]).expect("f")),
            pair(st::f_oneway(&[&SL[..8], &SL[8..16], &SL[16..]]).expect("f")),
        ])
    }));
    cases.push(case("st.t_bartlett", || {
        nested(&[
            pair(st::bartlett(&[&SA, &SB]).expect("b")),
            pair(st::bartlett(&[&SA, &SB, &ST]).expect("b")),
        ])
    }));
    cases.push(case("st.t_levene", || {
        nested(&[
            pair(st::levene(&[&SA, &SB], st::LeveneCenter::Median).expect("w")),
            pair(st::levene(&[&SA, &SB], st::LeveneCenter::Mean).expect("w")),
            pair(st::levene(&[&SA, &SB, &ST], st::LeveneCenter::Median).expect("w")),
        ])
    }));
    cases.push(case("st.t_normality", || {
        let mut big = SL.to_vec();
        big.extend(SA);
        nested(&[
            try_pair(st::skewtest(&SL)),
            try_pair(st::kurtosistest(&SL)),
            try_pair(st::normaltest(&SL)),
            try_pair(st::jarque_bera(&SL)),
            try_pair(st::skewtest(&big)),
            try_pair(st::normaltest(&big)),
        ])
    }));
    cases.push(case("st.t_shapiro", || {
        let mut big = SL.to_vec();
        big.extend(SA);
        let ramp: Vec<f64> = (1..30).map(f64::from).collect();
        let sq: Vec<f64> = (1..15).map(|i| 0.1 * f64::from(i * i)).collect();
        nested(
            &[
                &SA[..],
                &SB[..],
                &SL[..],
                &ST[..],
                &SA[..3],
                &SA[..4],
                &SA[..5],
                &SA[..6],
                &big,
                &[1.0, 2.0, 4.0],
                &[1.0, 2.0, 3.0],
                &ramp,
                &sq,
                &SL[..11],
                &SL[..12],
            ]
            .map(|x| try_pair(st::shapiro(x))),
        )
    }));
    cases.push(case("st.t_friedman", || {
        nested(&[
            pair(st::friedmanchisquare(&[&SA[..8], &SB[..8], &SC[..8]]).expect("f")),
            pair(
                st::friedmanchisquare(&[
                    &[1.0, 2.0, 2.0, 3.0, 4.0],
                    &[2.0, 2.0, 1.0, 5.0, 3.0],
                    &[3.0, 1.0, 1.0, 4.0, 4.0],
                    &[1.0, 3.0, 2.0, 2.0, 5.0],
                ])
                .expect("f"),
            ),
        ])
    }));
    cases.push(case("st.t_page_trend", || {
        let d: [&[f64]; 3] = [
            &[1.0, 2.0, 3.0, 4.0],
            &[2.0, 1.0, 4.0, 3.0],
            &[1.0, 3.0, 2.0, 4.0],
        ];
        let e: [&[f64]; 4] = [
            &[1.5, 2.0, 3.0, 4.5, 3.0],
            &[2.0, 1.0, 4.0, 3.0, 5.0],
            &[1.0, 3.0, 2.0, 4.0, 2.5],
            &[4.0, 3.0, 2.0, 1.0, 5.0],
        ];
        let run = |x: &[&[f64]], m, p: Option<&[f64]>| {
            let r = st::page_trend_test(x, p, false, m).expect("page");
            list(&[r.statistic, r.pvalue])
        };
        nested(&[
            run(&d, st::PageMethod::Asymptotic, None),
            run(&d, st::PageMethod::Exact, None),
            run(&e, st::PageMethod::Asymptotic, None),
            run(&e, st::PageMethod::Exact, None),
            run(&d, st::PageMethod::Exact, Some(&[2.0, 1.0, 3.0, 4.0])),
        ])
    }));
    cases.push(case("st.t_wasserstein_nd", || {
        let u = vec![vec![0.0, 0.0], vec![1.0, 1.0], vec![2.0, 0.5]];
        let v = vec![vec![0.5, 0.0], vec![1.0, 2.0], vec![3.0, 1.5]];
        let u2 = vec![
            vec![0.1, 0.2],
            vec![1.3, 0.4],
            vec![2.2, 1.5],
            vec![0.7, 2.1],
        ];
        let w = |a: &[Vec<f64>], b: &[Vec<f64>], uw: Option<&[f64]>, vw: Option<&[f64]>| {
            st::wasserstein_distance_nd(a, b, uw, vw).expect("w")
        };
        list(&[
            w(&u, &v, None, None),
            w(&u2, &v, None, None),
            w(&u2, &v, Some(&[1.0, 2.0, 3.0, 4.0]), Some(&[3.0, 1.0, 2.0])),
            w(&u, &u, None, None),
        ])
    }));
    cases.push(case("st.t_tukey", || {
        let a = [24.5, 23.5, 26.4, 27.1, 29.9];
        let b = [28.4, 34.2, 29.5, 32.2, 30.1];
        let c = [26.1, 28.3, 24.3, 26.2, 27.8];
        let r = st::tukey_hsd(&[&a, &b, &c]).expect("tukey");
        let (lo, hi) = r.confidence_interval(0.9).expect("ci");
        let m = |x: &[Vec<f64>]| nested(&x.iter().map(|r| list(r)).collect::<Vec<_>>());
        let d = |k: f64, v: f64| st::StudentizedRange::new(k, v).expect("d");
        nested(&[
            m(&r.statistic),
            m(&r.pvalue),
            m(&lo),
            m(&hi),
            list(&[
                d(2.0, 5.0).cdf(2.5),
                d(4.0, 10.0).cdf(3.0),
                d(3.0, 3.0).cdf(4.0),
                d(5.0, 30.0).cdf(1.0),
                d(8.0, 2.0).cdf(6.0),
                d(3.5, 12.0).cdf(3.5),
            ]),
            list(&[
                d(2.0, 5.0).pdf(2.5),
                d(4.0, 10.0).pdf(3.0),
                d(3.5, 12.0).pdf(3.5),
            ]),
            list(&[
                d(3.0, 12.0).ppf(0.95).expect("p"),
                d(5.0, 20.0).ppf(0.99).expect("p"),
                d(3.5, 12.0).ppf(0.1).expect("p"),
            ]),
            list(&[d(4.0, 10.0).sf(3.0), d(6.0, 15.0).sf(5.0)]),
        ])
    }));
    cases.push(case("st.t_rv_histogram", || {
        let r = st::Frozen::new(
            st::RvHistogram::new(
                &[1.0, 2.0, 3.0, 2.0],
                &[0.0, 2.0, 3.0, 5.0, 8.0],
                Some(false),
            )
            .expect("r"),
            0.0,
            1.0,
        );
        let u = st::Frozen::new(
            st::RvHistogram::new(&[2.0, 3.0, 0.0, 2.0], &[0.0, 2.5, 5.0, 7.5, 10.0], None)
                .expect("u"),
            0.0,
            1.0,
        );
        let xs = [-1.0, 0.0, 0.5, 2.0, 2.5, 4.0, 6.0, 8.0, 9.0];
        let qs = [0.0, 0.1, 0.5, 0.9, 1.0];
        let (m, v, s, k) = r.stats();
        nested(&[
            list(&xs.map(|x| r.pdf(x))),
            list(&xs.map(|x| r.cdf(x))),
            list(&qs.map(|q| r.ppf(q))),
            list(&[m, v, s, k]),
            list(&[r.entropy()])
                .trim_matches(|c| c == '[' || c == ']')
                .to_string(),
            list(&xs.map(|x| u.pdf(x))),
            list(&xs.map(|x| u.cdf(x))),
            list(&qs.map(|q| u.ppf(q))),
            list(&[u.mean()])
                .trim_matches(|c| c == '[' || c == ']')
                .to_string(),
            list(&[u.var().sqrt()])
                .trim_matches(|c| c == '[' || c == ']')
                .to_string(),
        ])
    }));
    cases.push(case("st.t_randmat", || {
        let rng = || num_rs::random::default_rng(Some(20_240_607));
        let mat = |m: &[Vec<f64>]| nested(&m.iter().map(|r| list(r)).collect::<Vec<_>>());
        let mats = |ms: &[Vec<Vec<f64>>]| nested(&ms.iter().map(|m| mat(m)).collect::<Vec<_>>());
        // SciPy returns a single matrix for size 1 and a stack otherwise
        let o = st::ortho_group_rvs(4, 1, &mut rng()).expect("o");
        let o2 = st::ortho_group_rvs(3, 2, &mut rng()).expect("o2");
        let so = st::special_ortho_group_rvs(3, 2, &mut rng()).expect("so");
        let cflat = |ms: &[Vec<Vec<num_core::Complex<f64>>>]| {
            let v: Vec<String> = ms
                .iter()
                .flatten()
                .flatten()
                .map(|z| list(&[z.re, z.im]))
                .collect();
            nested(&v)
        };
        let u = st::unitary_group_rvs(3, 1, &mut rng()).expect("u");
        let u2 = st::unitary_group_rvs(2, 2, &mut rng()).expect("u2");
        let d = st::uniform_direction_rvs(4, 3, &mut rng()).expect("d");
        let rc =
            st::random_correlation_rvs(&[0.5, 0.8, 1.2, 1.5], &mut rng(), 1e-13, 1e-7).expect("rc");
        nested(&[
            mat(&o[0]),
            mats(&o2),
            mats(&so),
            cflat(&u),
            cflat(&u2),
            mat(&d),
            mat(&rc),
        ])
    }));
    cases.push(case("st.t_qmc_engines", || {
        use st::QmcEngine;
        let mat = |m: &[Vec<f64>]| nested(&m.iter().map(|r| list(r)).collect::<Vec<_>>());
        let mut lh = st::LatinHypercube::new(3, true, 777);
        let a = lh.random(5).expect("a");
        let b = lh.random(2).expect("b");
        lh.reset();
        let c = lh.random(3).expect("c");
        let d = st::LatinHypercube::new(2, false, 5).random(4).expect("d");
        let e = st::Sobol::new(3, false, None, 0)
            .expect("so")
            .random(8)
            .expect("e");
        let mut so2 = st::Sobol::new(5, false, Some(12), 0).expect("so2");
        so2.fast_forward(3).expect("ff");
        let f = so2.random(4).expect("f");
        let mut sc = st::Sobol::new(4, true, None, 99).expect("sc");
        let g = sc.random(4).expect("g");
        let h = sc.random(4).expect("h");
        sc.reset();
        let i = sc.random_base2(2).expect("i");
        let sd = st::Sobol::new(30, true, None, 3)
            .expect("sd")
            .random(2)
            .expect("sd");
        let mut pd = st::PoissonDisk::new(2, 0.15, false, 30, 21);
        let j = pd.random(6).expect("j");
        let k = pd.random(5).expect("k");
        let l = st::PoissonDisk::new(2, 0.2, true, 30, 8)
            .fill_space()
            .expect("l");
        let m = st::PoissonDisk::new(3, 0.3, false, 10, 4)
            .fill_space()
            .expect("m");
        let mn = st::MultinomialQmc::new(
            &[0.2, 0.3, 0.5],
            16,
            st::Sobol::new(1, true, None, 12).expect("e1"),
        )
        .expect("mn")
        .random(3)
        .expect("mn");
        let mv = st::MultivariateNormalQmc::new(
            &[1.0, -1.0],
            Some(&[vec![2.0, 0.5], vec![0.5, 1.0]]),
            true,
            st::Sobol::new(2, true, None, 6).expect("e2"),
        )
        .expect("mv")
        .random(4)
        .expect("mv");
        let mv2 = st::MultivariateNormalQmc::new(
            &[0.0, 1.0, 2.0],
            None,
            false,
            st::Sobol::new(4, true, None, 2).expect("e3"),
        )
        .expect("mv2")
        .random(3)
        .expect("mv2");
        nested(&[
            mat(&a),
            mat(&b),
            mat(&c),
            mat(&d),
            mat(&e),
            mat(&f),
            mat(&g),
            mat(&h),
            mat(&i),
            mat(&sd),
            mat(&j),
            mat(&k),
            mat(&l),
            mat(&m),
            mat(&mn),
            mat(&mv),
            mat(&mv2),
        ])
    }));
    cases.push(case("st.t_resampling", || {
        use st::{BootstrapKind, BootstrapMethod, PermutationMethod};
        let x = [1.2, 3.4, 2.2, 5.1, 4.4, 3.9, 2.8];
        let y = [2.5, 6.1, 4.9, 5.5, 7.2, 6.6];
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let diff = |p: &[&[f64]]| mean(p[0]) - mean(p[1]);
        let g = || num_rs::random::default_rng(Some(31));
        let sorted = |t: &st::ResamplingTest| {
            let mut n = t.null_distribution.clone();
            n.sort_by(f64::total_cmp);
            format!(
                "[{}, {}, {}]",
                t.statistic.py_repr(),
                t.pvalue.py_repr(),
                list(&n)
            )
        };
        let p1 = st::permutation_test(
            &[&x[..4], &y[..4]],
            &diff,
            9999,
            st::Alternative::TwoSided,
            &mut g(),
        )
        .expect("p1");
        let p2 = st::permutation_test(&[&x, &y], &diff, 500, st::Alternative::Greater, &mut g())
            .expect("p2");
        let var3 = |p: &[&[f64]]| {
            let m = [mean(p[0]), mean(p[1]), mean(p[2])];
            let mm = mean(&m);
            m.iter().map(|v| (v - mm).powi(2)).sum::<f64>() / 3.0
        };
        let p3 = st::permutation_test(
            &[&x[..3], &y[..3], &[0.5, 1.5, 2.5]],
            &var3,
            9999,
            st::Alternative::Less,
            &mut g(),
        )
        .expect("p3");
        let m300 = PermutationMethod { n_resamples: 300 };
        let b1 = st::bws_test(
            &[1.0, 2.0, 3.0, 4.0, 6.0, 7.0, 8.0],
            &[5.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0],
            st::Alternative::TwoSided,
            PermutationMethod::default(),
            &mut g(),
        )
        .expect("b1");
        let b2 = st::bws_test(&x, &y, st::Alternative::Less, m300, &mut g()).expect("b2");
        let b3 = st::bws_test(&x, &y, st::Alternative::Greater, m300, &mut g()).expect("b3");
        let mc = {
            let mut rg = g();
            let mut rvs = |r: usize, c: usize| rg.normal(3.0, 1.5, &[r * c]).expect("n").to_vec();
            st::monte_carlo_test(
                &[&x],
                &mut [&mut rvs],
                &|p: &[&[f64]]| mean(p[0]),
                400,
                st::Alternative::TwoSided,
            )
            .expect("mc")
        };
        let mc2 = {
            let rg = std::cell::RefCell::new(g());
            let mut r0 = |r: usize, c: usize| rg.borrow_mut().standard_normal(&[r * c]).to_vec();
            let mut r1 =
                |r: usize, c: usize| rg.borrow_mut().standard_exponential(&[r * c]).to_vec();
            st::monte_carlo_test(
                &[&x, &y],
                &mut [&mut r0, &mut r1],
                &diff,
                300,
                st::Alternative::Greater,
            )
            .expect("mc2")
        };
        let bt = |t: &st::BootstrapResult| {
            format!(
                "[{}, {}, {}, {}]",
                t.low.py_repr(),
                t.high.py_repr(),
                t.standard_error.py_repr(),
                list(&t.bootstrap_distribution[..5])
            )
        };
        let meanstat = |p: &[&[f64]]| mean(p[0]);
        let mk = |method| BootstrapMethod {
            n_resamples: 300,
            method,
        };
        let bs: Vec<String> = [
            BootstrapKind::Bca,
            BootstrapKind::Percentile,
            BootstrapKind::Basic,
        ]
        .into_iter()
        .map(|k| {
            bt(&st::bootstrap(
                &[&x],
                &meanstat,
                mk(k),
                false,
                0.95,
                st::Alternative::TwoSided,
                &mut g(),
            )
            .expect("bs"))
        })
        .collect();
        let bs2 = st::bootstrap(
            &[&x, &y],
            &diff,
            BootstrapMethod {
                n_resamples: 200,
                method: BootstrapKind::Bca,
            },
            false,
            0.95,
            st::Alternative::Less,
            &mut g(),
        )
        .expect("bs2");
        let prod = |p: &[&[f64]]| mean(p[0]) * mean(p[1]);
        let bs3 = st::bootstrap(
            &[&x[..6], &y],
            &prod,
            BootstrapMethod {
                n_resamples: 150,
                method: BootstrapKind::Bca,
            },
            false,
            0.9,
            st::Alternative::TwoSided,
            &mut g(),
        )
        .expect("bs3");
        let ab = |p: &[&[f64]]| {
            p[0].iter().zip(p[1]).map(|(a, b)| a * b).sum::<f64>() / p[0].len() as f64
        };
        let bp = st::bootstrap(
            &[&x[..6], &y],
            &ab,
            BootstrapMethod {
                n_resamples: 120,
                method: BootstrapKind::Percentile,
            },
            true,
            0.95,
            st::Alternative::TwoSided,
            &mut g(),
        )
        .expect("bp");
        let mut parts = vec![
            sorted(&p1),
            sorted(&p2),
            sorted(&p3),
            sorted(&b1),
            sorted(&b2),
            sorted(&b3),
            sorted(&mc),
            sorted(&mc2),
        ];
        parts.extend(bs);
        parts.extend([bt(&bs2), bt(&bs3), bt(&bp)]);
        nested(&parts)
    }));
    cases.push(case("st.t_sobol_indices", || {
        let pi = std::f64::consts::PI;
        let f = |x: &[Vec<f64>]| -> Vec<Vec<f64>> {
            let n = x[0].len();
            vec![
                (0..n)
                    .map(|k| {
                        x[0][k].sin()
                            + 7.0 * x[1][k].sin().powi(2)
                            + 0.1 * x[2][k].powi(4) * x[0][k].sin()
                    })
                    .collect(),
                (0..n).map(|k| x[0][k] * x[1][k] + x[2][k]).collect(),
            ]
        };
        let u = |q: f64| -pi + 2.0 * pi * q;
        let a = st::sobol_indices(&f, 256, &[&u, &u, &u], 17).expect("a");
        let g = |x: &[Vec<f64>]| -> Vec<Vec<f64>> {
            vec![
                (0..x[0].len())
                    .map(|k| x[0][k] * 2.0 + x[1][k] * x[2][k].powi(2))
                    .collect(),
            ]
        };
        let norm = sci_rs::special::ndtri;
        let uni = |q: f64| 2.0 * q;
        let expo = |q: f64| -(-q).ln_1p();
        let b = st::sobol_indices(&g, 128, &[&norm, &uni, &expo], 5).expect("b");
        let mat = |m: &[Vec<f64>]| nested(&m.iter().map(|r| list(r)).collect::<Vec<_>>());
        nested(&[
            mat(&a.first_order),
            mat(&a.total_order),
            list(&b.first_order[0]),
            list(&b.total_order[0]),
        ])
    }));
    cases.push(case("st.t_censored", || {
        let inf = f64::INFINITY;
        let show = |d: &st::CensoredData| {
            let iv: Vec<String> = d.interval.iter().map(|p| list(p)).collect();
            nested(&[
                list(&d.uncensored),
                list(&d.left),
                list(&d.right),
                nested(&iv),
            ])
        };
        let d = st::CensoredData::new(
            &[1.0, 2.0, 3.0],
            &[0.5],
            &[4.0, 5.0],
            &[[1.0, 2.0], [3.0, 3.0], [2.5, 6.0], [-inf, 7.0], [8.0, inf]],
        )
        .expect("d");
        let flags = [true, false, false, true];
        let x = [1.0, 2.0, 3.0, 4.0];
        let a = st::CensoredData::left_censored(&x, &flags).expect("a");
        let b = st::CensoredData::right_censored(&x, &flags).expect("b");
        let c = st::CensoredData::interval_censored(&[1.0, 2.0, 3.0, -inf], &[1.0, 3.0, 3.5, 9.0])
            .expect("c");
        nested(&[
            show(&d),
            d.len().to_string(),
            d.num_censored().to_string(),
            list(&d.uncensor()),
            show(&a),
            show(&b),
            show(&c),
            show(&d.supported(1.0, 5.5)),
            show(&d.sub(1.5)),
            show(&d.div(2.0)),
        ])
    }));
    cases.push(case("st.t_covariance", || {
        let x = vec![
            vec![1.0, 2.0, 3.0],
            vec![0.5, -1.0, 2.5],
            vec![2.0, 0.0, -1.0],
        ];
        let l = vec![
            vec![2.0, 0.0, 0.0],
            vec![0.5, 1.5, 0.0],
            vec![-0.3, 0.4, 1.2],
        ];
        let v = vec![
            vec![0.6, 0.8, 0.0],
            vec![-0.8, 0.6, 0.0],
            vec![0.0, 0.0, 1.0],
        ];
        let covs = [
            st::Covariance::from_diagonal(&[4.0, 0.0, 2.25]).expect("d"),
            st::Covariance::from_cholesky(&l).expect("c"),
            st::Covariance::from_eigendecomposition(&[3.0, 0.0, 1.5], &v).expect("e"),
        ];
        let mat = |m: &[Vec<f64>]| nested(&m.iter().map(|r| list(r)).collect::<Vec<_>>());
        let parts: Vec<String> = covs
            .iter()
            .map(|c| {
                nested(&[
                    mat(&c.covariance()),
                    c.log_pdet().py_repr(),
                    c.rank().to_string(),
                    mat(&c.whiten(&x)),
                    mat(&c.colorize(&x)),
                    format!("[{}, {}]", c.dim(), c.dim()),
                ])
            })
            .collect();
        nested(&parts)
    }));
    cases.push(case("st.t_sampling", || {
        use st::sampling::{DiscreteGuideTable, NumericalInverseHermite, RatioUniforms};
        let pdf = |x: f64| (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt();
        let cdf = |x: f64| sci_rs::special::ndtr(x);
        let h = NumericalInverseHermite::new(pdf, cdf, (-8.0, 8.0), 1e-13).expect("h");
        let g = DiscreteGuideTable::new(&[0.1, 0.25, 0.05, 0.4, 0.2]).expect("g");
        let ru =
            RatioUniforms::new(|x: f64| (-0.5 * x * x).exp(), 1.0, -0.86, 0.86, 0.0).expect("ru");
        let us = [0.01, 0.1, 0.3, 0.5, 0.77, 0.9, 0.99];
        let qs = [0.0, 0.05, 0.1, 0.11, 0.35, 0.4, 0.41, 0.8, 0.81, 0.999, 1.0];
        let hs = list(&us.map(|u| h.ppf(u)));
        let gs = format!(
            "[{}]",
            qs.iter()
                .map(|&u| g.ppf(u).to_string())
                .collect::<Vec<_>>()
                .join(", ")
        );
        let rs = list(
            &ru.rvs(10, &mut num_rs::random::default_rng(Some(11)))
                .expect("rvs"),
        );
        nested(&[hs, gs, rs])
    }));
    cases.push(case("st.t_vmf", || {
        let rng = || num_rs::random::default_rng(Some(77));
        let mat = |m: &[Vec<f64>]| nested(&m.iter().map(|r| list(r)).collect::<Vec<_>>());
        let m5_last = (1.0_f64 - 0.04 - 0.16 - 0.64).sqrt();
        nested(&[
            mat(&st::vonmises_fisher_rvs(&[0.6, 0.8], 3.0, 4, &mut rng()).expect("2")),
            mat(&st::vonmises_fisher_rvs(&[0.0, 0.6, 0.8], 2.5, 4, &mut rng()).expect("3")),
            mat(&st::vonmises_fisher_rvs(&[0.5, 0.5, 0.5, 0.5], 8.0, 4, &mut rng()).expect("4")),
            mat(
                &st::vonmises_fisher_rvs(&[-0.2, 0.4, 0.0, 0.8, m5_last], 0.7, 3, &mut rng())
                    .expect("5"),
            ),
            mat(&st::vonmises_fisher_rvs(&[-1.0, 0.0, 0.0, 0.0], 20.0, 2, &mut rng()).expect("m")),
        ])
    }));
    cases.push(case("st.t_newdist", || {
        use st::distribution::{
            Abs, Binomial, Distribution, Exp, Log, Mixture, Normal, order_statistic, truncate,
        };
        let x = || {
            Box::new(Normal {
                mu: 1.0,
                sigma: 2.0,
            }) as Box<dyn Distribution>
        };
        let ps = [0.1, 0.5, 0.9];
        let rep = |d: &dyn Distribution, pts: &[f64]| {
            let (a, b) = d.support();
            nested(&[
                list(&pts.iter().map(|&v| d.pdf(v)).collect::<Vec<_>>()),
                list(&pts.iter().map(|&v| d.cdf(v)).collect::<Vec<_>>()),
                list(&ps.map(|p| d.icdf(p))),
                d.mean().py_repr(),
                d.variance().py_repr(),
                list(&[a, b]),
                d.entropy().py_repr(),
            ])
        };
        let e = Exp(x());
        let m = Mixture::new(
            vec![
                Box::new(Normal {
                    mu: 0.0,
                    sigma: 1.0,
                }),
                Box::new(Normal {
                    mu: 3.0,
                    sigma: 0.5,
                }),
            ],
            Some(&[0.3, 0.7]),
        )
        .expect("m");
        let parts = vec![
            rep(&*x(), &[-2.0, 0.3, 1.0, 2.5, 4.0]),
            rep(&Abs(x()), &[0.5, 1.0, 3.0]),
            rep(&e, &[0.5, 1.0, 3.0]),
            rep(&Log(Box::new(Exp(x()))), &[0.5, 1.0, 3.0]),
            rep(&truncate(x(), -1.0, 3.0).expect("t"), &[-1.5, 0.0, 2.9]),
            rep(&order_statistic(x(), 2, 5).expect("o"), &[0.3, 1.0, 2.0]),
            rep(&m, &[0.0, 2.0, 3.0]),
            rep(&Binomial { n: 10.0, p: 0.3 }, &[0.0, 3.0, 10.0]),
        ];
        nested(&parts)
    }));
    cases.push(case("st.t_weightedtau", || {
        use st::WeightRank;
        let mut g = num_rs::random::default_rng(Some(5));
        let nz = g.standard_normal(&[9]).to_vec();
        let nz2 = g.standard_normal(&[9]).to_vec();
        let x: Vec<f64> = nz;
        let y: Vec<f64> = x.iter().zip(&nz2).map(|(a, b)| a + b).collect();
        let xt: Vec<f64> = g
            .integers::<i64>(0, 5, &[12], false)
            .expect("i")
            .to_vec()
            .iter()
            .map(|&v| v as f64)
            .collect();
        let yt: Vec<f64> = xt
            .iter()
            .zip(g.integers::<i64>(-2, 3, &[12], false).expect("j").to_vec())
            .map(|(a, b)| a + b as f64)
            .collect();
        let t =
            |x: &[f64], y: &[f64], r: &WeightRank, w: Option<&dyn Fn(f64) -> f64>, add: bool| {
                st::weightedtau(x, y, r, w, add).expect("wt").statistic
            };
        let rev: Vec<usize> = (0..12).rev().collect();
        let w2 = |r: f64| 1.0 / (r + 2.0);
        let w3 = |r: f64| 0.5_f64.powf(r);
        list(&[
            t(&x, &y, &WeightRank::Auto, None, true),
            t(&x, &y, &WeightRank::Position, None, true),
            t(&x, &y, &WeightRank::Auto, None, false),
            t(&xt, &yt, &WeightRank::Auto, None, true),
            t(&xt, &yt, &WeightRank::Auto, None, false),
            t(&xt, &yt, &WeightRank::Position, None, true),
            t(&xt, &yt, &WeightRank::Given(rev), None, true),
            t(&xt, &yt, &WeightRank::Auto, Some(&w2), true),
            t(&xt, &yt, &WeightRank::Auto, Some(&w3), false),
            t(
                &[12.0, 2.0, 1.0, 12.0, 2.0],
                &[1.0, 4.0, 7.0, 1.0, 0.0],
                &WeightRank::Given(vec![2, 0, 4, 1, 3]),
                None,
                true,
            ),
            t(
                &[1.0, 1.0, 1.0],
                &[1.0, 2.0, 3.0],
                &WeightRank::Auto,
                None,
                true,
            ),
            t(&[1.0, 2.0], &[1.0, 2.0], &WeightRank::Auto, None, true),
            st::weightedtau(&x, &y, &WeightRank::Auto, None, true)
                .expect("p")
                .pvalue,
        ])
    }));
    cases.push(case("st.t_update_disc", || {
        let mut g = num_rs::random::default_rng(Some(1));
        let flat = g.random(&[21]).to_vec();
        let s: Vec<Vec<f64>> = flat.chunks(3).map(<[f64]>::to_vec).collect();
        let x = g.random(&[3]).to_vec();
        let d0 = st::qmc::discrepancy(&s, st::qmc::Discrepancy::Cd).expect("d");
        let u =
            |x: &[f64], s: &[Vec<f64>], d: f64| st::qmc::update_discrepancy(x, s, d).expect("u");
        let x2 = g.random(&[3]).to_vec();
        let s2: Vec<Vec<f64>> = g
            .random(&[12])
            .to_vec()
            .chunks(3)
            .map(<[f64]>::to_vec)
            .collect();
        list(&[
            u(&x, &s, 0.0),
            u(&x, &s, 0.123),
            u(&x, &s, d0),
            u(&x2, &s2, 0.5),
        ])
    }));
    cases.push(case("st.t_estimated_cdf", || {
        use st::QuantileMethod as Q;
        let x = [
            0.1, 0.4, 0.5, 0.9, 0.35, 0.7, 0.2, 0.55, 0.8, 0.62, 0.5, 0.4,
        ];
        let y = [-1.0, 0.1, 0.2, 0.4, 0.45, 0.5, 0.6, 0.62, 0.9, 1.5];
        let rows: Vec<String> = [
            Q::InvertedCdf,
            Q::AveragedInvertedCdf,
            Q::ClosestObservation,
            Q::InterpolatedInvertedCdf,
            Q::Hazen,
            Q::Weibull,
            Q::Linear,
            Q::MedianUnbiased,
            Q::NormalUnbiased,
        ]
        .iter()
        .map(|&m| list(&st::estimated_cdf(&x, &y, m).expect("cdf")))
        .collect();
        nested(&rows)
    }));
    cases.push(case("st.t_exact_tables", || {
        use st::Alternative as A;
        let mut rows = Vec::new();
        for t in [
            [[7, 17], [15, 5]],
            [[2, 5], [8, 3]],
            [[3, 0], [1, 6]],
            [[10, 4], [3, 12]],
        ] {
            for a in [A::TwoSided, A::Less, A::Greater] {
                let b = st::barnard_exact(t, a, true).expect("barnard");
                let c = st::boschloo_exact(t, a).expect("boschloo");
                let d = st::barnard_exact(t, a, false).expect("unpooled");
                rows.push(list(&[
                    b.statistic,
                    b.pvalue,
                    c.statistic,
                    c.pvalue,
                    d.statistic,
                    d.pvalue,
                ]));
            }
        }
        nested(&rows)
    }));
    cases.push(case("st.t_fit", || {
        use st::{Frozen, Laplace, Logistic, Norm};
        let d = [
            1.2, 2.7, 3.1, 0.4, 5.6, 4.4, 2.2, 3.8, 1.9, 6.3, 2.5, 3.3, 4.9, 0.9, 3.0,
        ];
        let b = [(-5.0, 10.0), (0.1, 10.0)];
        let one = |r: st::FitResult| nested(&[list(&r.params), r.nllf.py_repr()]);
        let norm = |p: &[f64], x: f64| Frozen::new(Norm, p[0], p[1]).logpdf(x);
        let lap = |p: &[f64], x: f64| Frozen::new(Laplace, p[0], p[1]).logpdf(x);
        let lgs = |p: &[f64], x: f64| Frozen::new(Logistic, p[0], p[1]).logpdf(x);
        let gum = |p: &[f64], x: f64| Frozen::new(st::GumbelR, p[0], p[1]).logpdf(x);
        nested(&[
            one(st::fit(norm, &d, &b, 3).expect("norm")),
            one(st::fit(lap, &d, &b, 3).expect("laplace")),
            one(st::fit(lgs, &d, &b, 3).expect("logistic")),
            one(st::fit(gum, &d, &b, 3).expect("gumbel")),
        ])
    }));
    cases.push(case("st.t_random_table", || {
        use st::{RandomTable, TableMethod};
        let tab = |t: &[Vec<Vec<i64>>]| -> String {
            nested(
                &t.iter()
                    .map(|m| {
                        nested(
                            &m.iter()
                                .map(|r| {
                                    format!(
                                        "[{}]",
                                        r.iter().map(i64::to_string).collect::<Vec<_>>().join(", ")
                                    )
                                })
                                .collect::<Vec<_>>(),
                        )
                    })
                    .collect::<Vec<_>>(),
            )
        };
        let mut rows = Vec::new();
        for (row, col) in [
            (vec![3, 4, 5], vec![2, 6, 4]),
            (vec![1, 5], vec![2, 3, 1]),
            (vec![30, 40, 50], vec![20, 60, 40]),
            (vec![300, 400, 500], vec![200, 600, 400]),
            (vec![4, 0, 3], vec![2, 5]),
        ] {
            let t = RandomTable::new(&row, &col).expect("table");
            for m in [
                None,
                Some(TableMethod::Boyett),
                Some(TableMethod::Patefield),
            ] {
                if m == Some(TableMethod::Patefield) && row.contains(&0) {
                    continue;
                }
                let mut g = num_rs::random::default_rng(Some(11));
                let x = t.rvs(3, m, &mut g);
                rows.push(nested(&[
                    tab(&x),
                    t.logpmf(&x[0]).expect("l").py_repr(),
                    t.pmf(&x[1]).expect("p").py_repr(),
                ]));
            }
            rows.push(nested(
                &t.mean().iter().map(|r| list(r)).collect::<Vec<_>>(),
            ));
        }
        let t = RandomTable::new(&[3, 4, 5], &[2, 6, 4]).expect("table");
        rows.push(
            t.logpmf(&[vec![1, 1, 1], vec![1, 3, 0], vec![0, 2, 3]])
                .expect("l")
                .py_repr(),
        );
        rows.push(
            t.logpmf(&[vec![1, 1, 1], vec![1, 3, 0], vec![0, 2, 4]])
                .expect("l")
                .py_repr(),
        );
        nested(&rows)
    }));
    cases.push(case("st.t_levy_stable", || {
        use st::{ContinuousDist, LevyStable};
        let xg = [-30.0, -8.0, -3.0, -1.2, -0.4, 0.0, 0.3, 1.0, 2.5, 6.0, 25.0];
        let rows: Vec<String> = [
            (1.5, 0.5),
            (0.7, 0.3),
            (1.2, -0.6),
            (1.0, 0.4),
            (1.0, -0.4),
            (1.8, 0.9),
            (0.5, 1.0),
            (0.5, 0.0),
            (1.0, 0.0),
            (2.0, 0.0),
            (0.6, -0.5),
            (1.3, 0.0),
            (0.9, 0.5),
        ]
        .iter()
        .map(|&(alpha, beta)| {
            let d = LevyStable { alpha, beta };
            let (m, v, s, k) = d.stats0();
            nested(&[
                list(&xg.iter().map(|&x| d.pdf0(x)).collect::<Vec<_>>()),
                list(&xg.iter().map(|&x| d.cdf0(x)).collect::<Vec<_>>()),
                list(&xg.iter().map(|&x| d.sf0(x)).collect::<Vec<_>>()),
                list(
                    &[0.05, 0.3, 0.5, 0.8, 0.95]
                        .iter()
                        .map(|&q| d.ppf0(q))
                        .collect::<Vec<_>>(),
                ),
                list(&[m, v, s, k]),
            ])
        })
        .collect();
        nested(&rows)
    }));
    cases.push(case("st.t_dunnett", || {
        let ctrl = [24.1, 22.8, 25.0, 23.4, 26.2, 24.7, 23.9, 25.5];
        let a = [26.3, 27.1, 25.8, 28.0, 26.9, 27.5];
        let b = [24.0, 25.2, 23.7, 24.9, 25.6, 24.4, 23.8];
        let c = [29.0, 30.2, 28.1, 27.7, 29.5];
        let d = [25.0, 24.1, 26.0, 25.3];
        let groups: Vec<Vec<&[f64]>> = vec![
            vec![&a, &b, &c],
            vec![&a, &b],
            vec![&c],
            vec![&a, &b, &c, &d],
        ];
        let inf_text = |v: &[f64]| list(v);
        let mut rows = Vec::new();
        for grp in &groups {
            for alt in [
                st::Alternative::TwoSided,
                st::Alternative::Less,
                st::Alternative::Greater,
            ] {
                let r = st::dunnett(grp, &ctrl, alt).expect("dunnett");
                let (lo, hi) = r.confidence_interval(0.95).expect("ci");
                rows.push(nested(&[
                    inf_text(&r.statistic),
                    inf_text(&r.pvalue),
                    inf_text(&lo),
                    inf_text(&hi),
                ]));
            }
        }
        nested(&rows)
    }));
    let gof_data = || {
        let dn = vec![
            1.2, 2.7, 3.1, 0.4, 5.6, 4.4, 2.2, 3.8, 1.9, 6.3, 2.5, 3.3, 4.9, 0.9, 3.0, 4.1, 2.0,
            3.6, 5.2, 2.8,
        ];
        let de = vec![
            0.3, 1.9, 0.8, 2.6, 0.1, 1.4, 4.2, 0.6, 0.2, 3.1, 0.9, 1.1, 0.5, 2.2, 0.7,
        ];
        let sk = vec![
            0.1, 0.2, 0.2, 0.3, 0.5, 0.8, 1.5, 2.9, 6.0, 9.5, 0.15, 0.25, 0.4, 0.6, 1.1, 3.3, 12.0,
            0.35, 0.7, 2.0,
        ];
        (dn, de, sk)
    };
    cases.push(case("st.t_gof_stat", move || {
        use st::{GofDist, GofStatistic};
        let (dn, de, _) = gof_data();
        let stats = [
            GofStatistic::Ad,
            GofStatistic::Ks,
            GofStatistic::Cvm,
            GofStatistic::Filliben,
        ];
        let mut rows = Vec::new();
        for (dist, d) in [(GofDist::norm(), &dn), (GofDist::expon(), &de)] {
            for s in stats {
                let g = st::goodness_of_fit(&dist, d, s, 9, 1).expect("gof");
                rows.push(format!(
                    "[{}, {}]",
                    g.statistic.py_repr(),
                    list(&g.fit_params)
                ));
            }
        }
        nested(&rows)
    }));
    cases.push(case("st.t_gof_p", move || {
        use st::{GofDist, GofStatistic};
        let (dn, de, sk) = gof_data();
        let stats = [
            GofStatistic::Ad,
            GofStatistic::Ks,
            GofStatistic::Cvm,
            GofStatistic::Filliben,
        ];
        let mut ps = Vec::new();
        for (dist, d) in [
            (GofDist::norm(), &dn),
            (GofDist::expon(), &de),
            (GofDist::norm(), &sk),
        ] {
            for s in stats {
                ps.push(
                    st::goodness_of_fit(&dist, d, s, 1999, 7)
                        .expect("gof")
                        .pvalue,
                );
            }
        }
        list(&ps)
    }));
    cases.push(case("st.t_mgc", || {
        let mx = |n: usize, p: usize, k: usize| -> Vec<Vec<f64>> {
            (0..n)
                .map(|i| {
                    (0..p)
                        .map(|j| {
                            (((i + 1) * (j + 3) * 37 + i * i * 11 + k * 101 + j * j * 7) % 257)
                                as f64
                                / 257.0
                        })
                        .collect()
                })
                .collect()
        };
        let show = |m: &st::MgcResult| {
            nested(&[
                m.statistic.py_repr(),
                m.pvalue.py_repr(),
                format!(
                    "[{}]",
                    m.mgc_map
                        .iter()
                        .map(|r| list(r))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
                format!(
                    "[{}]",
                    m.opt_scale
                        .iter()
                        .map(usize::to_string)
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
                list(&m.null_dist),
            ])
        };
        let mut rows = Vec::new();
        for (n, p, q, k, dep, reps, seed) in [
            (12, 1, 1, 1, false, 25, 11),
            (15, 1, 1, 2, true, 25, 11),
            (20, 2, 1, 3, true, 25, 11),
            (10, 2, 2, 4, false, 25, 11),
            (14, 1, 2, 5, true, 25, 11),
        ] {
            let x = mx(n, p, k);
            let mut y = mx(n, q, k + 7);
            if dep {
                for (i, row) in y.iter_mut().enumerate() {
                    for v in row.iter_mut() {
                        *v = *v * 0.1 + x[i][0] * x[i][0];
                    }
                }
            }
            rows.push(show(
                &st::multiscale_graphcorr(&x, &y, reps, Some(seed)).expect("mgc"),
            ));
        }
        let x = mx(9, 2, 3);
        let y: Vec<Vec<f64>> = mx(7, 2, 9)
            .iter()
            .map(|r| r.iter().map(|v| v + 0.4).collect())
            .collect();
        rows.push(show(
            &st::multiscale_graphcorr(&x, &y, 15, Some(3)).expect("mgc"),
        ));
        let disc = |n: usize, k: usize, levels: f64| -> Vec<Vec<f64>> {
            mx(n, 1, k)
                .iter()
                .map(|r| vec![(r[0] * levels).floor()])
                .collect()
        };
        rows.push(show(
            &st::multiscale_graphcorr(&disc(12, 2, 4.0), &disc(12, 5, 3.0), 15, Some(5))
                .expect("mgc"),
        ));
        let name = |r: sci_rs::Result<st::MgcResult>| {
            r.map_or_else(|e| format!("'{}'", e.kind().name()), |_| "'ok'".to_string())
        };
        rows.push(name(st::multiscale_graphcorr(
            &mx(4, 1, 1),
            &mx(4, 1, 2),
            5,
            None,
        )));
        rows.push(name(st::multiscale_graphcorr(
            &mx(8, 2, 1),
            &mx(7, 3, 2),
            5,
            None,
        )));
        nested(&rows)
    }));
    cases.push(case("st.t_power", || {
        let rg = || num_rs::random::default_rng(Some(42));
        let ttest = |p: &[&[f64]]| {
            st::ttest_ind(p[0], p[1], true, st::Alternative::TwoSided)
                .expect("t")
                .pvalue
        };
        let mut g = rg();
        let cell = std::cell::RefCell::new(&mut g);
        let mut r0 = |r: usize, c: usize| {
            cell.borrow_mut()
                .normal(0.0, 1.0, &[r * c])
                .expect("n")
                .to_vec()
        };
        let mut r1 = |r: usize, c: usize| {
            cell.borrow_mut()
                .normal(0.8, 1.0, &[r * c])
                .expect("n")
                .to_vec()
        };
        let p1 = st::power(&ttest, &mut [&mut r0, &mut r1], &[12, 12], 0.05, 500).expect("p1");
        let mut g2 = rg();
        let mut r2 = |r: usize, c: usize| {
            let t = g2.standard_t(5.0, &[r * c]).expect("t").to_vec();
            t.iter().map(|v| v + 0.3).collect::<Vec<_>>()
        };
        let t1 = |p: &[&[f64]]| {
            st::ttest_1samp(p[0], 0.0, st::Alternative::TwoSided)
                .expect("t1")
                .pvalue
        };
        let p2 = st::power(&t1, &mut [&mut r2], &[20], 0.1, 300).expect("p2");
        let show =
            |r: &st::PowerResult| format!("[{}, {}]", r.power.py_repr(), list(&r.pvalues[..6]));
        nested(&[show(&p1), show(&p2)])
    }));
    cases.push(case("st.t_theilslopes", || {
        let ts = |r: st::TheilSlopes| list(&[r.slope, r.intercept, r.low_slope, r.high_slope]);
        let idx: Vec<f64> = (0..10).map(f64::from).collect();
        nested(&[
            ts(st::theilslopes(&SA, None, 0.95).expect("t")),
            ts(st::theilslopes(&SC, Some(&SA), 0.95).expect("t")),
            ts(st::theilslopes(&SB, Some(&idx), 0.9).expect("t")),
            ts(st::theilslopes(
                &[1.0, 3.0, 2.0, 5.0, 4.0, 4.0],
                Some(&[1.0, 1.0, 2.0, 3.0, 3.0, 4.0]),
                0.95,
            )
            .expect("t")),
        ])
    }));
    cases.push(case("st.t_ranksums", || {
        nested(&[
            pair(st::ranksums(&SA, &SB).expect("r")),
            pair(st::ranksums(&ST, &[2.0, 3.0, 5.0, 6.0, 6.0, 9.0]).expect("r")),
        ])
    }));
    cases.push(case("st.t_mood", || {
        nested(&[
            pair(
                st::mood(
                    &[1.2, 0.4, 2.2, 1.7, 3.1],
                    &[2.4, 0.9, 1.5, 2.8, 3.6, 1.1, 2.0],
                )
                .expect("m"),
            ),
            pair(st::mood(&SA, &SC).expect("m")),
        ])
    }));
    cases.push(case("st.t_fligner", || {
        nested(&[
            pair(st::fligner(&[&SA, &SB], st::LeveneCenter::Median).expect("f")),
            pair(st::fligner(&[&SA, &SB], st::LeveneCenter::Mean).expect("f")),
            pair(st::fligner(&[&SA, &SB, &ST], st::LeveneCenter::Median).expect("f")),
        ])
    }));
    cases.push(case("st.t_pointbiserial", || {
        pair(
            st::pointbiserialr(&[0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0], &SB)
                .expect("p"),
        )
    }));
    cases.push(case("st.t_siegel", || {
        let sl = |r: (f64, f64)| list(&[r.0, r.1]);
        nested(&[
            sl(st::siegelslopes(&SA, None).expect("s")),
            sl(st::siegelslopes(&SC, Some(&SA)).expect("s")),
            sl(st::siegelslopes(
                &[1.0, 3.0, 2.0, 5.0, 4.0, 4.0],
                Some(&[1.0, 1.0, 2.0, 3.0, 3.0, 4.0]),
            )
            .expect("s")),
        ])
    }));
    cases.push(case("st.t_distances", || {
        list(&[
            st::wasserstein_distance(&SA, &SB).expect("w"),
            st::energy_distance(&SA, &SB).expect("e"),
            st::wasserstein_distance(&ST, &SC).expect("w"),
            st::energy_distance(&ST, &SC).expect("e"),
            st::wasserstein_distance(&[1.0, 2.0, 3.5], &[2.0, 4.0, 4.5, 0.0]).expect("w"),
        ])
    }));
    cases.push(case("st.t_qmc", || {
        use sci_rs::stats::qmc;
        let rows = |m: &[Vec<f64>]| nested(&m.iter().map(|r| list(r)).collect::<Vec<_>>());
        let a = qmc::halton(4, 12, 0).expect("halton");
        let b = qmc::halton(2, 9, 0).expect("halton");
        let all = |s: &[Vec<f64>]| {
            list(
                &[
                    qmc::Discrepancy::Cd,
                    qmc::Discrepancy::Wd,
                    qmc::Discrepancy::Md,
                    qmc::Discrepancy::L2Star,
                ]
                .map(|m| qmc::discrepancy(s, m).expect("disc")),
            )
        };
        nested(&[
            rows(&a),
            rows(&qmc::halton(3, 4, 7).expect("halton")),
            all(&a),
            all(&b),
            rows(
                &qmc::scale(
                    &[vec![0.1, 0.9], vec![0.5, 0.25]],
                    &[1.0, -2.0],
                    &[3.0, 6.0],
                    false,
                )
                .expect("scale"),
            ),
            rows(
                &qmc::scale(
                    &[vec![1.5, 3.0], vec![2.0, 1.0]],
                    &[1.0, -2.0],
                    &[3.0, 6.0],
                    true,
                )
                .expect("scale"),
            ),
        ])
    }));
    cases.push(case("st.t_boxcox", || {
        let x = [1.2, 0.4, 2.2, 1.7, 3.1, 2.4, 0.9, 1.5, 2.8, 3.6, 1.1, 2.0];
        let (y, l) = st::boxcox(&x).expect("boxcox");
        nested(&[
            list(&y),
            l.py_repr(),
            st::boxcox_llf(0.3, &x).expect("llf").py_repr(),
            list(&st::boxcox_transform(&x, 0.5).expect("bc")),
            list(&st::boxcox_transform(&x, 0.0).expect("bc")),
        ])
    }));
    cases.push(case("st.t_yeojohnson", || {
        let x = [
            -1.2, 0.4, 2.2, -1.7, 3.1, 2.4, -0.9, 1.5, 2.8, 3.6, -1.1, 2.0,
        ];
        let (y, l) = st::yeojohnson(&x).expect("yj");
        nested(&[
            list(&y),
            l.py_repr(),
            st::yeojohnson_llf(0.4, &x).py_repr(),
            list(&st::yeojohnson_transform(&x, 0.4)),
            list(&st::yeojohnson_transform(&x, 0.0)),
            list(&st::yeojohnson_transform(&x, 2.0)),
        ])
    }));
    cases.push(case("st.t_sigmaclip", || {
        let x = [
            1.2, 0.4, 2.2, 1.7, 3.1, 2.4, 0.9, 1.5, 2.8, 3.6, 1.1, 2.0, 40.0, -30.0,
        ];
        let (c, lo, hi) = st::sigmaclip(&x, 2.0, 2.0).expect("clip");
        let (c2, lo2, hi2) = st::sigmaclip(&x, 4.0, 4.0).expect("clip");
        nested(&[
            list(&c),
            lo.py_repr(),
            hi.py_repr(),
            list(&c2),
            lo2.py_repr(),
            hi2.py_repr(),
        ])
    }));
    cases.push(case("st.t_zmap", || {
        nested(&[
            list(&st::zmap(&SA, &SB, 0)),
            list(&st::zmap(&SB[..4], &SA, 1)),
        ])
    }));
    cases.push(case("st.t_binfreq", || {
        let x = [1.2, 0.4, 2.2, 1.7, 3.1, 2.4, 0.9, 1.5, 2.8, 3.6, 1.1, 2.0];
        let one = |f: st::BinnedFreq| {
            format!(
                "[{}, {}, {}, {}]",
                list(&f.values),
                f.lowerlimit.py_repr(),
                f.binsize.py_repr(),
                f.extrapoints
            )
        };
        nested(&[
            one(st::cumfreq(&x, 5).expect("c")),
            one(st::cumfreq(&x, 3).expect("c")),
            one(st::relfreq(&x, 5).expect("r")),
            one(st::relfreq(&x, 7).expect("r")),
        ])
    }));
    cases.push(case("st.t_binstat", || {
        let x = [1.2, 0.4, 2.2, 1.7, 3.1, 2.4, 0.9, 1.5, 2.8, 3.6, 1.1, 2.0];
        let sq: Vec<f64> = x.iter().map(|v| v * v).collect();
        let mut parts: Vec<String> = [
            st::BinStat::Mean,
            st::BinStat::Sum,
            st::BinStat::Count,
            st::BinStat::Median,
            st::BinStat::Std,
            st::BinStat::Min,
            st::BinStat::Max,
        ]
        .iter()
        .map(|&s| {
            let (stat, edges, num) = st::binned_statistic(&x, &sq, s, 4).expect("bs");
            let nums: Vec<String> = num.iter().map(ToString::to_string).collect();
            format!("[{}, {}, [{}]]", list(&stat), list(&edges), nums.join(", "))
        })
        .collect();
        parts.push(list(
            &st::binned_statistic(&x, &x, st::BinStat::Mean, 12)
                .expect("bs")
                .0,
        ));
        nested(&parts)
    }));
    cases.push(case("st.t_binomtest", || {
        let cfg = [
            (7, 20, 0.5),
            (3, 20, 0.5),
            (10, 20, 0.5),
            (0, 10, 0.3),
            (10, 10, 0.9),
            (55, 100, 0.4),
        ];
        let parts: Vec<String> = cfg
            .iter()
            .map(|&(k, n, p)| {
                list(&ALTS.map(|a| st::binomtest(k, n, p, a).expect("binomtest").pvalue))
            })
            .collect();
        nested(&parts)
    }));
    cases.push(case("st.t_ks", || {
        let norm = st::Frozen::new(st::Norm, 2.0, 1.0);
        let cdf = |x: f64| norm.cdf(x);
        let sl7 = &SL[..7];
        let sb_rev: Vec<f64> = SB.iter().rev().copied().collect();
        nested(&[
            pair(st::ks_1samp(&SL, cdf, st::KsMethod::Asymp).expect("ks")),
            pair(st::ks_1samp(&SL, cdf, st::KsMethod::Auto).expect("ks")),
            pair(st::ks_1samp(&SA, cdf, st::KsMethod::Exact).expect("ks")),
            pair(st::ks_2samp(&SA, &SB, st::KsMethod::Asymp).expect("ks")),
            pair(st::ks_2samp(&SA, &SL, st::KsMethod::Asymp).expect("ks")),
            pair(st::ks_2samp(&SA, &SB, st::KsMethod::Auto).expect("ks")),
            pair(st::ks_2samp(&SA, &SL, st::KsMethod::Auto).expect("ks")),
            pair(st::ks_2samp(sl7, &SA, st::KsMethod::Auto).expect("ks")),
            pair(st::ks_2samp(&SB, &sb_rev, st::KsMethod::Auto).expect("ks")),
        ])
    }));
    cases.push(case("st.t_kolmogorov", || {
        let ys = [0.0, 0.1, 0.3, 0.5, 0.8, 1.0, 1.3, 2.0, 3.0, 5.0];
        let ps = [0.99, 0.5, 0.1, 0.05, 0.001];
        nested(&[
            list(&ys.map(sci_rs::special::kolmogorov)),
            list(&ps.map(sci_rs::special::kolmogi)),
        ])
    }));
}

fn more_tests(cases: &mut Vec<Case>) {
    use st::{CombineMethod, EntropyMethod};
    let extra: [f64; 6] = [2.0, 3.0, 5.0, 6.0, 6.0, 9.0];
    cases.push(case("st.t_alexandergovern", || {
        nested(&[
            pair(st::alexandergovern(&[&SA, &SB]).unwrap()),
            pair(st::alexandergovern(&[&SA, &SB, &ST]).unwrap()),
            pair(st::alexandergovern(&[&SL[..8], &SL[8..16], &SL[16..]]).unwrap()),
        ])
    }));
    cases.push(case("st.t_brunnermunzel", move || {
        let mut out = Vec::new();
        for (x, y) in [
            (&SA[..], &SB[..]),
            (&SA[..], &SC[..]),
            (&ST[..], &extra[..]),
        ] {
            for a in ALTS {
                for normal in [false, true] {
                    out.push(pair(st::brunnermunzel(x, y, a, normal).unwrap()));
                }
            }
        }
        nested(&out)
    }));
    cases.push(case("st.t_combine", || {
        let p = [0.01, 0.2, 0.3, 0.045, 0.6];
        let mut out: Vec<String> = [
            CombineMethod::Fisher,
            CombineMethod::Pearson,
            CombineMethod::MudholkarGeorge,
            CombineMethod::Tippett,
            CombineMethod::Stouffer,
        ]
        .iter()
        .map(|&m| pair(st::combine_pvalues(&p, m, None).unwrap()))
        .collect();
        out.push(pair(
            st::combine_pvalues(
                &p,
                CombineMethod::Stouffer,
                Some(&[1.0, 2.0, 3.0, 2.0, 1.0]),
            )
            .unwrap(),
        ));
        nested(&out)
    }));
    cases.push(case("st.t_fdr", || {
        let p = [0.01, 0.2, 0.3, 0.045, 0.6, 0.001, 0.04, 0.9];
        nested(&[
            list(&st::false_discovery_control(&p, false).unwrap()),
            list(&st::false_discovery_control(&p, true).unwrap()),
        ])
    }));
    cases.push(case("st.t_obrien", || {
        let t = st::obrientransform(&[&SA, &SB]);
        nested(&[
            nested(&[list(&t[0]), list(&t[1])]),
            list(&st::obrientransform(&[&ST])[0]),
        ])
    }));
    cases.push(case("st.t_gzscore", || {
        nested(&[list(&st::gzscore(&SA, 0)), list(&st::gzscore(&SB, 1))])
    }));
    cases.push(case("st.t_expectile", || {
        let mut out: Vec<String> = [0.0, 0.1, 0.5, 0.75, 1.0]
            .iter()
            .map(|&a| f(st::expectile(&SA, a, None).unwrap()))
            .collect();
        let w: Vec<f64> = (0..12).map(|i| 1.0 + f64::from(i % 3)).collect();
        out.push(f(st::expectile(&SA, 0.3, Some(&w)).unwrap()));
        format!("[{}]", out.join(", "))
    }));
    cases.push(case("st.t_directional", || {
        let d = vec![
            vec![1.0, 0.2, 0.1],
            vec![0.8, 0.5, -0.3],
            vec![0.3, 1.2, 0.5],
            vec![-0.2, 0.9, 1.0],
        ];
        let (m, r) = st::directional_stats(&d).unwrap();
        nested(&[list(&m), f(r)])
    }));
    cases.push(case("st.t_diffentropy", || {
        let both: Vec<f64> = SA.iter().chain(&SB).copied().collect();
        let mut out = Vec::new();
        for x in [&SL[..], &both[..]] {
            for m in [EntropyMethod::Vasicek, EntropyMethod::VanEs] {
                for (w, b) in [(None, None), (Some(2), None), (None, Some(2.0))] {
                    out.push(f(st::differential_entropy(x, w, b, m).unwrap()));
                }
            }
        }
        format!("[{}]", out.join(", "))
    }));
}

fn ma(data: &[f64], mask: &[u8]) -> num_rs::ma::MaskedArray<f64> {
    use num_rs::ndarray::NdArray;
    let n = data.len();
    num_rs::ma::MaskedArray::new(
        NdArray::from_vec(data.to_vec(), &[n]).unwrap(),
        Some(NdArray::from_vec(mask.iter().map(|m| *m != 0).collect(), &[n]).unwrap()),
    )
    .unwrap()
}

fn ol(v: &num_rs::ma::MaskedArray<f64>) -> String {
    format!(
        "[{}]",
        v.tolist()
            .iter()
            .map(|x| x.map_or("None".to_string(), |v| v.py_repr()))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn ttl(r: st::TTest) -> String {
    list(&[r.statistic, r.pvalue])
}

fn mstats_cases(cases: &mut Vec<Case>) {
    use st::mstats as ms;
    const M12: [u8; 12] = [0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0];
    cases.push(case("st.t_ms_stats", || {
        let a = ma(&SA, &M12);
        let tl = |lo: Option<f64>, hi: Option<f64>| (lo, hi);
        nested(&[
            f(ms::gmean(&a)),
            f(ms::hmean(&a)),
            list(&[ms::skew(&a, true), ms::skew(&a, false)]),
            list(&[
                ms::kurtosis(&a, true, true),
                ms::kurtosis(&a, true, false),
                ms::kurtosis(&a, false, true),
                ms::kurtosis(&a, false, false),
            ]),
            list(&[ms::moment(&a, 2), ms::moment(&a, 3), ms::moment(&a, 4)]),
            f(ms::variation(&a, 0)),
            f(ms::sem(&a, 1)),
            f(ms::sem(&a, 0)),
            f(ms::tmean(&a, tl(Some(2.5), Some(5.5)), (true, true)).unwrap()),
            f(ms::tmean(&a, tl(Some(2.5), Some(5.5)), (false, true)).unwrap()),
            f(ms::tmean(&a, tl(None, Some(5.0)), (true, true)).unwrap()),
            f(ms::tvar(&a, tl(Some(2.5), Some(5.5)), (true, true), 1).unwrap()),
            f(ms::tvar(&a, tl(Some(2.5), Some(5.5)), (true, true), 0).unwrap()),
            f(ms::tsem(&a, tl(Some(2.5), Some(5.5)), (true, true), 1).unwrap()),
            f(ms::tmin(&a, Some(2.5), true)),
            f(ms::tmin(&a, Some(2.7), false)),
            f(ms::tmax(&a, Some(5.0), true)),
            f(ms::tmax(&a, Some(4.9), false)),
        ])
    }));
    cases.push(case("st.t_ms_tests", || {
        let a = ma(&SA, &M12);
        let b = ma(&SC, &[0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0]);
        let mut lmask = [0u8; 25];
        lmask[0] = 1;
        lmask[15] = 1;
        let l = ma(&SL, &lmask);
        let g = ma(&SB, &[0, 0, 0, 1, 0, 0, 0, 0, 0, 0]);
        let bin = ma(
            &[0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0],
            &[0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
        );
        let r = ms::linregress(&a, &b).unwrap();
        nested(&[
            pair(ms::pearsonr(&a, &b).unwrap()),
            list(&[r.slope, r.intercept, r.rvalue, r.pvalue, r.stderr]),
            pair(ms::pointbiserialr(&bin, &a).unwrap()),
            ttl(ms::ttest_1samp(&a, 3.0, Alternative::TwoSided).unwrap()),
            nested(
                &[true, false]
                    .map(|e| ttl(ms::ttest_ind(&a, &g, e, Alternative::TwoSided).unwrap())),
            ),
            ttl(ms::ttest_rel(&a, &b, Alternative::TwoSided).unwrap()),
            pair(ms::skewtest(&l).unwrap()),
            pair(ms::kurtosistest(&l).unwrap()),
            pair(ms::normaltest(&l).unwrap()),
            pair(ms::kruskal(&[&a, &g]).unwrap()),
            pair(ms::f_oneway(&[&a, &g, &b]).unwrap()),
        ])
    }));
    cases.push(case("st.t_ms_delegates", || {
        use st::KsMethod;
        let a = ma(&SA, &M12);
        let b = ma(&SC, &[0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0]);
        let g = ma(&SB, &[0, 0, 0, 1, 0, 0, 0, 0, 0, 0]);
        let e = ma(&[10.0, 12.0, 8.0, 15.0, 9.0], &[0; 5]);
        let e2 = ma(&[10.8; 5], &[0; 5]);
        let x = ma(&[1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 0.0], &[0, 0, 0, 0, 0, 0, 1]);
        let n1 = st::Frozen::new(st::Norm, 4.0, 1.5);
        let n2 = st::Frozen::new(st::Norm, 3.5, 1.2);
        let am = ms::argstoarray(&[&a, &g]).unwrap();
        let am_rows: Vec<String> = (0..2)
            .map(|r| {
                let row: Vec<Option<f64>> = am.tolist().chunks(12).nth(r).unwrap().to_vec();
                format!(
                    "[{}]",
                    row.iter()
                        .map(|x| x.map_or("None".to_string(), |v| v.py_repr()))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            })
            .collect();
        let tl = ms::theilslopes(&b, &a, 0.95).unwrap();
        let sg = ms::siegelslopes(&b, &a).unwrap();
        nested(&[
            pair(ms::brunnermunzel(&a, &g, Alternative::TwoSided, false).unwrap()),
            pair(ms::brunnermunzel(&a, &g, Alternative::Less, true).unwrap()),
            pair(ms::chisquare(&e, None, 0).unwrap()),
            pair(ms::chisquare(&e, Some(&e2), 0).unwrap()),
            pair(ms::chisquare(&e, Some(&e2), 1).unwrap()),
            pair(ms::kendalltau(&a, &b).unwrap()),
            pair(ms::spearmanr(&a, &b).unwrap()),
            pair(ms::mannwhitneyu(&a, &g, true).unwrap()),
            pair(ms::mannwhitneyu(&a, &g, false).unwrap()),
            pair(ms::ks_1samp(&a, |v| n1.cdf(v), KsMethod::Auto).unwrap()),
            pair(ms::kstest(&a, |v| n2.cdf(v), KsMethod::Auto).unwrap()),
            pair(ms::ks_2samp(&a, &g, KsMethod::Auto).unwrap()),
            pair(ms::ks_twosamp(&a, &b, KsMethod::Auto).unwrap()),
            list(&[ms::mode(&x).unwrap().0, ms::mode(&x).unwrap().1 as f64]),
            list(&ms::rankdata(&a, false)),
            list(&ms::rankdata(&a, true)),
            nested(&am_rows),
            list(&[tl.slope, tl.intercept, tl.low_slope, tl.high_slope]),
            list(&[sg.0, sg.1]),
        ])
    }));
    cases.push(case("st.t_probplot", || {
        let sl: Vec<f64> = SL.to_vec();
        let tl = |q: f64, lam: f64| st::ContinuousDist::ppf0(&st::TukeyLambda { lam }, q);
        let pp = st::probplot_norm(&SA, true).unwrap();
        let pn = st::probplot_norm(&sl, false).unwrap();
        let ex = st::probplot(&SB, |q| st::ContinuousDist::ppf0(&st::Expon, q), true).unwrap();
        let f3 = |f: (f64, f64, f64)| list(&[f.0, f.1, f.2]);
        let pair2 = |(a, b): (Vec<f64>, Vec<f64>)| nested(&[list(&a), list(&b)]);
        let shifted: Vec<f64> = sl.iter().map(|v| v - 1.5).collect();
        nested(&[
            nested(&[list(&pp.osm), list(&pp.osr), f3(pp.fit.unwrap())]),
            nested(&[list(&pn.osm), list(&pn.osr)]),
            nested(&[list(&ex.osm[..3]), f3(ex.fit.unwrap())]),
            pair2(st::ppcc_plot(&SA, -1.0, 2.0, tl, 9).unwrap()),
            pair2(st::boxcox_normplot(&SA, -1.5, 2.0, 8).unwrap()),
            pair2(st::yeojohnson_normplot(&shifted, -1.0, 3.0, 7).unwrap()),
        ])
    }));
    cases.push(case("st.t_normmax", || {
        let sl: Vec<f64> = SL.to_vec();
        let tl = |q: f64, lam: f64| st::ContinuousDist::ppf0(&st::TukeyLambda { lam }, q);
        let shifted: Vec<f64> = sl.iter().map(|v| v - 1.5).collect();
        use st::NormMaxMethod::{Mle, Pearsonr};
        list(&[
            st::ppcc_max(&SA, (0.0, 1.0), tl).unwrap(),
            st::ppcc_max(&sl, (-0.5, 0.5), tl).unwrap(),
            st::boxcox_normmax(&SA, (-2.0, 2.0), Pearsonr).unwrap(),
            st::boxcox_normmax(&SA, (-2.0, 2.0), Mle).unwrap(),
            st::boxcox_normmax(&sl, (-2.0, 2.0), Pearsonr).unwrap(),
            st::boxcox_normmax(&sl, (-2.0, 2.0), Mle).unwrap(),
            st::yeojohnson_normmax(&SA).unwrap(),
            st::yeojohnson_normmax(&shifted).unwrap(),
            st::yeojohnson_normmax(&[-3.0, -1.0, -2.2, -0.5, -4.1]).unwrap(),
        ])
    }));
    cases.push(case("st.t_summaries", || {
        use st::BinStat::{Count, Max, Mean, Median, Min, Std, Sum};
        let x = [0.1, 0.4, 0.5, 0.9, 0.35, 0.7, 0.2, 0.55, 0.8, 0.62];
        let y = [1.0, 2.0, 2.5, 0.5, 1.5, 2.2, 1.2, 0.9, 2.9, 1.7];
        let z = [0.3, 0.8, 0.1, 0.5, 0.9, 0.2, 0.4, 0.6, 0.7, 0.45];
        let v = [3.0, 1.0, 4.0, 1.5, 9.0, 2.6, 5.0, 0.5, 7.0, 6.0];
        let ints = |a: &[usize]| list(&a.iter().map(|&i| i as f64).collect::<Vec<_>>());
        let mut out = Vec::new();
        for s in [Mean, Sum, Count, Median, Std, Min, Max] {
            let b = st::binned_statistic_2d(&x, &y, &v, s, (3, 2)).unwrap();
            out.push(nested(&[
                list(&b.statistic),
                list(&b.bin_edges[0]),
                list(&b.bin_edges[1]),
                ints(&b.binnumber),
            ]));
        }
        let d =
            st::binned_statistic_dd(&[x.to_vec(), y.to_vec(), z.to_vec()], &v, Mean, &[2, 2, 3])
                .unwrap();
        out.push(nested(&[
            list(&d.statistic),
            nested(&d.bin_edges.iter().map(|e| list(e)).collect::<Vec<_>>()),
            ints(&d.binnumber),
        ]));
        let e = st::ecdf(&[3.0, 1.0, 2.0, 2.0, 5.0, 3.0, 3.0]).unwrap();
        out.push(nested(&[list(&e.quantiles), list(&e.cdf), list(&e.sf)]));
        let ps = [0.0, 0.1, 0.25, 0.5, 0.77, 0.9, 1.0];
        use st::QuantileMethod::{
            AveragedInvertedCdf, ClosestObservation, HarrellDavis, Hazen, InterpolatedInvertedCdf,
            InvertedCdf, Linear, MedianUnbiased, NormalUnbiased, Weibull,
        };
        for m in [
            InvertedCdf,
            AveragedInvertedCdf,
            ClosestObservation,
            InterpolatedInvertedCdf,
            Hazen,
            Weibull,
            Linear,
            MedianUnbiased,
            NormalUnbiased,
            HarrellDavis,
        ] {
            out.push(list(&st::quantile(&x, &ps, m).unwrap()));
        }
        let sl: Vec<f64> = SL.to_vec();
        let (a, b, c) = st::bayes_mvs(&x, 0.9).unwrap();
        let (a2, b2, c2) = st::bayes_mvs(&sl, 0.5).unwrap();
        out.push(nested(
            &[a, b, c, a2, b2, c2].map(|e| list(&[e.statistic, e.minmax.0, e.minmax.1])),
        ));
        nested(&out)
    }));
    cases.push(case("st.t_qmc_geometric", || {
        use sci_rs::spatial::Metric;
        use sci_rs::stats::qmc::{self, GeometricMethod};
        let a = qmc::halton(4, 12, 0).unwrap();
        let b = qmc::halton(2, 9, 0).unwrap();
        let c = vec![
            vec![0.1, 0.2],
            vec![0.8, 0.3],
            vec![0.4, 0.9],
            vec![0.55, 0.5],
            vec![0.95, 0.95],
        ];
        let mut out = Vec::new();
        for x in [&a, &b, &c] {
            for m in [GeometricMethod::MinDist, GeometricMethod::Mst] {
                for mt in [Metric::Euclidean, Metric::CityBlock, Metric::Chebyshev] {
                    out.push(qmc::geometric_discrepancy(x, m, &mt).unwrap());
                }
            }
        }
        list(&out)
    }));
    cases.push(case("st.t_ms_rest", || {
        let a = ma(&SA, &M12);
        let b = ma(&SC, &[0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0]);
        let mut gv = SB.to_vec();
        gv.extend([1.7, 8.2]);
        let g = ma(&gv, &[0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]);
        let c = ma(
            &[0.3, 0.9, 0.1, 0.5, 0.8, 0.2, 0.7, 0.4, 0.6, 1.1, 1.4, 0.05],
            &[0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
        );
        let xv = [
            1.2, 3.4, 2.2, 2.5, 3.1, 2.9, 1.9, 4.4, 3.3, 3.7, 3.0, 2.1, 2.8, 5.2, 4.8, 4.1, 3.9,
            3.6, 3.3, 6.1, 2.7, 5.0, 4.7, 5.5,
        ];
        let xm = [
            0u8, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0,
        ];
        let x = num_rs::ma::MaskedArray::new(
            num_rs::ndarray::NdArray::from_vec(xv.to_vec(), &[8, 3]).unwrap(),
            Some(
                num_rs::ndarray::NdArray::from_vec(xm.iter().map(|m| *m != 0).collect(), &[8, 3])
                    .unwrap(),
            ),
        )
        .unwrap();
        let d1 = ms::describe(&a, 0, true);
        let d2 = ms::describe(&a, 1, false);
        let sn = ms::sen_seasonal_slopes(&x).unwrap();
        let ks = ms::kendalltau_seasonal(&x).unwrap();
        let ob = ms::obrientransform(&[&a, &g]).unwrap();
        let ob_cols: Vec<String> = ob
            .iter()
            .map(|col| {
                format!(
                    "[{}]",
                    col.iter()
                        .map(|v| v.map_or("None".to_string(), |x| x.py_repr()))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            })
            .collect();
        let ci = ms::mquantiles_cimj(&a, &[0.25, 0.5, 0.75], 0.1);
        let ac = ma(&a.compressed().to_vec(), &[0; 10]);
        let mut sn_all = sn.0.clone();
        sn_all.push(sn.1);
        nested(&[
            nested(&[
                d1.nobs.to_string(),
                list(&[d1.minmax.0, d1.minmax.1]),
                d1.mean.py_repr(),
                d1.variance.py_repr(),
                d1.skewness.py_repr(),
                d1.kurtosis.py_repr(),
            ]),
            list(&[
                d2.nobs as f64,
                d2.mean,
                d2.variance,
                d2.skewness,
                d2.kurtosis,
            ]),
            list(&[
                ms::scoreatpercentile(&a, 10.0, None, 0.4, 0.4).unwrap(),
                ms::scoreatpercentile(&a, 40.0, None, 0.4, 0.4).unwrap(),
                ms::scoreatpercentile(&a, 90.0, None, 0.4, 0.4).unwrap(),
            ]),
            ms::scoreatpercentile(&a, 50.0, Some((2.0, 5.5)), 0.5, 0.5)
                .unwrap()
                .py_repr(),
            pair(ms::friedmanchisquare(&[&a, &b, &c]).unwrap()),
            nested(&ob_cols),
            list(&sn_all),
            list(&ks.seasonal_tau),
            list(&[
                ks.global_tau,
                ks.global_tau_alt,
                ks.global_pvalue_indep,
                ks.global_pvalue_dep,
                ks.chi2_total,
                ks.chi2_trend,
            ]),
            list(&ks.seasonal_pvalue),
            ms::compare_medians_ms(&a, &g).py_repr(),
            list(&ci.0),
            list(&ci.1),
            list(&ms::rsh(&ac, None)),
            list(&ms::rsh(&a, Some(&[2.0, 3.5, 5.0]))),
        ])
    }));
    cases.push(case("st.t_ms_trim", || {
        let a = ma(&SA, &M12);
        let t = (true, true);
        let ff = (false, false);
        nested(&[
            ol(&ms::trima(&a, (Some(2.5), Some(5.5)), t).unwrap()),
            ol(&ms::trima(&a, (Some(2.5), Some(5.5)), ff).unwrap()),
            ol(&ms::trima(&a, (None, Some(4.0)), t).unwrap()),
            ol(&ms::trimr(&a, (Some(0.2), Some(0.1)), t).unwrap()),
            ol(&ms::trimr(&a, (Some(0.2), Some(0.1)), ff).unwrap()),
            ol(&ms::trimr(&a, (None, Some(0.3)), t).unwrap()),
            ol(&ms::trimtail(&a, 0.25, true, t).unwrap()),
            ol(&ms::trimtail(&a, 0.25, false, t).unwrap()),
            ol(&ms::trimboth(&a, 0.15, t).unwrap()),
            ol(&ms::trim(&a, (Some(2.5), Some(5.5)), t, false).unwrap()),
            ol(&ms::trim(&a, (Some(0.1), Some(0.2)), t, true).unwrap()),
            ol(&ms::winsorize(&a, (Some(0.2), Some(0.1)), t).unwrap()),
            ol(&ms::winsorize(&a, (Some(0.15), Some(0.15)), ff).unwrap()),
            ol(&ms::winsorize(&a, (None, Some(0.25)), t).unwrap()),
        ])
    }));
    cases.push(case("st.t_ms_trimmed", || {
        let a = ma(&SA, &M12);
        let t = (true, true);
        let c1 = ms::trimmed_mean_ci(&a, (0.2, 0.2), t, 0.05).unwrap();
        let c2 = ms::trimmed_mean_ci(&a, (0.1, 0.3), t, 0.1).unwrap();
        nested(&[
            f(ms::trimmed_mean(&a, (Some(0.1), Some(0.1)), t, true).unwrap()),
            f(ms::trimmed_mean(&a, (Some(0.2), Some(0.1)), t, true).unwrap()),
            f(ms::trimmed_mean(&a, (Some(2.5), Some(5.5)), t, false).unwrap()),
            f(ms::trimmed_var(&a, (Some(0.2), Some(0.2)), t, true, 0).unwrap()),
            f(ms::trimmed_var(&a, (Some(0.2), Some(0.2)), t, true, 1).unwrap()),
            f(ms::trimmed_std(&a, (Some(0.1), Some(0.2)), t, true, 0).unwrap()),
            f(ms::trimmed_stde(&a, (0.2, 0.2), t).unwrap()),
            list(&[c1.0, c1.1]),
            list(&[c2.0, c2.1]),
        ])
    }));
    cases.push(case("st.t_ms_quant", || {
        let a = ma(&SA, &M12);
        let p = [0.1, 0.25, 0.5, 0.9];
        let (hm, hv) = ms::hdquantiles_var(&a, &p);
        let (lo, hi) = ms::idealfourths(&a);
        let (c1, c2) = ms::median_cihs(&a, 0.05);
        let (d1, d2) = ms::median_cihs(&a, 0.1);
        nested(&[
            list(&ms::mquantiles(&a, &[0.25, 0.5, 0.75], 0.4, 0.4)),
            list(&ms::mquantiles(&a, &p, 0.0, 0.0)),
            list(&ms::mquantiles(&a, &p, 0.5, 0.5)),
            list(&ms::hdquantiles(&a, &p)),
            nested(&[list(&hm), list(&hv)]),
            f(ms::hdmedian(&a)),
            list(&ms::hdquantiles_sd(&a, &p)),
            list(&ms::mjci(&a, &p)),
            list(&[c1, c2]),
            list(&[d1, d2]),
            list(&[lo, hi]),
            ol(&ms::plotting_positions(&a, 0.4, 0.4).unwrap()),
            ol(&ms::plotting_positions(&a, 0.3, 0.3).unwrap()),
            list(&ms::msign(&ma(&[-2.0, 0.0, 3.0, 1.0], &[0, 0, 0, 1]))),
        ])
    }));
    cases.push(case("st.t_ms_ties", || {
        let t = ma(
            &[1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 4.0, 4.0, 5.0, 7.0, 7.0, 9.0],
            &[0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
        );
        let (vals, counts) = ms::find_repeats(&t);
        let tied = |m: bool| {
            nested(
                &ms::count_tied_groups(&t, m)
                    .iter()
                    .map(|(k, v)| format!("[{k}, {v}]"))
                    .collect::<Vec<_>>(),
            )
        };
        nested(&[
            nested(&[
                list(&vals),
                format!(
                    "[{}]",
                    counts
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            ]),
            tied(false),
            tied(true),
            ol(&ms::zscore(&t, 0).unwrap()),
            ol(&ms::zmap(&ma(&[1.0, 4.0, 6.0], &[0, 1, 0]), &t, 1).unwrap()),
        ])
    }));
}

fn hyp_cases(cases: &mut Vec<Case>) {
    use st::{AndersonDist, MedianTies};
    cases.push(case("st.t_anderson", || {
        let mut sl_sa: Vec<f64> = SL.to_vec();
        sl_sa.extend(SA);
        let sets: [&[f64]; 5] = [&SA, &SB, &SL, &ST, &sl_sa];
        let mut out = Vec::new();
        for x in sets {
            for d in [AndersonDist::Norm, AndersonDist::Expon] {
                let a = st::anderson(x, d).unwrap();
                out.push(format!(
                    "[{}, {}, {}, {}]",
                    a.statistic.py_repr(),
                    list(&a.critical_values),
                    list(&a.significance_level),
                    a.pvalue.py_repr()
                ));
            }
        }
        nested(&out)
    }));
    cases.push(case("st.t_epps", || {
        let mut slsa: Vec<f64> = SL.to_vec();
        slsa.extend(SA);
        let mut shifted: Vec<f64> = SL.iter().map(|v| v + 0.7).collect();
        shifted.extend(SB);
        let jobs: [(&[f64], &[f64], &[f64]); 6] = [
            (&SA, &SB, &[0.4, 0.8]),
            (&SA, &SC, &[0.4, 0.8]),
            (&SL, &SA, &[0.4, 0.8]),
            (&SA, &SB, &[0.3, 0.7, 1.1]),
            (&slsa, &shifted, &[0.4, 0.8]),
            (&SA, &SC, &[0.5]),
        ];
        nested(
            &jobs
                .iter()
                .map(|(a, b, t)| pair(st::epps_singleton_2samp(a, b, t).unwrap()))
                .collect::<Vec<_>>(),
        )
    }));
    cases.push(case("st.t_median_test", || {
        let extra = [2.0, 3.0, 5.0, 6.0, 6.0, 9.0];
        let groups: [Vec<&[f64]>; 4] = [
            vec![&SA, &SB],
            vec![&SA, &SB, &SC],
            vec![&SL, &SA],
            vec![&ST, &extra],
        ];
        let mut out = Vec::new();
        for g in &groups {
            for t in [MedianTies::Below, MedianTies::Above, MedianTies::Ignore] {
                for c in [true, false] {
                    let m = st::median_test(g, t, c).unwrap();
                    out.push(format!(
                        "[{}, {}, {}, {}]",
                        m.statistic.py_repr(),
                        m.pvalue.py_repr(),
                        m.median.py_repr(),
                        nested(&m.table.iter().map(|r| ints_f(r)).collect::<Vec<_>>())
                    ));
                }
            }
        }
        nested(&out)
    }));
    cases.push(case("st.t_quantile_test", || {
        let jobs: [(&[f64], f64, f64); 4] = [
            (&SA, 3.5, 0.5),
            (&ST, 3.0, 0.3),
            (&SL, 2.0, 0.6),
            (&SB, 5.0, 0.2),
        ];
        let mut out = Vec::new();
        for (x, q, p) in jobs {
            for a in ALTS {
                let r = st::quantile_test(x, q, p, a).unwrap();
                out.push(list(&[r.statistic, r.statistic_type, r.pvalue]));
            }
        }
        nested(&out)
    }));
    cases.push(case("st.t_cramervonmises", || {
        use st::{ContinuousDist, Frozen};
        let mut slsa: Vec<f64> = SL.to_vec();
        slsa.extend(SA);
        let n1 = Frozen::new(st::Norm, 1.9, 0.9);
        let u = Frozen::new(st::Uniform, 0.0, 4.0);
        let n2 = Frozen::new(st::Norm, 4.0, 1.5);
        let e = Frozen::new(st::Expon, 3.0, 2.5);
        let n3 = Frozen::new(st::Norm, 2.5, 1.4);
        let n4 = Frozen::new(st::Norm, 3.5, 1.5);
        let _ = ContinuousDist::support(&st::Norm);
        nested(&[
            pair(st::cramervonmises(&SL, |v| n1.cdf(v)).unwrap()),
            pair(st::cramervonmises(&SL, |v| u.cdf(v)).unwrap()),
            pair(st::cramervonmises(&SA, |v| n2.cdf(v)).unwrap()),
            pair(st::cramervonmises(&SB, |v| e.cdf(v)).unwrap()),
            pair(st::cramervonmises(&slsa, |v| n3.cdf(v)).unwrap()),
            pair(st::cramervonmises(&SA[..6], |v| n4.cdf(v)).unwrap()),
        ])
    }));
    cases.push(case("st.t_cvm2", || {
        use st::TwoSampleMethod::{Asymptotic, Auto, Exact};
        let sl: Vec<f64> = SL.to_vec();
        nested(&[
            pair(st::cramervonmises_2samp(&SA, &SB, Exact).unwrap()),
            pair(st::cramervonmises_2samp(&SA, &SB, Asymptotic).unwrap()),
            pair(st::cramervonmises_2samp(&SA, &SC, Exact).unwrap()),
            pair(st::cramervonmises_2samp(&sl, &SA, Asymptotic).unwrap()),
            pair(st::cramervonmises_2samp(&ST, &SB, Asymptotic).unwrap()),
            pair(st::cramervonmises_2samp(&ST, &SB, Exact).unwrap()),
            pair(st::cramervonmises_2samp(&SA[..5], &SB[..4], Exact).unwrap()),
            pair(st::cramervonmises_2samp(&sl, &SB, Auto).unwrap()),
            pair(st::cramervonmises_2samp(&SA[..7], &SB[..6], Auto).unwrap()),
        ])
    }));
    cases.push(case("st.t_ansari", || {
        use st::TwoSampleMethod::{Asymptotic, Auto, Exact};
        let sl: Vec<f64> = SL.to_vec();
        let sets: [(&[f64], &[f64]); 5] = [
            (&SA, &SB),
            (&SA, &SC),
            (&sl, &SA),
            (&ST, &SB),
            (&SA[..7], &SB[..4]),
        ];
        let mut out = Vec::new();
        for (a, b) in sets {
            for alt in ALTS {
                for m in [Auto, Asymptotic, Exact] {
                    out.push(pair(st::ansari(a, b, alt, m).unwrap()));
                }
            }
        }
        nested(&out)
    }));
    cases.push(case("st.t_trim1", || {
        use st::Tail::{Left, Right};
        let sl: Vec<f64> = SL.to_vec();
        nested(&[
            list(&st::trim1(&SA, 0.2, Left)),
            list(&st::trim1(&SA, 0.2, Right)),
            list(&st::trim1(&sl, 0.1, Right)),
            list(&st::trim1(&sl, 0.35, Left)),
            list(&st::trim1(&SB, 0.05, Right)),
            list(&st::trim1(&SB, 1.0, Left)),
        ])
    }));
    cases.push(case("st.t_poisson_means", || {
        let sets: [(u64, f64, u64, f64, f64); 6] = [
            (10, 20.0, 15, 25.0, 0.0),
            (50, 7.5, 30, 6.2, 0.0),
            (3, 4.0, 8, 3.0, 0.0),
            (20, 10.0, 10, 9.0, 0.5),
            (0, 5.0, 4, 6.0, 0.0),
            (6, 2.0, 1, 3.0, 3.0),
        ];
        let mut out = Vec::new();
        for (k1, n1, k2, n2, d) in sets {
            for alt in ALTS {
                out.push(pair(
                    st::poisson_means_test(k1, n1, k2, n2, d, alt).unwrap(),
                ));
            }
        }
        nested(&out)
    }));
    cases.push(case("st.t_logrank", || {
        type Four<'a> = (&'a [f64], &'a [f64], &'a [f64], &'a [f64]);
        let sets: [Four; 4] = [
            (
                &[1.0, 3.0, 4.0, 7.0, 9.0],
                &[5.0, 8.0],
                &[2.0, 6.0, 6.0, 10.0, 12.0],
                &[11.0, 13.0],
            ),
            (&SA[..6], &[4.5, 5.5], &SB[..6], &[4.0]),
            (&SL[..12], &[], &SL[12..], &[1.0, 2.0, 3.0]),
            (
                &[2.0, 2.0, 3.0, 5.0],
                &[3.0],
                &[1.0, 4.0, 4.0, 6.0, 7.0],
                &[4.0, 9.0],
            ),
        ];
        let mut out = Vec::new();
        for (u1, c1, u2, c2) in sets {
            for alt in ALTS {
                let x = st::Survival {
                    uncensored: u1,
                    right: c1,
                };
                let y = st::Survival {
                    uncensored: u2,
                    right: c2,
                };
                out.push(pair(st::logrank(x, y, alt).unwrap()));
            }
        }
        nested(&out)
    }));
    cases.push(case("st.t_anderson_ksamp", || {
        use st::KSampVariant::{Continuous, Midrank, Right};
        let sl: Vec<f64> = SL.to_vec();
        let shifted: Vec<f64> = SB.iter().map(|v| v + 4.0).collect();
        let scaled: Vec<f64> = SC.iter().map(|v| v * 2.5).collect();
        let sets: Vec<Vec<&[f64]>> = vec![
            vec![&SA, &SB],
            vec![&SA, &SB, &SC],
            vec![&sl, &SA],
            vec![&ST, &SB, &[2.0, 3.0, 5.0, 6.0, 6.0, 9.0]],
            vec![&SA, &shifted],
            vec![&SA, &scaled],
        ];
        let mut out = Vec::new();
        for s in &sets {
            for v in [Midrank, Right, Continuous] {
                let r = st::anderson_ksamp(s, v).unwrap();
                out.push(list(&[r.statistic, r.pvalue]));
            }
        }
        nested(&out)
    }));
    cases.push(case("st.t_somersd", || {
        let ranked: [(&[f64], &[f64]); 3] = [
            (&SA, &SC),
            (
                &ST,
                &[1.0, 1.0, 2.0, 2.0, 3.0, 1.0, 2.0, 3.0, 3.0, 2.0, 1.0],
            ),
            (
                &[1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 3.0],
                &[1.0, 1.0, 2.0, 2.0, 3.0, 1.0, 2.0, 3.0, 3.0, 2.0],
            ),
        ];
        let tables: [Vec<Vec<f64>>; 3] = [
            vec![
                vec![3.0, 1.0, 2.0],
                vec![0.0, 4.0, 1.0],
                vec![2.0, 2.0, 5.0],
            ],
            vec![vec![10.0, 3.0], vec![2.0, 8.0]],
            vec![vec![4.0, 0.0, 1.0, 2.0], vec![1.0, 3.0, 2.0, 0.0]],
        ];
        let mut out = Vec::new();
        for (x, y) in ranked {
            for alt in ALTS {
                out.push(pair(st::somersd(x, y, alt).unwrap()));
            }
        }
        for t in &tables {
            for alt in ALTS {
                out.push(pair(st::somersd_table(t, alt).unwrap()));
            }
        }
        nested(&out)
    }));
    cases.push(case("st.t_lmoment", || {
        let sl: Vec<f64> = SL.to_vec();
        let all = [1, 2, 3, 4];
        nested(&[
            list(&st::lmoment(&SA, &all, true).unwrap()),
            list(&st::lmoment(&sl, &all, false).unwrap()),
            list(&st::lmoment(&SB, &[1, 2, 3, 4, 5, 6], true).unwrap()),
            list(&st::lmoment(&ST, &[1, 3], true).unwrap()),
            list(&st::lmoment(&SA[..3], &all, true).unwrap()),
            list(&st::lmoment(&sl, &[2, 5], true).unwrap()),
        ])
    }));
    cases.push(case("st.t_spearmanrho", || {
        let sl: Vec<f64> = SL.to_vec();
        let lrev: Vec<f64> = sl.iter().rev().copied().collect();
        let mut brot: Vec<f64> = SB[3..].to_vec();
        brot.extend_from_slice(&SB[..3]);
        let sets: [(&[f64], &[f64]); 4] = [
            (&SA, &SC),
            (
                &ST,
                &[1.0, 1.0, 2.0, 2.0, 3.0, 1.0, 2.0, 3.0, 3.0, 2.0, 1.0],
            ),
            (&sl, &lrev),
            (&SB, &brot),
        ];
        let mut out = Vec::new();
        for (x, y) in sets {
            for alt in ALTS {
                out.push(pair(st::spearmanrho(x, y, alt).unwrap()));
            }
        }
        nested(&out)
    }));
    cases.push(case("st.t_mv_dirichlet", || {
        let flat = |m: Vec<Vec<f64>>| m.concat();
        let sets: [(&[f64], Vec<Vec<f64>>); 3] = [
            (
                &[1.5, 2.5, 3.0],
                vec![
                    vec![0.2, 0.3, 0.5],
                    vec![0.6, 0.1, 0.3],
                    vec![0.05, 0.9, 0.05],
                ],
            ),
            (&[0.8, 1.2], vec![vec![0.3, 0.7], vec![0.9, 0.1]]),
            (
                &[4.0, 1.0, 2.0, 6.5],
                vec![vec![0.1, 0.2, 0.3, 0.4], vec![0.25, 0.25, 0.25, 0.25]],
            ),
        ];
        let mut out = Vec::new();
        for (a, xs) in sets {
            let d = st::Dirichlet::new(a).unwrap();
            out.push(list(
                &xs.iter().map(|x| d.pdf(x).unwrap()).collect::<Vec<_>>(),
            ));
            out.push(list(
                &xs.iter().map(|x| d.logpdf(x).unwrap()).collect::<Vec<_>>(),
            ));
            out.push(list(&d.mean()));
            out.push(list(&d.var()));
            out.push(list(&flat(d.cov())));
            out.push(list(&[d.entropy()]));
        }
        nested(&out)
    }));
    cases.push(case("st.t_mv_multinomial", || {
        type MultiSet<'a> = (u64, &'a [f64], Vec<Vec<f64>>);
        let sets: [MultiSet; 3] = [
            (
                10,
                &[0.2, 0.3, 0.5],
                vec![
                    vec![2.0, 3.0, 5.0],
                    vec![0.0, 0.0, 10.0],
                    vec![4.0, 4.0, 2.0],
                ],
            ),
            (7, &[0.5, 0.5], vec![vec![3.0, 4.0], vec![7.0, 0.0]]),
            (
                12,
                &[0.1, 0.2, 0.3, 0.4],
                vec![vec![1.0, 2.0, 4.0, 5.0], vec![3.0, 3.0, 3.0, 3.0]],
            ),
        ];
        let mut out = Vec::new();
        for (n, p, xs) in sets {
            let d = st::Multinomial::new(n, p).unwrap();
            out.push(list(
                &xs.iter().map(|x| d.pmf(x).unwrap()).collect::<Vec<_>>(),
            ));
            out.push(list(
                &xs.iter().map(|x| d.logpmf(x).unwrap()).collect::<Vec<_>>(),
            ));
            out.push(list(&d.mean()));
            out.push(list(&d.cov().concat()));
            out.push(list(&[d.entropy()]));
        }
        nested(&out)
    }));
    cases.push(case("st.t_mv_dirmult", || {
        type DirMultSet<'a> = (&'a [f64], u64, Vec<Vec<f64>>);
        let sets: [DirMultSet; 3] = [
            (
                &[1.5, 2.5, 3.0],
                10,
                vec![
                    vec![2.0, 3.0, 5.0],
                    vec![0.0, 0.0, 10.0],
                    vec![4.0, 4.0, 2.0],
                ],
            ),
            (&[0.8, 1.2], 7, vec![vec![3.0, 4.0], vec![7.0, 0.0]]),
            (
                &[4.0, 1.0, 2.0, 6.5],
                12,
                vec![vec![1.0, 2.0, 4.0, 5.0], vec![3.0, 3.0, 3.0, 3.0]],
            ),
        ];
        let mut out = Vec::new();
        for (a, n, xs) in sets {
            let d = st::DirichletMultinomial::new(a, n).unwrap();
            out.push(list(
                &xs.iter().map(|x| d.pmf(x).unwrap()).collect::<Vec<_>>(),
            ));
            out.push(list(
                &xs.iter().map(|x| d.logpmf(x).unwrap()).collect::<Vec<_>>(),
            ));
            out.push(list(&d.mean()));
            out.push(list(&d.var()));
            out.push(list(&d.cov().concat()));
        }
        nested(&out)
    }));
    cases.push(case("st.t_mv_normal", || {
        let mut out = Vec::new();
        for (m, c, xs) in mv_sets() {
            let d = st::MultivariateNormal::new(&m, &c).unwrap();
            out.push(list(
                &xs.iter().map(|x| d.pdf(x).unwrap()).collect::<Vec<_>>(),
            ));
            out.push(list(
                &xs.iter().map(|x| d.logpdf(x).unwrap()).collect::<Vec<_>>(),
            ));
            out.push(list(&[d.entropy()]));
        }
        nested(&out)
    }));
    cases.push(case("st.t_mv_matrix", || {
        let s = vec![vec![2.0, 0.3], vec![0.3, 1.0]];
        let x = vec![vec![1.5, 0.2], vec![0.2, 0.8]];
        let x2 = vec![vec![0.9, -0.1], vec![-0.1, 2.4]];
        let c = vec![
            vec![1.0, 0.2, 0.0],
            vec![0.2, 2.0, 0.4],
            vec![0.0, 0.4, 1.5],
        ];
        let m = vec![vec![0.5, 1.0, -0.3], vec![0.2, 0.1, 0.9]];
        let y = vec![vec![0.4, 1.2, -0.1], vec![0.0, 0.3, 1.1]];
        let y2 = vec![vec![1.4, 0.2, 0.5], vec![-1.0, 0.8, 0.3]];
        let mat = |a: &[Vec<f64>]| nested(&a.iter().map(|r| list(r)).collect::<Vec<_>>());
        let w = st::Wishart::new(5.0, &s).unwrap();
        let iw = st::InvWishart::new(8.0, &s).unwrap();
        let mn = st::MatrixNormal::new(&m, &s, &c).unwrap();
        let mt = st::MatrixT::new(&m, &s, &c, 7.0).unwrap();
        let mh = st::MultivariateHypergeom::new(&[5.0, 4.0, 6.0], 7.0).unwrap();
        let ni = st::NormalInverseGamma {
            mu: 0.5,
            lmbda: 2.0,
            a: 3.0,
            b: 1.5,
        };
        nested(&[
            nested(&[
                w.pdf(&x).unwrap().py_repr(),
                w.logpdf(&x2).unwrap().py_repr(),
                mat(&w.mean()),
                mat(&w.var()),
                mat(&w.mode().unwrap()),
                w.entropy().unwrap().py_repr(),
            ]),
            nested(&[
                iw.pdf(&x).unwrap().py_repr(),
                iw.logpdf(&x2).unwrap().py_repr(),
                mat(&iw.mean().unwrap()),
                mat(&iw.var().unwrap()),
                mat(&iw.mode()),
                iw.entropy().unwrap().py_repr(),
            ]),
            nested(&[
                mn.pdf(&y).unwrap().py_repr(),
                mn.logpdf(&y2).unwrap().py_repr(),
                mn.entropy().py_repr(),
            ]),
            nested(&[
                mt.pdf(&y).unwrap().py_repr(),
                mt.logpdf(&y2).unwrap().py_repr(),
            ]),
            nested(&[
                mh.pmf(&[2.0, 2.0, 3.0]).unwrap().py_repr(),
                mh.logpmf(&[1.0, 2.0, 4.0]).unwrap().py_repr(),
                mh.pmf(&[0.0, 0.0, 7.0]).unwrap().py_repr(),
                list(&mh.mean()),
                list(&mh.var()),
                mat(&mh.cov()),
            ]),
            nested(&[
                ni.pdf(0.2, 0.8).py_repr(),
                ni.logpdf(-1.0, 0.3).py_repr(),
                list(&[ni.mean().0, ni.mean().1]),
                list(&[ni.var().0, ni.var().1]),
            ]),
        ])
    }));
    cases.push(case("st.t_kde", || {
        use st::{Bandwidth, GaussianKde};
        let x = vec![
            vec![1.0, 2.1, 2.9, 4.2, 5.0, 6.3, 3.3],
            vec![0.5, 1.1, 0.2, 2.2, 1.9, 3.1, 1.0],
        ];
        let p = vec![vec![2.0, 3.0, 5.5], vec![1.0, 2.0, 0.5]];
        let w: Vec<f64> = (0..7).map(|i| 1.0 + 2.0 * f64::from(i) / 6.0).collect();
        let k = GaussianKde::new(&x, None, Bandwidth::Scott).unwrap();
        let k1 = GaussianKde::new(&x[..1], None, Bandwidth::Silverman).unwrap();
        let k2 = GaussianKde::new(&x, Some(&w), Bandwidth::Scalar(0.4)).unwrap();
        let k3 = GaussianKde::new(&x[1..], None, Bandwidth::Scott).unwrap();
        let mat = |a: &[Vec<f64>]| nested(&a.iter().map(|r| list(r)).collect::<Vec<_>>());
        nested(&[
            nested(&[
                k.factor().py_repr(),
                mat(k.covariance()),
                k.neff().py_repr(),
                list(&k.evaluate(&p).unwrap()),
                list(&k.logpdf(&p).unwrap()),
            ]),
            nested(&[
                k1.factor().py_repr(),
                mat(k1.covariance()),
                list(&k1.evaluate(&[vec![2.0, 3.0, -1.0]]).unwrap()),
                k1.integrate_box_1d(1.0, 4.0).unwrap().py_repr(),
                k1.integrate_kde(&k3).unwrap().py_repr(),
            ]),
            nested(&[
                k2.factor().py_repr(),
                k2.neff().py_repr(),
                mat(k2.covariance()),
                list(&k2.evaluate(&p).unwrap()),
            ]),
            nested(&[
                k.integrate_gaussian(&[2.0, 1.0], &[vec![1.0, 0.1], vec![0.1, 0.5]])
                    .unwrap()
                    .py_repr(),
                k2.integrate_kde(&k).unwrap().py_repr(),
            ]),
        ])
    }));
    cases.push(case("st.t_mv_t", || {
        let mut out = Vec::new();
        for ((m, c, xs), df) in mv_sets().into_iter().zip([5.0, 2.5, 12.0]) {
            let d = st::MultivariateT::new(&m, &c, df).unwrap();
            out.push(list(
                &xs.iter().map(|x| d.pdf(x).unwrap()).collect::<Vec<_>>(),
            ));
            out.push(list(
                &xs.iter().map(|x| d.logpdf(x).unwrap()).collect::<Vec<_>>(),
            ));
        }
        nested(&out)
    }));
    cases.push(case("st.t_contingency_basic", || {
        let a2 = [3.0, 1.0, 2.0, 0.0, 4.0, 1.0, 2.0, 2.0, 5.0, 1.0, 3.0, 2.0];
        let a3: Vec<f64> = (1..=24).map(f64::from).collect();
        let flat = |m: Vec<Vec<f64>>| nested(&m.iter().map(|v| list(v)).collect::<Vec<_>>());
        let mut out = vec![
            flat(st::margins(&a2, &[4, 3]).unwrap()),
            list(&st::expected_freq(&a2, &[4, 3]).unwrap()),
            flat(st::margins(&a3, &[2, 3, 4]).unwrap()),
            list(&st::expected_freq(&a3, &[2, 3, 4]).unwrap()),
        ];
        let tables: [Vec<Vec<f64>>; 3] = [
            vec![vec![10.0, 20.0, 30.0], vec![6.0, 9.0, 17.0]],
            vec![vec![12.0, 5.0], vec![3.0, 9.0]],
            vec![
                vec![3.0, 1.0, 2.0],
                vec![0.0, 4.0, 1.0],
                vec![2.0, 2.0, 5.0],
                vec![1.0, 3.0, 2.0],
            ],
        ];
        for t in &tables {
            for m in [
                st::AssociationMethod::Cramer,
                st::AssociationMethod::Tschuprow,
                st::AssociationMethod::Pearson,
            ] {
                for c in [false, true] {
                    out.push(
                        list(&[st::association(t, m, c).unwrap()])
                            .trim_matches(['[', ']'])
                            .to_string(),
                    );
                }
            }
        }
        let x = [1.0, 2.0, 1.0, 3.0, 2.0, 2.0, 3.0, 1.0, 1.0, 3.0];
        let y = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let z = [5.0, 5.0, 6.0, 6.0, 5.0, 6.0, 5.0, 6.0, 5.0, 5.0];
        for args in [vec![&x[..], &y[..]], vec![&x[..], &y[..], &z[..]]] {
            let c = st::crosstab(&args).unwrap();
            out.push(nested(&[
                nested(&c.levels.iter().map(|l| list(l)).collect::<Vec<_>>()),
                list(&c.counts),
            ]));
        }
        nested(&out)
    }));
    cases.push(case("st.t_relative_risk", || {
        let sets: [(u64, u64, u64, u64); 6] = [
            (7, 34, 15, 34),
            (10, 40, 3, 25),
            (0, 20, 5, 20),
            (4, 20, 0, 30),
            (0, 10, 0, 10),
            (30, 100, 20, 100),
        ];
        let mut out = Vec::new();
        for (a, b, c, d) in sets {
            let rr = st::relative_risk(a, b, c, d).unwrap();
            let (l95, h95) = rr.confidence_interval(0.95).unwrap();
            let (l80, h80) = rr.confidence_interval(0.8).unwrap();
            out.push(list(&[rr.relative_risk, l95, h95, l80, h80]));
        }
        nested(&out)
    }));
    cases.push(case("st.t_odds_ratio", || {
        let tables: [[[f64; 2]; 2]; 6] = [
            [[10.0, 20.0], [15.0, 12.0]],
            [[5.0, 15.0], [20.0, 3.0]],
            [[0.0, 7.0], [4.0, 9.0]],
            [[8.0, 0.0], [5.0, 6.0]],
            [[3.0, 4.0], [0.0, 0.0]],
            [[100.0, 30.0], [40.0, 50.0]],
        ];
        let mut out = Vec::new();
        for t in tables {
            for kind in [st::OddsKind::Conditional, st::OddsKind::Sample] {
                let o = st::odds_ratio(t, kind).unwrap();
                let mut row = vec![o.statistic];
                for alt in ALTS {
                    let (l, h) = o.confidence_interval(0.9, alt).unwrap();
                    row.push(l);
                    row.push(h);
                }
                out.push(list(&row));
            }
        }
        nested(&out)
    }));
    cases.push(case("st.t_chatterjee", || {
        let rev = |a: &[f64]| -> Vec<f64> { a.iter().rev().copied().collect() };
        let mut rot = SB[3..].to_vec();
        rot.extend(&SB[..3]);
        let jobs: [(Vec<f64>, Vec<f64>); 5] = [
            (SA.to_vec(), SC.to_vec()),
            (SA.to_vec(), rev(&SA)),
            (SL.to_vec(), rev(&SL)),
            (ST.to_vec(), rev(&ST)),
            (SB.to_vec(), rot),
        ];
        let mut out = Vec::new();
        for (x, y) in &jobs {
            for c in [true, false] {
                out.push(pair(st::chatterjeexi(x, y, c).unwrap()));
            }
        }
        nested(&out)
    }));
}

fn ints_f(r: &[f64]) -> String {
    format!(
        "[{}]",
        r.iter()
            .map(|v| format!("{}", *v as i64))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn all_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    descriptive(&mut cases);
    tests(&mut cases);
    more_tests(&mut cases);
    mstats_cases(&mut cases);
    hyp_cases(&mut cases);
    cases
}

#[test]
fn matches_scipy() {
    check_by(
        |n| n.starts_with("st.f_") || n.starts_with("st.t_"),
        &all_cases(),
    );
}
