//! `scipy.stats`: probability distributions, descriptive statistics and statistical tests.

mod censored;
mod contingency;
mod covariance;
mod describe;
mod discrete;
mod discrete2;
mod dist;
mod dist2;
pub mod distribution;
mod dunnett;
mod fit;
mod gof;
mod hyptests;
mod kde;
mod ks;
mod matrixdist;
mod mgc;
mod more;
pub mod mstats;
mod multivariate;
mod probplot;
pub mod qmc;
mod qmcengines;
mod randmat;
mod resampling;
mod rtable;
mod rvhist;
pub mod sampling;
mod sobol_data;
mod summary;
mod tests;
mod transforms;
mod tukey;

pub use censored::CensoredData;
pub use contingency::{
    AssociationMethod, Crosstab, NcHypergeomFisher, NcHypergeomWallenius, OddsKind, OddsRatio,
    RelativeRisk, association, crosstab, expected_freq, margins, odds_ratio, relative_risk,
};
pub use covariance::Covariance;
pub use describe::{
    Describe, PercentileInterpolation, RankMethod, ScoreKind, circmean, circstd, circvar, describe,
    entropy, gmean, gstd, hmean, iqr, kstat, kurtosis, mean, median, median_abs_deviation, mode,
    moment, percentile, percentileofscore, pmean, rankdata, scoreatpercentile, sem, skew, std,
    tiecorrect, tmax, tmean, tmin, trim_mean, trimboth, tsem, tstd, tvar, var, variation, zscore,
};
pub use discrete::{
    Bernoulli, BetaBinom, Binom, DiscreteDist, FrozenDiscrete, Geom, Hypergeom, Logser, NBinom,
    Planck, Poisson, Randint, Zipf,
};
pub use discrete2::{
    BetaNegBinom, Boltzmann, DLaplace, NHypergeom, PoissonBinom, Skellam, YuleSimon, Zipfian,
};
pub use dist::{
    Arcsine, Beta, Cauchy, Chi, Chi2, ContinuousDist, Expon, FDist, Frozen, Gamma, GumbelL,
    GumbelR, HalfNorm, InvGamma, Laplace, Logistic, Lognorm, Lomax, Maxwell, Norm, Pareto,
    PowerLaw, Rayleigh, StudentT, Triang, Uniform, WeibullMax, WeibullMin,
};
pub use dist2::{
    Alpha, Anglit, Argus, BetaPrime, Bradford, Burr, Burr12, Cosine, CrystalBall, DGamma, DWeibull,
    DparetoLognorm, ExponNorm, ExponPow, ExponWeib, FatigueLife, Fisk, FoldCauchy, FoldNorm,
    GaussHyper, GenExpon, GenExtreme, GenGamma, GenHalfLogistic, GenHyperbolic, GenInvGauss,
    GenLogistic, GenNorm, GenPareto, Gibrat, Gompertz, HalfCauchy, HalfGenNorm, HalfLogistic,
    HypSecant, InvGauss, InvWeibull, IrwinHall, JfSkewT, JohnsonSb, JohnsonSu, Kappa3, Kappa4,
    KsOne, KsTwo, KsTwoBign, Landau, LaplaceAsymmetric, Levy, LevyL, LevyStable, LogGamma,
    LogLaplace, LogUniform, Mielke, Moyal, Nakagami, NcF, NcX2, Nct, NormInvGauss, Pearson3,
    PowerLogNorm, PowerNorm, RDist, RecipInvGauss, RelBreitWigner, Rice, Semicircular, SkewCauchy,
    SkewNorm, Trapezoid, TruncExpon, TruncNorm, TruncPareto, TruncWeibullMin, TukeyLambda,
    VonMises, VonMisesLine, Wald, WrapCauchy,
};
pub use dunnett::{DunnettResult, dunnett};
pub use fit::{FitResult, fit};
pub use gof::{GofDist, GofResult, GofStatistic, goodness_of_fit};
pub use hyptests::{
    AndersonDist, AndersonKSamp, AndersonResult, ExactTableResult, KSampVariant, MedianTest,
    MedianTies, PageMethod, PageTrend, QuantileTest, Survival, Tail, TwoSampleMethod, WeightRank,
    anderson, anderson_ksamp, ansari, barnard_exact, boschloo_exact, chatterjeexi, cramervonmises,
    cramervonmises_2samp, epps_singleton_2samp, logrank, median_test, page_trend_test,
    poisson_means_test, quantile_test, somersd, somersd_table, trim1, wasserstein_distance_nd,
    weightedtau,
};
pub use kde::{Bandwidth, GaussianKde};
pub use ks::{KsMethod, ks_1samp, ks_2samp, kstest, kstwo_cdf, kstwo_sf};
pub use matrixdist::{
    InvWishart, MatrixNormal, MatrixT, MultivariateHypergeom, NormalInverseGamma, Wishart,
};
pub use mgc::{MgcResult, mgc_from_distances, multiscale_graphcorr};
pub use more::{
    CombineMethod, EntropyMethod, alexandergovern, brunnermunzel, combine_pvalues,
    differential_entropy, directional_stats, expectile, false_discovery_control, gzscore, lmoment,
    obrientransform, spearmanrho,
};
pub use multivariate::{
    Dirichlet, DirichletMultinomial, Multinomial, MultivariateNormal, MultivariateT,
};
pub use probplot::{
    NormMaxMethod, ProbPlot, boxcox_normmax, boxcox_normplot, ppcc_max, ppcc_plot, probplot,
    probplot_norm, yeojohnson_normmax, yeojohnson_normplot,
};
pub use qmcengines::{
    LatinHypercube, MultinomialQmc, MultivariateNormalQmc, PoissonDisk, QmcEngine, QuadEngine,
    Sobol, SobolIndices, VectorFunction, sobol_indices,
};
pub use randmat::{
    ComplexMatrix, RealMatrix, ortho_group_rvs, random_correlation_rvs, special_ortho_group_rvs,
    uniform_direction_rvs, unitary_group_rvs, vonmises_fisher_rvs,
};
pub use resampling::{
    BootstrapKind, BootstrapMethod, BootstrapResult, MonteCarloMethod, PermutationMethod,
    PowerResult, ResamplingTest, Rvs, Statistic, bootstrap, bws_test, monte_carlo_test,
    permutation_test, power,
};
pub use rtable::{RandomTable, TableMethod};
pub use rvhist::RvHistogram;
pub use summary::{
    BayesEstimate, BinnedDd, Ecdf, MvsDist, QuantileMethod, bayes_mvs, binned_statistic_2d,
    binned_statistic_dd, ecdf, estimated_cdf, mvsdist, quantile,
};
pub use tests::{
    Alternative, Chi2Contingency, LeveneCenter, LinregressResult, TTest, TestResult, TheilSlopes,
    WilcoxonMethod, bartlett, binomtest, chi2_contingency, chisquare, energy_distance, f_oneway,
    fisher_exact, fligner, friedmanchisquare, jarque_bera, kendalltau, kruskal, kurtosistest,
    levene, linregress, mannwhitneyu, mood, normaltest, pearsonr, pointbiserialr, power_divergence,
    ranksums, shapiro, siegelslopes, skewtest, spearmanr, standard_normal, theilslopes,
    ttest_1samp, ttest_ind, ttest_ind_from_stats, ttest_rel, wasserstein_distance, wilcoxon,
};
pub use transforms::{
    BinStat, BinnedFreq, binned_statistic, boxcox, boxcox_llf, boxcox_transform, cumfreq, relfreq,
    sigmaclip, yeojohnson, yeojohnson_llf, yeojohnson_transform, zmap,
};
pub use tukey::{Intervals, StudentizedRange, TukeyHsd, tukey_hsd};
