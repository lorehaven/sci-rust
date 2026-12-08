//! The golden file, `tests/golden/scipy_cases.tsv`: case name, tab, what SciPy gave (as Python prints it, or the exception's
//! name).

use std::collections::BTreeMap;

use num_rs::ndarray::NdArray;
use python_array::prelude::PyRepr;

/// A case of a module, by name, with the Rust code that runs it.
pub type Case = (String, Box<dyn Fn() -> String>);

/// The cases of the file, by name.
pub fn golden() -> BTreeMap<String, String> {
    include_str!("../golden/scipy_cases.tsv")
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .filter_map(|l| l.split_once('\t'))
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

/// `tolist()` of an array, as Python prints it (a zero-dimensional array is its element).
pub fn rep<T: PyRepr + Clone>(a: &NdArray<T>) -> String {
    fn level<T: PyRepr>(shape: &[usize], data: &[T], at: &mut usize) -> String {
        match shape {
            [] => {
                *at += 1;
                data[*at - 1].py_repr()
            }
            [n, rest @ ..] => {
                let items: Vec<String> = (0..*n).map(|_| level(rest, data, at)).collect();
                format!("[{}]", items.join(", "))
            }
        }
    }
    level(a.shape(), &a.to_vec(), &mut 0)
}

/// A result or the name of the exception.
pub fn arr<T: PyRepr + Clone>(r: sci_rs::Result<NdArray<T>>) -> String {
    r.map_or_else(|e| e.kind().name().to_string(), |a| rep(&a))
}

/// A float as Python prints it, or the exception's name.
pub fn float(r: sci_rs::Result<f64>) -> String {
    r.map_or_else(|e| e.kind().name().to_string(), |v| v.py_repr())
}

/// A string as Python prints it, or the exception's name.
pub fn string(r: sci_rs::Result<&str>) -> String {
    r.map_or_else(|e| e.kind().name().to_string(), |v| v.py_repr())
}

/// A list of strings as Python prints it.
pub fn strings(v: &[&str]) -> String {
    format!(
        "[{}]",
        v.iter().map(|s| s.py_repr()).collect::<Vec<_>>().join(", ")
    )
}

/// Runs the cases against the golden file: every case of the file whose name starts with `prefix` must be run, and agree.
pub fn check(prefix: &str, cases: &[Case]) {
    check_by(|name| name.starts_with(prefix), cases);
}

/// As [`check`], for the cases of the golden file that `mine` says belong to these.
pub fn check_by(mine: impl Fn(&str) -> bool, cases: &[Case]) {
    let golden = golden();
    let ours: Vec<&str> = cases.iter().map(|(n, _)| n.as_str()).collect();
    let missing_here: Vec<_> = golden
        .keys()
        .filter(|k| mine(k) && !ours.contains(&k.as_str()))
        .collect();
    let missing_there: Vec<_> = ours.iter().filter(|n| !golden.contains_key(**n)).collect();
    assert!(
        missing_here.is_empty(),
        "in the golden file, not in Rust: {missing_here:?}"
    );
    assert!(
        missing_there.is_empty(),
        "in Rust, not in the golden file: {missing_there:?}"
    );
    let failures: Vec<String> = cases
        .iter()
        .filter_map(|(name, run)| {
            let got = run();
            let want = golden.get(name)?;
            let same = if name == "la.interp_norm" {
                // SciPy's is a few steps of randomised power iteration, good to about 1e-7
                close(want, &got, 1e-6, 1e-12)
            } else if ["sg.buttord", "sg.cheb1ord", "sg.cheb2ord", "sg.ellipord"]
                .iter()
                .any(|p| name.starts_with(p))
            {
                // the edge frequencies come from `fminbound` with its tolerance of 1e-5, so their last digits follow the rounding of the
                // platform's maths library
                close(want, &got, 1e-6, 1e-9)
            } else if name.starts_with("la.interp_") {
                // printed to ten digits on both sides: compare the numbers, not the last digit of the text
                close(want, &got, 1e-8, 1e-10)
            } else if name == "sp.y_itairy" {
                // SciPy sums asymptotic and power series that agree to about 1e-7
                close(want, &got, 1e-6, 1e-8)
            } else if name == "sp.y_noncinv" {
                // CDFLIB stops its searches at a relative 1e-5 or so; these solve to full precision
                close(want, &got, 1e-3, 1e-6)
            } else if name.starts_with("sp.y_") {
                // CDFLIB stops at a relative 1e-8; these solve to full precision
                close(want, &got, 1e-6, 1e-12)
            } else if name.starts_with("sp.q_") {
                // integrals by adaptive quadrature
                close(want, &got, 1e-7, 1e-9)
            } else if name == "sg.x_minphase_hilbert" {
                // the method takes the square root of a spectrum that is zero to rounding in the stopband, so its result follows the
                // rounding of the FFT
                close(want, &got, 1e-2, 1e-3)
            } else if name == "sp.x_zeros2" {
                // SciPy refines these zeros by Newton steps that stop at about 2e-8
                close(want, &got, 1e-7, 1e-9)
            } else if name == "sp.x_pbdn_pbwa" {
                // the Maclaurin series of W(a, x) cancels to about 1e-12 near |x| = 5 in both implementations
                close(want, &got, 1e-9, 1e-11)
            } else if name == "sp.x_ellip_harm" {
                // SciPy integrates the norms with nested quad at its default tolerance, about 1e-8
                close(want, &got, 1e-7, 1e-12)
            } else if name == "sp.x_poly" {
                // SciPy builds the coefficients from roots, so the zero ones carry rounding noise of the size of the largest
                close(want, &got, 1e-9, 1e-9)
            } else if name.starts_with("sp.x_") {
                close(want, &got, 1e-9, 1e-13)
            } else if name.starts_with("sp.") {
                close(want, &got, 1e-11, 0.0)
            } else if name == "gap.st_rv_continuous" {
                // SciPy integrates the density (quad) for the distribution function and moments and solves for the quantiles
                close(want, &got, 1e-7, 1e-9)
            } else if name == "gap.st_abs" {
                // SciPy integrates the moments and entropy of a transformed variable numerically
                close(want, &got, 1e-6, 1e-8)
            } else if name == "gap.sm_numinvpoly" || name == "gap.sm_fgi" {
                // numerical inversion good to the u-resolution (1e-12 in the distribution function), at the tails about 1e-10 in x
                close(want, &got, 1e-8, 1e-8)
            } else if name == "gap.op_broyden_krylov" {
                // the same root, reached by iterations that stop at `f_tol`
                close(want, &got, 1e-8, 1e-10)
            } else if name == "gap.it_ode_classes" {
                // the same steps; the values agree to the tolerances of the solver
                close(want, &got, 1e-6, 1e-8)
            } else if name.starts_with("gap.") {
                close(want, &got, 1e-9, 1e-12)
            } else if name.starts_with("st.t_boxcox") || name.starts_with("st.t_yeojohnson") {
                // the maximiser of a flat likelihood: the last digits of `lmbda` depend on the rounding of the objective
                close(want, &got, 1e-6, 1e-9)
            } else if name.starts_with("st.t_expectile") {
                // SciPy stops its root finder at about 1e-9
                close(want, &got, 1e-7, 1e-9)
            } else if name.starts_with("st.s_")
                && [
                    "cosine",
                    "anglit",
                    "semicircular",
                    "gompertz",
                    "fisk",
                    "burr",
                    "burr12",
                    "invweibull",
                    "halfcauchy",
                    "halflogistic",
                    "hypsecant",
                    "levy",
                    "invgauss",
                    "wald",
                    "exponpow",
                    "fatiguelife",
                    "foldnorm",
                    "dgamma",
                    "dweibull",
                    "loglaplace",
                    "truncexpon",
                    "gennorm",
                    "genpareto",
                    "powernorm",
                    "moyal",
                    "nakagami",
                    "mielke",
                    "recipinvgauss",
                    "genextreme",
                    "genextreme_neg",
                    "gengamma",
                    "gengamma_neg",
                    "exponweib",
                    "genlogistic",
                    "genhalflogistic",
                    "halfgennorm",
                    "loggamma",
                    "johnsonsu",
                    "johnsonsb",
                    "skewnorm",
                    "truncnorm",
                    "vonmises",
                    "wrapcauchy",
                    "rdist",
                    "loguniform",
                    "powerlognorm",
                    "exponnorm",
                    "bradford",
                    "gibrat",
                    "laplace_asymmetric",
                    "trapezoid",
                    "alpha",
                    "betaprime",
                    "levy_l",
                    "foldcauchy",
                    "skewcauchy",
                    "kappa3",
                    "truncpareto",
                    "truncweibull_min",
                    "genexpon",
                    "ncx2",
                    "rice",
                    "ncf",
                    "tukeylambda",
                    "argus",
                    "irwinhall",
                    "irwinhall_small",
                    "vonmises_line",
                    "kappa4",
                    "kappa4_b",
                    "kappa4_c",
                    "geninvgauss",
                    "geninvgauss_neg",
                    "rel_breitwigner",
                    "rel_breitwigner_small",
                    "pearson3",
                    "norminvgauss",
                    "crystalball",
                    "nct",
                    "kstwobign",
                ]
                .iter()
                .any(|l| {
                    name.strip_suffix("_ls")
                        .unwrap_or(name)
                        .ends_with(&format!("_{l}"))
                })
            {
                // SciPy integrates the density numerically for these (to about 1e-6), so the last digits are its own
                close(want, &got, 1e-5, 1e-8)
            } else if name == "ip.clough_tocher" {
                // SciPy stops its Gauss-Seidel gradient iteration at a tolerance of 1e-6; the minimiser is exact here
                close(want, &got, 2e-5, 2e-6)
            } else if name == "st.t_gof_p" {
                // Monte Carlo p-values from different random streams: within about 4 standard errors of 1999 draws
                close(want, &got, 0.0, 0.07)
            } else if name == "st.t_dunnett" {
                // SciPy: randomised quasi-Monte Carlo (about 1e-5) and a Brent search with tolerance 1e-3 for the interval
                close(want, &got, 3e-3, 2e-4)
            } else if name == "st.t_levy_stable" {
                // Nolan's integrals by QUADPACK in both; SciPy's far tails are only good to a few digits
                close(want, &got, 1e-6, 1e-10)
            } else if name == "st.t_exact_tables" {
                // SciPy maximises over the nuisance parameter with shgo on 32 Sobol points
                close(want, &got, 1e-6, 1e-9)
            } else if name == "st.t_fit" {
                // the optimum of a smooth likelihood: SciPy's polished differential evolution stops about 1e-6 from it
                close(want, &got, 1e-5, 1e-6)
            } else if name == "st.t_newdist" {
                // SciPy integrates the moments and entropies of derived variables numerically
                close(want, &got, 1e-6, 1e-8)
            } else if name.starts_with("st.c_gausshyper") {
                // SciPy inverts its numerically integrated distribution function, which leaves about 1e-7 in the quantiles
                close(want, &got, 1e-6, 1e-9)
            } else if name == "it.cubature" {
                // the error estimates are differences of nearly equal sums, so their rounding differs
                close(want, &got, 1e-5, 1e-13)
            } else if name == "sg.remez" {
                // the same discrete minimax optimum; SciPy stops its exchange at a relative ripple spread of 1e-6
                close(want, &got, 1e-6, 1e-8)
            } else if name == "sg.place_poles" {
                // the iteration is a fixed point of LAPACK factorisations; compare to the tolerance of its stopping rule
                close(want, &got, 1e-6, 1e-8)
            } else if name == "it.solve_bvp" {
                // the same collocation iteration with a dense LU in place of SuperLU
                close(want, &got, 1e-6, 1e-9)
            } else if name == "it.ode_solver" {
                // the LSODA entry is another algorithm that meets the same tolerance
                close(want, &got, 1e-5, 1e-8)
            } else if name == "sg.y_symiir2" {
                // SciPy cuts the boundary sums after a handful of terms when `precision` (1e-6, as `cspline2d` passes) is given, which
                // shifts the smoothed images by up to about 1e-2; these are summed in full
                close(want, &got, 2e-2, 2e-2)
            } else if name.starts_with("st.c_kstwo") {
                // the density is differentiated numerically here; SciPy's piecewise polynomials are exact
                close(want, &got, 1e-6, 1e-12)
            } else if name.starts_with("st.c_rdist") {
                // SciPy inverts the distribution function numerically, to about 1e-11
                close(want, &got, 1e-9, 1e-10)
            } else if name.starts_with("st.s_ksone") || name.starts_with("st.s_kstwo") {
                // SciPy integrates the moments numerically, to about 1e-4
                close(want, &got, 1e-3, 1e-6)
            } else if name.contains("nchypergeom_wallenius") {
                // SciPy integrates the mass function numerically (to about 1e-8), so tails below 1e-9 carry its absolute error
                // (log of 3e-10 differs in the second digit) and the moments agree to about 1e-5
                close(want, &got, 5e-3, 1e-9)
            } else if name.contains("nchypergeom_fisher") {
                // SciPy sums the mass function in a different order, and its moments carry rounding of about 1e-9
                close(want, &got, 1e-7, 1e-12)
            } else if name == "st.t_normmax" {
                // SciPy's Brent and bounded minimisers stop at about 1.5e-8
                close(want, &got, 1e-6, 1e-6)
            } else if name.starts_with("st.t_ansari") {
                // SciPy's exact counts (forced on a sample with ties) carry rounding of about 1e-8
                close(want, &got, 1e-7, 1e-10)
            } else if name.starts_with("st.c_norminvgauss") {
                // SciPy integrates the density numerically, to about 2e-7 in the far tail (checked against a 30-digit integral)
                close(want, &got, 1e-6, 1e-10)
            } else if name.starts_with("st.c_rice") {
                // SciPy's far-tail survival function is good to about 2e-7 (checked against a 40-digit integral)
                close(want, &got, 1e-6, 1e-10)
            } else if name.starts_with("st.m_")
                || name.starts_with("st.e_")
                || name.starts_with("st.de_")
            {
                // moments and entropies of some distributions are quadratures in SciPy
                close(want, &got, 1e-6, 1e-9)
            } else if [
                "st.", "ip.", "sg.", "sd.", "sc.", "nd.", "sx.", "rot.", "io.", "di.",
            ]
            .iter()
            .any(|p| name.starts_with(p))
            {
                close(want, &got, 1e-9, 1e-12)
            } else if name == "ip.splrep_repro"
                || name == "ip.univariate_spline"
                || name == "ip.splprep"
            {
                // FITPACK's Givens QR in SciPy against a dense SVD least squares here
                close(want, &got, 1e-6, 1e-9)
            } else if name == "op.global_min" {
                // the global minimum to the accuracy of SciPy's own stochastic and DIRECT searches
                close(want, &got, 1e-4, 1e-5)
            } else if name.starts_with("op.lsq_") {
                // iterations to the tolerances of MINPACK, against ours to tighter ones
                close(want, &got, 1e-5, 1e-7)
            } else if name == "op.cons_legacy" {
                // COBYLA stops at a trust radius of about 1e-4 from the optimum, SLSQP and TNC much closer
                close(want, &got, 1e-3, 1e-6)
            } else if name.starts_with("op.lbfgsb_") || name.starts_with("op.cons_") {
                // a different path to the same minimiser
                close(want, &got, 1e-4, 1e-6)
            } else if name.starts_with("op.") {
                close(want, &got, 1e-8, 1e-10)
            } else if name.starts_with("it.ivp_")
                && (name.contains("_BDF") || name.contains("_Radau"))
            {
                // the error estimates of the implicit methods are near rounding on smooth problems, so the steps differ in the last
                // digits of the step sizes; the counts of steps and evaluations are the same
                close(want, &got, 2e-3, 1e-6)
            } else if name.starts_with("it.ivp_") || name.starts_with("it.odeint_") {
                // the steps are the same; the values agree to the tolerances of the solver, not to the last digits
                close(want, &got, 1e-6, 1e-8)
            } else if name.starts_with("it.q_") {
                // adaptive quadrature and tail sums reach the same value by their own schedules
                close(want, &got, 1e-7, 1e-9)
            } else if name.starts_with("it.") {
                close(want, &got, 1e-9, 1e-13)
            } else if name.starts_with("ft.") {
                close(want, &got, 1e-10, 1e-13)
            } else {
                &got == want
            };
            (!same).then(|| format!("{name}: SciPy gives {want}, sci-rs gives {got}"))
        })
        .collect();
    assert!(
        failures.is_empty(),
        "{} of {} cases differ:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
}

/// Whether two printed results agree: the same structure, and numbers within the relative tolerance `rtol` (NaN equal to NaN, and
/// `-0.0` to `0.0`), or within the absolute tolerance `atol`.
pub fn close(want: &str, got: &str, rtol: f64, atol: f64) -> bool {
    let tokens = |s: &str| -> Vec<String> {
        s.split(|c: char| matches!(c, ',' | '(' | ')' | '[' | ']') || c.is_whitespace())
            .filter(|t| !t.is_empty())
            .map(ToString::to_string)
            .collect()
    };
    let (a, b) = (tokens(want), tokens(got));
    a.len() == b.len()
        && a.iter()
            .zip(&b)
            .all(|(x, y)| match (x.parse::<f64>(), y.parse::<f64>()) {
                (Ok(p), Ok(q)) => {
                    (p.is_nan() && q.is_nan())
                        || p == q
                        || (p - q).abs() <= atol + rtol * p.abs().max(q.abs())
                }
                _ => x == y,
            })
        && want
            .chars()
            .filter(|c| matches!(c, '(' | ')' | '[' | ']'))
            .count()
            == got
                .chars()
                .filter(|c| matches!(c, '(' | ')' | '[' | ']'))
                .count()
}
