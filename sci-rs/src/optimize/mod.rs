//! `scipy.optimize`: scalar root finding and minimisation, multivariate minimisation, least squares, linear programming.

mod constrained;
mod frontends;
mod function;
mod global;
mod linesearch;
mod lp;
mod lsq;
mod minimize;
mod scalar;

pub use constrained::{ConstrainedOptions, Constraint, ConstraintKind, minimize_constrained};
pub use frontends::{
    MinimizeMethod, RootMethod, ScalarMethod, minimize, minimize_scalar, minimize_with_constraints,
    root, root_scalar,
};
pub use global::{DeOptions, differential_evolution};
pub use lp::{
    LinearProgram, LinprogResult, isotonic_regression, linear_sum_assignment, linprog, rosen,
    rosen_der, rosen_hess,
};
pub use lsq::{
    CurveFit, JacobianFn, LsqLinear, LsqOptions, LsqResult, Residual, RootResult, curve_fit,
    fsolve, least_squares, leastsq, lsq_linear, nnls,
};
pub use minimize::{
    Bounds, DEFAULT_EPS, Gradient, GradientOptions, LbfgsbOptions, NelderMeadOptions,
    OptimizeResult, PowellOptions, bfgs, cg, lbfgsb, nelder_mead, powell,
};
pub use scalar::{
    Brack, Bracket, RootResults, ScalarMin, bisect, bracket, brent, brenth, brentq, fminbound,
    golden, newton, ridder,
};
