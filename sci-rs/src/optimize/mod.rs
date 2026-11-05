//! `scipy.optimize`: scalar root finding and minimisation, multivariate minimisation, least squares, linear programming.

mod classes;
mod constrained;
pub mod elementwise;
mod frontends;
mod function;
mod global;
mod globalopt;
mod legacy;
mod linesearch;
mod linesearch_armijo;
mod lp;
mod lsq;
mod minimize;
mod nonlin;
mod qap;
mod scalar;

pub use classes::{
    ApproxType, Bfgs, ConstraintFunction, HessianUpdateStrategy, InverseJacobian, Jacobian,
    LbfgsInvHessProduct, LinearConstraint, NonlinearConstraint, Sr1,
};
pub use constrained::{ConstrainedOptions, Constraint, ConstraintKind, minimize_constrained};
pub use frontends::{
    MinimizeMethod, RootMethod, ScalarMethod, minimize, minimize_scalar, minimize_with_constraints,
    root, root_scalar,
};
pub use global::{DeOptions, differential_evolution};
pub use globalopt::{BasinhoppingOptions, ShgoResult, basinhopping, direct, dual_annealing, shgo};
pub use legacy::{
    APPROX_EPSILON, BruteResult, FixedPointMethod, LineSearchResult, ScalarConstraint,
    approx_fprime, brute, check_grad, fixed_point, fmin, fmin_bfgs, fmin_cg, fmin_cobyla,
    fmin_l_bfgs_b, fmin_ncg, fmin_powell, fmin_slsqp, fmin_tnc, line_search, rosen_hess_prod,
};
pub use lp::{
    LinearProgram, LinprogResult, MilpResult, isotonic_regression, linear_sum_assignment, linprog,
    milp, rosen, rosen_der, rosen_hess,
};
pub use lsq::{
    CurveFit, JacobianFn, LsqLinear, LsqOptions, LsqResult, Residual, RootResult, curve_fit,
    fsolve, least_squares, leastsq, lsq_linear, nnls,
};
pub use minimize::{
    Bounds, DEFAULT_EPS, Gradient, GradientOptions, LbfgsbOptions, NelderMeadOptions,
    OptimizeResult, PowellOptions, bfgs, cg, lbfgsb, nelder_mead, powell,
};
pub use nonlin::{
    NonlinMethod, NonlinOptions, anderson, broyden1, broyden2, diagbroyden, excitingmixing,
    linearmixing, newton_krylov, nonlin_solve,
};
pub use qap::{QapMethod, QapOptions, QapResult, QapStart, quadratic_assignment};
pub use scalar::{
    Brack, Bracket, RootResults, ScalarMin, bisect, bracket, brent, brenth, brentq, fminbound,
    golden, newton, ridder, toms748,
};
