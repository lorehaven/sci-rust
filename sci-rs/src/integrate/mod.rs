//! `scipy.integrate`: adaptive quadrature (QUADPACK's `qags` and `qagi`), integration of sampled data, and ordinary differential
//! equations.

mod bvp;
mod cubature;
mod dop853_coefficients;
mod extras;
mod gk_nodes;
mod ivp;
mod lanes;
mod lebedev_data;
mod ode;
mod odeint;
mod quad;
mod quadrature;
mod stiff;

pub use bvp::{BvpBc, BvpFun, BvpOptions, BvpResult, BvpSolution, Mat, solve_bvp};
pub use cubature::{
    CubatureResult, CubatureRule, LEBEDEV_ORDERS, QmcQuadResult, cubature, lebedev_rule, qmc_quad,
};
pub use extras::{TanhSinh, newton_cotes, nsum, quad_vec, tanhsinh};
pub use ivp::{
    DenseOutput, IvpOptions, Lsoda, Method, OdeResult, OdeSolution, OdeSolver, SolverStatus,
    solve_ivp,
};
pub use ode::{ComplexOde, Integrator, Ode};
pub use odeint::odeint;
pub use quad::{QuadResult, dblquad, nquad, quad, quad_with, tplquad};
pub use quadrature::{
    Spacing, cumulative_simpson, cumulative_trapezoid, fixed_quad, romb, simpson, trapezoid,
};
