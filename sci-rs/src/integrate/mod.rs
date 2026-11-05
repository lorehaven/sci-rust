//! `scipy.integrate`: adaptive quadrature (QUADPACK's `qags` and `qagi`), integration of sampled data, and ordinary differential
//! equations.

mod dop853_coefficients;
mod extras;
mod gk_nodes;
mod ivp;
mod lanes;
mod ode;
mod odeint;
mod quad;
mod quadrature;
mod stiff;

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
