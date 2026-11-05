//! `scipy.integrate`: adaptive quadrature (QUADPACK's `qags` and `qagi`), integration of sampled data, and ordinary differential
//! equations.

mod dop853_coefficients;
mod gk_nodes;
mod ivp;
mod lanes;
mod odeint;
mod quad;
mod quadrature;
mod stiff;

pub use ivp::{IvpOptions, Method, OdeResult, solve_ivp};
pub use odeint::odeint;
pub use quad::{QuadResult, dblquad, nquad, quad, quad_with, tplquad};
pub use quadrature::{
    Spacing, cumulative_simpson, cumulative_trapezoid, fixed_quad, romb, simpson, trapezoid,
};
