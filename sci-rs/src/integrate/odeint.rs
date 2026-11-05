//! `scipy.integrate.odeint`'s interface without LSODA's automatic stiffness switching: the solution at the requested times by
//! `DOP853` (non-stiff) or `Radau` (stiff), chosen by the caller. The values agree with SciPy's to the tolerances; the steps, which
//! LSODA chooses differently, do not.

use super::ivp::{IvpOptions, Method, solve_ivp};
use super::lanes::value_error;
use crate::Result;

/// Solves `y' = fun(y, t)` from `y0` at `t[0]`, returning the solution at every `t` (one row per time).
///
/// `stiff` picks `Radau` over `DOP853`. The defaults of `odeint` are `rtol = atol = 1.49012e-8`.
///
/// # Errors
/// `ValueError` for fewer than one time, times that are not monotonic, or a failed integration.
pub fn odeint(
    mut fun: impl FnMut(&[f64], f64) -> Vec<f64>,
    y0: &[f64],
    t: &[f64],
    rtol: f64,
    atol: f64,
    stiff: bool,
) -> Result<Vec<Vec<f64>>> {
    let Some((&first, rest)) = t.split_first() else {
        return Err(value_error("t must have at least one element"));
    };
    if rest.is_empty() {
        return Ok(vec![y0.to_vec()]);
    }
    let up = rest[0] >= first;
    if t.windows(2).any(|w| (w[1] >= w[0]) != up || w[1] == w[0]) {
        return Err(value_error(
            "The values in t must be monotonic and distinct",
        ));
    }
    let last = t[t.len() - 1];
    let options = IvpOptions {
        method: if stiff { Method::Radau } else { Method::Dop853 },
        t_eval: Some(t.to_vec()),
        rtol,
        atol,
        ..IvpOptions::default()
    };
    let r = solve_ivp(|time, y| fun(y, time), (first, last), y0, &options)?;
    if !r.success {
        return Err(value_error(r.message));
    }
    let n = y0.len();
    let nt = r.t.len();
    let data = r.y.to_vec();
    Ok((0..nt)
        .map(|j| (0..n).map(|i| data[i * nt + j]).collect())
        .collect())
}
