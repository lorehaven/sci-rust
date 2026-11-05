//! `scipy.integrate.ode` and `complex_ode`: the object interface to the integrators.
//!
//! Each call of `integrate` restarts the underlying method from the current state, so the step sequence (and with it the last
//! digits of the result) differs from SciPy's, which carries the integrator's internal state from call to call; the answers agree
//! to within the requested tolerances. `dopri5` and `dop853` map to `RK45` and `DOP853`; `vode`, `zvode` and `lsoda` map to the
//! implicit BDF method.

use num_core::Complex;

use super::ivp::{IvpOptions, Method, solve_ivp};
use crate::{ErrorKind, NumError, Result};

/// The integrators named by SciPy's `ode.set_integrator`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Integrator {
    /// `'vode'` (Adams or BDF), run as BDF.
    Vode,
    /// `'zvode'`, the complex `vode`, run as BDF.
    Zvode,
    /// `'lsoda'`, run as BDF.
    Lsoda,
    /// `'dopri5'`: Dormand-Prince 5(4).
    Dopri5,
    /// `'dop853'`: Dormand-Prince 8(5, 3).
    Dop853,
}

impl Integrator {
    fn method(self) -> Method {
        match self {
            Self::Vode | Self::Zvode | Self::Lsoda => Method::Bdf,
            Self::Dopri5 => Method::Rk45,
            Self::Dop853 => Method::Dop853,
        }
    }

    /// The integrator called `name` in SciPy.
    ///
    /// # Errors
    /// `ValueError` for an unknown name.
    pub fn from_name(name: &str) -> Result<Self> {
        Ok(match name {
            "vode" => Self::Vode,
            "zvode" => Self::Zvode,
            "lsoda" => Self::Lsoda,
            "dopri5" => Self::Dopri5,
            "dop853" => Self::Dop853,
            _ => {
                return Err(NumError::new(
                    ErrorKind::Value,
                    format!("No integrator name match with {name:?} or is not available."),
                ));
            }
        })
    }
}

type Rhs = Box<dyn FnMut(f64, &[f64]) -> Vec<f64>>;

/// `scipy.integrate.ode(f)`: a real ODE `dy/dt = f(t, y)` integrated step by step on request.
pub struct Ode {
    f: Rhs,
    integrator: Integrator,
    rtol: f64,
    atol: f64,
    t: f64,
    y: Vec<f64>,
    initialised: bool,
    ok: bool,
}

impl Ode {
    /// An ODE with right-hand side `f` (default integrator `vode`, `rtol = 1e-6`, `atol = 1e-12`).
    pub fn new(f: impl FnMut(f64, &[f64]) -> Vec<f64> + 'static) -> Self {
        Self {
            f: Box::new(f),
            integrator: Integrator::Vode,
            rtol: 1e-6,
            atol: 1e-12,
            t: 0.0,
            y: Vec::new(),
            initialised: false,
            ok: true,
        }
    }

    /// `set_integrator(name, rtol=, atol=)`.
    #[must_use]
    pub fn set_integrator(mut self, integrator: Integrator, rtol: f64, atol: f64) -> Self {
        self.integrator = integrator;
        self.rtol = rtol;
        self.atol = atol;
        self
    }

    /// `set_initial_value(y, t)`.
    #[must_use]
    pub fn set_initial_value(mut self, y: &[f64], t: f64) -> Self {
        self.y = y.to_vec();
        self.t = t;
        self.initialised = true;
        self.ok = true;
        self
    }

    /// The current time.
    #[must_use]
    pub fn t(&self) -> f64 {
        self.t
    }

    /// The current solution.
    #[must_use]
    pub fn y(&self) -> &[f64] {
        &self.y
    }

    /// Whether the last `integrate` succeeded.
    #[must_use]
    pub fn successful(&self) -> bool {
        self.ok
    }

    /// `integrate(t)`: advances the solution to `t` and returns it.
    ///
    /// # Errors
    /// `ValueError` if no initial value was set or the integration fails.
    pub fn integrate(&mut self, t: f64) -> Result<Vec<f64>> {
        if !self.initialised {
            return Err(NumError::new(
                ErrorKind::Value,
                "initial value has not been set".to_string(),
            ));
        }
        if t == self.t {
            return Ok(self.y.clone());
        }
        let opts = IvpOptions {
            method: self.integrator.method(),
            t_eval: Some(vec![t]),
            rtol: self.rtol,
            atol: self.atol,
            ..IvpOptions::default()
        };
        let f = &mut self.f;
        let res = solve_ivp(|tt, yy| f(tt, yy), (self.t, t), &self.y, &opts)?;
        self.ok = res.success;
        if !res.success {
            return Err(NumError::new(ErrorKind::Value, res.message));
        }
        let n = self.y.len();
        let cols = res.t.len();
        self.y = (0..n)
            .map(|i| res.y.to_vec()[i * cols + cols - 1])
            .collect();
        self.t = t;
        Ok(self.y.clone())
    }
}

type ComplexRhs = Box<dyn FnMut(f64, &[Complex<f64>]) -> Vec<Complex<f64>>>;

/// `scipy.integrate.complex_ode(f)`: a complex ODE, integrated as the real system of real and imaginary parts.
pub struct ComplexOde {
    f: ComplexRhs,
    integrator: Integrator,
    rtol: f64,
    atol: f64,
    t: f64,
    y: Vec<Complex<f64>>,
    initialised: bool,
}

impl ComplexOde {
    /// A complex ODE with right-hand side `f`.
    pub fn new(f: impl FnMut(f64, &[Complex<f64>]) -> Vec<Complex<f64>> + 'static) -> Self {
        Self {
            f: Box::new(f),
            integrator: Integrator::Vode,
            rtol: 1e-6,
            atol: 1e-12,
            t: 0.0,
            y: Vec::new(),
            initialised: false,
        }
    }

    /// `set_integrator(name, rtol=, atol=)`.
    #[must_use]
    pub fn set_integrator(mut self, integrator: Integrator, rtol: f64, atol: f64) -> Self {
        self.integrator = integrator;
        self.rtol = rtol;
        self.atol = atol;
        self
    }

    /// `set_initial_value(y, t)`.
    #[must_use]
    pub fn set_initial_value(mut self, y: &[Complex<f64>], t: f64) -> Self {
        self.y = y.to_vec();
        self.t = t;
        self.initialised = true;
        self
    }

    /// The current time.
    #[must_use]
    pub fn t(&self) -> f64 {
        self.t
    }

    /// `integrate(t)`: advances the solution to `t` and returns it.
    ///
    /// # Errors
    /// As [`Ode::integrate`].
    pub fn integrate(&mut self, t: f64) -> Result<Vec<Complex<f64>>> {
        if !self.initialised {
            return Err(NumError::new(
                ErrorKind::Value,
                "initial value has not been set".to_string(),
            ));
        }
        let n = self.y.len();
        let flat: Vec<f64> = self.y.iter().flat_map(|c| [c.re, c.im]).collect();
        let mut f = std::mem::replace(&mut self.f, Box::new(|_, _| Vec::new()));
        let rhs = move |tt: f64, yy: &[f64]| -> Vec<f64> {
            let z: Vec<Complex<f64>> = (0..n)
                .map(|i| Complex::new(yy[2 * i], yy[2 * i + 1]))
                .collect();
            f(tt, &z).iter().flat_map(|c| [c.re, c.im]).collect()
        };
        // the closure owns `f`, so run the real solver through a temporary `Ode` and take the function back afterwards
        let shared = std::rc::Rc::new(std::cell::RefCell::new(rhs));
        let handle = shared.clone();
        let mut real = Ode::new(move |tt, yy| (handle.borrow_mut())(tt, yy))
            .set_integrator(self.integrator, self.rtol, self.atol)
            .set_initial_value(&flat, self.t);
        let out = real.integrate(t);
        drop(real);
        let out = out?;
        self.t = t;
        self.y = (0..n)
            .map(|i| Complex::new(out[2 * i], out[2 * i + 1]))
            .collect();
        // the right-hand side was moved into the closure; restore a wrapper that forwards to it
        self.f = Box::new(move |tt, yy| {
            let flat: Vec<f64> = yy.iter().flat_map(|c| [c.re, c.im]).collect();
            let r = (shared.borrow_mut())(tt, &flat);
            (0..r.len() / 2)
                .map(|i| Complex::new(r[2 * i], r[2 * i + 1]))
                .collect()
        });
        Ok(self.y.clone())
    }
}

impl std::fmt::Debug for Ode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Ode")
            .field("integrator", &self.integrator)
            .field("t", &self.t)
            .field("y", &self.y)
            .finish_non_exhaustive()
    }
}

impl std::fmt::Debug for ComplexOde {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ComplexOde")
            .field("integrator", &self.integrator)
            .field("t", &self.t)
            .field("y", &self.y)
            .finish_non_exhaustive()
    }
}
