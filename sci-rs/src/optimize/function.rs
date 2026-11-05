//! The scalar objective with the caching and evaluation counts of SciPy's `ScalarFunction`, and its finite-difference gradient.

/// The objective and its gradient at a point.
pub(super) trait Objective {
    /// The value at `x`.
    fn fun(&mut self, x: &[f64]) -> f64;
    /// The gradient at `x`.
    fn grad(&mut self, x: &[f64]) -> Vec<f64>;
}

type Fun<'a> = &'a mut dyn FnMut(&[f64]) -> f64;
type Jac<'b> = Option<&'b mut dyn FnMut(&[f64]) -> Vec<f64>>;

/// A function with an optional analytic gradient; without one the gradient is the forward difference with absolute step `eps`.
pub(super) struct ScalarFunction<'a, 'b> {
    fun: Fun<'a>,
    jac: Jac<'b>,
    eps: f64,
    x: Vec<f64>,
    f: Option<f64>,
    g: Option<Vec<f64>>,
    /// Calls of the function (the finite-difference ones included).
    pub nfev: usize,
    /// Evaluations of the gradient.
    pub ngev: usize,
}

impl<'a, 'b> ScalarFunction<'a, 'b> {
    /// Evaluates the function and gradient at `x0`, as SciPy's constructor does.
    pub fn new(fun: Fun<'a>, jac: Jac<'b>, eps: f64, x0: &[f64]) -> Self {
        let mut s = Self {
            fun,
            jac,
            eps,
            x: x0.to_vec(),
            f: None,
            g: None,
            nfev: 0,
            ngev: 0,
        };
        s.update_fun();
        s.update_grad();
        s
    }

    fn set_x(&mut self, x: &[f64]) {
        if self.x != x {
            self.x = x.to_vec();
            self.f = None;
            self.g = None;
        }
    }

    fn call(&mut self, x: &[f64]) -> f64 {
        self.nfev += 1;
        (self.fun)(x)
    }

    fn update_fun(&mut self) {
        if self.f.is_none() {
            let x = self.x.clone();
            self.f = Some(self.call(&x));
        }
    }

    fn update_grad(&mut self) {
        if self.g.is_some() {
            return;
        }
        self.update_fun();
        let x = self.x.clone();
        let g = if let Some(j) = self.jac.as_mut() {
            j(&x)
        } else {
            let f0 = self.f.unwrap_or(f64::NAN);
            let mut g = Vec::with_capacity(x.len());
            for i in 0..x.len() {
                let mut xh = x.clone();
                let h = self.eps;
                xh[i] = x[i] + h;
                let dx = xh[i] - x[i];
                let fh = self.call(&xh);
                g.push((fh - f0) / dx);
            }
            g
        };
        self.ngev += 1;
        self.g = Some(g);
    }
}

impl Objective for ScalarFunction<'_, '_> {
    fn fun(&mut self, x: &[f64]) -> f64 {
        self.set_x(x);
        self.update_fun();
        self.f.unwrap_or(f64::NAN)
    }

    fn grad(&mut self, x: &[f64]) -> Vec<f64> {
        self.set_x(x);
        self.update_grad();
        self.g.clone().unwrap_or_default()
    }
}
