//! `scipy.integrate.solve_ivp` with the explicit Runge-Kutta methods `RK23`, `RK45` and `DOP853`, step for step as SciPy takes
//! them (the same step-size control, the same dense output for `t_eval`).

use num_rs::ndarray::NdArray;

use super::dop853_coefficients as dop;
use super::lanes::value_error;
use super::stiff::{Bdf, Radau};
use crate::Result;

const SAFETY: f64 = 0.9;
const MIN_FACTOR: f64 = 0.2;
const MAX_FACTOR: f64 = 10.0;

/// An explicit Runge-Kutta method.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    /// Bogacki-Shampine, order 3(2).
    Rk23,
    /// Dormand-Prince, order 5(4): the default.
    Rk45,
    /// Dormand-Prince, order 8 (5, 3).
    Dop853,
    /// Radau IIA of order 5, for stiff problems.
    Radau,
    /// Variable-order backward differentiation formulas, for stiff problems.
    Bdf,
}

/// The options of [`solve_ivp`].
#[derive(Clone, Debug)]
pub struct IvpOptions {
    /// The method.
    pub method: Method,
    /// The times at which the solution is wanted (sorted, within the span); `None` for every step.
    pub t_eval: Option<Vec<f64>>,
    /// Relative tolerance (`1e-3`).
    pub rtol: f64,
    /// Absolute tolerance (`1e-6`).
    pub atol: f64,
    /// The size of the first step; `None` to choose it.
    pub first_step: Option<f64>,
    /// The largest step (`inf`).
    pub max_step: f64,
    /// Whether to build a continuous solution (`dense_output`, off by default).
    pub dense_output: bool,
}

impl Default for IvpOptions {
    fn default() -> Self {
        Self {
            method: Method::Rk45,
            t_eval: None,
            rtol: 1e-3,
            atol: 1e-6,
            first_step: None,
            max_step: f64::INFINITY,
            dense_output: false,
        }
    }
}

/// The result of [`solve_ivp`].
#[derive(Clone, Debug)]
pub struct OdeResult {
    /// The times.
    pub t: Vec<f64>,
    /// The solution, shape `(n, len(t))`.
    pub y: NdArray<f64>,
    /// The number of evaluations of the right-hand side.
    pub nfev: usize,
    /// 0 when the end of the span was reached, -1 when the step size became too small.
    pub status: i32,
    /// Describes the status.
    pub message: String,
    /// Whether the integration succeeded.
    pub success: bool,
    /// The continuous solution, when `dense_output` was requested.
    pub sol: Option<OdeSolution>,
}

/// The coefficients of a method.
struct Tableau {
    a: Vec<Vec<f64>>,
    b: Vec<f64>,
    c: Vec<f64>,
    n_stages: usize,
    error_order: usize,
}

fn rk23() -> (Tableau, Vec<f64>, Vec<Vec<f64>>) {
    let t = Tableau {
        a: vec![vec![0.0; 3], vec![0.5, 0.0, 0.0], vec![0.0, 0.75, 0.0]],
        b: vec![2.0 / 9.0, 1.0 / 3.0, 4.0 / 9.0],
        c: vec![0.0, 0.5, 0.75],
        n_stages: 3,
        error_order: 2,
    };
    let e = vec![5.0 / 72.0, -1.0 / 12.0, -1.0 / 9.0, 1.0 / 8.0];
    let p = vec![
        vec![1.0, -4.0 / 3.0, 5.0 / 9.0],
        vec![0.0, 1.0, -2.0 / 3.0],
        vec![0.0, 4.0 / 3.0, -8.0 / 9.0],
        vec![0.0, -1.0, 1.0],
    ];
    (t, e, p)
}

fn rk45() -> (Tableau, Vec<f64>, Vec<Vec<f64>>) {
    let t = Tableau {
        a: vec![
            vec![0.0; 5],
            vec![1.0 / 5.0, 0.0, 0.0, 0.0, 0.0],
            vec![3.0 / 40.0, 9.0 / 40.0, 0.0, 0.0, 0.0],
            vec![44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0, 0.0, 0.0],
            vec![
                19372.0 / 6561.0,
                -25360.0 / 2187.0,
                64448.0 / 6561.0,
                -212.0 / 729.0,
                0.0,
            ],
            vec![
                9017.0 / 3168.0,
                -355.0 / 33.0,
                46732.0 / 5247.0,
                49.0 / 176.0,
                -5103.0 / 18656.0,
            ],
        ],
        b: vec![
            35.0 / 384.0,
            0.0,
            500.0 / 1113.0,
            125.0 / 192.0,
            -2187.0 / 6784.0,
            11.0 / 84.0,
        ],
        c: vec![0.0, 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0],
        n_stages: 6,
        error_order: 4,
    };
    let e = vec![
        -71.0 / 57600.0,
        0.0,
        71.0 / 16695.0,
        -71.0 / 1920.0,
        17253.0 / 339_200.0,
        -22.0 / 525.0,
        1.0 / 40.0,
    ];
    let p = vec![
        vec![
            1.0,
            -8_048_581_381.0 / 2_820_520_608.0,
            8_663_915_743.0 / 2_820_520_608.0,
            -12_715_105_075.0 / 11_282_082_432.0,
        ],
        vec![0.0; 4],
        vec![
            0.0,
            131_558_114_200.0 / 32_700_410_799.0,
            -68_118_460_800.0 / 10_900_136_933.0,
            87_487_479_700.0 / 32_700_410_799.0,
        ],
        vec![
            0.0,
            -1_754_552_775.0 / 470_086_768.0,
            14_199_869_525.0 / 1_410_260_304.0,
            -10_690_763_975.0 / 1_880_347_072.0,
        ],
        vec![
            0.0,
            127_303_824_393.0 / 49_829_197_408.0,
            -318_862_633_887.0 / 49_829_197_408.0,
            701_980_252_875.0 / 199_316_789_632.0,
        ],
        vec![
            0.0,
            -282_668_133.0 / 205_662_961.0,
            2_019_193_451.0 / 616_988_883.0,
            -1_453_857_185.0 / 822_651_844.0,
        ],
        vec![
            0.0,
            40_617_522.0 / 29_380_423.0,
            -110_615_467.0 / 29_380_423.0,
            69_997_945.0 / 29_380_423.0,
        ],
    ];
    (t, e, p)
}

fn dop853_tableau() -> Tableau {
    let n = dop::N_STAGES;
    let a = (0..n)
        .map(|i| (0..n).map(|j| dop::A[i * 16 + j]).collect())
        .collect();
    Tableau {
        a,
        b: dop::B.to_vec(),
        c: dop::C[..n].to_vec(),
        n_stages: n,
        error_order: 7,
    }
}

pub(super) fn rms(x: &[f64]) -> f64 {
    (x.iter().map(|v| v * v).sum::<f64>()).sqrt() / (x.len() as f64).sqrt()
}

/// The next representable number after `x` in the direction of `toward`.
pub(super) fn next_after(x: f64, toward: f64) -> f64 {
    if x.is_nan() || toward.is_nan() {
        return f64::NAN;
    }
    if x == toward {
        return toward;
    }
    if x == 0.0 {
        let tiny = f64::from_bits(1);
        return if toward > 0.0 { tiny } else { -tiny };
    }
    let bits = x.to_bits();
    let up = (toward > x) == (x > 0.0);
    f64::from_bits(if up { bits + 1 } else { bits - 1 })
}

/// The part of a solver that the driver needs.
pub(super) trait Stepper {
    fn step(&mut self);
    fn failed(&self) -> bool;
    fn running(&self) -> bool;
    fn t(&self) -> f64;
    fn y(&self) -> Vec<f64>;
    fn direction(&self) -> f64;
    fn nfev(&self) -> usize;
    fn dense_output(&mut self) -> Dense;
}

/// A local interpolant over the last step.
#[derive(Clone)]
pub(super) enum Dense {
    Radau {
        t_old: f64,
        h: f64,
        q: Vec<[f64; 3]>,
        y_old: Vec<f64>,
    },
    Bdf {
        t_shift: Vec<f64>,
        denom: Vec<f64>,
        d: Vec<Vec<f64>>,
    },
    Rk {
        t_old: f64,
        h: f64,
        q: Vec<Vec<f64>>,
        y_old: Vec<f64>,
    },
    Dop {
        t_old: f64,
        h: f64,
        f: Vec<Vec<f64>>,
        y_old: Vec<f64>,
    },
}

impl Dense {
    pub(super) fn eval(&self, t: f64) -> Vec<f64> {
        match self {
            Dense::Radau { t_old, h, q, y_old } => {
                let x = (t - t_old) / h;
                let p = [x, x * x, x * x * x];
                (0..y_old.len())
                    .map(|i| q[i].iter().zip(&p).map(|(a, b)| a * b).sum::<f64>() + y_old[i])
                    .collect()
            }
            Dense::Bdf { t_shift, denom, d } => {
                let mut p = Vec::with_capacity(t_shift.len());
                let mut acc = 1.0;
                for (ts, dn) in t_shift.iter().zip(denom) {
                    acc *= (t - ts) / dn;
                    p.push(acc);
                }
                (0..d[0].len())
                    .map(|m| (1..d.len()).map(|k| d[k][m] * p[k - 1]).sum::<f64>() + d[0][m])
                    .collect()
            }
            Dense::Rk { t_old, h, q, y_old } => {
                let x = (t - t_old) / h;
                let order = q[0].len();
                let mut p = vec![x; order];
                for i in 1..order {
                    p[i] = p[i - 1] * x;
                }
                (0..y_old.len())
                    .map(|i| h * q[i].iter().zip(&p).map(|(a, b)| a * b).sum::<f64>() + y_old[i])
                    .collect()
            }
            Dense::Dop { t_old, h, f, y_old } => {
                let x = (t - t_old) / h;
                let mut y = vec![0.0; y_old.len()];
                for (i, row) in f.iter().rev().enumerate() {
                    for (yv, fv) in y.iter_mut().zip(row) {
                        *yv += fv;
                        if i % 2 == 0 {
                            *yv *= x;
                        } else {
                            *yv *= 1.0 - x;
                        }
                    }
                }
                y.iter().zip(y_old).map(|(a, b)| a + b).collect()
            }
        }
    }
}

struct Solver<'f> {
    fun: super::stiff::Fun<'f>,
    method: Method,
    tab: Tableau,
    e: Vec<f64>,
    p: Vec<Vec<f64>>,
    t: f64,
    t_old: f64,
    y: Vec<f64>,
    y_old: Vec<f64>,
    t_bound: f64,
    direction: f64,
    f: Vec<f64>,
    k: Vec<Vec<f64>>,
    h_abs: f64,
    h_previous: f64,
    max_step: f64,
    rtol: f64,
    atol: f64,
    nfev: usize,
    running: bool,
    failed: bool,
    n: usize,
}

impl Solver<'_> {
    fn call(&mut self, t: f64, y: &[f64]) -> Vec<f64> {
        self.nfev += 1;
        (self.fun)(t, y)
    }

    fn select_initial_step(&mut self) -> f64 {
        let n = self.n;
        if n == 0 {
            return f64::INFINITY;
        }
        let interval = (self.t_bound - self.t).abs();
        if interval == 0.0 {
            return 0.0;
        }
        let scale: Vec<f64> = self
            .y
            .iter()
            .map(|v| self.atol + v.abs() * self.rtol)
            .collect();
        let d0 = rms(&self
            .y
            .iter()
            .zip(&scale)
            .map(|(a, b)| a / b)
            .collect::<Vec<_>>());
        let d1 = rms(&self
            .f
            .iter()
            .zip(&scale)
            .map(|(a, b)| a / b)
            .collect::<Vec<_>>());
        let h0 = if d0 < 1e-5 || d1 < 1e-5 {
            1e-6
        } else {
            0.01 * d0 / d1
        };
        let h0 = h0.min(interval);
        let y1: Vec<f64> = self
            .y
            .iter()
            .zip(&self.f)
            .map(|(y, f)| y + h0 * self.direction * f)
            .collect();
        let f1 = {
            let t = self.t + h0 * self.direction;
            self.call(t, &y1)
        };
        let d2 = rms(&f1
            .iter()
            .zip(&self.f)
            .zip(&scale)
            .map(|((a, b), s)| (a - b) / s)
            .collect::<Vec<_>>())
            / h0;
        let h1 = if d1 <= 1e-15 && d2 <= 1e-15 {
            1e-6_f64.max(h0 * 1e-3)
        } else {
            (0.01 / d1.max(d2)).powf(1.0 / (self.tab.error_order as f64 + 1.0))
        };
        (100.0 * h0).min(h1).min(interval).min(self.max_step)
    }

    /// One Runge-Kutta step from `(t, y)` of size `h`; fills `k`.
    fn rk_step(&mut self, t: f64, h: f64) -> (Vec<f64>, Vec<f64>) {
        let s_max = self.tab.n_stages;
        self.k[0].clone_from(&self.f);
        let y = self.y.clone();
        for s in 1..s_max {
            let dy: Vec<f64> = (0..self.n)
                .map(|i| (0..s).map(|j| self.k[j][i] * self.tab.a[s][j]).sum::<f64>() * h)
                .collect();
            let ys: Vec<f64> = y.iter().zip(&dy).map(|(a, b)| a + b).collect();
            let ts = t + self.tab.c[s] * h;
            self.k[s] = self.call(ts, &ys);
        }
        let y_new: Vec<f64> = (0..self.n)
            .map(|i| {
                y[i] + h
                    * (0..s_max)
                        .map(|j| self.k[j][i] * self.tab.b[j])
                        .sum::<f64>()
            })
            .collect();
        let f_new = self.call(t + h, &y_new);
        self.k[s_max].clone_from(&f_new);
        (y_new, f_new)
    }

    fn error_norm(&self, h: f64, scale: &[f64]) -> f64 {
        let n = self.n;
        if self.method == Method::Dop853 {
            let err = |coef: &[f64]| -> Vec<f64> {
                (0..n)
                    .map(|i| {
                        coef.iter()
                            .enumerate()
                            .map(|(j, c)| self.k[j][i] * c)
                            .sum::<f64>()
                            / scale[i]
                    })
                    .collect()
            };
            let e5 = err(&dop::E5);
            let e3 = err(&dop::E3);
            let n5: f64 = e5.iter().map(|v| v * v).sum::<f64>();
            let n3: f64 = e3.iter().map(|v| v * v).sum::<f64>();
            // np.linalg.norm(...)**2 is the sum of squares of the scaled estimates
            if n5 == 0.0 && n3 == 0.0 {
                return 0.0;
            }
            let denom = n5 + 0.01 * n3;
            return h.abs() * n5 / (denom * n as f64).sqrt();
        }
        let err: Vec<f64> = (0..n)
            .map(|i| {
                (self
                    .e
                    .iter()
                    .enumerate()
                    .map(|(j, c)| self.k[j][i] * c)
                    .sum::<f64>()
                    * h)
                    / scale[i]
            })
            .collect();
        rms(&err)
    }

    /// `_step_impl`: returns false when the step became too small.
    fn step_impl(&mut self) -> bool {
        let t = self.t;
        let y = self.y.clone();
        let min_step = 10.0 * (next_after(t, self.direction * f64::INFINITY) - t).abs();
        let mut h_abs = if self.h_abs > self.max_step {
            self.max_step
        } else if self.h_abs < min_step {
            min_step
        } else {
            self.h_abs
        };
        let mut rejected = false;
        let exponent = -1.0 / (self.tab.error_order as f64 + 1.0);
        loop {
            if h_abs < min_step {
                return false;
            }
            let mut h = h_abs * self.direction;
            let mut t_new = t + h;
            if self.direction * (t_new - self.t_bound) > 0.0 {
                t_new = self.t_bound;
            }
            h = t_new - t;
            h_abs = h.abs();
            let (y_new, f_new) = self.rk_step(t, h);
            let scale: Vec<f64> = y
                .iter()
                .zip(&y_new)
                .map(|(a, b)| self.atol + a.abs().max(b.abs()) * self.rtol)
                .collect();
            let error_norm = self.error_norm(h, &scale);
            if error_norm < 1.0 {
                let mut factor = if error_norm == 0.0 {
                    MAX_FACTOR
                } else {
                    MAX_FACTOR.min(SAFETY * error_norm.powf(exponent))
                };
                if rejected {
                    factor = factor.min(1.0);
                }
                h_abs *= factor;
                self.h_previous = h;
                self.y_old = y;
                self.t = t_new;
                self.y = y_new;
                self.h_abs = h_abs;
                self.f = f_new;
                return true;
            }
            h_abs *= MIN_FACTOR.max(SAFETY * error_norm.powf(exponent));
            rejected = true;
        }
    }

    fn step(&mut self) {
        if self.n == 0 || self.t == self.t_bound {
            self.t_old = self.t;
            self.t = self.t_bound;
            self.running = false;
            return;
        }
        let t = self.t;
        if self.step_impl() {
            self.t_old = t;
            if self.direction * (self.t - self.t_bound) >= 0.0 {
                self.running = false;
            }
        } else {
            self.running = false;
            self.failed = true;
        }
    }

    fn dense_output(&mut self) -> Dense {
        let n = self.n;
        if self.method == Method::Dop853 {
            let h = self.h_previous;
            let n_stages = self.tab.n_stages;
            for s in n_stages + 1..dop::N_STAGES_EXTENDED {
                let row = s * 16;
                let dy: Vec<f64> = (0..n)
                    .map(|i| {
                        (0..s)
                            .map(|j| self.k_at(j, i) * dop::A[row + j])
                            .sum::<f64>()
                            * h
                    })
                    .collect();
                let ys: Vec<f64> = self.y_old.iter().zip(&dy).map(|(a, b)| a + b).collect();
                let ts = self.t_old + dop::C[s] * h;
                let kv = self.call(ts, &ys);
                if self.k.len() <= s {
                    self.k.resize(s + 1, Vec::new());
                }
                self.k[s] = kv;
            }
            let delta: Vec<f64> = self.y.iter().zip(&self.y_old).map(|(a, b)| a - b).collect();
            let f_old = self.k[0].clone();
            let mut f = vec![Vec::new(); dop::INTERPOLATOR_POWER];
            f[0] = delta.clone();
            f[1] = (0..n).map(|i| h * f_old[i] - delta[i]).collect();
            f[2] = (0..n)
                .map(|i| 2.0 * delta[i] - h * (self.f[i] + f_old[i]))
                .collect();
            for r in 0..4 {
                f[3 + r] = (0..n)
                    .map(|i| {
                        h * (0..dop::N_STAGES_EXTENDED)
                            .map(|j| dop::D[r * 16 + j] * self.k[j][i])
                            .sum::<f64>()
                    })
                    .collect();
            }
            Dense::Dop {
                t_old: self.t_old,
                h,
                f,
                y_old: self.y_old.clone(),
            }
        } else {
            let cols = self.p[0].len();
            let q: Vec<Vec<f64>> = (0..n)
                .map(|i| {
                    (0..cols)
                        .map(|c| {
                            (0..self.p.len())
                                .map(|j| self.k[j][i] * self.p[j][c])
                                .sum::<f64>()
                        })
                        .collect()
                })
                .collect();
            Dense::Rk {
                t_old: self.t_old,
                h: self.t - self.t_old,
                q,
                y_old: self.y_old.clone(),
            }
        }
    }

    fn k_at(&self, j: usize, i: usize) -> f64 {
        self.k[j][i]
    }
}

impl Stepper for Solver<'_> {
    fn step(&mut self) {
        Solver::step(self);
    }
    fn failed(&self) -> bool {
        self.failed
    }
    fn running(&self) -> bool {
        self.running
    }
    fn t(&self) -> f64 {
        self.t
    }
    fn y(&self) -> Vec<f64> {
        self.y.clone()
    }
    fn direction(&self) -> f64 {
        self.direction
    }
    fn nfev(&self) -> usize {
        self.nfev
    }
    fn dense_output(&mut self) -> Dense {
        Solver::dense_output(self)
    }
}

/// Builds the stepper of `method` for `fun` from `t0` to `t_bound`.
#[allow(clippy::too_many_arguments)]
pub(super) fn make_stepper<'f>(
    fun: super::stiff::Fun<'f>,
    method: Method,
    t0: f64,
    y0: &[f64],
    tf: f64,
    max_step: f64,
    rtol: f64,
    atol: f64,
    first_step: Option<f64>,
) -> Box<dyn Stepper + 'f> {
    let n = y0.len();
    let direction = if tf == t0 { 1.0 } else { (tf - t0).signum() };
    match method {
        Method::Radau => Box::new(Radau::new(
            fun, t0, y0, tf, max_step, rtol, atol, first_step,
        )),
        Method::Bdf => Box::new(Bdf::new(fun, t0, y0, tf, max_step, rtol, atol, first_step)),
        _ => {
            let (tab, e, p) = match method {
                Method::Rk23 => rk23(),
                Method::Rk45 => rk45(),
                _ => (dop853_tableau(), Vec::new(), Vec::new()),
            };
            let stages = tab.n_stages;
            let mut rk = Solver {
                fun,
                method,
                tab,
                e,
                p,
                t: t0,
                t_old: t0,
                y: y0.to_vec(),
                y_old: y0.to_vec(),
                t_bound: tf,
                direction,
                f: Vec::new(),
                k: vec![vec![0.0; n]; stages + 1],
                h_abs: 0.0,
                h_previous: 0.0,
                max_step,
                rtol,
                atol,
                nfev: 0,
                running: true,
                failed: false,
                n,
            };
            rk.f = rk.call(t0, y0);
            rk.h_abs = match first_step {
                Some(fs) => fs,
                None => rk.select_initial_step(),
            };
            Box::new(rk)
        }
    }
}

/// `scipy.integrate.solve_ivp(fun, t_span, y0, method, t_eval, rtol, atol, first_step, max_step)`.
///
/// # Errors
/// `ValueError` for a `t_eval` outside the span or unsorted, a non-positive `max_step` or `first_step`, or a `first_step` larger than
/// the span.
pub fn solve_ivp(
    mut fun: impl FnMut(f64, &[f64]) -> Vec<f64>,
    t_span: (f64, f64),
    y0: &[f64],
    options: &IvpOptions,
) -> Result<OdeResult> {
    let (t0, tf) = t_span;
    let mut t_eval = options.t_eval.clone();
    let mut t_eval_i = 0usize;
    if let Some(te) = &mut t_eval {
        if te.iter().any(|&v| v < t0.min(tf) || v > t0.max(tf)) {
            return Err(value_error("Values in `t_eval` are not within `t_span`."));
        }
        let bad = te.windows(2).any(|w| {
            let d = w[1] - w[0];
            (tf > t0 && d <= 0.0) || (tf < t0 && d >= 0.0)
        });
        if bad {
            return Err(value_error("Values in `t_eval` are not properly sorted."));
        }
        if tf <= t0 {
            te.reverse();
            t_eval_i = te.len();
        }
    }
    if options.max_step <= 0.0 {
        return Err(value_error("`max_step` must be positive."));
    }
    if let Some(fs) = options.first_step {
        if fs <= 0.0 {
            return Err(value_error("`first_step` must be positive."));
        }
        if fs > (tf - t0).abs() {
            return Err(value_error("`first_step` exceeds bounds."));
        }
    }
    let epsmin = 100.0 * f64::EPSILON;
    let rtol = options.rtol.max(epsmin);
    if options.atol < 0.0 {
        return Err(value_error("`atol` must be positive."));
    }
    let n = y0.len();
    let mut solver = make_stepper(
        Box::new(&mut fun),
        options.method,
        t0,
        y0,
        tf,
        options.max_step,
        rtol,
        options.atol,
        options.first_step,
    );
    let mut ts: Vec<f64> = Vec::new();
    let mut ys: Vec<Vec<f64>> = Vec::new();
    if t_eval.is_none() {
        ts.push(t0);
        ys.push(y0.to_vec());
    }
    let mut status = 0;
    let mut sol_ts = vec![t0];
    let mut sol_parts: Vec<DenseOutput> = Vec::new();
    while solver.running() {
        let t_prev = solver.t();
        solver.step();
        if solver.failed() {
            status = -1;
            break;
        }
        let (t, y) = (solver.t(), solver.y());
        if options.dense_output {
            sol_ts.push(t);
            sol_parts.push(DenseOutput {
                dense: solver.dense_output(),
                t_old: t_prev,
                t,
            });
        }
        match &t_eval {
            None => {
                ts.push(t);
                ys.push(y);
            }
            Some(te) => {
                let (lo, hi, rev) = if solver.direction() > 0.0 {
                    let new = te.partition_point(|&v| v <= t);
                    (t_eval_i, new, false)
                } else {
                    let new = te.partition_point(|&v| v < t);
                    (new, t_eval_i, true)
                };
                if hi > lo {
                    let dense = solver.dense_output();
                    let mut chunk: Vec<f64> = te[lo..hi].to_vec();
                    if rev {
                        chunk.reverse();
                    }
                    for tv in chunk {
                        ts.push(tv);
                        ys.push(dense.eval(tv));
                    }
                    t_eval_i = if rev { lo } else { hi };
                }
            }
        }
    }
    let nt = ts.len();
    let mut flat = Vec::with_capacity(n * nt);
    for i in 0..n {
        for col in &ys {
            flat.push(col[i]);
        }
    }
    let message = if status == 0 {
        "The solver successfully reached the end of the integration interval.".to_string()
    } else {
        "Required step size is less than spacing between numbers.".to_string()
    };
    Ok(OdeResult {
        t: ts,
        y: NdArray::from_vec(flat, &[n, nt])?,
        nfev: solver.nfev(),
        status,
        message,
        success: status >= 0,
        sol: (options.dense_output && !sol_parts.is_empty())
            .then(|| OdeSolution::new(sol_ts, sol_parts)),
    })
}

/// `scipy.integrate.DenseOutput`: the local interpolant over one step of a solver.
#[derive(Clone)]
pub struct DenseOutput {
    dense: Dense,
    t_old: f64,
    t: f64,
}

impl std::fmt::Debug for DenseOutput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DenseOutput")
            .field("t_old", &self.t_old)
            .field("t", &self.t)
            .finish_non_exhaustive()
    }
}

impl DenseOutput {
    /// The start of the step.
    #[must_use]
    pub fn t_old(&self) -> f64 {
        self.t_old
    }

    /// The end of the step.
    #[must_use]
    pub fn t(&self) -> f64 {
        self.t
    }

    /// `call(t)`: the interpolated solution at `t` (extrapolated outside the step).
    #[must_use]
    pub fn call(&self, t: f64) -> Vec<f64> {
        self.dense.eval(t)
    }
}

/// `scipy.integrate.OdeSolution`: a continuous solution assembled from the interpolants of the steps.
#[derive(Clone, Debug)]
pub struct OdeSolution {
    ts: Vec<f64>,
    interpolants: Vec<DenseOutput>,
}

impl OdeSolution {
    fn new(ts: Vec<f64>, interpolants: Vec<DenseOutput>) -> Self {
        Self { ts, interpolants }
    }

    /// `OdeSolution(ts, interpolants)`.
    ///
    /// # Errors
    /// `ValueError` if `ts` is not strictly monotone or does not have one more entry than `interpolants`.
    pub fn from_parts(ts: Vec<f64>, interpolants: Vec<DenseOutput>) -> Result<Self> {
        if ts.len() != interpolants.len() + 1 || interpolants.is_empty() {
            return Err(value_error(
                "`ts` must have one more entry than `interpolants`",
            ));
        }
        let d: Vec<f64> = ts.windows(2).map(|w| w[1] - w[0]).collect();
        if !(d.iter().all(|&x| x > 0.0) || d.iter().all(|&x| x < 0.0)) {
            return Err(value_error(
                "`ts` must be strictly increasing or decreasing.",
            ));
        }
        Ok(Self { ts, interpolants })
    }

    /// The time points of the steps.
    #[must_use]
    pub fn ts(&self) -> &[f64] {
        &self.ts
    }

    /// `sol(t)`: the solution at `t`.
    #[must_use]
    pub fn call(&self, t: f64) -> Vec<f64> {
        let n = self.interpolants.len();
        let ascending = self.ts[self.ts.len() - 1] >= self.ts[0];
        let segment = if ascending {
            let ind = self.ts.partition_point(|&x| x < t);
            ind.saturating_sub(1).min(n - 1)
        } else {
            // ts descending: search the reversed array on the right
            let rev: Vec<f64> = self.ts.iter().rev().copied().collect();
            let ind = rev.partition_point(|&x| x <= t);
            n - 1 - ind.saturating_sub(1).min(n - 1)
        };
        self.interpolants[segment].call(t)
    }
}

/// The state of an [`OdeSolver`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolverStatus {
    /// More steps can be taken.
    Running,
    /// The end of the interval was reached.
    Finished,
    /// The step size became too small.
    Failed,
}

/// `scipy.integrate.OdeSolver` (as `RK23`, `RK45`, `DOP853`, `Radau` and `BDF` instances): a solver that advances one step at a time.
pub struct OdeSolver {
    stepper: Box<dyn Stepper>,
    t_old: Option<f64>,
}

impl std::fmt::Debug for OdeSolver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OdeSolver")
            .field("t", &self.stepper.t())
            .finish_non_exhaustive()
    }
}

impl OdeSolver {
    /// A solver for `y' = fun(t, y)` from `t0` towards `t_bound`, with the method and tolerances of `options`.
    ///
    /// # Errors
    /// `ValueError` for a non-positive `max_step` or `first_step`, or a negative `atol`.
    pub fn new(
        fun: impl FnMut(f64, &[f64]) -> Vec<f64> + 'static,
        t0: f64,
        y0: &[f64],
        t_bound: f64,
        options: &IvpOptions,
    ) -> Result<Self> {
        if options.max_step <= 0.0 {
            return Err(value_error("`max_step` must be positive."));
        }
        if options.first_step.is_some_and(|f| f <= 0.0) {
            return Err(value_error("`first_step` must be positive."));
        }
        if options.atol < 0.0 {
            return Err(value_error("`atol` must be positive."));
        }
        let stepper = make_stepper(
            Box::new(fun),
            options.method,
            t0,
            y0,
            t_bound,
            options.max_step,
            options.rtol.max(100.0 * f64::EPSILON),
            options.atol,
            options.first_step,
        );
        Ok(Self {
            stepper,
            t_old: None,
        })
    }

    /// `step()`: takes one step (nothing once finished or failed).
    pub fn step(&mut self) {
        if self.stepper.running() {
            self.t_old = Some(self.stepper.t());
            self.stepper.step();
        }
    }

    /// The state: running, finished or failed.
    #[must_use]
    pub fn status(&self) -> SolverStatus {
        if self.stepper.failed() {
            SolverStatus::Failed
        } else if self.stepper.running() {
            SolverStatus::Running
        } else {
            SolverStatus::Finished
        }
    }

    /// The current time.
    #[must_use]
    pub fn t(&self) -> f64 {
        self.stepper.t()
    }

    /// The time before the last step.
    #[must_use]
    pub fn t_old(&self) -> Option<f64> {
        self.t_old
    }

    /// The current solution.
    #[must_use]
    pub fn y(&self) -> Vec<f64> {
        self.stepper.y()
    }

    /// The number of evaluations of the right-hand side.
    #[must_use]
    pub fn nfev(&self) -> usize {
        self.stepper.nfev()
    }

    /// The direction of integration (`1` or `-1`).
    #[must_use]
    pub fn direction(&self) -> f64 {
        self.stepper.direction()
    }

    /// `dense_output()`: the interpolant over the last step.
    ///
    /// # Errors
    /// `RuntimeError`-style `ValueError` before the first step, or after a failed one.
    pub fn dense_output(&mut self) -> Result<DenseOutput> {
        let Some(t_old) = self.t_old else {
            return Err(value_error(
                "Dense output is available after a successful step was made.",
            ));
        };
        if self.stepper.failed() {
            return Err(value_error(
                "Dense output is available after a successful step was made.",
            ));
        }
        let t = self.stepper.t();
        Ok(DenseOutput {
            dense: self.stepper.dense_output(),
            t_old,
            t,
        })
    }
}

type SharedRhs = std::rc::Rc<std::cell::RefCell<Box<dyn FnMut(f64, &[f64]) -> Vec<f64>>>>;

/// `scipy.integrate.LSODA`: a solver that switches between a non-stiff and a stiff method. SciPy wraps ODEPACK's `lsoda`; this one
/// starts with `RK45` and moves to `BDF` when 500 steps have covered less than 1% of the interval (the signature of stiffness), so
/// it solves the same problems with the same interface but takes different steps.
pub struct Lsoda {
    inner: OdeSolver,
    switched: bool,
    steps: usize,
    t0: f64,
    t_bound: f64,
    options: IvpOptions,
    rhs: SharedRhs,
}

impl std::fmt::Debug for Lsoda {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Lsoda")
            .field("switched_to_stiff", &self.switched)
            .field("t", &self.inner.t())
            .finish_non_exhaustive()
    }
}

impl Lsoda {
    /// A solver for `y' = fun(t, y)` from `t0` towards `t_bound`.
    ///
    /// # Errors
    /// As [`OdeSolver::new`].
    pub fn new(
        fun: impl FnMut(f64, &[f64]) -> Vec<f64> + 'static,
        t0: f64,
        y0: &[f64],
        t_bound: f64,
        options: &IvpOptions,
    ) -> Result<Self> {
        let rhs: SharedRhs = std::rc::Rc::new(std::cell::RefCell::new(Box::new(fun)));
        let r = rhs.clone();
        let mut opts = options.clone();
        opts.method = Method::Rk45;
        let inner = OdeSolver::new(move |t, y| (r.borrow_mut())(t, y), t0, y0, t_bound, &opts)?;
        Ok(Self {
            inner,
            switched: false,
            steps: 0,
            t0,
            t_bound,
            options: opts,
            rhs,
        })
    }

    /// `step()`.
    pub fn step(&mut self) {
        self.inner.step();
        self.steps += 1;
        if !self.switched && self.steps >= 500 && self.inner.status() == SolverStatus::Running {
            let covered = (self.inner.t() - self.t0).abs() / (self.t_bound - self.t0).abs();
            if covered < 0.01 {
                let r = self.rhs.clone();
                let mut opts = self.options.clone();
                opts.method = Method::Bdf;
                if let Ok(s) = OdeSolver::new(
                    move |t, y| (r.borrow_mut())(t, y),
                    self.inner.t(),
                    &self.inner.y(),
                    self.t_bound,
                    &opts,
                ) {
                    self.inner = s;
                    self.switched = true;
                }
            }
        }
    }

    /// The state.
    #[must_use]
    pub fn status(&self) -> SolverStatus {
        self.inner.status()
    }

    /// The current time.
    #[must_use]
    pub fn t(&self) -> f64 {
        self.inner.t()
    }

    /// The current solution.
    #[must_use]
    pub fn y(&self) -> Vec<f64> {
        self.inner.y()
    }

    /// Whether the stiff method has taken over.
    #[must_use]
    pub fn is_stiff(&self) -> bool {
        self.switched
    }

    /// The number of evaluations of the right-hand side.
    #[must_use]
    pub fn nfev(&self) -> usize {
        self.inner.nfev()
    }
}
