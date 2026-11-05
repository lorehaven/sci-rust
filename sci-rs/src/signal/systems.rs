//! The linear time-invariant system classes of `scipy.signal`: `TransferFunction`, `ZerosPolesGain`, `StateSpace` (re-exported),
//! and the `lti` / `dlti` constructors, as one type [`LtiSystem`] with conversions and the response methods. A `dt` makes the
//! system discrete.

use num_core::Complex;

use super::design::{StateSpace, ss2tf, tf2ss};
use super::iir::{Zpk, tf2zpk, zpk2tf};
use super::lti::{
    bode, dbode, dfreqresp, dimpulse_tf, dstep_tf, freqresp, impulse_tf, ss2zpk, step_tf, zpk2ss,
};
use crate::{ErrorKind, NumError, Result};

type C = Complex<f64>;

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// `scipy.signal.TransferFunction(num, den, dt)`.
#[derive(Clone, Debug, PartialEq)]
pub struct TransferFunction {
    /// The numerator, highest power first.
    pub num: Vec<f64>,
    /// The denominator, highest power first.
    pub den: Vec<f64>,
    /// The sampling interval of a discrete system.
    pub dt: Option<f64>,
}

/// `scipy.signal.ZerosPolesGain(zeros, poles, gain, dt)`.
#[derive(Clone, Debug, PartialEq)]
pub struct ZerosPolesGain {
    /// The zeros, poles and gain.
    pub zpk: Zpk,
    /// The sampling interval of a discrete system.
    pub dt: Option<f64>,
}

/// A linear time-invariant system in any of its three forms (`scipy.signal.lti` / `dlti`).
#[derive(Clone, Debug, PartialEq)]
pub enum LtiSystem {
    /// A transfer function.
    Tf(TransferFunction),
    /// Zeros, poles and gain.
    Zpk(ZerosPolesGain),
    /// A state-space system, with its sampling interval.
    Ss(StateSpace, Option<f64>),
}

impl TransferFunction {
    /// A continuous-time transfer function.
    ///
    /// # Errors
    /// `ValueError` for an empty numerator or denominator.
    pub fn new(num: &[f64], den: &[f64]) -> Result<Self> {
        if num.is_empty() || den.is_empty() {
            return Err(value_error("num and den must not be empty"));
        }
        Ok(Self {
            num: num.to_vec(),
            den: den.to_vec(),
            dt: None,
        })
    }

    /// The same transfer function as a discrete system with sampling interval `dt`.
    #[must_use]
    pub fn with_dt(mut self, dt: f64) -> Self {
        self.dt = Some(dt);
        self
    }

    /// The zeros, poles and gain.
    ///
    /// # Errors
    /// As [`tf2zpk`].
    pub fn to_zpk(&self) -> Result<ZerosPolesGain> {
        Ok(ZerosPolesGain {
            zpk: tf2zpk(&self.num, &self.den)?,
            dt: self.dt,
        })
    }

    /// The state-space form.
    ///
    /// # Errors
    /// As [`tf2ss`].
    pub fn to_ss(&self) -> Result<StateSpace> {
        tf2ss(&self.num, &self.den)
    }

    /// The zeros.
    ///
    /// # Errors
    /// As [`tf2zpk`].
    pub fn zeros(&self) -> Result<Vec<C>> {
        Ok(tf2zpk(&self.num, &self.den)?.z)
    }

    /// The poles.
    ///
    /// # Errors
    /// As [`tf2zpk`].
    pub fn poles(&self) -> Result<Vec<C>> {
        Ok(tf2zpk(&self.num, &self.den)?.p)
    }
}

impl ZerosPolesGain {
    /// A continuous-time system from zeros, poles and gain.
    #[must_use]
    pub fn new(zeros: &[C], poles: &[C], gain: f64) -> Self {
        Self {
            zpk: Zpk {
                z: zeros.to_vec(),
                p: poles.to_vec(),
                k: gain,
            },
            dt: None,
        }
    }

    /// The same system as a discrete one with sampling interval `dt`.
    #[must_use]
    pub fn with_dt(mut self, dt: f64) -> Self {
        self.dt = Some(dt);
        self
    }

    /// The transfer function.
    #[must_use]
    pub fn to_tf(&self) -> TransferFunction {
        let (num, den) = zpk2tf(&self.zpk);
        TransferFunction {
            num,
            den,
            dt: self.dt,
        }
    }

    /// The state-space form.
    ///
    /// # Errors
    /// As [`zpk2ss`].
    pub fn to_ss(&self) -> Result<StateSpace> {
        zpk2ss(&self.zpk)
    }
}

impl LtiSystem {
    /// `scipy.signal.lti(num, den)`: a continuous-time system from a transfer function.
    ///
    /// # Errors
    /// As [`TransferFunction::new`].
    pub fn lti_tf(num: &[f64], den: &[f64]) -> Result<Self> {
        Ok(Self::Tf(TransferFunction::new(num, den)?))
    }

    /// `scipy.signal.lti(z, p, k)`: a continuous-time system from zeros, poles and gain.
    #[must_use]
    pub fn lti_zpk(z: &[C], p: &[C], k: f64) -> Self {
        Self::Zpk(ZerosPolesGain::new(z, p, k))
    }

    /// `scipy.signal.lti(A, B, C, D)`: a continuous-time state-space system.
    #[must_use]
    pub fn lti_ss(s: StateSpace) -> Self {
        Self::Ss(s, None)
    }

    /// `scipy.signal.dlti(num, den, dt)`: a discrete-time system from a transfer function.
    ///
    /// # Errors
    /// As [`TransferFunction::new`].
    pub fn dlti_tf(num: &[f64], den: &[f64], dt: f64) -> Result<Self> {
        Ok(Self::Tf(TransferFunction::new(num, den)?.with_dt(dt)))
    }

    /// `scipy.signal.dlti(z, p, k, dt)`.
    #[must_use]
    pub fn dlti_zpk(z: &[C], p: &[C], k: f64, dt: f64) -> Self {
        Self::Zpk(ZerosPolesGain::new(z, p, k).with_dt(dt))
    }

    /// The sampling interval of a discrete system.
    #[must_use]
    pub fn dt(&self) -> Option<f64> {
        match self {
            Self::Tf(t) => t.dt,
            Self::Zpk(z) => z.dt,
            Self::Ss(_, dt) => *dt,
        }
    }

    /// The transfer function `(num, den)`.
    ///
    /// # Errors
    /// As [`ss2tf`].
    pub fn to_tf(&self) -> Result<(Vec<f64>, Vec<f64>)> {
        match self {
            Self::Tf(t) => Ok((t.num.clone(), t.den.clone())),
            Self::Zpk(z) => {
                let t = z.to_tf();
                Ok((t.num, t.den))
            }
            Self::Ss(s, _) => {
                // the leading zeros of the numerator are dropped, as `lti.to_tf()` does
                let (mut num, den) = ss2tf(s)?;
                while num.len() > 1 && num[0] == 0.0 {
                    num.remove(0);
                }
                Ok((num, den))
            }
        }
    }

    /// The zeros, poles and gain.
    ///
    /// # Errors
    /// As [`tf2zpk`] and [`ss2zpk`].
    pub fn to_zpk(&self) -> Result<Zpk> {
        match self {
            Self::Tf(t) => tf2zpk(&t.num, &t.den),
            Self::Zpk(z) => Ok(z.zpk.clone()),
            Self::Ss(s, _) => ss2zpk(s),
        }
    }

    /// The state-space form.
    ///
    /// # Errors
    /// As [`tf2ss`] and [`zpk2ss`].
    pub fn to_ss(&self) -> Result<StateSpace> {
        match self {
            Self::Tf(t) => t.to_ss(),
            Self::Zpk(z) => z.to_ss(),
            Self::Ss(s, _) => Ok(s.clone()),
        }
    }

    /// The frequency response at the frequencies `w` (rad/s, or rad/sample for a discrete system).
    ///
    /// # Errors
    /// As [`LtiSystem::to_tf`].
    pub fn freqresp(&self, w: &[f64]) -> Result<Vec<(f64, f64)>> {
        let (n, d) = self.to_tf()?;
        Ok(if self.dt().is_some() {
            dfreqresp(&n, &d, w)
        } else {
            freqresp(&n, &d, w)
        })
    }

    /// The Bode magnitude (dB) and phase (degrees) at `w`; for a discrete system, `w` in rad/sample is scaled by `dt` as
    /// `dbode` does.
    ///
    /// # Errors
    /// As [`LtiSystem::to_tf`].
    pub fn bode(&self, w: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
        let (n, d) = self.to_tf()?;
        Ok(match self.dt() {
            Some(dt) => {
                let (_, mag, phase) = dbode(&n, &d, dt, w);
                (mag, phase)
            }
            None => bode(&n, &d, w),
        })
    }

    /// The step response `(t, y)` (`n` points over an automatically chosen time span when `t` is `None`).
    ///
    /// # Errors
    /// As [`step_tf`] and [`dstep_tf`].
    pub fn step(&self, t: Option<&[f64]>, n: Option<usize>) -> Result<(Vec<f64>, Vec<f64>)> {
        let (num, den) = self.to_tf()?;
        match self.dt() {
            Some(dt) => dstep_tf(&num, &den, dt, None, t, n),
            None => step_tf(&num, &den, None, t, n),
        }
    }

    /// The impulse response `(t, y)`.
    ///
    /// # Errors
    /// As [`impulse_tf`] and [`dimpulse_tf`].
    pub fn impulse(&self, t: Option<&[f64]>, n: Option<usize>) -> Result<(Vec<f64>, Vec<f64>)> {
        let (num, den) = self.to_tf()?;
        match self.dt() {
            Some(dt) => dimpulse_tf(&num, &den, dt, None, t, n),
            None => impulse_tf(&num, &den, None, t, n),
        }
    }
}
