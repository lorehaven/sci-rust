//! Machine-dependent floating point parameters.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lamch` reports one parameter of the floating point arithmetic in use --
//! the rounding unit, the smallest safe reciprocal, the exponent range, and so
//! on. LAPACK consults it constantly to decide when a quantity is too small to
//! divide by or large enough to need rescaling.
//!
//! # Arguments
//! - `cmach`: Which parameter to report. See [`MachineParam`].
//!
//! # Note
//! The historical implementation probed the hardware at runtime with
//! `dlamc1`..`dlamc5`, because there was no portable way to ask. Modern
//! Fortran answers with the `EPSILON`/`TINY`/`HUGE`/`RADIX` intrinsics, and
//! Rust has the same values as associated constants, so this is a lookup.
//! `dlamc1`..`dlamc5` are therefore not implemented -- they exist only to
//! support the probing the reference itself no longer does.
//!
//! One subtlety is carried over exactly: `Eps` reports **half** the machine
//! epsilon. Fortran's `EPSILON` and Rust's `f64::EPSILON` are both the gap
//! between 1 and the next representable value, but LAPACK wants the rounding
//! unit, which is half of that.

use crate::blas::lsame::lsame;

/// Which machine parameter [`slamch`] / [`dlamch`] should report.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MachineParam {
    /// `'E'` -- relative machine epsilon, the rounding unit (half of
    /// `f64::EPSILON`).
    Eps,
    /// `'S'` -- safe minimum: the smallest value whose reciprocal does not
    /// overflow.
    SafeMin,
    /// `'B'` -- the base of the arithmetic (2).
    Base,
    /// `'P'` -- `Eps * Base`.
    Precision,
    /// `'N'` -- the number of significand digits.
    Digits,
    /// `'R'` -- 1 when addition rounds rather than truncates.
    Rounding,
    /// `'M'` -- the minimum exponent before gradual underflow.
    MinExp,
    /// `'U'` -- the smallest normal number.
    UnderflowThreshold,
    /// `'L'` -- the largest exponent before overflow.
    MaxExp,
    /// `'O'` -- the largest finite number.
    OverflowThreshold,
}

impl MachineParam {
    /// Parses the reference LAPACK character, case-insensitively.
    ///
    /// Returns `None` for anything unrecognised; the reference answers zero in
    /// that case, which callers of [`slamch`] can reproduce by mapping `None`
    /// to zero themselves.
    #[must_use]
    pub const fn from_char(c: char) -> Option<Self> {
        if lsame(c, 'E') {
            Some(Self::Eps)
        } else if lsame(c, 'S') {
            Some(Self::SafeMin)
        } else if lsame(c, 'B') {
            Some(Self::Base)
        } else if lsame(c, 'P') {
            Some(Self::Precision)
        } else if lsame(c, 'N') {
            Some(Self::Digits)
        } else if lsame(c, 'R') {
            Some(Self::Rounding)
        } else if lsame(c, 'M') {
            Some(Self::MinExp)
        } else if lsame(c, 'U') {
            Some(Self::UnderflowThreshold)
        } else if lsame(c, 'L') {
            Some(Self::MaxExp)
        } else if lsame(c, 'O') {
            Some(Self::OverflowThreshold)
        } else {
            None
        }
    }

    /// The reference LAPACK character for this parameter.
    #[must_use]
    pub const fn to_char(self) -> char {
        match self {
            Self::Eps => 'E',
            Self::SafeMin => 'S',
            Self::Base => 'B',
            Self::Precision => 'P',
            Self::Digits => 'N',
            Self::Rounding => 'R',
            Self::MinExp => 'M',
            Self::UnderflowThreshold => 'U',
            Self::MaxExp => 'L',
            Self::OverflowThreshold => 'O',
        }
    }
}

/// Real Single Precision implementation of lamch
///
/// The integer-to-float conversions below are exact: the values converted are
/// the significand width and exponent bounds (24, -125, 128), all far inside
/// f32's exactly-representable range.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn slamch(cmach: MachineParam) -> f32 {
    // Rust always rounds, so RND is 1 and eps is half of EPSILON.
    let eps = f32::EPSILON * 0.5;
    match cmach {
        MachineParam::Eps => eps,
        MachineParam::SafeMin => {
            let sfmin = f32::MIN_POSITIVE;
            let small = 1.0 / f32::MAX;
            // On IEEE arithmetic `small` is subnormal and below `sfmin`, so
            // this branch does not fire; it is kept because the reference
            // depends on it for formats where 1/huge is the larger of the two.
            if small >= sfmin {
                small * (1.0 + eps)
            } else {
                sfmin
            }
        }
        MachineParam::Base => 2.0,
        MachineParam::Precision => eps * 2.0,
        MachineParam::Digits => f32::MANTISSA_DIGITS as f32,
        MachineParam::Rounding => 1.0,
        // Fortran's MINEXPONENT/MAXEXPONENT are one greater than Rust's
        // MIN_EXP/MAX_EXP conventions would suggest; these constants match
        // the reference's reported values (-125 and 128 for f32).
        MachineParam::MinExp => f32::MIN_EXP as f32,
        MachineParam::UnderflowThreshold => f32::MIN_POSITIVE,
        MachineParam::MaxExp => f32::MAX_EXP as f32,
        MachineParam::OverflowThreshold => f32::MAX,
    }
}

/// Real Double Precision implementation of lamch
#[must_use]
pub fn dlamch(cmach: MachineParam) -> f64 {
    let eps = f64::EPSILON * 0.5;
    match cmach {
        MachineParam::Eps => eps,
        MachineParam::SafeMin => {
            let sfmin = f64::MIN_POSITIVE;
            let small = 1.0 / f64::MAX;
            if small >= sfmin {
                small * (1.0 + eps)
            } else {
                sfmin
            }
        }
        MachineParam::Base => 2.0,
        MachineParam::Precision => eps * 2.0,
        MachineParam::Digits => f64::from(f64::MANTISSA_DIGITS),
        MachineParam::Rounding => 1.0,
        MachineParam::MinExp => f64::from(f64::MIN_EXP),
        MachineParam::UnderflowThreshold => f64::MIN_POSITIVE,
        MachineParam::MaxExp => f64::from(f64::MAX_EXP),
        MachineParam::OverflowThreshold => f64::MAX,
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]

    use super::{MachineParam, dlamch, slamch};

    #[test]
    fn characters_round_trip() {
        for p in [
            MachineParam::Eps,
            MachineParam::SafeMin,
            MachineParam::Base,
            MachineParam::Precision,
            MachineParam::Digits,
            MachineParam::Rounding,
            MachineParam::MinExp,
            MachineParam::UnderflowThreshold,
            MachineParam::MaxExp,
            MachineParam::OverflowThreshold,
        ] {
            assert_eq!(MachineParam::from_char(p.to_char()), Some(p));
        }
        assert_eq!(MachineParam::from_char('e'), Some(MachineParam::Eps));
        assert_eq!(MachineParam::from_char('X'), None);
    }

    /// LAPACK's epsilon is the rounding unit -- half the gap between 1 and the
    /// next float, not the gap itself. Getting this wrong by a factor of two
    /// would loosen every convergence test in the library.
    #[test]
    fn eps_is_half_the_machine_epsilon() {
        assert_eq!(slamch(MachineParam::Eps), f32::EPSILON / 2.0);
        assert_eq!(dlamch(MachineParam::Eps), f64::EPSILON / 2.0);
    }

    /// The defining property of the safe minimum: its reciprocal must not
    /// overflow.
    #[test]
    fn safe_minimum_has_a_finite_reciprocal() {
        assert!((1.0 / slamch(MachineParam::SafeMin)).is_finite());
        assert!((1.0 / dlamch(MachineParam::SafeMin)).is_finite());
    }

    #[test]
    fn basic_parameters() {
        assert_eq!(dlamch(MachineParam::Base), 2.0);
        assert_eq!(dlamch(MachineParam::Digits), 53.0);
        assert_eq!(dlamch(MachineParam::Rounding), 1.0);
        assert_eq!(dlamch(MachineParam::OverflowThreshold), f64::MAX);
        assert_eq!(dlamch(MachineParam::UnderflowThreshold), f64::MIN_POSITIVE);
        assert_eq!(slamch(MachineParam::Digits), 24.0);
    }
}
