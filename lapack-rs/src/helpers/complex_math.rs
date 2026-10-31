//! Complex elementary functions matching the reference Fortran intrinsics.
//!
//! `num-complex`'s `Complex::sqrt` converts to polar form and takes
//! `sqrt(r)` at `theta/2`. That is mathematically correct but loses precision:
//! it routes the computation through `atan2`/`sin`/`cos`, each contributing
//! rounding error. Fortran's `SQRT` on a complex argument lowers to the libm
//! `csqrt`, which uses a direct formulation with a single `hypot` and a single
//! `sqrt`.
//!
//! The difference is observable — it shows up as last-ulp disagreement against
//! the reference LAPACK — so the routines here reproduce the libm formulation
//! rather than the polar one. This is both closer to the reference and more
//! accurate.

use num_core::complex::Complex;
use num_core::traits::Float;

/// Complex division matching libgcc's `__divdc3`/`__divsc3`, which is what
/// gfortran emits for a complex divide.
///
/// `num-complex` divides with the naive formula
/// `(a*c + b*d) / (c² + d²)`, whereas libgcc uses Smith's algorithm: it
/// factors out the larger of `|c|`, `|d|` to avoid intermediate overflow. The
/// two round differently — visibly so when the divisor is real, where Smith's
/// method reduces to an exact `a / c` while the naive form computes
/// `a*c / c²` — so matching the reference requires matching the algorithm.
pub fn cdiv<T: Float>(num: Complex<T>, den: Complex<T>) -> Complex<T> {
    let (a, b) = (num.re, num.im);
    let (c, d) = (den.re, den.im);

    // Written with separate multiplies and adds on purpose: libgcc does not
    // fuse these, so contracting them into an FMA here would round differently
    // from the reference.
    if c.abs() < d.abs() {
        let ratio = c / d;
        let denom = (c * ratio) + d;
        Complex::new(((a * ratio) + b) / denom, ((b * ratio) - a) / denom)
    } else {
        let ratio = d / c;
        let denom = (d * ratio) + c;
        Complex::new(((b * ratio) + a) / denom, (b - (a * ratio)) / denom)
    }
}

/// Complex square root, principal branch, matching libm's `csqrt`.
///
/// Uses the identity `2 * Re(w) * Im(w) = Im(z)` to compute the smaller
/// component by division rather than by a second `sqrt`, which avoids the
/// cancellation that `d - |re|` would otherwise suffer.
pub fn csqrt<T: Float>(z: Complex<T>) -> Complex<T> {
    let zero = T::zero();
    // Exact in binary floating point, and infallible unlike `T::from(0.5)`.
    let one = T::one();
    let half = one / (one + one);

    let (re, im) = (z.re, z.im);

    // Real axis: delegate to the real sqrt so the signed zero of the imaginary
    // part is carried through exactly as libm does.
    if im.is_zero() {
        return if re.is_nan() {
            Complex::new(re, im)
        } else if re < zero {
            Complex::new(zero, (-re).sqrt().copysign(im))
        } else {
            Complex::new(re.sqrt(), im)
        };
    }

    if re.is_nan() || im.is_nan() {
        return Complex::new(T::nan(), T::nan());
    }

    let d = re.hypot(im);

    if re > zero {
        let r = (half * (d + re)).sqrt();
        let s = half * im / r;
        Complex::new(r, s)
    } else {
        // For re <= 0 the roles swap: compute the imaginary part directly and
        // recover the real part by division.
        let s = (half * (d - re)).sqrt();
        let r = (half * im / s).abs();
        Complex::new(r, s.copysign(im))
    }
}

#[cfg(test)]
mod tests {
    // These assertions compare floats exactly on purpose: reproducing the
    // reference bit-for-bit is precisely the property under test.
    #![allow(clippy::float_cmp)]

    use super::{cdiv, csqrt};
    use num_core::complex::Complex;

    /// The property that motivates `cdiv`: Smith's algorithm factors out the
    /// larger component, so a divisor whose square would overflow still gives
    /// the right answer. The naive `(ac + bd) / (c² + d²)` form squares the
    /// divisor, overflows to infinity, and returns NaN for both of these
    /// (verified against `num-complex`'s `Div` at the time of writing).
    #[test]
    fn division_survives_a_divisor_whose_square_overflows() {
        let huge = Complex::new(1e200_f64, 0.0);
        assert_eq!(cdiv(huge, huge), Complex::new(1.0, 0.0));

        let z = Complex::new(1e200_f64, 1e200);
        assert_eq!(cdiv(z, z), Complex::new(1.0, 0.0));
    }

    /// Likewise for a divisor whose square underflows to zero.
    #[test]
    fn division_survives_a_divisor_whose_square_underflows() {
        let tiny = Complex::new(1e-200_f64, 0.0);
        assert_eq!(cdiv(tiny, tiny), Complex::new(1.0, 0.0));
    }

    #[test]
    fn division_by_a_real_divisor_is_componentwise() {
        let q = cdiv(Complex::new(1.0_f64, 2.0), Complex::new(4.0, 0.0));
        assert_eq!(q, Complex::new(0.25, 0.5));
    }

    #[test]
    fn division_matches_the_algebraic_result() {
        let a = Complex::new(1.5_f64, -2.25);
        let b = Complex::new(-0.75_f64, 3.5);
        let q = cdiv(a * b, b);
        assert!((q - a).norm() < 1e-15, "got {q:?}, want {a:?}");
    }

    #[test]
    fn sqrt_of_a_positive_real_stays_on_the_real_axis() {
        assert_eq!(csqrt(Complex::new(4.0_f64, 0.0)), Complex::new(2.0, 0.0));
    }

    #[test]
    fn sqrt_of_a_negative_real_lands_on_the_imaginary_axis() {
        assert_eq!(csqrt(Complex::new(-4.0_f64, 0.0)), Complex::new(0.0, 2.0));
    }

    #[test]
    fn sqrt_takes_the_principal_branch() {
        // sqrt(2i) = 1 + i
        let r = csqrt(Complex::new(0.0_f64, 2.0));
        assert!((r - Complex::new(1.0, 1.0)).norm() < 1e-15, "got {r:?}");
        // The principal branch has a non-negative real part.
        assert!(csqrt(Complex::new(-1.0_f64, -0.0)).re >= 0.0);
    }

    /// `csqrt` must not overflow for arguments near the top of the range,
    /// where forming `|z|²` would.
    #[test]
    fn sqrt_survives_extreme_magnitudes() {
        let r = csqrt(Complex::new(1e300_f64, 0.0));
        assert!((r.re - 1e150).abs() / 1e150 < 1e-15, "got {r:?}");
        assert!(csqrt(Complex::new(1e-300_f64, 1e-300)).norm() > 0.0);
    }

    /// Round-trip over a sweep of the complex plane, including all four
    /// quadrants and both axes.
    #[test]
    fn squaring_the_sqrt_recovers_the_argument() {
        for re in [-3.5_f64, -1.0, -0.0, 0.0, 0.25, 2.0] {
            for im in [-2.75_f64, -0.5, -0.0, 0.0, 1.5, 4.0] {
                let z = Complex::new(re, im);
                let r = csqrt(z);
                let back = r * r;
                let scale = z.norm().max(1.0);
                assert!(
                    (back - z).norm() / scale < 1e-15,
                    "csqrt({z:?}) = {r:?}, squared back to {back:?}",
                );
            }
        }
    }

    #[test]
    fn sqrt_handles_f32_as_well() {
        assert_eq!(csqrt(Complex::new(9.0_f32, 0.0)), Complex::new(3.0, 0.0));
        assert_eq!(csqrt(Complex::new(-9.0_f32, 0.0)), Complex::new(0.0, 3.0));
    }
}
