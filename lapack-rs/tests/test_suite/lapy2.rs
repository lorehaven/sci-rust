//! Unit tests for `lapy2`, with expected values taken from reference LAPACK
//! `SLAPY2`/`DLAPY2`.

#[cfg(test)]
mod tests {
    // Exact comparisons: every value below is exactly representable.
    #![allow(clippy::float_cmp)]

    use lapack_rs::lapy2::{dlapy2, slapy2};

    /// The textbook 3-4-5 triangle: sqrt(3² + 4²) = 5, exactly.
    #[test]
    fn pythagorean_triple() {
        assert_eq!(slapy2(3.0, 4.0), 5.0);
        assert_eq!(dlapy2(3.0, 4.0), 5.0);
    }

    /// Signs are irrelevant -- the result is a magnitude.
    #[test]
    fn signs_do_not_matter() {
        assert_eq!(slapy2(-3.0, 4.0), 5.0);
        assert_eq!(slapy2(3.0, -4.0), 5.0);
        assert_eq!(slapy2(-3.0, -4.0), 5.0);
    }

    /// When one component is zero the result is the magnitude of the other,
    /// returned exactly through the `z == 0` fast path.
    #[test]
    fn one_zero_component_returns_the_other() {
        assert_eq!(slapy2(0.0, 7.0), 7.0);
        assert_eq!(slapy2(-7.0, 0.0), 7.0);
        assert_eq!(dlapy2(0.0, 0.0), 0.0);
    }

    /// The whole point of the scaled form: a component large enough to overflow
    /// its own square still yields a finite length.
    #[test]
    fn survives_a_component_whose_square_overflows() {
        let big = 1e200_f64;
        let got = dlapy2(big, big);
        assert!(got.is_finite());
        // sqrt(2) * 1e200, within a rounding unit.
        let expected = big * core::f64::consts::SQRT_2;
        assert!((got - expected).abs() / got < 1e-15);
    }

    /// A NaN argument is returned directly. When both are NaN, `y` wins, matching
    /// the reference's second assignment.
    #[test]
    fn nan_is_returned_directly() {
        assert!(slapy2(f32::NAN, 1.0).is_nan());
        assert!(slapy2(1.0, f32::NAN).is_nan());
        assert!(dlapy2(f64::NAN, f64::NAN).is_nan());
    }

    /// An infinite component gives an infinite length rather than a NaN.
    #[test]
    fn infinity_gives_infinity() {
        assert_eq!(slapy2(f32::INFINITY, 1.0), f32::INFINITY);
        assert_eq!(dlapy2(1.0, f64::NEG_INFINITY), f64::INFINITY);
    }
}
