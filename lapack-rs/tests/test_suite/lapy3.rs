//! Unit tests for `lapy3`, with expected values taken from reference LAPACK
//! `SLAPY3`/`DLAPY3`.

#[cfg(test)]
mod tests {
    // Exact comparisons: every value below is exactly representable.
    #![allow(clippy::float_cmp)]

    use lapack_rs::lapy3::{dlapy3, slapy3};

    /// A 3-D Pythagorean quadruple: sqrt(2² + 3² + 6²) = 7. The scaled form
    /// divides by `w = 6`, so the f32 result rounds to the nearest float rather
    /// than landing exactly on 7 -- this is the reference's value too, so the
    /// check is to a few rounding units.
    #[test]
    fn pythagorean_quadruple() {
        assert!((slapy3(2.0, 3.0, 6.0) - 7.0).abs() < 1e-5);
        assert!((dlapy3(2.0, 3.0, 6.0) - 7.0).abs() < 1e-12);
    }

    /// Signs are irrelevant -- the result is a magnitude.
    #[test]
    fn signs_do_not_matter() {
        assert!((slapy3(-2.0, 3.0, -6.0) - 7.0).abs() < 1e-5);
        assert!((dlapy3(2.0, -3.0, -6.0) - 7.0).abs() < 1e-12);
    }

    /// All-zero input returns zero through the `w == 0` branch, which sums the
    /// (zero) magnitudes rather than dividing by `w`.
    #[test]
    fn all_zero_returns_zero() {
        assert_eq!(slapy3(0.0, 0.0, 0.0), 0.0);
        assert_eq!(dlapy3(0.0, 0.0, 0.0), 0.0);
    }

    /// A zero component reduces it to the two-argument case.
    #[test]
    fn zero_component_reduces_to_lapy2() {
        assert_eq!(slapy3(3.0, 4.0, 0.0), 5.0);
        assert_eq!(dlapy3(0.0, 4.0, 3.0), 5.0);
    }

    /// The scaled form survives components whose squares would overflow.
    #[test]
    fn survives_components_whose_squares_overflow() {
        let big = 1e200_f64;
        let got = dlapy3(big, big, big);
        assert!(got.is_finite());
        let expected = big * 3.0_f64.sqrt();
        assert!((got - expected).abs() / got < 1e-15);
    }

    /// An infinite component gives an infinite length via the sum branch.
    #[test]
    fn infinity_gives_infinity() {
        assert_eq!(slapy3(f32::INFINITY, 1.0, 2.0), f32::INFINITY);
        assert_eq!(dlapy3(1.0, f64::NEG_INFINITY, 2.0), f64::INFINITY);
    }
}
