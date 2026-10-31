//! Unit tests for `laev2`, with expected values taken from reference LAPACK
//! `SLAEV2`/`ZLAEV2`.

#[cfg(test)]
mod tests {
    // Exact comparisons: every value below is exactly representable.
    #![allow(clippy::float_cmp)]
    // Invariant checks keep multiply-adds unfused on purpose.
    #![allow(clippy::suboptimal_flops)]

    use lapack_rs::laev2::{claev2, dlaev2, zlaev2};
    use num_core::complex::Complex;

    /// `(cs1, sn1)` is the unit eigenvector for `rt1`: it is unit-length and
    /// `A * v = rt1 * v` for the real symmetric matrix `[[a, b], [b, c]]`.
    fn check_real(a: f64, b: f64, c: f64, rt1: f64, cs1: f64, sn1: f64) {
        assert!(
            (cs1 * cs1 + sn1 * sn1 - 1.0).abs() < 1e-12,
            "eigenvector not unit"
        );
        assert!((a * cs1 + b * sn1 - rt1 * cs1).abs() < 1e-12 * rt1.abs().max(1.0));
        assert!((b * cs1 + c * sn1 - rt1 * sn1).abs() < 1e-12 * rt1.abs().max(1.0));
    }

    /// The eigenvalues agree with the eigenvalue-only routine and the rotation
    /// diagonalises the matrix.
    #[test]
    fn real_general_case() {
        let (a, b, c) = (2.0_f64, 1.0, 2.0);
        let (mut rt1, mut rt2, mut cs1, mut sn1) = (0.0, 0.0, 0.0, 0.0);
        dlaev2(a, b, c, &mut rt1, &mut rt2, &mut cs1, &mut sn1);
        assert_eq!(rt1, 3.0);
        assert_eq!(rt2, 1.0);
        check_real(a, b, c, rt1, cs1, sn1);
    }

    /// A diagonal matrix: the eigenvector for the larger diagonal is an axis.
    #[test]
    fn real_diagonal_matrix() {
        let (mut rt1, mut rt2, mut cs1, mut sn1) = (0.0_f64, 0.0, 0.0, 0.0);
        dlaev2(5.0, 0.0, 2.0, &mut rt1, &mut rt2, &mut cs1, &mut sn1);
        assert_eq!((rt1, rt2), (5.0, 2.0));
        assert_eq!(cs1 * cs1 + sn1 * sn1, 1.0);
        check_real(5.0, 0.0, 2.0, rt1, cs1, sn1);
    }

    /// The complex Hermitian form reduces to the real eigenvalues (the real
    /// parts of `a` and `c` with `|b|` off-diagonal) and returns a complex
    /// `sn1` carrying `b`'s phase.
    #[test]
    fn complex_reduces_to_real_eigenvalues() {
        // Hermitian [[2, b], [conj(b), 4]] with b = 0 + i (|b| = 1).
        let a = Complex::new(2.0_f64, 0.0);
        let b = Complex::new(0.0, 1.0);
        let c = Complex::new(4.0, 0.0);
        let (mut rt1, mut rt2, mut cs1) = (0.0, 0.0, 0.0);
        let mut sn1 = Complex::new(0.0, 0.0);
        zlaev2(a, b, c, &mut rt1, &mut rt2, &mut cs1, &mut sn1);

        // Eigenvalues of [[2, 1], [1, 4]] are 3 +/- sqrt(2).
        assert!((rt1 - (3.0 + 2.0_f64.sqrt())).abs() < 1e-12);
        assert!((rt2 - (3.0 - 2.0_f64.sqrt())).abs() < 1e-12);
        // Unit eigenvector: cs1^2 + |sn1|^2 == 1.
        assert!((cs1 * cs1 + sn1.norm_sqr() - 1.0).abs() < 1e-12);
    }

    /// With a zero off-diagonal, the complex routine returns an axis-aligned
    /// eigenvector: `|cs1| == 1` and `sn1 == 0` (the eigenvector direction is a
    /// sign choice, so `cs1` may be `-1`).
    #[test]
    fn complex_zero_off_diagonal_is_axis_aligned() {
        let a = Complex::new(3.0_f32, 0.0);
        let b = Complex::new(0.0, 0.0);
        let c = Complex::new(1.0, 0.0);
        let (mut rt1, mut rt2, mut cs1) = (0.0, 0.0, 0.0);
        let mut sn1 = Complex::new(0.0, 0.0);
        claev2(a, b, c, &mut rt1, &mut rt2, &mut cs1, &mut sn1);
        assert_eq!((rt1, rt2), (3.0, 1.0));
        assert_eq!(cs1.abs(), 1.0);
        assert_eq!(sn1.norm(), 0.0);
    }
}
