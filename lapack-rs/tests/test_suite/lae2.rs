//! Unit tests for `lae2`, with expected values taken from reference LAPACK
//! `SLAE2`/`DLAE2`.

#[cfg(test)]
mod tests {
    // Exact comparisons: every value below is exactly representable.
    #![allow(clippy::float_cmp)]
    // Invariant checks keep multiply-adds unfused on purpose.
    #![allow(clippy::suboptimal_flops)]

    use lapack_rs::lae2::{dlae2, slae2};

    /// A diagonal matrix has its diagonal entries as eigenvalues, ordered by
    /// absolute value.
    #[test]
    fn diagonal_matrix() {
        let (mut rt1, mut rt2) = (0.0_f64, 0.0);
        // [[3, 0], [0, 1]] -> eigenvalues 3 and 1.
        dlae2(3.0, 0.0, 1.0, &mut rt1, &mut rt2);
        assert_eq!((rt1, rt2), (3.0, 1.0));
    }

    /// A symmetric example with known eigenvalues: [[2, 1], [1, 2]] has
    /// eigenvalues 3 and 1.
    #[test]
    fn known_symmetric_case() {
        let (mut rt1, mut rt2) = (0.0_f64, 0.0);
        dlae2(2.0, 1.0, 2.0, &mut rt1, &mut rt2);
        assert_eq!(rt1, 3.0);
        assert_eq!(rt2, 1.0);
    }

    /// `rt1` is the eigenvalue of larger absolute value even when it is
    /// negative: [[-3, 0], [0, -1]] gives rt1 = -3, rt2 = -1.
    #[test]
    fn larger_absolute_value_may_be_negative() {
        let (mut rt1, mut rt2) = (0.0_f32, 0.0);
        slae2(-3.0, 0.0, -1.0, &mut rt1, &mut rt2);
        assert_eq!(rt1, -3.0);
        assert_eq!(rt2, -1.0);
    }

    /// A traceless matrix (`a + c == 0`) has eigenvalues `+/- rt/2`.
    #[test]
    fn traceless_matrix_is_plus_minus() {
        let (mut rt1, mut rt2) = (0.0_f64, 0.0);
        // [[0, 1], [1, 0]] -> eigenvalues +1, -1.
        dlae2(0.0, 1.0, 0.0, &mut rt1, &mut rt2);
        assert_eq!(rt1, 1.0);
        assert_eq!(rt2, -1.0);
    }

    /// The eigenvalues satisfy trace and determinant: rt1 + rt2 = a + c and
    /// rt1 * rt2 = a*c - b^2.
    #[test]
    fn trace_and_determinant_hold() {
        let (a, b, c) = (5.0_f64, 2.0, 1.0);
        let (mut rt1, mut rt2) = (0.0, 0.0);
        dlae2(a, b, c, &mut rt1, &mut rt2);
        let det = a * c - b.powi(2);
        assert!((rt1 + rt2 - (a + c)).abs() < 1e-12);
        assert!((rt1 * rt2 - det).abs() < 1e-12);
    }
}
