//! Unit tests for `las2`, with expected values taken from reference LAPACK
//! `SLAS2`/`DLAS2`.

#[cfg(test)]
mod tests {
    // Exact comparisons: every value below is exactly representable.
    #![allow(clippy::float_cmp)]
    // Invariant checks keep multiply-adds unfused on purpose.
    #![allow(clippy::suboptimal_flops)]

    use lapack_rs::las2::{dlas2, slas2};

    /// A diagonal matrix (`g == 0`) has its |diagonal| entries as singular
    /// values.
    #[test]
    fn diagonal_matrix() {
        let (mut ssmin, mut ssmax) = (0.0_f64, 0.0);
        // [[3, 0], [0, 4]] -> singular values 4 (max), 3 (min).
        dlas2(3.0, 0.0, 4.0, &mut ssmin, &mut ssmax);
        assert_eq!((ssmin, ssmax), (3.0, 4.0));
    }

    /// Singular values are non-negative regardless of the signs of the entries.
    #[test]
    fn singular_values_are_nonnegative() {
        let (mut ssmin, mut ssmax) = (0.0_f32, 0.0);
        slas2(-3.0, 0.0, -4.0, &mut ssmin, &mut ssmax);
        assert_eq!((ssmin, ssmax), (3.0, 4.0));
    }

    /// An all-zero matrix has both singular values zero.
    #[test]
    fn zero_matrix() {
        let (mut ssmin, mut ssmax) = (0.0_f64, 0.0);
        dlas2(0.0, 0.0, 0.0, &mut ssmin, &mut ssmax);
        assert_eq!((ssmin, ssmax), (0.0, 0.0));
    }

    /// The product of the singular values equals `|det|` and the sum of squares
    /// equals the Frobenius norm squared.
    #[test]
    fn matches_determinant_and_frobenius_norm() {
        let (f, g, h) = (2.0_f64, 3.0, 4.0);
        let (mut ssmin, mut ssmax) = (0.0, 0.0);
        dlas2(f, g, h, &mut ssmin, &mut ssmax);
        // det of [[f, g], [0, h]] is f*h; product of singular values = |f*h|.
        assert!((ssmin * ssmax - (f * h).abs()).abs() < 1e-12);
        // ssmin^2 + ssmax^2 = f^2 + g^2 + h^2.
        let fro = f * f + g * g + h * h;
        assert!((ssmin * ssmin + ssmax * ssmax - fro).abs() < 1e-12);
    }

    /// A dominant off-diagonal: [[0, 5], [0, 0]] has singular values 5 and 0.
    #[test]
    fn rank_one_off_diagonal() {
        let (mut ssmin, mut ssmax) = (0.0_f64, 0.0);
        dlas2(0.0, 5.0, 0.0, &mut ssmin, &mut ssmax);
        assert_eq!((ssmin, ssmax), (0.0, 5.0));
    }
}
