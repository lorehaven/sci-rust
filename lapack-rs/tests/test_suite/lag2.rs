//! Unit tests for `lag2`. Correctness is checked against the generalized
//! eigenvalue problem's own defining property (`det(A - lambda*B) = 0`),
//! not by re-deriving the reference's internal van Loan branch arithmetic.

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp, clippy::suboptimal_flops)]

    use fortran_array::prelude::*;
    use lapack_rs::lag2::{dlag2, slag2};
    use lapack_rs::lamch::{MachineParam, dlamch};

    #[allow(clippy::too_many_arguments)]
    fn run(
        a11: f64,
        a12: f64,
        a21: f64,
        a22: f64,
        b11: f64,
        b12: f64,
        b22: f64,
    ) -> (f64, f64, f64, f64, f64) {
        let a = FortranArray::new(&[a11, a21, a12, a22], &[2, 2]);
        let b = FortranArray::new(&[b11, 0.0, b12, b22], &[2, 2]);
        let safmin = dlamch(MachineParam::SafeMin);
        let (mut scale1, mut scale2, mut wr1, mut wr2, mut wi) = (0.0, 0.0, 0.0, 0.0, 0.0);
        dlag2(
            &a,
            2,
            &b,
            2,
            safmin,
            &mut scale1,
            &mut scale2,
            &mut wr1,
            &mut wr2,
            &mut wi,
        );
        (scale1, scale2, wr1, wr2, wi)
    }

    /// `det(A - lambda*B)` should vanish for `lambda = wr/scale`.
    fn det_residual(
        a11: f64,
        a12: f64,
        a21: f64,
        a22: f64,
        b11: f64,
        b12: f64,
        b22: f64,
        lambda: f64,
    ) -> f64 {
        let m00 = a11 - lambda * b11;
        let m01 = a12 - lambda * b12;
        let m10 = a21;
        let m11 = a22 - lambda * b22;
        m00 * m11 - m01 * m10
    }

    /// `B = I` reduces the pencil to the standard eigenvalue problem for
    /// `A = [[4,1],[2,3]]`, whose eigenvalues are `{5, 2}` (trace `7`, det
    /// `10`, discriminant `9`) - the same matrix used in `lanv2`'s
    /// `real_distinct_eigenvalues` test.
    #[test]
    fn real_distinct_eigenvalues_with_identity_b() {
        let (scale1, scale2, wr1, wr2, wi) = run(4.0, 1.0, 2.0, 3.0, 1.0, 0.0, 1.0);
        assert_eq!(wi, 0.0);
        assert!(scale1 != 0.0 && scale2 != 0.0);

        let lambda1 = wr1 / scale1;
        let lambda2 = wr2 / scale2;
        assert!(det_residual(4.0, 1.0, 2.0, 3.0, 1.0, 0.0, 1.0, lambda1).abs() < 1e-9);
        assert!(det_residual(4.0, 1.0, 2.0, 3.0, 1.0, 0.0, 1.0, lambda2).abs() < 1e-9);

        let mut roots = [lambda1, lambda2];
        roots.sort_by(|x, y| x.partial_cmp(y).unwrap());
        assert!((roots[0] - 2.0).abs() < 1e-9);
        assert!((roots[1] - 5.0).abs() < 1e-9);
    }

    /// `B = I`, `A = [[0,1],[-1,0]]`: standard eigenvalues `+/- i`.
    #[test]
    fn complex_conjugate_eigenvalues_with_identity_b() {
        let (scale1, scale2, wr1, wr2, wi) = run(0.0, 1.0, -1.0, 0.0, 1.0, 0.0, 1.0);
        assert!(wi > 0.0, "wi must be positive by convention");
        assert_eq!(wr1, wr2);
        assert_eq!(scale1, scale2);
        assert!((wr1 / scale1).abs() < 1e-9, "real part should be ~0");
        assert!((wi / scale1 - 1.0).abs() < 1e-9, "|imag part| should be ~1");
    }

    /// A non-identity `B`: `A = [[3,1],[0,2]]`, `B = [[1,0],[0,2]]`
    /// (upper triangular, as the reference requires). Generalized
    /// eigenvalues solve `det(A - lambda*B) = (3-lambda)(2-2*lambda) = 0`,
    /// i.e. `lambda = {3, 1}`.
    #[test]
    fn real_eigenvalues_with_nontrivial_b() {
        let (scale1, scale2, wr1, wr2, wi) = run(3.0, 1.0, 0.0, 2.0, 1.0, 0.0, 2.0);
        assert_eq!(wi, 0.0);
        let lambda1 = wr1 / scale1;
        let lambda2 = wr2 / scale2;
        let mut roots = [lambda1, lambda2];
        roots.sort_by(|x, y| x.partial_cmp(y).unwrap());
        assert!((roots[0] - 1.0).abs() < 1e-9);
        assert!((roots[1] - 3.0).abs() < 1e-9);
    }

    /// `slag2` is `dlag2`'s single-precision counterpart, checked on the
    /// same real-eigenvalue problem as
    /// `real_distinct_eigenvalues_with_identity_b`.
    #[test]
    fn slag2_matches_dlag2_at_single_precision() {
        let a = FortranArray::new(&[4.0_f32, 2.0, 1.0, 3.0], &[2, 2]);
        let b = FortranArray::new(&[1.0_f32, 0.0, 0.0, 1.0], &[2, 2]);
        let safmin = f32::MIN_POSITIVE;
        let (mut scale1, mut scale2, mut wr1, mut wr2, mut wi) = (0.0_f32, 0.0, 0.0, 0.0, 0.0);
        slag2(
            &a,
            2,
            &b,
            2,
            safmin,
            &mut scale1,
            &mut scale2,
            &mut wr1,
            &mut wr2,
            &mut wi,
        );
        assert_eq!(wi, 0.0);
        let mut roots = [wr1 / scale1, wr2 / scale2];
        roots.sort_by(|x, y| x.partial_cmp(y).unwrap());
        assert!((roots[0] - 2.0).abs() < 1e-4);
        assert!((roots[1] - 5.0).abs() < 1e-4);
    }
}
