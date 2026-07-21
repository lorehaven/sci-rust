#[cfg(test)]
mod tests {
    use rstest::rstest;
    use std::fmt::Debug;

    use lapack_rs::laesy::*;

    type LaesyFn<N> = fn(N, N, N, &mut N, &mut N, &mut N, &mut N, &mut N);

    // Helper function to check if eigenvalues/eigenvectors are correct
    fn verify_eigendecomposition<T>(
        a: num::complex::Complex<T>,
        b: num::complex::Complex<T>,
        c: num::complex::Complex<T>,
        rt1: num::complex::Complex<T>,
        rt2: num::complex::Complex<T>,
        evscal: num::complex::Complex<T>,
        cs1: num::complex::Complex<T>,
        sn1: num::complex::Complex<T>,
        tolerance: T,
    ) where
        T: num::traits::Float + Debug,
    {
        // Check eigenvalues are ordered by magnitude
        assert!(rt1.norm() >= rt2.norm() - tolerance);

        // If eigenvectors were computed (evscal != 0)
        if evscal.norm() > T::zero() {
            // Verify eigenvector normalization. The matrix is complex
            // *symmetric*, and laesy scales X so that X * X**T = I (not
            // X * X**H = I), so the identity is cs1**2 + sn1**2 = 1 in
            // complex arithmetic -- no conjugation.
            let norm_sq = cs1 * cs1 + sn1 * sn1;
            assert!(
                (norm_sq - num::complex::Complex::new(T::one(), T::zero())).norm() < tolerance,
                "cs1**2 + sn1**2 = {norm_sq:?} differs from 1 by more than tolerance {tolerance:?}",
            );

            // Verify eigenvector equation: (A - rt1*I) * v1 = 0
            // where v1 = [cs1, sn1]^T
            let diff1 = (a - rt1) * cs1 + b * sn1;
            let diff2 = b * cs1 + (c - rt1) * sn1;
            assert!(
                diff1.norm() < tolerance,
                "First eigenvector equation residual {:?} exceeds tolerance {tolerance:?}",
                diff1.norm(),
            );
            assert!(
                diff2.norm() < tolerance,
                "Second eigenvector equation residual {:?} exceeds tolerance {tolerance:?}",
                diff2.norm(),
            );
        }
    }

    // ========== Test: Diagonal Matrix (b = 0) ==========

    #[rstest]
    #[case::c32_laesy(claesy)]
    #[case::c64_laesy(zlaesy)]
    fn test_diagonal_matrix<T: num::traits::Float + num::NumCast + Debug>(
        #[case] laesy_fn: LaesyFn<num::complex::Complex<T>>,
    ) {
        let a = num::complex::Complex::new(num::cast(3.0).unwrap(), num::cast(0.0).unwrap());
        let b = num::complex::Complex::new(num::cast(0.0).unwrap(), num::cast(0.0).unwrap());
        let c = num::complex::Complex::new(num::cast(1.0).unwrap(), num::cast(0.0).unwrap());

        let mut rt1 = num::complex::Complex::new(T::zero(), T::zero());
        let mut rt2 = num::complex::Complex::new(T::zero(), T::zero());
        let mut evscal = num::complex::Complex::new(T::zero(), T::zero());
        let mut cs1 = num::complex::Complex::new(T::zero(), T::zero());
        let mut sn1 = num::complex::Complex::new(T::zero(), T::zero());

        laesy_fn(a, b, c, &mut rt1, &mut rt2, &mut evscal, &mut cs1, &mut sn1);

        // For diagonal matrix, eigenvalues should be a and c
        assert!(rt1 == a); // rt1 should be 3 (larger)
        assert!(rt2 == c); // rt2 should be 1 (smaller)

        // Eigenvectors: cs1 = 1, sn1 = 0 for first eigenvector
        assert!((cs1.re - num::cast::<f32, T>(1.0).unwrap()).abs() < num::cast(1e-5).unwrap());
        assert!((sn1.re - num::cast::<f32, T>(0.0).unwrap()).abs() < num::cast(1e-5).unwrap());
    }

    #[rstest]
    #[case::c32_laesy(claesy)]
    #[case::c64_laesy(zlaesy)]
    fn test_diagonal_matrix_swapped<T: num::traits::Float + num::NumCast + Debug>(
        #[case] laesy_fn: LaesyFn<num::complex::Complex<T>>,
    ) {
        // Test case where c > a (should swap)
        let a = num::complex::Complex::new(num::cast(1.0).unwrap(), num::cast(0.0).unwrap());
        let b = num::complex::Complex::new(num::cast(0.0).unwrap(), num::cast(0.0).unwrap());
        let c = num::complex::Complex::new(num::cast(3.0).unwrap(), num::cast(0.0).unwrap());

        let mut rt1 = num::complex::Complex::new(T::zero(), T::zero());
        let mut rt2 = num::complex::Complex::new(T::zero(), T::zero());
        let mut evscal = num::complex::Complex::new(T::zero(), T::zero());
        let mut cs1 = num::complex::Complex::new(T::zero(), T::zero());
        let mut sn1 = num::complex::Complex::new(T::zero(), T::zero());

        laesy_fn(a, b, c, &mut rt1, &mut rt2, &mut evscal, &mut cs1, &mut sn1);

        // rt1 should be 3 (larger), rt2 should be 1 (smaller)
        assert!(rt1 == c);
        assert!(rt2 == a);

        // Eigenvectors should be swapped: cs1 = 0, sn1 = 1
        assert!((cs1.re - num::cast::<f32, T>(0.0).unwrap()).abs() < num::cast(1e-5).unwrap());
        assert!((sn1.re - num::cast::<f32, T>(1.0).unwrap()).abs() < num::cast(1e-5).unwrap());
    }

    // ========== Test: Simple Non-Diagonal Matrix ==========

    #[rstest]
    #[case::c32_laesy(claesy)]
    #[case::c64_laesy(zlaesy)]
    fn test_simple_matrix<T: num::traits::Float + num::NumCast + Debug>(
        #[case] laesy_fn: LaesyFn<num::complex::Complex<T>>,
    ) {
        // Matrix: [2, 1]
        //         [1, 2]
        // Eigenvalues: 3, 1
        let a = num::complex::Complex::new(num::cast(2.0).unwrap(), num::cast(0.0).unwrap());
        let b = num::complex::Complex::new(num::cast(1.0).unwrap(), num::cast(0.0).unwrap());
        let c = num::complex::Complex::new(num::cast(2.0).unwrap(), num::cast(0.0).unwrap());

        let mut rt1 = num::complex::Complex::new(T::zero(), T::zero());
        let mut rt2 = num::complex::Complex::new(T::zero(), T::zero());
        let mut evscal = num::complex::Complex::new(T::zero(), T::zero());
        let mut cs1 = num::complex::Complex::new(T::zero(), T::zero());
        let mut sn1 = num::complex::Complex::new(T::zero(), T::zero());

        laesy_fn(a, b, c, &mut rt1, &mut rt2, &mut evscal, &mut cs1, &mut sn1);

        // Check eigenvalues
        let tolerance = num::cast(1e-5).unwrap();
        assert!((rt1.re - num::cast::<f32, T>(3.0).unwrap()).abs() < tolerance);
        assert!((rt2.re - num::cast::<f32, T>(1.0).unwrap()).abs() < tolerance);

        // Eigenvectors should be computed (evscal != 0)
        assert!(evscal.norm() > T::zero());

        // Verify eigendecomposition
        verify_eigendecomposition(a, b, c, rt1, rt2, evscal, cs1, sn1, tolerance);
    }

    // ========== Test: Identity Matrix ==========

    #[rstest]
    #[case::c32_laesy(claesy)]
    #[case::c64_laesy(zlaesy)]
    fn test_identity_matrix<T: num::traits::Float + num::NumCast + Debug>(
        #[case] laesy_fn: LaesyFn<num::complex::Complex<T>>,
    ) {
        // Matrix: [1, 0]
        //         [0, 1]
        let a = num::complex::Complex::new(num::cast(1.0).unwrap(), num::cast(0.0).unwrap());
        let b = num::complex::Complex::new(num::cast(0.0).unwrap(), num::cast(0.0).unwrap());
        let c = num::complex::Complex::new(num::cast(1.0).unwrap(), num::cast(0.0).unwrap());

        let mut rt1 = num::complex::Complex::new(T::zero(), T::zero());
        let mut rt2 = num::complex::Complex::new(T::zero(), T::zero());
        let mut evscal = num::complex::Complex::new(T::zero(), T::zero());
        let mut cs1 = num::complex::Complex::new(T::zero(), T::zero());
        let mut sn1 = num::complex::Complex::new(T::zero(), T::zero());

        laesy_fn(a, b, c, &mut rt1, &mut rt2, &mut evscal, &mut cs1, &mut sn1);

        // Both eigenvalues should be 1
        assert!(rt1 == a);
        assert!(rt2 == c);
    }

    // ========== Test: Matrix with Negative Eigenvalues ==========

    #[rstest]
    #[case::c32_laesy(claesy)]
    #[case::c64_laesy(zlaesy)]
    fn test_negative_eigenvalues<T: num::traits::Float + num::NumCast + Debug>(
        #[case] laesy_fn: LaesyFn<num::complex::Complex<T>>,
    ) {
        // Matrix: [-2, 1]
        //         [ 1, -2]
        // Eigenvalues: -1, -3
        let a = num::complex::Complex::new(num::cast(-2.0).unwrap(), num::cast(0.0).unwrap());
        let b = num::complex::Complex::new(num::cast(1.0).unwrap(), num::cast(0.0).unwrap());
        let c = num::complex::Complex::new(num::cast(-2.0).unwrap(), num::cast(0.0).unwrap());

        let mut rt1 = num::complex::Complex::new(T::zero(), T::zero());
        let mut rt2 = num::complex::Complex::new(T::zero(), T::zero());
        let mut evscal = num::complex::Complex::new(T::zero(), T::zero());
        let mut cs1 = num::complex::Complex::new(T::zero(), T::zero());
        let mut sn1 = num::complex::Complex::new(T::zero(), T::zero());

        laesy_fn(a, b, c, &mut rt1, &mut rt2, &mut evscal, &mut cs1, &mut sn1);

        let tolerance = num::cast(1e-5).unwrap();
        // rt1 should have larger magnitude (-3)
        assert!((rt1.re - num::cast::<f32, T>(-3.0).unwrap()).abs() < tolerance);
        assert!((rt2.re - num::cast::<f32, T>(-1.0).unwrap()).abs() < tolerance);

        verify_eigendecomposition(a, b, c, rt1, rt2, evscal, cs1, sn1, tolerance);
    }

    // ========== Test: Matrix with Complex Values ==========

    #[rstest]
    #[case::c32_laesy(claesy)]
    #[case::c64_laesy(zlaesy)]
    fn test_complex_matrix<T: num::traits::Float + num::NumCast + Debug>(
        #[case] laesy_fn: LaesyFn<num::complex::Complex<T>>,
    ) {
        // Matrix with complex entries
        let a = num::complex::Complex::new(num::cast(1.0).unwrap(), num::cast(1.0).unwrap());
        let b = num::complex::Complex::new(num::cast(0.5).unwrap(), num::cast(0.5).unwrap());
        let c = num::complex::Complex::new(num::cast(2.0).unwrap(), num::cast(1.0).unwrap());

        let mut rt1 = num::complex::Complex::new(T::zero(), T::zero());
        let mut rt2 = num::complex::Complex::new(T::zero(), T::zero());
        let mut evscal = num::complex::Complex::new(T::zero(), T::zero());
        let mut cs1 = num::complex::Complex::new(T::zero(), T::zero());
        let mut sn1 = num::complex::Complex::new(T::zero(), T::zero());

        laesy_fn(a, b, c, &mut rt1, &mut rt2, &mut evscal, &mut cs1, &mut sn1);

        // Use larger tolerance for complex matrices
        let tolerance = num::cast(1e-4).unwrap();

        // Verify ordering by magnitude
        assert!(rt1.norm() >= rt2.norm() - tolerance);

        // If eigenvectors computed, verify them
        if evscal.norm() > T::zero() {
            verify_eigendecomposition(a, b, c, rt1, rt2, evscal, cs1, sn1, tolerance);
        }
    }

    /// Ground truth from reference LAPACK CLAESY with
    /// a=(1,2), b=(0.5,-0.3), c=(-1,1). This pins the eigenvector outputs,
    /// which depend on T = sqrt(1 + sn1**2) being evaluated in *complex*
    /// arithmetic rather than on |sn1|.
    #[rstest]
    #[case::c32_laesy(claesy)]
    #[case::c64_laesy(zlaesy)]
    fn test_matches_reference_lapack<T: num::traits::Float + num::NumCast + Debug>(
        #[case] laesy_fn: LaesyFn<num::complex::Complex<T>>,
    ) {
        let a = num::complex::Complex::new(num::cast(1.0).unwrap(), num::cast(2.0).unwrap());
        let b = num::complex::Complex::new(num::cast(0.5).unwrap(), num::cast(-0.3).unwrap());
        let c = num::complex::Complex::new(num::cast(-1.0).unwrap(), num::cast(1.0).unwrap());

        let mut rt1 = num::complex::Complex::new(T::zero(), T::zero());
        let mut rt2 = num::complex::Complex::new(T::zero(), T::zero());
        let mut evscal = num::complex::Complex::new(T::zero(), T::zero());
        let mut cs1 = num::complex::Complex::new(T::zero(), T::zero());
        let mut sn1 = num::complex::Complex::new(T::zero(), T::zero());

        laesy_fn(a, b, c, &mut rt1, &mut rt2, &mut evscal, &mut cs1, &mut sn1);

        let tolerance: T = num::cast(1e-5).unwrap();
        let expect = |re: f64, im: f64| {
            num::complex::Complex::new(
                num::cast::<f64, T>(re).unwrap(),
                num::cast::<f64, T>(im).unwrap(),
            )
        };

        assert!(
            (rt1 - expect(1.014_417_41, 1.845_025_54)).norm() < tolerance,
            "rt1 = {rt1:?}"
        );
        assert!(
            (rt2 - expect(-1.014_417_41, 1.154_974_46)).norm() < tolerance,
            "rt2 = {rt2:?}"
        );
        assert!(
            (evscal - expect(1.009_030_34, 0.034_999_97)).norm() < tolerance,
            "evscal = {evscal:?}"
        );
        assert!(
            (cs1 - expect(1.009_030_34, 0.034_999_97)).norm() < tolerance,
            "cs1 = {cs1:?}"
        );
        assert!(
            (sn1 - expect(0.166_901_92, -0.211_597_49)).norm() < tolerance,
            "sn1 = {sn1:?}"
        );

        verify_eigendecomposition(a, b, c, rt1, rt2, evscal, cs1, sn1, tolerance);
    }

    // ========== Test: Large Off-Diagonal Element ==========

    #[rstest]
    #[case::c32_laesy(claesy)]
    #[case::c64_laesy(zlaesy)]
    fn test_large_off_diagonal<T: num::traits::Float + num::NumCast + Debug>(
        #[case] laesy_fn: LaesyFn<num::complex::Complex<T>>,
    ) {
        // Matrix: [1,  10]
        //         [10,  1]
        // Eigenvalues: 11, -9
        let a = num::complex::Complex::new(num::cast(1.0).unwrap(), num::cast(0.0).unwrap());
        let b = num::complex::Complex::new(num::cast(10.0).unwrap(), num::cast(0.0).unwrap());
        let c = num::complex::Complex::new(num::cast(1.0).unwrap(), num::cast(0.0).unwrap());

        let mut rt1 = num::complex::Complex::new(T::zero(), T::zero());
        let mut rt2 = num::complex::Complex::new(T::zero(), T::zero());
        let mut evscal = num::complex::Complex::new(T::zero(), T::zero());
        let mut cs1 = num::complex::Complex::new(T::zero(), T::zero());
        let mut sn1 = num::complex::Complex::new(T::zero(), T::zero());

        laesy_fn(a, b, c, &mut rt1, &mut rt2, &mut evscal, &mut cs1, &mut sn1);

        let tolerance = num::cast(1e-5).unwrap();
        assert!((rt1.re - num::cast::<f32, T>(11.0).unwrap()).abs() < tolerance);
        assert!((rt2.re - num::cast::<f32, T>(-9.0).unwrap()).abs() < tolerance);

        verify_eigendecomposition(a, b, c, rt1, rt2, evscal, cs1, sn1, tolerance);
    }

    // ========== Test: Small Off-Diagonal Element ==========

    #[rstest]
    #[case::c32_laesy(claesy)]
    #[case::c64_laesy(zlaesy)]
    fn test_small_off_diagonal<T: num::traits::Float + num::NumCast + Debug>(
        #[case] laesy_fn: LaesyFn<num::complex::Complex<T>>,
    ) {
        // Matrix: [5,    0.01]
        //         [0.01, 3   ]
        let a = num::complex::Complex::new(num::cast(5.0).unwrap(), num::cast(0.0).unwrap());
        let b = num::complex::Complex::new(num::cast(0.01).unwrap(), num::cast(0.0).unwrap());
        let c = num::complex::Complex::new(num::cast(3.0).unwrap(), num::cast(0.0).unwrap());

        let mut rt1 = num::complex::Complex::new(T::zero(), T::zero());
        let mut rt2 = num::complex::Complex::new(T::zero(), T::zero());
        let mut evscal = num::complex::Complex::new(T::zero(), T::zero());
        let mut cs1 = num::complex::Complex::new(T::zero(), T::zero());
        let mut sn1 = num::complex::Complex::new(T::zero(), T::zero());

        laesy_fn(a, b, c, &mut rt1, &mut rt2, &mut evscal, &mut cs1, &mut sn1);

        let tolerance = num::cast(1e-4).unwrap();

        // Eigenvalues should be close to diagonal elements
        assert!((rt1.re - num::cast::<f32, T>(5.0).unwrap()).abs() < tolerance);
        assert!((rt2.re - num::cast::<f32, T>(3.0).unwrap()).abs() < tolerance);

        verify_eigendecomposition(a, b, c, rt1, rt2, evscal, cs1, sn1, tolerance);
    }

    // ========== Test: Zero Matrix ==========

    #[rstest]
    #[case::c32_laesy(claesy)]
    #[case::c64_laesy(zlaesy)]
    fn test_zero_matrix<T: num::traits::Float + num::NumCast + Debug>(
        #[case] laesy_fn: LaesyFn<num::complex::Complex<T>>,
    ) {
        let a = num::complex::Complex::new(T::zero(), T::zero());
        let b = num::complex::Complex::new(T::zero(), T::zero());
        let c = num::complex::Complex::new(T::zero(), T::zero());

        let mut rt1 = num::complex::Complex::new(T::zero(), T::zero());
        let mut rt2 = num::complex::Complex::new(T::zero(), T::zero());
        let mut evscal = num::complex::Complex::new(T::zero(), T::zero());
        let mut cs1 = num::complex::Complex::new(T::zero(), T::zero());
        let mut sn1 = num::complex::Complex::new(T::zero(), T::zero());

        laesy_fn(a, b, c, &mut rt1, &mut rt2, &mut evscal, &mut cs1, &mut sn1);

        // All eigenvalues should be zero
        assert!(rt1.re == T::zero());
        assert!(rt2.re == T::zero());
    }

    // ========== Test: Large SN1 Case ==========

    #[rstest]
    #[case::c32_laesy(claesy)]
    #[case::c64_laesy(zlaesy)]
    fn test_large_sn1<T: num::traits::Float + num::NumCast + Debug>(
        #[case] laesy_fn: LaesyFn<num::complex::Complex<T>>,
    ) {
        // Create a matrix where SN1 will be large (|SN1| > 1)
        // Matrix: [1,  0.1]
        //         [0.1, 5]
        let a = num::complex::Complex::new(num::cast(1.0).unwrap(), num::cast(0.0).unwrap());
        let b = num::complex::Complex::new(num::cast(0.1).unwrap(), num::cast(0.0).unwrap());
        let c = num::complex::Complex::new(num::cast(5.0).unwrap(), num::cast(0.0).unwrap());

        let mut rt1 = num::complex::Complex::new(T::zero(), T::zero());
        let mut rt2 = num::complex::Complex::new(T::zero(), T::zero());
        let mut evscal = num::complex::Complex::new(T::zero(), T::zero());
        let mut cs1 = num::complex::Complex::new(T::zero(), T::zero());
        let mut sn1 = num::complex::Complex::new(T::zero(), T::zero());

        laesy_fn(a, b, c, &mut rt1, &mut rt2, &mut evscal, &mut cs1, &mut sn1);

        let tolerance = num::cast(1e-5).unwrap();

        // Verify eigendecomposition
        if evscal.norm() > T::zero() {
            verify_eigendecomposition(a, b, c, rt1, rt2, evscal, cs1, sn1, tolerance);
        }
    }

    // ========== Test: Pure Imaginary Diagonal ==========

    #[rstest]
    #[case::c32_laesy(claesy)]
    #[case::c64_laesy(zlaesy)]
    fn test_pure_imaginary_diagonal<T: num::traits::Float + num::NumCast + Debug>(
        #[case] laesy_fn: LaesyFn<num::complex::Complex<T>>,
    ) {
        let a = num::complex::Complex::new(T::zero(), num::cast(2.0).unwrap());
        let b = num::complex::Complex::new(num::cast(1.0).unwrap(), T::zero());
        let c = num::complex::Complex::new(T::zero(), num::cast(1.0).unwrap());

        let mut rt1 = num::complex::Complex::new(T::zero(), T::zero());
        let mut rt2 = num::complex::Complex::new(T::zero(), T::zero());
        let mut evscal = num::complex::Complex::new(T::zero(), T::zero());
        let mut cs1 = num::complex::Complex::new(T::zero(), T::zero());
        let mut sn1 = num::complex::Complex::new(T::zero(), T::zero());

        laesy_fn(a, b, c, &mut rt1, &mut rt2, &mut evscal, &mut cs1, &mut sn1);

        let tolerance = num::cast(1e-5).unwrap();

        // Verify ordering by magnitude
        assert!(rt1.norm() >= rt2.norm());

        // If eigenvectors computed, verify them
        if evscal.norm() > T::zero() {
            verify_eigendecomposition(a, b, c, rt1, rt2, evscal, cs1, sn1, tolerance);
        }
    }
}
