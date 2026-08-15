//! Unit tests for `gesc2`, run together with `getc2` (the pair are always
//! used together in the reference: `getc2` factors, `gesc2` solves) since
//! `gesc2`'s correctness is naturally checked against the *original*
//! system `A*X = scale*RHS`, not against `getc2`'s internal factors.

#[cfg(test)]
mod tests {
    use fortran_array::prelude::*;
    use lapack_rs::gesc2::dgesc2;
    use lapack_rs::getc2::dgetc2;

    /// `A = [[2,1,1],[4,3,3],[8,7,9]]`, `x_true = [1,2,3]`,
    /// `b = A*x_true = [7,19,49]`. Factor with `getc2`, solve with
    /// `gesc2`, and check `A*X ≈ scale*b` against the *original* `A`/`b`
    /// (copied before `getc2` overwrites `A` in place).
    #[test]
    fn round_trip_solves_a_well_conditioned_system() {
        let a_data = [2.0, 4.0, 8.0, 1.0, 3.0, 7.0, 1.0, 3.0, 9.0_f64];
        let a_orig = a_data;
        let mut a = FortranArray::new(&a_data, &[3, 3]);
        let mut ipiv = FortranArray::new(&[0_i32; 3], &[3]);
        let mut jpiv = FortranArray::new(&[0_i32; 3], &[3]);

        let info = dgetc2(3, &mut a, 3, &mut ipiv, &mut jpiv);
        assert_eq!(info, 0, "A is well-conditioned, no perturbation expected");

        let b = [7.0, 19.0, 49.0_f64];
        let mut rhs = FortranArray::new(&b, &[3]);
        let scale = dgesc2(3, &a, 3, &mut rhs, &ipiv, &jpiv);
        assert!(scale > 0.0 && scale <= 1.0);

        // A_orig * X should equal scale * b.
        let x = rhs.get_data();
        for row in 0..3 {
            let mut sum = 0.0;
            for col in 0..3 {
                sum += a_orig[row + col * 3] * x[col];
            }
            assert!(
                (sum - scale * b[row]).abs() < 1e-9,
                "row {row}: {sum} vs {}",
                scale * b[row]
            );
        }

        // For this well-scaled problem no overflow protection should have
        // kicked in, so scale should be exactly 1 and X should recover
        // x_true = [1,2,3] directly.
        assert!((scale - 1.0).abs() < 1e-12);
        assert!((x[0] - 1.0).abs() < 1e-9);
        assert!((x[1] - 2.0).abs() < 1e-9);
        assert!((x[2] - 3.0).abs() < 1e-9);
    }

    /// A second, independent system: `A = [[4,-2,1],[0,3,-1],[0,0,2]]`
    /// (already upper triangular, so `getc2` should find the trivial
    /// pivoting), `x_true = [2,-1,3]`,
    /// `b = [4*2-2*-1+1*3, 3*-1-1*3, 2*3] = [13, -6, 6]`.
    #[test]
    fn round_trip_on_a_second_system() {
        let a_data = [4.0, 0.0, 0.0, -2.0, 3.0, 0.0, 1.0, -1.0, 2.0_f64];
        let a_orig = a_data;
        let mut a = FortranArray::new(&a_data, &[3, 3]);
        let mut ipiv = FortranArray::new(&[0_i32; 3], &[3]);
        let mut jpiv = FortranArray::new(&[0_i32; 3], &[3]);
        let info = dgetc2(3, &mut a, 3, &mut ipiv, &mut jpiv);
        assert_eq!(info, 0);

        let b = [13.0, -6.0, 6.0_f64];
        let mut rhs = FortranArray::new(&b, &[3]);
        let scale = dgesc2(3, &a, 3, &mut rhs, &ipiv, &jpiv);

        let x = rhs.get_data();
        for row in 0..3 {
            let mut sum = 0.0;
            for col in 0..3 {
                sum += a_orig[row + col * 3] * x[col];
            }
            assert!((sum - scale * b[row]).abs() < 1e-9);
        }
    }
}
