//! Unit tests for `laqr1`, with expected values hand-computed by forming
//! `K = (H - s1*I)*(H - s2*I)` directly and dividing its first column by
//! the same scaling sum `S` the reference computes (`V = K(:,1) / S`).

#[cfg(test)]
mod tests {
    // Exact comparison: n=1 leaves v untouched, no rounding involved.
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::laqr1::{dlaqr1, zlaqr1};
    use num_core::complex::Complex;

    /// `H = [[4,1],[2,3]]`, real shifts `sr1=1, sr2=0`.
    /// `K = (H-I)*H = [[14,6],[12,8]]`, `S = |4-0|+0+|2| = 6`.
    /// `V = K(:,1)/S = [14/6, 12/6] = [7/3, 2]`.
    #[test]
    fn hand_computed_two_by_two_real_shifts() {
        let h = FortranArray::new(&[4.0, 2.0, 1.0, 3.0_f64], &[2, 2]);
        let mut v = FortranArray::new(&[0.0_f64; 2], &[2]);
        dlaqr1(2, &h, 2, 1.0, 0.0, 0.0, 0.0, &mut v);
        assert!((v[1_i32] - 7.0 / 3.0).abs() < 1e-12);
        assert!((v[2_i32] - 2.0).abs() < 1e-12);
    }

    /// Same `H`, a genuine complex-conjugate shift pair `2+i`, `2-i`.
    /// `K = (H-2I)^2 + I = [[7,3],[6,4]]`,
    /// `S = |4-2|+|-1|+|2| = 5`, `V = [7/5, 6/5] = [1.4, 1.2]`.
    #[test]
    fn hand_computed_two_by_two_complex_conjugate_shifts() {
        let h = FortranArray::new(&[4.0, 2.0, 1.0, 3.0_f64], &[2, 2]);
        let mut v = FortranArray::new(&[0.0_f64; 2], &[2]);
        dlaqr1(2, &h, 2, 2.0, 1.0, 2.0, -1.0, &mut v);
        assert!((v[1_i32] - 1.4).abs() < 1e-12);
        assert!((v[2_i32] - 1.2).abs() < 1e-12);
    }

    /// `H = [[4,1,0],[2,3,1],[0,1,5]]`, real shifts `sr1=1, sr2=0`.
    /// `K = (H-I)*H`, first column `[14,12,2]`, `S = |4|+0+|2|+|0| = 6`.
    /// `V = [7/3, 2, 1/3]`.
    #[test]
    fn hand_computed_three_by_three_real_shifts() {
        let h = FortranArray::new(&[4.0, 2.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 5.0_f64], &[3, 3]);
        let mut v = FortranArray::new(&[0.0_f64; 3], &[3]);
        dlaqr1(3, &h, 3, 1.0, 0.0, 0.0, 0.0, &mut v);
        assert!((v[1_i32] - 7.0 / 3.0).abs() < 1e-12);
        assert!((v[2_i32] - 2.0).abs() < 1e-12);
        assert!((v[3_i32] - 1.0 / 3.0).abs() < 1e-12);
    }

    /// `n` outside `{2, 3}` is a no-op.
    #[test]
    fn unsupported_n_is_a_no_op() {
        let h = FortranArray::new(&[1.0_f64], &[1, 1]);
        let mut v = FortranArray::new(&[9.0_f64], &[1]);
        dlaqr1(1, &h, 1, 0.0, 0.0, 0.0, 0.0, &mut v);
        assert_eq!(v[1_i32], 9.0);
    }

    /// `zlaqr1` (complex form, taking `s1`/`s2` as single complex shifts
    /// rather than four separate reals) on the same conjugate-pair
    /// problem as `hand_computed_two_by_two_complex_conjugate_shifts`,
    /// with `H` embedded as real-valued complex - should recover the same
    /// real result.
    #[test]
    fn complex_form_matches_real_form_on_a_real_problem() {
        let h = FortranArray::new(
            &[
                Complex::new(4.0_f64, 0.0),
                Complex::new(2.0, 0.0),
                Complex::new(1.0, 0.0),
                Complex::new(3.0, 0.0),
            ],
            &[2, 2],
        );
        let mut v = FortranArray::new(&[Complex::new(0.0_f64, 0.0); 2], &[2]);
        zlaqr1(
            2,
            &h,
            2,
            Complex::new(2.0, 1.0),
            Complex::new(2.0, -1.0),
            &mut v,
        );
        assert!((v[1_i32] - Complex::new(1.4, 0.0)).norm() < 1e-12);
        assert!((v[2_i32] - Complex::new(1.2, 0.0)).norm() < 1e-12);
    }
}
