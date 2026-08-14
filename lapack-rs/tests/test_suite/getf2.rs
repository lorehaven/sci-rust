//! Unit tests for `getf2`, with expected values taken from reference LAPACK
//! `SGETF2`/`DGETF2`/`CGETF2`/`ZGETF2`.

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::getf2::dgetf2;

    /// A matrix requiring a pivot: without it, `A(1,1) = 0` would divide by
    /// zero.
    /// ```text
    /// [ 0  1]
    /// [ 2  3]
    /// ```
    fn a_needs_pivot() -> FortranArray<f64> {
        FortranArray::new(&[0.0, 2.0, 1.0, 3.0], &[2, 2])
    }

    #[test]
    fn pivots_and_factors() {
        let mut a = a_needs_pivot();
        let mut ipiv = FortranArray::new(&[0_i32; 2], &[2]);
        let info = dgetf2(2, 2, &mut a, 2, &mut ipiv).unwrap();
        assert_eq!(info, 0);
        // Row 1 pivots with row 2: IPIV(1) = 2.
        assert_eq!(ipiv.get_data(), &[2, 2]);
        let d = a.get_data();
        // U = [[2,3],[0, 1 - 0*3/2]] = [[2,3],[0,1]]; L21 = 0/2 = 0.
        assert_eq!(d[0], 2.0); // U(1,1)
        assert_eq!(d[1], 0.0); // L(2,1)
        assert_eq!(d[2], 3.0); // U(1,2)
        assert_eq!(d[3], 1.0); // U(2,2)
    }

    #[test]
    fn reconstructs_a_via_p_l_u() {
        // A well-conditioned 3x3 with no special structure.
        let mut a = FortranArray::new(
            &[4.0, 2.0, 8.0, 3.0, 1.0, 7.0, 2.0, 9.0, 5.0],
            &[3, 3],
        );
        let a_orig = a.get_data().to_vec();
        let mut ipiv = FortranArray::new(&[0_i32; 3], &[3]);
        let info = dgetf2(3, 3, &mut a, 3, &mut ipiv).unwrap();
        assert_eq!(info, 0);

        // Reconstruct: apply the pivots to a copy of A, then check L*U
        // equals the pivoted A. L has an implicit unit diagonal.
        let mut permuted: [[f64; 3]; 3] = [[0.0; 3]; 3];
        for (i, row) in permuted.iter_mut().enumerate() {
            for (j, cell) in row.iter_mut().enumerate() {
                *cell = a_orig[i + j * 3];
            }
        }
        for (k, &piv) in ipiv.get_data().iter().enumerate() {
            let ip = piv.unsigned_abs() as usize - 1;
            permuted.swap(k, ip);
        }
        let lu = a.get_data();
        let l = |i: usize, j: usize| -> f64 {
            match i.cmp(&j) {
                std::cmp::Ordering::Equal => 1.0,
                std::cmp::Ordering::Greater => lu[i + j * 3],
                std::cmp::Ordering::Less => 0.0,
            }
        };
        let u = |i: usize, j: usize| -> f64 {
            if i <= j { lu[i + j * 3] } else { 0.0 }
        };
        for (i, row) in permuted.iter().enumerate() {
            for (j, &expected) in row.iter().enumerate() {
                let mut sum = 0.0;
                for k in 0..3 {
                    sum += l(i, k) * u(k, j);
                }
                assert!(
                    (sum - expected).abs() < 1e-10,
                    "mismatch at ({i},{j}): {sum} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn singular_matrix_reports_positive_info() {
        // Column 1 is entirely zero: U(1,1) must be exactly zero.
        let mut a = FortranArray::new(&[0.0, 0.0, 1.0, 2.0], &[2, 2]);
        let mut ipiv = FortranArray::new(&[0_i32; 2], &[2]);
        let info = dgetf2(2, 2, &mut a, 2, &mut ipiv).unwrap();
        assert_eq!(info, 1);
    }

    #[test]
    fn rejects_negative_m() {
        let mut a = FortranArray::new(&[0.0_f64], &[1, 1]);
        let mut ipiv = FortranArray::new(&[0_i32; 1], &[1]);
        let err = dgetf2(-1, 1, &mut a, 1, &mut ipiv).unwrap_err();
        assert_eq!(err.info(), -1);
    }

    #[test]
    fn rejects_lda_too_small() {
        let mut a = FortranArray::new(&[0.0_f64; 4], &[2, 2]);
        let mut ipiv = FortranArray::new(&[0_i32; 2], &[2]);
        let err = dgetf2(2, 2, &mut a, 1, &mut ipiv).unwrap_err();
        assert_eq!(err.info(), -4);
    }

    #[test]
    fn zero_dimension_is_a_no_op() {
        let mut a = FortranArray::new(&[0.0_f64; 1], &[1, 1]);
        let mut ipiv = FortranArray::new(&[0_i32; 1], &[1]);
        assert_eq!(dgetf2(0, 1, &mut a, 1, &mut ipiv).unwrap(), 0);
    }
}
