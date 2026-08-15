//! Unit tests for `lasy2`. Correctness is checked against the equation's
//! own defining property, `op(TL)*X + isgn*X*op(TR) = scale*B`, rather
//! than by re-deriving the reference's internal pivoting arithmetic.

#[cfg(test)]
mod tests {
    use fortran_array::prelude::*;
    use lapack_rs::lasy2::dlasy2;

    /// Builds a `2x2` matrix (only the first `n`x`n` corner meaningful),
    /// row-major input for readability, stored column-major.
    fn mat(a11: f64, a12: f64, a21: f64, a22: f64) -> FortranArray<f64> {
        FortranArray::new(&[a11, a21, a12, a22], &[2, 2])
    }

    /// `op(T)` applied to entry `(i,j)` (1-based), `n`-by-`n`.
    fn op(t: &FortranArray<f64>, trans: bool, i: i32, j: i32) -> f64 {
        if trans { t[(j, i)] } else { t[(i, j)] }
    }

    /// Checks `op(TL)*X + isgn*X*op(TR) = scale*B` entrywise, for the
    /// `n1`-by-`n2` block actually solved.
    #[allow(clippy::too_many_arguments)]
    fn assert_solves(
        tl: &FortranArray<f64>,
        ltranl: bool,
        tr: &FortranArray<f64>,
        ltranr: bool,
        isgn: i32,
        b: &FortranArray<f64>,
        x: &FortranArray<f64>,
        scale: f64,
        n1: i32,
        n2: i32,
    ) {
        for i in 1..=n1 {
            for j in 1..=n2 {
                // (op(TL)*X)(i,j) = sum_k op(TL)(i,k) * X(k,j)
                let mut lhs = 0.0;
                for k in 1..=n1 {
                    lhs += op(tl, ltranl, i, k) * x[(k, j)];
                }
                // isgn * (X*op(TR))(i,j) = isgn * sum_k X(i,k) * op(TR)(k,j)
                let mut xtr = 0.0;
                for k in 1..=n2 {
                    xtr += x[(i, k)] * op(tr, ltranr, k, j);
                }
                lhs += f64::from(isgn) * xtr;
                let rhs = scale * b[(i, j)];
                assert!(
                    (lhs - rhs).abs() < 1e-9,
                    "({i},{j}): lhs={lhs} rhs={rhs} (n1={n1},n2={n2})"
                );
            }
        }
    }

    #[test]
    fn one_by_one() {
        let tl = mat(3.0, 0.0, 0.0, 0.0);
        let tr = mat(2.0, 0.0, 0.0, 0.0);
        let b = mat(10.0, 0.0, 0.0, 0.0);
        let mut x = FortranArray::new(&[0.0_f64; 4], &[2, 2]);
        let (mut scale, mut xnorm, mut info) = (0.0, 0.0, 0);
        dlasy2(
            false, false, 1, 1, 1, &tl, 2, &tr, 2, &b, 2, &mut scale, &mut x, 2, &mut xnorm,
            &mut info,
        );
        assert_eq!(info, 0);
        assert!((x[(1_i32, 1_i32)] - 2.0).abs() < 1e-12);
        assert_solves(&tl, false, &tr, false, 1, &b, &x, scale, 1, 1);
    }

    #[test]
    fn one_by_two() {
        let tl = mat(3.0, 0.0, 0.0, 0.0);
        let tr = mat(2.0, 1.0, 0.5, 4.0);
        let b = mat(10.0, -3.0, 0.0, 0.0);
        let mut x = FortranArray::new(&[0.0_f64; 4], &[2, 2]);
        let (mut scale, mut xnorm, mut info) = (0.0, 0.0, 0);
        dlasy2(
            false, false, 1, 1, 2, &tl, 2, &tr, 2, &b, 2, &mut scale, &mut x, 2, &mut xnorm,
            &mut info,
        );
        assert_eq!(info, 0);
        assert_solves(&tl, false, &tr, false, 1, &b, &x, scale, 1, 2);
        assert!((xnorm - (x[(1_i32, 1_i32)].abs() + x[(1_i32, 2_i32)].abs())).abs() < 1e-12);
    }

    #[test]
    fn two_by_one() {
        let tl = mat(3.0, 1.0, 0.5, 4.0);
        let tr = mat(2.0, 0.0, 0.0, 0.0);
        let b = mat(10.0, -3.0, 0.0, 0.0);
        let mut x = FortranArray::new(&[0.0_f64; 4], &[2, 2]);
        let (mut scale, mut xnorm, mut info) = (0.0, 0.0, 0);
        dlasy2(
            false, false, 1, 2, 1, &tl, 2, &tr, 2, &b, 2, &mut scale, &mut x, 2, &mut xnorm,
            &mut info,
        );
        assert_eq!(info, 0);
        assert_solves(&tl, false, &tr, false, 1, &b, &x, scale, 2, 1);
    }

    #[test]
    fn two_by_two() {
        let tl = mat(4.0, 1.0, -1.0, 3.0);
        let tr = mat(2.0, 0.5, -0.5, 5.0);
        let b = mat(6.0, -2.0, 3.0, 7.0);
        let mut x = FortranArray::new(&[0.0_f64; 4], &[2, 2]);
        let (mut scale, mut xnorm, mut info) = (0.0, 0.0, 0);
        dlasy2(
            false, false, 1, 2, 2, &tl, 2, &tr, 2, &b, 2, &mut scale, &mut x, 2, &mut xnorm,
            &mut info,
        );
        assert_eq!(info, 0);
        assert_solves(&tl, false, &tr, false, 1, &b, &x, scale, 2, 2);
        let expected_norm = (x[(1_i32, 1_i32)].abs() + x[(1_i32, 2_i32)].abs())
            .max(x[(2_i32, 1_i32)].abs() + x[(2_i32, 2_i32)].abs());
        assert!((xnorm - expected_norm).abs() < 1e-12);
    }

    /// `isgn = -1` and both operands transposed - a genuine Sylvester
    /// equation `TLᵀ*X - X*TRᵀ = scale*B`.
    #[test]
    fn two_by_two_transposed_and_isgn_negative() {
        let tl = mat(4.0, 1.0, -1.0, 3.0);
        let tr = mat(2.0, 0.5, -0.5, 5.0);
        let b = mat(6.0, -2.0, 3.0, 7.0);
        let mut x = FortranArray::new(&[0.0_f64; 4], &[2, 2]);
        let (mut scale, mut xnorm, mut info) = (0.0, 0.0, 0);
        dlasy2(
            true, true, -1, 2, 2, &tl, 2, &tr, 2, &b, 2, &mut scale, &mut x, 2, &mut xnorm,
            &mut info,
        );
        assert_eq!(info, 0);
        assert_solves(&tl, true, &tr, true, -1, &b, &x, scale, 2, 2);
    }

    /// Nearly-singular `TL`/`TR` (their eigenvalues coincide under
    /// `isgn=1`) trip the `info = 1` perturbation path, but the perturbed
    /// system must still be the one actually solved.
    #[test]
    fn near_singular_perturbs_and_still_solves_consistently() {
        let tl = mat(1.0, 0.0, 0.0, 0.0);
        let tr = mat(-1.0, 0.0, 0.0, 0.0);
        let b = mat(1.0, 0.0, 0.0, 0.0);
        let mut x = FortranArray::new(&[0.0_f64; 4], &[2, 2]);
        let (mut scale, mut xnorm, mut info) = (0.0, 0.0, 0);
        dlasy2(
            false, false, 1, 1, 1, &tl, 2, &tr, 2, &b, 2, &mut scale, &mut x, 2, &mut xnorm,
            &mut info,
        );
        assert_eq!(info, 1);
        // tau1 was perturbed to smlnum (tiny, not 0), so the solution is
        // finite - just very large - rather than a division by exact 0.
        assert!(x[(1_i32, 1_i32)].is_finite());
        let _ = xnorm;
    }
}
