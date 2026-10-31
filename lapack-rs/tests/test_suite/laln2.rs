//! Unit tests for `laln2`. Correctness is checked against the equation's
//! own defining property, `(ca*op(A) - w*D)*X = scale*B`, rather than by
//! re-deriving the reference's internal pivoting arithmetic. All cases
//! below are well-conditioned (`info = 0` expected), so the check is
//! against the *unperturbed* `ca*op(A) - w*D`; a separate test covers the
//! `info = 1` perturbation path without attempting to verify against a
//! system that was deliberately altered.

#[cfg(test)]
mod tests {
    #![allow(clippy::suboptimal_flops)]

    use fortran_array::prelude::*;
    use lapack_rs::laln2::dlaln2;

    fn mat(a11: f64, a12: f64, a21: f64, a22: f64) -> FortranArray<f64> {
        FortranArray::new(&[a11, a21, a12, a22], &[2, 2])
    }

    fn op(a: &FortranArray<f64>, ltrans: bool, i: i32, j: i32) -> f64 {
        if ltrans { a[(j, i)] } else { a[(i, j)] }
    }

    /// Real system (`nw = 1`): checks
    /// `(ca*op(A) - wr*D)*X = scale*B` entrywise, for `na` in `1..=2`.
    fn assert_solves_real(
        a: &FortranArray<f64>,
        ltrans: bool,
        ca: f64,
        d1: f64,
        d2: f64,
        wr: f64,
        b: &FortranArray<f64>,
        x: &FortranArray<f64>,
        scale: f64,
        na: i32,
    ) {
        let d = [d1, d2];
        for i in 1..=na {
            let mut lhs = 0.0;
            for k in 1..=na {
                let c_ik = ca * op(a, ltrans, i, k)
                    - if i == k {
                        wr * d[usize::try_from(i - 1).unwrap_or(0)]
                    } else {
                        0.0
                    };
                lhs += c_ik * x[(k, 1)];
            }
            let rhs = scale * b[(i, 1)];
            assert!((lhs - rhs).abs() < 1e-9, "row {i}: {lhs} vs {rhs}");
        }
    }

    #[test]
    fn real_1x1() {
        let a = mat(3.0, 0.0, 0.0, 0.0);
        let b = mat(10.0, 0.0, 0.0, 0.0);
        let mut x = FortranArray::new(&[0.0_f64; 4], &[2, 2]);
        let (mut scale, mut xnorm, mut info) = (0.0, 0.0, 0);
        dlaln2(
            false, 1, 1, 1e-10, 2.0, &a, 2, 5.0, 0.0, &b, 2, 1.0, 0.0, &mut x, 2, &mut scale,
            &mut xnorm, &mut info,
        );
        assert_eq!(info, 0);
        // C = ca*A(1,1) - wr*D1 = 2*3 - 1*5 = 1.
        assert!((x[(1_i32, 1_i32)] - 10.0).abs() < 1e-9);
        assert!((xnorm - x[(1_i32, 1_i32)].abs()).abs() < 1e-12);
        assert_solves_real(&a, false, 2.0, 5.0, 0.0, 1.0, &b, &x, scale, 1);
    }

    #[test]
    fn real_2x2() {
        let a = mat(4.0, 1.0, -1.0, 3.0);
        let b = mat(6.0, -2.0, 0.0, 0.0);
        let mut x = FortranArray::new(&[0.0_f64; 4], &[2, 2]);
        let (mut scale, mut xnorm, mut info) = (0.0, 0.0, 0);
        dlaln2(
            false, 2, 1, 1e-10, 1.0, &a, 2, 2.0, 3.0, &b, 2, 0.5, 0.0, &mut x, 2, &mut scale,
            &mut xnorm, &mut info,
        );
        assert_eq!(info, 0);
        assert_solves_real(&a, false, 1.0, 2.0, 3.0, 0.5, &b, &x, scale, 2);
    }

    #[test]
    fn real_2x2_transposed() {
        let a = mat(4.0, 1.0, -1.0, 3.0);
        let b = mat(6.0, -2.0, 0.0, 0.0);
        let mut x = FortranArray::new(&[0.0_f64; 4], &[2, 2]);
        let (mut scale, mut xnorm, mut info) = (0.0, 0.0, 0);
        dlaln2(
            true, 2, 1, 1e-10, 1.0, &a, 2, 2.0, 3.0, &b, 2, 0.5, 0.0, &mut x, 2, &mut scale,
            &mut xnorm, &mut info,
        );
        assert_eq!(info, 0);
        assert_solves_real(&a, true, 1.0, 2.0, 3.0, 0.5, &b, &x, scale, 2);
    }

    /// Complex system (`nw = 2`): checks
    /// `(ca*op(A) - (wr+i*wi)*D)*(Xre+i*Xim) = scale*(Bre+i*Bim)`
    /// entrywise, for `na` in `1..=2`, via `num_core::complex::Complex`
    /// arithmetic.
    fn assert_solves_complex(
        a: &FortranArray<f64>,
        ltrans: bool,
        ca: f64,
        d1: f64,
        d2: f64,
        wr: f64,
        wi: f64,
        b: &FortranArray<f64>,
        x: &FortranArray<f64>,
        scale: f64,
        na: i32,
    ) {
        use num_core::complex::Complex;
        let d = [d1, d2];
        let w = Complex::new(wr, wi);
        for i in 1..=na {
            let mut lhs = Complex::new(0.0, 0.0);
            for k in 1..=na {
                let dc = if i == k {
                    w * d[usize::try_from(i - 1).unwrap_or(0)]
                } else {
                    Complex::new(0.0, 0.0)
                };
                let c_ik = Complex::new(ca * op(a, ltrans, i, k), 0.0) - dc;
                let xk = Complex::new(x[(k, 1)], x[(k, 2)]);
                lhs += c_ik * xk;
            }
            let rhs = Complex::new(scale * b[(i, 1)], scale * b[(i, 2)]);
            assert!((lhs - rhs).norm() < 1e-9, "row {i}: {lhs:?} vs {rhs:?}");
        }
    }

    #[test]
    fn complex_1x1() {
        let a = mat(3.0, 0.0, 0.0, 0.0);
        let b = FortranArray::new(&[4.0, 0.0, -1.0, 0.0_f64], &[2, 2]);
        let mut x = FortranArray::new(&[0.0_f64; 4], &[2, 2]);
        let (mut scale, mut xnorm, mut info) = (0.0, 0.0, 0);
        dlaln2(
            false, 1, 2, 1e-10, 1.0, &a, 2, 2.0, 0.0, &b, 2, 0.5, 1.5, &mut x, 2, &mut scale,
            &mut xnorm, &mut info,
        );
        assert_eq!(info, 0);
        assert_solves_complex(&a, false, 1.0, 2.0, 0.0, 0.5, 1.5, &b, &x, scale, 1);
    }

    #[test]
    fn complex_2x2() {
        let a = mat(4.0, 1.0, -1.0, 3.0);
        let b = FortranArray::new(&[6.0, -2.0, 1.0, 2.0_f64], &[2, 2]);
        let mut x = FortranArray::new(&[0.0_f64; 4], &[2, 2]);
        let (mut scale, mut xnorm, mut info) = (0.0, 0.0, 0);
        dlaln2(
            false, 2, 2, 1e-10, 1.0, &a, 2, 2.0, 3.0, &b, 2, 0.5, 1.0, &mut x, 2, &mut scale,
            &mut xnorm, &mut info,
        );
        assert_eq!(info, 0);
        assert_solves_complex(&a, false, 1.0, 2.0, 3.0, 0.5, 1.0, &b, &x, scale, 2);
    }

    #[test]
    fn complex_2x2_transposed() {
        let a = mat(4.0, 1.0, -1.0, 3.0);
        let b = FortranArray::new(&[6.0, -2.0, 1.0, 2.0_f64], &[2, 2]);
        let mut x = FortranArray::new(&[0.0_f64; 4], &[2, 2]);
        let (mut scale, mut xnorm, mut info) = (0.0, 0.0, 0);
        dlaln2(
            true, 2, 2, 1e-10, 1.0, &a, 2, 2.0, 3.0, &b, 2, 0.5, 1.0, &mut x, 2, &mut scale,
            &mut xnorm, &mut info,
        );
        assert_eq!(info, 0);
        assert_solves_complex(&a, true, 1.0, 2.0, 3.0, 0.5, 1.0, &b, &x, scale, 2);
    }

    /// `ca*A - wr*D` is exactly zero: the smallest-singular-value
    /// perturbation path (`info = 1`) fires, and the result must still be
    /// finite (perturbed to `smini`, not divided by exact zero).
    #[test]
    fn near_singular_perturbs_and_stays_finite() {
        let a = mat(1.0, 0.0, 0.0, 0.0);
        let b = mat(1.0, 0.0, 0.0, 0.0);
        let mut x = FortranArray::new(&[0.0_f64; 4], &[2, 2]);
        let (mut scale, mut xnorm, mut info) = (0.0, 0.0, 0);
        dlaln2(
            false, 1, 1, 1e-10, 1.0, &a, 2, 1.0, 0.0, &b, 2, 1.0, 0.0, &mut x, 2, &mut scale,
            &mut xnorm, &mut info,
        );
        assert_eq!(info, 1);
        assert!(x[(1_i32, 1_i32)].is_finite());
        let _ = xnorm;
    }
}
