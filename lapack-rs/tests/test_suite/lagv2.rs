//! Unit tests for `lagv2`. Correctness is checked against the
//! factorization's own defining property, `Q*(A,B)*Zᵀ` (with
//! `Q = [[csl,snl],[-snl,csl]]`, `Z = [[csr,-snr],[snr,csr]]` per the
//! reference's own stated convention) reconstructing the *original*
//! `(A, B)`, plus the documented shape of the result (`A` upper
//! triangular for real eigenvalues, `B` diagonal for a complex pair).

#[cfg(test)]
mod tests {
    #![allow(clippy::suboptimal_flops, clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::lagv2::dlagv2;

    fn mat(a11: f64, a12: f64, a21: f64, a22: f64) -> FortranArray<f64> {
        FortranArray::new(&[a11, a21, a12, a22], &[2, 2])
    }

    /// Runs `dlagv2` and returns
    /// `(a, b, alphar, alphai, beta, csl, snl, csr, snr)`.
    #[allow(clippy::type_complexity)]
    fn run(
        a0: (f64, f64, f64, f64),
        b0: (f64, f64, f64, f64),
    ) -> (
        FortranArray<f64>,
        FortranArray<f64>,
        FortranArray<f64>,
        FortranArray<f64>,
        FortranArray<f64>,
        f64,
        f64,
        f64,
        f64,
    ) {
        let mut a = mat(a0.0, a0.1, a0.2, a0.3);
        let mut b = mat(b0.0, b0.1, b0.2, b0.3);
        let mut alphar = FortranArray::new(&[0.0_f64; 2], &[2]);
        let mut alphai = FortranArray::new(&[0.0_f64; 2], &[2]);
        let mut beta = FortranArray::new(&[0.0_f64; 2], &[2]);
        let (mut csl, mut snl, mut csr, mut snr) = (0.0, 0.0, 0.0, 0.0);
        dlagv2(
            &mut a,
            2,
            &mut b,
            2,
            &mut alphar,
            &mut alphai,
            &mut beta,
            &mut csl,
            &mut snl,
            &mut csr,
            &mut snr,
        );
        (a, b, alphar, alphai, beta, csl, snl, csr, snr)
    }

    /// Checks `Q*M0*Zᵀ` (per the reference's documented rotation
    /// convention) equals the returned `m`, for `m0` the original matrix.
    fn assert_reconstructs(
        m0: (f64, f64, f64, f64),
        m: &FortranArray<f64>,
        csl: f64,
        snl: f64,
        csr: f64,
        snr: f64,
    ) {
        let (a11, a12, a21, a22) = m0;
        // Q*M0.
        let q00 = csl * a11 + snl * a21;
        let q01 = csl * a12 + snl * a22;
        let q10 = -snl * a11 + csl * a21;
        let q11 = -snl * a12 + csl * a22;
        // (Q*M0)*Z, Z = [[csr,-snr],[snr,csr]].
        let r00 = q00 * csr + q01 * snr;
        let r01 = -q00 * snr + q01 * csr;
        let r10 = q10 * csr + q11 * snr;
        let r11 = -q10 * snr + q11 * csr;
        assert!(
            (r00 - m[(1_i32, 1_i32)]).abs() < 1e-9,
            "(1,1): {r00} vs {}",
            m[(1_i32, 1_i32)]
        );
        assert!(
            (r01 - m[(1_i32, 2_i32)]).abs() < 1e-9,
            "(1,2): {r01} vs {}",
            m[(1_i32, 2_i32)]
        );
        assert!(
            (r10 - m[(2_i32, 1_i32)]).abs() < 1e-9,
            "(2,1): {r10} vs {}",
            m[(2_i32, 1_i32)]
        );
        assert!(
            (r11 - m[(2_i32, 2_i32)]).abs() < 1e-9,
            "(2,2): {r11} vs {}",
            m[(2_i32, 2_i32)]
        );
    }

    /// `A = [[2,1],[1,2]]`, `B = I`: real eigenvalues `{3, 1}` (trace `4`,
    /// det `3`, discriminant `4`). `A` should come out upper triangular.
    #[test]
    fn real_eigenvalues_reconstructs_and_triangularizes() {
        let a0 = (2.0, 1.0, 1.0, 2.0);
        let b0 = (1.0, 0.0, 0.0, 1.0);
        let (a, b, alphar, alphai, beta, csl, snl, csr, snr) = run(a0, b0);

        assert_reconstructs(a0, &a, csl, snl, csr, snr);
        assert_reconstructs(b0, &b, csl, snl, csr, snr);
        assert!(
            a[(2_i32, 1_i32)].abs() < 1e-9,
            "A should be upper triangular"
        );
        assert_eq!(alphai[1_i32], 0.0);
        assert_eq!(alphai[2_i32], 0.0);

        let mut eigs = [alphar[1_i32] / beta[1_i32], alphar[2_i32] / beta[2_i32]];
        eigs.sort_by(|x, y| x.partial_cmp(y).unwrap());
        assert!((eigs[0] - 1.0).abs() < 1e-9);
        assert!((eigs[1] - 3.0).abs() < 1e-9);
    }

    /// `A = [[0,1],[-1,0]]`, `B = I`: eigenvalues `+/- i`. `B` should come
    /// out diagonal (`b21 = b12 = 0`).
    #[test]
    fn complex_eigenvalues_reconstructs_and_diagonalizes_b() {
        let a0 = (0.0, 1.0, -1.0, 0.0);
        let b0 = (1.0, 0.0, 0.0, 1.0);
        let (a, b, alphar, alphai, beta, csl, snl, csr, snr) = run(a0, b0);

        assert_reconstructs(a0, &a, csl, snl, csr, snr);
        assert_reconstructs(b0, &b, csl, snl, csr, snr);
        assert!(b[(2_i32, 1_i32)].abs() < 1e-9, "B should be diagonal");
        assert!(b[(1_i32, 2_i32)].abs() < 1e-9, "B should be diagonal");
        assert!(b[(1_i32, 1_i32)] >= b[(2_i32, 2_i32)] - 1e-9, "b11 >= b22");
        assert!(b[(2_i32, 2_i32)] > 0.0, "b22 > 0");

        assert!(alphai[1_i32] > 0.0);
        assert_eq!(alphar[1_i32], alphar[2_i32]);
        assert_eq!(alphai[2_i32], -alphai[1_i32]);
        // Eigenvalues (alphar +/- i*alphai)/beta should be +/- i.
        assert!((alphar[1_i32] / beta[1_i32]).abs() < 1e-9);
        assert!(((alphai[1_i32] / beta[1_i32]).abs() - 1.0).abs() < 1e-9);
    }

    /// A pencil where `A(2,1)` is already (numerically) zero deflates
    /// trivially: `csl=csr=1`, `snl=snr=0`, and `A`/`B` are unchanged
    /// except `A(2,1)`/`B(2,1)` explicitly zeroed.
    #[test]
    fn already_triangular_a_deflates_trivially() {
        let a0 = (3.0, 5.0, 0.0, 7.0);
        let b0 = (1.0, 2.0, 0.0, 4.0);
        let (a, b, _alphar, _alphai, _beta, csl, snl, csr, snr) = run(a0, b0);
        assert_eq!((csl, snl, csr, snr), (1.0, 0.0, 1.0, 0.0));
        assert!((a[(1_i32, 1_i32)] - a0.0).abs() < 1e-9);
        assert!((a[(1_i32, 2_i32)] - a0.1).abs() < 1e-9);
        assert!((a[(2_i32, 2_i32)] - a0.3).abs() < 1e-9);
        assert_eq!(a[(2_i32, 1_i32)], 0.0);
        assert_eq!(b[(2_i32, 1_i32)], 0.0);
    }
}
