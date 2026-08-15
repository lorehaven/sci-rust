//! Unit tests for `lasd5`. Correctness is checked against the eigenvalues
//! of `M2 = diag(d)*diag(d) + rho*z*zᵀ`, computed independently via the
//! standard 2-by-2 trace/determinant formula (not by re-deriving `lasd5`'s
//! own `tau` arithmetic), then square-rooted for comparison against
//! `dsigma`.

#[cfg(test)]
mod tests {
    #![allow(
        clippy::suboptimal_flops,
        clippy::manual_midpoint,
        clippy::suspicious_operation_groupings
    )]

    use lapack_rs::lasd5::dlasd5;

    /// The two eigenvalues of `[[m00, m01], [m01, m11]]`, smaller first.
    fn eigenvalues_2x2(m00: f64, m01: f64, m11: f64) -> (f64, f64) {
        let trace = m00 + m11;
        let det = m00 * m11 - m01 * m01;
        let disc = (trace * trace - 4.0 * det).sqrt();
        ((trace - disc) / 2.0, (trace + disc) / 2.0)
    }

    /// `d = [1, 3]`, `z = [0.6, 0.8]` (unit norm), `rho = 2`:
    /// `M2 = diag([1, 9]) + 2*[[0.36, 0.48], [0.48, 0.64]]
    ///     = [[1.72, 0.96], [0.96, 10.28]]`.
    #[test]
    fn i_equals_1_and_2_match_independent_eigenvalues() {
        let d = [1.0, 3.0];
        let z = [0.6, 0.8];
        let rho = 2.0;
        let m00 = d[0] * d[0] + rho * z[0] * z[0];
        let m01 = rho * z[0] * z[1];
        let m11 = d[1] * d[1] + rho * z[1] * z[1];
        let (lambda1, lambda2) = eigenvalues_2x2(m00, m01, m11);

        let mut delta1 = [0.0; 2];
        let mut work1 = [0.0; 2];
        let dsigma1 = dlasd5(1, &d, &z, &mut delta1, rho, &mut work1);
        assert!((dsigma1 * dsigma1 - lambda1).abs() < 1e-9);
        // By Cauchy interlacing (rho > 0), sigma_1 lies in [d[0], d[1]].
        assert!(dsigma1 >= d[0] && dsigma1 <= d[1]);

        let mut delta2 = [0.0; 2];
        let mut work2 = [0.0; 2];
        let dsigma2 = dlasd5(2, &d, &z, &mut delta2, rho, &mut work2);
        assert!((dsigma2 * dsigma2 - lambda2).abs() < 1e-9);
        assert!(dsigma2 >= d[1]);
    }

    /// `delta[j] = d[j] - dsigma` and `work[j] = d[j] + dsigma` are
    /// definitional (not normalised, unlike [`crate::laed5`]'s `delta`) -
    /// checked directly against whatever `dsigma` came back.
    #[test]
    fn delta_and_work_are_d_mp_dsigma() {
        let d = [1.0, 3.0];
        let z = [0.6, 0.8];
        let rho = 2.0;

        let mut delta = [0.0; 2];
        let mut work = [0.0; 2];
        let dsigma = dlasd5(1, &d, &z, &mut delta, rho, &mut work);
        assert!((delta[0] - (d[0] - dsigma)).abs() < 1e-12);
        assert!((delta[1] - (d[1] - dsigma)).abs() < 1e-12);
        assert!((work[0] - (d[0] + dsigma)).abs() < 1e-12);
        assert!((work[1] - (d[1] + dsigma)).abs() < 1e-12);
    }

    /// A second, independent problem, checked the same way as the first.
    #[test]
    fn second_problem_both_roots() {
        let d = [0.5, 4.0];
        let z = [0.8, 0.6];
        let rho = 1.5;
        let m00 = d[0] * d[0] + rho * z[0] * z[0];
        let m01 = rho * z[0] * z[1];
        let m11 = d[1] * d[1] + rho * z[1] * z[1];
        let (lambda1, lambda2) = eigenvalues_2x2(m00, m01, m11);

        let mut delta1 = [0.0; 2];
        let mut work1 = [0.0; 2];
        let dsigma1 = dlasd5(1, &d, &z, &mut delta1, rho, &mut work1);
        assert!((dsigma1 * dsigma1 - lambda1).abs() < 1e-9);

        let mut delta2 = [0.0; 2];
        let mut work2 = [0.0; 2];
        let dsigma2 = dlasd5(2, &d, &z, &mut delta2, rho, &mut work2);
        assert!((dsigma2 * dsigma2 - lambda2).abs() < 1e-9);
    }
}
