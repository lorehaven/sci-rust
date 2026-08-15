//! Unit tests for `lanv2`. Correctness is checked via the factorization's
//! own defining property, `Q*S*Qᵀ = M` (`Q = [[cs,-sn],[sn,cs]]`), rather
//! than by re-deriving the reference's internal branch arithmetic -
//! reconstruction is a much stronger, branch-independent check than
//! comparing against a hand-traced expected `cs`/`sn`.

#[cfg(test)]
mod tests {
    #![allow(clippy::suboptimal_flops, clippy::float_cmp)]

    use lapack_rs::lanv2::{dlanv2, slanv2};

    /// Runs `dlanv2` on `[[a,b],[c,d]]` and returns
    /// `(a,b,c,d,rt1r,rt1i,rt2r,rt2i,cs,sn)`.
    #[allow(clippy::too_many_arguments)]
    fn run(a: f64, b: f64, c: f64, d: f64) -> (f64, f64, f64, f64, f64, f64, f64, f64, f64, f64) {
        let (mut a, mut b, mut c, mut d) = (a, b, c, d);
        let (mut rt1r, mut rt1i, mut rt2r, mut rt2i, mut cs, mut sn) =
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        dlanv2(
            &mut a, &mut b, &mut c, &mut d, &mut rt1r, &mut rt1i, &mut rt2r, &mut rt2i, &mut cs,
            &mut sn,
        );
        (a, b, c, d, rt1r, rt1i, rt2r, rt2i, cs, sn)
    }

    /// `Q*S*Qᵀ` should reconstruct the original `[[a0,b0],[c0,d0]]`, for
    /// `Q = [[cs,-sn],[sn,cs]]` and `S = [[a,b],[c,d]]` (the outputs).
    fn assert_reconstructs(a0: f64, b0: f64, c0: f64, d0: f64) {
        let (a, b, c, d, _, _, _, _, cs, sn) = run(a0, b0, c0, d0);
        // Q is orthogonal.
        assert!((cs * cs + sn * sn - 1.0).abs() < 1e-12);

        let qs00 = cs * a - sn * c;
        let qs01 = cs * b - sn * d;
        let qs10 = sn * a + cs * c;
        let qs11 = sn * b + cs * d;
        let r00 = qs00 * cs - qs01 * sn;
        let r01 = qs00 * sn + qs01 * cs;
        let r10 = qs10 * cs - qs11 * sn;
        let r11 = qs10 * sn + qs11 * cs;

        assert!((r00 - a0).abs() < 1e-9, "top-left: {r00} vs {a0}");
        assert!((r01 - b0).abs() < 1e-9, "top-right: {r01} vs {b0}");
        assert!((r10 - c0).abs() < 1e-9, "bottom-left: {r10} vs {c0}");
        assert!((r11 - d0).abs() < 1e-9, "bottom-right: {r11} vs {d0}");
    }

    /// Already upper triangular (`c = 0`): a pure pass-through, `cs = 1`,
    /// `sn = 0`.
    #[test]
    fn already_triangular_is_a_no_op() {
        let (a, b, c, d, rt1r, rt1i, rt2r, rt2i, cs, sn) = run(3.0, 5.0, 0.0, 7.0);
        assert_eq!((a, b, c, d), (3.0, 5.0, 0.0, 7.0));
        assert_eq!((cs, sn), (1.0, 0.0));
        assert_eq!((rt1r, rt1i, rt2r, rt2i), (3.0, 0.0, 7.0, 0.0));
    }

    /// `[[4,1],[2,3]]` has real eigenvalues `{5, 2}` (trace `7`, det `10`,
    /// discriminant `9`, roots `(7±3)/2`).
    #[test]
    fn real_distinct_eigenvalues() {
        assert_reconstructs(4.0, 1.0, 2.0, 3.0);
        let (a, _b, c, d, rt1r, rt1i, rt2r, rt2i, _cs, _sn) = run(4.0, 1.0, 2.0, 3.0);
        assert!(c.abs() < 1e-9, "c should reduce to 0 for real eigenvalues");
        assert_eq!(rt1i, 0.0);
        assert_eq!(rt2i, 0.0);
        assert!((rt1r - a).abs() < 1e-12);
        assert!((rt2r - d).abs() < 1e-12);
        // |rt1r| >= |rt2r| is the reference's documented convention.
        assert!(rt1r.abs() >= rt2r.abs());
        let mut roots = [rt1r, rt2r];
        roots.sort_by(|x, y| x.partial_cmp(y).unwrap());
        assert!((roots[0] - 2.0).abs() < 1e-9);
        assert!((roots[1] - 5.0).abs() < 1e-9);
    }

    /// `[[2,1],[-1,2]]` has complex eigenvalues `2 +/- i` (trace `4`, det
    /// `5`, discriminant `16-20=-4`).
    #[test]
    fn complex_conjugate_eigenvalues() {
        assert_reconstructs(2.0, 1.0, -1.0, 2.0);
        let (a, _b, c, d, rt1r, rt1i, rt2r, rt2i, _cs, _sn) = run(2.0, 1.0, -1.0, 2.0);
        assert!(
            c.abs() > 1e-9,
            "c should stay nonzero for complex eigenvalues"
        );
        assert!((a - d).abs() < 1e-9, "aa should equal dd");
        assert!((rt1r - 2.0).abs() < 1e-9);
        assert!((rt2r - 2.0).abs() < 1e-9);
        assert!(rt1i > 0.0, "rt1i must be positive by convention");
        assert!((rt1i - 1.0).abs() < 1e-9);
        assert!((rt2i - (-1.0)).abs() < 1e-9);
    }

    /// `b = 0` takes the row/column swap branch.
    #[test]
    fn zero_b_swaps_rows_and_columns() {
        assert_reconstructs(3.0, 0.0, 4.0, 7.0);
        let (a, b, c, d, _, _, _, _, cs, sn) = run(3.0, 0.0, 4.0, 7.0);
        assert_eq!((cs, sn), (0.0, 1.0));
        assert_eq!((a, b, c, d), (7.0, -4.0, 0.0, 3.0));
    }

    /// `slanv2` is `dlanv2`'s single-precision counterpart, checked on the
    /// same real-eigenvalue problem as `real_distinct_eigenvalues`.
    #[test]
    fn slanv2_matches_dlanv2_at_single_precision() {
        let (mut a, mut b, mut c, mut d) = (4.0_f32, 1.0, 2.0, 3.0);
        let (mut rt1r, mut rt1i, mut rt2r, mut rt2i, mut cs, mut sn) =
            (0.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0);
        slanv2(
            &mut a, &mut b, &mut c, &mut d, &mut rt1r, &mut rt1i, &mut rt2r, &mut rt2i, &mut cs,
            &mut sn,
        );
        assert!(c.abs() < 1e-5);
        assert_eq!(rt1i, 0.0);
        let mut roots = [rt1r, rt2r];
        roots.sort_by(|x, y| x.partial_cmp(y).unwrap());
        assert!((roots[0] - 2.0).abs() < 1e-4);
        assert!((roots[1] - 5.0).abs() < 1e-4);
    }
}
