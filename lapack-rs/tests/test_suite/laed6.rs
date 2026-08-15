//! Unit tests for `laed6`. The secular equation it solves is a genuine
//! 40-iteration Newton/cubic scheme, so - unlike this crate's usual
//! hand-traced style - correctness here is checked the way the reference
//! itself defines success: the returned `tau` makes `f(tau)` vanish, with
//! reference roots cross-checked independently via `scipy.optimize.brentq`
//! rather than hand arithmetic.
//!
//! Every case below keeps `0` strictly inside the target bracket (`(d[1],
//! d[2])` for `orgati = true`, `(d[0], d[1])` for `orgati = false`) - the
//! reference's own initial-bound step (`IF FINIT < 0 THEN LBD = 0 ELSE UBD
//! = 0`) only makes sense under that precondition, since it *replaces* one
//! of the two bracket endpoints with `0` outright rather than intersecting
//! with it. `DLAED4` (not yet implemented in this crate) guarantees this by
//! always calling `DLAED6` with `D` already shifted so the search pole
//! sits at the origin.

#[cfg(test)]
mod tests {
    use lapack_rs::laed6::{dlaed6, slaed6};

    /// `f(x) = rho + z[0]/(d[0]-x) + z[1]/(d[1]-x) + z[2]/(d[2]-x)`, the
    /// exact quantity `laed6` roots.
    fn f(rho: f64, d: &[f64; 3], z: &[f64; 3], x: f64) -> f64 {
        rho + z[0] / (d[0] - x) + z[1] / (d[1] - x) + z[2] / (d[2] - x)
    }

    /// `d = [-3, -1, 2]`, `z = [1, 1, 1]`, `rho = 1`. Root between `d[1]`
    /// and `d[2]` (`orgati = true`), independently verified via
    /// `scipy.optimize.brentq` at `-0.11268085340805042`.
    #[test]
    fn converges_between_d1_and_d2() {
        let d = [-3.0, -1.0, 2.0];
        let z = [1.0, 1.0, 1.0];
        let rho = 1.0;
        let finit = f(rho, &d, &z, 0.0);
        assert!((finit - 1.0 / 6.0).abs() < 1e-12);

        let (tau, info) = dlaed6(1, true, rho, &d, &z, finit);
        assert_eq!(info, 0);
        assert!((tau - (-0.112_680_853_408_050_42)).abs() < 1e-9);
        assert!(f(rho, &d, &z, tau).abs() < 1e-9, "f(tau) should vanish");
    }

    /// `d = [-1.5, 0.5, 3]`, `z = [1, 1, 1]`, `rho = 1`. Root between
    /// `d[0]` and `d[1]` (`orgati = false`), independently verified at
    /// `-0.980912628842036`.
    #[test]
    fn converges_between_d0_and_d1() {
        let d = [-1.5, 0.5, 3.0];
        let z = [1.0, 1.0, 1.0];
        let rho = 1.0;
        let finit = f(rho, &d, &z, 0.0);

        let (tau, info) = dlaed6(1, false, rho, &d, &z, finit);
        assert_eq!(info, 0);
        assert!((tau - (-0.980_912_628_842_036)).abs() < 1e-9);
        assert!(f(rho, &d, &z, tau).abs() < 1e-9, "f(tau) should vanish");
    }

    /// `kniter = 2` takes the extra initial-guess-refinement branch;
    /// `kniter != 2` skips it and starts Newton from `tau = 0`. Both must
    /// converge to the same root of the same problem.
    #[test]
    fn kniter_two_and_other_agree_on_the_root() {
        let d = [-3.0, -1.0, 2.0];
        let z = [1.0, 1.0, 1.0];
        let rho = 1.0;
        let finit = f(rho, &d, &z, 0.0);

        let (tau1, info1) = dlaed6(1, true, rho, &d, &z, finit);
        let (tau2, info2) = dlaed6(2, true, rho, &d, &z, finit);
        assert_eq!(info1, 0);
        assert_eq!(info2, 0);
        assert!((tau1 - tau2).abs() < 1e-9);
    }

    /// A different problem (larger `rho`, unequal `z`) as an independent
    /// check that the formula isn't accidentally specialised to the
    /// `z = [1,1,1]` case above. Reference root (`orgati = true`)
    /// independently verified at `-0.5287330536799069`.
    #[test]
    fn converges_for_unequal_z_and_larger_rho() {
        let d = [-4.0, -0.8, 4.0];
        let z = [0.2, 0.9, 1.7];
        let rho = 3.0;
        let finit = f(rho, &d, &z, 0.0);

        let (tau, info) = dlaed6(1, true, rho, &d, &z, finit);
        assert_eq!(info, 0);
        assert!((tau - (-0.528_733_053_679_906_9)).abs() < 1e-8);
        assert!(f(rho, &d, &z, tau).abs() < 1e-8, "f(tau) should vanish");
    }

    /// `slaed6` is `dlaed6`'s single-precision counterpart, sharing the
    /// same generic implementation - checked against the same problem as
    /// `converges_between_d1_and_d2`, at `f32`-appropriate tolerance.
    #[test]
    fn slaed6_matches_dlaed6_at_single_precision() {
        let d = [-3.0_f32, -1.0, 2.0];
        let z = [1.0_f32, 1.0, 1.0];
        let rho = 1.0_f32;
        let finit = rho + z[0] / (d[0] - 0.0) + z[1] / (d[1] - 0.0) + z[2] / (d[2] - 0.0);

        let (tau, info) = slaed6(1, true, rho, &d, &z, finit);
        assert_eq!(info, 0);
        assert!((tau - (-0.112_680_85_f32)).abs() < 1e-4);
        let residual = rho + z[0] / (d[0] - tau) + z[1] / (d[1] - tau) + z[2] / (d[2] - tau);
        assert!(residual.abs() < 1e-3, "f(tau) should vanish");
    }
}
