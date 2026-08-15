//! Unit tests for `laed5`. `d = [1, 3]`, `z = [0.6, 0.8]` (unit norm:
//! `0.36 + 0.64 = 1`), `rho = 2` gives
//! `M = diag(d) + rho*z*zᵀ = [[1.72, 0.96], [0.96, 4.28]]`, whose exact
//! eigenvalues are hand-computed via the characteristic polynomial
//! `lambda^2 - 6*lambda + 6.44 = 0` (trace `6`, det `6.44`):
//! `lambda = (6 ± sqrt(36 - 25.76))/2 = (6 ± 3.2)/2 = {1.4, 4.6}`. By
//! Cauchy interlacing (`rho > 0`) the `I = 1` root is the one in
//! `[d[0], d[1]] = [1, 3]` (`1.4`), and `I = 2` is the one `>= d[1]`
//! (`4.6`).

#[cfg(test)]
mod tests {
    // Residual/reconstruction checks below intentionally use plain
    // mul/add (matching the algebra as written, not chasing FMA/hypot
    // micro-accuracy) and plain division for midpoints.
    #![allow(
        clippy::suboptimal_flops,
        clippy::imprecise_flops,
        clippy::manual_midpoint
    )]

    use lapack_rs::laed5::dlaed5;

    const D: [f64; 2] = [1.0, 3.0];
    const Z: [f64; 2] = [0.6, 0.8];
    const RHO: f64 = 2.0;

    /// `M*delta` should equal `dlam*delta` for the (unit-normalised)
    /// `delta` `laed5` returns - the defining property of an eigenpair,
    /// checked directly rather than by tracing which internal branch fired.
    fn assert_is_eigenpair(dlam: f64, delta: [f64; 2]) {
        let m00 = D[0] + RHO * Z[0] * Z[0];
        let m01 = RHO * Z[0] * Z[1];
        let m11 = D[1] + RHO * Z[1] * Z[1];
        let mv0 = m00 * delta[0] + m01 * delta[1];
        let mv1 = m01 * delta[0] + m11 * delta[1];
        assert!((mv0 - dlam * delta[0]).abs() < 1e-10, "row 0 residual");
        assert!((mv1 - dlam * delta[1]).abs() < 1e-10, "row 1 residual");
        // Unit-normalised, per the reference's own final TEMP scaling.
        let norm = (delta[0] * delta[0] + delta[1] * delta[1]).sqrt();
        assert!((norm - 1.0).abs() < 1e-12);
    }

    #[test]
    fn i_equals_1_gives_the_smaller_interlaced_root() {
        let mut delta = [0.0; 2];
        let dlam = dlaed5(1, &D, &Z, &mut delta, RHO);
        assert!((dlam - 1.4).abs() < 1e-10);
        assert_is_eigenpair(dlam, delta);
    }

    #[test]
    fn i_equals_2_gives_the_larger_root() {
        let mut delta = [0.0; 2];
        let dlam = dlaed5(2, &D, &Z, &mut delta, RHO);
        assert!((dlam - 4.6).abs() < 1e-10);
        assert_is_eigenpair(dlam, delta);
    }

    /// A second, independent problem (different `d`/`z`/`rho`) as a check
    /// against the formula being accidentally specialised to the case
    /// above. `d = [-2, 5]`, `z = [0.8, 0.6]`, `rho = 3`:
    /// `M = [[-2+3*0.64, 3*0.48], [3*0.48, 5+3*0.36]]
    ///    = [[-0.08, 1.44], [1.44, 6.08]]`.
    /// trace `= 6`, det `= -0.08*6.08 - 1.44^2 = -0.4864 - 2.0736 = -2.56`.
    /// `lambda = (6 ± sqrt(36 + 10.24))/2 = (6 ± sqrt(46.24))/2`.
    #[test]
    fn second_problem_both_roots() {
        let d = [-2.0, 5.0];
        let z = [0.8, 0.6];
        let rho = 3.0;
        let disc = (36.0_f64 + 10.24).sqrt();
        let expected = [(6.0 - disc) / 2.0, (6.0 + disc) / 2.0];

        let m00 = d[0] + rho * z[0] * z[0];
        let m01 = rho * z[0] * z[1];
        let m11 = d[1] + rho * z[1] * z[1];
        let check = |dlam: f64, delta: [f64; 2]| {
            let mv0 = m00 * delta[0] + m01 * delta[1];
            let mv1 = m01 * delta[0] + m11 * delta[1];
            assert!((mv0 - dlam * delta[0]).abs() < 1e-9, "row 0 residual");
            assert!((mv1 - dlam * delta[1]).abs() < 1e-9, "row 1 residual");
        };

        let mut delta1 = [0.0; 2];
        let dlam1 = dlaed5(1, &d, &z, &mut delta1, rho);
        assert!((dlam1 - expected[0]).abs() < 1e-9);
        check(dlam1, delta1);

        let mut delta2 = [0.0; 2];
        let dlam2 = dlaed5(2, &d, &z, &mut delta2, rho);
        assert!((dlam2 - expected[1]).abs() < 1e-9);
        check(dlam2, delta2);
    }
}
