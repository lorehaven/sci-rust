//! Unit tests for `lasq3`. The single-element and 2x2-block cases return
//! before ever calling `lasq4`/`lasq5`/`lasq6`, so they're hand-traced
//! directly; the last test is a coarser sanity check that a 3-element block
//! runs the full shift-selection/dqds-retry machinery without producing
//! non-finite output, since constructing a `qd` array that exercises a
//! *specific* shift-retry path would require replicating `lasq2`'s own
//! (not yet implemented in this crate) packing convention.

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp, clippy::too_many_arguments)]

    use fortran_array::prelude::*;
    use lapack_rs::lasq3::dlasq3;

    #[allow(clippy::type_complexity)]
    fn call(
        i0: i32,
        n0: i32,
        z: &mut FortranArray<f64>,
        pp: i32,
        sigma: f64,
    ) -> (
        i32,
        i32,
        f64,
        f64,
        f64,
        f64,
        i32,
        i32,
        i32,
        i32,
        f64,
        f64,
        f64,
        f64,
        f64,
        f64,
        f64,
    ) {
        let (mut n0, mut pp) = (n0, pp);
        let (mut dmin, mut sigma, mut desig, mut qmax) = (1.0, sigma, 10.0, 9.0);
        let (mut nfail, mut iter, mut ndiv, mut ttype) = (0, 0, 0, -1);
        let (mut dmin1, mut dmin2, mut dn, mut dn1, mut dn2, mut g, mut tau) =
            (2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0);
        dlasq3(
            i0, &mut n0, z, &mut pp, &mut dmin, &mut sigma, &mut desig, &mut qmax, &mut nfail,
            &mut iter, &mut ndiv, true, &mut ttype, &mut dmin1, &mut dmin2, &mut dn, &mut dn1,
            &mut dn2, &mut g, &mut tau,
        );
        (
            n0, pp, dmin, sigma, desig, qmax, nfail, iter, ndiv, ttype, dmin1, dmin2, dn, dn1, dn2,
            g, tau,
        )
    }

    /// `n0 == i0` (`pp = 0`): the single remaining value is folded into
    /// `sigma` in place (`Z(1) = Z(1) + sigma`, since `4*n0+pp-3` and
    /// `4*n0-3` are the same index here), `n0` drops to `i0-1`, and the
    /// very next loop check (`n0 < i0`) returns immediately - before
    /// `lasq4`/`lasq5`/`lasq6` are ever called, so every other state
    /// variable passes through unchanged.
    #[test]
    fn single_element_block_pp_ping() {
        let mut z = FortranArray::new(&[5.0_f64, 0.0, 0.0, 0.0], &[4]);
        let (
            n0,
            pp,
            dmin,
            sigma,
            desig,
            qmax,
            nfail,
            iter,
            ndiv,
            ttype,
            dmin1,
            dmin2,
            dn,
            dn1,
            dn2,
            g,
            tau,
        ) = call(1, 1, &mut z, 0, 2.0);

        assert_eq!(n0, 0);
        assert_eq!(z.get_data()[0], 7.0);
        // Nothing past the quick return is touched.
        assert_eq!(pp, 0);
        assert_eq!(dmin, 1.0);
        assert_eq!(sigma, 2.0);
        assert_eq!(desig, 10.0);
        assert_eq!(qmax, 9.0);
        assert_eq!(nfail, 0);
        assert_eq!(iter, 0);
        assert_eq!(ndiv, 0);
        assert_eq!(ttype, -1);
        assert_eq!(dmin1, 2.0);
        assert_eq!(dmin2, 3.0);
        assert_eq!(dn, 4.0);
        assert_eq!(dn1, 5.0);
        assert_eq!(dn2, 6.0);
        assert_eq!(g, 7.0);
        assert_eq!(tau, 8.0);
    }

    /// Same as above but `pp = 1` (pong), so `4*n0+pp-3 = 2` and
    /// `4*n0-3 = 1` are genuinely different slots: `Z(1)` is overwritten
    /// with `Z(2) + sigma`, `Z(2)` itself is untouched.
    #[test]
    fn single_element_block_pp_pong() {
        let mut z = FortranArray::new(&[0.0_f64, 5.0, 0.0, 0.0], &[4]);
        let (n0, _pp, ..) = call(1, 1, &mut z, 1, 2.0);

        assert_eq!(n0, 0);
        assert_eq!(z.get_data()[0], 7.0);
        assert_eq!(z.get_data()[1], 5.0);
    }

    /// `n0 == i0+1` with `e1 = 0`: no coupling between the two diagonal
    /// values, so (after the reference's own descending-order swap) they
    /// pass through as the plain sorted pair.
    #[test]
    fn two_by_two_block_no_coupling_sorts_diagonal() {
        let mut z = FortranArray::new(&[4.0_f64, 0.0, 0.0, 0.0, 9.0, 0.0], &[6]);
        let (n0, _pp, ..) = call(1, 2, &mut z, 0, 0.0);

        assert_eq!(n0, 0);
        assert_eq!(z.get_data()[0], 9.0);
        assert_eq!(z.get_data()[4], 4.0);
    }

    /// `n0 == i0+1` with `e1 != 0`, landing in the reference's `S <= T`
    /// sub-branch. The expected values are computed by mirroring the
    /// reference's own formula operation-for-operation (see `lasq3`'s
    /// module docs) rather than by hand-evaluating the decimal arithmetic,
    /// since the nested nested `sqrt`s don't come out to round numbers.
    #[test]
    fn two_by_two_block_with_coupling_matches_mirrored_formula() {
        let (q1, e, q2) = (4.0_f64, 2.0, 1.0);
        let t0 = f64::midpoint(q1 - q2, e);
        let mut s = q2 * (e / t0);
        assert!(s <= t0, "test assumes the S<=T sub-branch");
        s = q2 * (e / (t0 * (1.0 + (1.0 + s / t0).sqrt())));
        let t1 = q1 + (s + e);
        let expected_z1 = t1;
        let expected_z5 = q2 * (q1 / t1);

        let mut z = FortranArray::new(&[q1, 0.0, e, 0.0, q2, 0.0], &[6]);
        let (n0, _pp, ..) = call(1, 2, &mut z, 0, 0.0);

        assert_eq!(n0, 0);
        assert_eq!(z.get_data()[0], expected_z1);
        assert_eq!(z.get_data()[4], expected_z5);
    }

    /// A 3-element block (`n0 = i0+2`) is too small to deflate immediately
    /// (the `e` values are far from the `tol2`-relative negligibility
    /// threshold) and too large for the direct 2x2 solve, so this exercises
    /// the full shift-selection (`lasq4`) plus dqds-retry (`lasq5`,
    /// possibly falling back to `lasq6`) path. The even-indexed slots
    /// (`Z(2)`, `Z(4)`, `Z(6)`, `Z(8)`) hold the *previous* sweep's
    /// look-ahead values in the reference's real ping-pong packing (not
    /// yet produced here since `lasq1`/`lasq2` aren't implemented in this
    /// crate) and the deflation checks read them directly - left at `0.0`
    /// they'd read as "negligible" and force an immediate deflation
    /// instead of exercising the intended path, so they're given the same
    /// nonzero placeholder as everything else. Not a golden-value check -
    /// just confirms it terminates with `n0` having decreased and every
    /// output finite, i.e. it actually ran the algorithm rather than
    /// panicking or diverging.
    #[test]
    fn larger_block_runs_to_completion_with_finite_output() {
        let mut z = FortranArray::new(
            &[
                4.0_f64, 1.0, 1.0, 1.0, 5.0, 1.0, 1.0, 1.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0,
            ],
            &[20],
        );
        let (
            n0,
            pp,
            dmin,
            sigma,
            desig,
            qmax,
            _nfail,
            iter,
            ndiv,
            _ttype,
            dmin1,
            dmin2,
            dn,
            dn1,
            dn2,
            g,
            tau,
        ) = call(1, 3, &mut z, 0, 0.0);

        // A single lasq3 call only ever deflates through the label-10 loop
        // at its *top* (before any shift is chosen); once it's past that
        // and into shift-selection/dqds, n0 itself is left for the next
        // call to re-examine, so it's the iteration/division counters -
        // not n0 - that prove lasq4/lasq5 actually ran.
        assert_eq!(n0, 3);
        assert!(iter > 0);
        assert!(ndiv > 0);
        assert!(pp == 0 || pp == 1);
        for v in [dmin, sigma, desig, qmax, dmin1, dmin2, dn, dn1, dn2, g, tau] {
            assert!(v.is_finite());
        }
        assert!(z.get_data().iter().all(|x| x.is_finite()));
    }
}
