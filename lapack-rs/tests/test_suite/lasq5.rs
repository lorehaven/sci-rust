//! Unit tests for `lasq5`. `ieee_tau_nonzero_hand_computed` traces the IEEE
//! branch by hand with integer-valued inputs chosen so every intermediate
//! division comes out exact; the other tests cross-check `lasq5` against
//! itself (non-IEEE vs. IEEE on well-behaved data, where the reference's
//! two forms compute the same formulas) and against
//! [`lapack_rs::lasq6::dlasq6`] on the main sweep's outputs only, rather
//! than hand-tracing more decimal arithmetic (see
//! `matches_lasq6_main_sweep_when_tau_is_zero`'s own doc comment for why
//! the "unroll last two steps" outputs aren't included in that
//! cross-check).

#[cfg(test)]
mod tests {
    // Every comparison here is either between exact integer-derived values
    // (`ieee_tau_nonzero_hand_computed`) or between two calls expected to
    // produce bit-identical output, so exact equality is the right check
    // throughout.
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::lasq5::dlasq5;

    /// `lamch('Precision')` for f64, as `lasq3` passes it.
    const EPS: f64 = f64::EPSILON;
    use lapack_rs::lasq6::dlasq6;

    #[allow(clippy::type_complexity)]
    fn outputs() -> (f64, f64, f64, f64, f64, f64) {
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    }

    /// `i0=1, n0=3`, so (as in `lasq6`'s own tests) the main sweep is empty
    /// and only the "unroll last two steps" section runs. All divisions
    /// below are exact in binary floating point.
    #[test]
    fn ieee_tau_nonzero_hand_computed() {
        let mut z = FortranArray::new(
            &[
                10.0_f64, 0.0, 2.0, 0.0, 5.0, 0.0, 3.0, 0.0, 10.0, 0.0, 0.0, 0.0,
            ],
            &[12],
        );
        let (mut dmin, mut dmin1, mut dmin2, mut dn, mut dnm1, mut dnm2) = outputs();
        dlasq5(
            1, 3, &mut z, 0, &mut 2.0, 0.0, &mut dmin, &mut dmin1, &mut dmin2, &mut dn, &mut dnm1,
            &mut dnm2, true, EPS,
        );

        // d = Z(1)-tau = 10-2 = 8; dnm2 = 8; dmin2 = 8.
        assert_eq!(dnm2, 8.0);
        assert_eq!(dmin2, 8.0);
        // Z(2)=8+2=10; Z(4)=Z(5)*(Z(3)/Z(2))=5*(2/10)=1;
        // dnm1=Z(5)*(dnm2/Z(2))-tau=5*(8/10)-2=4-2=2.
        assert_eq!(dnm1, 2.0);
        assert_eq!(dmin1, 2.0);
        // Z(6)=2+3=5; Z(8)=Z(9)*(Z(7)/Z(6))=10*(3/5)=6;
        // dn=Z(9)*(dnm1/Z(6))-tau=10*(2/5)-2=4-2=2.
        assert_eq!(dn, 2.0);
        assert_eq!(dmin, 2.0);

        let d = z.get_data();
        assert_eq!(d[1], 10.0);
        assert_eq!(d[3], 1.0);
        assert_eq!(d[5], 5.0);
        assert_eq!(d[7], 6.0);
        assert_eq!(d[9], 2.0);
        // EMIN is untouched by the unroll section (IEEE branch), so it
        // keeps its initial value Z(5) = 5.0.
        assert_eq!(d[11], 5.0);
    }

    /// On data where `d` never goes negative, the reference's non-IEEE form
    /// computes exactly the same formulas as the IEEE form (the only
    /// difference is a guard against a negative `d` that never fires
    /// here), so it must reproduce `ieee_tau_nonzero_hand_computed`'s
    /// result exactly.
    #[test]
    fn non_ieee_matches_ieee_for_well_behaved_data() {
        let mut z_ieee = FortranArray::new(
            &[
                10.0_f64, 0.0, 2.0, 0.0, 5.0, 0.0, 3.0, 0.0, 10.0, 0.0, 0.0, 0.0,
            ],
            &[12],
        );
        let mut z_non_ieee = z_ieee.clone();
        let (mut dmin_a, mut dmin1_a, mut dmin2_a, mut dn_a, mut dnm1_a, mut dnm2_a) = outputs();
        let (mut dmin_b, mut dmin1_b, mut dmin2_b, mut dn_b, mut dnm1_b, mut dnm2_b) = outputs();

        dlasq5(
            1,
            3,
            &mut z_ieee,
            0,
            &mut 2.0,
            0.0,
            &mut dmin_a,
            &mut dmin1_a,
            &mut dmin2_a,
            &mut dn_a,
            &mut dnm1_a,
            &mut dnm2_a,
            true,
            EPS,
        );
        dlasq5(
            1,
            3,
            &mut z_non_ieee,
            0,
            &mut 2.0,
            0.0,
            &mut dmin_b,
            &mut dmin1_b,
            &mut dmin2_b,
            &mut dn_b,
            &mut dnm1_b,
            &mut dnm2_b,
            false,
            EPS,
        );

        assert_eq!(dmin_a, dmin_b);
        assert_eq!(dmin1_a, dmin1_b);
        assert_eq!(dmin2_a, dmin2_b);
        assert_eq!(dn_a, dn_b);
        assert_eq!(dnm1_a, dnm1_b);
        assert_eq!(dnm2_a, dnm2_b);
        assert_eq!(z_ieee.get_data(), z_non_ieee.get_data());
    }

    /// `tau = 0` makes every `- tau` in `lasq5`'s formulas a no-op, and the
    /// reference's main-sweep division formula is then textually identical
    /// to `lasq6`'s "safe division" branch - which is the branch `lasq6`
    /// itself takes for any ordinary, non-degenerate `qd` array - so the two
    /// routines must agree bit-for-bit on the main sweep's outputs (`dmin2`,
    /// `dnm2`, and the `Z` entries the sweep touches). The "unroll last two
    /// steps" section is *not* included in that guarantee: `lasq6` shares
    /// one division's quotient between its `Z(J4)` and `DNM1`/`DN` updates
    /// (`TEMP = a/b`, then `DNM1 = c*TEMP`), while `lasq5` computes them as
    /// two independently-rounded expressions (`Z(J4P2+2)*(Z(J4P2)/Z(J4-2))`
    /// and `Z(J4P2+2)*(DNM2/Z(J4-2))`) - the same quantity in exact
    /// arithmetic, but not bound to round identically, and indeed not
    /// observed to here.
    #[test]
    fn matches_lasq6_main_sweep_when_tau_is_zero() {
        let data = [
            9.0_f64, 0.0, 1.0, 0.0, 4.0, 0.0, 2.0, 0.0, 6.0, 0.0, 0.5, 0.0, 3.0, 0.0, 0.0, 0.0,
        ];
        let mut z5 = FortranArray::new(&data, &[16]);
        let mut z6 = FortranArray::new(&data, &[16]);
        let (mut dmin5, mut dmin1_5, mut dmin2_5, mut dn5, mut dnm1_5, mut dnm2_5) = outputs();
        let (mut dmin6, mut dmin1_6, mut dmin2_6, mut dn6, mut dnm1_6, mut dnm2_6) = outputs();

        dlasq5(
            1,
            4,
            &mut z5,
            0,
            &mut 0.0,
            0.0,
            &mut dmin5,
            &mut dmin1_5,
            &mut dmin2_5,
            &mut dn5,
            &mut dnm1_5,
            &mut dnm2_5,
            true,
            EPS,
        );
        dlasq6(
            1,
            4,
            &mut z6,
            0,
            &mut dmin6,
            &mut dmin1_6,
            &mut dmin2_6,
            &mut dn6,
            &mut dnm1_6,
            &mut dnm2_6,
        );

        assert_eq!(dmin2_5, dmin2_6);
        assert_eq!(dnm2_5, dnm2_6);
        // Z(2) and Z(4) (the entries the single main-sweep iteration
        // touches at n0=4, i0=1, pp=0) must match too; the rest of the
        // array is unroll-section output and isn't compared.
        assert_eq!(z5.get_data()[1], z6.get_data()[1]);
        assert_eq!(z5.get_data()[3], z6.get_data()[3]);
    }

    /// A `tau` far smaller than `eps*sigma` gets thresholded down to exactly
    /// `0.0` before any arithmetic happens (`DTHRESH = eps*(sigma+tau)`,
    /// `tau < DTHRESH*half` here since `sigma` dominates), so the result
    /// must match calling with `tau = 0.0` directly.
    #[test]
    fn tau_below_threshold_is_flushed_to_zero() {
        let data = [
            9.0_f64, 0.0, 1.0, 0.0, 4.0, 0.0, 2.0, 0.0, 6.0, 0.0, 0.5, 0.0, 3.0, 0.0, 0.0, 0.0,
        ];
        let mut z_tiny_tau = FortranArray::new(&data, &[16]);
        let mut z_zero_tau = FortranArray::new(&data, &[16]);
        let (mut dmin_a, mut dmin1_a, mut dmin2_a, mut dn_a, mut dnm1_a, mut dnm2_a) = outputs();
        let (mut dmin_b, mut dmin1_b, mut dmin2_b, mut dn_b, mut dnm1_b, mut dnm2_b) = outputs();

        // sigma = 1e10 dominates DTHRESH = eps*(sigma+tau), so any tau this
        // much smaller than sigma is flushed to zero.
        dlasq5(
            1,
            4,
            &mut z_tiny_tau,
            0,
            &mut 1e-10,
            1e10,
            &mut dmin_a,
            &mut dmin1_a,
            &mut dmin2_a,
            &mut dn_a,
            &mut dnm1_a,
            &mut dnm2_a,
            true,
            EPS,
        );
        dlasq5(
            1,
            4,
            &mut z_zero_tau,
            0,
            &mut 0.0,
            1e10,
            &mut dmin_b,
            &mut dmin1_b,
            &mut dmin2_b,
            &mut dn_b,
            &mut dnm1_b,
            &mut dnm2_b,
            true,
            EPS,
        );

        assert_eq!(dmin_a, dmin_b);
        assert_eq!(dmin1_a, dmin1_b);
        assert_eq!(dmin2_a, dmin2_b);
        assert_eq!(dn_a, dn_b);
        assert_eq!(dnm1_a, dnm1_b);
        assert_eq!(dnm2_a, dnm2_b);
        assert_eq!(z_tiny_tau.get_data(), z_zero_tau.get_data());
    }
}
