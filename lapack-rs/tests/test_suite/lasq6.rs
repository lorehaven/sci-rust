//! Unit tests for `lasq6`, hand-traced against the reference's own
//! `Z(J4-2) = D + Z(J4-1)` / division / `MIN` recurrence for small qd
//! arrays where the safmin-underflow guard never fires (every value here is
//! an ordinary `O(1)` magnitude, far from `safmin`), so every step lands in
//! the reference's middle ("safe division") branch.

#[cfg(test)]
mod tests {
    // The exact-zero guard test compares against values that are exactly
    // representable and reached via exact arithmetic (0.0 + 0.0, 7.0 * 0.25,
    // ...), so exact equality is the right check there.
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::lasq6::dlasq6;

    /// `i0=1, n0=3`: `n0-i0-1 = 1`, so the main sweep's `DO` loop range
    /// (`4*i0..=4*(n0-3)` = `4..=0`) is empty and only the "unroll last two
    /// steps" section runs.
    #[test]
    fn unroll_only_hand_computed() {
        let mut z = FortranArray::new(
            &[
                4.0_f64, 0.0, 1.0, 0.0, 2.0, 0.0, 0.5, 0.0, 3.0, 0.0, 0.0, 0.0,
            ],
            &[12],
        );
        let (mut dmin, mut dmin1, mut dmin2, mut dn, mut dnm1, mut dnm2) =
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        dlasq6(
            1, 3, &mut z, 0, &mut dmin, &mut dmin1, &mut dmin2, &mut dn, &mut dnm1, &mut dnm2,
        );

        // First step: Z(2) = 4+1 = 5; temp = Z(5)/Z(2) = 2/5 = 0.4;
        // Z(4) = 1*0.4 = 0.4; dnm1 = 4*0.4 = 1.6.
        assert!((dnm2 - 4.0).abs() < 1e-12);
        assert!((dmin2 - 4.0).abs() < 1e-12);
        assert!((dnm1 - 1.6).abs() < 1e-12);
        // Second step: Z(6) = 1.6+0.5 = 2.1; temp = Z(9)/Z(6) = 3/2.1 = 10/7;
        // Z(8) = 0.5*10/7 = 5/7; dn = 1.6*10/7 = 16/7.
        assert!((dn - 16.0 / 7.0).abs() < 1e-12);
        assert!((dmin1 - 1.6).abs() < 1e-12);
        assert!((dmin - 1.6).abs() < 1e-12);

        let d = z.get_data();
        assert!((d[1] - 5.0).abs() < 1e-12);
        assert!((d[3] - 0.4).abs() < 1e-12);
        assert!((d[5] - 2.1).abs() < 1e-12);
        assert!((d[7] - 5.0 / 7.0).abs() < 1e-12);
        assert!((d[9] - 16.0 / 7.0).abs() < 1e-12);
        // EMIN is untouched by the unroll section here, so it stays at its
        // initial value Z(5) = 2.0.
        assert!((d[11] - 2.0).abs() < 1e-12);
    }

    /// `i0=1, n0=4`: the main sweep runs exactly once (`j4 = 4`) before the
    /// unroll section, exercising `EMIN`'s in-loop update too.
    #[test]
    fn main_sweep_and_unroll_hand_computed() {
        let mut z = FortranArray::new(
            &[
                9.0_f64, 0.0, 1.0, 0.0, 4.0, 0.0, 2.0, 0.0, 6.0, 0.0, 0.5, 0.0, 3.0, 0.0, 0.0, 0.0,
            ],
            &[16],
        );
        let (mut dmin, mut dmin1, mut dmin2, mut dn, mut dnm1, mut dnm2) =
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        dlasq6(
            1, 4, &mut z, 0, &mut dmin, &mut dmin1, &mut dmin2, &mut dn, &mut dnm1, &mut dnm2,
        );

        // Loop step (j4=4): Z(2)=9+1=10; temp=Z(5)/Z(2)=4/10=0.4;
        // Z(4)=1*0.4=0.4; d=9*0.4=3.6; dmin=min(9,3.6)=3.6;
        // emin=min(4,0.4)=0.4.
        assert!((dnm2 - 3.6).abs() < 1e-12);
        assert!((dmin2 - 3.6).abs() < 1e-12);

        // Unroll step 1 (j4=8): Z(6)=3.6+2=5.6; temp=Z(9)/Z(6)=6/5.6=15/14;
        // Z(8)=2*15/14=15/7; dnm1=3.6*15/14=27/7≈3.857142857142857.
        assert!((dnm1 - 27.0 / 7.0).abs() < 1e-9);
        assert!((dmin1 - 3.6).abs() < 1e-9);

        // Unroll step 2 (j4=12): Z(10)=27/7+0.5=61/14; temp=Z(13)/Z(10)
        // =3/(61/14)=42/61; dn=(27/7)*(42/61)=162/61≈2.6557377049180326.
        assert!((dn - 162.0 / 61.0).abs() < 1e-9);
        assert!((dmin - 162.0 / 61.0).abs() < 1e-9);

        let d = z.get_data();
        assert!((d[1] - 10.0).abs() < 1e-12);
        assert!((d[3] - 0.4).abs() < 1e-12);
        assert!((d[5] - 5.6).abs() < 1e-9);
        assert!((d[7] - 15.0 / 7.0).abs() < 1e-9);
        assert!((d[9] - 61.0 / 14.0).abs() < 1e-9);
        assert!((d[11] - 21.0 / 61.0).abs() < 1e-9);
        assert!((d[13] - 162.0 / 61.0).abs() < 1e-9);
        // EMIN keeps the value the (single) loop iteration set it to.
        assert!((d[15] - 0.4).abs() < 1e-12);
    }

    /// Forces `Z(J4-2) == 0` in the first unroll step by making both the
    /// running `d` and the adjacent `e` value exactly zero, exercising the
    /// exact-zero guard branch (`Z(J4)=0`, `DNM1` taken directly from the
    /// next `q`, `EMIN=0`) rather than the safe-division branch.
    #[test]
    fn exact_zero_guard_hand_computed() {
        let mut z = FortranArray::new(
            &[
                0.0_f64, 0.0, 0.0, 0.0, 7.0, 0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 0.0,
            ],
            &[12],
        );
        let (mut dmin, mut dmin1, mut dmin2, mut dn, mut dnm1, mut dnm2) =
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        dlasq6(
            1, 3, &mut z, 0, &mut dmin, &mut dmin1, &mut dmin2, &mut dn, &mut dnm1, &mut dnm2,
        );

        assert_eq!(dnm2, 0.0);
        assert_eq!(dmin2, 0.0);
        // Z(2) = 0+0 = 0 exactly -> zero-guard branch: dnm1 = Z(5) = 7.0.
        assert_eq!(dnm1, 7.0);
        assert_eq!(dmin1, 7.0);

        // Second unroll step (safe branch): Z(6)=7+1=8;
        // temp=Z(9)/Z(6)=2/8=0.25; Z(8)=1*0.25=0.25; dn=7*0.25=1.75.
        assert_eq!(dn, 1.75);
        assert_eq!(dmin, 1.75);

        let d = z.get_data();
        assert_eq!(d[1], 0.0);
        assert_eq!(d[3], 0.0);
        assert_eq!(d[5], 8.0);
        assert_eq!(d[7], 0.25);
        assert_eq!(d[9], 1.75);
        // The zero-guard branch reset EMIN to 0, and nothing after it
        // updates EMIN again.
        assert_eq!(d[11], 0.0);
    }
}
