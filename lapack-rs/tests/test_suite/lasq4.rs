//! Unit tests for `lasq4`'s shift-selection logic. This covers the guard
//! clause, the `g`/`ttype` state machine of "case 6" (no information to
//! guide the shift), and the `Z`-free `else` branches of cases 9 and 11.
//! The `Z`-driven cases (2-5, 7, 8, 10) require constructing a `qd` array
//! that simultaneously satisfies several exact `d`-equality conditions and
//! the "approximate contribution to norm squared" loop's index range; that
//! is not attempted here, so those branches are exercised only
//! transitively (by the crate's own hand-verified translation, not by a
//! dedicated test) until a bidiagonal-SVD caller of `lasq4` exists to
//! generate realistic inputs for them.

#[cfg(test)]
mod tests {
    // The expected value here is deliberately computed the same unfused way
    // `lasq4`'s own `g += third*(1-g)` is (see that file's module docs), so
    // `mul_add` would round differently and defeat the point of the check.
    #![allow(clippy::float_cmp, clippy::suboptimal_flops)]

    use fortran_array::prelude::*;
    use lapack_rs::lasq4::dlasq4;

    /// `dmin <= 0` forces `tau = -dmin`, `ttype = -1`, unconditionally.
    #[test]
    fn dmin_non_positive_forces_shift() {
        let z = FortranArray::new(&[0.0_f64; 4], &[4]);
        let (mut tau, mut ttype, mut g) = (0.0, 0, 0.0);
        dlasq4(
            1, 1, &z, 0, 1, -3.0, 0.0, 0.0, 0.0, 0.0, 0.0, &mut tau, &mut ttype, &mut g,
        );
        assert_eq!(tau, 3.0);
        assert_eq!(ttype, -1);
    }

    /// Case 12: more than two eigenvalues deflated since the last call
    /// (`n0in > n0+2`) means there is no information to guide the shift.
    #[test]
    fn case_twelve_many_deflated_has_no_information() {
        let z = FortranArray::new(&[0.0_f64; 4], &[4]);
        let (mut tau, mut ttype, mut g) = (0.0, 0, 0.0);
        // n0 = 1, n0in = 5 = n0+4 > n0+2.
        dlasq4(
            1, 1, &z, 0, 5, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, &mut tau, &mut ttype, &mut g,
        );
        assert_eq!(tau, 0.0);
        assert_eq!(ttype, -12);
    }

    /// Case 6 ("no information to guide us", `n0in == n0` and `dmin`
    /// matches none of `dn`/`dn1`/`dn2`): `g`/`ttype` are carried across
    /// calls, so three successive calls exercise all three sub-branches of
    /// the state machine that picks `g`.
    #[test]
    fn case_six_state_machine_across_calls() {
        // dmin (8.0) matches none of dn/dn1/dn2, forcing case 6 regardless
        // of Z's contents (never read on this path).
        let z = FortranArray::new(&[0.0_f64; 4], &[4]);
        let dmin = 8.0;
        let (dn, dn1, dn2) = (1.0, 2.0, 3.0);

        // First call: ttype starts at an arbitrary non-(-6/-18) value, so
        // g is reset to qurtr = 0.25.
        let (mut tau, mut ttype, mut g) = (0.0, 0, 0.0);
        dlasq4(
            1, 1, &z, 0, 1, dmin, dmin, dmin, dn, dn1, dn2, &mut tau, &mut ttype, &mut g,
        );
        assert_eq!(g, 0.250_f64);
        assert_eq!(tau, 0.250_f64 * dmin);
        assert_eq!(ttype, -6);

        // Second call: ttype is now -6 (carried over), so
        // g := g + third*(1-g).
        let g_before = g;
        dlasq4(
            1, 1, &z, 0, 1, dmin, dmin, dmin, dn, dn1, dn2, &mut tau, &mut ttype, &mut g,
        );
        let expected_g = g_before + 0.3330_f64 * (1.0 - g_before);
        assert_eq!(g, expected_g);
        assert_eq!(tau, expected_g * dmin);
        assert_eq!(ttype, -6);

        // Third call, with ttype manually reset to -18: g := qurtr*third.
        ttype = -18;
        dlasq4(
            1, 1, &z, 0, 1, dmin, dmin, dmin, dn, dn1, dn2, &mut tau, &mut ttype, &mut g,
        );
        assert_eq!(g, 0.250_f64 * 0.3330_f64);
        assert_eq!(tau, 0.250_f64 * 0.3330_f64 * dmin);
        assert_eq!(ttype, -6);
    }

    /// Case 9 (`n0in == n0+1`, `else` branch: `dmin1` doesn't match both
    /// `dn1`/`dmin2` matches `dn2`, so cases 7/8 don't apply): `s =
    /// qurtr*dmin1`, unless `dmin1 == dn1` in which case `s = half*dmin1`.
    #[test]
    fn case_nine_deflated_one_eigenvalue() {
        let z = FortranArray::new(&[0.0_f64; 4], &[4]);

        // dmin1 (6.0) != dn1 (1.0) forces the case 7/8 condition
        // (`dmin1==dn1 AND dmin2==dn2`) false regardless of dmin2/dn2,
        // landing in case 9's else branch; dmin1 != dn1 there too, so
        // s = qurtr*dmin1.
        let (mut tau, mut ttype, mut g) = (0.0, 0, 0.0);
        dlasq4(
            1, 1, &z, 0, 2, 1.0, 6.0, 0.0, 0.0, 1.0, 0.0, &mut tau, &mut ttype, &mut g,
        );
        assert_eq!(tau, 0.250_f64 * 6.0);
        assert_eq!(ttype, -9);

        // dmin1 (6.0) == dn1 (6.0) now, but dmin2 (1.0) != dn2 (2.0) still
        // forces the case 7/8 condition false via the second conjunct, so
        // this still lands in case 9 - whose own `dmin1==dn1` check then
        // fires, giving s = half*dmin1 instead.
        dlasq4(
            1, 1, &z, 0, 2, 1.0, 6.0, 1.0, 0.0, 6.0, 2.0, &mut tau, &mut ttype, &mut g,
        );
        assert_eq!(tau, 0.50_f64 * 6.0);
        assert_eq!(ttype, -9);
    }

    /// Case 11 (`n0in == n0+2`, `else` branch, reached whenever `dmin2 !=
    /// dn2`): `s = qurtr*dmin2`.
    #[test]
    fn case_eleven_deflated_two_eigenvalues_no_extra_info() {
        let z = FortranArray::new(&[0.0_f64; 4], &[4]);
        let (mut tau, mut ttype, mut g) = (0.0, 0, 0.0);
        dlasq4(
            1, 1, &z, 0, 3, 1.0, 0.0, 5.0, 0.0, 0.0, 0.0, &mut tau, &mut ttype, &mut g,
        );
        assert_eq!(tau, 0.250_f64 * 5.0);
        assert_eq!(ttype, -11);
    }
}
