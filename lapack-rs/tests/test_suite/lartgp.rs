//! Unit tests for `lartgp`, with expected values taken from reference LAPACK
//! `SLARTGP`/`DLARTGP`.

#[cfg(test)]
mod tests {
    // Exact comparisons where every value is exactly representable.
    #![allow(clippy::float_cmp)]
    #![allow(clippy::suboptimal_flops)]

    use lapack_rs::lartgp::{dlartgp, slartgp};

    /// `g == 0` gives `cs = ±1` (the sign of `f`), `sn = 0`, `r = |f|`.
    #[test]
    fn g_zero() {
        let (mut cs, mut sn, mut r) = (0.0_f64, 0.0, 0.0);
        dlartgp(-3.0, 0.0, &mut cs, &mut sn, &mut r);
        assert_eq!((cs, sn, r), (-1.0, 0.0, 3.0));
    }

    /// `f == 0` (and `g != 0`) gives `cs = 0`, `sn = ±1` (the sign of `g`),
    /// `r = |g|`.
    #[test]
    fn f_zero() {
        let (mut cs, mut sn, mut r) = (0.0_f64, 0.0, 0.0);
        dlartgp(0.0, -4.0, &mut cs, &mut sn, &mut r);
        assert_eq!((cs, sn, r), (0.0, -1.0, 4.0));
    }

    /// A 3-4-5 triangle: `cs = 3/5`, `sn = 4/5`, `r = 5`, all exact in binary.
    #[test]
    fn pythagorean() {
        let (mut cs, mut sn, mut r) = (0.0_f64, 0.0, 0.0);
        dlartgp(3.0, 4.0, &mut cs, &mut sn, &mut r);
        assert_eq!(r, 5.0);
        assert_eq!(cs, 0.6);
        assert_eq!(sn, 0.8);
    }

    /// The rotation zeroes the second component and `r` is nonnegative.
    #[test]
    fn rotation_zeroes_second_component() {
        for &(f, g) in &[(2.0_f64, -5.0), (-1.5, 3.0), (7.0, 2.0), (-4.0, -4.0)] {
            let (mut cs, mut sn, mut r) = (0.0, 0.0, 0.0);
            dlartgp(f, g, &mut cs, &mut sn, &mut r);
            // [-sn cs] . [f; g] = 0.
            assert!((-sn * f + cs * g).abs() < 1e-12);
            // [cs sn] . [f; g] = r.
            assert!((cs * f + sn * g - r).abs() < 1e-12);
            assert!(r >= 0.0, "r must be nonnegative");
            assert!((cs * cs + sn * sn - 1.0).abs() < 1e-12);
        }
    }

    /// Single precision honours the same contract.
    #[test]
    fn single_precision() {
        let (mut cs, mut sn, mut r) = (0.0_f32, 0.0, 0.0);
        slartgp(3.0, 4.0, &mut cs, &mut sn, &mut r);
        assert_eq!(r, 5.0);
        assert_eq!(cs, 0.6);
        assert_eq!(sn, 0.8);
    }
}
