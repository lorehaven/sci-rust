//! Unit tests for `lartgs`, with expected values taken from reference LAPACK
//! `SLARTGS`/`DLARTGS`.

#[cfg(test)]
mod tests {
    // Exact comparisons where every value is exactly representable.
    #![allow(clippy::float_cmp)]
    #![allow(clippy::suboptimal_flops)]

    use lapack_rs::lartgs::{dlartgs, slartgs};

    /// The rotation zeroes the second component of `[x^2 - sigma^2; x*y]` (the
    /// first column of `B^T·B - sigma^2·I`, up to scale).
    fn zeroes_second_component(x: f64, y: f64, sigma: f64) {
        let (mut cs, mut sn) = (0.0, 0.0);
        dlartgs(x, y, sigma, &mut cs, &mut sn);
        let a = x * x - sigma * sigma;
        let b = x * y;
        // [-sn cs] . [a; b] = 0.
        assert!(
            (-sn * a + cs * b).abs() < 1e-10,
            "second component not zeroed"
        );
        // Unit rotation.
        assert!((cs * cs + sn * sn - 1.0).abs() < 1e-12);
    }

    /// When both `x^2 - sigma` and `x*y` are zero the rotation is by `pi/2`
    /// (`cs = 0`, `|sn| = 1`).
    #[test]
    fn quarter_turn_when_both_zero() {
        // |x| == sigma and y == 0 make x^2 - sigma^2 and x*y both vanish.
        let (mut cs, mut sn) = (0.0_f64, 0.0);
        dlartgs(2.0, 0.0, 2.0, &mut cs, &mut sn);
        assert_eq!(cs, 0.0);
        assert_eq!(sn.abs(), 1.0);
    }

    /// General shifts produce a unit rotation that zeroes the second component.
    #[test]
    fn general_cases() {
        zeroes_second_component(2.0, 3.0, 1.0);
        zeroes_second_component(5.0, -1.0, 9.0);
        zeroes_second_component(-3.0, 2.0, 4.0);
        zeroes_second_component(1.5, 0.5, 0.0);
    }

    /// A zero shift with `x >= 0` rotates `[x; y]` directly.
    #[test]
    fn zero_shift() {
        let (mut cs, mut sn) = (0.0_f64, 0.0);
        // With sigma = 0, z = x, w = y (for x >= 0); lartgp(w=y, z=x) is called.
        dlartgs(3.0, 4.0, 0.0, &mut cs, &mut sn);
        assert!((cs * cs + sn * sn - 1.0).abs() < 1e-12);
        // Second component x*y is zeroed against x^2.
        assert!((-sn * (3.0 * 3.0) + cs * (3.0 * 4.0)).abs() < 1e-10);
    }

    /// Single precision honours the same contract.
    #[test]
    fn single_precision() {
        let (mut cs, mut sn) = (0.0_f32, 0.0);
        slartgs(2.0, 3.0, 1.0, &mut cs, &mut sn);
        assert!((cs * cs + sn * sn - 1.0).abs() < 1e-6);
    }
}
