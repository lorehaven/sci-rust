//! Unit tests for `lamc3`. Trivial by design — it is exactly `A + B`.

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]

    use lapack_rs::lamc3::{dlamc3, slamc3};

    #[test]
    fn adds_its_two_operands() {
        assert_eq!(slamc3(1.5_f32, 2.25), 3.75);
        assert_eq!(dlamc3(1.5_f64, 2.25), 3.75);
    }

    #[test]
    fn produces_a_genuinely_rounded_intermediate() {
        // `1.0 + f32::EPSILON/2` rounds back down to exactly `1.0` — the
        // rounding this routine exists to force actually happens here rather
        // than being algebraically simplified away.
        let half_eps = f32::EPSILON / 2.0;
        assert_eq!(slamc3(1.0, half_eps), 1.0);
        assert_ne!(half_eps, 0.0);
    }

    #[test]
    fn propagates_special_values() {
        assert!(dlamc3(f64::NAN, 1.0).is_nan());
        assert_eq!(dlamc3(f64::INFINITY, 1.0), f64::INFINITY);
        assert_eq!(dlamc3(0.0, -0.0), 0.0);
    }
}
