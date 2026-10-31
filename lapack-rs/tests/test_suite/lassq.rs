#[cfg(test)]
mod tests {
    // Exact comparisons: every value below is exactly representable.
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::lassq::*;

    /// Ground truth from reference LAPACK SLASSQ: [3,4] from (scale=1,
    /// sumsq=0) gives (1, 25), since 3² + 4² = 25.
    #[test]
    fn accumulates_a_sum_of_squares() {
        let x = FortranArray::new(&[3.0_f32, 4.0], &[2]);
        let (mut scale, mut sumsq) = (1.0_f32, 0.0_f32);
        slassq(2, &x, 1, &mut scale, &mut sumsq);
        assert_eq!((scale, sumsq), (1.0, 25.0));
    }

    /// The incoming total participates: from (1, 1) the answer is 26, not 25.
    #[test]
    fn folds_in_the_incoming_total() {
        let x = FortranArray::new(&[3.0_f64, 4.0], &[2]);
        let (mut scale, mut sumsq) = (1.0_f64, 1.0_f64);
        dlassq(2, &x, 1, &mut scale, &mut sumsq);
        assert_eq!((scale, sumsq), (1.0, 26.0));
    }

    /// The incoming pair is scaled, not added raw: (scale=2, sumsq=3)
    /// represents 2² * 3 = 12, so the total is 12 + 25 = 37.
    #[test]
    fn the_incoming_pair_is_interpreted_as_scale_squared_times_sumsq() {
        let x = FortranArray::new(&[3.0_f32, 4.0], &[2]);
        let (mut scale, mut sumsq) = (2.0_f32, 3.0_f32);
        slassq(2, &x, 1, &mut scale, &mut sumsq);
        assert_eq!((scale, sumsq), (1.0, 37.0));
    }

    /// A complex element contributes both components: 3² + 4² = 25.
    #[test]
    fn complex_contributes_both_components() {
        let cx = FortranArray::new(&[num_core::complex::Complex::new(3.0_f32, 4.0)], &[1]);
        let (mut scale, mut sumsq) = (1.0_f32, 0.0_f32);
        classq(1, &cx, 1, &mut scale, &mut sumsq);
        assert_eq!((scale, sumsq), (1.0, 25.0));
    }

    /// A NaN accumulator is left completely untouched rather than propagated.
    #[test]
    fn a_nan_accumulator_is_left_alone() {
        let x = FortranArray::new(&[1.0_f64, 2.0], &[2]);
        let (mut scale, mut sumsq) = (f64::NAN, 7.0_f64);
        dlassq(2, &x, 1, &mut scale, &mut sumsq);
        assert!(scale.is_nan());
        assert_eq!(sumsq, 7.0, "sumsq must not be modified either");
    }

    /// The point of the scaled form: values whose squares would overflow are
    /// still accumulated exactly.
    #[test]
    fn survives_values_whose_squares_overflow() {
        let x = FortranArray::new(&[1e300_f64, 1e300], &[2]);
        let (mut scale, mut sumsq) = (1.0_f64, 0.0_f64);
        dlassq(2, &x, 1, &mut scale, &mut sumsq);

        // scale² * sumsq is 2e600, unrepresentable — but the factored form is
        // finite and recovers the norm exactly.
        assert!(scale.is_finite() && sumsq.is_finite());
        let norm = scale * sumsq.sqrt();
        let expected = 1e300_f64 * core::f64::consts::SQRT_2;
        assert!((norm - expected).abs() / norm < 1e-15);
    }

    #[test]
    fn zero_length_leaves_the_total_unchanged() {
        let x = FortranArray::new(&[1.0_f64], &[1]);
        let (mut scale, mut sumsq) = (3.0_f64, 5.0_f64);
        dlassq(0, &x, 1, &mut scale, &mut sumsq);
        assert_eq!((scale, sumsq), (3.0, 5.0));
    }

    #[test]
    fn double_precision_complex() {
        let cx = FortranArray::new(&[num_core::complex::Complex::new(3.0_f64, 4.0)], &[1]);
        let (mut scale, mut sumsq) = (1.0_f64, 0.0_f64);
        zlassq(1, &cx, 1, &mut scale, &mut sumsq);
        assert_eq!((scale, sumsq), (1.0, 25.0));
    }
}
