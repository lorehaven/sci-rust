//! Unit tests for `larnv`, with expected values hand-computed from the
//! underlying `laruv` draws (reusing `laruv`'s own hand-traced seed).

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]
    #![allow(clippy::suboptimal_flops)]

    use fortran_array::prelude::*;
    use lapack_rs::larnv::{clarnv, dlarnv, zlarnv};
    use num_core::complex::Complex;

    /// Both draws behind every case here: `u1 = 0.6866396027342354` (`MM`'s
    /// row 0 applied to `iseed = [1, 2, 3, 5]`) and `u2 = 0.9104670537402519`
    /// (row 1, applied to the *same* starting seed — `laruv`'s established
    /// "every row in one call starts from the same base seed" behaviour,
    /// confirmed by `laruv`'s own tests/parity sweep). Both are the exact
    /// values `laruv`'s hand trace already verified against the reference.
    const U1: f64 = 0.686_639_602_734_235_4;
    const U2: f64 = 0.910_467_053_740_251_9;

    /// `idist = 1`: uniform `(0,1)`, one draw per output — copies `laruv`'s
    /// own first value straight through.
    #[test]
    fn real_idist_1_is_a_plain_copy() {
        let mut iseed = [1, 2, 3, 5];
        let mut x = FortranArray::new(&[0.0_f64], &[1]);
        dlarnv(1, &mut iseed, 1, &mut x);
        assert_eq!(x.get_data()[0], U1);
    }

    /// `idist = 2`: uniform `(-1,1)`, `2*u - 1`.
    #[test]
    fn real_idist_2_rescales_to_the_symmetric_interval() {
        let mut iseed = [1, 2, 3, 5];
        let mut x = FortranArray::new(&[0.0_f64], &[1]);
        dlarnv(2, &mut iseed, 1, &mut x);
        assert_eq!(x.get_data()[0], 2.0 * U1 - 1.0);
    }

    /// `idist = 3`: normal `(0,1)` via Box-Muller, `sqrt(-2*ln(u1)) *
    /// cos(2*pi*u2)` — consumes *two* draws for a single output, so `n = 1`
    /// still pulls both `U1` and `U2` from `laruv` in one call.
    #[test]
    fn real_idist_3_is_box_muller() {
        let mut iseed = [1, 2, 3, 5];
        let mut x = FortranArray::new(&[0.0_f64], &[1]);
        dlarnv(3, &mut iseed, 1, &mut x);
        let twopi = std::f64::consts::TAU;
        let expected = (-2.0 * U1.ln()).sqrt() * (twopi * U2).cos();
        assert_eq!(x.get_data()[0], expected);
    }

    /// Complex `idist = 1`: uniform on the unit square — real part `u1`,
    /// imaginary part `u2`, *always* two draws per output (unlike the real
    /// form, where only `idist = 3` doubles up).
    #[test]
    fn complex_idist_1_pairs_up_both_draws() {
        let mut iseed = [1, 2, 3, 5];
        let mut x = FortranArray::new(&[Complex::new(0.0_f64, 0.0)], &[1]);
        zlarnv(1, &mut iseed, 1, &mut x);
        assert_eq!(x.get_data()[0], Complex::new(U1, U2));
    }

    /// Complex `idist = 5`: uniform on the unit circle, `exp(i*2*pi*u2)` —
    /// note it's `u2` (the *second* draw) that sets the angle, not `u1`.
    #[test]
    fn complex_idist_5_has_unit_modulus() {
        let mut iseed = [1, 2, 3, 5];
        let mut x = FortranArray::new(&[Complex::new(0.0_f64, 0.0)], &[1]);
        zlarnv(5, &mut iseed, 1, &mut x);
        let v = x.get_data()[0];
        assert!((v.norm() - 1.0).abs() < 1e-12);
        let twopi = std::f64::consts::TAU;
        assert_eq!(v, Complex::new((twopi * U2).cos(), (twopi * U2).sin()));
    }

    /// `n = 0` is a no-op: nothing written, seed untouched.
    #[test]
    fn n_zero_is_a_no_op() {
        let mut iseed = [1, 2, 3, 5];
        let seed_before = iseed;
        let mut x = FortranArray::new(&[9.0_f64], &[1]);
        dlarnv(1, &mut iseed, 0, &mut x);
        assert_eq!(x.get_data()[0], 9.0);
        assert_eq!(iseed, seed_before);
    }

    /// A draw spanning more than one internal 64-wide batch (`n = 130`) still
    /// produces every value in the promised range, real and complex alike.
    #[test]
    fn a_draw_spanning_multiple_batches_stays_in_range() {
        let mut iseed = [11, 22, 33, 41];
        let mut x = FortranArray::new(&[0.0_f64; 130], &[130]);
        dlarnv(1, &mut iseed, 130, &mut x);
        assert!(x.get_data().iter().all(|&v| v > 0.0 && v < 1.0));

        let mut iseed_c = [11, 22, 33, 41];
        let mut xc = FortranArray::new(&[Complex::new(0.0_f32, 0.0); 130], &[130]);
        clarnv(4, &mut iseed_c, 130, &mut xc);
        assert!(xc.get_data().iter().all(|v| v.norm() <= 1.0));
    }
}
