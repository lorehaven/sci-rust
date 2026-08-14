//! Unit tests for `laruv`, with the first output value hand-computed by
//! stepping through the reference `DLARUV`'s 48-bit LCG arithmetic once.

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::laruv::dlaruv;

    /// One step of `MM`'s row 0 (`[494, 322, 2508, 2549]`) from
    /// `iseed = [1, 2, 3, 5]`, worked out by hand:
    ///
    /// `IT4 = 5*2549 = 12745`; `IT3 = 12745/4096 = 3`, `IT4 -= 4096*3 = 457`.
    /// `IT3 += 3*2549 + 5*2508 = 20187` → `IT3 = 20190`; `IT2 = 20190/4096 =
    /// 4`, `IT3 -= 4096*4 = 3806`. `IT2 += 2*2549+3*2508+5*322 = 14232` →
    /// `IT2 = 14236`; `IT1 = 14236/4096 = 3`, `IT2 -= 4096*3 = 1948`.
    /// `IT1 = (3 + 1*2549+2*2508+3*322+5*494) mod 4096 = 11004 mod 4096 =
    /// 2812`.
    ///
    /// `X(1) = ((2812*4096+1948)*4096+3806)*4096+457) / 4096^4 =
    /// 0.6866396027342354`, and the seed becomes `[2812, 1948, 3806, 457]`.
    #[test]
    fn first_value_matches_hand_traced_lcg_step() {
        let mut iseed = [1, 2, 3, 5];
        let mut x = FortranArray::new(&[0.0_f64], &[1]);
        dlaruv(&mut iseed, 1, &mut x);
        assert_eq!(x.get_data()[0], 0.686_639_602_734_235_4);
        assert_eq!(iseed, [2812, 1948, 3806, 457]);
    }

    /// Every generated value lands strictly inside `(0, 1)` — the reference
    /// explicitly discards (and retries) any draw that rounds up to exactly
    /// `1.0`.
    #[test]
    fn values_are_strictly_inside_the_unit_interval() {
        let mut iseed = [1, 2, 3, 5];
        let mut x = FortranArray::new(&[0.0_f64; 128], &[128]);
        dlaruv(&mut iseed, 128, &mut x);
        assert!(x.get_data().iter().all(|&v| v > 0.0 && v < 1.0));
    }

    /// Continuing from a carried seed reproduces exactly what one longer
    /// draw would have produced. This is *not* because a row cursor carries
    /// over — within a single call, every row steps from the *same*
    /// untouched base seed (`MM`'s row `r` is the `(r+1)`-th power of the
    /// base multiplier, applied once, not chained). What carries `ISEED`
    /// forward between calls is the *last* row processed, i.e.
    /// `base * mult^k` after a `k`-row call — which is exactly the base a
    /// following call needs so that its own `row 0` (`mult^1`) lands on
    /// `base * mult^(k+1)`, the same value a single `(k+1)`-row call's
    /// `row k` (`mult^(k+1)`) would have produced directly. Splitting a draw
    /// is transparent purely because the exponents add up, not because of
    /// any explicit position bookkeeping.
    #[test]
    fn splitting_a_draw_reproduces_one_continuous_draw() {
        let mut seed_one_shot = [7, 11, 13, 15];
        let mut one_shot = FortranArray::new(&[0.0_f64; 6], &[6]);
        dlaruv(&mut seed_one_shot, 6, &mut one_shot);

        let mut seed_two_calls = [7, 11, 13, 15];
        let mut first = FortranArray::new(&[0.0_f64; 3], &[3]);
        dlaruv(&mut seed_two_calls, 3, &mut first);
        let mut second = FortranArray::new(&[0.0_f64; 3], &[3]);
        dlaruv(&mut seed_two_calls, 3, &mut second);

        assert_eq!(&one_shot.get_data()[..3], first.get_data());
        assert_eq!(&one_shot.get_data()[3..], second.get_data());
        assert_eq!(seed_one_shot, seed_two_calls);
    }

    /// `n` beyond 128 silently caps at 128 values — the reference does not
    /// validate `n <= 128`.
    #[test]
    fn n_beyond_128_caps_silently() {
        let mut seed_capped = [1, 2, 3, 5];
        let mut x_capped = FortranArray::new(&[0.0_f64; 128], &[128]);
        dlaruv(&mut seed_capped, 200, &mut x_capped);

        let mut seed_exact = [1, 2, 3, 5];
        let mut x_exact = FortranArray::new(&[0.0_f64; 128], &[128]);
        dlaruv(&mut seed_exact, 128, &mut x_exact);

        assert_eq!(x_capped.get_data(), x_exact.get_data());
        assert_eq!(seed_capped, seed_exact);
    }
}
