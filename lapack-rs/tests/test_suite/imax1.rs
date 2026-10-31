//! Unit tests for `imax1`, with expected indices taken from reference LAPACK
//! `ICMAX1`/`IZMAX1`.

#[cfg(test)]
mod tests {
    use fortran_array::prelude::*;
    use lapack_rs::imax1::{icmax1, izmax1};
    use num_core::complex::Complex;

    /// The index of the element with the largest true modulus, 1-based.
    #[test]
    fn finds_the_largest_modulus() {
        // Moduli: 5, 1, 13 -> element 3 wins.
        let cx = FortranArray::new(
            &[
                Complex::new(3.0_f32, 4.0), // |.| = 5
                Complex::new(1.0, 0.0),     // |.| = 1
                Complex::new(5.0, 12.0),    // |.| = 13
            ],
            &[3],
        );
        assert_eq!(icmax1(3, &cx, 1), 3);
    }

    /// `imax1` ranks by the *true* modulus, not the `|Re| + |Im|` norm that
    /// `iamax` uses -- a case where the two disagree.
    #[test]
    fn uses_true_modulus_not_one_norm() {
        // A: Re+Im = 7, modulus = 5.  B: Re+Im = 6, modulus ~= 5.66.
        // By one-norm A wins; by modulus B wins. imax1 must pick B (index 2).
        let cx = FortranArray::new(&[Complex::new(3.0_f64, 4.0), Complex::new(4.0, 4.0)], &[2]);
        assert_eq!(izmax1(2, &cx, 1), 2);
    }

    /// Ties keep the earliest index: the scan advances only on a strictly
    /// larger modulus.
    #[test]
    fn ties_keep_the_earliest_index() {
        let cx = FortranArray::new(
            &[
                Complex::new(1.0_f32, 0.0),
                Complex::new(0.0, 1.0),
                Complex::new(1.0, 0.0),
            ],
            &[3],
        );
        assert_eq!(icmax1(3, &cx, 1), 1);
    }

    /// A single element is trivially the maximum.
    #[test]
    fn single_element_is_index_one() {
        let cx = FortranArray::new(&[Complex::new(-2.0_f64, 7.0)], &[1]);
        assert_eq!(izmax1(1, &cx, 1), 1);
    }

    /// Degenerate arguments return 0: `n < 1` or `incx <= 0`.
    #[test]
    fn degenerate_arguments_return_zero() {
        let cx = FortranArray::new(&[Complex::new(1.0_f32, 1.0)], &[1]);
        assert_eq!(icmax1(0, &cx, 1), 0);
        assert_eq!(icmax1(1, &cx, 0), 0);
        assert_eq!(icmax1(1, &cx, -1), 0);
    }

    /// A stride skips over interleaved elements.
    #[test]
    fn respects_the_stride() {
        // With incx = 2 the routine looks at elements 1 and 3 only.
        let cx = FortranArray::new(
            &[
                Complex::new(1.0_f64, 0.0), // index 1, modulus 1
                Complex::new(9.0, 9.0),     // skipped
                Complex::new(2.0, 0.0),     // index 3, modulus 2
            ],
            &[3],
        );
        assert_eq!(izmax1(2, &cx, 2), 2);
    }
}
