//! Unit tests for `larft_lvl2`, with expected values hand-computed by
//! stepping through the reference `DLARFT_LVL2` algorithm.

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]
    #![allow(clippy::suboptimal_flops)]

    use fortran_array::prelude::*;
    use lapack_rs::larft_lvl2::dlarft_lvl2;
    use lapack_rs::options::{Direct, Storev};

    /// n=3, k=2, `Forward`/`Columnwise`. Hand-traced against the reference:
    ///
    /// `V` (column-major, `ldv=3`):
    /// ```text
    ///       col1   col2
    /// row1  (1)     c      <- diagonals ("(1)") are never read by the algorithm
    /// row2   a     (1)
    /// row3   b      d
    /// ```
    /// `TAU = [t1, t2] = [2, 3]`, `a=1, b=4, d=5` (`c` is unread, left as a
    /// deliberately implausible sentinel to prove that).
    ///
    /// `I=1`: `T(1,1) = t1`, no off-diagonal (`I-1=0`).
    /// `I=2`: `T(1,2) = -t2*V(2,1) = -t2*a`, then `DGEMV` adds
    /// `-t2 * V(3,1)*V(3,2) = -t2*b*d`, giving `T(1,2) = -t2*(a+b*d)`; the
    /// `DTRMV` then scales by `T(1,1)=t1`: `T(1,2) = -t1*t2*(a+b*d)`.
    /// `T(2,2) = t2`.
    #[test]
    fn forward_columnwise_matches_hand_trace() {
        let (t1, t2) = (2.0_f64, 3.0);
        let (a, b, c, d) = (1.0_f64, 4.0, 999.0, 5.0);
        #[rustfmt::skip]
        let v = FortranArray::new(
            &[
                0.0, a, b,
                c, 0.0, d,
            ],
            &[3, 2],
        );
        let tau = FortranArray::new(&[t1, t2], &[2]);
        let mut t = FortranArray::new(&[0.0_f64; 4], &[2, 2]);
        dlarft_lvl2(
            Direct::Forward,
            Storev::Columnwise,
            3,
            2,
            &v,
            3,
            &tau,
            &mut t,
            2,
        )
        .unwrap();

        let d_ = t.get_data();
        assert_eq!(d_[0], t1); // T(1,1)
        assert_eq!(d_[2], -t1 * t2 * (a + b * d)); // T(1,2)
        assert_eq!(d_[3], t2); // T(2,2)
    }

    /// `k=1`: `T` is always the 1x1 matrix `[tau(1)]`, regardless of `n`,
    /// `direct`, or `storev` — there's no off-diagonal to build.
    #[test]
    fn k_equals_one_is_just_tau() {
        for &direct in &[Direct::Forward, Direct::Backward] {
            for &storev in &[Storev::Columnwise, Storev::Rowwise] {
                // Sized for `Rowwise`'s (ldv, n) = (5, 5) layout; more than
                // `Columnwise` needs, which is harmless.
                let v = FortranArray::new(&(1..=25).map(f64::from).collect::<Vec<_>>(), &[5, 5]);
                let tau = FortranArray::new(&[7.0_f64], &[1]);
                let mut t = FortranArray::new(&[0.0_f64], &[1, 1]);
                dlarft_lvl2(direct, storev, 5, 1, &v, 5, &tau, &mut t, 1).unwrap();
                assert_eq!(t.get_data()[0], 7.0);
            }
        }
    }

    /// A zero `tau(i)` means `H(i) = I`: the reference zeroes `T(1:i,i)`
    /// (Forward) or `T(i:k,i)` (Backward) instead of computing it, and
    /// leaves every other column untouched by that reflector.
    #[test]
    fn zero_tau_zeroes_its_column_forward() {
        let v = FortranArray::new(&[0.5_f64, 0.25, 0.125, 0.6, 0.7, 0.8], &[3, 2]);
        let tau = FortranArray::new(&[0.0_f64, 3.0], &[2]);
        let mut t = FortranArray::new(&[9.0_f64; 4], &[2, 2]);
        dlarft_lvl2(
            Direct::Forward,
            Storev::Columnwise,
            3,
            2,
            &v,
            3,
            &tau,
            &mut t,
            2,
        )
        .unwrap();
        let d = t.get_data();
        assert_eq!(d[0], 0.0); // T(1,1), zeroed by tau(1)=0
        assert_eq!(d[3], 3.0); // T(2,2) = tau(2), unaffected
    }

    #[test]
    fn zero_tau_zeroes_its_column_backward() {
        let v = FortranArray::new(&[0.5_f64, 0.25, 0.125, 0.6, 0.7, 0.8], &[3, 2]);
        let tau = FortranArray::new(&[3.0_f64, 0.0], &[2]);
        let mut t = FortranArray::new(&[9.0_f64; 4], &[2, 2]);
        dlarft_lvl2(
            Direct::Backward,
            Storev::Columnwise,
            3,
            2,
            &v,
            3,
            &tau,
            &mut t,
            2,
        )
        .unwrap();
        let d = t.get_data();
        assert_eq!(d[3], 0.0); // T(2,2), zeroed by tau(2)=0
        assert_eq!(d[0], 3.0); // T(1,1) = tau(1), unaffected
    }

    /// `T` is triangular: for `Forward` every entry strictly below the
    /// diagonal is left untouched by the algorithm (never written), and
    /// likewise strictly above for `Backward`. Prefilling with a sentinel
    /// and checking it survives confirms the routine never writes there.
    #[test]
    fn forward_never_writes_below_the_diagonal() {
        let v = FortranArray::new(&[0.3_f64, 0.4, 0.5, 0.1, 0.2, 0.9], &[3, 2]);
        let tau = FortranArray::new(&[1.5_f64, 2.5], &[2]);
        let sentinel = -777.0_f64;
        let mut t = FortranArray::new(&[0.0, sentinel, 0.0, 0.0], &[2, 2]);
        dlarft_lvl2(
            Direct::Forward,
            Storev::Columnwise,
            3,
            2,
            &v,
            3,
            &tau,
            &mut t,
            2,
        )
        .unwrap();
        assert_eq!(t.get_data()[1], sentinel); // T(2,1), below the diagonal
    }

    #[test]
    fn backward_never_writes_above_the_diagonal() {
        let v = FortranArray::new(&[0.3_f64, 0.4, 0.5, 0.1, 0.2, 0.9], &[3, 2]);
        let tau = FortranArray::new(&[1.5_f64, 2.5], &[2]);
        let sentinel = -777.0_f64;
        let mut t = FortranArray::new(&[0.0, 0.0, sentinel, 0.0], &[2, 2]);
        dlarft_lvl2(
            Direct::Backward,
            Storev::Columnwise,
            3,
            2,
            &v,
            3,
            &tau,
            &mut t,
            2,
        )
        .unwrap();
        assert_eq!(t.get_data()[2], sentinel); // T(1,2), above the diagonal
    }

    /// n=5, k=3, `Forward`/`Columnwise`, with `TAU = [1, 1, 1]` and every
    /// `V` entry distinct (`V(row,col) = row*10+col`) so a transcription
    /// error in the hand trace would show up as a wrong digit rather than
    /// vanishing into a coincidental cancellation. Unlike the `n=3, k=2`
    /// trace above, `I=2`'s trailing `DGEMV` here has `M=3` (not `1`), so
    /// this is the smallest case that actually exercises a multi-row
    /// accumulation rather than a single term:
    ///
    /// `T(1,2) = -TAU(2)*V(2,1) + (-TAU(2))*[V(3,1)*V(3,2) + V(4,1)*V(4,2) +
    /// V(5,1)*V(5,2)] = -21 + (-1)*(31*32+41*42+51*52) = -21 - 5366 = -5387`,
    /// unaffected by the `DTRMV` scale (`TAU(1) = 1`).
    #[test]
    fn forward_columnwise_multirow_gemv_matches_hand_trace() {
        #[rustfmt::skip]
        let v = FortranArray::new(
            &[
                11.0, 21.0, 31.0, 41.0, 51.0,
                12.0, 22.0, 32.0, 42.0, 52.0,
                13.0, 23.0, 33.0, 43.0, 53.0,
            ],
            &[5, 3],
        );
        let tau = FortranArray::new(&[1.0_f64, 1.0, 1.0], &[3]);
        let mut t = FortranArray::new(&[0.0_f64; 9], &[3, 3]);
        dlarft_lvl2(
            Direct::Forward,
            Storev::Columnwise,
            5,
            3,
            &v,
            5,
            &tau,
            &mut t,
            3,
        )
        .unwrap();
        assert_eq!(t.get_data()[3], -5387.0); // T(1,2)
    }
}
