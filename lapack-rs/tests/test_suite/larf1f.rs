//! Unit tests for `larf1f`, with expected values hand-computed by stepping
//! through the reference `DLARF1F` algorithm (`v(1) = 1`, implicit/unstored).

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::larf1f::dlarf1f;
    use lapack_rs::options::Side;

    #[test]
    fn tau_zero_is_a_no_op() {
        let v = FortranArray::new(&[0.0_f64, 1.0, 2.0], &[3]);
        let mut c = FortranArray::new(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2]);
        let orig = c.get_data().to_vec();
        let mut work = FortranArray::new(&[0.0_f64; 2], &[2]);
        dlarf1f(Side::Left, 3, 2, &v, 1, 0.0, &mut c, 3, &mut work).unwrap();
        assert_eq!(c.get_data(), &orig[..]);
    }

    /// `Left`, `m=3, n=2, ldc=3`, `v = [1, a, b] = [1, 2, 3]`, `tau = 1`:
    ///
    /// `w(j) = C(1,j) + a*C(2,j) + b*C(3,j)`, then `C(1,j) -= tau*w(j)` and
    /// `C(2:3,j) -= tau*v(2:3)*w(j)`. With `C = [[1,4],[2,5],[3,6]]`
    /// (column-major: col1 = `[1,2,3]`, col2 = `[4,5,6]`):
    ///
    /// `w(1) = 1 + 2*2 + 3*3 = 14`, `w(2) = 4 + 2*5 + 3*6 = 32`, giving
    /// `C = [[-13,-28],[-26,-59],[-39,-90]]` (`C(3,2) = 6 - 1*3*32 = -90`).
    #[test]
    fn left_matches_hand_trace() {
        let v = FortranArray::new(&[0.0_f64, 2.0, 3.0], &[3]);
        let mut c = FortranArray::new(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2]);
        let mut work = FortranArray::new(&[0.0_f64; 2], &[2]);
        dlarf1f(Side::Left, 3, 2, &v, 1, 1.0, &mut c, 3, &mut work).unwrap();
        assert_eq!(c.get_data(), &[-13.0, -26.0, -39.0, -28.0, -59.0, -90.0]);
    }

    /// `Right`, `m=2, n=3, ldc=2`, `v = [1, a, b] = [1, 2, 3]`, `tau = 1`:
    ///
    /// `w(i) = C(i,1) + a*C(i,2) + b*C(i,3)`, then `C(i,1) -= tau*w(i)` and
    /// `C(i,2:3) -= tau*w(i)*v(2:3)`. With `C = [[1,3,5],[2,4,6]]`
    /// (column-major: col1 = `[1,2]`, col2 = `[3,4]`, col3 = `[5,6]`):
    ///
    /// `w(1) = 1 + 3*2 + 5*3 = 22`, `w(2) = 2 + 4*2 + 6*3 = 28`, giving
    /// `C = [[-21,-41,-61],[-26,-52,-78]]`.
    #[test]
    fn right_matches_hand_trace() {
        let v = FortranArray::new(&[0.0_f64, 2.0, 3.0], &[3]);
        let mut c = FortranArray::new(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        let mut work = FortranArray::new(&[0.0_f64; 2], &[2]);
        dlarf1f(Side::Right, 2, 3, &v, 1, 1.0, &mut c, 2, &mut work).unwrap();
        assert_eq!(c.get_data(), &[-21.0, -26.0, -41.0, -52.0, -61.0, -78.0]);
    }

    /// When every entry of `v` past the implicit leading `1` is zero,
    /// `lastv` trims all the way down to `1`: `H` reduces to a plain
    /// `(1 - tau)` scale of `C`'s first row (`Left`), not a `GEMV`/`GER`
    /// pair — a separate code path in both the reference and this port.
    #[test]
    fn all_zero_tail_scales_the_first_row_only() {
        let v = FortranArray::new(&[0.0_f64, 0.0, 0.0], &[3]);
        let mut c = FortranArray::new(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2]);
        let mut work = FortranArray::new(&[0.0_f64; 2], &[2]);
        dlarf1f(Side::Left, 3, 2, &v, 1, 2.0, &mut c, 3, &mut work).unwrap();
        let d = c.get_data();
        assert_eq!(d[0], (1.0 - 2.0) * 1.0); // C(1,1)
        assert_eq!(d[3], (1.0 - 2.0) * 4.0); // C(1,2)
        assert_eq!(d[1], 2.0); // C(2,1), untouched
        assert_eq!(d[2], 3.0); // C(3,1), untouched
    }
}
