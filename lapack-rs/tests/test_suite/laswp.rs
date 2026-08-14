//! Unit tests for `laswp`, with expected values taken from reference LAPACK
//! `SLASWP`/`DLASWP`/`CLASWP`.

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::laswp::dlaswp;

    /// Column-major 4x2: rows are `[1,2]`, `[3,4]`, `[5,6]`, `[7,8]`.
    fn a() -> FortranArray<f64> {
        FortranArray::new(&[1.0, 3.0, 5.0, 7.0, 2.0, 4.0, 6.0, 8.0], &[4, 2])
    }

    #[test]
    fn forward_swaps_rows_in_ipiv_order() {
        let mut a = a();
        // IPIV(1)=3: swap rows 1,3. IPIV(2)=2: no-op. IPIV(3)=1... but row 1
        // now holds the old row 3 -- reference re-reads the *current* row 1.
        let ipiv = FortranArray::new(&[3, 2, 4], &[3]);
        dlaswp(2, &mut a, 4, 1, 3, &ipiv, 1);
        // After swap(1,3): rows = [5,6],[3,4],[1,2],[7,8].
        // IPIV(2)=2: no-op.
        // IPIV(3)=4: swap rows 3,4 -> [5,6],[3,4],[7,8],[1,2].
        assert_eq!(a.get_data(), &[5.0, 3.0, 7.0, 1.0, 6.0, 4.0, 8.0, 2.0]);
    }

    #[test]
    fn no_op_when_pivot_equals_row() {
        let mut a = a();
        let original = a.get_data().to_vec();
        let ipiv = FortranArray::new(&[1, 2, 3, 4], &[4]);
        dlaswp(2, &mut a, 4, 1, 4, &ipiv, 1);
        assert_eq!(a.get_data(), &original[..]);
    }

    #[test]
    fn incx_zero_is_a_no_op() {
        let mut a = a();
        let original = a.get_data().to_vec();
        let ipiv = FortranArray::new(&[3, 2, 4], &[3]);
        dlaswp(2, &mut a, 4, 1, 3, &ipiv, 0);
        assert_eq!(a.get_data(), &original[..]);
    }

    /// Applying the same `ipiv` a second time with `incx = -1` undoes the
    /// first application -- the standard LAPACK idiom for reversing a
    /// pivoting sequence, since each row transposition is its own inverse
    /// and `incx = -1` walks them in reverse order.
    #[test]
    fn negative_incx_undoes_the_forward_pass() {
        let mut a = a();
        let original = a.get_data().to_vec();
        let ipiv = FortranArray::new(&[3, 2, 4], &[3]);
        dlaswp(2, &mut a, 4, 1, 3, &ipiv, 1);
        assert_ne!(a.get_data(), &original[..]);
        dlaswp(2, &mut a, 4, 1, 3, &ipiv, -1);
        assert_eq!(a.get_data(), &original[..]);
    }
}
