//! Unit tests for `syswapr`, with expected values hand-computed from the
//! defining property: swapping indices `i1`/`i2` in a symmetric matrix
//! `A` gives `A'[i][j] = A[perm(i)][perm(j)]`, `perm` transposing
//! `i1 <-> i2`.

#[cfg(test)]
mod tests {
    // Every value below is exactly representable.
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::options::Uplo;
    use lapack_rs::syswapr::dsyswapr;

    /// Full symmetric matrix (for reference, not what's stored):
    /// ```text
    /// [ 1 2 3 ]
    /// [ 2 4 5 ]
    /// [ 3 5 6 ]
    /// ```
    /// Upper-stored: `(1,1)=1, (1,2)=2, (1,3)=3, (2,2)=4, (2,3)=5, (3,3)=6`.
    /// Swapping `i1=1`, `i2=3` gives
    /// `A'[i][j] = A[perm(i)][perm(j)]`: `(1,1)=6, (1,2)=5, (1,3)=3,
    /// (2,2)=4, (2,3)=2, (3,3)=1` - `(1,3)` is unchanged since it's the
    /// single entry linking the two swapped indices to each other.
    #[test]
    fn upper_stored_swap() {
        let mut a = FortranArray::new(&[1.0, 0.0, 0.0, 2.0, 4.0, 0.0, 3.0, 5.0, 6.0_f64], &[3, 3]);
        dsyswapr(Uplo::Upper, 3, &mut a, 3, 1, 3);
        assert_eq!(a[(1, 1)], 6.0);
        assert_eq!(a[(1, 2)], 5.0);
        assert_eq!(a[(1, 3)], 3.0);
        assert_eq!(a[(2, 2)], 4.0);
        assert_eq!(a[(2, 3)], 2.0);
        assert_eq!(a[(3, 3)], 1.0);
    }

    /// Same matrix, lower-stored: `(1,1)=1, (2,1)=2, (3,1)=3, (2,2)=4,
    /// (3,2)=5, (3,3)=6`. Swapping `i1=1`, `i2=3` gives the transpose of
    /// the upper-stored case's result.
    #[test]
    fn lower_stored_swap() {
        let mut a = FortranArray::new(&[1.0, 2.0, 3.0, 0.0, 4.0, 5.0, 0.0, 0.0, 6.0_f64], &[3, 3]);
        dsyswapr(Uplo::Lower, 3, &mut a, 3, 1, 3);
        assert_eq!(a[(1, 1)], 6.0);
        assert_eq!(a[(2, 1)], 5.0);
        assert_eq!(a[(3, 1)], 3.0);
        assert_eq!(a[(2, 2)], 4.0);
        assert_eq!(a[(3, 2)], 2.0);
        assert_eq!(a[(3, 3)], 1.0);
    }

    /// Swapping non-adjacent, non-extremal indices in a larger matrix:
    /// `i1=2`, `i2=4` out of `n=4`, exercising all three swap phases
    /// (before `i1`, between `i1`/`i2`, after `i2`).
    /// Full matrix:
    /// ```text
    /// [ 1  2  3  4 ]
    /// [ 2  5  6  7 ]
    /// [ 3  6  8  9 ]
    /// [ 4  7  9 10 ]
    /// ```
    /// Swapping indices 2 and 4: `A'[i][j] = A[perm(i)][perm(j)]`.
    #[test]
    fn swap_in_the_middle() {
        let mut a = FortranArray::new(
            &[
                1.0, 0.0, 0.0, 0.0, 2.0, 5.0, 0.0, 0.0, 3.0, 6.0, 8.0, 0.0, 4.0, 7.0, 9.0, 10.0_f64,
            ],
            &[4, 4],
        );
        dsyswapr(Uplo::Upper, 4, &mut a, 4, 2, 4);
        // A'[1][1..4] = A[1][perm(1..4)] = A[1][1,4,3,2] = 1,4,3,2
        assert_eq!(a[(1, 1)], 1.0);
        assert_eq!(a[(1, 2)], 4.0);
        assert_eq!(a[(1, 3)], 3.0);
        assert_eq!(a[(1, 4)], 2.0);
        // A'[2][2..4] = A[4][4,3,2] = 10,9,7
        assert_eq!(a[(2, 2)], 10.0);
        assert_eq!(a[(2, 3)], 9.0);
        assert_eq!(a[(2, 4)], 7.0);
        // A'[3][3..4] = A[3][3,2] = 8,6
        assert_eq!(a[(3, 3)], 8.0);
        assert_eq!(a[(3, 4)], 6.0);
        // A'[4][4] = A[2][2] = 5
        assert_eq!(a[(4, 4)], 5.0);
    }
}
