//! Unit tests for `heswapr`, with expected values hand-computed from the
//! defining property: swapping indices `i1`/`i2` in a Hermitian matrix
//! `A` gives `A'[i][j] = A[perm(i)][perm(j)]`, `perm` transposing
//! `i1 <-> i2`, and off-diagonal entries below the swapped-to position
//! are the conjugate of their stored mirror.

#[cfg(test)]
mod tests {
    use fortran_array::prelude::*;
    use lapack_rs::heswapr::zheswapr;
    use lapack_rs::options::Uplo;
    use num_core::complex::Complex;

    /// Full Hermitian matrix (for reference, not what's stored):
    /// ```text
    /// [   2    1+2i   3-1i ]
    /// [ 1-2i     5      4i ]
    /// [ 3+1i   -4i       7 ]
    /// ```
    /// Upper-stored: `(1,1)=2, (1,2)=1+2i, (1,3)=3-1i, (2,2)=5, (2,3)=4i,
    /// (3,3)=7`. Swapping `i1=1`, `i2=3`:
    /// - `A'[1][1] = A[3][3] = 7`
    /// - `A'[1][2] = A[3][2] = conj(A[2][3]) = conj(4i) = -4i`
    /// - `A'[1][3] = A[3][1] = conj(A[1][3]) = conj(3-1i) = 3+1i`
    /// - `A'[2][2] = A[2][2] = 5`
    /// - `A'[2][3] = A[2][1] = conj(A[1][2]) = conj(1+2i) = 1-2i`
    /// - `A'[3][3] = A[1][1] = 2`
    #[test]
    fn upper_stored_swap() {
        let mut a = FortranArray::new(
            &[
                Complex::new(2.0_f64, 0.0),
                Complex::new(0.0, 0.0),
                Complex::new(0.0, 0.0),
                Complex::new(1.0, 2.0),
                Complex::new(5.0, 0.0),
                Complex::new(0.0, 0.0),
                Complex::new(3.0, -1.0),
                Complex::new(0.0, 4.0),
                Complex::new(7.0, 0.0),
            ],
            &[3, 3],
        );
        zheswapr(Uplo::Upper, 3, &mut a, 3, 1, 3);
        assert_eq!(a[(1, 1)], Complex::new(7.0, 0.0));
        assert_eq!(a[(1, 2)], Complex::new(0.0, -4.0));
        assert_eq!(a[(1, 3)], Complex::new(3.0, 1.0));
        assert_eq!(a[(2, 2)], Complex::new(5.0, 0.0));
        assert_eq!(a[(2, 3)], Complex::new(1.0, -2.0));
        assert_eq!(a[(3, 3)], Complex::new(2.0, 0.0));
    }

    /// `cheswapr` is `zheswapr`'s single-precision counterpart, checked on
    /// the diagonal-swap part of the same problem.
    #[test]
    fn single_precision_form() {
        use lapack_rs::heswapr::cheswapr;
        let mut a = FortranArray::new(
            &[
                Complex::new(2.0_f32, 0.0),
                Complex::new(0.0, 0.0),
                Complex::new(0.0, 0.0),
                Complex::new(1.0, 2.0),
                Complex::new(5.0, 0.0),
                Complex::new(0.0, 0.0),
                Complex::new(3.0, -1.0),
                Complex::new(0.0, 4.0),
                Complex::new(7.0, 0.0),
            ],
            &[3, 3],
        );
        cheswapr(Uplo::Upper, 3, &mut a, 3, 1, 3);
        assert_eq!(a[(1, 1)], Complex::new(7.0_f32, 0.0));
        assert_eq!(a[(3, 3)], Complex::new(2.0_f32, 0.0));
    }
}
