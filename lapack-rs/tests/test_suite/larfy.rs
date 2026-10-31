//! Unit tests for `larfy`, with expected values hand-computed by applying
//! `H = I - tau*v*vᴴ` to `C` from both sides directly (not by re-deriving
//! the reference's `symv`/`dot`/`axpy`/`syr2` decomposition).

#[cfg(test)]
mod tests {
    // tau=0 is a genuine no-op, so the untouched values compare exactly.
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::larfy::{dlarfy, zlarfy};
    use lapack_rs::options::Uplo;
    use num_core::complex::Complex;

    /// `v = [1, 1]`, `tau = 1`: `H = I - v*vᵀ = [[0,-1],[-1,0]]` (a genuine
    /// involution, `H*H = I`, since `‖v‖² = 2` and `tau = 1`).
    /// `C = [[3,1],[1,5]]`. `H*C*H`:
    /// `H*C = [[-1,-5],[-3,-1]]`, `(H*C)*H = [[5,1],[1,3]]`.
    #[test]
    fn hand_computed_two_by_two() {
        let v = FortranArray::new(&[1.0, 1.0_f64], &[2]);
        let mut c = FortranArray::new(&[3.0, 1.0, 1.0, 5.0_f64], &[2, 2]);
        let mut work = FortranArray::new(&[0.0_f64; 2], &[2]);
        dlarfy(Uplo::Upper, 2, &v, 1, 1.0, &mut c, 2, &mut work);
        assert!((c[(1_i32, 1_i32)] - 5.0).abs() < 1e-12);
        assert!((c[(1_i32, 2_i32)] - 1.0).abs() < 1e-12);
        assert!((c[(2_i32, 2_i32)] - 3.0).abs() < 1e-12);
    }

    /// `tau = 0`: `H` is the identity, `C` is unchanged.
    #[test]
    fn zero_tau_is_a_no_op() {
        let v = FortranArray::new(&[1.0, 1.0_f64], &[2]);
        let mut c = FortranArray::new(&[3.0, 1.0, 1.0, 5.0_f64], &[2, 2]);
        let mut work = FortranArray::new(&[0.0_f64; 2], &[2]);
        dlarfy(Uplo::Upper, 2, &v, 1, 0.0, &mut c, 2, &mut work);
        assert_eq!(c[(1_i32, 1_i32)], 3.0);
        assert_eq!(c[(1_i32, 2_i32)], 1.0);
        assert_eq!(c[(2_i32, 2_i32)], 5.0);
    }

    /// `v = [1, 1]` (real-valued, embedded as complex), `tau = 1`: the
    /// same `H` as the real case, applied to the Hermitian
    /// `C = [[3, 1+i], [1-i, 5]]`. Hand-traced:
    /// `w := C*v = [4+i, 6-i]`,
    /// `alpha := -0.5*tau*conj(w)·v = -5` (real, as it must be for
    /// Hermitian `C`), `w := w + alpha*v = [-1+i, 1-i]`,
    /// `C := C - v*wᴴ - w*vᴴ = [[5, 1-i], [1+i, 3]]`.
    #[test]
    fn hand_computed_hermitian_two_by_two() {
        let v = FortranArray::new(&[Complex::new(1.0_f64, 0.0); 2], &[2]);
        let mut c = FortranArray::new(
            &[
                Complex::new(3.0_f64, 0.0),
                Complex::new(1.0, -1.0),
                Complex::new(1.0, 1.0),
                Complex::new(5.0, 0.0),
            ],
            &[2, 2],
        );
        let mut work = FortranArray::new(&[Complex::new(0.0_f64, 0.0); 2], &[2]);
        zlarfy(
            Uplo::Upper,
            2,
            &v,
            1,
            Complex::new(1.0, 0.0),
            &mut c,
            2,
            &mut work,
        );
        assert!((c[(1_i32, 1_i32)] - Complex::new(5.0, 0.0)).norm() < 1e-12);
        assert!((c[(1_i32, 2_i32)] - Complex::new(1.0, -1.0)).norm() < 1e-12);
        assert!((c[(2_i32, 2_i32)] - Complex::new(3.0, 0.0)).norm() < 1e-12);
    }
}
