//! Unit tests for `lacn2`, driving the reverse-communication loop against
//! small matrices whose 1-norm is known in closed form.

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]
    #![allow(clippy::cast_sign_loss)]
    #![allow(clippy::needless_range_loop)]

    use fortran_array::prelude::*;
    use lapack_rs::lacn2::{dlacn2, zlacn2};
    use num_core::complex::Complex;

    /// Runs `dlacn2` to convergence against `n x n` column-major `a`,
    /// applying `A*x`/`Aᵀ*x` ourselves between calls exactly as the
    /// reference doxygen's own driving loop does. Returns the final `est`.
    fn drive_real(n: i32, a: &[f64]) -> f64 {
        let nu = n as usize;
        let mut v = FortranArray::new(&vec![0.0_f64; nu], &[nu]);
        let mut x = FortranArray::new(&vec![0.0_f64; nu], &[nu]);
        let mut isgn = FortranArray::new(&vec![0_i32; nu], &[nu]);
        let mut est = 0.0_f64;
        let mut kase = 0_i32;
        let mut isave = [0_i32; 3];

        for _ in 0..100 {
            dlacn2(
                n, &mut v, &mut x, &mut isgn, &mut est, &mut kase, &mut isave,
            );
            if kase == 0 {
                return est;
            }
            let xin = x.get_data().to_vec();
            let mut next = vec![0.0_f64; nu];
            for i in 0..nu {
                let mut sum = 0.0;
                for j in 0..nu {
                    let (row, col) = if kase == 1 { (i, j) } else { (j, i) };
                    sum += a[col * nu + row] * xin[j];
                }
                next[i] = sum;
            }
            x = FortranArray::new(&next, &[nu]);
        }
        panic!("dlacn2 did not converge");
    }

    fn drive_complex(n: i32, a: &[Complex<f64>]) -> f64 {
        let nu = n as usize;
        let mut v = FortranArray::new(&vec![Complex::new(0.0, 0.0); nu], &[nu]);
        let mut x = FortranArray::new(&vec![Complex::new(0.0, 0.0); nu], &[nu]);
        let mut est = 0.0_f64;
        let mut kase = 0_i32;
        let mut isave = [0_i32; 3];

        for _ in 0..100 {
            zlacn2(n, &mut v, &mut x, &mut est, &mut kase, &mut isave);
            if kase == 0 {
                return est;
            }
            let xin = x.get_data().to_vec();
            let mut next = vec![Complex::new(0.0, 0.0); nu];
            for i in 0..nu {
                let mut sum = Complex::new(0.0, 0.0);
                for j in 0..nu {
                    let aij = if kase == 1 {
                        a[j * nu + i]
                    } else {
                        a[i * nu + j].conj()
                    };
                    sum += aij * xin[j];
                }
                next[i] = sum;
            }
            x = FortranArray::new(&next, &[nu]);
        }
        panic!("zlacn2 did not converge");
    }

    /// `n = 1`: the reference short-circuits on the very first call —
    /// `v(1) = x(1)` (which is `A*1 = a`), `est = |v(1)| = |a|`.
    #[test]
    fn n_equals_one_is_the_absolute_value() {
        assert_eq!(drive_real(1, &[-7.5]), 7.5);
    }

    /// `norm1(I) = 1` for any order — the identity's every column sums to
    /// exactly `1`.
    #[test]
    fn identity_matrix_has_unit_norm() {
        #[rustfmt::skip]
        let identity = [
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0,
        ];
        assert_eq!(drive_real(3, &identity), 1.0);
    }

    /// `norm1` of a diagonal matrix is the largest `|diagonal entry|` (each
    /// column has exactly one nonzero entry, so its column sum equals that
    /// entry's absolute value).
    #[test]
    fn diagonal_matrix_norm_is_the_largest_entry() {
        #[rustfmt::skip]
        let diag = [
            1.0, 0.0, 0.0,
            0.0, -5.0, 0.0,
            0.0, 0.0, 3.0,
        ];
        assert_eq!(drive_real(3, &diag), 5.0);
    }

    /// `norm1(A)` is the largest absolute column sum: for a full matrix with
    /// distinct, hand-chosen positive entries, this is the sum of the column
    /// with the largest total.
    #[test]
    fn full_matrix_norm_matches_the_largest_column_sum() {
        // Columns sum to 1+4+7=12, 2+5+8=15, 3+6+9=18 -> norm1 = 18.
        #[rustfmt::skip]
        let a = [
            1.0, 4.0, 7.0,
            2.0, 5.0, 8.0,
            3.0, 6.0, 9.0,
        ];
        assert_eq!(drive_real(3, &a), 18.0);
    }

    /// Complex form: `norm1` of a diagonal matrix with complex entries is
    /// still the largest `|diagonal entry|` (true modulus).
    #[test]
    fn complex_diagonal_matrix_norm_is_the_largest_modulus() {
        let z = Complex::new(0.0, 0.0);
        #[rustfmt::skip]
        let diag = [
            Complex::new(3.0, 4.0), z, z,
            z, Complex::new(1.0, 0.0), z,
            z, z, Complex::new(0.0, -2.0),
        ];
        // |3+4i| = 5, the largest of {5, 1, 2}.
        assert_eq!(drive_complex(3, &diag), 5.0);
    }
}
