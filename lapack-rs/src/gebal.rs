//! Balances a general matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gebal` balances a general matrix `A`. This involves, first, permuting `A`
//! by a similarity transformation to isolate eigenvalues and perhaps
//! reduce the problem to a smaller submatrix; and second, applying a
//! diagonal similarity transformation to rows and columns `ilo` to `ihi` to
//! make the rows and columns as close in norm as possible. Both steps are
//! optional.
//!
//! # Arguments
//! - `job`: [`BalanceJob::None`] (nothing), [`BalanceJob::Permute`],
//!   [`BalanceJob::Scale`] or [`BalanceJob::Both`].
//! - `n`: The order of `A`.
//! - `a`: `[in,out]` - the `n` by `n` matrix, overwritten by the balanced
//!   matrix.
//! - `lda`: Leading dimension of `A`, `>= max(1, n)`.
//! - `scale`: Details of the permutations and scaling factors, dimension `n`:
//!   for `j < ilo` or `j > ihi` the index the row and column `j` were
//!   interchanged with; for `ilo <= j <= ihi` the scaling factor.
//!
//! # Errors
//! Validates `n` (2) and `lda` (4); a `NaN` in `A` that is met while scaling
//! is reported as argument 3, as in the reference.
//!
//! # Returns
//! `(ilo, ihi)`: `A(i, j) = 0` for `i > j` and `j = 1..ilo-1` or
//! `i = ihi+1..n`.
//!
//! # Note
//! One generic kernel serves the four precisions; the complex reference
//! differs only in testing complex elements against zero and using the real
//! scaling `zdscal`.

#![allow(
    clippy::assign_op_pattern,
    clippy::unnecessary_to_owned,
    clippy::type_complexity,
    clippy::int_plus_one,
    clippy::useless_let_if_seq,
    clippy::branches_sharing_code,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::too_long_first_doc_paragraph,
    clippy::needless_range_loop,
    clippy::disallowed_names,
    clippy::needless_late_init,
    clippy::items_after_statements,
    clippy::range_minus_one,
    clippy::ignored_unit_patterns,
    clippy::if_not_else,
    clippy::if_same_then_else,
    clippy::unnecessary_wraps,
    clippy::mut_range_bound,
    clippy::suboptimal_flops,
    clippy::float_cmp
)]

use fortran_array::prelude::*;

use crate::blas::iamax::{icamax, idamax, isamax, izamax};
use crate::blas::nrm2::{dnrm2, dznrm2, scnrm2, snrm2};
use crate::blas::scal::{csscal, dscal, sscal, zdscal};
use crate::error::{LapackError, Result};
use crate::helpers::blocks::{vget, vput};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::options::BalanceJob;

type Nrm2<T, R> = fn(i32, &FortranArray<T>, i32) -> R;
type Iamax<T> = fn(i32, &FortranArray<T>, i32) -> i32;
type Scal<T, R> = fn(i32, R, &mut FortranArray<T>, i32);

macro_rules! gebal_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $lam:ident, $nrm2:ident, $iamax:ident, $scal:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            job: BalanceJob,
            n: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            scale: &mut FortranArray<$r>,
        ) -> Result<(i32, i32)> {
            gebal(
                job,
                n,
                a,
                lda,
                scale,
                $lam(MachineParam::SafeMin),
                $lam(MachineParam::Precision),
                $nrm2,
                $iamax,
                $scal,
            )
        }
    };
}

gebal_wrapper!(
    /// Real Single Precision implementation of `gebal`
    sgebal,
    f32,
    f32,
    slamch,
    snrm2,
    isamax,
    sscal
);
gebal_wrapper!(
    /// Real Double Precision implementation of `gebal`
    dgebal,
    f64,
    f64,
    dlamch,
    dnrm2,
    idamax,
    dscal
);
gebal_wrapper!(
    /// Complex Single Precision implementation of `gebal`
    cgebal,
    num_core::complex::Complex<f32>,
    f32,
    slamch,
    scnrm2,
    icamax,
    csscal
);
gebal_wrapper!(
    /// Complex Double Precision implementation of `gebal`
    zgebal,
    num_core::complex::Complex<f64>,
    f64,
    dlamch,
    dznrm2,
    izamax,
    zdscal
);

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation
)]
fn gebal<T: Scalar<Real = R> + Number, R: RealScalar>(
    job: BalanceJob,
    n: i32,
    a: &mut FortranArray<T>,
    lda: i32,
    scale: &mut FortranArray<R>,
    safmin: R,
    prec: R,
    nrm2: Nrm2<T, R>,
    iamax: Iamax<T>,
    scal: Scal<T, R>,
) -> Result<(i32, i32)> {
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    }
    if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            4,
            "LDA must be at least max(1, N)",
        ));
    }
    if n == 0 {
        return Ok((1, 0));
    }
    let (zero, one) = (R::zero(), R::one());
    let sd = scale.get_data_mut();
    if job == BalanceJob::None {
        for s in sd.iter_mut().take(n as usize) {
            *s = one;
        }
        return Ok((1, n));
    }
    let ld = lda as usize;
    let ia = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ld;
    let ad = a.get_data_mut();
    let zt = T::zero();
    let idx_r = |i: i32| (i - 1) as usize;
    let from_i = |i: i32| R::from(f64::from(i)).expect("an i32 fits every Float");
    // Swaps `count` elements: columns i and j (stride 1) or rows (stride lda).
    let swap_cols = |ad: &mut [T], i: i32, j: i32, rows: i32| {
        for r in 1..=rows {
            ad.swap(ia(r, i), ia(r, j));
        }
    };
    let swap_rows = |ad: &mut [T], i: i32, j: i32, from_col: i32| {
        for c in from_col..=n {
            ad.swap(ia(i, c), ia(j, c));
        }
    };

    let mut k = 1;
    let mut l = n;
    if job != BalanceJob::Scale {
        // Permutation to isolate eigenvalues if possible.
        // Search for rows isolating an eigenvalue and push them down.
        let mut noconv = true;
        while noconv {
            noconv = false;
            for i in (1..=l).rev() {
                let mut canswap = true;
                for j in 1..=l {
                    if i != j && ad[ia(i, j)] != zt {
                        canswap = false;
                        break;
                    }
                }
                if canswap {
                    sd[idx_r(l)] = from_i(i);
                    if i != l {
                        swap_cols(ad, i, l, l);
                        swap_rows(ad, i, l, k);
                    }
                    noconv = true;
                    if l == 1 {
                        return Ok((1, 1));
                    }
                    l -= 1;
                }
            }
        }
        // Search for columns isolating an eigenvalue and push them left.
        noconv = true;
        while noconv {
            noconv = false;
            for j in k..=l {
                let mut canswap = true;
                for i in k..=l {
                    if i != j && ad[ia(i, j)] != zt {
                        canswap = false;
                        break;
                    }
                }
                if canswap {
                    sd[idx_r(k)] = from_i(j);
                    if j != k {
                        swap_cols(ad, j, k, l);
                        swap_rows(ad, j, k, k);
                    }
                    noconv = true;
                    k += 1;
                }
            }
        }
    }
    for i in k..=l {
        sd[idx_r(i)] = one;
    }
    if job == BalanceJob::Permute {
        return Ok((k, l));
    }

    // Balance the submatrix in rows k to l; iterative loop for norm reduction.
    let sclfac = R::from(2.0_f64).expect("2 fits every Float");
    let factor = R::from(0.95_f64).expect("0.95 fits every Float");
    let sfmin1 = safmin / prec;
    let sfmax1 = one / sfmin1;
    let sfmin2 = sfmin1 * sclfac;
    let sfmax2 = one / sfmin2;
    let mut noconv = true;
    while noconv {
        noconv = false;
        for i in k..=l {
            let cv = vget(ad, ia(k, i), 1, (l - k + 1) as usize);
            let rv = vget(ad, ia(i, k), ld, (l - k + 1) as usize);
            let mut c = nrm2(l - k + 1, &cv, 1);
            let mut r = nrm2(l - k + 1, &rv, 1);
            let colv = vget(ad, ia(1, i), 1, l as usize);
            let ica = iamax(l, &colv, 1);
            let mut ca = ad[ia(ica, i)].modulus();
            let rowv = vget(ad, ia(i, k), ld, (n - k + 1) as usize);
            let ira = iamax(n - k + 1, &rowv, 1);
            let mut ra = ad[ia(i, ira + k - 1)].modulus();
            if c == zero || r == zero {
                continue;
            }
            if (c + ca + r + ra).is_nan() {
                return Err(LapackError::invalid_argument(3, "A contains a NaN"));
            }
            let mut g = r / sclfac;
            let mut f = one;
            let s = c + r;
            while c < g && f.max(c).max(ca) < sfmax2 && r.min(g).min(ra) > sfmin2 {
                f = f * sclfac;
                c = c * sclfac;
                ca = ca * sclfac;
                r = r / sclfac;
                g = g / sclfac;
                ra = ra / sclfac;
            }
            g = c / sclfac;
            while g >= r && r.max(ra) < sfmax2 && f.min(c).min(g).min(ca) > sfmin2 {
                f = f / sclfac;
                c = c / sclfac;
                g = g / sclfac;
                ca = ca / sclfac;
                r = r * sclfac;
                ra = ra * sclfac;
            }
            // Now balance.
            if c + r >= factor * s {
                continue;
            }
            let si = sd[idx_r(i)];
            if f < one && si < one && f * si <= sfmin1 {
                continue;
            }
            if f > one && si > one && si >= sfmax1 / f {
                continue;
            }
            g = one / f;
            sd[idx_r(i)] = si * f;
            noconv = true;
            let mut row = vget(ad, ia(i, k), ld, (n - k + 1) as usize);
            scal(n - k + 1, g, &mut row, 1);
            vput(ad, ia(i, k), ld, (n - k + 1) as usize, &row);
            let mut col = vget(ad, ia(1, i), 1, l as usize);
            scal(l, f, &mut col, 1);
            vput(ad, ia(1, i), 1, l as usize, &col);
        }
    }
    Ok((k, l))
}
