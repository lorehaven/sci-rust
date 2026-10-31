//! Inverse of a symmetric (Hermitian) indefinite matrix from its
//! Bunch-Kaufman factors (`sytri`, `hetri`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `sytri` computes the inverse of `A` from the factorization of
//! [`crate::sytrf`]; the inverse overwrites the referenced triangle.
//!
//! # Arguments
//! - `uplo`, `n`, `a`, `lda`, `ipiv`: The factors, overwritten by the inverse.
//! - `work`: `n` entries of scratch.
//!
//! # Errors
//! Validates `n` (2) and `lda` (4).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)` if `D(i,i)` is exactly zero.

#![allow(
    clippy::needless_late_init,
    clippy::range_plus_one,
    clippy::branches_sharing_code,
    clippy::cast_lossless,
    clippy::if_same_then_else,
    clippy::useless_let_if_seq,
    clippy::cast_precision_loss,
    clippy::assign_op_pattern,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::manual_memcpy,
    clippy::needless_range_loop,
    clippy::ptr_arg,
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_cast,
    clippy::similar_names,
    clippy::many_single_char_names
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::dot::dot;
use crate::error::Result;
use crate::helpers::blocks::{symv_blk, vector};
use crate::options::Uplo;
use crate::pttrf::PtElem;
use crate::sytf2::check;

macro_rules! sytri_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $herm:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, n: i32, a: &mut FortranArray<$t>, lda: i32, ipiv: &FortranArray<i32>,
            work: &mut FortranArray<$t>,
        ) -> Result<i32> {
            check(n, lda)?;
            Ok(sytri::<$t>(false, $herm, uplo, n as usize, a.get_data_mut(), lda as usize, ipiv.get_data(), work.get_data_mut()))
        }
    };
}

sytri_wrapper!(
    /// Real Single Precision implementation of sytri
    ssytri,
    f32,
    false
);
sytri_wrapper!(
    /// Real Double Precision implementation of sytri
    dsytri,
    f64,
    false
);
sytri_wrapper!(
    /// Complex Single Precision implementation of sytri (symmetric)
    csytri,
    Complex<f32>,
    false
);
sytri_wrapper!(
    /// Complex Double Precision implementation of sytri (symmetric)
    zsytri,
    Complex<f64>,
    false
);
sytri_wrapper!(
    /// Complex Single Precision implementation of hetri (Hermitian)
    chetri,
    Complex<f32>,
    true
);
sytri_wrapper!(
    /// Complex Double Precision implementation of hetri (Hermitian)
    zhetri,
    Complex<f64>,
    true
);

/// The inversion kernel; returns `INFO`.
#[allow(clippy::many_single_char_names)]
pub(crate) fn sytri<T: PtElem>(
    rook: bool,
    herm: bool,
    uplo: Uplo,
    n: usize,
    a: &mut [T],
    lda: usize,
    ipiv: &[i32],
    work: &mut [T],
) -> i32 {
    if n == 0 {
        return 0;
    }
    let (zero, one) = (T::zero(), T::one());
    let rone = <T::Real as num_core::One>::one();
    let real_type = std::mem::size_of::<T>() == std::mem::size_of::<T::Real>();
    let ix = |i: usize, j: usize| (i - 1) + (j - 1) * lda;
    let re = |z: T| z.real_part();
    let cr = T::from_real;
    let upper = uplo == Uplo::Upper;
    let neg = |z: T| z.scale_real(-rone);
    let mone = neg(one);
    if upper {
        for info in (1..=n).rev() {
            if ipiv[info - 1] > 0 && a[ix(info, info)] == zero {
                return info as i32;
            }
        }
    } else {
        for info in 1..=n {
            if ipiv[info - 1] > 0 && a[ix(info, info)] == zero {
                return info as i32;
            }
        }
    }
    // WORK := A(src..src+cnt, col); A(dst) := -A_blk * WORK; returns nothing
    let dotv = |a: &[T], xo: usize, yo: usize, cnt: usize, conj: bool| -> T {
        let x = vector(&(0..cnt).map(|t| a[xo + t]).collect::<Vec<_>>());
        let y = vector(&(0..cnt).map(|t| a[yo + t]).collect::<Vec<_>>());
        dot(cnt as i32, &x, 1, &y, 1, conj)
    };
    let symv_into = |a: &mut [T], work: &mut [T], blk: usize, cnt: usize, src: usize| {
        for t in 0..cnt {
            work[t] = a[src + t];
        }
        let mut y = vec![zero; cnt];
        let _ = symv_blk(
            herm,
            upper_flag(upper),
            cnt,
            mone,
            a,
            blk,
            lda,
            &work[..cnt],
            zero,
            &mut y,
        );
        for t in 0..cnt {
            a[src + t] = y[t];
        }
    };
    let sub_diag = |d: T, dt: T| if herm { d - cr(re(dt)) } else { d - dt };
    if upper {
        let mut k = 1;
        while k <= n {
            let kstep;
            if ipiv[k - 1] > 0 {
                a[ix(k, k)] = if herm {
                    cr(rone / re(a[ix(k, k)]))
                } else {
                    one.fortran_div(a[ix(k, k)])
                };
                if k > 1 {
                    symv_into(a, work, ix(1, 1), k - 1, ix(1, k));
                    let dd = dot(
                        (k - 1) as i32,
                        &vector(&work[..k - 1]),
                        1,
                        &vector(&(0..k - 1).map(|t| a[ix(1, k) + t]).collect::<Vec<_>>()),
                        1,
                        herm,
                    );
                    a[ix(k, k)] = sub_diag(a[ix(k, k)], dd);
                }
                kstep = 1;
            } else {
                two_by_two(herm, real_type, a, ix(k, k), ix(k + 1, k + 1), ix(k, k + 1));
                if k > 1 {
                    symv_into(a, work, ix(1, 1), k - 1, ix(1, k));
                    let dd = dot(
                        (k - 1) as i32,
                        &vector(&work[..k - 1]),
                        1,
                        &vector(&(0..k - 1).map(|t| a[ix(1, k) + t]).collect::<Vec<_>>()),
                        1,
                        herm,
                    );
                    a[ix(k, k)] = sub_diag(a[ix(k, k)], dd);
                    let d2 = dotv(a, ix(1, k), ix(1, k + 1), k - 1, herm);
                    a[ix(k, k + 1)] = a[ix(k, k + 1)] - d2;
                    symv_into(a, work, ix(1, 1), k - 1, ix(1, k + 1));
                    let dd = dot(
                        (k - 1) as i32,
                        &vector(&work[..k - 1]),
                        1,
                        &vector(&(0..k - 1).map(|t| a[ix(1, k + 1) + t]).collect::<Vec<_>>()),
                        1,
                        herm,
                    );
                    a[ix(k + 1, k + 1)] = sub_diag(a[ix(k + 1, k + 1)], dd);
                }
                kstep = 2;
            }
            if rook {
                let upper_swap = |a: &mut [T], k: usize, kp: usize| {
                    for t in 0..kp - 1 {
                        a.swap(ix(1, k) + t, ix(1, kp) + t);
                    }
                    if herm {
                        for j in kp + 1..k {
                            let temp = a[ix(j, k)].conjugate();
                            a[ix(j, k)] = a[ix(kp, j)].conjugate();
                            a[ix(kp, j)] = temp;
                        }
                        a[ix(kp, k)] = a[ix(kp, k)].conjugate();
                    } else {
                        for t in 0..k - kp - 1 {
                            a.swap(ix(kp + 1, k) + t, ix(kp, kp + 1) + t * lda);
                        }
                    }
                    a.swap(ix(k, k), ix(kp, kp));
                };
                if kstep == 1 {
                    let kp = ipiv[k - 1] as usize;
                    if kp != k {
                        upper_swap(a, k, kp);
                    }
                } else {
                    let kp = (-ipiv[k - 1]) as usize;
                    if kp != k {
                        upper_swap(a, k, kp);
                        a.swap(ix(k, k + 1), ix(kp, k + 1));
                    }
                    let kp = (-ipiv[k]) as usize;
                    if kp != k + 1 {
                        upper_swap(a, k + 1, kp);
                    }
                }
            } else {
                let kp = ipiv[k - 1].unsigned_abs() as usize;
                if kp != k {
                    for t in 0..kp - 1 {
                        a.swap(ix(1, k) + t, ix(1, kp) + t);
                    }
                    if herm {
                        for j in kp + 1..k {
                            let temp = a[ix(j, k)].conjugate();
                            a[ix(j, k)] = a[ix(kp, j)].conjugate();
                            a[ix(kp, j)] = temp;
                        }
                        a[ix(kp, k)] = a[ix(kp, k)].conjugate();
                    } else {
                        for t in 0..k - kp - 1 {
                            a.swap(ix(kp + 1, k) + t, ix(kp, kp + 1) + t * lda);
                        }
                    }
                    a.swap(ix(k, k), ix(kp, kp));
                    if kstep == 2 {
                        a.swap(ix(k, k + 1), ix(kp, k + 1));
                    }
                }
            }
            k += kstep;
        }
    } else {
        let mut k = n;
        while k >= 1 {
            let kstep;
            if ipiv[k - 1] > 0 {
                a[ix(k, k)] = if herm {
                    cr(rone / re(a[ix(k, k)]))
                } else {
                    one.fortran_div(a[ix(k, k)])
                };
                if k < n {
                    symv_into(a, work, ix(k + 1, k + 1), n - k, ix(k + 1, k));
                    let dd = dot(
                        (n - k) as i32,
                        &vector(&work[..n - k]),
                        1,
                        &vector(&(0..n - k).map(|t| a[ix(k + 1, k) + t]).collect::<Vec<_>>()),
                        1,
                        herm,
                    );
                    a[ix(k, k)] = sub_diag(a[ix(k, k)], dd);
                }
                kstep = 1;
            } else {
                two_by_two(herm, real_type, a, ix(k - 1, k - 1), ix(k, k), ix(k, k - 1));
                if k < n {
                    symv_into(a, work, ix(k + 1, k + 1), n - k, ix(k + 1, k));
                    let dd = dot(
                        (n - k) as i32,
                        &vector(&work[..n - k]),
                        1,
                        &vector(&(0..n - k).map(|t| a[ix(k + 1, k) + t]).collect::<Vec<_>>()),
                        1,
                        herm,
                    );
                    a[ix(k, k)] = sub_diag(a[ix(k, k)], dd);
                    let d2 = dotv(a, ix(k + 1, k), ix(k + 1, k - 1), n - k, herm);
                    a[ix(k, k - 1)] = a[ix(k, k - 1)] - d2;
                    symv_into(a, work, ix(k + 1, k + 1), n - k, ix(k + 1, k - 1));
                    let dd = dot(
                        (n - k) as i32,
                        &vector(&work[..n - k]),
                        1,
                        &vector(
                            &(0..n - k)
                                .map(|t| a[ix(k + 1, k - 1) + t])
                                .collect::<Vec<_>>(),
                        ),
                        1,
                        herm,
                    );
                    a[ix(k - 1, k - 1)] = sub_diag(a[ix(k - 1, k - 1)], dd);
                }
                kstep = 2;
            }
            if rook {
                let lower_swap = |a: &mut [T], k: usize, kp: usize| {
                    if kp < n {
                        for t in 0..n - kp {
                            a.swap(ix(kp + 1, k) + t, ix(kp + 1, kp) + t);
                        }
                    }
                    if herm {
                        for j in k + 1..kp {
                            let temp = a[ix(j, k)].conjugate();
                            a[ix(j, k)] = a[ix(kp, j)].conjugate();
                            a[ix(kp, j)] = temp;
                        }
                        a[ix(kp, k)] = a[ix(kp, k)].conjugate();
                    } else {
                        for t in 0..kp - k - 1 {
                            a.swap(ix(k + 1, k) + t, ix(kp, k + 1) + t * lda);
                        }
                    }
                    a.swap(ix(k, k), ix(kp, kp));
                };
                if kstep == 1 {
                    let kp = ipiv[k - 1] as usize;
                    if kp != k {
                        lower_swap(a, k, kp);
                    }
                } else {
                    let kp = (-ipiv[k - 1]) as usize;
                    if kp != k {
                        lower_swap(a, k, kp);
                        a.swap(ix(k, k - 1), ix(kp, k - 1));
                    }
                    let kp = (-ipiv[k - 2]) as usize;
                    if kp != k - 1 {
                        lower_swap(a, k - 1, kp);
                    }
                }
            } else {
                let kp = ipiv[k - 1].unsigned_abs() as usize;
                if kp != k {
                    if kp < n {
                        for t in 0..n - kp {
                            a.swap(ix(kp + 1, k) + t, ix(kp + 1, kp) + t);
                        }
                    }
                    if herm {
                        for j in k + 1..kp {
                            let temp = a[ix(j, k)].conjugate();
                            a[ix(j, k)] = a[ix(kp, j)].conjugate();
                            a[ix(kp, j)] = temp;
                        }
                        a[ix(kp, k)] = a[ix(kp, k)].conjugate();
                    } else {
                        for t in 0..kp - k - 1 {
                            a.swap(ix(k + 1, k) + t, ix(kp, k + 1) + t * lda);
                        }
                    }
                    a.swap(ix(k, k), ix(kp, kp));
                    if kstep == 2 {
                        a.swap(ix(k, k - 1), ix(kp, k - 1));
                    }
                }
            }
            if k <= kstep {
                break;
            }
            k -= kstep;
        }
    }
    0
}

const fn upper_flag(upper: bool) -> Uplo {
    if upper { Uplo::Upper } else { Uplo::Lower }
}

/// The 2-by-2 pivot block inversion: `d11`/`d22` are the offsets of the two
/// diagonal entries (first and second of the block as in the reference
/// `A(K,K), A(K+1,K+1)`) and `off` the off-diagonal one.
fn two_by_two<T: PtElem>(
    herm: bool,
    real_type: bool,
    a: &mut [T],
    p11: usize,
    p22: usize,
    poff: usize,
) {
    let rone = <T::Real as num_core::One>::one();
    let one = T::one();
    if herm || real_type {
        let t = a[poff].modulus();
        let (ak, akp1) = if herm {
            (a[p11].real_part() / t, a[p22].real_part() / t)
        } else {
            (a[p11].real_part() / t, a[p22].real_part() / t)
        };
        let akkp1 = a[poff].div_real(t);
        let d = t * (ak * akp1 - rone);
        a[p11] = T::from_real(akp1 / d);
        a[p22] = T::from_real(ak / d);
        a[poff] = akkp1.div_real(d).scale_real(-rone);
    } else {
        let t = a[poff];
        let ak = a[p11].fortran_div(t);
        let akp1 = a[p22].fortran_div(t);
        let akkp1 = a[poff].fortran_div(t);
        let d = t * (ak * akp1 - one);
        a[p11] = akp1.fortran_div(d);
        a[p22] = ak.fortran_div(d);
        a[poff] = akkp1.fortran_div(d).scale_real(-rone);
    }
}
