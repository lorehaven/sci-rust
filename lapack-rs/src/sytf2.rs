//! Unblocked Bunch-Kaufman factorization of a symmetric (Hermitian) matrix
//! (`sytf2` for real and complex symmetric, `hetf2` for Hermitian).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `sytf2` computes `A = U·D·Uᵀ` or `A = L·D·Lᵀ` (`Uᴴ`, `Lᴴ` for `hetf2`)
//! with the diagonal pivoting method; `D` has 1-by-1 and 2-by-2 blocks.
//!
//! # Arguments
//! - `uplo`, `n`, `a`, `lda`: The matrix; overwritten by the factors.
//! - `ipiv`: `[out]` the pivot details (negative entries mark 2-by-2 blocks).
//!
//! # Errors
//! Validates `n` (2) and `lda` (4).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(k)` if `D(k,k)` is exactly zero.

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
use num_core::Float;
use num_core::complex::Complex;

use crate::blas::syr::syr;
use crate::error::{LapackError, Result};
use crate::helpers::blocks::{block, put_block, vget};
use crate::helpers::jsv::Jsv;
use crate::lapy2::lapy2;
use crate::options::Uplo;
use crate::pttrf::PtElem;

pub(crate) const fn check(n: i32, lda: i32) -> Result<()> {
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    } else if lda < if n > 1 { n } else { 1 } {
        return Err(LapackError::invalid_argument(
            4,
            "LDA must be at least max(1, N)",
        ));
    }
    Ok(())
}

macro_rules! sytf2_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $herm:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, n: i32, a: &mut FortranArray<$t>, lda: i32, ipiv: &mut FortranArray<i32>,
        ) -> Result<i32> {
            check(n, lda)?;
            Ok(sytf2::<$t>($herm, uplo, n as usize, a.get_data_mut(), lda as usize, ipiv.get_data_mut()))
        }
    };
}

sytf2_wrapper!(
    /// Real Single Precision implementation of sytf2
    ssytf2,
    f32,
    false
);
sytf2_wrapper!(
    /// Real Double Precision implementation of sytf2
    dsytf2,
    f64,
    false
);
sytf2_wrapper!(
    /// Complex Single Precision implementation of sytf2 (symmetric)
    csytf2,
    Complex<f32>,
    false
);
sytf2_wrapper!(
    /// Complex Double Precision implementation of sytf2 (symmetric)
    zsytf2,
    Complex<f64>,
    false
);
sytf2_wrapper!(
    /// Complex Single Precision implementation of hetf2 (Hermitian)
    chetf2,
    Complex<f32>,
    true
);
sytf2_wrapper!(
    /// Complex Double Precision implementation of hetf2 (Hermitian)
    zhetf2,
    Complex<f64>,
    true
);

/// The factorization kernel; returns `INFO`.
#[allow(clippy::many_single_char_names)]
pub(crate) fn sytf2<T>(
    herm: bool,
    uplo: Uplo,
    n: usize,
    a: &mut [T],
    lda: usize,
    ipiv: &mut [i32],
) -> i32
where
    T: PtElem + Jsv,
    T::Real: Float,
{
    type R<T> = <T as Scalar>::Real;
    let zero = <R<T> as num_core::Zero>::zero();
    let one = <R<T> as num_core::One>::one();
    let cone = T::one();
    let eight = <R<T> as num_core::NumCast>::from(8.0).unwrap();
    let sevten = <R<T> as num_core::NumCast>::from(17.0).unwrap();
    let alpha = (one + sevten.sqrt()) / eight;
    let ix = |i: usize, j: usize| (i - 1) + (j - 1) * lda;
    let re = |z: T| z.real_part();
    let cr = T::from_real;
    let mut info = 0i32;
    let upper = uplo == Uplo::Upper;
    // 1-based IAMAX over a strided window of a
    let iamax = |a: &[T], off: usize, inc: usize, cnt: usize| -> usize {
        let v: Vec<T> = (0..cnt).map(|t| a[off + t * inc]).collect();
        T::iamax(&v)
    };
    let neg = |z: T| z.scale_real(-one);
    let mut k: usize = if upper { n } else { 1 };
    loop {
        if upper && k < 1 {
            break;
        }
        if !upper && k > n {
            break;
        }
        let mut kstep = 1;
        let absakk = if herm {
            re(a[ix(k, k)]).abs1()
        } else {
            a[ix(k, k)].abs1()
        };
        let mut imax = 0usize;
        let colmax;
        if upper {
            if k > 1 {
                imax = iamax(a, ix(1, k), 1, k - 1);
                colmax = a[ix(imax, k)].abs1();
            } else {
                colmax = zero;
            }
        } else if k < n {
            imax = k + iamax(a, ix(k + 1, k), 1, n - k);
            colmax = a[ix(imax, k)].abs1();
        } else {
            colmax = zero;
        }
        let kp;
        if absakk.max(colmax) == zero || absakk.is_nan() {
            if info == 0 {
                info = k as i32;
            }
            kp = k;
            if herm {
                a[ix(k, k)] = cr(re(a[ix(k, k)]));
            }
        } else {
            if absakk >= alpha * colmax {
                kp = k;
            } else {
                let mut jmax;
                let mut rowmax;
                if upper {
                    jmax = imax + iamax(a, ix(imax, imax + 1), lda, k - imax);
                    rowmax = a[ix(imax, jmax)].abs1();
                    if imax > 1 {
                        jmax = iamax(a, ix(1, imax), 1, imax - 1);
                        rowmax = rowmax.max(a[ix(jmax, imax)].abs1());
                    }
                } else {
                    jmax = k - 1 + iamax(a, ix(imax, k), lda, imax - k);
                    rowmax = a[ix(imax, jmax)].abs1();
                    if imax < n {
                        jmax = imax + iamax(a, ix(imax + 1, imax), 1, n - imax);
                        rowmax = rowmax.max(a[ix(jmax, imax)].abs1());
                    }
                }
                let dimax = if herm {
                    re(a[ix(imax, imax)]).abs1()
                } else {
                    a[ix(imax, imax)].abs1()
                };
                if absakk >= alpha * colmax * (colmax / rowmax) {
                    kp = k;
                } else if dimax >= alpha * rowmax {
                    kp = imax;
                } else {
                    kp = imax;
                    kstep = 2;
                }
            }
            let kk = if upper { k + 1 - kstep } else { k + kstep - 1 };
            if kp != kk {
                if upper {
                    for t in 0..kp - 1 {
                        a.swap(ix(1, kk) + t, ix(1, kp) + t);
                    }
                    if herm {
                        for j in kp + 1..kk {
                            let t = a[ix(j, kk)].conjugate();
                            a[ix(j, kk)] = a[ix(kp, j)].conjugate();
                            a[ix(kp, j)] = t;
                        }
                        a[ix(kp, kk)] = a[ix(kp, kk)].conjugate();
                        let r1 = re(a[ix(kk, kk)]);
                        a[ix(kk, kk)] = cr(re(a[ix(kp, kp)]));
                        a[ix(kp, kp)] = cr(r1);
                        if kstep == 2 {
                            a[ix(k, k)] = cr(re(a[ix(k, k)]));
                            a.swap(ix(k - 1, k), ix(kp, k));
                        }
                    } else {
                        for t in 0..kk - kp - 1 {
                            a.swap(ix(kp + 1, kk) + t, ix(kp, kp + 1) + t * lda);
                        }
                        a.swap(ix(kk, kk), ix(kp, kp));
                        if kstep == 2 {
                            a.swap(ix(k - 1, k), ix(kp, k));
                        }
                    }
                } else {
                    if kp < n {
                        for t in 0..n - kp {
                            a.swap(ix(kp + 1, kk) + t, ix(kp + 1, kp) + t);
                        }
                    }
                    if herm {
                        for j in kk + 1..kp {
                            let t = a[ix(j, kk)].conjugate();
                            a[ix(j, kk)] = a[ix(kp, j)].conjugate();
                            a[ix(kp, j)] = t;
                        }
                        a[ix(kp, kk)] = a[ix(kp, kk)].conjugate();
                        let r1 = re(a[ix(kk, kk)]);
                        a[ix(kk, kk)] = cr(re(a[ix(kp, kp)]));
                        a[ix(kp, kp)] = cr(r1);
                        if kstep == 2 {
                            a[ix(k, k)] = cr(re(a[ix(k, k)]));
                            a.swap(ix(k + 1, k), ix(kp, k));
                        }
                    } else {
                        for t in 0..kp - kk - 1 {
                            a.swap(ix(kk + 1, kk) + t, ix(kp, kk + 1) + t * lda);
                        }
                        a.swap(ix(kk, kk), ix(kp, kp));
                        if kstep == 2 {
                            a.swap(ix(k + 1, k), ix(kp, k));
                        }
                    }
                }
            } else if herm {
                a[ix(k, k)] = cr(re(a[ix(k, k)]));
                if kstep == 2 {
                    let o = if upper { k - 1 } else { k + 1 };
                    a[ix(o, o)] = cr(re(a[ix(o, o)]));
                }
            }
            if kstep == 1 {
                let cnt = if upper { k - 1 } else { n - k };
                if cnt > 0 {
                    let (xo, ao) = if upper {
                        (ix(1, k), ix(1, 1))
                    } else {
                        (ix(k + 1, k), ix(k + 1, k + 1))
                    };
                    // R1 = 1/A(k,k) (a real reciprocal for Hermitian)
                    let r1 = if herm {
                        cr(one / re(a[ix(k, k)]))
                    } else {
                        cone.fortran_div(a[ix(k, k)])
                    };
                    let x = vget(a, xo, 1, cnt);
                    let mut w = block(a, ao, lda, cnt, cnt);
                    let _ = syr(
                        herm,
                        uplo,
                        cnt as i32,
                        neg(r1),
                        &x,
                        1,
                        &mut w,
                        cnt.max(1) as i32,
                    );
                    put_block(a, ao, lda, cnt, cnt, &w);
                    for t in 0..cnt {
                        a[xo + t] = if herm {
                            a[xo + t].scale_real(re(r1))
                        } else {
                            r1 * a[xo + t]
                        };
                    }
                }
            } else if upper && k > 2 {
                if herm {
                    let d = lapy2(re(a[ix(k - 1, k)]), a[ix(k - 1, k)].imag_part());
                    let d22 = re(a[ix(k - 1, k - 1)]) / d;
                    let d11 = re(a[ix(k, k)]) / d;
                    let tt = one / (d11 * d22 - one);
                    let d12 = a[ix(k - 1, k)].div_real(d);
                    for j in (1..=k - 2).rev() {
                        let wkm1 = cr(tt)
                            * (cr(d11) * a[ix(j, k - 1)] - d12.conjugate() * a[ix(j, k)])
                                .fortran_div(cr(d));
                        let wk = cr(tt)
                            * (cr(d22) * a[ix(j, k)] - d12 * a[ix(j, k - 1)]).fortran_div(cr(d));
                        for i in (1..=j).rev() {
                            a[ix(i, j)] = a[ix(i, j)]
                                - a[ix(i, k)] * wk.conjugate()
                                - a[ix(i, k - 1)] * wkm1.conjugate();
                        }
                        a[ix(j, k)] = wk;
                        a[ix(j, k - 1)] = wkm1;
                        a[ix(j, j)] = cr(re(a[ix(j, j)]));
                    }
                } else {
                    let d12 = a[ix(k - 1, k)];
                    let d22 = a[ix(k - 1, k - 1)].fortran_div(d12);
                    let d11 = a[ix(k, k)].fortran_div(d12);
                    let t = cone.fortran_div(d11 * d22 - cone);
                    for j in (1..=k - 2).rev() {
                        let wkm1 = t * (d11 * a[ix(j, k - 1)] - a[ix(j, k)]).fortran_div(d12);
                        let wk = t * (d22 * a[ix(j, k)] - a[ix(j, k - 1)]).fortran_div(d12);
                        for i in (1..=j).rev() {
                            a[ix(i, j)] = a[ix(i, j)] - a[ix(i, k)] * wk - a[ix(i, k - 1)] * wkm1;
                        }
                        a[ix(j, k)] = wk;
                        a[ix(j, k - 1)] = wkm1;
                    }
                }
            } else if !upper && k + 1 < n {
                if herm {
                    let d = lapy2(re(a[ix(k + 1, k)]), a[ix(k + 1, k)].imag_part());
                    let d11 = re(a[ix(k + 1, k + 1)]) / d;
                    let d22 = re(a[ix(k, k)]) / d;
                    let tt = one / (d11 * d22 - one);
                    let d21 = a[ix(k + 1, k)].div_real(d);
                    for j in k + 2..=n {
                        let wk = cr(tt)
                            * (cr(d11) * a[ix(j, k)] - d21 * a[ix(j, k + 1)]).fortran_div(cr(d));
                        let wkp1 = cr(tt)
                            * (cr(d22) * a[ix(j, k + 1)] - d21.conjugate() * a[ix(j, k)])
                                .fortran_div(cr(d));
                        for i in j..=n {
                            a[ix(i, j)] = a[ix(i, j)]
                                - a[ix(i, k)] * wk.conjugate()
                                - a[ix(i, k + 1)] * wkp1.conjugate();
                        }
                        a[ix(j, k)] = wk;
                        a[ix(j, k + 1)] = wkp1;
                        a[ix(j, j)] = cr(re(a[ix(j, j)]));
                    }
                } else {
                    let d21 = a[ix(k + 1, k)];
                    let d11 = a[ix(k + 1, k + 1)].fortran_div(d21);
                    let d22 = a[ix(k, k)].fortran_div(d21);
                    let t = cone.fortran_div(d11 * d22 - cone);
                    for j in k + 2..=n {
                        let wk = t * (d11 * a[ix(j, k)] - a[ix(j, k + 1)]).fortran_div(d21);
                        let wkp1 = t * (d22 * a[ix(j, k + 1)] - a[ix(j, k)]).fortran_div(d21);
                        for i in j..=n {
                            a[ix(i, j)] = a[ix(i, j)] - a[ix(i, k)] * wk - a[ix(i, k + 1)] * wkp1;
                        }
                        a[ix(j, k)] = wk;
                        a[ix(j, k + 1)] = wkp1;
                    }
                }
            }
        }
        let kpi = kp as i32;
        if upper {
            if kstep == 1 {
                ipiv[k - 1] = kpi;
            } else {
                ipiv[k - 1] = -kpi;
                ipiv[k - 2] = -kpi;
            }
            if k <= kstep {
                break;
            }
            k -= kstep;
        } else {
            if kstep == 1 {
                ipiv[k - 1] = kpi;
            } else {
                ipiv[k - 1] = -kpi;
                ipiv[k] = -kpi;
            }
            k += kstep;
        }
    }
    info
}
