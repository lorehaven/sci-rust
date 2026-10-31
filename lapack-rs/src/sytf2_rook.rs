//! Unblocked rook-pivoting Bunch-Kaufman: `sytf2_rook`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Computes `A = U·D·Uᵀ` or `A = L·D·Lᵀ` (`Uᴴ`, `Lᴴ` for `hetf2_rook`) with
//! the bounded Bunch-Kaufman ("rook") diagonal pivoting method; `D` has 1-by-1
//! and 2-by-2 blocks.
//!
//! # Arguments
//! - `uplo`, `n`, `a`, `lda`: The matrix; overwritten by the factors.
//! - `ipiv`: `[out]` pivot details: `ipiv(k) > 0` is a 1-by-1 block
//!   interchanging rows and columns `k` and `ipiv(k)`; `ipiv(k) < 0` and
//!   `ipiv(k±1) < 0` mark a 2-by-2 block.
//!
//! # Errors
//! Validates `n` (2) and `lda` (4).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(k)` if `D(k,k)` is exactly zero.

#![allow(
    clippy::collapsible_else_if,
    clippy::collapsible_if,
    clippy::neg_cmp_op_on_partial_ord,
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
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_cast,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::cognitive_complexity
)]

use fortran_array::prelude::*;
use num_core::Float;
use num_core::complex::Complex;

use crate::blas::syr::syr;
use crate::error::Result;
use crate::helpers::blocks::{block, put_block, vget};
use crate::helpers::jsv::Jsv;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lapy2::lapy2;
use crate::options::Uplo;
use crate::pttrf::PtElem;
use crate::sytf2::check;

macro_rules! sytf2_rook_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $herm:expr, $lam:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, n: i32, a: &mut FortranArray<$t>, lda: i32, ipiv: &mut FortranArray<i32>,
        ) -> Result<i32> {
            check(n, lda)?;
            Ok(sytf2_rook::<$t>(
                $herm, uplo, n as usize, a.get_data_mut(), lda as usize, ipiv.get_data_mut(),
                $lam(MachineParam::SafeMin), None,
            ))
        }
    };
}

sytf2_rook_wrapper!(
    /// Real Single Precision implementation of `sytf2_rook`
    ssytf2_rook,
    f32,
    false,
    slamch
);
sytf2_rook_wrapper!(
    /// Real Double Precision implementation of `sytf2_rook`
    dsytf2_rook,
    f64,
    false,
    dlamch
);
sytf2_rook_wrapper!(
    /// Complex Single Precision implementation of `sytf2_rook` (symmetric)
    csytf2_rook,
    Complex<f32>,
    false,
    slamch
);
sytf2_rook_wrapper!(
    /// Complex Double Precision implementation of `sytf2_rook` (symmetric)
    zsytf2_rook,
    Complex<f64>,
    false,
    dlamch
);
sytf2_rook_wrapper!(
    /// Complex Single Precision implementation of `hetf2_rook` (Hermitian)
    chetf2_rook,
    Complex<f32>,
    true,
    slamch
);
sytf2_rook_wrapper!(
    /// Complex Double Precision implementation of `hetf2_rook` (Hermitian)
    zhetf2_rook,
    Complex<f64>,
    true,
    dlamch
);

macro_rules! sytf2_rk_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $herm:expr, $lam:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, n: i32, a: &mut FortranArray<$t>, lda: i32, e: &mut FortranArray<$t>,
            ipiv: &mut FortranArray<i32>,
        ) -> Result<i32> {
            check(n, lda)?;
            Ok(sytf2_rook::<$t>(
                $herm, uplo, n as usize, a.get_data_mut(), lda as usize, ipiv.get_data_mut(),
                $lam(MachineParam::SafeMin), Some(e.get_data_mut()),
            ))
        }
    };
}

sytf2_rk_wrapper!(
    /// Real Single Precision implementation of `sytf2_rk`
    ssytf2_rk,
    f32,
    false,
    slamch
);
sytf2_rk_wrapper!(
    /// Real Double Precision implementation of `sytf2_rk`
    dsytf2_rk,
    f64,
    false,
    dlamch
);
sytf2_rk_wrapper!(
    /// Complex Single Precision implementation of `sytf2_rk` (symmetric)
    csytf2_rk,
    Complex<f32>,
    false,
    slamch
);
sytf2_rk_wrapper!(
    /// Complex Double Precision implementation of `sytf2_rk` (symmetric)
    zsytf2_rk,
    Complex<f64>,
    false,
    dlamch
);
sytf2_rk_wrapper!(
    /// Complex Single Precision implementation of `hetf2_rk` (Hermitian)
    chetf2_rk,
    Complex<f32>,
    true,
    slamch
);
sytf2_rk_wrapper!(
    /// Complex Double Precision implementation of `hetf2_rk` (Hermitian)
    zhetf2_rk,
    Complex<f64>,
    true,
    dlamch
);

/// The factorization kernel; returns `INFO`.
pub(crate) fn sytf2_rook<T>(
    herm: bool,
    uplo: Uplo,
    n: usize,
    a: &mut [T],
    lda: usize,
    ipiv: &mut [i32],
    sfmin: T::Real,
    mut e: Option<&mut [T]>,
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
    let upper = uplo == Uplo::Upper;
    let mut info = 0i32;
    let iamax = |a: &[T], off: usize, inc: usize, cnt: usize| -> usize {
        let v: Vec<T> = (0..cnt).map(|t| a[off + t * inc]).collect();
        T::iamax(&v)
    };
    let neg = |z: T| z.scale_real(-one);
    let abs_d = |z: T| if herm { re(z).abs1() } else { z.abs1() };
    let mut k: usize = if upper { n } else { 1 };
    let rk = e.is_some();
    if let Some(e) = e.as_deref_mut() {
        if upper {
            e[0] = T::zero();
        } else if n > 0 {
            e[n - 1] = T::zero();
        }
    }
    loop {
        if (upper && k < 1) || (!upper && k > n) {
            break;
        }
        let mut kstep = 1;
        let mut p = k;
        let absakk = abs_d(a[ix(k, k)]);
        let mut imax = 0usize;
        let mut colmax;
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
        if absakk.max(colmax) == zero {
            if info == 0 {
                info = k as i32;
            }
            kp = k;
            if herm {
                a[ix(k, k)] = cr(re(a[ix(k, k)]));
            }
            if let Some(e) = e.as_deref_mut() {
                if (upper && k > 1) || (!upper && k < n) {
                    e[k - 1] = T::zero();
                }
            }
        } else {
            if !(absakk < alpha * colmax) {
                kp = k;
            } else {
                let mut jmax = 0usize;
                let kpv;
                loop {
                    let mut rowmax;
                    if upper {
                        if imax != k {
                            jmax = imax + iamax(a, ix(imax, imax + 1), lda, k - imax);
                            rowmax = a[ix(imax, jmax)].abs1();
                        } else {
                            rowmax = zero;
                        }
                        if imax > 1 {
                            let itemp = iamax(a, ix(1, imax), 1, imax - 1);
                            let dtemp = a[ix(itemp, imax)].abs1();
                            if dtemp > rowmax {
                                rowmax = dtemp;
                                jmax = itemp;
                            }
                        }
                    } else {
                        if imax != k {
                            jmax = k - 1 + iamax(a, ix(imax, k), lda, imax - k);
                            rowmax = a[ix(imax, jmax)].abs1();
                        } else {
                            rowmax = zero;
                        }
                        if imax < n {
                            let itemp = imax + iamax(a, ix(imax + 1, imax), 1, n - imax);
                            let dtemp = a[ix(itemp, imax)].abs1();
                            if dtemp > rowmax {
                                rowmax = dtemp;
                                jmax = itemp;
                            }
                        }
                    }
                    if !(abs_d(a[ix(imax, imax)]) < alpha * rowmax) {
                        kpv = imax;
                        break;
                    } else if p == jmax || rowmax <= colmax {
                        kpv = imax;
                        kstep = 2;
                        break;
                    }
                    p = imax;
                    colmax = rowmax;
                    imax = jmax;
                }
                kp = kpv;
            }
            // First interchange (rows and columns K and P) for a 2-by-2 block.
            let kk = if upper { k + 1 - kstep } else { k + kstep - 1 };
            if kstep == 2 && p != k {
                if rk {
                    if upper && k < n {
                        for t in 0..n - k {
                            a.swap(ix(k, k + 1) + t * lda, ix(p, k + 1) + t * lda);
                        }
                    } else if !upper && k > 1 {
                        for t in 0..k - 1 {
                            a.swap(ix(k, 1) + t * lda, ix(p, 1) + t * lda);
                        }
                    }
                }
                if upper {
                    for t in 0..p - 1 {
                        a.swap(ix(1, k) + t, ix(1, p) + t);
                    }
                    if herm {
                        for j in p + 1..k {
                            let t = a[ix(j, k)].conjugate();
                            a[ix(j, k)] = a[ix(p, j)].conjugate();
                            a[ix(p, j)] = t;
                        }
                        a[ix(p, k)] = a[ix(p, k)].conjugate();
                        let r1 = re(a[ix(k, k)]);
                        a[ix(k, k)] = cr(re(a[ix(p, p)]));
                        a[ix(p, p)] = cr(r1);
                    } else {
                        if p + 1 < k {
                            for t in 0..k - p - 1 {
                                a.swap(ix(p + 1, k) + t, ix(p, p + 1) + t * lda);
                            }
                        }
                        a.swap(ix(k, k), ix(p, p));
                    }
                } else {
                    if p < n {
                        for t in 0..n - p {
                            a.swap(ix(p + 1, k) + t, ix(p + 1, p) + t);
                        }
                    }
                    if herm {
                        for j in k + 1..p {
                            let t = a[ix(j, k)].conjugate();
                            a[ix(j, k)] = a[ix(p, j)].conjugate();
                            a[ix(p, j)] = t;
                        }
                        a[ix(p, k)] = a[ix(p, k)].conjugate();
                        let r1 = re(a[ix(k, k)]);
                        a[ix(k, k)] = cr(re(a[ix(p, p)]));
                        a[ix(p, p)] = cr(r1);
                    } else {
                        if p > k + 1 {
                            for t in 0..p - k - 1 {
                                a.swap(ix(k + 1, k) + t, ix(p, k + 1) + t * lda);
                            }
                        }
                        a.swap(ix(k, k), ix(p, p));
                    }
                }
            }
            // Second interchange (rows and columns KK and KP).
            if kp != kk {
                if rk {
                    if upper && k < n {
                        for t in 0..n - k {
                            a.swap(ix(kk, k + 1) + t * lda, ix(kp, k + 1) + t * lda);
                        }
                    } else if !upper && k > 1 {
                        for t in 0..k - 1 {
                            a.swap(ix(kk, 1) + t * lda, ix(kp, 1) + t * lda);
                        }
                    }
                }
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
                        if kk > 1 && kp + 1 < kk {
                            for t in 0..kk - kp - 1 {
                                a.swap(ix(kp + 1, kk) + t, ix(kp, kp + 1) + t * lda);
                            }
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
                        if kk < n && kp > kk + 1 {
                            for t in 0..kp - kk - 1 {
                                a.swap(ix(kk + 1, kk) + t, ix(kp, kk + 1) + t * lda);
                            }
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
            // Update the leading (trailing) submatrix.
            if kstep == 1 {
                let cnt = if upper { k - 1 } else { n - k };
                if cnt > 0 {
                    let (xo, ao) = if upper {
                        (ix(1, k), ix(1, 1))
                    } else {
                        (ix(k + 1, k), ix(k + 1, k + 1))
                    };
                    let big = abs_d(a[ix(k, k)]) >= sfmin;
                    let d11 = if herm {
                        cr(if big {
                            one / re(a[ix(k, k)])
                        } else {
                            re(a[ix(k, k)])
                        })
                    } else if big {
                        cone.fortran_div(a[ix(k, k)])
                    } else {
                        a[ix(k, k)]
                    };
                    if !big {
                        for t in 0..cnt {
                            a[xo + t] = if herm {
                                a[xo + t].fortran_div(d11)
                            } else {
                                a[xo + t].fortran_div(d11)
                            };
                        }
                    }
                    let x = vget(a, xo, 1, cnt);
                    let mut w = block(a, ao, lda, cnt, cnt);
                    let _ = syr(
                        herm,
                        uplo,
                        cnt as i32,
                        neg(d11),
                        &x,
                        1,
                        &mut w,
                        cnt.max(1) as i32,
                    );
                    put_block(a, ao, lda, cnt, cnt, &w);
                    if big {
                        for t in 0..cnt {
                            a[xo + t] = if herm {
                                a[xo + t].scale_real(re(d11))
                            } else {
                                d11 * a[xo + t]
                            };
                        }
                    }
                    if let Some(e) = e.as_deref_mut() {
                        e[k - 1] = T::zero();
                    }
                }
            } else if upper && k > 2 {
                if herm {
                    let d = lapy2(re(a[ix(k - 1, k)]), a[ix(k - 1, k)].imag_part());
                    let d11 = re(a[ix(k, k)]) / d;
                    let d22 = re(a[ix(k - 1, k - 1)]) / d;
                    let d12 = a[ix(k - 1, k)].fortran_div(cr(d));
                    let tt = one / (d11 * d22 - one);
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
                    let d21 = a[ix(k + 1, k)].fortran_div(cr(d));
                    let tt = one / (d11 * d22 - one);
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
        if kstep == 2 {
            if let Some(e) = e.as_deref_mut() {
                if upper {
                    e[k - 1] = a[ix(k - 1, k)];
                    e[k - 2] = T::zero();
                    a[ix(k - 1, k)] = T::zero();
                } else {
                    e[k - 1] = a[ix(k + 1, k)];
                    e[k] = T::zero();
                    a[ix(k + 1, k)] = T::zero();
                }
            }
        }
        let (pi, kpi) = (p as i32, kp as i32);
        if upper {
            if kstep == 1 {
                ipiv[k - 1] = kpi;
            } else {
                ipiv[k - 1] = -pi;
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
                ipiv[k - 1] = -pi;
                ipiv[k] = -kpi;
            }
            k += kstep;
        }
    }
    info
}
