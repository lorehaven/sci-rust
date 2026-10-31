//! Panel step of the rook Bunch-Kaufman: `lasyf_rook`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Factors the last (`uplo = Upper`) or first (`Lower`) `nb` columns of `A`
//! with the bounded Bunch-Kaufman ("rook") pivoting method and updates the
//! rest; it is the panel step of the blocked [`crate::sytrf_rook`] and
//! [`crate::hetrf_rook`].
//!
//! # Arguments
//! - `uplo`, `n`, `nb`, `a`, `lda`: The matrix and the block size.
//! - `ipiv`: `[out]` the pivot details.
//! - `w`, `ldw`: Workspace (`ldw >= n`, `nb` columns).
//!
//! # Returns
//! `(kb, info)`: the number of columns factored, and `info = k` if `D(k,k)`
//! is exactly zero.

#![allow(
    clippy::collapsible_else_if,
    clippy::collapsible_if,
    clippy::while_immutable_condition,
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

use crate::blas::gemm::gemm;
use crate::blas::gemv::gemv;
use crate::helpers::blocks::{block, put_block, vget, vput};
use crate::helpers::jsv::Jsv;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lasyf::{gemmtr_nt, gemv_sub};
use crate::options::{Trans, Uplo};
use crate::pttrf::PtElem;

macro_rules! lasyf_rook_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $herm:expr, $lam:ident) => {
        $(#[$doc])*
        pub fn $name(
            uplo: Uplo, n: i32, nb: i32, a: &mut FortranArray<$t>, lda: i32, ipiv: &mut FortranArray<i32>,
            w: &mut FortranArray<$t>, ldw: i32,
        ) -> (i32, i32) {
            lasyf_rook::<$t>(
                $herm, uplo, n as usize, nb as usize, a.get_data_mut(), lda as usize,
                ipiv.get_data_mut(), w.get_data_mut(), ldw as usize, $lam(MachineParam::SafeMin), None,
            )
        }
    };
}

lasyf_rook_wrapper!(
    /// Real Single Precision implementation of `lasyf_rook`
    slasyf_rook,
    f32,
    false,
    slamch
);
lasyf_rook_wrapper!(
    /// Real Double Precision implementation of `lasyf_rook`
    dlasyf_rook,
    f64,
    false,
    dlamch
);
lasyf_rook_wrapper!(
    /// Complex Single Precision implementation of `lasyf_rook` (symmetric)
    clasyf_rook,
    Complex<f32>,
    false,
    slamch
);
lasyf_rook_wrapper!(
    /// Complex Double Precision implementation of `lasyf_rook` (symmetric)
    zlasyf_rook,
    Complex<f64>,
    false,
    dlamch
);
lasyf_rook_wrapper!(
    /// Complex Single Precision implementation of `lahef_rook` (Hermitian)
    clahef_rook,
    Complex<f32>,
    true,
    slamch
);
lasyf_rook_wrapper!(
    /// Complex Double Precision implementation of `lahef_rook` (Hermitian)
    zlahef_rook,
    Complex<f64>,
    true,
    dlamch
);

macro_rules! lasyf_rk_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $herm:expr, $lam:ident) => {
        $(#[$doc])*
        pub fn $name(
            uplo: Uplo, n: i32, nb: i32, a: &mut FortranArray<$t>, lda: i32,
            e: &mut FortranArray<$t>, ipiv: &mut FortranArray<i32>, w: &mut FortranArray<$t>,
            ldw: i32,
        ) -> (i32, i32) {
            lasyf_rook::<$t>(
                $herm, uplo, n as usize, nb as usize, a.get_data_mut(), lda as usize,
                ipiv.get_data_mut(), w.get_data_mut(), ldw as usize, $lam(MachineParam::SafeMin),
                Some(e.get_data_mut()),
            )
        }
    };
}

lasyf_rk_wrapper!(
    /// Real Single Precision implementation of `lasyf_rk`
    slasyf_rk,
    f32,
    false,
    slamch
);
lasyf_rk_wrapper!(
    /// Real Double Precision implementation of `lasyf_rk`
    dlasyf_rk,
    f64,
    false,
    dlamch
);
lasyf_rk_wrapper!(
    /// Complex Single Precision implementation of `lasyf_rk` (symmetric)
    clasyf_rk,
    Complex<f32>,
    false,
    slamch
);
lasyf_rk_wrapper!(
    /// Complex Double Precision implementation of `lasyf_rk` (symmetric)
    zlasyf_rk,
    Complex<f64>,
    false,
    dlamch
);
lasyf_rk_wrapper!(
    /// Complex Single Precision implementation of `lahef_rk` (Hermitian)
    clahef_rk,
    Complex<f32>,
    true,
    slamch
);
lasyf_rk_wrapper!(
    /// Complex Double Precision implementation of `lahef_rk` (Hermitian)
    zlahef_rk,
    Complex<f64>,
    true,
    dlamch
);

/// `y := y - A·x`, `A` (`m x n`) and the contiguous `y` both in `a` (the
/// operands never overlap), `x` strided in `w`.
fn gemv_sub_a<T: Scalar + Number>(
    m: usize,
    n: usize,
    a: &mut [T],
    ao: usize,
    lda: usize,
    w: &[T],
    xo: usize,
    xinc: usize,
    yo: usize,
) {
    if m == 0 {
        return;
    }
    let mone = T::one().scale_real(-<T::Real as num_core::One>::one());
    let am = block(a, ao, lda, m, n);
    let x = vget(w, xo, xinc, n);
    let mut y = vget(a, yo, 1, m);
    let _ = gemv(
        Trans::NoTranspose,
        m as i32,
        n as i32,
        mone,
        &am,
        m.max(1) as i32,
        &x,
        1,
        T::one(),
        &mut y,
        1,
    );
    vput(a, yo, 1, m, &y);
}

/// `C := C - A·Wᵀ` with `A` (`m x k`) and `C` (`m x n`) in `a`, `W` (`n x k`).
fn gemm_sub_nt<T: Scalar + Number>(
    m: usize,
    n: usize,
    k: usize,
    a: &mut [T],
    ao: usize,
    lda: usize,
    w: &[T],
    wo: usize,
    ldw: usize,
    co: usize,
) {
    let mone = T::one().scale_real(-<T::Real as num_core::One>::one());
    let am = block(a, ao, lda, m, k);
    let wm = block(w, wo, ldw, n, k);
    let mut cm = block(a, co, lda, m, n);
    let _ = gemm(
        Trans::NoTranspose,
        Trans::Transpose,
        m as i32,
        n as i32,
        k as i32,
        mone,
        &am,
        m.max(1) as i32,
        &wm,
        n.max(1) as i32,
        T::one(),
        &mut cm,
        m.max(1) as i32,
    );
    put_block(a, co, lda, m, n, &cm);
}

pub(crate) fn lasyf_rook<T>(
    herm: bool,
    uplo: Uplo,
    n: usize,
    nb: usize,
    a: &mut [T],
    lda: usize,
    ipiv: &mut [i32],
    w: &mut [T],
    ldw: usize,
    sfmin: T::Real,
    mut e: Option<&mut [T]>,
) -> (i32, i32)
where
    T: PtElem + Jsv,
    T::Real: Float,
{
    type R<T> = <T as Scalar>::Real;
    let zero = <R<T> as num_core::Zero>::zero();
    let one = <R<T> as num_core::One>::one();
    let cone = T::one();
    let czero = T::zero();
    let eight = <R<T> as num_core::NumCast>::from(8.0).unwrap();
    let sevten = <R<T> as num_core::NumCast>::from(17.0).unwrap();
    let alpha = (one + sevten.sqrt()) / eight;
    let ia = |i: usize, j: usize| (i - 1) + (j - 1) * lda;
    let iw = |i: usize, j: usize| (i - 1) + (j - 1) * ldw;
    let re = |z: T| z.real_part();
    let cr = T::from_real;
    let mut info = 0i32;
    let rk = e.is_some();
    let iamax = |v: &[T], off: usize, cnt: usize| -> usize {
        let t: Vec<T> = v[off..off + cnt].to_vec();
        T::iamax(&t)
    };
    let lacgv = |v: &mut [T], off: usize, inc: usize, cnt: usize| {
        for t in 0..cnt {
            v[off + t * inc] = v[off + t * inc].conjugate();
        }
    };
    let abs_d = |z: T| if herm { re(z).abs1() } else { z.abs1() };
    let (ni, nbi) = (n as i64, nb as i64);
    if uplo == Uplo::Upper {
        if let Some(e) = e.as_deref_mut() {
            e[0] = T::zero();
        }
        let mut k = n;
        loop {
            let ki = k as i64;
            if (ki <= ni - nbi + 1 && nbi < ni) || k < 1 {
                break;
            }
            let kw = (nbi + ki - ni) as usize;
            let mut kstep = 1;
            let mut p = k;
            if herm {
                for t in 0..k - 1 {
                    w[iw(1, kw) + t] = a[ia(1, k) + t];
                }
                w[iw(k, kw)] = cr(re(a[ia(k, k)]));
                if k < n {
                    gemv_sub(
                        k,
                        n - k,
                        a,
                        ia(1, k + 1),
                        lda,
                        w,
                        iw(k, kw + 1),
                        ldw,
                        iw(1, kw),
                    );
                    w[iw(k, kw)] = cr(re(w[iw(k, kw)]));
                }
            } else {
                for t in 0..k {
                    w[iw(1, kw) + t] = a[ia(1, k) + t];
                }
                if k < n {
                    gemv_sub(
                        k,
                        n - k,
                        a,
                        ia(1, k + 1),
                        lda,
                        w,
                        iw(k, kw + 1),
                        ldw,
                        iw(1, kw),
                    );
                }
            }
            let absakk = abs_d(w[iw(k, kw)]);
            let mut imax = 0usize;
            let mut colmax;
            if k > 1 {
                imax = iamax(w, iw(1, kw), k - 1);
                colmax = w[iw(imax, kw)].abs1();
            } else {
                colmax = zero;
            }
            let kp;
            if absakk.max(colmax) == zero {
                if info == 0 {
                    info = k as i32;
                }
                kp = k;
                if let Some(e) = e.as_deref_mut() {
                    if k > 1 {
                        e[k - 1] = T::zero();
                    }
                }
                if herm {
                    a[ia(k, k)] = cr(re(w[iw(k, kw)]));
                    for t in 0..k - 1 {
                        a[ia(1, k) + t] = w[iw(1, kw) + t];
                    }
                } else {
                    for t in 0..k {
                        a[ia(1, k) + t] = w[iw(1, kw) + t];
                    }
                }
            } else {
                if !(absakk < alpha * colmax) {
                    kp = k;
                } else {
                    let kpv;
                    loop {
                        if herm {
                            for t in 0..imax - 1 {
                                w[iw(1, kw - 1) + t] = a[ia(1, imax) + t];
                            }
                            w[iw(imax, kw - 1)] = cr(re(a[ia(imax, imax)]));
                        } else {
                            for t in 0..imax {
                                w[iw(1, kw - 1) + t] = a[ia(1, imax) + t];
                            }
                        }
                        for t in 0..k - imax {
                            w[iw(imax + 1, kw - 1) + t] = a[ia(imax, imax + 1) + t * lda];
                        }
                        if herm {
                            lacgv(w, iw(imax + 1, kw - 1), 1, k - imax);
                        }
                        if k < n {
                            gemv_sub(
                                k,
                                n - k,
                                a,
                                ia(1, k + 1),
                                lda,
                                w,
                                iw(imax, kw + 1),
                                ldw,
                                iw(1, kw - 1),
                            );
                            if herm {
                                w[iw(imax, kw - 1)] = cr(re(w[iw(imax, kw - 1)]));
                            }
                        }
                        let mut jmax = 0usize;
                        let mut rowmax;
                        if imax != k {
                            jmax = imax + iamax(w, iw(imax + 1, kw - 1), k - imax);
                            rowmax = w[iw(jmax, kw - 1)].abs1();
                        } else {
                            rowmax = zero;
                        }
                        if imax > 1 {
                            let itemp = iamax(w, iw(1, kw - 1), imax - 1);
                            let dtemp = w[iw(itemp, kw - 1)].abs1();
                            if dtemp > rowmax {
                                rowmax = dtemp;
                                jmax = itemp;
                            }
                        }
                        if !(abs_d(w[iw(imax, kw - 1)]) < alpha * rowmax) {
                            kpv = imax;
                            for t in 0..k {
                                w[iw(1, kw) + t] = w[iw(1, kw - 1) + t];
                            }
                            break;
                        } else if p == jmax || rowmax <= colmax {
                            kpv = imax;
                            kstep = 2;
                            break;
                        }
                        p = imax;
                        colmax = rowmax;
                        imax = jmax;
                        for t in 0..k {
                            w[iw(1, kw) + t] = w[iw(1, kw - 1) + t];
                        }
                    }
                    kp = kpv;
                }
                let kk = k + 1 - kstep;
                let kkw = (nbi + kk as i64 - ni) as usize;
                if kstep == 2 && p != k {
                    if herm {
                        a[ia(p, p)] = cr(re(a[ia(k, k)]));
                        for t in 0..k - 1 - p {
                            a[ia(p, p + 1) + t * lda] = a[ia(p + 1, k) + t];
                        }
                        lacgv(a, ia(p, p + 1), lda, k - 1 - p);
                        for t in 0..p.saturating_sub(1) {
                            a[ia(1, p) + t] = a[ia(1, k) + t];
                        }
                        if k < n {
                            for t in 0..n - k {
                                a.swap(ia(k, k + 1) + t * lda, ia(p, k + 1) + t * lda);
                            }
                        }
                    } else {
                        for t in 0..k - p {
                            a[ia(p, p + 1) + t * lda] = a[ia(p + 1, k) + t];
                        }
                        for t in 0..p {
                            a[ia(1, p) + t] = a[ia(1, k) + t];
                        }
                        for t in 0..n - k + 1 {
                            a.swap(ia(k, k) + t * lda, ia(p, k) + t * lda);
                        }
                    }
                    for t in 0..(n + 1 - kk) {
                        w.swap(iw(k, kkw) + t * ldw, iw(p, kkw) + t * ldw);
                    }
                }
                if kp != kk {
                    if herm {
                        a[ia(kp, kp)] = cr(re(a[ia(kk, kk)]));
                        for t in 0..kk - 1 - kp {
                            a[ia(kp, kp + 1) + t * lda] = a[ia(kp + 1, kk) + t];
                        }
                        lacgv(a, ia(kp, kp + 1), lda, kk - 1 - kp);
                        for t in 0..kp.saturating_sub(1) {
                            a[ia(1, kp) + t] = a[ia(1, kk) + t];
                        }
                        if k < n {
                            for t in 0..n - k {
                                a.swap(ia(kk, k + 1) + t * lda, ia(kp, k + 1) + t * lda);
                            }
                        }
                    } else {
                        a[ia(kp, k)] = a[ia(kk, k)];
                        for t in 0..k - 1 - kp {
                            a[ia(kp, kp + 1) + t * lda] = a[ia(kp + 1, kk) + t];
                        }
                        for t in 0..kp {
                            a[ia(1, kp) + t] = a[ia(1, kk) + t];
                        }
                        for t in 0..n - kk + 1 {
                            a.swap(ia(kk, kk) + t * lda, ia(kp, kk) + t * lda);
                        }
                    }
                    for t in 0..(n + 1 - kk) {
                        w.swap(iw(kk, kkw) + t * ldw, iw(kp, kkw) + t * ldw);
                    }
                }
                if kstep == 1 {
                    for t in 0..k {
                        a[ia(1, k) + t] = w[iw(1, kw) + t];
                    }
                    if let Some(e) = e.as_deref_mut() {
                        if k > 1 {
                            e[k - 1] = T::zero();
                        }
                    }
                    if k > 1 {
                        if herm {
                            let t = re(a[ia(k, k)]);
                            if t.abs1() >= sfmin {
                                let r1 = one / t;
                                for q in 0..k - 1 {
                                    a[ia(1, k) + q] = a[ia(1, k) + q].scale_real(r1);
                                }
                            } else {
                                for q in 0..k - 1 {
                                    a[ia(1, k) + q] = a[ia(1, k) + q].fortran_div(cr(t));
                                }
                            }
                            lacgv(w, iw(1, kw), 1, k - 1);
                        } else if a[ia(k, k)].abs1() >= sfmin {
                            let r1 = cone.fortran_div(a[ia(k, k)]);
                            for q in 0..k - 1 {
                                a[ia(1, k) + q] = r1 * a[ia(1, k) + q];
                            }
                        } else if a[ia(k, k)] != czero {
                            for q in 0..k - 1 {
                                a[ia(1, k) + q] = a[ia(1, k) + q].fortran_div(a[ia(k, k)]);
                            }
                        }
                    }
                } else {
                    if k > 2 {
                        if herm {
                            let d21 = w[iw(k - 1, kw)];
                            let d11 = w[iw(k, kw)].fortran_div(d21.conjugate());
                            let d22 = w[iw(k - 1, kw - 1)].fortran_div(d21);
                            let t = one / (re(d11 * d22) - one);
                            for j in 1..=k - 2 {
                                a[ia(j, k - 1)] = cr(t)
                                    * ((d11 * w[iw(j, kw - 1)] - w[iw(j, kw)]).fortran_div(d21));
                                a[ia(j, k)] = cr(t)
                                    * ((d22 * w[iw(j, kw)] - w[iw(j, kw - 1)])
                                        .fortran_div(d21.conjugate()));
                            }
                        } else {
                            let d12 = w[iw(k - 1, kw)];
                            let d11 = w[iw(k, kw)].fortran_div(d12);
                            let d22 = w[iw(k - 1, kw - 1)].fortran_div(d12);
                            let t = cone.fortran_div(d11 * d22 - cone);
                            for j in 1..=k - 2 {
                                a[ia(j, k - 1)] =
                                    t * ((d11 * w[iw(j, kw - 1)] - w[iw(j, kw)]).fortran_div(d12));
                                a[ia(j, k)] =
                                    t * ((d22 * w[iw(j, kw)] - w[iw(j, kw - 1)]).fortran_div(d12));
                            }
                        }
                    }
                    a[ia(k - 1, k - 1)] = w[iw(k - 1, kw - 1)];
                    if let Some(e) = e.as_deref_mut() {
                        a[ia(k - 1, k)] = T::zero();
                        e[k - 1] = w[iw(k - 1, kw)];
                        e[k - 2] = T::zero();
                    } else {
                        a[ia(k - 1, k)] = w[iw(k - 1, kw)];
                    }
                    a[ia(k, k)] = w[iw(k, kw)];
                    if herm {
                        lacgv(w, iw(1, kw), 1, k - 1);
                        lacgv(w, iw(1, kw - 1), 1, k.saturating_sub(2));
                    }
                }
            }
            let (pi, kpi) = (p as i32, kp as i32);
            if kstep == 1 {
                ipiv[k - 1] = kpi;
            } else {
                ipiv[k - 1] = -pi;
                ipiv[k - 2] = -kpi;
            }
            if k <= kstep {
                k = 0;
                break;
            }
            k -= kstep;
        }
        let kw = (nbi + k as i64 - ni) as usize;
        if herm && !rk {
            // Update A(1:k, 1:k) in blocks.
            let mut j = (((k as i64 - 1) / nbi) * nbi + 1) as i64;
            while j >= 1 {
                let ju = j as usize;
                let jb = nb.min((k as i64 - j + 1).max(0) as usize);
                for jj in ju..ju + jb {
                    a[ia(jj, jj)] = cr(re(a[ia(jj, jj)]));
                    gemv_sub_a(
                        jj - ju + 1,
                        n - k,
                        a,
                        ia(ju, k + 1),
                        lda,
                        w,
                        iw(jj, kw + 1),
                        ldw,
                        ia(ju, jj),
                    );
                    a[ia(jj, jj)] = cr(re(a[ia(jj, jj)]));
                }
                if ju >= 2 {
                    gemm_sub_nt(
                        ju - 1,
                        jb,
                        n - k,
                        a,
                        ia(1, k + 1),
                        lda,
                        w,
                        iw(ju, kw + 1),
                        ldw,
                        ia(1, ju),
                    );
                }
                j -= nbi;
            }
        } else if k > 0 && n > k {
            let ac = block(a, ia(1, k + 1), lda, k, n - k);
            let wc = block(w, iw(1, kw + 1), ldw, k, n - k);
            gemmtr_nt(
                true,
                k,
                n - k,
                ac.get_data(),
                0,
                k,
                wc.get_data(),
                0,
                k,
                a,
                ia(1, 1),
                lda,
            );
        }
        // Put U12 in standard form by partially undoing the interchanges.
        let mut j = k + 1;
        while !rk {
            let mut kstep = 1;
            let mut jp1 = 1usize;
            let mut jj = j;
            let mut jp2 = ipiv[j - 1];
            if jp2 < 0 {
                jp2 = -jp2;
                j += 1;
                jp1 = (-ipiv[j - 1]) as usize;
                kstep = 2;
            }
            j += 1;
            let jp2 = jp2 as usize;
            if jp2 != jj && j <= n {
                for t in 0..n - j + 1 {
                    a.swap(ia(jp2, j) + t * lda, ia(jj, j) + t * lda);
                }
            }
            if herm {
                jj += 1;
                if kstep == 2 && jp1 != jj && j <= n {
                    for t in 0..n - j + 1 {
                        a.swap(ia(jp1, j) + t * lda, ia(jj, j) + t * lda);
                    }
                }
                if j >= n {
                    break;
                }
            } else {
                jj = j - 1;
                if jp1 != jj && kstep == 2 && j <= n {
                    for t in 0..n - j + 1 {
                        a.swap(ia(jp1, j) + t * lda, ia(jj, j) + t * lda);
                    }
                }
                if j > n {
                    break;
                }
            }
        }
        ((n - k) as i32, info)
    } else {
        if let Some(e) = e.as_deref_mut() {
            if n > 0 {
                e[n - 1] = T::zero();
            }
        }
        let mut k = 1usize;
        loop {
            if (k >= nb && nb < n) || k > n {
                break;
            }
            let mut kstep = 1;
            let mut p = k;
            if herm {
                w[iw(k, k)] = cr(re(a[ia(k, k)]));
                for t in 0..n - k {
                    w[iw(k + 1, k) + t] = a[ia(k + 1, k) + t];
                }
                if k > 1 {
                    gemv_sub(
                        n - k + 1,
                        k - 1,
                        a,
                        ia(k, 1),
                        lda,
                        w,
                        iw(k, 1),
                        ldw,
                        iw(k, k),
                    );
                    w[iw(k, k)] = cr(re(w[iw(k, k)]));
                }
            } else {
                for t in 0..n - k + 1 {
                    w[iw(k, k) + t] = a[ia(k, k) + t];
                }
                if k > 1 {
                    gemv_sub(
                        n - k + 1,
                        k - 1,
                        a,
                        ia(k, 1),
                        lda,
                        w,
                        iw(k, 1),
                        ldw,
                        iw(k, k),
                    );
                }
            }
            let absakk = abs_d(w[iw(k, k)]);
            let mut imax = 0usize;
            let mut colmax;
            if k < n {
                imax = k + iamax(w, iw(k + 1, k), n - k);
                colmax = w[iw(imax, k)].abs1();
            } else {
                colmax = zero;
            }
            let kp;
            if absakk.max(colmax) == zero {
                if info == 0 {
                    info = k as i32;
                }
                kp = k;
                if let Some(e) = e.as_deref_mut() {
                    if k < n {
                        e[k - 1] = T::zero();
                    }
                }
                if herm {
                    a[ia(k, k)] = cr(re(w[iw(k, k)]));
                    for t in 0..n - k {
                        a[ia(k + 1, k) + t] = w[iw(k + 1, k) + t];
                    }
                } else {
                    for t in 0..n - k + 1 {
                        a[ia(k, k) + t] = w[iw(k, k) + t];
                    }
                }
            } else {
                if !(absakk < alpha * colmax) {
                    kp = k;
                } else {
                    let kpv;
                    loop {
                        for t in 0..imax - k {
                            w[iw(k, k + 1) + t] = a[ia(imax, k) + t * lda];
                        }
                        if herm {
                            lacgv(w, iw(k, k + 1), 1, imax - k);
                            w[iw(imax, k + 1)] = cr(re(a[ia(imax, imax)]));
                            for t in 0..n - imax {
                                w[iw(imax + 1, k + 1) + t] = a[ia(imax + 1, imax) + t];
                            }
                        } else {
                            for t in 0..n - imax + 1 {
                                w[iw(imax, k + 1) + t] = a[ia(imax, imax) + t];
                            }
                        }
                        if k > 1 {
                            gemv_sub(
                                n - k + 1,
                                k - 1,
                                a,
                                ia(k, 1),
                                lda,
                                w,
                                iw(imax, 1),
                                ldw,
                                iw(k, k + 1),
                            );
                            if herm {
                                w[iw(imax, k + 1)] = cr(re(w[iw(imax, k + 1)]));
                            }
                        }
                        let mut jmax = 0usize;
                        let mut rowmax;
                        if imax != k {
                            jmax = k - 1 + iamax(w, iw(k, k + 1), imax - k);
                            rowmax = w[iw(jmax, k + 1)].abs1();
                        } else {
                            rowmax = zero;
                        }
                        if imax < n {
                            let itemp = imax + iamax(w, iw(imax + 1, k + 1), n - imax);
                            let dtemp = w[iw(itemp, k + 1)].abs1();
                            if dtemp > rowmax {
                                rowmax = dtemp;
                                jmax = itemp;
                            }
                        }
                        if !(abs_d(w[iw(imax, k + 1)]) < alpha * rowmax) {
                            kpv = imax;
                            for t in 0..n - k + 1 {
                                w[iw(k, k) + t] = w[iw(k, k + 1) + t];
                            }
                            break;
                        } else if p == jmax || rowmax <= colmax {
                            kpv = imax;
                            kstep = 2;
                            break;
                        }
                        p = imax;
                        colmax = rowmax;
                        imax = jmax;
                        for t in 0..n - k + 1 {
                            w[iw(k, k) + t] = w[iw(k, k + 1) + t];
                        }
                    }
                    kp = kpv;
                }
                let kk = k + kstep - 1;
                if kstep == 2 && p != k {
                    if herm {
                        a[ia(p, p)] = cr(re(a[ia(k, k)]));
                        for t in 0..p - k - 1 {
                            a[ia(p, k + 1) + t * lda] = a[ia(k + 1, k) + t];
                        }
                        lacgv(a, ia(p, k + 1), lda, p - k - 1);
                        if p < n {
                            for t in 0..n - p {
                                a[ia(p + 1, p) + t] = a[ia(p + 1, k) + t];
                            }
                        }
                        if k > 1 {
                            for t in 0..k - 1 {
                                a.swap(ia(k, 1) + t * lda, ia(p, 1) + t * lda);
                            }
                        }
                    } else {
                        for t in 0..p - k {
                            a[ia(p, k) + t * lda] = a[ia(k, k) + t];
                        }
                        for t in 0..n - p + 1 {
                            a[ia(p, p) + t] = a[ia(p, k) + t];
                        }
                        for t in 0..k {
                            a.swap(ia(k, 1) + t * lda, ia(p, 1) + t * lda);
                        }
                    }
                    for t in 0..kk {
                        w.swap(iw(k, 1) + t * ldw, iw(p, 1) + t * ldw);
                    }
                }
                if kp != kk {
                    if herm {
                        a[ia(kp, kp)] = cr(re(a[ia(kk, kk)]));
                        for t in 0..kp - kk - 1 {
                            a[ia(kp, kk + 1) + t * lda] = a[ia(kk + 1, kk) + t];
                        }
                        lacgv(a, ia(kp, kk + 1), lda, kp - kk - 1);
                        if kp < n {
                            for t in 0..n - kp {
                                a[ia(kp + 1, kp) + t] = a[ia(kp + 1, kk) + t];
                            }
                        }
                        if k > 1 {
                            for t in 0..k - 1 {
                                a.swap(ia(kk, 1) + t * lda, ia(kp, 1) + t * lda);
                            }
                        }
                    } else {
                        a[ia(kp, k)] = a[ia(kk, k)];
                        for t in 0..kp - k - 1 {
                            a[ia(kp, k + 1) + t * lda] = a[ia(k + 1, kk) + t];
                        }
                        for t in 0..n - kp + 1 {
                            a[ia(kp, kp) + t] = a[ia(kp, kk) + t];
                        }
                        for t in 0..kk {
                            a.swap(ia(kk, 1) + t * lda, ia(kp, 1) + t * lda);
                        }
                    }
                    for t in 0..kk {
                        w.swap(iw(kk, 1) + t * ldw, iw(kp, 1) + t * ldw);
                    }
                }
                if kstep == 1 {
                    for t in 0..n - k + 1 {
                        a[ia(k, k) + t] = w[iw(k, k) + t];
                    }
                    if let Some(e) = e.as_deref_mut() {
                        if k < n {
                            e[k - 1] = T::zero();
                        }
                    }
                    if k < n {
                        if herm {
                            let t = re(a[ia(k, k)]);
                            if t.abs1() >= sfmin {
                                let r1 = one / t;
                                for q in 0..n - k {
                                    a[ia(k + 1, k) + q] = a[ia(k + 1, k) + q].scale_real(r1);
                                }
                            } else {
                                for q in 0..n - k {
                                    a[ia(k + 1, k) + q] = a[ia(k + 1, k) + q].fortran_div(cr(t));
                                }
                            }
                            lacgv(w, iw(k + 1, k), 1, n - k);
                        } else if a[ia(k, k)].abs1() >= sfmin {
                            let r1 = cone.fortran_div(a[ia(k, k)]);
                            for q in 0..n - k {
                                a[ia(k + 1, k) + q] = r1 * a[ia(k + 1, k) + q];
                            }
                        } else if a[ia(k, k)] != czero {
                            for q in 0..n - k {
                                a[ia(k + 1, k) + q] = a[ia(k + 1, k) + q].fortran_div(a[ia(k, k)]);
                            }
                        }
                    }
                } else {
                    if k + 1 < n {
                        let d21 = w[iw(k + 1, k)];
                        if herm {
                            let d11 = w[iw(k + 1, k + 1)].fortran_div(d21);
                            let d22 = w[iw(k, k)].fortran_div(d21.conjugate());
                            let t = one / (re(d11 * d22) - one);
                            for j in k + 2..=n {
                                a[ia(j, k)] = cr(t)
                                    * ((d11 * w[iw(j, k)] - w[iw(j, k + 1)])
                                        .fortran_div(d21.conjugate()));
                                a[ia(j, k + 1)] = cr(t)
                                    * ((d22 * w[iw(j, k + 1)] - w[iw(j, k)]).fortran_div(d21));
                            }
                        } else {
                            let d11 = w[iw(k + 1, k + 1)].fortran_div(d21);
                            let d22 = w[iw(k, k)].fortran_div(d21);
                            let t = cone.fortran_div(d11 * d22 - cone);
                            for j in k + 2..=n {
                                a[ia(j, k)] =
                                    t * ((d11 * w[iw(j, k)] - w[iw(j, k + 1)]).fortran_div(d21));
                                a[ia(j, k + 1)] =
                                    t * ((d22 * w[iw(j, k + 1)] - w[iw(j, k)]).fortran_div(d21));
                            }
                        }
                    }
                    a[ia(k, k)] = w[iw(k, k)];
                    if let Some(e) = e.as_deref_mut() {
                        a[ia(k + 1, k)] = T::zero();
                        e[k - 1] = w[iw(k + 1, k)];
                        e[k] = T::zero();
                    } else {
                        a[ia(k + 1, k)] = w[iw(k + 1, k)];
                    }
                    a[ia(k + 1, k + 1)] = w[iw(k + 1, k + 1)];
                    if herm {
                        lacgv(w, iw(k + 1, k), 1, n - k);
                        lacgv(w, iw(k + 2, k + 1), 1, n.saturating_sub(k + 1));
                    }
                }
            }
            let (pi, kpi) = (p as i32, kp as i32);
            if kstep == 1 {
                ipiv[k - 1] = kpi;
            } else {
                ipiv[k - 1] = -pi;
                ipiv[k] = -kpi;
            }
            k += kstep;
        }
        if herm && !rk {
            let mut j = k;
            while j <= n {
                let jb = nb.min(n - j + 1);
                for jj in j..j + jb {
                    a[ia(jj, jj)] = cr(re(a[ia(jj, jj)]));
                    gemv_sub_a(
                        j + jb - jj,
                        k - 1,
                        a,
                        ia(jj, 1),
                        lda,
                        w,
                        iw(jj, 1),
                        ldw,
                        ia(jj, jj),
                    );
                    a[ia(jj, jj)] = cr(re(a[ia(jj, jj)]));
                }
                if j + jb <= n {
                    gemm_sub_nt(
                        n - j - jb + 1,
                        jb,
                        k - 1,
                        a,
                        ia(j + jb, 1),
                        lda,
                        w,
                        iw(j, 1),
                        ldw,
                        ia(j + jb, j),
                    );
                }
                j += nb;
            }
        } else if k > 1 && k <= n {
            let ac = block(a, ia(k, 1), lda, n - k + 1, k - 1);
            let wc = block(w, iw(k, 1), ldw, n - k + 1, k - 1);
            gemmtr_nt(
                false,
                n - k + 1,
                k - 1,
                ac.get_data(),
                0,
                n - k + 1,
                wc.get_data(),
                0,
                n - k + 1,
                a,
                ia(k, k),
                lda,
            );
        }
        // Put L21 in standard form by partially undoing the interchanges.
        let mut j = k as i64 - 1;
        while !rk {
            let mut kstep = 1;
            let mut jp1 = 1i64;
            let mut jj = j;
            let mut jp2 = i64::from(ipiv[(j - 1) as usize]);
            if jp2 < 0 {
                jp2 = -jp2;
                j -= 1;
                jp1 = i64::from(-ipiv[(j - 1) as usize]);
                kstep = 2;
            }
            j -= 1;
            if jp2 != jj && j >= 1 {
                for t in 0..j as usize {
                    a.swap(ia(jp2 as usize, 1) + t * lda, ia(jj as usize, 1) + t * lda);
                }
            }
            jj = if herm { jj - 1 } else { j + 1 };
            if kstep == 2 && jp1 != jj && j >= 1 {
                for t in 0..j as usize {
                    a.swap(ia(jp1 as usize, 1) + t * lda, ia(jj as usize, 1) + t * lda);
                }
            }
            if herm {
                if j <= 1 {
                    break;
                }
            } else if j < 1 {
                break;
            }
        }
        ((k - 1) as i32, info)
    }
}
