//! Partial Bunch-Kaufman factorization of a symmetric (Hermitian) matrix
//! (`lasyf` for real and complex symmetric, `lahef` for Hermitian).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lasyf` factors the last (`uplo = Upper`) or first (`Lower`) `nb` columns
//! of `A` with the diagonal pivoting method and updates the rest; it is
//! the panel step of the blocked [`crate::sytrf`] / [`crate::hetrf`].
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

use crate::blas::gemv::gemv;
use crate::helpers::blocks::{block, vget, vput};
use crate::helpers::jsv::Jsv;
use crate::options::{Trans, Uplo};
use crate::pttrf::PtElem;

macro_rules! lasyf_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $herm:expr) => {
        $(#[$doc])*
        pub fn $name(
            uplo: Uplo, n: i32, nb: i32, a: &mut FortranArray<$t>, lda: i32, ipiv: &mut FortranArray<i32>,
            w: &mut FortranArray<$t>, ldw: i32,
        ) -> (i32, i32) {
            lasyf::<$t>($herm, uplo, n as usize, nb as usize, a.get_data_mut(), lda as usize, ipiv.get_data_mut(), w.get_data_mut(), ldw as usize)
        }
    };
}

lasyf_wrapper!(
    /// Real Single Precision implementation of lasyf
    slasyf,
    f32,
    false
);
lasyf_wrapper!(
    /// Real Double Precision implementation of lasyf
    dlasyf,
    f64,
    false
);
lasyf_wrapper!(
    /// Complex Single Precision implementation of lasyf (symmetric)
    clasyf,
    Complex<f32>,
    false
);
lasyf_wrapper!(
    /// Complex Double Precision implementation of lasyf (symmetric)
    zlasyf,
    Complex<f64>,
    false
);
lasyf_wrapper!(
    /// Complex Single Precision implementation of lahef (Hermitian)
    clahef,
    Complex<f32>,
    true
);
lasyf_wrapper!(
    /// Complex Double Precision implementation of lahef (Hermitian)
    zlahef,
    Complex<f64>,
    true
);

/// `C(1..n, ...)` triangle update `C := C - A·Bᵀ` (the `GEMMTR` call with
/// `'N'`, `'T'`, `alpha = -1`, `beta = 1`): `A` is `n x k`, `B` is `n x k`.
pub(crate) fn gemmtr_nt<T: Scalar + Number>(
    upper: bool,
    n: usize,
    k: usize,
    a: &[T],
    ao: usize,
    lda: usize,
    b: &[T],
    bo: usize,
    ldb: usize,
    c: &mut [T],
    co: usize,
    ldc: usize,
) {
    let mone = T::one().scale_real(-<T::Real as num_core::One>::one());
    for j in 0..n {
        let (lo, hi) = if upper { (0, j + 1) } else { (j, n) };
        for l in 0..k {
            let temp = mone * b[bo + j + l * ldb];
            for i in lo..hi {
                c[co + i + j * ldc] = c[co + i + j * ldc] + temp * a[ao + i + l * lda];
            }
        }
    }
}

/// `y := y - A·x` with `A` (`m x n`) in `a`, `x` strided in `w` and `y` a
/// column of `w`.
pub(crate) fn gemv_sub<T: Scalar + Number>(
    m: usize,
    n: usize,
    a: &[T],
    ao: usize,
    lda: usize,
    w: &mut [T],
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
    let mut y = vget(w, yo, 1, m);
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
    vput(w, yo, 1, m, &y);
}

#[allow(clippy::many_single_char_names)]
pub(crate) fn lasyf<T>(
    herm: bool,
    uplo: Uplo,
    n: usize,
    nb: usize,
    a: &mut [T],
    lda: usize,
    ipiv: &mut [i32],
    w: &mut [T],
    ldw: usize,
) -> (i32, i32)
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
    let ia = |i: usize, j: usize| (i - 1) + (j - 1) * lda;
    let iw = |i: usize, j: usize| (i - 1) + (j - 1) * ldw;
    let re = |z: T| z.real_part();
    let cr = T::from_real;
    let mut info = 0i32;
    let iamax = |v: &[T], off: usize, cnt: usize| -> usize {
        let t: Vec<T> = v[off..off + cnt].to_vec();
        T::iamax(&t)
    };
    let lacgv = |v: &mut [T], off: usize, cnt: usize| {
        for t in 0..cnt {
            v[off + t] = v[off + t].conjugate();
        }
    };
    let (ni, nbi) = (n as i64, nb as i64);
    if uplo == Uplo::Upper {
        let mut k = n;
        loop {
            let ki = k as i64;
            if (ki <= ni - nbi + 1 && nbi < ni) || k < 1 {
                break;
            }
            let kw = (nbi + ki - ni) as usize;
            let mut kstep = 1;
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
            let absakk = if herm {
                re(w[iw(k, kw)]).abs1()
            } else {
                w[iw(k, kw)].abs1()
            };
            let mut imax = 0usize;
            let colmax;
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
                // copy the (unchanged) column of W back to A
                for i in 1..=k {
                    a[ia(i, k)] = w[iw(i, kw)];
                }
            } else {
                if absakk >= alpha * colmax {
                    kp = k;
                } else {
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
                        lacgv(w, iw(imax + 1, kw - 1), k - imax);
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
                    let mut jmax = imax + iamax(w, iw(imax + 1, kw - 1), k - imax);
                    let mut rowmax = w[iw(jmax, kw - 1)].abs1();
                    if imax > 1 {
                        jmax = iamax(w, iw(1, kw - 1), imax - 1);
                        rowmax = rowmax.max(w[iw(jmax, kw - 1)].abs1());
                    }
                    let dimax = if herm {
                        re(w[iw(imax, kw - 1)]).abs1()
                    } else {
                        w[iw(imax, kw - 1)].abs1()
                    };
                    if absakk >= alpha * colmax * (colmax / rowmax) {
                        kp = k;
                    } else if dimax >= alpha * rowmax {
                        kp = imax;
                        for t in 0..k {
                            w[iw(1, kw) + t] = w[iw(1, kw - 1) + t];
                        }
                    } else {
                        kp = imax;
                        kstep = 2;
                    }
                }
                let kk = k + 1 - kstep;
                let kkw = (nbi + kk as i64 - ni) as usize;
                if kp != kk {
                    a[ia(kp, kp)] = if herm {
                        cr(re(a[ia(kk, kk)]))
                    } else {
                        a[ia(kk, kk)]
                    };
                    for t in 0..kk - 1 - kp {
                        a[ia(kp, kp + 1) + t * lda] = a[ia(kp + 1, kk) + t];
                    }
                    if herm {
                        for t in 0..kk - 1 - kp {
                            let p = ia(kp, kp + 1) + t * lda;
                            a[p] = a[p].conjugate();
                        }
                    }
                    if kp > 1 {
                        for t in 0..kp - 1 {
                            a[ia(1, kp) + t] = a[ia(1, kk) + t];
                        }
                    }
                    if k < n {
                        for t in 0..n - k {
                            a.swap(ia(kk, k + 1) + t * lda, ia(kp, k + 1) + t * lda);
                        }
                    }
                    for t in 0..n - kk + 1 {
                        w.swap(iw(kk, kkw) + t * ldw, iw(kp, kkw) + t * ldw);
                    }
                }
                if kstep == 1 {
                    for t in 0..k {
                        a[ia(1, k) + t] = w[iw(1, kw) + t];
                    }
                    if herm {
                        if k > 1 {
                            let r1 = one / re(a[ia(k, k)]);
                            for t in 0..k - 1 {
                                a[ia(1, k) + t] = a[ia(1, k) + t].scale_real(r1);
                            }
                            lacgv(w, iw(1, kw), k - 1);
                        }
                    } else {
                        let r1 = cone.fortran_div(a[ia(k, k)]);
                        for t in 0..k - 1 {
                            a[ia(1, k) + t] = r1 * a[ia(1, k) + t];
                        }
                    }
                } else {
                    if k > 2 {
                        let d21 = w[iw(k - 1, kw)];
                        if herm {
                            let d11 = w[iw(k, kw)].fortran_div(d21.conjugate());
                            let d22 = w[iw(k - 1, kw - 1)].fortran_div(d21);
                            let t = one / (re(d11 * d22) - one);
                            for j in 1..=k - 2 {
                                a[ia(j, k - 1)] = cr(t)
                                    * (d11 * w[iw(j, kw - 1)] - w[iw(j, kw)]).fortran_div(d21);
                                a[ia(j, k)] = cr(t)
                                    * (d22 * w[iw(j, kw)] - w[iw(j, kw - 1)])
                                        .fortran_div(d21.conjugate());
                            }
                        } else {
                            let d11 = w[iw(k, kw)].fortran_div(d21);
                            let d22 = w[iw(k - 1, kw - 1)].fortran_div(d21);
                            let t = cone.fortran_div(d11 * d22 - cone);
                            for j in 1..=k - 2 {
                                a[ia(j, k - 1)] =
                                    t * (d11 * w[iw(j, kw - 1)] - w[iw(j, kw)]).fortran_div(d21);
                                a[ia(j, k)] =
                                    t * (d22 * w[iw(j, kw)] - w[iw(j, kw - 1)]).fortran_div(d21);
                            }
                        }
                    }
                    a[ia(k - 1, k - 1)] = w[iw(k - 1, kw - 1)];
                    a[ia(k - 1, k)] = w[iw(k - 1, kw)];
                    a[ia(k, k)] = w[iw(k, kw)];
                    if herm {
                        lacgv(w, iw(1, kw), k - 1);
                        lacgv(w, iw(1, kw - 1), k - 2);
                    }
                }
            }
            let kpi = kp as i32;
            if kstep == 1 {
                ipiv[k - 1] = kpi;
            } else {
                ipiv[k - 1] = -kpi;
                ipiv[k - 2] = -kpi;
            }
            if k <= kstep {
                k = 0;
                break;
            }
            k -= kstep;
        }
        let kw = (nbi + k as i64 - ni) as usize;
        if k > 0 && n > k {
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
        let mut j = k + 1;
        loop {
            let jj = j;
            let mut jp = ipiv[j - 1];
            if jp < 0 {
                jp = -jp;
                j += 1;
            }
            j += 1;
            let jp = jp as usize;
            if jp != jj && j <= n {
                for t in 0..n - j + 1 {
                    a.swap(ia(jp, j) + t * lda, ia(jj, j) + t * lda);
                }
            }
            if j >= n {
                break;
            }
        }
        ((n - k) as i32, info)
    } else {
        let mut k = 1usize;
        loop {
            if (k >= nb && nb < n) || k > n {
                break;
            }
            let mut kstep = 1;
            if herm {
                w[iw(k, k)] = cr(re(a[ia(k, k)]));
                if k < n {
                    for t in 0..n - k {
                        w[iw(k + 1, k) + t] = a[ia(k + 1, k) + t];
                    }
                }
            } else {
                for t in 0..n - k + 1 {
                    w[iw(k, k) + t] = a[ia(k, k) + t];
                }
            }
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
            if herm {
                w[iw(k, k)] = cr(re(w[iw(k, k)]));
            }
            let absakk = if herm {
                re(w[iw(k, k)]).abs1()
            } else {
                w[iw(k, k)].abs1()
            };
            let mut imax = 0usize;
            let colmax;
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
                for i in k..=n {
                    a[ia(i, k)] = w[iw(i, k)];
                }
            } else {
                if absakk >= alpha * colmax {
                    kp = k;
                } else {
                    for t in 0..imax - k {
                        w[iw(k, k + 1) + t] = a[ia(imax, k) + t * lda];
                    }
                    if herm {
                        lacgv(w, iw(k, k + 1), imax - k);
                        w[iw(imax, k + 1)] = cr(re(a[ia(imax, imax)]));
                        if imax < n {
                            for t in 0..n - imax {
                                w[iw(imax + 1, k + 1) + t] = a[ia(imax + 1, imax) + t];
                            }
                        }
                    } else {
                        for t in 0..n - imax + 1 {
                            w[iw(imax, k + 1) + t] = a[ia(imax, imax) + t];
                        }
                    }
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
                    let mut jmax = k - 1 + iamax(w, iw(k, k + 1), imax - k);
                    let mut rowmax = w[iw(jmax, k + 1)].abs1();
                    if imax < n {
                        jmax = imax + iamax(w, iw(imax + 1, k + 1), n - imax);
                        rowmax = rowmax.max(w[iw(jmax, k + 1)].abs1());
                    }
                    let dimax = if herm {
                        re(w[iw(imax, k + 1)]).abs1()
                    } else {
                        w[iw(imax, k + 1)].abs1()
                    };
                    if absakk >= alpha * colmax * (colmax / rowmax) {
                        kp = k;
                    } else if dimax >= alpha * rowmax {
                        kp = imax;
                        for t in 0..n - k + 1 {
                            w[iw(k, k) + t] = w[iw(k, k + 1) + t];
                        }
                    } else {
                        kp = imax;
                        kstep = 2;
                    }
                }
                let kk = k + kstep - 1;
                if kp != kk {
                    a[ia(kp, kp)] = if herm {
                        cr(re(a[ia(kk, kk)]))
                    } else {
                        a[ia(kk, kk)]
                    };
                    for t in 0..kp - kk - 1 {
                        a[ia(kp, kk + 1) + t * lda] = a[ia(kk + 1, kk) + t];
                    }
                    if herm {
                        for t in 0..kp - kk - 1 {
                            let p = ia(kp, kk + 1) + t * lda;
                            a[p] = a[p].conjugate();
                        }
                    }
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
                    for t in 0..kk {
                        w.swap(iw(kk, 1) + t * ldw, iw(kp, 1) + t * ldw);
                    }
                }
                if kstep == 1 {
                    for t in 0..n - k + 1 {
                        a[ia(k, k) + t] = w[iw(k, k) + t];
                    }
                    if k < n {
                        if herm {
                            let r1 = one / re(a[ia(k, k)]);
                            for t in 0..n - k {
                                a[ia(k + 1, k) + t] = a[ia(k + 1, k) + t].scale_real(r1);
                            }
                            lacgv(w, iw(k + 1, k), n - k);
                        } else {
                            let r1 = cone.fortran_div(a[ia(k, k)]);
                            for t in 0..n - k {
                                a[ia(k + 1, k) + t] = r1 * a[ia(k + 1, k) + t];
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
                                    * (d11 * w[iw(j, k)] - w[iw(j, k + 1)])
                                        .fortran_div(d21.conjugate());
                                a[ia(j, k + 1)] =
                                    cr(t) * (d22 * w[iw(j, k + 1)] - w[iw(j, k)]).fortran_div(d21);
                            }
                        } else {
                            let d11 = w[iw(k + 1, k + 1)].fortran_div(d21);
                            let d22 = w[iw(k, k)].fortran_div(d21);
                            let t = cone.fortran_div(d11 * d22 - cone);
                            for j in k + 2..=n {
                                a[ia(j, k)] =
                                    t * (d11 * w[iw(j, k)] - w[iw(j, k + 1)]).fortran_div(d21);
                                a[ia(j, k + 1)] =
                                    t * (d22 * w[iw(j, k + 1)] - w[iw(j, k)]).fortran_div(d21);
                            }
                        }
                    }
                    a[ia(k, k)] = w[iw(k, k)];
                    a[ia(k + 1, k)] = w[iw(k + 1, k)];
                    a[ia(k + 1, k + 1)] = w[iw(k + 1, k + 1)];
                    if herm {
                        lacgv(w, iw(k + 1, k), n - k);
                        lacgv(w, iw(k + 2, k + 1), n - k - 1);
                    }
                }
            }
            let kpi = kp as i32;
            if kstep == 1 {
                ipiv[k - 1] = kpi;
            } else {
                ipiv[k - 1] = -kpi;
                ipiv[k] = -kpi;
            }
            k += kstep;
        }
        if k > 1 {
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
        let mut j = k as i64 - 1;
        loop {
            let jj = j;
            let mut jp = ipiv[j as usize - 1];
            if jp < 0 {
                jp = -jp;
                j -= 1;
            }
            j -= 1;
            let jp = jp as usize;
            if jp as i64 != jj && j >= 1 {
                for t in 0..j as usize {
                    a.swap(ia(jp, 1) + t * lda, ia(jj as usize, 1) + t * lda);
                }
            }
            if j <= 1 {
                break;
            }
        }
        (k as i32 - 1, info)
    }
}
