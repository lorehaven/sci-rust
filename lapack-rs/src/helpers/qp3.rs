//! Element-type glue for the pivoted-QR routines (`laqp2`, `laqps`, `geqp3`):
//! the per-precision BLAS/LAPACK kernels they call, and the blocked kernels
//! themselves on flat slices.

#![allow(
    clippy::assign_op_pattern,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::missing_const_for_fn,
    clippy::needless_range_loop,
    clippy::range_plus_one,
    clippy::redundant_pub_crate,
    clippy::similar_names,
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    unused_assignments
)]

use fortran_array::prelude::*;
use num_core::Float;
use num_core::ToPrimitive;
use num_core::complex::Complex;

use crate::blas::gemm::gemm;
use crate::blas::gemv::gemv;
use crate::error::Result;
use crate::geqrf::{cgeqrf, dgeqrf, sgeqrf, zgeqrf};
use crate::helpers::blocks::{blk, put_block, vector, vget, vput};
use crate::helpers::jacobi::Ops;
use crate::helpers::sum_squares::SumSqScale;
use crate::larf1f::{clarf1f, dlarf1f, slarf1f, zlarf1f};
use crate::larfg::{clarfg, dlarfg, slarfg, zlarfg};
use crate::options::{Side, Trans};
use crate::ormqr::{cunmqr, dormqr, sormqr, zunmqr};

/// One of the four element types the pivoted-QR family is instantiated for.
pub(crate) trait Qp3: Scalar + Number {
    /// `true` for the complex types (workspace layout and conjugations differ).
    const COMPLEX: bool;
    /// The LAPACK type prefix.
    const PFX: char;
    /// Name of the QR-multiply routine (`DORMQR` / `ZUNMQR`) for `ilaenv`.
    const ORMQR: &'static str;
    /// `DNRM2` / `DZNRM2` of a dense vector.
    fn nrm2(x: &[Self]) -> Self::Real;
    /// `xLARFG(n, alpha, x, 1, tau)` with `x` of length `n - 1`.
    fn larfg(n: i32, alpha: &mut Self, x: &mut [Self], tau: &mut Self);
    /// `xLARF1F('Left', m, n, v, 1, tau, C, ldc, work)`.
    fn larf1f_left(
        m: i32,
        n: i32,
        v: &FortranArray<Self>,
        tau: Self,
        c: &mut FortranArray<Self>,
        ldc: i32,
        work: &mut FortranArray<Self>,
    ) -> Result<()>;
    fn geqrf(
        m: i32,
        n: i32,
        a: &mut FortranArray<Self>,
        lda: i32,
        tau: &mut FortranArray<Self>,
        work: &mut FortranArray<Self>,
    ) -> Result<()>;
    /// `xORMQR / xUNMQR('Left', 'Transpose' or 'Conjugate transpose', ...)`.
    fn ormqr_left_t(
        m: i32,
        n: i32,
        k: i32,
        a: &FortranArray<Self>,
        lda: i32,
        tau: &FortranArray<Self>,
        c: &mut FortranArray<Self>,
        ldc: i32,
        work: &mut FortranArray<Self>,
    ) -> Result<()>;
    /// The transposition used by `laqps` (`T` for real, `C` for complex).
    fn tr() -> Trans;
    /// Real workspace read from a real-typed array (real types only).
    fn load_real(src: &[Self]) -> Vec<Self::Real>;
    /// Real workspace written to a real-typed array (real types only).
    fn store_real(dst: &mut [Self], src: &[Self::Real]);
    /// An integer as an element (`WORK(1) = IWS`).
    fn from_int(i: i32) -> Self;
}

macro_rules! impl_qp3 {
    ($t:ty, $r:ty, $complex:expr, $pfx:expr, $ormqr:expr, $nrm2:path, $larfg:path, $larf1f:path,
     $geqrf:path, $unmqr:path, $tr:expr, $real:expr) => {
        impl Qp3 for $t {
            const COMPLEX: bool = $complex;
            const PFX: char = $pfx;
            const ORMQR: &'static str = $ormqr;
            fn nrm2(x: &[Self]) -> $r {
                let v = vector(x);
                $nrm2(x.len() as i32, &v, 1)
            }
            fn larfg(n: i32, alpha: &mut Self, x: &mut [Self], tau: &mut Self) {
                let mut xv = vector(x);
                $larfg(n, alpha, &mut xv, 1, tau);
                let len = x.len();
                x.copy_from_slice(&xv.get_data()[..len]);
            }
            fn larf1f_left(
                m: i32,
                n: i32,
                v: &FortranArray<Self>,
                tau: Self,
                c: &mut FortranArray<Self>,
                ldc: i32,
                work: &mut FortranArray<Self>,
            ) -> Result<()> {
                $larf1f(Side::Left, m, n, v, 1, tau, c, ldc, work)
            }
            fn geqrf(
                m: i32,
                n: i32,
                a: &mut FortranArray<Self>,
                lda: i32,
                tau: &mut FortranArray<Self>,
                work: &mut FortranArray<Self>,
            ) -> Result<()> {
                $geqrf(m, n, a, lda, tau, work)
            }
            fn ormqr_left_t(
                m: i32,
                n: i32,
                k: i32,
                a: &FortranArray<Self>,
                lda: i32,
                tau: &FortranArray<Self>,
                c: &mut FortranArray<Self>,
                ldc: i32,
                work: &mut FortranArray<Self>,
            ) -> Result<()> {
                $unmqr(Side::Left, $tr, m, n, k, a, lda, tau, c, ldc, work)
            }
            fn tr() -> Trans {
                $tr
            }
            fn load_real(src: &[Self]) -> Vec<$r> {
                if $real {
                    src.iter().map(|x| x.real_part()).collect()
                } else {
                    Vec::new()
                }
            }
            fn store_real(dst: &mut [Self], src: &[$r]) {
                if $real {
                    for (d, s) in dst.iter_mut().zip(src) {
                        *d = Self::from_real(*s);
                    }
                }
            }
            fn from_int(i: i32) -> Self {
                Self::from_real(<$r as num_core::NumCast>::from(i).unwrap())
            }
        }
    };
}

impl_qp3!(
    f32,
    f32,
    false,
    'S',
    "SORMQR",
    crate::blas::nrm2::snrm2,
    slarfg,
    slarf1f,
    sgeqrf,
    sormqr,
    Trans::Transpose,
    true
);
impl_qp3!(
    f64,
    f64,
    false,
    'D',
    "DORMQR",
    crate::blas::nrm2::dnrm2,
    dlarfg,
    dlarf1f,
    dgeqrf,
    dormqr,
    Trans::Transpose,
    true
);
impl_qp3!(
    Complex<f32>,
    f32,
    true,
    'C',
    "CUNMQR",
    crate::blas::nrm2::scnrm2,
    clarfg,
    clarf1f,
    cgeqrf,
    cunmqr,
    Trans::ConjugateTranspose,
    false
);
impl_qp3!(
    Complex<f64>,
    f64,
    true,
    'Z',
    "ZUNMQR",
    crate::blas::nrm2::dznrm2,
    zlarfg,
    zlarf1f,
    zgeqrf,
    zunmqr,
    Trans::ConjugateTranspose,
    false
);

fn idamax_slice<R: RealScalar + SumSqScale>(x: &[R]) -> usize {
    let v = vector(x);
    crate::blas::iamax::iamax_real(x.len() as i32, &v, 1) as usize
}

/// `GEMV(trans, m, n, alpha, A(aoff), lda, x, incx, beta, y, incy)` on flat
/// storage; `x` and `y` may live in the same slice as `A` (copied out).
fn gemv_s<T: Qp3>(
    trans: Trans,
    m: usize,
    n: usize,
    alpha: T,
    a: &[T],
    aoff: usize,
    lda: usize,
    x: &[T],
    xoff: usize,
    incx: usize,
    beta: T,
    y: &mut [T],
    yoff: usize,
    incy: usize,
) {
    let (am, ld) = blk(a, aoff, lda, m, n);
    let (xl, yl) = if trans == Trans::NoTranspose {
        (n, m)
    } else {
        (m, n)
    };
    let xv = vget(x, xoff, incx, xl);
    let mut yv = vget(y, yoff, incy, yl);
    let _ = gemv(
        trans, m as i32, n as i32, alpha, &am, ld, &xv, 1, beta, &mut yv, 1,
    );
    vput(y, yoff, incy, yl, &yv);
}

/// Unblocked pivoted QR of the trailing `m - offset` rows (`xLAQP2`).
pub(crate) fn laqp2<T: Qp3>(
    m: i32,
    n: i32,
    offset: i32,
    a: &mut [T],
    lda: i32,
    jpvt: &mut [i32],
    tau: &mut [T],
    vn1: &mut [T::Real],
    vn2: &mut [T::Real],
    work: &mut [T],
    tol3z: T::Real,
) where
    T::Real: Ops,
{
    let (zero, one) = (
        <T::Real as num_core::Zero>::zero(),
        <T::Real as num_core::One>::one(),
    );
    let (mu, nu, ld) = (m as usize, n as usize, lda as usize);
    let at = |r: usize, c: usize| (r - 1) + (c - 1) * ld;
    let mn = (m - offset).min(n);
    for i in 1..=mn {
        let offpi = offset + i;
        let iu = i as usize;
        let pvt = (iu - 1) + idamax_slice(&vn1[iu - 1..nu]);
        if pvt != iu {
            for r in 0..mu {
                a.swap(at(1, pvt) + r, at(1, iu) + r);
            }
            jpvt.swap(pvt - 1, iu - 1);
            vn1[pvt - 1] = vn1[iu - 1];
            vn2[pvt - 1] = vn2[iu - 1];
        }
        let op = offpi as usize;
        let mut alpha = a[at(op, iu)];
        let mut taui = T::zero();
        if offpi < m {
            let (s, e) = (at(op + 1, iu), at(mu, iu) + 1);
            T::larfg(m - offpi + 1, &mut alpha, &mut a[s..e], &mut taui);
        } else {
            T::larfg(1, &mut alpha, &mut [], &mut taui);
        }
        a[at(op, iu)] = alpha;
        tau[iu - 1] = taui;
        if i < n {
            let len = mu - op + 1;
            let v = vget(a, at(op, iu), 1, len);
            let (mut c, ldc) = blk(a, at(op, iu + 1), ld, len, nu - iu);
            let mut w = vget(work, 0, 1, nu - iu);
            let tcoef = if T::COMPLEX { taui.conjugate() } else { taui };
            let _ = T::larf1f_left(len as i32, (nu - iu) as i32, &v, tcoef, &mut c, ldc, &mut w);
            put_block(a, at(op, iu + 1), ld, len, nu - iu, &c);
            vput(work, 0, 1, nu - iu, &w);
            let _ = ldc;
        }
        for j in (iu + 1)..=nu {
            if vn1[j - 1] != zero {
                let x = a[at(op, j)].modulus() / vn1[j - 1];
                let mut temp = one - x * x;
                temp = temp.max(zero);
                let r = vn1[j - 1] / vn2[j - 1];
                let temp2 = temp * (r * r);
                if temp2 <= tol3z {
                    if offpi < m {
                        let len = mu - op;
                        let nrm = T::nrm2(&a[at(op + 1, j)..at(op + 1, j) + len]);
                        vn1[j - 1] = nrm;
                        vn2[j - 1] = nrm;
                    } else {
                        vn1[j - 1] = zero;
                        vn2[j - 1] = zero;
                    }
                } else {
                    vn1[j - 1] = vn1[j - 1] * temp.sqrt();
                }
            }
        }
    }
}

/// Blocked panel of the pivoted QR (`xLAQPS`); returns `kb`.
pub(crate) fn laqps<T: Qp3>(
    m: i32,
    n: i32,
    offset: i32,
    nb: i32,
    a: &mut [T],
    lda: i32,
    jpvt: &mut [i32],
    tau: &mut [T],
    vn1: &mut [T::Real],
    vn2: &mut [T::Real],
    auxv: &mut [T],
    f: &mut [T],
    ldf: i32,
    tol3z: T::Real,
) -> i32
where
    T::Real: Ops,
{
    let (zero, one) = (
        <T::Real as num_core::Zero>::zero(),
        <T::Real as num_core::One>::one(),
    );
    let (tzero, tone) = (T::zero(), T::one());
    let (mu, nu, ld, ldfu) = (m as usize, n as usize, lda as usize, ldf as usize);
    let at = |r: usize, c: usize| (r - 1) + (c - 1) * ld;
    let ft = |r: usize, c: usize| (r - 1) + (c - 1) * ldfu;
    let neg = |z: T| z.scale_real(-one);
    let lastrk = m.min(n + offset);
    let mut lsticc = 0usize;
    let mut k = 0usize;
    while (k as i32) < nb && lsticc == 0 {
        k += 1;
        let rk = offset as usize + k;
        let pvt = (k - 1) + idamax_slice(&vn1[k - 1..nu]);
        if pvt != k {
            for r in 0..mu {
                a.swap(at(1, pvt) + r, at(1, k) + r);
            }
            for j in 0..(k - 1) {
                f.swap(ft(pvt, 1) + j * ldfu, ft(k, 1) + j * ldfu);
            }
            jpvt.swap(pvt - 1, k - 1);
            vn1[pvt - 1] = vn1[k - 1];
            vn2[pvt - 1] = vn2[k - 1];
        }
        if k > 1 {
            if T::COMPLEX {
                for j in 1..k {
                    f[ft(k, j)] = f[ft(k, j)].conjugate();
                }
            }
            // A(RK:M,K) -= A(RK:M,1:K-1) * F(K,1:K-1)ᵀ  (F row has stride LDF)
            let fk: Vec<T> = (1..k).map(|j| f[ft(k, j)]).collect();
            let acopy = blk(a, at(rk, 1), ld, mu - rk + 1, k - 1).0;
            let mut yv = vget(a, at(rk, k), 1, mu - rk + 1);
            let fv = vector(&fk);
            let _ = gemv(
                Trans::NoTranspose,
                (mu - rk + 1) as i32,
                (k - 1) as i32,
                neg(tone),
                &acopy,
                (mu - rk + 1).max(1) as i32,
                &fv,
                1,
                tone,
                &mut yv,
                1,
            );
            vput(a, at(rk, k), 1, mu - rk + 1, &yv);
            if T::COMPLEX {
                for j in 1..k {
                    f[ft(k, j)] = f[ft(k, j)].conjugate();
                }
            }
        }
        let mut alpha = a[at(rk, k)];
        let mut tk = T::zero();
        if (rk as i32) < m {
            let (s, e) = (at(rk + 1, k), at(mu, k) + 1);
            T::larfg(m - rk as i32 + 1, &mut alpha, &mut a[s..e], &mut tk);
        } else {
            T::larfg(1, &mut alpha, &mut [], &mut tk);
        }
        a[at(rk, k)] = alpha;
        tau[k - 1] = tk;
        let akk = a[at(rk, k)];
        a[at(rk, k)] = tone;
        if k < nu {
            // F(K+1:N,K) = TAU(K) * A(RK:M,K+1:N)ᴴ * A(RK:M,K)
            let x: Vec<T> = (0..mu - rk + 1).map(|i| a[at(rk + i, k)]).collect();
            gemv_s(
                T::tr(),
                mu - rk + 1,
                nu - k,
                tk,
                a,
                at(rk, k + 1),
                ld,
                &x,
                0,
                1,
                tzero,
                f,
                ft(k + 1, k),
                1,
            );
        }
        for j in 1..=k {
            f[ft(j, k)] = tzero;
        }
        if k > 1 {
            let x: Vec<T> = (0..mu - rk + 1).map(|i| a[at(rk + i, k)]).collect();
            gemv_s(
                T::tr(),
                mu - rk + 1,
                k - 1,
                neg(tk),
                a,
                at(rk, 1),
                ld,
                &x,
                0,
                1,
                tzero,
                auxv,
                0,
                1,
            );
            let aux: Vec<T> = auxv[..k - 1].to_vec();
            let fcopy: Vec<T> = f.to_vec();
            gemv_s(
                Trans::NoTranspose,
                nu,
                k - 1,
                tone,
                &fcopy,
                ft(1, 1),
                ldfu,
                &aux,
                0,
                1,
                tone,
                f,
                ft(1, k),
                1,
            );
        }
        if k < nu {
            if T::COMPLEX {
                // GEMM('N','C', 1, N-K, K, -CONE, A(RK,1), LDA, F(K+1,1), LDF, CONE, A(RK,K+1), LDA)
                let (am, lda_b) = blk(a, at(rk, 1), ld, 1, k);
                let (fm, ldf_b) = blk(f, ft(k + 1, 1), ldfu, nu - k, k);
                let (mut cm, ldc_b) = blk(a, at(rk, k + 1), ld, 1, nu - k);
                let _ = gemm(
                    Trans::NoTranspose,
                    Trans::ConjugateTranspose,
                    1,
                    (nu - k) as i32,
                    k as i32,
                    neg(tone),
                    &am,
                    lda_b,
                    &fm,
                    ldf_b,
                    tone,
                    &mut cm,
                    ldc_b,
                );
                put_block(a, at(rk, k + 1), ld, 1, nu - k, &cm);
            } else {
                // A(RK,K+1:N) -= F(K+1:N,1:K) * A(RK,1:K)ᵀ  (row vectors, stride LDA)
                let x: Vec<T> = (1..=k).map(|j| a[at(rk, j)]).collect();
                let (fm, ldf_b) = blk(f, ft(k + 1, 1), ldfu, nu - k, k);
                let xv = vector(&x);
                let mut yv = vget(a, at(rk, k + 1), ld, nu - k);
                let _ = gemv(
                    Trans::NoTranspose,
                    (nu - k) as i32,
                    k as i32,
                    neg(tone),
                    &fm,
                    ldf_b,
                    &xv,
                    1,
                    tone,
                    &mut yv,
                    1,
                );
                vput(a, at(rk, k + 1), ld, nu - k, &yv);
            }
        }
        if (rk as i32) < lastrk {
            for j in (k + 1)..=nu {
                if vn1[j - 1] != zero {
                    let mut temp = a[at(rk, j)].modulus() / vn1[j - 1];
                    temp = zero.max((one + temp) * (one - temp));
                    let r = vn1[j - 1] / vn2[j - 1];
                    let temp2 = temp * (r * r);
                    if temp2 <= tol3z {
                        vn2[j - 1] = <T::Real as num_core::NumCast>::from(lsticc).unwrap();
                        lsticc = j;
                    } else {
                        vn1[j - 1] = vn1[j - 1] * temp.sqrt();
                    }
                }
            }
        }
        a[at(rk, k)] = akk;
    }
    let kb = k;
    let rk = offset as usize + kb;
    if (kb as i32) < n.min(m - offset) {
        let (am, lda_b) = blk(a, at(rk + 1, 1), ld, mu - rk, kb);
        let (fm, ldf_b) = blk(f, ft(kb + 1, 1), ldfu, nu - kb, kb);
        let (mut cm, ldc_b) = blk(a, at(rk + 1, kb + 1), ld, mu - rk, nu - kb);
        let _ = gemm(
            Trans::NoTranspose,
            T::tr(),
            (mu - rk) as i32,
            (nu - kb) as i32,
            kb as i32,
            neg(tone),
            &am,
            lda_b,
            &fm,
            ldf_b,
            tone,
            &mut cm,
            ldc_b,
        );
        put_block(a, at(rk + 1, kb + 1), ld, mu - rk, nu - kb, &cm);
    }
    while lsticc > 0 {
        let itemp = vn2[lsticc - 1].round().to_usize().unwrap();
        let nrm = T::nrm2(&a[at(rk + 1, lsticc)..at(rk + 1, lsticc) + (mu - rk)]);
        vn1[lsticc - 1] = nrm;
        vn2[lsticc - 1] = nrm;
        lsticc = itemp;
    }
    kb as i32
}
