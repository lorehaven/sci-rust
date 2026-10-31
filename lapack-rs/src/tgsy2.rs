//! Solves the generalized Sylvester equation for a small quasi-triangular
//! block pair (`tgsy2`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `tgsy2` solves `A·R − L·B = scale·C`, `D·R − L·E = scale·F` (or the
//! transposed system) for `(R, L)`, where `(A, D)` is `m`-by-`m` and `(B, E)`
//! is `n`-by-`n`, both in generalized (real) Schur form, by solving the small
//! systems for each 1x1 / 2x2 block pair with `getc2` / `gesc2` (or `latdf`).
//!
//! # Arguments
//! - `trans`: `NoTranspose` or `Transpose`.
//! - `ijob`: `0` solve only; `1`/`2` also accumulate a Dif estimate via
//!   [`crate::latdf`].
//! - `m`, `n`, `a`, `b`, `c`, `d`, `e`, `f` and their leading dimensions.
//! - `scale`, `rdsum`, `rdscal`: Output scale and Dif-estimate state.
//! - `iwork`: At least `m + n + 2` entries; `pq` returns the number of
//!   subsystems solved.
//!
//! # Errors
//! Validates `trans` (1), `ijob` (2), `m` (3), `n` (4), `lda` (6), `ldb` (8),
//! `ldc` (10), `ldd` (12), `lde` (14), `ldf` (16) and `iwork` (20).
//!
//! # Returns
//! `Ok(0)` or the last positive `info` of `getc2` (a perturbed pivot).

#![allow(
    clippy::collapsible_if,
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::type_complexity,
    clippy::items_after_statements,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::needless_range_loop,
    clippy::suboptimal_flops,
    clippy::float_cmp,
    clippy::cognitive_complexity,
    clippy::manual_memcpy,
    clippy::range_plus_one,
    clippy::needless_late_init,
    clippy::branches_sharing_code,
    unused_assignments,
    unused_mut,
    unused_variables,
    clippy::assign_op_pattern,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::if_not_else,
    clippy::ptr_arg,
    clippy::unnecessary_cast
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::gemm::{dgemm, sgemm};
use crate::error::{LapackError, Result};
use crate::gesc2::{cgesc2, dgesc2, sgesc2, zgesc2};
use crate::getc2::{cgetc2, dgetc2, sgetc2, zgetc2};
use crate::helpers::blocks::{block, put_block};
use crate::latdf::{clatdf, dlatdf, slatdf, zlatdf};
use crate::options::Trans;

type Getc2<R> =
    fn(i32, &mut FortranArray<R>, i32, &mut FortranArray<i32>, &mut FortranArray<i32>) -> i32;
type Gesc2<R> = fn(
    i32,
    &FortranArray<R>,
    i32,
    &mut FortranArray<R>,
    &FortranArray<i32>,
    &FortranArray<i32>,
) -> R;
type Latdf<R> = fn(
    i32,
    i32,
    &FortranArray<R>,
    i32,
    &mut FortranArray<R>,
    &mut R,
    &mut R,
    &FortranArray<i32>,
    &FortranArray<i32>,
);
type Gemm<R> = fn(
    Trans,
    Trans,
    i32,
    i32,
    i32,
    R,
    &FortranArray<R>,
    i32,
    &FortranArray<R>,
    i32,
    R,
    &mut FortranArray<R>,
    i32,
) -> Result<()>;

macro_rules! tgsy2_real_wrapper {
    ($(#[$doc:meta])* $name:ident, $r:ty, $getc2:ident, $gesc2:ident, $latdf:ident, $gemm:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            trans: Trans, ijob: i32, m: i32, n: i32, a: &FortranArray<$r>, lda: i32, b: &FortranArray<$r>, ldb: i32,
            c: &mut FortranArray<$r>, ldc: i32, d: &FortranArray<$r>, ldd: i32, e: &FortranArray<$r>, lde: i32,
            f: &mut FortranArray<$r>, ldf: i32, scale: &mut $r, rdsum: &mut $r, rdscal: &mut $r,
            iwork: &mut FortranArray<i32>, pq: &mut i32,
        ) -> Result<i32> {
            tgsy2_real::<$r>(
                trans, ijob, m, n, a, lda, b, ldb, c, ldc, d, ldd, e, lde, f, ldf, scale, rdsum, rdscal, iwork, pq,
                $getc2, $gesc2, $latdf, $gemm,
            )
        }
    };
}

tgsy2_real_wrapper!(
    /// Real Single Precision implementation of tgsy2
    stgsy2,
    f32,
    sgetc2,
    sgesc2,
    slatdf,
    sgemm
);
tgsy2_real_wrapper!(
    /// Real Double Precision implementation of tgsy2
    dtgsy2,
    f64,
    dgetc2,
    dgesc2,
    dlatdf,
    dgemm
);

/// `DAXPY(n, alpha, x(xo..), incx, y(yo..), incy)` (returns early for `alpha == 0`).
fn axpy<R: RealScalar>(
    n: usize,
    alpha: R,
    x: &[R],
    xo: usize,
    incx: usize,
    y: &mut [R],
    yo: usize,
    incy: usize,
) {
    if n == 0 || alpha == R::zero() {
        return;
    }
    for k in 0..n {
        y[yo + k * incy] = y[yo + k * incy] + alpha * x[xo + k * incx];
    }
}

/// `DGER(m, n, alpha, x, incx, y, incy, A(ao..), lda)`.
#[allow(clippy::too_many_arguments)]
fn ger<R: RealScalar>(
    m: usize,
    n: usize,
    alpha: R,
    x: &[R],
    xo: usize,
    incx: usize,
    y: &[R],
    yo: usize,
    incy: usize,
    a: &mut [R],
    ao: usize,
    lda: usize,
) {
    if m == 0 || n == 0 || alpha == R::zero() {
        return;
    }
    for j in 0..n {
        let yj = y[yo + j * incy];
        if yj != R::zero() {
            let temp = alpha * yj;
            for i in 0..m {
                a[ao + i + j * lda] = a[ao + i + j * lda] + x[xo + i * incx] * temp;
            }
        }
    }
}

/// `DGEMV('N', m, n, alpha, A, lda, x, 1, ONE, y, 1)`.
#[allow(clippy::too_many_arguments)]
fn gemv_n<R: RealScalar>(
    m: usize,
    n: usize,
    alpha: R,
    a: &[R],
    ao: usize,
    lda: usize,
    x: &[R],
    y: &mut [R],
    yo: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    for j in 0..n {
        let temp = alpha * x[j];
        for i in 0..m {
            y[yo + i] = y[yo + i] + temp * a[ao + i + j * lda];
        }
    }
}

/// `DGEMV('T', m, n, alpha, A, lda, x, 1, ONE, y, 1)`.
#[allow(clippy::too_many_arguments)]
fn gemv_t<R: RealScalar>(
    m: usize,
    n: usize,
    alpha: R,
    a: &[R],
    ao: usize,
    lda: usize,
    x: &[R],
    y: &mut [R],
    yo: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    for j in 0..n {
        let mut temp = R::zero();
        for i in 0..m {
            temp = temp + a[ao + i + j * lda] * x[i];
        }
        y[yo + j] = y[yo + j] + alpha * temp;
    }
}

/// `xGEMM` on windows of (possibly the same) slices.
#[allow(clippy::too_many_arguments)]
fn gemm_w<R: RealScalar>(
    gemm: Gemm<R>,
    ta: Trans,
    tb: Trans,
    m: usize,
    n: usize,
    k: usize,
    alpha: R,
    a: &[R],
    ao: usize,
    lda: usize,
    b: &[R],
    bo: usize,
    ldb: usize,
    c: &mut [R],
    co: usize,
    ldc: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    let (ar, ac) = if ta == Trans::NoTranspose {
        (m, k)
    } else {
        (k, m)
    };
    let (br, bc) = if tb == Trans::NoTranspose {
        (k, n)
    } else {
        (n, k)
    };
    let am = block(a, ao, lda, ar, ac);
    let bm = block(b, bo, ldb, br, bc);
    let mut cm = block(c, co, ldc, m, n);
    let _ = gemm(
        ta,
        tb,
        m as i32,
        n as i32,
        k as i32,
        alpha,
        &am,
        ar.max(1) as i32,
        &bm,
        br.max(1) as i32,
        R::one(),
        &mut cm,
        m.max(1) as i32,
    );
    put_block(c, co, ldc, m, n, &cm);
}

#[allow(clippy::too_many_arguments)]
fn tgsy2_real<R: RealScalar>(
    trans: Trans,
    ijob: i32,
    m: i32,
    n: i32,
    a: &FortranArray<R>,
    lda: i32,
    b: &FortranArray<R>,
    ldb: i32,
    c: &mut FortranArray<R>,
    ldc: i32,
    d: &FortranArray<R>,
    ldd: i32,
    e: &FortranArray<R>,
    lde: i32,
    f: &mut FortranArray<R>,
    ldf: i32,
    scale: &mut R,
    rdsum: &mut R,
    rdscal: &mut R,
    iwork: &mut FortranArray<i32>,
    pq: &mut i32,
    getc2: Getc2<R>,
    gesc2: Gesc2<R>,
    latdf: Latdf<R>,
    gemm: Gemm<R>,
) -> Result<i32> {
    let notran = trans == Trans::NoTranspose;
    let bad = |p, r| Err(LapackError::invalid_argument(p, r));
    if !notran && trans != Trans::Transpose {
        return bad(1, "TRANS must be N or T");
    } else if notran && !(0..=2).contains(&ijob) {
        return bad(2, "IJOB must be 0, 1 or 2");
    } else if m <= 0 {
        return bad(3, "M must be positive");
    } else if n <= 0 {
        return bad(4, "N must be positive");
    } else if lda < 1.max(m) {
        return bad(6, "LDA must be at least max(1, M)");
    } else if ldb < 1.max(n) {
        return bad(8, "LDB must be at least max(1, N)");
    } else if ldc < 1.max(m) {
        return bad(10, "LDC must be at least max(1, M)");
    } else if ldd < 1.max(m) {
        return bad(12, "LDD must be at least max(1, M)");
    } else if lde < 1.max(n) {
        return bad(14, "LDE must be at least max(1, N)");
    } else if ldf < 1.max(m) {
        return bad(16, "LDF must be at least max(1, M)");
    } else if (iwork.get_data().len() as i32) < m + n + 2 {
        return bad(20, "IWORK must have at least M + N + 2 entries");
    }
    let (zero, one) = (R::zero(), R::one());
    let (mu, nu) = (m as usize, n as usize);
    let (lda_u, ldb_u, ldc_u, ldd_u, lde_u, ldf_u) = (
        lda as usize,
        ldb as usize,
        ldc as usize,
        ldd as usize,
        lde as usize,
        ldf as usize,
    );
    let (ad, bd, dd, ed) = (a.get_data(), b.get_data(), d.get_data(), e.get_data());
    let (cd, fd) = (c.get_data_mut(), f.get_data_mut());
    let ia = |i: usize, j: usize| (i - 1) + (j - 1) * lda_u;
    let ib = |i: usize, j: usize| (i - 1) + (j - 1) * ldb_u;
    let ic = |i: usize, j: usize| (i - 1) + (j - 1) * ldc_u;
    let id = |i: usize, j: usize| (i - 1) + (j - 1) * ldd_u;
    let ie_ = |i: usize, j: usize| (i - 1) + (j - 1) * lde_u;
    let iff = |i: usize, j: usize| (i - 1) + (j - 1) * ldf_u;
    let iw = iwork.get_data_mut();
    let mut info = 0;
    // blocks of A (rows) and B (columns)
    let mut p = 0usize;
    let mut i = 1usize;
    loop {
        if i > mu {
            break;
        }
        p += 1;
        iw[p - 1] = i as i32;
        if i == mu {
            break;
        }
        if ad[ia(i + 1, i)] != zero {
            i += 2;
        } else {
            i += 1;
        }
    }
    iw[p] = m + 1;
    let mut q = p + 1;
    let mut j = 1usize;
    loop {
        if j > nu {
            break;
        }
        q += 1;
        iw[q - 1] = j as i32;
        if j == nu {
            break;
        }
        if bd[ib(j + 1, j)] != zero {
            j += 2;
        } else {
            j += 1;
        }
    }
    iw[q] = n + 1;
    *pq = (p * (q - p - 1)) as i32;
    let ldz = 8usize;
    let mut z = FortranArray::new(&[zero; 64], &[8, 8]);
    let mut ipiv = FortranArray::new(&[0i32; 8], &[8]);
    let mut jpiv = FortranArray::new(&[0i32; 8], &[8]);
    let mut rhs = [zero; 8];
    let zi = |r: usize, c: usize| (r - 1) + (c - 1) * ldz;
    // scale all of C and F by `scaloc`
    macro_rules! rescale {
        ($scaloc:expr) => {{
            for k in 1..=nu {
                for r in 1..=mu {
                    cd[ic(r, k)] = $scaloc * cd[ic(r, k)];
                }
                for r in 1..=mu {
                    fd[iff(r, k)] = $scaloc * fd[iff(r, k)];
                }
            }
            *scale = *scale * $scaloc;
        }};
    }
    // factor Z (zdim) and solve (or estimate) for the RHS held in `rhs`
    macro_rules! solve {
        ($zdim:expr, $job0:expr) => {{
            let ierr = getc2($zdim as i32, &mut z, 8, &mut ipiv, &mut jpiv);
            if ierr > 0 {
                info = ierr;
            }
            if $job0 {
                let mut rv = FortranArray::new(&rhs, &[8]);
                let scaloc = gesc2($zdim as i32, &z, 8, &mut rv, &ipiv, &jpiv);
                rhs.copy_from_slice(rv.get_data());
                if scaloc != one {
                    rescale!(scaloc);
                }
            } else {
                let mut rv = FortranArray::new(&rhs, &[8]);
                latdf(
                    ijob,
                    $zdim as i32,
                    &z,
                    8,
                    &mut rv,
                    rdsum,
                    rdscal,
                    &ipiv,
                    &jpiv,
                );
                rhs.copy_from_slice(rv.get_data());
            }
        }};
    }
    *scale = one;
    if notran {
        for j in p + 2..=q {
            let js = iw[j - 1] as usize;
            let jsp1 = js + 1;
            let je = (iw[j] - 1) as usize;
            let nb = je - js + 1;
            for i in (1..=p).rev() {
                let is = iw[i - 1] as usize;
                let isp1 = is + 1;
                let ie = (iw[i] - 1) as usize;
                let mb = ie - is + 1;
                let zdim = mb * nb * 2;
                if mb == 1 && nb == 1 {
                    {
                        let zd = z.get_data_mut();
                        zd[zi(1, 1)] = ad[ia(is, is)];
                        zd[zi(2, 1)] = dd[id(is, is)];
                        zd[zi(1, 2)] = -bd[ib(js, js)];
                        zd[zi(2, 2)] = -ed[ie_(js, js)];
                    }
                    rhs[0] = cd[ic(is, js)];
                    rhs[1] = fd[iff(is, js)];
                    solve!(zdim, ijob == 0);
                    cd[ic(is, js)] = rhs[0];
                    fd[iff(is, js)] = rhs[1];
                    if i > 1 {
                        let alpha = -rhs[0];
                        axpy(is - 1, alpha, ad, ia(1, is), 1, cd, ic(1, js), 1);
                        axpy(is - 1, alpha, dd, id(1, is), 1, fd, iff(1, js), 1);
                    }
                    if j < q {
                        axpy(
                            nu - je,
                            rhs[1],
                            bd,
                            ib(js, je + 1),
                            ldb_u,
                            cd,
                            ic(is, je + 1),
                            ldc_u,
                        );
                        axpy(
                            nu - je,
                            rhs[1],
                            ed,
                            ie_(js, je + 1),
                            lde_u,
                            fd,
                            iff(is, je + 1),
                            ldf_u,
                        );
                    }
                } else if mb == 1 && nb == 2 {
                    {
                        let zd = z.get_data_mut();
                        zd[zi(1, 1)] = ad[ia(is, is)];
                        zd[zi(2, 1)] = zero;
                        zd[zi(3, 1)] = dd[id(is, is)];
                        zd[zi(4, 1)] = zero;
                        zd[zi(1, 2)] = zero;
                        zd[zi(2, 2)] = ad[ia(is, is)];
                        zd[zi(3, 2)] = zero;
                        zd[zi(4, 2)] = dd[id(is, is)];
                        zd[zi(1, 3)] = -bd[ib(js, js)];
                        zd[zi(2, 3)] = -bd[ib(js, jsp1)];
                        zd[zi(3, 3)] = -ed[ie_(js, js)];
                        zd[zi(4, 3)] = -ed[ie_(js, jsp1)];
                        zd[zi(1, 4)] = -bd[ib(jsp1, js)];
                        zd[zi(2, 4)] = -bd[ib(jsp1, jsp1)];
                        zd[zi(3, 4)] = zero;
                        zd[zi(4, 4)] = -ed[ie_(jsp1, jsp1)];
                    }
                    rhs[0] = cd[ic(is, js)];
                    rhs[1] = cd[ic(is, jsp1)];
                    rhs[2] = fd[iff(is, js)];
                    rhs[3] = fd[iff(is, jsp1)];
                    solve!(zdim, ijob == 0);
                    cd[ic(is, js)] = rhs[0];
                    cd[ic(is, jsp1)] = rhs[1];
                    fd[iff(is, js)] = rhs[2];
                    fd[iff(is, jsp1)] = rhs[3];
                    if i > 1 {
                        ger(
                            is - 1,
                            nb,
                            -one,
                            ad,
                            ia(1, is),
                            1,
                            &rhs,
                            0,
                            1,
                            cd,
                            ic(1, js),
                            ldc_u,
                        );
                        ger(
                            is - 1,
                            nb,
                            -one,
                            dd,
                            id(1, is),
                            1,
                            &rhs,
                            0,
                            1,
                            fd,
                            iff(1, js),
                            ldf_u,
                        );
                    }
                    if j < q {
                        axpy(
                            nu - je,
                            rhs[2],
                            bd,
                            ib(js, je + 1),
                            ldb_u,
                            cd,
                            ic(is, je + 1),
                            ldc_u,
                        );
                        axpy(
                            nu - je,
                            rhs[2],
                            ed,
                            ie_(js, je + 1),
                            lde_u,
                            fd,
                            iff(is, je + 1),
                            ldf_u,
                        );
                        axpy(
                            nu - je,
                            rhs[3],
                            bd,
                            ib(jsp1, je + 1),
                            ldb_u,
                            cd,
                            ic(is, je + 1),
                            ldc_u,
                        );
                        axpy(
                            nu - je,
                            rhs[3],
                            ed,
                            ie_(jsp1, je + 1),
                            lde_u,
                            fd,
                            iff(is, je + 1),
                            ldf_u,
                        );
                    }
                } else if mb == 2 && nb == 1 {
                    {
                        let zd = z.get_data_mut();
                        zd[zi(1, 1)] = ad[ia(is, is)];
                        zd[zi(2, 1)] = ad[ia(isp1, is)];
                        zd[zi(3, 1)] = dd[id(is, is)];
                        zd[zi(4, 1)] = zero;
                        zd[zi(1, 2)] = ad[ia(is, isp1)];
                        zd[zi(2, 2)] = ad[ia(isp1, isp1)];
                        zd[zi(3, 2)] = dd[id(is, isp1)];
                        zd[zi(4, 2)] = dd[id(isp1, isp1)];
                        zd[zi(1, 3)] = -bd[ib(js, js)];
                        zd[zi(2, 3)] = zero;
                        zd[zi(3, 3)] = -ed[ie_(js, js)];
                        zd[zi(4, 3)] = zero;
                        zd[zi(1, 4)] = zero;
                        zd[zi(2, 4)] = -bd[ib(js, js)];
                        zd[zi(3, 4)] = zero;
                        zd[zi(4, 4)] = -ed[ie_(js, js)];
                    }
                    rhs[0] = cd[ic(is, js)];
                    rhs[1] = cd[ic(isp1, js)];
                    rhs[2] = fd[iff(is, js)];
                    rhs[3] = fd[iff(isp1, js)];
                    solve!(zdim, ijob == 0);
                    cd[ic(is, js)] = rhs[0];
                    cd[ic(isp1, js)] = rhs[1];
                    fd[iff(is, js)] = rhs[2];
                    fd[iff(isp1, js)] = rhs[3];
                    if i > 1 {
                        gemv_n(is - 1, mb, -one, ad, ia(1, is), lda_u, &rhs, cd, ic(1, js));
                        gemv_n(is - 1, mb, -one, dd, id(1, is), ldd_u, &rhs, fd, iff(1, js));
                    }
                    if j < q {
                        ger(
                            mb,
                            nu - je,
                            one,
                            &rhs,
                            2,
                            1,
                            bd,
                            ib(js, je + 1),
                            ldb_u,
                            cd,
                            ic(is, je + 1),
                            ldc_u,
                        );
                        ger(
                            mb,
                            nu - je,
                            one,
                            &rhs,
                            2,
                            1,
                            ed,
                            ie_(js, je + 1),
                            lde_u,
                            fd,
                            iff(is, je + 1),
                            ldf_u,
                        );
                    }
                } else if mb == 2 && nb == 2 {
                    z.get_data_mut().fill(zero);
                    {
                        let zd = z.get_data_mut();
                        zd[zi(1, 1)] = ad[ia(is, is)];
                        zd[zi(2, 1)] = ad[ia(isp1, is)];
                        zd[zi(5, 1)] = dd[id(is, is)];
                        zd[zi(1, 2)] = ad[ia(is, isp1)];
                        zd[zi(2, 2)] = ad[ia(isp1, isp1)];
                        zd[zi(5, 2)] = dd[id(is, isp1)];
                        zd[zi(6, 2)] = dd[id(isp1, isp1)];
                        zd[zi(3, 3)] = ad[ia(is, is)];
                        zd[zi(4, 3)] = ad[ia(isp1, is)];
                        zd[zi(7, 3)] = dd[id(is, is)];
                        zd[zi(3, 4)] = ad[ia(is, isp1)];
                        zd[zi(4, 4)] = ad[ia(isp1, isp1)];
                        zd[zi(7, 4)] = dd[id(is, isp1)];
                        zd[zi(8, 4)] = dd[id(isp1, isp1)];
                        zd[zi(1, 5)] = -bd[ib(js, js)];
                        zd[zi(3, 5)] = -bd[ib(js, jsp1)];
                        zd[zi(5, 5)] = -ed[ie_(js, js)];
                        zd[zi(7, 5)] = -ed[ie_(js, jsp1)];
                        zd[zi(2, 6)] = -bd[ib(js, js)];
                        zd[zi(4, 6)] = -bd[ib(js, jsp1)];
                        zd[zi(6, 6)] = -ed[ie_(js, js)];
                        zd[zi(8, 6)] = -ed[ie_(js, jsp1)];
                        zd[zi(1, 7)] = -bd[ib(jsp1, js)];
                        zd[zi(3, 7)] = -bd[ib(jsp1, jsp1)];
                        zd[zi(7, 7)] = -ed[ie_(jsp1, jsp1)];
                        zd[zi(2, 8)] = -bd[ib(jsp1, js)];
                        zd[zi(4, 8)] = -bd[ib(jsp1, jsp1)];
                        zd[zi(8, 8)] = -ed[ie_(jsp1, jsp1)];
                    }
                    let mut k = 0usize;
                    let mut ii = mb * nb;
                    for jj in 0..nb {
                        for r in 0..mb {
                            rhs[k + r] = cd[ic(is + r, js + jj)];
                            rhs[ii + r] = fd[iff(is + r, js + jj)];
                        }
                        k += mb;
                        ii += mb;
                    }
                    solve!(zdim, ijob == 0);
                    let mut k = 0usize;
                    let mut ii = mb * nb;
                    for jj in 0..nb {
                        for r in 0..mb {
                            cd[ic(is + r, js + jj)] = rhs[k + r];
                            fd[iff(is + r, js + jj)] = rhs[ii + r];
                        }
                        k += mb;
                        ii += mb;
                    }
                    if i > 1 {
                        gemm_w(
                            gemm,
                            Trans::NoTranspose,
                            Trans::NoTranspose,
                            is - 1,
                            nb,
                            mb,
                            -one,
                            ad,
                            ia(1, is),
                            lda_u,
                            &rhs,
                            0,
                            mb,
                            cd,
                            ic(1, js),
                            ldc_u,
                        );
                        gemm_w(
                            gemm,
                            Trans::NoTranspose,
                            Trans::NoTranspose,
                            is - 1,
                            nb,
                            mb,
                            -one,
                            dd,
                            id(1, is),
                            ldd_u,
                            &rhs,
                            0,
                            mb,
                            fd,
                            iff(1, js),
                            ldf_u,
                        );
                    }
                    if j < q {
                        let kk = mb * nb;
                        gemm_w(
                            gemm,
                            Trans::NoTranspose,
                            Trans::NoTranspose,
                            mb,
                            nu - je,
                            nb,
                            one,
                            &rhs,
                            kk,
                            mb,
                            bd,
                            ib(js, je + 1),
                            ldb_u,
                            cd,
                            ic(is, je + 1),
                            ldc_u,
                        );
                        gemm_w(
                            gemm,
                            Trans::NoTranspose,
                            Trans::NoTranspose,
                            mb,
                            nu - je,
                            nb,
                            one,
                            &rhs,
                            kk,
                            mb,
                            ed,
                            ie_(js, je + 1),
                            lde_u,
                            fd,
                            iff(is, je + 1),
                            ldf_u,
                        );
                    }
                }
            }
        }
    } else {
        for i in 1..=p {
            let is = iw[i - 1] as usize;
            let isp1 = is + 1;
            let ie = (iw[i] - 1) as usize;
            let mb = ie - is + 1;
            for j in (p + 2..=q).rev() {
                let js = iw[j - 1] as usize;
                let jsp1 = js + 1;
                let je = (iw[j] - 1) as usize;
                let nb = je - js + 1;
                let zdim = mb * nb * 2;
                if mb == 1 && nb == 1 {
                    {
                        let zd = z.get_data_mut();
                        zd[zi(1, 1)] = ad[ia(is, is)];
                        zd[zi(2, 1)] = -bd[ib(js, js)];
                        zd[zi(1, 2)] = dd[id(is, is)];
                        zd[zi(2, 2)] = -ed[ie_(js, js)];
                    }
                    rhs[0] = cd[ic(is, js)];
                    rhs[1] = fd[iff(is, js)];
                    solve!(zdim, true);
                    cd[ic(is, js)] = rhs[0];
                    fd[iff(is, js)] = rhs[1];
                    if j > p + 2 {
                        axpy(js - 1, rhs[0], bd, ib(1, js), 1, fd, iff(is, 1), ldf_u);
                        axpy(js - 1, rhs[1], ed, ie_(1, js), 1, fd, iff(is, 1), ldf_u);
                    }
                    if i < p {
                        axpy(
                            mu - ie,
                            -rhs[0],
                            ad,
                            ia(is, ie + 1),
                            lda_u,
                            cd,
                            ic(ie + 1, js),
                            1,
                        );
                        axpy(
                            mu - ie,
                            -rhs[1],
                            dd,
                            id(is, ie + 1),
                            ldd_u,
                            cd,
                            ic(ie + 1, js),
                            1,
                        );
                    }
                } else if mb == 1 && nb == 2 {
                    {
                        let zd = z.get_data_mut();
                        zd[zi(1, 1)] = ad[ia(is, is)];
                        zd[zi(2, 1)] = zero;
                        zd[zi(3, 1)] = -bd[ib(js, js)];
                        zd[zi(4, 1)] = -bd[ib(jsp1, js)];
                        zd[zi(1, 2)] = zero;
                        zd[zi(2, 2)] = ad[ia(is, is)];
                        zd[zi(3, 2)] = -bd[ib(js, jsp1)];
                        zd[zi(4, 2)] = -bd[ib(jsp1, jsp1)];
                        zd[zi(1, 3)] = dd[id(is, is)];
                        zd[zi(2, 3)] = zero;
                        zd[zi(3, 3)] = -ed[ie_(js, js)];
                        zd[zi(4, 3)] = zero;
                        zd[zi(1, 4)] = zero;
                        zd[zi(2, 4)] = dd[id(is, is)];
                        zd[zi(3, 4)] = -ed[ie_(js, jsp1)];
                        zd[zi(4, 4)] = -ed[ie_(jsp1, jsp1)];
                    }
                    rhs[0] = cd[ic(is, js)];
                    rhs[1] = cd[ic(is, jsp1)];
                    rhs[2] = fd[iff(is, js)];
                    rhs[3] = fd[iff(is, jsp1)];
                    solve!(zdim, true);
                    cd[ic(is, js)] = rhs[0];
                    cd[ic(is, jsp1)] = rhs[1];
                    fd[iff(is, js)] = rhs[2];
                    fd[iff(is, jsp1)] = rhs[3];
                    if j > p + 2 {
                        axpy(js - 1, rhs[0], bd, ib(1, js), 1, fd, iff(is, 1), ldf_u);
                        axpy(js - 1, rhs[1], bd, ib(1, jsp1), 1, fd, iff(is, 1), ldf_u);
                        axpy(js - 1, rhs[2], ed, ie_(1, js), 1, fd, iff(is, 1), ldf_u);
                        axpy(js - 1, rhs[3], ed, ie_(1, jsp1), 1, fd, iff(is, 1), ldf_u);
                    }
                    if i < p {
                        ger(
                            mu - ie,
                            nb,
                            -one,
                            ad,
                            ia(is, ie + 1),
                            lda_u,
                            &rhs,
                            0,
                            1,
                            cd,
                            ic(ie + 1, js),
                            ldc_u,
                        );
                        ger(
                            mu - ie,
                            nb,
                            -one,
                            dd,
                            id(is, ie + 1),
                            ldd_u,
                            &rhs,
                            2,
                            1,
                            cd,
                            ic(ie + 1, js),
                            ldc_u,
                        );
                    }
                } else if mb == 2 && nb == 1 {
                    {
                        let zd = z.get_data_mut();
                        zd[zi(1, 1)] = ad[ia(is, is)];
                        zd[zi(2, 1)] = ad[ia(is, isp1)];
                        zd[zi(3, 1)] = -bd[ib(js, js)];
                        zd[zi(4, 1)] = zero;
                        zd[zi(1, 2)] = ad[ia(isp1, is)];
                        zd[zi(2, 2)] = ad[ia(isp1, isp1)];
                        zd[zi(3, 2)] = zero;
                        zd[zi(4, 2)] = -bd[ib(js, js)];
                        zd[zi(1, 3)] = dd[id(is, is)];
                        zd[zi(2, 3)] = dd[id(is, isp1)];
                        zd[zi(3, 3)] = -ed[ie_(js, js)];
                        zd[zi(4, 3)] = zero;
                        zd[zi(1, 4)] = zero;
                        zd[zi(2, 4)] = dd[id(isp1, isp1)];
                        zd[zi(3, 4)] = zero;
                        zd[zi(4, 4)] = -ed[ie_(js, js)];
                    }
                    rhs[0] = cd[ic(is, js)];
                    rhs[1] = cd[ic(isp1, js)];
                    rhs[2] = fd[iff(is, js)];
                    rhs[3] = fd[iff(isp1, js)];
                    solve!(zdim, true);
                    cd[ic(is, js)] = rhs[0];
                    cd[ic(isp1, js)] = rhs[1];
                    fd[iff(is, js)] = rhs[2];
                    fd[iff(isp1, js)] = rhs[3];
                    if j > p + 2 {
                        ger(
                            mb,
                            js - 1,
                            one,
                            &rhs,
                            0,
                            1,
                            bd,
                            ib(1, js),
                            1,
                            fd,
                            iff(is, 1),
                            ldf_u,
                        );
                        ger(
                            mb,
                            js - 1,
                            one,
                            &rhs,
                            2,
                            1,
                            ed,
                            ie_(1, js),
                            1,
                            fd,
                            iff(is, 1),
                            ldf_u,
                        );
                    }
                    if i < p {
                        gemv_t(
                            mb,
                            mu - ie,
                            -one,
                            ad,
                            ia(is, ie + 1),
                            lda_u,
                            &rhs,
                            cd,
                            ic(ie + 1, js),
                        );
                        gemv_t(
                            mb,
                            mu - ie,
                            -one,
                            dd,
                            id(is, ie + 1),
                            ldd_u,
                            &rhs[2..],
                            cd,
                            ic(ie + 1, js),
                        );
                    }
                } else if mb == 2 && nb == 2 {
                    z.get_data_mut().fill(zero);
                    {
                        let zd = z.get_data_mut();
                        zd[zi(1, 1)] = ad[ia(is, is)];
                        zd[zi(2, 1)] = ad[ia(is, isp1)];
                        zd[zi(5, 1)] = -bd[ib(js, js)];
                        zd[zi(7, 1)] = -bd[ib(jsp1, js)];
                        zd[zi(1, 2)] = ad[ia(isp1, is)];
                        zd[zi(2, 2)] = ad[ia(isp1, isp1)];
                        zd[zi(6, 2)] = -bd[ib(js, js)];
                        zd[zi(8, 2)] = -bd[ib(jsp1, js)];
                        zd[zi(3, 3)] = ad[ia(is, is)];
                        zd[zi(4, 3)] = ad[ia(is, isp1)];
                        zd[zi(5, 3)] = -bd[ib(js, jsp1)];
                        zd[zi(7, 3)] = -bd[ib(jsp1, jsp1)];
                        zd[zi(3, 4)] = ad[ia(isp1, is)];
                        zd[zi(4, 4)] = ad[ia(isp1, isp1)];
                        zd[zi(6, 4)] = -bd[ib(js, jsp1)];
                        zd[zi(8, 4)] = -bd[ib(jsp1, jsp1)];
                        zd[zi(1, 5)] = dd[id(is, is)];
                        zd[zi(2, 5)] = dd[id(is, isp1)];
                        zd[zi(5, 5)] = -ed[ie_(js, js)];
                        zd[zi(2, 6)] = dd[id(isp1, isp1)];
                        zd[zi(6, 6)] = -ed[ie_(js, js)];
                        zd[zi(3, 7)] = dd[id(is, is)];
                        zd[zi(4, 7)] = dd[id(is, isp1)];
                        zd[zi(5, 7)] = -ed[ie_(js, jsp1)];
                        zd[zi(7, 7)] = -ed[ie_(jsp1, jsp1)];
                        zd[zi(4, 8)] = dd[id(isp1, isp1)];
                        zd[zi(6, 8)] = -ed[ie_(js, jsp1)];
                        zd[zi(8, 8)] = -ed[ie_(jsp1, jsp1)];
                    }
                    let mut k = 0usize;
                    let mut ii = mb * nb;
                    for jj in 0..nb {
                        for r in 0..mb {
                            rhs[k + r] = cd[ic(is + r, js + jj)];
                            rhs[ii + r] = fd[iff(is + r, js + jj)];
                        }
                        k += mb;
                        ii += mb;
                    }
                    solve!(zdim, true);
                    let mut k = 0usize;
                    let mut ii = mb * nb;
                    for jj in 0..nb {
                        for r in 0..mb {
                            cd[ic(is + r, js + jj)] = rhs[k + r];
                            fd[iff(is + r, js + jj)] = rhs[ii + r];
                        }
                        k += mb;
                        ii += mb;
                    }
                    if j > p + 2 {
                        // C and F are distinct arrays, so reading C(is,js) while updating F is safe
                        let cblk = block(cd, ic(is, js), ldc_u, mb, nb);
                        gemm_w(
                            gemm,
                            Trans::NoTranspose,
                            Trans::Transpose,
                            mb,
                            js - 1,
                            nb,
                            one,
                            cblk.get_data(),
                            0,
                            mb,
                            bd,
                            ib(1, js),
                            ldb_u,
                            fd,
                            iff(is, 1),
                            ldf_u,
                        );
                        let fblk = block(fd, iff(is, js), ldf_u, mb, nb);
                        gemm_w(
                            gemm,
                            Trans::NoTranspose,
                            Trans::Transpose,
                            mb,
                            js - 1,
                            nb,
                            one,
                            fblk.get_data(),
                            0,
                            mb,
                            ed,
                            ie_(1, js),
                            lde_u,
                            fd,
                            iff(is, 1),
                            ldf_u,
                        );
                    }
                    if i < p {
                        let cblk = block(cd, ic(is, js), ldc_u, mb, nb);
                        gemm_w(
                            gemm,
                            Trans::Transpose,
                            Trans::NoTranspose,
                            mu - ie,
                            nb,
                            mb,
                            -one,
                            ad,
                            ia(is, ie + 1),
                            lda_u,
                            cblk.get_data(),
                            0,
                            mb,
                            cd,
                            ic(ie + 1, js),
                            ldc_u,
                        );
                        let fblk = block(fd, iff(is, js), ldf_u, mb, nb);
                        gemm_w(
                            gemm,
                            Trans::Transpose,
                            Trans::NoTranspose,
                            mu - ie,
                            nb,
                            mb,
                            -one,
                            dd,
                            id(is, ie + 1),
                            ldd_u,
                            fblk.get_data(),
                            0,
                            mb,
                            cd,
                            ic(ie + 1, js),
                            ldc_u,
                        );
                    }
                }
            }
        }
    }
    Ok(info)
}

type CGetc2<R> = fn(
    i32,
    &mut FortranArray<Complex<R>>,
    i32,
    &mut FortranArray<i32>,
    &mut FortranArray<i32>,
) -> i32;
type CGesc2<R> = fn(
    i32,
    &FortranArray<Complex<R>>,
    i32,
    &mut FortranArray<Complex<R>>,
    &FortranArray<i32>,
    &FortranArray<i32>,
) -> R;
type CLatdf<R> = fn(
    i32,
    i32,
    &FortranArray<Complex<R>>,
    i32,
    &mut FortranArray<Complex<R>>,
    &mut R,
    &mut R,
    &FortranArray<i32>,
    &FortranArray<i32>,
);

macro_rules! tgsy2_cplx_wrapper {
    ($(#[$doc:meta])* $name:ident, $r:ty, $getc2:ident, $gesc2:ident, $latdf:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            trans: Trans, ijob: i32, m: i32, n: i32, a: &FortranArray<Complex<$r>>, lda: i32,
            b: &FortranArray<Complex<$r>>, ldb: i32, c: &mut FortranArray<Complex<$r>>, ldc: i32,
            d: &FortranArray<Complex<$r>>, ldd: i32, e: &FortranArray<Complex<$r>>, lde: i32,
            f: &mut FortranArray<Complex<$r>>, ldf: i32, scale: &mut $r, rdsum: &mut $r, rdscal: &mut $r,
        ) -> Result<i32> {
            tgsy2_cplx::<$r>(trans, ijob, m, n, a, lda, b, ldb, c, ldc, d, ldd, e, lde, f, ldf, scale, rdsum, rdscal, $getc2, $gesc2, $latdf)
        }
    };
}

tgsy2_cplx_wrapper!(
    /// Complex Single Precision implementation of tgsy2
    ctgsy2,
    f32,
    cgetc2,
    cgesc2,
    clatdf
);
tgsy2_cplx_wrapper!(
    /// Complex Double Precision implementation of tgsy2
    ztgsy2,
    f64,
    zgetc2,
    zgesc2,
    zlatdf
);

#[allow(clippy::too_many_arguments)]
fn tgsy2_cplx<R: RealScalar>(
    trans: Trans,
    ijob: i32,
    m: i32,
    n: i32,
    a: &FortranArray<Complex<R>>,
    lda: i32,
    b: &FortranArray<Complex<R>>,
    ldb: i32,
    c: &mut FortranArray<Complex<R>>,
    ldc: i32,
    d: &FortranArray<Complex<R>>,
    ldd: i32,
    e: &FortranArray<Complex<R>>,
    lde: i32,
    f: &mut FortranArray<Complex<R>>,
    ldf: i32,
    scale: &mut R,
    rdsum: &mut R,
    rdscal: &mut R,
    getc2: CGetc2<R>,
    gesc2: CGesc2<R>,
    latdf: CLatdf<R>,
) -> Result<i32>
where
    Complex<R>: Scalar<Real = R> + Number,
{
    type C<R> = Complex<R>;
    let notran = trans == Trans::NoTranspose;
    let bad = |p, r| Err(LapackError::invalid_argument(p, r));
    if !notran && trans != Trans::ConjugateTranspose {
        return bad(1, "TRANS must be N or C");
    } else if notran && !(0..=2).contains(&ijob) {
        return bad(2, "IJOB must be 0, 1 or 2");
    } else if m <= 0 {
        return bad(3, "M must be positive");
    } else if n <= 0 {
        return bad(4, "N must be positive");
    } else if lda < 1.max(m) {
        return bad(6, "LDA must be at least max(1, M)");
    } else if ldb < 1.max(n) {
        return bad(8, "LDB must be at least max(1, N)");
    } else if ldc < 1.max(m) {
        return bad(10, "LDC must be at least max(1, M)");
    } else if ldd < 1.max(m) {
        return bad(12, "LDD must be at least max(1, M)");
    } else if lde < 1.max(n) {
        return bad(14, "LDE must be at least max(1, N)");
    } else if ldf < 1.max(m) {
        return bad(16, "LDF must be at least max(1, M)");
    }
    let (zero, one) = (R::zero(), R::one());
    let czero = C::<R>::new(zero, zero);
    let (mu, nu) = (m as usize, n as usize);
    let (lda_u, ldb_u, ldc_u, ldd_u, lde_u, ldf_u) = (
        lda as usize,
        ldb as usize,
        ldc as usize,
        ldd as usize,
        lde as usize,
        ldf as usize,
    );
    let (ad, bd, dd, ed) = (a.get_data(), b.get_data(), d.get_data(), e.get_data());
    let (cd, fd) = (c.get_data_mut(), f.get_data_mut());
    let ia = |i: usize, j: usize| (i - 1) + (j - 1) * lda_u;
    let ib = |i: usize, j: usize| (i - 1) + (j - 1) * ldb_u;
    let ic = |i: usize, j: usize| (i - 1) + (j - 1) * ldc_u;
    let id = |i: usize, j: usize| (i - 1) + (j - 1) * ldd_u;
    let ie_ = |i: usize, j: usize| (i - 1) + (j - 1) * lde_u;
    let iff = |i: usize, j: usize| (i - 1) + (j - 1) * ldf_u;
    let mut info = 0;
    let mut z = FortranArray::new(&[czero; 4], &[2, 2]);
    let mut ipiv = FortranArray::new(&[0i32; 2], &[2]);
    let mut jpiv = FortranArray::new(&[0i32; 2], &[2]);
    *scale = one;
    // ZAXPY(n, alpha, x, incx, y, incy): returns early when CABS1(alpha) == 0
    let zaxpy = |n: usize,
                 alpha: C<R>,
                 x: &[C<R>],
                 xo: usize,
                 incx: usize,
                 y: &mut [C<R>],
                 yo: usize,
                 incy: usize| {
        if n == 0 || alpha.re.abs() + alpha.im.abs() == zero {
            return;
        }
        for k in 0..n {
            y[yo + k * incy] = y[yo + k * incy] + alpha * x[xo + k * incx];
        }
    };
    let solve = |z: &mut FortranArray<C<R>>,
                 ipiv: &mut FortranArray<i32>,
                 jpiv: &mut FortranArray<i32>,
                 rhs: &mut [C<R>; 2],
                 job0: bool,
                 rdsum: &mut R,
                 rdscal: &mut R,
                 info: &mut i32|
     -> Option<R> {
        let ierr = getc2(2, z, 2, ipiv, jpiv);
        if ierr > 0 {
            *info = ierr;
        }
        let mut rv = FortranArray::new(&rhs[..], &[2]);
        let out = if job0 {
            Some(gesc2(2, z, 2, &mut rv, ipiv, jpiv))
        } else {
            latdf(ijob, 2, z, 2, &mut rv, rdsum, rdscal, ipiv, jpiv);
            None
        };
        rhs.copy_from_slice(rv.get_data());
        out
    };
    let rescale = |cd: &mut [C<R>], fd: &mut [C<R>], scaloc: R| {
        for k in 1..=nu {
            for r in 1..=mu {
                cd[ic(r, k)] = C::<R>::new(scaloc, zero) * cd[ic(r, k)];
            }
            for r in 1..=mu {
                fd[iff(r, k)] = C::<R>::new(scaloc, zero) * fd[iff(r, k)];
            }
        }
    };
    if notran {
        for j in 1..=nu {
            for i in (1..=mu).rev() {
                {
                    let zd = z.get_data_mut();
                    zd[0] = ad[ia(i, i)];
                    zd[1] = dd[id(i, i)];
                    zd[2] = -bd[ib(j, j)];
                    zd[3] = -ed[ie_(j, j)];
                }
                let mut rhs = [cd[ic(i, j)], fd[iff(i, j)]];
                let res = solve(
                    &mut z,
                    &mut ipiv,
                    &mut jpiv,
                    &mut rhs,
                    ijob == 0,
                    rdsum,
                    rdscal,
                    &mut info,
                );
                if let Some(scaloc) = res {
                    if scaloc != one {
                        rescale(cd, fd, scaloc);
                        *scale = *scale * scaloc;
                    }
                }
                cd[ic(i, j)] = rhs[0];
                fd[iff(i, j)] = rhs[1];
                if i > 1 {
                    let alpha = -rhs[0];
                    zaxpy(i - 1, alpha, ad, ia(1, i), 1, cd, ic(1, j), 1);
                    zaxpy(i - 1, alpha, dd, id(1, i), 1, fd, iff(1, j), 1);
                }
                if j < nu {
                    zaxpy(
                        nu - j,
                        rhs[1],
                        bd,
                        ib(j, j + 1),
                        ldb_u,
                        cd,
                        ic(i, j + 1),
                        ldc_u,
                    );
                    zaxpy(
                        nu - j,
                        rhs[1],
                        ed,
                        ie_(j, j + 1),
                        lde_u,
                        fd,
                        iff(i, j + 1),
                        ldf_u,
                    );
                }
            }
        }
    } else {
        for i in 1..=mu {
            for j in (1..=nu).rev() {
                // column-major fill: Z(1,1), Z(2,1), Z(1,2), Z(2,2)
                {
                    let zd = z.get_data_mut();
                    zd[0] = ad[ia(i, i)].conjugate();
                    zd[1] = -bd[ib(j, j)].conjugate();
                    zd[2] = dd[id(i, i)].conjugate();
                    zd[3] = -ed[ie_(j, j)].conjugate();
                }
                let mut rhs = [cd[ic(i, j)], fd[iff(i, j)]];
                let res = solve(
                    &mut z, &mut ipiv, &mut jpiv, &mut rhs, true, rdsum, rdscal, &mut info,
                );
                if let Some(scaloc) = res {
                    if scaloc != one {
                        rescale(cd, fd, scaloc);
                        *scale = *scale * scaloc;
                    }
                }
                cd[ic(i, j)] = rhs[0];
                fd[iff(i, j)] = rhs[1];
                for k in 1..j {
                    fd[iff(i, k)] = fd[iff(i, k)]
                        + rhs[0] * bd[ib(k, j)].conjugate()
                        + rhs[1] * ed[ie_(k, j)].conjugate();
                }
                for k in i + 1..=mu {
                    cd[ic(k, j)] = cd[ic(k, j)]
                        - ad[ia(i, k)].conjugate() * rhs[0]
                        - dd[id(i, k)].conjugate() * rhs[1];
                }
            }
        }
    }
    Ok(info)
}
