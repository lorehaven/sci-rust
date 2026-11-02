//! Solves the generalized Sylvester equation (`tgsyl`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `tgsyl` solves `A·R − L·B = scale·C`, `D·R − L·E = scale·F` (or the
//! transposed / conjugate transposed system) with `(A, D)` and `(B, E)` in
//! generalized Schur form, using blocked calls to [`crate::tgsy2`], and can
//! estimate the Dif of the two pairs.
//!
//! # Arguments
//! - `trans`: `NoTranspose`, or `Transpose` (real) / `ConjugateTranspose`
//!   (complex).
//! - `ijob`: `0` solve; `1`/`2` also estimate Dif (`1` Frobenius-based, `2`
//!   cheaper); `3`/`4` estimate only.
//! - `m`, `n`, `a`, `b`, `c`, `d`, `e`, `f` and their leading dimensions.
//! - `scale`, `dif`: Output scale and Dif estimate.
//! - `work`: At least `2 * m * n` entries when `ijob` is 1 or 2, else 1.
//! - `iwork`: At least `m + n + 6` entries (`m + n + 2` for complex).
//!
//! # Errors
//! Validates `trans` (1), `ijob` (2), `m` (3), `n` (4), `lda` (6), `ldb` (8),
//! `ldc` (10), `ldd` (12), `lde` (14), `ldf` (16), `work` (20) and `iwork`
//! (21).
//!
//! # Returns
//! `Ok(0)`, or the last positive `info` of `tgsy2` (a perturbed pivot).

#![allow(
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
    clippy::collapsible_if,
    clippy::redundant_clone,
    clippy::unnecessary_to_owned,
    clippy::while_let_loop,
    unused_assignments,
    unused_mut,
    unused_variables,
    clippy::assign_op_pattern,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::if_not_else,
    clippy::manual_memcpy,
    clippy::ptr_arg,
    clippy::unnecessary_cast
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::gemm::{cgemm, dgemm, sgemm, zgemm};
use crate::error::{LapackError, Result};
use crate::helpers::blocks::{block, put_block};
use crate::ilaenv::ilaenv;
use crate::options::Trans;
use crate::tgsy2::{ctgsy2, dtgsy2, stgsy2, ztgsy2};

type Gemm<T> = fn(
    Trans,
    Trans,
    i32,
    i32,
    i32,
    T,
    &FortranArray<T>,
    i32,
    &FortranArray<T>,
    i32,
    T,
    &mut FortranArray<T>,
    i32,
) -> Result<()>;

/// One `tgsy2` call on compact blocks: `(trans, ijob, mb, nb, A, B, C, D, E, F, scale, dsum, dscale)`
/// returning `(linfo, pq)` (the complex routine has no `pq`: it is `mb * nb`).
type Tgsy2<T, R> = fn(
    Trans,
    i32,
    i32,
    i32,
    &FortranArray<T>,
    &FortranArray<T>,
    &mut FortranArray<T>,
    &FortranArray<T>,
    &FortranArray<T>,
    &mut FortranArray<T>,
    &mut R,
    &mut R,
    &mut R,
) -> Result<(i32, i32)>;

fn tgsy2_real_s(
    t: Trans,
    ijob: i32,
    m: i32,
    n: i32,
    a: &FortranArray<f32>,
    b: &FortranArray<f32>,
    c: &mut FortranArray<f32>,
    d: &FortranArray<f32>,
    e: &FortranArray<f32>,
    f: &mut FortranArray<f32>,
    scale: &mut f32,
    dsum: &mut f32,
    dscale: &mut f32,
) -> Result<(i32, i32)> {
    let mut iw = FortranArray::new(&vec![0i32; (m + n + 2) as usize], &[(m + n + 2) as usize]);
    let mut pq = 0;
    let info = stgsy2(
        t,
        ijob,
        m,
        n,
        a,
        m.max(1),
        b,
        n.max(1),
        c,
        m.max(1),
        d,
        m.max(1),
        e,
        n.max(1),
        f,
        m.max(1),
        scale,
        dsum,
        dscale,
        &mut iw,
        &mut pq,
    )?;
    Ok((info, pq))
}
fn tgsy2_real_d(
    t: Trans,
    ijob: i32,
    m: i32,
    n: i32,
    a: &FortranArray<f64>,
    b: &FortranArray<f64>,
    c: &mut FortranArray<f64>,
    d: &FortranArray<f64>,
    e: &FortranArray<f64>,
    f: &mut FortranArray<f64>,
    scale: &mut f64,
    dsum: &mut f64,
    dscale: &mut f64,
) -> Result<(i32, i32)> {
    let mut iw = FortranArray::new(&vec![0i32; (m + n + 2) as usize], &[(m + n + 2) as usize]);
    let mut pq = 0;
    let info = dtgsy2(
        t,
        ijob,
        m,
        n,
        a,
        m.max(1),
        b,
        n.max(1),
        c,
        m.max(1),
        d,
        m.max(1),
        e,
        n.max(1),
        f,
        m.max(1),
        scale,
        dsum,
        dscale,
        &mut iw,
        &mut pq,
    )?;
    Ok((info, pq))
}
fn tgsy2_cplx_c(
    t: Trans,
    ijob: i32,
    m: i32,
    n: i32,
    a: &FortranArray<Complex<f32>>,
    b: &FortranArray<Complex<f32>>,
    c: &mut FortranArray<Complex<f32>>,
    d: &FortranArray<Complex<f32>>,
    e: &FortranArray<Complex<f32>>,
    f: &mut FortranArray<Complex<f32>>,
    scale: &mut f32,
    dsum: &mut f32,
    dscale: &mut f32,
) -> Result<(i32, i32)> {
    let info = ctgsy2(
        t,
        ijob,
        m,
        n,
        a,
        m.max(1),
        b,
        n.max(1),
        c,
        m.max(1),
        d,
        m.max(1),
        e,
        n.max(1),
        f,
        m.max(1),
        scale,
        dsum,
        dscale,
    )?;
    Ok((info, m * n))
}
fn tgsy2_cplx_z(
    t: Trans,
    ijob: i32,
    m: i32,
    n: i32,
    a: &FortranArray<Complex<f64>>,
    b: &FortranArray<Complex<f64>>,
    c: &mut FortranArray<Complex<f64>>,
    d: &FortranArray<Complex<f64>>,
    e: &FortranArray<Complex<f64>>,
    f: &mut FortranArray<Complex<f64>>,
    scale: &mut f64,
    dsum: &mut f64,
    dscale: &mut f64,
) -> Result<(i32, i32)> {
    let info = ztgsy2(
        t,
        ijob,
        m,
        n,
        a,
        m.max(1),
        b,
        n.max(1),
        c,
        m.max(1),
        d,
        m.max(1),
        e,
        n.max(1),
        f,
        m.max(1),
        scale,
        dsum,
        dscale,
    )?;
    Ok((info, m * n))
}

macro_rules! tgsyl_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $cplx:expr, $tname:expr, $tr:expr, $tgsy2:ident, $gemm:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            trans: Trans, ijob: i32, m: i32, n: i32, a: &FortranArray<$t>, lda: i32, b: &FortranArray<$t>, ldb: i32,
            c: &mut FortranArray<$t>, ldc: i32, d: &FortranArray<$t>, ldd: i32, e: &FortranArray<$t>, lde: i32,
            f: &mut FortranArray<$t>, ldf: i32, scale: &mut $r, dif: &mut $r, work: &mut FortranArray<$t>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            tgsyl::<$t, $r>(
                $cplx, $tname, $tr, trans, ijob, m, n, a, lda, b, ldb, c, ldc, d, ldd, e, lde, f, ldf, scale, dif, work,
                iwork, $tgsy2, $gemm,
            )
        }
    };
}

tgsyl_wrapper!(
    /// Real Single Precision implementation of tgsyl
    stgsyl,
    f32,
    f32,
    false,
    "STGSYL",
    Trans::Transpose,
    tgsy2_real_s,
    sgemm
);
tgsyl_wrapper!(
    /// Real Double Precision implementation of tgsyl
    dtgsyl,
    f64,
    f64,
    false,
    "DTGSYL",
    Trans::Transpose,
    tgsy2_real_d,
    dgemm
);
tgsyl_wrapper!(
    /// Complex Single Precision implementation of tgsyl
    ctgsyl,
    Complex<f32>,
    f32,
    true,
    "CTGSYL",
    Trans::ConjugateTranspose,
    tgsy2_cplx_c,
    cgemm
);
tgsyl_wrapper!(
    /// Complex Double Precision implementation of tgsyl
    ztgsyl,
    Complex<f64>,
    f64,
    true,
    "ZTGSYL",
    Trans::ConjugateTranspose,
    tgsy2_cplx_z,
    zgemm
);

/// `xGEMM` with `beta = 1` on windows of slices.
#[allow(clippy::too_many_arguments)]
fn gemm_w<T: Scalar + Number>(
    _gemm: Gemm<T>,
    ta: Trans,
    tb: Trans,
    m: usize,
    n: usize,
    k: usize,
    alpha: T,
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
    let (am, bm) = (
        MatRef::new(&a[ao..], lda, ar, ac),
        MatRef::new(&b[bo..], ldb, br, bc),
    );
    let mut cm = MatMut::new(&mut c[co..], ldc, m, n);
    let _ = crate::blas::gemm::gemm(
        ta,
        tb,
        m as i32,
        n as i32,
        k as i32,
        alpha,
        &am,
        lda as i32,
        &bm,
        ldb as i32,
        T::one(),
        &mut cm,
        ldc as i32,
    );
}

#[allow(clippy::too_many_arguments)]
fn tgsyl<T, R>(
    cplx: bool,
    tname: &str,
    ctrans: Trans,
    trans: Trans,
    ijob: i32,
    m: i32,
    n: i32,
    a: &FortranArray<T>,
    lda: i32,
    b: &FortranArray<T>,
    ldb: i32,
    c: &mut FortranArray<T>,
    ldc: i32,
    d: &FortranArray<T>,
    ldd: i32,
    e: &FortranArray<T>,
    lde: i32,
    f: &mut FortranArray<T>,
    ldf: i32,
    scale: &mut R,
    dif: &mut R,
    work: &mut FortranArray<T>,
    iwork: &mut FortranArray<i32>,
    tgsy2: Tgsy2<T, R>,
    gemm: Gemm<T>,
) -> Result<i32>
where
    T: Scalar<Real = R> + Number,
    R: RealScalar,
{
    let notran = trans == Trans::NoTranspose;
    let lwork = work.get_data().len() as i32;
    let bad = |p, r| Err(LapackError::invalid_argument(p, r));
    if !notran && trans != ctrans {
        return bad(1, "TRANS must be N or T/C");
    } else if notran && !(0..=4).contains(&ijob) {
        return bad(2, "IJOB must be in 0..=4");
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
    let lwmin = if notran && (ijob == 1 || ijob == 2) {
        1.max(2 * m * n)
    } else {
        1
    };
    work.get_data_mut()[0] = T::from_real(R::from(lwmin).unwrap());
    if lwork < lwmin {
        return bad(20, "WORK is too short");
    }
    if (iwork.get_data().len() as i32) < m + n + if cplx { 2 } else { 6 } {
        return bad(21, "IWORK is too short");
    }
    let (zero, one) = (R::zero(), R::one());
    let (tzero, mu, nu) = (T::zero(), m as usize, n as usize);
    let (lda_u, ldb_u, ldc_u, ldd_u, lde_u, ldf_u) = (
        lda as usize,
        ldb as usize,
        ldc as usize,
        ldd as usize,
        lde as usize,
        ldf as usize,
    );
    let topt = if notran {
        "N"
    } else if cplx {
        "C"
    } else {
        "T"
    };
    let mb0 = ilaenv(2, tname, topt, m, n, -1, -1);
    let nb0 = ilaenv(5, tname, topt, m, n, -1, -1);
    let mut isolve = 1;
    let mut ifunc = 0;
    let (ad, bd, dd, ed) = (a.get_data(), b.get_data(), d.get_data(), e.get_data());
    let (cd, fd) = (c.get_data_mut(), f.get_data_mut());
    let zero_cf = |cd: &mut [T], fd: &mut [T]| {
        for j in 0..nu {
            for i in 0..mu {
                cd[i + j * ldc_u] = tzero;
                fd[i + j * ldf_u] = tzero;
            }
        }
    };
    if notran {
        if ijob >= 3 {
            ifunc = ijob - 2;
            zero_cf(cd, fd);
        } else if ijob >= 1 {
            isolve = 2;
        }
    }
    let wd = work.get_data_mut();
    let ia = |i: usize, j: usize| (i - 1) + (j - 1) * lda_u;
    let ib = |i: usize, j: usize| (i - 1) + (j - 1) * ldb_u;
    let ic = |i: usize, j: usize| (i - 1) + (j - 1) * ldc_u;
    let id = |i: usize, j: usize| (i - 1) + (j - 1) * ldd_u;
    let ie_ = |i: usize, j: usize| (i - 1) + (j - 1) * lde_u;
    let iff = |i: usize, j: usize| (i - 1) + (j - 1) * ldf_u;
    let sqrt_dif =
        |pq_or: i32, dscale: R, dsum: R| R::from(pq_or).unwrap().sqrt() / (dscale * dsum.sqrt());
    let mut info = 0;
    let mut scale2 = one;
    let mut dscale;
    let mut dsum;
    // save / restore of (C, F) between the two rounds of the Dif estimate
    macro_rules! round_end {
        ($iround:expr) => {{
            if isolve == 2 && $iround == 1 {
                if notran {
                    ifunc = ijob;
                }
                scale2 = *scale;
                for j in 0..nu {
                    for i in 0..mu {
                        wd[i + j * mu] = cd[i + j * ldc_u];
                        wd[mu * nu + i + j * mu] = fd[i + j * ldf_u];
                    }
                }
                zero_cf(cd, fd);
            } else if isolve == 2 && $iround == 2 {
                for j in 0..nu {
                    for i in 0..mu {
                        cd[i + j * ldc_u] = wd[i + j * mu];
                        fd[i + j * ldf_u] = wd[mu * nu + i + j * mu];
                    }
                }
                *scale = scale2;
            }
        }};
    }
    if (mb0 <= 1 && nb0 <= 1) || (mb0 >= m && nb0 >= n) {
        for iround in 1..=isolve {
            dscale = zero;
            dsum = one;
            *scale = one;
            let ab = block(ad, 0, lda_u, mu, mu);
            let bb = block(bd, 0, ldb_u, nu, nu);
            let db = block(dd, 0, ldd_u, mu, mu);
            let eb = block(ed, 0, lde_u, nu, nu);
            let mut cb = block(cd, 0, ldc_u, mu, nu);
            let mut fb = block(fd, 0, ldf_u, mu, nu);
            let (linfo, pq) = tgsy2(
                trans,
                ifunc,
                m,
                n,
                &ab,
                &bb,
                &mut cb,
                &db,
                &eb,
                &mut fb,
                scale,
                &mut dsum,
                &mut dscale,
            )?;
            info = linfo;
            put_block(cd, 0, ldc_u, mu, nu, &cb);
            put_block(fd, 0, ldf_u, mu, nu, &fb);
            if dscale != zero {
                *dif = if ijob == 1 || ijob == 3 {
                    sqrt_dif(2 * m * n, dscale, dsum)
                } else {
                    sqrt_dif(pq, dscale, dsum)
                };
            }
            round_end!(iround);
        }
        return Ok(info);
    }
    // blocked: partition rows of A and columns of B into blocks
    let iw = iwork.get_data_mut();
    let (mut p, mut i) = (0usize, 1usize);
    let (mbu, nbu) = (mb0 as usize, nb0 as usize);
    loop {
        if i > mu {
            break;
        }
        p += 1;
        iw[p - 1] = i as i32;
        i += mbu;
        if i >= mu {
            break;
        }
        if !cplx && ad[ia(i, i - 1)] != tzero {
            i += 1;
        }
    }
    iw[p] = m + 1;
    if iw[p - 1] == iw[p] {
        p -= 1;
    }
    let mut q = p + 1;
    let mut j = 1usize;
    loop {
        if j > nu {
            break;
        }
        q += 1;
        iw[q - 1] = j as i32;
        j += nbu;
        if j >= nu {
            break;
        }
        if !cplx && bd[ib(j, j - 1)] != tzero {
            j += 1;
        }
    }
    iw[q] = n + 1;
    if iw[q - 1] == iw[q] {
        q -= 1;
    }
    // DSCAL of the parts of C and F touched by a rescale of one block solve
    let rescale =
        |cd: &mut [T], fd: &mut [T], scaloc: R, is: usize, js: usize, ie: usize, je: usize| {
            let s = T::from_real(scaloc);
            for k in 1..js {
                for r in 1..=mu {
                    cd[ic(r, k)] = s * cd[ic(r, k)];
                    fd[iff(r, k)] = s * fd[iff(r, k)];
                }
            }
            for k in js..=je {
                for r in 1..is {
                    cd[ic(r, k)] = s * cd[ic(r, k)];
                    fd[iff(r, k)] = s * fd[iff(r, k)];
                }
            }
            for k in js..=je {
                for r in ie + 1..=mu {
                    cd[ic(r, k)] = s * cd[ic(r, k)];
                    fd[iff(r, k)] = s * fd[iff(r, k)];
                }
            }
            for k in je + 1..=nu {
                for r in 1..=mu {
                    cd[ic(r, k)] = s * cd[ic(r, k)];
                    fd[iff(r, k)] = s * fd[iff(r, k)];
                }
            }
        };
    let mut pq;
    let mut dsum_l = one;
    let mut dscale_l = zero;
    let mut scaloc = one;
    let m1 = T::from_real(-one);
    let p1 = T::from_real(one);
    if notran {
        for iround in 1..=isolve {
            dscale_l = zero;
            dsum_l = one;
            pq = 0;
            *scale = one;
            for j in p + 2..=q {
                let js = iw[j - 1] as usize;
                let je = (iw[j] - 1) as usize;
                let nb = je - js + 1;
                for i in (1..=p).rev() {
                    let is = iw[i - 1] as usize;
                    let ie = (iw[i] - 1) as usize;
                    let mb = ie - is + 1;
                    let ab = block(ad, ia(is, is), lda_u, mb, mb);
                    let bb = block(bd, ib(js, js), ldb_u, nb, nb);
                    let db = block(dd, id(is, is), ldd_u, mb, mb);
                    let eb = block(ed, ie_(js, js), lde_u, nb, nb);
                    let mut cb = block(cd, ic(is, js), ldc_u, mb, nb);
                    let mut fb = block(fd, iff(is, js), ldf_u, mb, nb);
                    let (linfo, ppqq) = tgsy2(
                        trans,
                        ifunc,
                        mb as i32,
                        nb as i32,
                        &ab,
                        &bb,
                        &mut cb,
                        &db,
                        &eb,
                        &mut fb,
                        &mut scaloc,
                        &mut dsum_l,
                        &mut dscale_l,
                    )?;
                    put_block(cd, ic(is, js), ldc_u, mb, nb, &cb);
                    put_block(fd, iff(is, js), ldf_u, mb, nb, &fb);
                    if linfo > 0 {
                        info = linfo;
                    }
                    pq += ppqq;
                    if scaloc != one {
                        rescale(cd, fd, scaloc, is, js, ie, je);
                        *scale = *scale * scaloc;
                    }
                    if i > 1 {
                        gemm_w(
                            gemm,
                            Trans::NoTranspose,
                            Trans::NoTranspose,
                            is - 1,
                            nb,
                            mb,
                            m1,
                            ad,
                            ia(1, is),
                            lda_u,
                            block(cd, ic(is, js), ldc_u, mb, nb).get_data(),
                            0,
                            mb.max(1),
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
                            m1,
                            dd,
                            id(1, is),
                            ldd_u,
                            block(cd, ic(is, js), ldc_u, mb, nb).get_data(),
                            0,
                            mb.max(1),
                            fd,
                            iff(1, js),
                            ldf_u,
                        );
                    }
                    if j < q {
                        gemm_w(
                            gemm,
                            Trans::NoTranspose,
                            Trans::NoTranspose,
                            mb,
                            nu - je,
                            nb,
                            p1,
                            block(fd, iff(is, js), ldf_u, mb, nb).get_data(),
                            0,
                            mb.max(1),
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
                            p1,
                            block(fd, iff(is, js), ldf_u, mb, nb).get_data(),
                            0,
                            mb.max(1),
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
            if dscale_l != zero {
                *dif = if ijob == 1 || ijob == 3 {
                    sqrt_dif(2 * m * n, dscale_l, dsum_l)
                } else {
                    sqrt_dif(pq, dscale_l, dsum_l)
                };
            }
            round_end!(iround);
        }
    } else {
        *scale = one;
        let tt = ctrans;
        for i in 1..=p {
            let is = iw[i - 1] as usize;
            let ie = (iw[i] - 1) as usize;
            let mb = ie - is + 1;
            for j in (p + 2..=q).rev() {
                let js = iw[j - 1] as usize;
                let je = (iw[j] - 1) as usize;
                let nb = je - js + 1;
                let ab = block(ad, ia(is, is), lda_u, mb, mb);
                let bb = block(bd, ib(js, js), ldb_u, nb, nb);
                let db = block(dd, id(is, is), ldd_u, mb, mb);
                let eb = block(ed, ie_(js, js), lde_u, nb, nb);
                let mut cb = block(cd, ic(is, js), ldc_u, mb, nb);
                let mut fb = block(fd, iff(is, js), ldf_u, mb, nb);
                let (linfo, _ppqq) = tgsy2(
                    trans,
                    ifunc,
                    mb as i32,
                    nb as i32,
                    &ab,
                    &bb,
                    &mut cb,
                    &db,
                    &eb,
                    &mut fb,
                    &mut scaloc,
                    &mut dsum_l,
                    &mut dscale_l,
                )?;
                put_block(cd, ic(is, js), ldc_u, mb, nb, &cb);
                put_block(fd, iff(is, js), ldf_u, mb, nb, &fb);
                if linfo > 0 {
                    info = linfo;
                }
                if scaloc != one {
                    rescale(cd, fd, scaloc, is, js, ie, je);
                    *scale = *scale * scaloc;
                }
                if j > p + 2 {
                    gemm_w(
                        gemm,
                        Trans::NoTranspose,
                        tt,
                        mb,
                        js - 1,
                        nb,
                        p1,
                        block(cd, ic(is, js), ldc_u, mb, nb).get_data(),
                        0,
                        mb.max(1),
                        bd,
                        ib(1, js),
                        ldb_u,
                        fd,
                        iff(is, 1),
                        ldf_u,
                    );
                    gemm_w(
                        gemm,
                        Trans::NoTranspose,
                        tt,
                        mb,
                        js - 1,
                        nb,
                        p1,
                        block(fd, iff(is, js), ldf_u, mb, nb).get_data(),
                        0,
                        mb.max(1),
                        ed,
                        ie_(1, js),
                        lde_u,
                        fd,
                        iff(is, 1),
                        ldf_u,
                    );
                }
                if i < p {
                    gemm_w(
                        gemm,
                        tt,
                        Trans::NoTranspose,
                        mu - ie,
                        nb,
                        mb,
                        m1,
                        ad,
                        ia(is, ie + 1),
                        lda_u,
                        block(cd, ic(is, js), ldc_u, mb, nb).get_data(),
                        0,
                        mb.max(1),
                        cd,
                        ic(ie + 1, js),
                        ldc_u,
                    );
                    gemm_w(
                        gemm,
                        tt,
                        Trans::NoTranspose,
                        mu - ie,
                        nb,
                        mb,
                        m1,
                        dd,
                        id(is, ie + 1),
                        ldd_u,
                        block(fd, iff(is, js), ldf_u, mb, nb).get_data(),
                        0,
                        mb.max(1),
                        cd,
                        ic(ie + 1, js),
                        ldc_u,
                    );
                }
            }
        }
    }
    let _ = (dsum_l, dscale_l);
    wd[0] = T::from_real(R::from(lwmin).unwrap());
    Ok(info)
}
