//! Swaps adjacent diagonal blocks of a generalized Schur pair
//! (`tgex2`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `tgex2` swaps adjacent diagonal blocks `(A11, B11)` and `(A22, B22)` of
//! sizes `n1` and `n2` (each 1 or 2) at position `j1` of the upper
//! quasi-triangular pair `(A, B)` by an orthogonal equivalence, optionally
//! updating `Q` and `Z`. The swap is accepted only if a weak and a strong
//! stability test pass.
//!
//! # Arguments
//! - `wantq`, `wantz`: Whether to update `Q` / `Z`.
//! - `n`, `a`, `lda`, `b`, `ldb`, `q`, `ldq`, `z`, `ldz`: The pair and the
//!   accumulated transformations.
//! - `j1`, `n1`, `n2`: Position and sizes of the blocks.
//! - `work`: At least `max(1, n * (n1 + n2), 2 * (n1 + n2)^2)` entries.
//!
//! # Errors
//! Validates `work` (16).
//!
//! # Returns
//! `Ok(0)` on success, `Ok(1)` if the swap was rejected (the pair is left
//! unchanged).

#![allow(
    clippy::explicit_iter_loop,
    clippy::unnecessary_wraps,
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
    clippy::manual_memcpy,
    clippy::excessive_precision,
    clippy::large_stack_arrays,
    clippy::struct_field_names,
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
use crate::blas::rot::{crot, zrot};
use crate::error::{LapackError, Result};
use crate::geqr2::{dgeqr2, sgeqr2};
use crate::gerq2::{dgerq2, sgerq2};
use crate::helpers::blocks::{block, put_block, vget, vput};
use crate::helpers::jacobi::Ops;
use crate::lagv2::{dlagv2, slagv2};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lartg::{clartg, lartg, zlartg};
use crate::lassq::{classq, dlassq, slassq, zlassq};
use crate::options::{Side, Trans};
use crate::org2r::{dorg2r, sorg2r};
use crate::orgr2::{dorgr2, sorgr2};
use crate::orm2r::{dorm2r, sorm2r};
use crate::ormrq::{dormr2, sormr2};
use crate::tgsy2::{dtgsy2, stgsy2};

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
type Lassq<R> = fn(i32, &FortranArray<R>, i32, &mut R, &mut R);
type Geqr2<R> = fn(
    i32,
    i32,
    &mut FortranArray<R>,
    i32,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
) -> Result<()>;
type Org<R> = fn(
    i32,
    i32,
    i32,
    &mut FortranArray<R>,
    i32,
    &FortranArray<R>,
    &mut FortranArray<R>,
) -> Result<()>;
type Orm<R> = fn(
    Side,
    Trans,
    i32,
    i32,
    i32,
    &FortranArray<R>,
    i32,
    &FortranArray<R>,
    &mut FortranArray<R>,
    i32,
    &mut FortranArray<R>,
) -> Result<()>;
type Lagv2<R> = fn(
    &mut FortranArray<R>,
    i32,
    &mut FortranArray<R>,
    i32,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    &mut R,
    &mut R,
    &mut R,
    &mut R,
);
type Tgsy2<R> = fn(
    Trans,
    i32,
    i32,
    i32,
    &FortranArray<R>,
    i32,
    &FortranArray<R>,
    i32,
    &mut FortranArray<R>,
    i32,
    &FortranArray<R>,
    i32,
    &FortranArray<R>,
    i32,
    &mut FortranArray<R>,
    i32,
    &mut R,
    &mut R,
    &mut R,
    &mut FortranArray<i32>,
    &mut i32,
) -> Result<i32>;

/// The kernels `tgex2` is built from.
struct Kit<R: RealScalar> {
    safmin: R,
    eps: R,
    gemm: Gemm<R>,
    lassq: Lassq<R>,
    geqr2: Geqr2<R>,
    gerq2: Geqr2<R>,
    org2r: Org<R>,
    orgr2: Org<R>,
    orm2r: Orm<R>,
    ormr2: Orm<R>,
    lagv2: Lagv2<R>,
    tgsy2: Tgsy2<R>,
}

macro_rules! tgex2_real_wrapper {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lam:ident, $gemm:ident, $lassq:ident, $geqr2:ident, $gerq2:ident,
     $org2r:ident, $orgr2:ident, $orm2r:ident, $ormr2:ident, $lagv2:ident, $tgsy2:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            wantq: bool, wantz: bool, n: i32, a: &mut FortranArray<$r>, lda: i32, b: &mut FortranArray<$r>, ldb: i32,
            q: &mut FortranArray<$r>, ldq: i32, z: &mut FortranArray<$r>, ldz: i32, j1: i32, n1: i32, n2: i32,
            work: &mut FortranArray<$r>,
        ) -> Result<i32> {
            let kit = Kit {
                safmin: $lam(MachineParam::SafeMin),
                eps: $lam(MachineParam::Precision),
                gemm: $gemm,
                lassq: $lassq,
                geqr2: $geqr2,
                gerq2: $gerq2,
                org2r: $org2r,
                orgr2: $orgr2,
                orm2r: $orm2r,
                ormr2: $ormr2,
                lagv2: $lagv2,
                tgsy2: $tgsy2,
            };
            tgex2_real::<$r>(wantq, wantz, n, a, lda, b, ldb, q, ldq, z, ldz, j1, n1, n2, work, &kit)
        }
    };
}

tgex2_real_wrapper!(
    /// Real Single Precision implementation of tgex2
    stgex2,
    f32,
    slamch,
    sgemm,
    slassq,
    sgeqr2,
    sgerq2,
    sorg2r,
    sorgr2,
    sorm2r,
    sormr2,
    slagv2,
    stgsy2
);
tgex2_real_wrapper!(
    /// Real Double Precision implementation of tgex2
    dtgex2,
    f64,
    dlamch,
    dgemm,
    dlassq,
    dgeqr2,
    dgerq2,
    dorg2r,
    dorgr2,
    dorm2r,
    dormr2,
    dlagv2,
    dtgsy2
);

/// `DROT` on two strided vectors of one slice.
fn rot_s<R: RealScalar>(
    d: &mut [R],
    len: usize,
    xo: usize,
    incx: usize,
    yo: usize,
    incy: usize,
    c: R,
    s: R,
) {
    for k in 0..len {
        let (xi, yi) = (xo + k * incx, yo + k * incy);
        let temp = c * d[xi] + s * d[yi];
        d[yi] = c * d[yi] - s * d[xi];
        d[xi] = temp;
    }
}

/// `xGEMM` on windows of slices (any of which may be the same one).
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
    beta: R,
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
    // the blocks are at most 4 x 4: multiply on stack copies, through views
    if ar * ac <= 16 && br * bc <= 16 && m * n <= 16 {
        let zero = R::zero();
        let (mut ab, mut bb, mut cb) = ([zero; 16], [zero; 16], [zero; 16]);
        for j in 0..ac {
            ab[j * ar..(j + 1) * ar].copy_from_slice(&a[ao + j * lda..ao + j * lda + ar]);
        }
        for j in 0..bc {
            bb[j * br..(j + 1) * br].copy_from_slice(&b[bo + j * ldb..bo + j * ldb + br]);
        }
        for j in 0..n {
            cb[j * m..(j + 1) * m].copy_from_slice(&c[co + j * ldc..co + j * ldc + m]);
        }
        let _ = crate::blas::gemm::gemm(
            ta,
            tb,
            m as i32,
            n as i32,
            k as i32,
            alpha,
            &MatRef::new(&ab, ar.max(1), ar, ac),
            ar.max(1) as i32,
            &MatRef::new(&bb, br.max(1), br, bc),
            br.max(1) as i32,
            beta,
            &mut MatMut::new(&mut cb, m.max(1), m, n),
            m.max(1) as i32,
        );
        for j in 0..n {
            c[co + j * ldc..co + j * ldc + m].copy_from_slice(&cb[j * m..(j + 1) * m]);
        }
        return;
    }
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
        beta,
        &mut cm,
        m.max(1) as i32,
    );
    put_block(c, co, ldc, m, n, &cm);
}

/// Squared-sum norm `dscale * sqrt(dsum)` of the `len` entries of `x` (unit stride).
fn ssq_norm<R: RealScalar>(lassq: Lassq<R>, x: &[R], len: usize) -> R {
    let (mut dscale, mut dsum) = (R::zero(), R::one());
    let xv = FortranArray::new(&x[..len.max(1)], &[len.max(1)]);
    lassq(len as i32, &xv, 1, &mut dscale, &mut dsum);
    dscale * dsum.sqrt()
}

#[allow(clippy::too_many_arguments)]
fn tgex2_real<R: RealScalar + Ops>(
    wantq: bool,
    wantz: bool,
    n: i32,
    a: &mut FortranArray<R>,
    lda: i32,
    b: &mut FortranArray<R>,
    ldb: i32,
    q: &mut FortranArray<R>,
    ldq: i32,
    z: &mut FortranArray<R>,
    ldz: i32,
    j1: i32,
    n1: i32,
    n2: i32,
    work: &mut FortranArray<R>,
    kit: &Kit<R>,
) -> Result<i32> {
    if n <= 1 || n1 <= 0 || n2 <= 0 {
        return Ok(0);
    }
    if n1 > n || j1 + n1 > n {
        return Ok(0);
    }
    let m = n1 + n2;
    let lwork = work.get_data().len() as i32;
    if lwork < 1.max(n * m).max(m * m * 2) {
        return Err(LapackError::invalid_argument(16, "LWORK is too small"));
    }
    let (zero, one) = (R::zero(), R::one());
    let twenty = R::from(20.0).unwrap();
    let (mu, nu, n1u, n2u, j1u) = (
        m as usize,
        n as usize,
        n1 as usize,
        n2 as usize,
        j1 as usize,
    );
    let (lda_u, ldb_u, ldq_u, ldz_u) = (lda as usize, ldb as usize, ldq as usize, ldz as usize);
    const LDST: usize = 4;
    let ix = |i: usize, j: usize| (i - 1) + (j - 1) * LDST;
    let (ad, bd, qd, zd) = (
        a.get_data_mut(),
        b.get_data_mut(),
        q.get_data_mut(),
        z.get_data_mut(),
    );
    let w = work.get_data_mut();
    let ia = |i: usize, j: usize| (i - 1) + (j - 1) * lda_u;
    let ib = |i: usize, j: usize| (i - 1) + (j - 1) * ldb_u;
    let mut li = [zero; 16];
    let mut ir = [zero; 16];
    let mut s = [zero; 16];
    let mut t = [zero; 16];
    for j in 1..=mu {
        for i in 1..=mu {
            s[ix(i, j)] = ad[ia(j1u + i - 1, j1u + j - 1)];
            t[ix(i, j)] = bd[ib(j1u + i - 1, j1u + j - 1)];
        }
    }
    let eps = kit.eps;
    let smlnum = kit.safmin / eps;
    // Frobenius norms of the diagonal-block pair
    let cpy_to_work = |w: &mut [R], src: &[R], off: usize| {
        for j in 0..mu {
            for i in 0..mu {
                w[off + i + j * mu] = src[i + j * LDST];
            }
        }
    };
    cpy_to_work(w, &s, 0);
    let dnorma = ssq_norm(kit.lassq, w, mu * mu);
    cpy_to_work(w, &t, 0);
    let dnormb = ssq_norm(kit.lassq, w, mu * mu);
    let thresha = (twenty * eps * dnorma).max(smlnum);
    let threshb = (twenty * eps * dnormb).max(smlnum);
    // the strong stability test: || A - Li * S * Ir' || and || B - Li * T * Ir' ||
    let strong_test = |w: &mut [R],
                       ad: &[R],
                       bd: &[R],
                       li: &[R],
                       ir: &[R],
                       s: &[R],
                       t: &[R],
                       trans_ir: Trans|
     -> bool {
        let mm = mu * mu;
        let gem = kit.gemm;
        let mut sa_b = [zero; 2];
        for (which, (src, mat)) in [(ad, s), (bd, t)].into_iter().enumerate() {
            let (ldsrc, off) = if which == 0 {
                (lda_u, ia(j1u, j1u))
            } else {
                (ldb_u, ib(j1u, j1u))
            };
            for j in 0..mu {
                for i in 0..mu {
                    w[mm + i + j * mu] = src[off + i + j * ldsrc];
                }
            }
            gemm_w(
                gem,
                Trans::NoTranspose,
                Trans::NoTranspose,
                mu,
                mu,
                mu,
                one,
                li,
                0,
                LDST,
                mat,
                0,
                LDST,
                zero,
                w,
                0,
                mu,
            );
            let wcopy = w[..mu * mu].to_vec();
            gemm_w(
                gem,
                Trans::NoTranspose,
                trans_ir,
                mu,
                mu,
                mu,
                -one,
                &wcopy,
                0,
                mu,
                ir,
                0,
                LDST,
                one,
                w,
                mm,
                mu,
            );
            sa_b[which] = ssq_norm(kit.lassq, &w[mm..], mm);
        }
        sa_b[0] <= thresha && sa_b[1] <= threshb
    };
    let mut fail = false;
    'work: {
        if mu == 2 {
            let f = s[ix(2, 2)] * t[ix(1, 1)] - t[ix(2, 2)] * s[ix(1, 1)];
            let g = s[ix(2, 2)] * t[ix(1, 2)] - t[ix(2, 2)] * s[ix(1, 2)];
            let mut sa = s[ix(2, 2)].abs() * t[ix(1, 1)].abs();
            let mut sb = s[ix(1, 1)].abs() * t[ix(2, 2)].abs();
            let (mut c1, mut s1, mut ddum) = (zero, zero, zero);
            lartg(f, g, &mut c1, &mut s1, &mut ddum);
            ir[ix(1, 2)] = c1;
            ir[ix(1, 1)] = s1;
            ir[ix(2, 1)] = -ir[ix(1, 2)];
            ir[ix(2, 2)] = ir[ix(1, 1)];
            rot_s(
                &mut s,
                2,
                ix(1, 1),
                1,
                ix(1, 2),
                1,
                ir[ix(1, 1)],
                ir[ix(2, 1)],
            );
            rot_s(
                &mut t,
                2,
                ix(1, 1),
                1,
                ix(1, 2),
                1,
                ir[ix(1, 1)],
                ir[ix(2, 1)],
            );
            let (mut cl, mut sl) = (zero, zero);
            if sa >= sb {
                lartg(s[ix(1, 1)], s[ix(2, 1)], &mut cl, &mut sl, &mut ddum);
            } else {
                lartg(t[ix(1, 1)], t[ix(2, 1)], &mut cl, &mut sl, &mut ddum);
            }
            li[ix(1, 1)] = cl;
            li[ix(2, 1)] = sl;
            rot_s(
                &mut s,
                2,
                ix(1, 1),
                LDST,
                ix(2, 1),
                LDST,
                li[ix(1, 1)],
                li[ix(2, 1)],
            );
            rot_s(
                &mut t,
                2,
                ix(1, 1),
                LDST,
                ix(2, 1),
                LDST,
                li[ix(1, 1)],
                li[ix(2, 1)],
            );
            li[ix(2, 2)] = li[ix(1, 1)];
            li[ix(1, 2)] = -li[ix(2, 1)];
            let weak = s[ix(2, 1)].abs() <= thresha && t[ix(2, 1)].abs() <= threshb;
            if !weak {
                fail = true;
                break 'work;
            }
            // WANDS: strong stability test
            if !strong_test(w, ad, bd, &li, &ir, &s, &t, Trans::Transpose) {
                fail = true;
                break 'work;
            }
            let (c_ir, s_ir) = (ir[ix(1, 1)], ir[ix(2, 1)]);
            let (c_li, s_li) = (li[ix(1, 1)], li[ix(2, 1)]);
            rot_s(ad, j1u + 1, ia(1, j1u), 1, ia(1, j1u + 1), 1, c_ir, s_ir);
            rot_s(bd, j1u + 1, ib(1, j1u), 1, ib(1, j1u + 1), 1, c_ir, s_ir);
            rot_s(
                ad,
                nu - j1u + 1,
                ia(j1u, j1u),
                lda_u,
                ia(j1u + 1, j1u),
                lda_u,
                c_li,
                s_li,
            );
            rot_s(
                bd,
                nu - j1u + 1,
                ib(j1u, j1u),
                ldb_u,
                ib(j1u + 1, j1u),
                ldb_u,
                c_li,
                s_li,
            );
            ad[ia(j1u + 1, j1u)] = zero;
            bd[ib(j1u + 1, j1u)] = zero;
            if wantz {
                rot_s(zd, nu, (j1u - 1) * ldz_u, 1, j1u * ldz_u, 1, c_ir, s_ir);
            }
            if wantq {
                rot_s(qd, nu, (j1u - 1) * ldq_u, 1, j1u * ldq_u, 1, c_li, s_li);
            }
            return Ok(0);
        }
        // general case: swap blocks of order n1 and n2 (n1 + n2 = 3 or 4)
        for jj in 1..=n2u {
            for ii in 1..=n1u {
                li[ix(ii, jj)] = t[ix(ii, n1u + jj)];
                ir[ix(n2u + ii, n1u + jj)] = s[ix(ii, n1u + jj)];
            }
        }
        // DTGSY2('N', 0, N1, N2, S, S(N1+1,N1+1), IR(N2+1,N1+1), T, T(N1+1,N1+1), LI, ...)
        let (scale, linfo);
        {
            let sa_ = block(&s, 0, LDST, n1u, n1u);
            let sb_ = block(&s, ix(n1u + 1, n1u + 1), LDST, n2u, n2u);
            let mut cc = block(&ir, ix(n2u + 1, n1u + 1), LDST, n1u, n2u);
            let ta_ = block(&t, 0, LDST, n1u, n1u);
            let tb_ = block(&t, ix(n1u + 1, n1u + 1), LDST, n2u, n2u);
            let mut ff = block(&li, 0, LDST, n1u, n2u);
            let (mut sc, mut dsum, mut dscale) = (zero, one, zero);
            let mut iw = FortranArray::new(&[0i32; 6], &[6]);
            let mut idum = 0;
            let info2 = (kit.tgsy2)(
                Trans::NoTranspose,
                0,
                n1,
                n2,
                &sa_,
                n1.max(1),
                &sb_,
                n2.max(1),
                &mut cc,
                n1.max(1),
                &ta_,
                n1.max(1),
                &tb_,
                n2.max(1),
                &mut ff,
                n1.max(1),
                &mut sc,
                &mut dsum,
                &mut dscale,
                &mut iw,
                &mut idum,
            )?;
            put_block(&mut ir, ix(n2u + 1, n1u + 1), LDST, n1u, n2u, &cc);
            put_block(&mut li, 0, LDST, n1u, n2u, &ff);
            scale = sc;
            linfo = info2;
        }
        if linfo != 0 {
            fail = true;
            break 'work;
        }
        for i in 1..=n2u {
            for k in 1..=n1u {
                li[ix(k, i)] = -one * li[ix(k, i)];
            }
            li[ix(n1u + i, i)] = scale;
        }
        let mut taul = FortranArray::new(&[zero; 4], &[4]);
        let mut taur = FortranArray::new(&[zero; 4], &[4]);
        let mut wk = FortranArray::new(&[zero; 8], &[8]);
        {
            let mut lm = block(&li, 0, LDST, mu, mu);
            (kit.geqr2)(m, n2, &mut lm, m, &mut taul, &mut wk)?;
            (kit.org2r)(m, m, n2, &mut lm, m, &taul, &mut wk)?;
            put_block(&mut li, 0, LDST, mu, mu, &lm);
        }
        for i in 1..=n1u {
            ir[ix(n2u + i, i)] = scale;
        }
        {
            let mut sub = block(&ir, ix(n2u + 1, 1), LDST, n1u, mu);
            (kit.gerq2)(n1, m, &mut sub, n1, &mut taur, &mut wk)?;
            put_block(&mut ir, ix(n2u + 1, 1), LDST, n1u, mu, &sub);
            let mut im = block(&ir, 0, LDST, mu, mu);
            (kit.orgr2)(m, m, n1, &mut im, m, &taur, &mut wk)?;
            put_block(&mut ir, 0, LDST, mu, mu, &im);
        }
        let mm = mu * mu;
        let gem = kit.gemm;
        let (nn, nt) = (Trans::NoTranspose, Trans::Transpose);
        gemm_w(
            gem,
            Trans::Transpose,
            nn,
            mu,
            mu,
            mu,
            one,
            &li,
            0,
            LDST,
            &s,
            0,
            LDST,
            zero,
            w,
            0,
            mu,
        );
        let wc = w[..mu * mu].to_vec();
        gemm_w(
            gem, nn, nt, mu, mu, mu, one, &wc, 0, mu, &ir, 0, LDST, zero, &mut s, 0, LDST,
        );
        gemm_w(
            gem,
            Trans::Transpose,
            nn,
            mu,
            mu,
            mu,
            one,
            &li,
            0,
            LDST,
            &t,
            0,
            LDST,
            zero,
            w,
            0,
            mu,
        );
        let wc = w[..mu * mu].to_vec();
        gemm_w(
            gem, nn, nt, mu, mu, mu, one, &wc, 0, mu, &ir, 0, LDST, zero, &mut t, 0, LDST,
        );
        let mut scpy = s;
        let mut tcpy = t;
        let ircop = ir;
        let mut licop = li;
        // RQ factorization of T
        let mut taur2 = FortranArray::new(&[zero; 4], &[4]);
        {
            let mut tm = block(&t, 0, LDST, mu, mu);
            (kit.gerq2)(m, m, &mut tm, m, &mut taur2, &mut wk)?;
            put_block(&mut t, 0, LDST, mu, mu, &tm);
        }
        {
            let tm = block(&t, 0, LDST, mu, mu);
            let mut sm = block(&s, 0, LDST, mu, mu);
            (kit.ormr2)(
                Side::Right,
                Trans::Transpose,
                m,
                m,
                m,
                &tm,
                m,
                &taur2,
                &mut sm,
                m,
                &mut wk,
            )?;
            put_block(&mut s, 0, LDST, mu, mu, &sm);
            let mut im = block(&ir, 0, LDST, mu, mu);
            (kit.ormr2)(
                Side::Left,
                Trans::NoTranspose,
                m,
                m,
                m,
                &tm,
                m,
                &taur2,
                &mut im,
                m,
                &mut wk,
            )?;
            put_block(&mut ir, 0, LDST, mu, mu, &im);
        }
        let (mut dscale, mut dsum) = (zero, one);
        for i in 1..=n2u {
            let col: Vec<R> = (0..n1u).map(|k| s[ix(n2u + 1 + k, i)]).collect();
            let xv = FortranArray::new(&col, &[n1u]);
            (kit.lassq)(n1, &xv, 1, &mut dscale, &mut dsum);
        }
        let brqa21 = dscale * dsum.sqrt();
        let mut taul2 = FortranArray::new(&[zero; 4], &[4]);
        {
            let mut tm = block(&tcpy, 0, LDST, mu, mu);
            (kit.geqr2)(m, m, &mut tm, m, &mut taul2, &mut wk)?;
            put_block(&mut tcpy, 0, LDST, mu, mu, &tm);
        }
        {
            let tm = block(&tcpy, 0, LDST, mu, mu);
            let mut sm = block(&scpy, 0, LDST, mu, mu);
            (kit.orm2r)(
                Side::Left,
                Trans::Transpose,
                m,
                m,
                m,
                &tm,
                m,
                &taul2,
                &mut sm,
                m,
                &mut wk,
            )?;
            put_block(&mut scpy, 0, LDST, mu, mu, &sm);
            let mut lm = block(&licop, 0, LDST, mu, mu);
            (kit.orm2r)(
                Side::Right,
                Trans::NoTranspose,
                m,
                m,
                m,
                &tm,
                m,
                &taul2,
                &mut lm,
                m,
                &mut wk,
            )?;
            put_block(&mut licop, 0, LDST, mu, mu, &lm);
        }
        let (mut dscale, mut dsum) = (zero, one);
        for i in 1..=n2u {
            let col: Vec<R> = (0..n1u).map(|k| scpy[ix(n2u + 1 + k, i)]).collect();
            let xv = FortranArray::new(&col, &[n1u]);
            (kit.lassq)(n1, &xv, 1, &mut dscale, &mut dsum);
        }
        let bqra21 = dscale * dsum.sqrt();
        if bqra21 <= brqa21 && bqra21 <= thresha {
            s = scpy;
            t = tcpy;
            ir = ircop;
            li = licop;
        } else if brqa21 >= thresha {
            fail = true;
            break 'work;
        }
        // zero the strictly lower part of T
        for j in 1..mu {
            for i in j + 1..=mu {
                t[ix(i, j)] = zero;
            }
        }
        if !strong_test(w, ad, bd, &li, &ir, &s, &t, Trans::NoTranspose) {
            fail = true;
            break 'work;
        }
        // accept the swap: write S, T back and form the transformation matrices
        for jj in 1..=n2u {
            for ii in 1..=n1u {
                s[ix(n2u + ii, jj)] = zero;
            }
        }
        for j in 1..=mu {
            for i in 1..=mu {
                ad[ia(j1u + i - 1, j1u + j - 1)] = s[ix(i, j)];
                bd[ib(j1u + i - 1, j1u + j - 1)] = t[ix(i, j)];
            }
        }
        t = [zero; 16];
        for x in w[..mm].iter_mut() {
            *x = zero;
        }
        w[0] = one;
        t[ix(1, 1)] = one;
        let (mut ar2, mut ai2, mut be2) = (
            FortranArray::new(&[zero; 2], &[2]),
            FortranArray::new(&[zero; 2], &[2]),
            FortranArray::new(&[zero; 2], &[2]),
        );
        if n2u > 1 {
            let mut ab = block(ad, ia(j1u, j1u), lda_u, 2, 2);
            let mut bb = block(bd, ib(j1u, j1u), ldb_u, 2, 2);
            let (mut csl, mut snl, mut csr, mut snr) = (zero, zero, zero, zero);
            (kit.lagv2)(
                &mut ab, 2, &mut bb, 2, &mut ar2, &mut ai2, &mut be2, &mut csl, &mut snl, &mut csr,
                &mut snr,
            );
            put_block(ad, ia(j1u, j1u), lda_u, 2, 2, &ab);
            put_block(bd, ib(j1u, j1u), ldb_u, 2, 2, &bb);
            w[0] = csl;
            w[1] = snl;
            t[ix(1, 1)] = csr;
            t[ix(2, 1)] = snr;
            w[mu] = -w[1];
            w[mu + 1] = w[0];
            t[ix(n2u, n2u)] = t[ix(1, 1)];
            t[ix(1, 2)] = -t[ix(2, 1)];
        }
        w[mm - 1] = one;
        t[ix(mu, mu)] = one;
        if n1u > 1 {
            let o = j1u + n2u;
            let mut ab = block(ad, ia(o, o), lda_u, 2, 2);
            let mut bb = block(bd, ib(o, o), ldb_u, 2, 2);
            let (mut csl, mut snl, mut csr, mut snr) = (zero, zero, zero, zero);
            let (mut tr, mut tl, mut bt) = (
                FortranArray::new(&[zero; 2], &[2]),
                FortranArray::new(&[zero; 2], &[2]),
                FortranArray::new(&[zero; 2], &[2]),
            );
            (kit.lagv2)(
                &mut ab, 2, &mut bb, 2, &mut tr, &mut tl, &mut bt, &mut csl, &mut snl, &mut csr,
                &mut snr,
            );
            put_block(ad, ia(o, o), lda_u, 2, 2, &ab);
            put_block(bd, ib(o, o), ldb_u, 2, 2, &bb);
            w[n2u * mu + n2u] = csl;
            w[n2u * mu + n2u + 1] = snl;
            t[ix(n2u + 1, n2u + 1)] = csr;
            t[ix(mu, mu - 1)] = snr;
            w[mm - 1] = w[n2u * mu + n2u];
            w[mm - 2] = -w[n2u * mu + n2u + 1];
            t[ix(mu, mu)] = t[ix(n2u + 1, n2u + 1)];
            t[ix(mu - 1, mu)] = -t[ix(mu, mu - 1)];
        }
        // A(J1:J1+N2-1, J1+N2:J1+M-1) := W' * A(...)
        let o2 = ia(j1u, j1u + n2u);
        let o2b = ib(j1u, j1u + n2u);
        let wc = w[..mu * mu].to_vec();
        gemm_w(
            gem,
            Trans::Transpose,
            nn,
            n2u,
            n1u,
            n2u,
            one,
            &wc,
            0,
            mu,
            ad,
            o2,
            lda_u,
            zero,
            w,
            mm,
            n2u,
        );
        for jj in 0..n1u {
            for ii in 0..n2u {
                ad[o2 + ii + jj * lda_u] = w[mm + ii + jj * n2u];
            }
        }
        let wc = w[..mu * mu].to_vec();
        gemm_w(
            gem,
            Trans::Transpose,
            nn,
            n2u,
            n1u,
            n2u,
            one,
            &wc,
            0,
            mu,
            bd,
            o2b,
            ldb_u,
            zero,
            w,
            mm,
            n2u,
        );
        for jj in 0..n1u {
            for ii in 0..n2u {
                bd[o2b + ii + jj * ldb_u] = w[mm + ii + jj * n2u];
            }
        }
        let wc = w[..mu * mu].to_vec();
        gemm_w(
            gem, nn, nn, mu, mu, mu, one, &li, 0, LDST, &wc, 0, mu, zero, w, mm, mu,
        );
        for jj in 0..mu {
            for ii in 0..mu {
                li[ix(ii + 1, jj + 1)] = w[mm + ii + jj * mu];
            }
        }
        gemm_w(
            gem,
            nn,
            nn,
            n2u,
            n1u,
            n1u,
            one,
            ad,
            o2,
            lda_u,
            &t,
            ix(n2u + 1, n2u + 1),
            LDST,
            zero,
            w,
            0,
            n2u,
        );
        for jj in 0..n1u {
            for ii in 0..n2u {
                ad[o2 + ii + jj * lda_u] = w[ii + jj * n2u];
            }
        }
        gemm_w(
            gem,
            nn,
            nn,
            n2u,
            n1u,
            n1u,
            one,
            bd,
            o2b,
            ldb_u,
            &t,
            ix(n2u + 1, n2u + 1),
            LDST,
            zero,
            w,
            0,
            n2u,
        );
        for jj in 0..n1u {
            for ii in 0..n2u {
                bd[o2b + ii + jj * ldb_u] = w[ii + jj * n2u];
            }
        }
        gemm_w(
            gem,
            Trans::Transpose,
            nn,
            mu,
            mu,
            mu,
            one,
            &ir,
            0,
            LDST,
            &t,
            0,
            LDST,
            zero,
            w,
            0,
            mu,
        );
        for jj in 0..mu {
            for ii in 0..mu {
                ir[ix(ii + 1, jj + 1)] = w[ii + jj * mu];
            }
        }
        if wantq {
            gemm_w(
                gem,
                nn,
                nn,
                nu,
                mu,
                mu,
                one,
                qd,
                (j1u - 1) * ldq_u,
                ldq_u,
                &li,
                0,
                LDST,
                zero,
                w,
                0,
                nu,
            );
            for jj in 0..mu {
                for ii in 0..nu {
                    qd[(j1u - 1 + jj) * ldq_u + ii] = w[ii + jj * nu];
                }
            }
        }
        if wantz {
            gemm_w(
                gem,
                nn,
                nn,
                nu,
                mu,
                mu,
                one,
                zd,
                (j1u - 1) * ldz_u,
                ldz_u,
                &ir,
                0,
                LDST,
                zero,
                w,
                0,
                nu,
            );
            for jj in 0..mu {
                for ii in 0..nu {
                    zd[(j1u - 1 + jj) * ldz_u + ii] = w[ii + jj * nu];
                }
            }
        }
        let i = j1u + mu;
        if i <= nu {
            let cols = nu - i + 1;
            gemm_w(
                gem,
                Trans::Transpose,
                nn,
                mu,
                cols,
                mu,
                one,
                &li,
                0,
                LDST,
                ad,
                ia(j1u, i),
                lda_u,
                zero,
                w,
                0,
                mu,
            );
            for jj in 0..cols {
                for ii in 0..mu {
                    ad[ia(j1u, i) + ii + jj * lda_u] = w[ii + jj * mu];
                }
            }
            gemm_w(
                gem,
                Trans::Transpose,
                nn,
                mu,
                cols,
                mu,
                one,
                &li,
                0,
                LDST,
                bd,
                ib(j1u, i),
                ldb_u,
                zero,
                w,
                0,
                mu,
            );
            for jj in 0..cols {
                for ii in 0..mu {
                    bd[ib(j1u, i) + ii + jj * ldb_u] = w[ii + jj * mu];
                }
            }
        }
        let i = j1u - 1;
        if i > 0 {
            gemm_w(
                gem,
                nn,
                nn,
                i,
                mu,
                mu,
                one,
                ad,
                ia(1, j1u),
                lda_u,
                &ir,
                0,
                LDST,
                zero,
                w,
                0,
                i,
            );
            for jj in 0..mu {
                for ii in 0..i {
                    ad[ia(1, j1u) + ii + jj * lda_u] = w[ii + jj * i];
                }
            }
            gemm_w(
                gem,
                nn,
                nn,
                i,
                mu,
                mu,
                one,
                bd,
                ib(1, j1u),
                ldb_u,
                &ir,
                0,
                LDST,
                zero,
                w,
                0,
                i,
            );
            for jj in 0..mu {
                for ii in 0..i {
                    bd[ib(1, j1u) + ii + jj * ldb_u] = w[ii + jj * i];
                }
            }
        }
        return Ok(0);
    }
    let _ = fail;
    Ok(1)
}

type CRot<R> =
    fn(i32, &mut FortranArray<Complex<R>>, i32, &mut FortranArray<Complex<R>>, i32, R, Complex<R>);
type CLartg<R> = fn(Complex<R>, Complex<R>, &mut R, &mut Complex<R>, &mut Complex<R>);
type CLassq<R> = fn(i32, &FortranArray<Complex<R>>, i32, &mut R, &mut R);

macro_rules! tgex2_cplx_wrapper {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lam:ident, $rot:ident, $lartg:ident, $lassq:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            wantq: bool, wantz: bool, n: i32, a: &mut FortranArray<Complex<$r>>, lda: i32,
            b: &mut FortranArray<Complex<$r>>, ldb: i32, q: &mut FortranArray<Complex<$r>>, ldq: i32,
            z: &mut FortranArray<Complex<$r>>, ldz: i32, j1: i32,
        ) -> Result<i32> {
            let eps = $lam(MachineParam::Precision);
            let smlnum = $lam(MachineParam::SafeMin) / eps;
            tgex2_cplx::<$r>(wantq, wantz, n, a, lda, b, ldb, q, ldq, z, ldz, j1, eps, smlnum, $rot, $lartg, $lassq)
        }
    };
}

tgex2_cplx_wrapper!(
    /// Complex Single Precision implementation of tgex2
    ctgex2,
    f32,
    slamch,
    crot,
    clartg,
    classq
);
tgex2_cplx_wrapper!(
    /// Complex Double Precision implementation of tgex2
    ztgex2,
    f64,
    dlamch,
    zrot,
    zlartg,
    zlassq
);

/// `ZROT` on two strided vectors of one slice.
#[allow(clippy::too_many_arguments)]
fn zrot_s<R: RealScalar>(
    d: &mut [Complex<R>],
    rot: CRot<R>,
    len: usize,
    xo: usize,
    incx: usize,
    yo: usize,
    incy: usize,
    c: R,
    s: Complex<R>,
) where
    Complex<R>: Scalar<Real = R> + Number,
{
    if len == 0 {
        return;
    }
    let mut xv = vget(d, xo, incx, len);
    let mut yv = vget(d, yo, incy, len);
    rot(len as i32, &mut xv, 1, &mut yv, 1, c, s);
    vput(d, xo, incx, len, &xv);
    vput(d, yo, incy, len, &yv);
}

#[allow(clippy::too_many_arguments)]
fn tgex2_cplx<R: RealScalar>(
    wantq: bool,
    wantz: bool,
    n: i32,
    a: &mut FortranArray<Complex<R>>,
    lda: i32,
    b: &mut FortranArray<Complex<R>>,
    ldb: i32,
    q: &mut FortranArray<Complex<R>>,
    ldq: i32,
    z: &mut FortranArray<Complex<R>>,
    ldz: i32,
    j1: i32,
    eps: R,
    smlnum: R,
    rot: CRot<R>,
    lartg: CLartg<R>,
    lassq: CLassq<R>,
) -> Result<i32>
where
    Complex<R>: Scalar<Real = R> + Number,
{
    type C<R> = Complex<R>;
    if n <= 1 {
        return Ok(0);
    }
    let (zero, one) = (R::zero(), R::one());
    let czero = C::<R>::new(zero, zero);
    let twenty = R::from(20.0).unwrap();
    let (nu, j1u, lda_u, ldb_u, ldq_u, ldz_u) = (
        n as usize,
        j1 as usize,
        lda as usize,
        ldb as usize,
        ldq as usize,
        ldz as usize,
    );
    let (ad, bd, qd, zd) = (
        a.get_data_mut(),
        b.get_data_mut(),
        q.get_data_mut(),
        z.get_data_mut(),
    );
    let ia = |i: usize, j: usize| (i - 1) + (j - 1) * lda_u;
    let ib = |i: usize, j: usize| (i - 1) + (j - 1) * ldb_u;
    // S, T: 2x2 copies (column-major, ld 2)
    let mut s = [czero; 4];
    let mut t = [czero; 4];
    for j in 0..2 {
        for i in 0..2 {
            s[i + j * 2] = ad[ia(j1u + i, j1u + j)];
            t[i + j * 2] = bd[ib(j1u + i, j1u + j)];
        }
    }
    let norm = |x: &[C<R>]| {
        let (mut sc, mut su) = (zero, one);
        let xv = FortranArray::new(x, &[x.len()]);
        lassq(x.len() as i32, &xv, 1, &mut sc, &mut su);
        sc * su.sqrt()
    };
    let sa0 = norm(&s);
    let sb0 = norm(&t);
    let thresha = (twenty * eps * sa0).max(smlnum);
    let threshb = (twenty * eps * sb0).max(smlnum);
    let f = s[3] * t[0] - t[3] * s[0];
    let g = s[3] * t[2] - t[3] * s[2];
    let sa = s[3].modulus() * t[0].modulus();
    let sb = s[0].modulus() * t[3].modulus();
    let (mut cz, mut sz, mut cdum) = (zero, czero, czero);
    lartg(g, f, &mut cz, &mut sz, &mut cdum);
    sz = -sz;
    zrot_s(&mut s, rot, 2, 0, 1, 2, 1, cz, sz.conjugate());
    zrot_s(&mut t, rot, 2, 0, 1, 2, 1, cz, sz.conjugate());
    let (mut cq, mut sq) = (zero, czero);
    if sa >= sb {
        lartg(s[0], s[1], &mut cq, &mut sq, &mut cdum);
    } else {
        lartg(t[0], t[1], &mut cq, &mut sq, &mut cdum);
    }
    zrot_s(&mut s, rot, 2, 0, 2, 1, 2, cq, sq);
    zrot_s(&mut t, rot, 2, 0, 2, 1, 2, cq, sq);
    let weak = s[1].modulus() <= thresha && t[1].modulus() <= threshb;
    if !weak {
        return Ok(1);
    }
    // strong stability test: the rotated S, T must reproduce A, B
    let mut w = [czero; 8];
    w[..4].copy_from_slice(&s);
    w[4..].copy_from_slice(&t);
    zrot_s(&mut w, rot, 2, 0, 1, 2, 1, cz, -sz.conjugate());
    zrot_s(&mut w, rot, 2, 4, 1, 6, 1, cz, -sz.conjugate());
    zrot_s(&mut w, rot, 2, 0, 2, 1, 2, cq, -sq);
    zrot_s(&mut w, rot, 2, 4, 2, 5, 2, cq, -sq);
    for i in 0..2 {
        w[i] = w[i] - ad[ia(j1u + i, j1u)];
        w[i + 2] = w[i + 2] - ad[ia(j1u + i, j1u + 1)];
        w[i + 4] = w[i + 4] - bd[ib(j1u + i, j1u)];
        w[i + 6] = w[i + 6] - bd[ib(j1u + i, j1u + 1)];
    }
    let sa2 = norm(&w[..4]);
    let sb2 = norm(&w[4..]);
    if !(sa2 <= thresha && sb2 <= threshb) {
        return Ok(1);
    }
    let sconj = sz.conjugate();
    zrot_s(
        ad,
        rot,
        j1u + 1,
        ia(1, j1u),
        1,
        ia(1, j1u + 1),
        1,
        cz,
        sconj,
    );
    zrot_s(
        bd,
        rot,
        j1u + 1,
        ib(1, j1u),
        1,
        ib(1, j1u + 1),
        1,
        cz,
        sconj,
    );
    zrot_s(
        ad,
        rot,
        nu - j1u + 1,
        ia(j1u, j1u),
        lda_u,
        ia(j1u + 1, j1u),
        lda_u,
        cq,
        sq,
    );
    zrot_s(
        bd,
        rot,
        nu - j1u + 1,
        ib(j1u, j1u),
        ldb_u,
        ib(j1u + 1, j1u),
        ldb_u,
        cq,
        sq,
    );
    ad[ia(j1u + 1, j1u)] = czero;
    bd[ib(j1u + 1, j1u)] = czero;
    if wantz {
        zrot_s(zd, rot, nu, (j1u - 1) * ldz_u, 1, j1u * ldz_u, 1, cz, sconj);
    }
    if wantq {
        zrot_s(
            qd,
            rot,
            nu,
            (j1u - 1) * ldq_u,
            1,
            j1u * ldq_u,
            1,
            cq,
            sq.conjugate(),
        );
    }
    Ok(0)
}
