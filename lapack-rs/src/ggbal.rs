//! Balances a pair of general matrices (`ggbal`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `ggbal` balances the pair `(A, B)` by permuting rows and columns to
//! isolate eigenvalues and by diagonal scaling to make their norms close.
//!
//! # Arguments
//! - `job`: `None`, `Permute`, `Scale` or `Both`.
//! - `n`, `a`, `lda`, `b`, `ldb`: The matrix pair.
//! - `lscale`, `rscale`: `[out]` the row / column permutation and scale.
//! - `work`: Scratch of at least `6 * n` entries when `job` scales.
//!
//! # Errors
//! Validates `n` (2), `lda` (4), `ldb` (6) and `work` (9).
//!
//! # Returns
//! `(ilo, ihi)`.

#![allow(
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::items_after_statements,
    clippy::useless_let_if_seq,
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

use crate::error::{LapackError, Result};
use crate::helpers::jacobi::Ops;
use crate::helpers::jsv::Jsv;
use crate::options::BalanceJob;

macro_rules! ggbal_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            job: BalanceJob, n: i32, a: &mut FortranArray<$t>, lda: i32, b: &mut FortranArray<$t>, ldb: i32,
            lscale: &mut FortranArray<$r>, rscale: &mut FortranArray<$r>, work: &mut FortranArray<$r>,
        ) -> Result<(i32, i32)> {
            ggbal(job, n, a.get_data_mut(), lda, b.get_data_mut(), ldb, lscale.get_data_mut(), rscale.get_data_mut(), work.get_data_mut())
        }
    };
}

ggbal_wrapper!(
    /// Real Single Precision implementation of ggbal
    sggbal,
    f32,
    f32
);
ggbal_wrapper!(
    /// Real Double Precision implementation of ggbal
    dggbal,
    f64,
    f64
);
ggbal_wrapper!(
    /// Complex Single Precision implementation of ggbal
    cggbal,
    Complex<f32>,
    f32
);
ggbal_wrapper!(
    /// Complex Double Precision implementation of ggbal
    zggbal,
    Complex<f64>,
    f64
);

/// Fortran `INT(x)` as x86 `cvttsd2si` computes it: truncation, with NaN and
/// out-of-range values giving the "integer indefinite" `i32::MIN`.
pub(crate) fn fint<R: RealScalar>(x: R) -> i32 {
    let t = x.trunc();
    if t.is_nan()
        || t >= R::from(2_147_483_648.0_f64).unwrap()
        || t < R::from(-2_147_483_648.0_f64).unwrap()
    {
        i32::MIN
    } else {
        t.to_i32().unwrap()
    }
}

/// `DDOT(nr, x, 1, y, 1)` on two windows of the work array (sequential sum,
/// as the reference BLAS accumulates).
fn dot<R: RealScalar>(w: &[R], xo: usize, yo: usize, nr: usize) -> R {
    let mut t = R::zero();
    for i in 0..nr {
        t = t + w[xo + i] * w[yo + i];
    }
    t
}

/// `DAXPY(nr, alpha, w(xo..), 1, w(yo..), 1)`.
fn axpy<R: RealScalar>(w: &mut [R], alpha: R, xo: usize, yo: usize, nr: usize) {
    if alpha == R::zero() {
        return;
    }
    for i in 0..nr {
        w[yo + i] = w[yo + i] + alpha * w[xo + i];
    }
}

/// `DSCAL(nr, alpha, w(xo..), 1)`.
fn scal<R: RealScalar>(w: &mut [R], alpha: R, xo: usize, nr: usize) {
    for i in 0..nr {
        w[xo + i] = alpha * w[xo + i];
    }
}

#[allow(clippy::too_many_arguments)]
fn ggbal<T, R>(
    job: BalanceJob,
    n: i32,
    a: &mut [T],
    lda: i32,
    b: &mut [T],
    ldb: i32,
    lscale: &mut [R],
    rscale: &mut [R],
    work: &mut [R],
) -> Result<(i32, i32)>
where
    T: Scalar<Real = R> + Number + Jsv,
    R: RealScalar + Ops,
{
    let bad = |p, r| Err(LapackError::invalid_argument(p, r));
    if n < 0 {
        return bad(2, "N must be non-negative");
    } else if lda < 1.max(n) {
        return bad(4, "LDA must be at least max(1, N)");
    } else if ldb < 1.max(n) {
        return bad(6, "LDB must be at least max(1, N)");
    }
    let scaling = matches!(job, BalanceJob::Scale | BalanceJob::Both);
    if scaling && n > 1 && work.len() < 6 * n as usize {
        return bad(9, "WORK must have at least 6*N entries");
    }
    let (ldau, ldbu, nu) = (lda as usize, ldb as usize, n as usize);
    let (zero, one, half) = (R::zero(), R::one(), R::from(0.5).unwrap());
    if n == 0 {
        return Ok((1, 0));
    }
    if n == 1 {
        lscale[0] = one;
        rscale[0] = one;
        return Ok((1, 1));
    }
    if job == BalanceJob::None {
        for i in 0..nu {
            lscale[i] = one;
            rscale[i] = one;
        }
        return Ok((1, n));
    }
    let tz = T::zero();
    // 1-based element access
    let ix = |i: usize, j: usize, ld: usize| (i - 1) + (j - 1) * ld;
    let nz =
        |a: &[T], b: &[T], i: usize, j: usize| a[ix(i, j, ldau)] != tz || b[ix(i, j, ldbu)] != tz;
    let mut k = 1usize;
    let mut l = nu;
    // The permutation step (labels 20-180): `m` is the target position,
    // (i, j) the row and column to bring there.
    let permute = |a: &mut [T],
                   b: &mut [T],
                   lscale: &mut [R],
                   rscale: &mut [R],
                   i: usize,
                   j: usize,
                   m: usize,
                   k: usize,
                   l: usize| {
        lscale[m - 1] = R::from(i).unwrap();
        if i != m {
            for c in k..=nu {
                a.swap(ix(i, c, ldau), ix(m, c, ldau));
                b.swap(ix(i, c, ldbu), ix(m, c, ldbu));
            }
        }
        rscale[m - 1] = R::from(j).unwrap();
        if j != m {
            for r in 1..=l {
                a.swap(ix(r, j, ldau), ix(r, m, ldau));
                b.swap(ix(r, j, ldbu), ix(r, m, ldbu));
            }
        }
    };
    let mut skip_to_190 = scaling && job == BalanceJob::Scale;
    if job != BalanceJob::Scale {
        // search for rows isolating an eigenvalue and push them down
        let mut lm1;
        'rows: loop {
            lm1 = l - 1;
            let mut hit = None;
            for i in (1..=l).rev() {
                let first = (1..=lm1).find(|&j| nz(a, b, i, j));
                let j = match first {
                    None => l,
                    Some(j0) => {
                        if (j0 + 1..=l).any(|jj| nz(a, b, i, jj)) {
                            continue;
                        }
                        j0
                    }
                };
                hit = Some((i, j));
                break;
            }
            match hit {
                None => break 'rows,
                Some((i, j)) => {
                    permute(a, b, lscale, rscale, i, j, l, k, l);
                    l = lm1;
                    if l != 1 {
                        continue 'rows;
                    }
                    rscale[0] = one;
                    lscale[0] = one;
                    skip_to_190 = true;
                    break 'rows;
                }
            }
        }
        if !skip_to_190 {
            // search for columns isolating an eigenvalue and push them left
            'cols: loop {
                let mut hit = None;
                for j in k..=l {
                    let first = (k..=lm1).find(|&i| nz(a, b, i, j));
                    let i = match first {
                        None => l,
                        Some(i0) => {
                            if (i0 + 1..=l).any(|ii| nz(a, b, ii, j)) {
                                continue;
                            }
                            i0
                        }
                    };
                    hit = Some((i, j));
                    break;
                }
                match hit {
                    None => break 'cols,
                    Some((i, j)) => {
                        permute(a, b, lscale, rscale, i, j, k, k, l);
                        k += 1;
                    }
                }
            }
        }
    }
    let (ilo, ihi) = (k, l);
    if job == BalanceJob::Permute {
        for i in ilo..=ihi {
            lscale[i - 1] = one;
            rscale[i - 1] = one;
        }
        return Ok((ilo as i32, ihi as i32));
    }
    if ilo == ihi {
        return Ok((ilo as i32, ihi as i32));
    }
    let nr = ihi - ilo + 1;
    // work(i + c*n) with 1-based i, c = 0..=5
    let wo = |c: usize, i: usize| i + c * nu - 1;
    for i in ilo..=ihi {
        rscale[i - 1] = zero;
        lscale[i - 1] = zero;
        for c in 0..6 {
            work[wo(c, i)] = zero;
        }
    }
    let sclfac = R::from(10.0).unwrap();
    let basl = sclfac.log10();
    // Column by column: every accumulator `work(4, i)` and `work(5, j)` still receives its terms in
    // the reference's order (`j` ascending for a row, `i` ascending for a column).
    for j in ilo..=ihi {
        let (acol, bcol) = (&a[ix(ilo, j, ldau)..][..nr], &b[ix(ilo, j, ldbu)..][..nr]);
        let mut w5 = work[wo(5, j)];
        for (k, (&av, &bv)) in acol.iter().zip(bcol).enumerate() {
            let ta = if av == tz {
                zero
            } else {
                av.abs1().log10() / basl
            };
            let tb = if bv == tz {
                zero
            } else {
                bv.abs1().log10() / basl
            };
            let w4 = &mut work[wo(4, ilo + k)];
            *w4 = *w4 - ta - tb;
            w5 = w5 - ta - tb;
        }
        work[wo(5, j)] = w5;
    }
    // How many of A(i,j) and B(i,j) are non-zero: fixed through the iterations, so counted once
    // (row-major for the row sums, column-major for the column sums).
    let mut cnt_row = vec![0u8; nr * nr];
    let mut cnt_col = vec![0u8; nr * nr];
    let mut kount_row = vec![0i32; nr];
    let mut kount_col = vec![0i32; nr];
    for j in ilo..=ihi {
        for i in ilo..=ihi {
            let c = u8::from(a[ix(i, j, ldau)] != tz) + u8::from(b[ix(i, j, ldbu)] != tz);
            cnt_row[(i - ilo) * nr + (j - ilo)] = c;
            cnt_col[(j - ilo) * nr + (i - ilo)] = c;
            kount_row[i - ilo] += i32::from(c);
            kount_col[j - ilo] += i32::from(c);
        }
    }
    let coef = one / R::from(2 * nr).unwrap();
    let coef2 = coef * coef;
    let coef5 = half * coef2;
    let nrp2 = nr + 2;
    let three = R::from(3.0).unwrap();
    let mut beta = zero;
    let mut pgamma = zero;
    let mut it = 1;
    loop {
        let mut gamma =
            dot(work, wo(4, ilo), wo(4, ilo), nr) + dot(work, wo(5, ilo), wo(5, ilo), nr);
        let mut ew = zero;
        let mut ewc = zero;
        for i in ilo..=ihi {
            ew = ew + work[wo(4, i)];
            ewc = ewc + work[wo(5, i)];
        }
        gamma = coef * gamma - coef2 * (ew.powi(2) + ewc.powi(2)) - coef5 * (ew - ewc).powi(2);
        if gamma == zero {
            break;
        }
        if it != 1 {
            beta = gamma / pgamma;
        }
        let t = coef5 * (ewc - three * ew);
        let tc = coef5 * (ew - three * ewc);
        scal(work, beta, wo(0, ilo), nr);
        scal(work, beta, wo(1, ilo), nr);
        axpy(work, coef, wo(4, ilo), wo(1, ilo), nr);
        axpy(work, coef, wo(5, ilo), wo(0, ilo), nr);
        for i in ilo..=ihi {
            work[wo(0, i)] = work[wo(0, i)] + tc;
            work[wo(1, i)] = work[wo(1, i)] + t;
        }
        for i in ilo..=ihi {
            let row = &cnt_row[(i - ilo) * nr..][..nr];
            let w0 = &work[wo(0, ilo)..][..nr];
            let mut sum = zero;
            for (&c, &wj) in row.iter().zip(w0) {
                if c >= 1 {
                    sum = sum + wj;
                }
                if c == 2 {
                    sum = sum + wj;
                }
            }
            work[wo(2, i)] = R::from(kount_row[i - ilo]).unwrap() * work[wo(1, i)] + sum;
        }
        for j in ilo..=ihi {
            let col = &cnt_col[(j - ilo) * nr..][..nr];
            let w1 = &work[wo(1, ilo)..][..nr];
            let mut sum = zero;
            for (&c, &wi) in col.iter().zip(w1) {
                if c >= 1 {
                    sum = sum + wi;
                }
                if c == 2 {
                    sum = sum + wi;
                }
            }
            work[wo(3, j)] = R::from(kount_col[j - ilo]).unwrap() * work[wo(0, j)] + sum;
        }
        let sum = dot(work, wo(1, ilo), wo(2, ilo), nr) + dot(work, wo(0, ilo), wo(3, ilo), nr);
        let alpha = gamma / sum;
        let mut cmax = zero;
        for i in ilo..=ihi {
            let mut cor = alpha * work[wo(1, i)];
            if cor.abs() > cmax {
                cmax = cor.abs();
            }
            lscale[i - 1] = lscale[i - 1] + cor;
            cor = alpha * work[wo(0, i)];
            if cor.abs() > cmax {
                cmax = cor.abs();
            }
            rscale[i - 1] = rscale[i - 1] + cor;
        }
        if cmax < half {
            break;
        }
        axpy(work, -alpha, wo(2, ilo), wo(4, ilo), nr);
        axpy(work, -alpha, wo(3, ilo), wo(5, ilo), nr);
        pgamma = gamma;
        it += 1;
        if it > nrp2 {
            break;
        }
    }
    let sfmin = R::safe_min();
    let sfmax = one / sfmin;
    let lsfmin = fint(sfmin.log10() / basl + one);
    let lsfmax = fint(sfmax.log10() / basl);
    let mut rowbuf: Vec<T> = Vec::with_capacity(nu);
    let mut iamax_row = |m: &[T], ld: usize, i: usize| -> R {
        rowbuf.clear();
        rowbuf.extend((ilo..=nu).map(|c| m[ix(i, c, ld)]));
        m[ix(i, T::iamax(&rowbuf) + ilo - 1, ld)].modulus()
    };
    let iamax_col = |m: &[T], ld: usize, c: usize| -> R {
        let col = &m[ix(1, c, ld)..][..ihi];
        m[ix(T::iamax(col), c, ld)].modulus()
    };
    let clamp = |x: R, hi: i32| -> i32 {
        let ir = fint(x + half.copysign(x));
        ir.max(lsfmin).min(lsfmax).min(hi)
    };
    for i in ilo..=ihi {
        let mut rab = iamax_row(a, ldau, i);
        let r2 = iamax_row(b, ldbu, i);
        if r2 > rab {
            rab = r2;
        }
        let lrab = fint((rab + sfmin).log10() / basl + one);
        let ir = clamp(lscale[i - 1], lsfmax.wrapping_sub(lrab));
        lscale[i - 1] = sclfac.powi(ir);
        let mut cab = iamax_col(a, ldau, i);
        let c2 = iamax_col(b, ldbu, i);
        if c2 > cab {
            cab = c2;
        }
        let lcab = fint((cab + sfmin).log10() / basl + one);
        let jc = clamp(rscale[i - 1], lsfmax.wrapping_sub(lcab));
        rscale[i - 1] = sclfac.powi(jc);
    }
    for i in ilo..=ihi {
        for c in ilo..=nu {
            a[ix(i, c, ldau)] = a[ix(i, c, ldau)].scale_real(lscale[i - 1]);
            b[ix(i, c, ldbu)] = b[ix(i, c, ldbu)].scale_real(lscale[i - 1]);
        }
    }
    for j in ilo..=ihi {
        for r in 1..=ihi {
            a[ix(r, j, ldau)] = a[ix(r, j, ldau)].scale_real(rscale[j - 1]);
            b[ix(r, j, ldbu)] = b[ix(r, j, ldbu)].scale_real(rscale[j - 1]);
        }
    }
    Ok((ilo as i32, ihi as i32))
}
