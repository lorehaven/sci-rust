//! Equality-constrained least squares and the Gauss-Markov model: `gglse`, `ggglm`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gglse` solves `min ||c - A·x||_2` subject to `B·x = d` with `A` `m`-by-`n`
//! and `B` `p`-by-`n`, by the generalized RQ factorization. `ggglm` solves
//! `min ||y||_2` subject to `d = A·x + B·y` with `A` `n`-by-`m` and `B`
//! `n`-by-`p`, by the generalized QR factorization.
//!
//! # Arguments
//! - `m`, `n`, `p`, `a`, `lda`, `b`, `ldb`, `c`, `d`, `x` (`y`): The problem
//!   and its solution; `a`, `b`, `c` and `d` are overwritten.
//! - `work`: `lwork` is its length, at least `m + n + p`; `work(1)` returns
//!   the optimal length. The `*_work_size` functions give the query result.
//!
//! # Errors
//! The dimensions, `lda`, `ldb` and the length of `work`.
//!
//! # Returns
//! `Ok(info)`: 1 when `B` (`gglse`) or the triangular factor of the second
//! block (`ggglm`) is singular, 2 when `A` is.

#![allow(
    clippy::assign_op_pattern,
    clippy::branches_sharing_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cognitive_complexity,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::if_same_then_else,
    clippy::many_single_char_names,
    clippy::missing_const_for_fn,
    clippy::needless_late_init,
    clippy::needless_range_loop,
    clippy::range_minus_one,
    clippy::range_plus_one,
    clippy::semicolon_if_nothing_returned,
    clippy::similar_names,
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_wraps,
    clippy::useless_let_if_seq
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::axpy::axpy_loop;
use crate::blas::gemv::gemv;
use crate::blas::trmv::trmv;
use crate::error::{LapackError, Result};
use crate::ggqrf::{cggqrf, cggrqf, dggqrf, dggrqf, ormqr_lwkopt, sggqrf, sggrqf, zggqrf, zggrqf};
use crate::ilaenv::ilaenv;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lange::{clange, dlange, slange, zlange};
use crate::lascl::{clascl, dlascl, slascl, zlascl};
use crate::options::{Diag, MatrixType, Norm, Side, Trans, Uplo};
use crate::ormqr::{cunmqr, dormqr, sormqr, zunmqr};
use crate::ormrq::{cunmrq, dormrq, sormrq, zunmrq};
use crate::trtrs::trtrs_kernel;

type Fa<T> = FortranArray<T>;

/// A 1-D array holding `s` (padded to at least one element).
fn fa1<T: Number>(s: &[T]) -> Fa<T> {
    if s.is_empty() {
        FortranArray::new(&[T::zero()], &[1])
    } else {
        FortranArray::new(s, &[s.len()])
    }
}

/// `s` as a `rows`-by-`cols` array, padded with zeros past the end of `s`.
fn fa2<T: Number>(s: &[T], rows: usize, cols: usize) -> Fa<T> {
    let (r, c) = (rows.max(1), cols.max(1));
    let mut v = s[..s.len().min(r * c)].to_vec();
    v.resize(r * c, T::zero());
    FortranArray::new(&v, &[r, c])
}

/// Writes the leading `len` entries of `src` back into `dst`.
fn put<T: Number>(dst: &mut [T], src: &Fa<T>, len: usize) {
    dst[..len].copy_from_slice(&src.get_data()[..len]);
}

/// Fortran `EXPONENT(x)`: `e` with `x = f * 2^e`, `0.5 <= |f| < 1` (0 for zero).
fn fexponent<R: RealScalar>(x: R) -> i32 {
    if x == R::zero() || !x.is_finite() {
        return 0;
    }
    let (m, e, _) = num_core::Float::integer_decode(x);
    i32::from(e) + (64 - m.leading_zeros() as i32)
}

/// Fortran `SCALE(ONE, k)`, i.e. `2^k`, built by exact doublings/halvings.
fn pow2<R: RealScalar>(k: i32) -> R {
    let two = R::one() + R::one();
    let step = if k >= 0 { two } else { R::one() / two };
    let mut r = R::one();
    for _ in 0..k.unsigned_abs() {
        r = r * step;
    }
    r
}

/// The power of two that brings a norm's exponent into `[isml, ibig]`; zero,
/// infinite and NaN norms take no part (shift 0).
fn range_shift<R: RealScalar>(nrm: R, isml: i32, ibig: i32) -> i32 {
    if nrm > R::zero() && nrm <= <R as num_core::Float>::max_value() {
        let e = fexponent(nrm);
        if e < isml {
            return isml - e;
        } else if e > ibig {
            return ibig - e;
        }
    }
    0
}

/// `v := 2^k-style real factor * v`.
fn scale_by<T: Scalar>(v: &mut [T], f: T::Real) {
    for x in v {
        *x = x.scale_real(f);
    }
}

macro_rules! gglse_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $ggrqf:ident, $mqr:ident, $mrq:ident, $trans:expr,
     $pq:literal, $pr:literal, $pm:literal, $pmr:literal, $lange:ident, $lascl:ident, $lamch:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            m: i32, n: i32, p: i32, a: &mut Fa<$t>, lda: i32, b: &mut Fa<$t>, ldb: i32,
            c: &mut Fa<$t>, d: &mut Fa<$t>, x: &mut Fa<$t>, work: &mut Fa<$t>,
        ) -> Result<i32> {
            type Rl = <$t as Scalar>::Real;
            let lwork = work.len() as i32;
            let mn = m.min(n);
            if m < 0 {
                return Err(LapackError::invalid_argument(1, "M must be non-negative"));
            } else if n < 0 {
                return Err(LapackError::invalid_argument(2, "N must be non-negative"));
            } else if p < 0 || p > n || p < n - m {
                return Err(LapackError::invalid_argument(3, "P must satisfy N-M <= P <= N"));
            } else if lda < 1.max(m) {
                return Err(LapackError::invalid_argument(5, "LDA must be at least max(1, M)"));
            } else if ldb < 1.max(p) {
                return Err(LapackError::invalid_argument(7, "LDB must be at least max(1, P)"));
            }
            let lwkmin = if n == 0 { 1 } else { m + n + p };
            if lwork < lwkmin {
                return Err(LapackError::invalid_argument(12, "LWORK is too small"));
            }
            let lwkopt = $size(m, n, p);
            work.get_data_mut()[0] = <$t as Scalar>::from_real(<<$t as Scalar>::Real as num_core::NumCast>::from(lwkopt).unwrap());
            if n == 0 {
                return Ok(0);
            }
            let (mu, nu, pu, mnu) = (m as usize, n as usize, p as usize, mn as usize);
            let (lda_u, ldb_u) = (lda as usize, ldb as usize);
            let one = <$t as num_core::One>::one();
            let neg1 = one.scale_real(-<<$t as Scalar>::Real as num_core::One>::one());
            let lw2 = (lwork - p - mn) as usize;
            let zero = <$t as num_core::Zero>::zero();
            let mut tau1 = fa1(&vec![zero; pu]);
            let mut tau2 = fa1(&vec![zero; mnu]);
            let mut w2 = fa1(&vec![zero; lw2]);
            // Scale A, B, c and d by powers of two so their largest entries
            // lie in [SMLNUM, BIGNUM); x carries 2^KT and the residual
            // 2^(KA+KT) until the end.
            let smlnum: Rl = $lamch(MachineParam::SafeMin) / $lamch(MachineParam::Precision);
            let bignum: Rl = <Rl as num_core::One>::one() / smlnum;
            let (isml, ibig) = (fexponent(smlnum), fexponent(bignum) - 1);
            let mut rwk = FortranArray::new(&[<Rl as num_core::Zero>::zero()], &[1]);
            let anrm = $lange(Norm::Max, m, n, a, lda, &mut rwk);
            let ka = range_shift(anrm, isml, ibig);
            if ka != 0 {
                $lascl(MatrixType::General, 0, 0, pow2(0.max(-ka)), pow2(0.max(ka)), m, n, a, lda)?;
            }
            let bnrm = $lange(Norm::Max, p, n, b, ldb, &mut rwk);
            let kb = range_shift(bnrm, isml, ibig);
            if kb != 0 {
                $lascl(MatrixType::General, 0, 0, pow2(0.max(-kb)), pow2(0.max(kb)), p, n, b, ldb)?;
            }
            let cnrm = $lange(Norm::Max, m, 1, &fa2(c.get_data(), mu, 1), 1.max(m), &mut rwk);
            let dnrm = $lange(Norm::Max, p, 1, &fa2(d.get_data(), pu, 1), 1.max(p), &mut rwk);
            let huge_c = <Rl as num_core::Float>::max_value();
            let ic = if cnrm > <Rl as num_core::Zero>::zero() && cnrm <= huge_c { fexponent(cnrm) + ka } else { -i32::MAX };
            let id = if dnrm > <Rl as num_core::Zero>::zero() && dnrm <= huge_c { fexponent(dnrm) + kb } else { -i32::MAX };
            let iu = ic.max(id);
            let kt = if iu > ibig {
                ibig - iu
            } else if iu < isml && iu != -i32::MAX {
                isml - iu
            } else {
                0
            };
            if ka + kt != 0 {
                scale_by(&mut c.get_data_mut()[..mu], pow2::<Rl>(ka + kt));
            }
            if kb + kt != 0 {
                scale_by(&mut d.get_data_mut()[..pu], pow2::<Rl>(kb + kt));
            }
            $ggrqf(p, m, n, b, ldb, &mut tau1, a, lda, &mut tau2, &mut w2)?;
            {
                let wk = work.get_data_mut();
                wk[..pu].copy_from_slice(&tau1.get_data()[..pu]);
                wk[pu..pu + mnu].copy_from_slice(&tau2.get_data()[..mnu]);
            }
            let mut lopt = w2.get_data()[0].real_part() as i32;
            // C := Q^H * C
            {
                let mut cw = fa2(c.get_data(), mu, 1);
                $mqr(Side::Left, $trans, m, 1, mn, a, lda, &tau2, &mut cw, 1.max(m), &mut w2)?;
                put(c.get_data_mut(), &cw, mu);
            }
            lopt = lopt.max(ormqr_lwkopt($pm, Side::Left, $trans, m, 1, mn));
            if p > 0 {
                let off = (nu - pu) * ldb_u;
                let info = trtrs_kernel(
                    Uplo::Upper, Trans::NoTranspose, Diag::NonUnit, pu, 1,
                    &b.get_data()[off..], ldb_u, d.get_data_mut(), pu,
                );
                if info > 0 {
                    return Ok(1);
                }
                {
                    let dd = d.get_data().to_vec();
                    x.get_data_mut()[nu - pu..nu].copy_from_slice(&dd[..pu]);
                }
                let aw = fa2(&a.get_data()[(nu - pu) * lda_u..], lda_u, pu);
                let dv = fa1(&d.get_data()[..pu]);
                let mut cv = fa1(&c.get_data()[..nu - pu]);
                gemv(Trans::NoTranspose, n - p, p, neg1, &aw, lda, &dv, 1, one, &mut cv, 1)?;
                put(c.get_data_mut(), &cv, nu - pu);
            }
            if n > p {
                let info = trtrs_kernel(
                    Uplo::Upper, Trans::NoTranspose, Diag::NonUnit, nu - pu, 1,
                    a.get_data(), lda_u, c.get_data_mut(), nu - pu,
                );
                if info > 0 {
                    return Ok(2);
                }
                let cc = c.get_data().to_vec();
                x.get_data_mut()[..nu - pu].copy_from_slice(&cc[..nu - pu]);
            }
            let nr;
            if m < n {
                nr = m + p - n;
                if nr > 0 {
                    let nru = nr as usize;
                    let aw = fa2(&a.get_data()[(nu - pu) + mu * lda_u..], lda_u, nu - mu);
                    let dv = fa1(&d.get_data()[nru..nru + (nu - mu)]);
                    let mut cv = fa1(&c.get_data()[nu - pu..nu - pu + nru]);
                    gemv(Trans::NoTranspose, nr, n - m, neg1, &aw, lda, &dv, 1, one, &mut cv, 1)?;
                    c.get_data_mut()[nu - pu..nu - pu + nru].copy_from_slice(&cv.get_data()[..nru]);
                }
            } else {
                nr = p;
            }
            if nr > 0 {
                let nru = nr as usize;
                let off = (nu - pu) + (nu - pu) * lda_u;
                let aw = fa2(&a.get_data()[off..], lda_u, nru);
                let mut dv = fa1(&d.get_data()[..nru]);
                trmv(Uplo::Upper, Trans::NoTranspose, Diag::NonUnit, nr, &aw, lda, &mut dv, 1)?;
                put(d.get_data_mut(), &dv, nru);
                let dd = d.get_data()[..nru].to_vec();
                axpy_loop(neg1, &dd, &mut c.get_data_mut()[nu - pu..nu - pu + nru]);
            }
            {
                let mut xw = fa2(x.get_data(), nu, 1);
                $mrq(Side::Left, $trans, n, 1, p, b, ldb, &tau1, &mut xw, n, &mut w2)?;
                put(x.get_data_mut(), &xw, nu);
            }
            // undo the scaling: x carries 2^KT, the residual c(N-P+1:M) 2^(KA+KT)
            if kt != 0 {
                scale_by(&mut x.get_data_mut()[..nu], pow2::<Rl>(-kt));
            }
            if ka + kt != 0 && m + p > n {
                let (lo, len) = (nu - pu, (m + p - n) as usize);
                scale_by(&mut c.get_data_mut()[lo..lo + len], pow2::<Rl>(-ka - kt));
            }
            let w = p + mn + lopt.max(w2.get_data()[0].real_part() as i32);
            work.get_data_mut()[0] = <$t as Scalar>::from_real(<<$t as Scalar>::Real as num_core::NumCast>::from(w).unwrap());
            Ok(0)
        }

        /// The `work` length of the reference's workspace query.
        #[must_use]
        pub fn $size(m: i32, n: i32, p: i32) -> i32 {
            if n == 0 {
                return 1;
            }
            let nb1 = ilaenv(1, $pq, " ", m, n, -1, -1);
            let nb2 = ilaenv(1, $pr, " ", m, n, -1, -1);
            let nb3 = ilaenv(1, $pm, " ", m, n, p, -1);
            let nb4 = ilaenv(1, $pmr, " ", m, n, p, -1);
            let nb = nb1.max(nb2).max(nb3).max(nb4);
            p + m.min(n) + m.max(n) * nb
        }
    };
}

gglse_wrapper!(
    /// Real Single Precision implementation of `gglse`
    sgglse,
    sgglse_work_size,
    f32,
    sggrqf,
    sormqr,
    sormrq,
    Trans::Transpose,
    "SGEQRF",
    "SGERQF",
    "SORMQR",
    "SORMRQ",
    slange,
    slascl,
    slamch
);
gglse_wrapper!(
    /// Real Double Precision implementation of `gglse`
    dgglse,
    dgglse_work_size,
    f64,
    dggrqf,
    dormqr,
    dormrq,
    Trans::Transpose,
    "DGEQRF",
    "DGERQF",
    "DORMQR",
    "DORMRQ",
    dlange,
    dlascl,
    dlamch
);
gglse_wrapper!(
    /// Complex Single Precision implementation of `gglse`
    cgglse,
    cgglse_work_size,
    Complex<f32>,
    cggrqf,
    cunmqr,
    cunmrq,
    Trans::ConjugateTranspose,
    "CGEQRF",
    "CGERQF",
    "CUNMQR",
    "CUNMRQ",
    clange,
    clascl,
    slamch
);
gglse_wrapper!(
    /// Complex Double Precision implementation of `gglse`
    zgglse,
    zgglse_work_size,
    Complex<f64>,
    zggrqf,
    zunmqr,
    zunmrq,
    Trans::ConjugateTranspose,
    "ZGEQRF",
    "ZGERQF",
    "ZUNMQR",
    "ZUNMRQ",
    zlange,
    zlascl,
    dlamch
);

macro_rules! ggglm_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $ggqrf:ident, $mqr:ident, $mrq:ident, $trans:expr,
     $pq:literal, $pr:literal, $pm:literal, $pmr:literal, $lange:ident, $lascl:ident, $lamch:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            n: i32, m: i32, p: i32, a: &mut Fa<$t>, lda: i32, b: &mut Fa<$t>, ldb: i32,
            d: &mut Fa<$t>, x: &mut Fa<$t>, y: &mut Fa<$t>, work: &mut Fa<$t>,
        ) -> Result<i32> {
            type Rl = <$t as Scalar>::Real;
            let lwork = work.len() as i32;
            let np = n.min(p);
            if n < 0 {
                return Err(LapackError::invalid_argument(1, "N must be non-negative"));
            } else if m < 0 || m > n {
                return Err(LapackError::invalid_argument(2, "M must satisfy 0 <= M <= N"));
            } else if p < 0 || p < n - m {
                return Err(LapackError::invalid_argument(3, "P must satisfy P >= N-M"));
            } else if lda < 1.max(n) {
                return Err(LapackError::invalid_argument(5, "LDA must be at least max(1, N)"));
            } else if ldb < 1.max(n) {
                return Err(LapackError::invalid_argument(7, "LDB must be at least max(1, N)"));
            }
            let lwkmin = if n == 0 { 1 } else { m + n + p };
            if lwork < lwkmin {
                return Err(LapackError::invalid_argument(12, "LWORK is too small"));
            }
            let lwkopt = $size(n, m, p);
            work.get_data_mut()[0] = <$t as Scalar>::from_real(<<$t as Scalar>::Real as num_core::NumCast>::from(lwkopt).unwrap());
            let zero = <$t as num_core::Zero>::zero();
            let (nu, mu, pu, npu) = (n as usize, m as usize, p as usize, np as usize);
            if n == 0 {
                for v in &mut x.get_data_mut()[..mu] {
                    *v = zero;
                }
                for v in &mut y.get_data_mut()[..pu] {
                    *v = zero;
                }
                return Ok(0);
            }
            let (lda_u, ldb_u) = (lda as usize, ldb as usize);
            let one = <$t as num_core::One>::one();
            let neg1 = one.scale_real(-<<$t as Scalar>::Real as num_core::One>::one());
            let lw2 = (lwork - m - np) as usize;
            let mut taua = fa1(&vec![zero; mu]);
            let mut taub = fa1(&vec![zero; npu]);
            let mut w2 = fa1(&vec![zero; lw2]);
            // Scale A, B and d by powers of two so their largest entries lie
            // in [SMLNUM, BIGNUM); x and y are rescaled at the end.
            let smlnum: Rl = $lamch(MachineParam::SafeMin) / $lamch(MachineParam::Precision);
            let bignum: Rl = <Rl as num_core::One>::one() / smlnum;
            let (isml, ibig) = (fexponent(smlnum), fexponent(bignum) - 1);
            let mut rwk = FortranArray::new(&[<Rl as num_core::Zero>::zero()], &[1]);
            let anrm = $lange(Norm::Max, n, m, a, lda, &mut rwk);
            let ka = range_shift(anrm, isml, ibig);
            if ka != 0 {
                $lascl(MatrixType::General, 0, 0, pow2(0.max(-ka)), pow2(0.max(ka)), n, m, a, lda)?;
            }
            let bnrm = $lange(Norm::Max, n, p, b, ldb, &mut rwk);
            let kb = range_shift(bnrm, isml, ibig);
            if kb != 0 {
                $lascl(MatrixType::General, 0, 0, pow2(0.max(-kb)), pow2(0.max(kb)), n, p, b, ldb)?;
            }
            let dnrm = $lange(Norm::Max, n, 1, &fa2(d.get_data(), nu, 1), n, &mut rwk);
            let kd = range_shift(dnrm, isml, ibig);
            if kd != 0 {
                scale_by(&mut d.get_data_mut()[..nu], pow2::<Rl>(kd));
            }
            $ggqrf(n, m, p, a, lda, &mut taua, b, ldb, &mut taub, &mut w2)?;
            {
                let wk = work.get_data_mut();
                wk[..mu].copy_from_slice(&taua.get_data()[..mu]);
                wk[mu..mu + npu].copy_from_slice(&taub.get_data()[..npu]);
            }
            let mut lopt = w2.get_data()[0].real_part() as i32;
            // D := Q^H * D
            {
                let mut dw = fa2(d.get_data(), nu, 1);
                $mqr(Side::Left, $trans, n, 1, m, a, lda, &taua, &mut dw, 1.max(n), &mut w2)?;
                put(d.get_data_mut(), &dw, nu);
            }
            lopt = lopt.max(ormqr_lwkopt($pm, Side::Left, $trans, n, 1, m));
            if n > m {
                let off = mu + (mu + pu - nu) * ldb_u;
                let nm = nu - mu;
                let info = trtrs_kernel(
                    Uplo::Upper, Trans::NoTranspose, Diag::NonUnit, nm, 1,
                    &b.get_data()[off..], ldb_u, &mut d.get_data_mut()[mu..], nm,
                );
                if info > 0 {
                    return Ok(1);
                }
                let dd = d.get_data()[mu..mu + nm].to_vec();
                y.get_data_mut()[mu + pu - nu..mu + pu - nu + nm].copy_from_slice(&dd);
            }
            for v in &mut y.get_data_mut()[..mu + pu - nu] {
                *v = zero;
            }
            {
                let nm = nu - mu;
                let bw = fa2(&b.get_data()[(mu + pu - nu) * ldb_u..], ldb_u, nm);
                let yv = fa1(&y.get_data()[mu + pu - nu..mu + pu - nu + nm]);
                let mut dv = fa1(&d.get_data()[..mu]);
                gemv(Trans::NoTranspose, m, n - m, neg1, &bw, ldb, &yv, 1, one, &mut dv, 1)?;
                put(d.get_data_mut(), &dv, mu);
            }
            if m > 0 {
                let info = trtrs_kernel(
                    Uplo::Upper, Trans::NoTranspose, Diag::NonUnit, mu, 1,
                    a.get_data(), lda_u, d.get_data_mut(), mu,
                );
                if info > 0 {
                    return Ok(2);
                }
                let dd = d.get_data()[..mu].to_vec();
                x.get_data_mut()[..mu].copy_from_slice(&dd);
            }
            {
                let off = (1.max(n - p + 1) - 1) as usize;
                let bw = fa2(&b.get_data()[off..], ldb_u, 1.max(npu));
                let mut yw = fa2(y.get_data(), pu, 1);
                $mrq(Side::Left, $trans, p, 1, np, &bw, ldb, &taub, &mut yw, 1.max(p), &mut w2)?;
                put(y.get_data_mut(), &yw, pu);
            }
            if ka != kd {
                scale_by(&mut x.get_data_mut()[..mu], pow2::<Rl>(ka - kd));
            }
            if kb != kd {
                scale_by(&mut y.get_data_mut()[..pu], pow2::<Rl>(kb - kd));
            }
            let w = m + np + lopt.max(w2.get_data()[0].real_part() as i32);
            work.get_data_mut()[0] = <$t as Scalar>::from_real(<<$t as Scalar>::Real as num_core::NumCast>::from(w).unwrap());
            Ok(0)
        }

        /// The `work` length of the reference's workspace query.
        #[must_use]
        pub fn $size(n: i32, m: i32, p: i32) -> i32 {
            if n == 0 {
                return 1;
            }
            let nb1 = ilaenv(1, $pq, " ", n, m, -1, -1);
            let nb2 = ilaenv(1, $pr, " ", n, m, -1, -1);
            let nb3 = ilaenv(1, $pm, " ", n, m, p, -1);
            let nb4 = ilaenv(1, $pmr, " ", n, m, p, -1);
            let nb = nb1.max(nb2).max(nb3).max(nb4);
            m + n.min(p) + n.max(p) * nb
        }
    };
}

ggglm_wrapper!(
    /// Real Single Precision implementation of `ggglm`
    sggglm,
    sggglm_work_size,
    f32,
    sggqrf,
    sormqr,
    sormrq,
    Trans::Transpose,
    "SGEQRF",
    "SGERQF",
    "SORMQR",
    "SORMRQ",
    slange,
    slascl,
    slamch
);
ggglm_wrapper!(
    /// Real Double Precision implementation of `ggglm`
    dggglm,
    dggglm_work_size,
    f64,
    dggqrf,
    dormqr,
    dormrq,
    Trans::Transpose,
    "DGEQRF",
    "DGERQF",
    "DORMQR",
    "DORMRQ",
    dlange,
    dlascl,
    dlamch
);
ggglm_wrapper!(
    /// Complex Single Precision implementation of `ggglm`
    cggglm,
    cggglm_work_size,
    Complex<f32>,
    cggqrf,
    cunmqr,
    cunmrq,
    Trans::ConjugateTranspose,
    "CGEQRF",
    "CGERQF",
    "CUNMQR",
    "CUNMRQ",
    clange,
    clascl,
    slamch
);
ggglm_wrapper!(
    /// Complex Double Precision implementation of `ggglm`
    zggglm,
    zggglm_work_size,
    Complex<f64>,
    zggqrf,
    zunmqr,
    zunmrq,
    Trans::ConjugateTranspose,
    "ZGEQRF",
    "ZGERQF",
    "ZUNMQR",
    "ZUNMRQ",
    zlange,
    zlascl,
    dlamch
);
