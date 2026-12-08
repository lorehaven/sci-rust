//! `trsyl3`: single precision complex routines.

// Literal translation of the Fortran reference: integer casts, float comparisons and constant expressions mirror it and must stay bit-identical.
#![allow(
    clippy::branches_sharing_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::eq_op,
    clippy::erasing_op,
    clippy::float_cmp,
    clippy::identity_op,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::nonminimal_bool,
    clippy::overly_complex_bool_expr
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;
use num_core::{One, Zero};

use crate::blas::gemm::cgemm;
use crate::blas::scal::csscal;
use crate::error::{LapackError, Result};
use crate::helpers::win::{mput_, mview, mwin, mwview, vput_, vwin, wview};
use crate::ilaenv::ilaenv;
use crate::lamch::MachineParam;
use crate::lamch::slamch;
use crate::lange::clange;
use crate::larmm::slarmm;
use crate::lascl::clascl;
use crate::latrs::clatrs;
use crate::options::{Diag, MatrixType, Norm, Trans, Uplo};
use crate::roundup_lwork::sroundup_lwork;
use crate::trsyl::ctrsyl;

type Fa<T> = FortranArray<T>;

/// Fortran `MAX(a, b)`.
fn fmax<X: PartialOrd>(a: X, b: X) -> X {
    if b > a { b } else { a }
}

/// Fortran `MIN(a, b)`.
fn fmin<X: PartialOrd>(a: X, b: X) -> X {
    if b < a { b } else { a }
}

const fn imax(a: i32, b: i32) -> i32 {
    if b > a { b } else { a }
}

const fn imin(a: i32, b: i32) -> i32 {
    if b < a { b } else { a }
}

/// Fortran `EXPONENT(x)`: `e` with `x = f * 2^e`, `0.5 <= |f| < 1` (0 for zero).
fn fexponent<R: RealScalar>(x: R) -> i32 {
    if x == R::zero() || !x.is_finite() {
        return 0;
    }
    let (m, e, _) = num_core::Float::integer_decode(x);
    i32::from(e) + (64 - m.leading_zeros() as i32)
}

fn neg<T: Scalar<Real = R> + Number, R: RealScalar>(x: T) -> T {
    x.scale_real(-R::one())
}

/// Complex Single Precision implementation of `ctrsyl3`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
pub fn ctrsyl3(
    trana: Trans,
    tranb: Trans,
    isgn: i32,
    m: i32,
    n: i32,
    a: &Fa<Complex<f32>>,
    lda: i32,
    b: &Fa<Complex<f32>>,
    ldb: i32,
    c: &mut Fa<Complex<f32>>,
    ldc: i32,
    swork: &mut Fa<f32>,
) -> Result<(f32, i32)> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (_czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32;

    let mut scale: f32 = zero;

    let mut i: i32;
    let mut i1: i32;
    let mut i2: i32;
    let mut iinfo: i32;
    let mut j: i32;
    let mut j1: i32;
    let mut j2: i32;
    let mut jj: i32;
    let mut k: i32;
    let mut k1: i32;
    let mut k2: i32;
    let mut l: i32;
    let mut l1: i32;
    let mut l2: i32;
    let mut ll: i32;

    let mut anrm: f32;

    let mut bnrm: f32;
    let mut cnrm: f32;
    let mut scal: f32;
    let mut scaloc: f32 = zero;
    let mut scamin: f32;

    let mut xnrm: f32;
    let mut buf: f32;

    let mut wnrm_s: Fa<f32> =
        FortranArray::new(&vec![zero; (imax(m, n)) as usize], &[(imax(m, n)) as usize]);
    let wnrm = &mut wnrm_s;
    let ldswork: i32 = swork.get_shape()[0] as i32;
    let notrna: bool = trana == Trans::NoTranspose;
    let notrnb: bool = tranb == Trans::NoTranspose;
    let nb: i32 = imax(8, ilaenv(1, "CTRSYL", "", m, n, -(1), -(1)));
    let nba: i32 = imax(1, ((m + nb) - 1) / nb);
    let nbb: i32 = imax(1, ((n + nb) - 1) / nb);
    info = 0;
    let lquery: bool = ldswork == -(1);
    if lquery {
        swork[(1_i32, 1_i32)] = fr(imax(nba, nbb));
        swork[(2_i32, 1_i32)] = fr((2 * nbb) + nba);
    }
    if !(notrna) && !(trana == Trans::ConjugateTranspose) {
        info = -(1);
    } else if !(notrnb) && !(tranb == Trans::ConjugateTranspose) {
        info = -(2);
    } else if (isgn != 1) && (isgn != -(1)) {
        info = -(3);
    } else if m < 0 {
        info = -(4);
    } else if n < 0 {
        info = -(5);
    } else if lda < imax(1, m) {
        info = -(7);
    } else if ldb < imax(1, n) {
        info = -(9);
    } else if ldc < imax(1, m) {
        info = -(11);
    }
    if info != 0 {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
    } else if lquery {
        {
            return Ok((scale, info));
        }
    }
    scale = one;
    if (m == 0) || (n == 0) {
        {
            return Ok((scale, info));
        }
    }
    if (imin(nba, nbb) == 1) || (ldswork < imax(nba, nbb)) {
        {
            let r_ = ctrsyl(trana, tranb, isgn, m, n, a, lda, b, ldb, c, ldc, &mut scale)?;
            info = r_;
        }
        {
            return Ok((scale, info));
        }
    }
    let smlnum: f32 = slamch(MachineParam::SafeMin);
    let bignum: f32 = one / smlnum;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
        l = lo_;
        while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                k = lo_;
                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                    swork[(k, l)] = one;
                    k += st_;
                }
            }
            l += st_;
        }
    }
    buf = one;
    let awrk: i32 = nbb;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
        k = lo_;
        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
            k1 = ((k - 1) * nb) + 1;
            k2 = imin(k * nb, m) + 1;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (k, nba, 1);
                l = lo_;
                while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                    l1 = ((l - 1) * nb) + 1;
                    l2 = imin(l * nb, m) + 1;
                    if notrna {
                        swork[(k, (awrk + l))] = {
                            let w2_ld = (lda).max(1);
                            let ow2_ = k1 - 1 + (l1 - 1) * (a.get_shape()[0] as i32);
                            let ow4_ = 0;

                            clange(
                                Norm::Inf,
                                k2 - k1,
                                l2 - l1,
                                &mview(
                                    a.get_data(),
                                    ow2_,
                                    w2_ld,
                                    i32::min(
                                        ((a.len() as i32
                                            - (k1 - 1 + (l1 - 1) * (a.get_shape()[0] as i32)))
                                            .max(1)
                                            + w2_ld
                                            - 1)
                                            / w2_ld,
                                        i32::max(1, l2 - l1),
                                    ),
                                ),
                                lda,
                                &mut wview(wnrm.get_data_mut(), ow4_),
                            )
                        };
                    } else {
                        swork[(l, (awrk + k))] = {
                            let w2_ld = (lda).max(1);
                            let ow2_ = k1 - 1 + (l1 - 1) * (a.get_shape()[0] as i32);
                            let ow4_ = 0;

                            clange(
                                Norm::One,
                                k2 - k1,
                                l2 - l1,
                                &mview(
                                    a.get_data(),
                                    ow2_,
                                    w2_ld,
                                    i32::min(
                                        ((a.len() as i32
                                            - (k1 - 1 + (l1 - 1) * (a.get_shape()[0] as i32)))
                                            .max(1)
                                            + w2_ld
                                            - 1)
                                            / w2_ld,
                                        i32::max(1, l2 - l1),
                                    ),
                                ),
                                lda,
                                &mut wview(wnrm.get_data_mut(), ow4_),
                            )
                        };
                    }
                    l += st_;
                }
            }
            k += st_;
        }
    }
    let bwrk: i32 = nbb + nba;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
        k = lo_;
        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
            k1 = ((k - 1) * nb) + 1;
            k2 = imin(k * nb, n) + 1;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (k, nbb, 1);
                l = lo_;
                while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                    l1 = ((l - 1) * nb) + 1;
                    l2 = imin(l * nb, n) + 1;
                    if notrnb {
                        swork[(k, (bwrk + l))] = {
                            let w2_ld = (ldb).max(1);
                            let ow2_ = k1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32);
                            let ow4_ = 0;

                            clange(
                                Norm::Inf,
                                k2 - k1,
                                l2 - l1,
                                &mview(
                                    b.get_data(),
                                    ow2_,
                                    w2_ld,
                                    i32::min(
                                        ((b.len() as i32
                                            - (k1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                            .max(1)
                                            + w2_ld
                                            - 1)
                                            / w2_ld,
                                        i32::max(1, l2 - l1),
                                    ),
                                ),
                                ldb,
                                &mut wview(wnrm.get_data_mut(), ow4_),
                            )
                        };
                    } else {
                        swork[(l, (bwrk + k))] = {
                            let w2_ld = (ldb).max(1);
                            let ow2_ = k1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32);
                            let ow4_ = 0;

                            clange(
                                Norm::One,
                                k2 - k1,
                                l2 - l1,
                                &mview(
                                    b.get_data(),
                                    ow2_,
                                    w2_ld,
                                    i32::min(
                                        ((b.len() as i32
                                            - (k1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                            .max(1)
                                            + w2_ld
                                            - 1)
                                            / w2_ld,
                                        i32::max(1, l2 - l1),
                                    ),
                                ),
                                ldb,
                                &mut wview(wnrm.get_data_mut(), ow4_),
                            )
                        };
                    }
                    l += st_;
                }
            }
            k += st_;
        }
    }
    let sgn: f32 = fr(isgn);
    let csgn: Complex<f32> = T::new(sgn, zero);
    if notrna && notrnb {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (nba, 1, -(1));
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                k1 = ((k - 1) * nb) + 1;
                k2 = imin(k * nb, m) + 1;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                    l = lo_;
                    while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                        l1 = ((l - 1) * nb) + 1;
                        l2 = imin(l * nb, n) + 1;
                        {
                            let w2_ld = (lda).max(1);
                            let w2_ = mwin(
                                a,
                                k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32),
                                w2_ld,
                                i32::min(
                                    ((a.len() as i32
                                        - (k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, k2 - k1),
                                ),
                            );
                            let w4_ld = (ldb).max(1);
                            let w4_ = mwin(
                                b,
                                l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32),
                                w4_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w4_ld
                                        - 1)
                                        / w4_ld,
                                    i32::max(1, l2 - l1),
                                ),
                            );
                            let (w6_ld, w6_c) = (
                                (ldc).max(1),
                                (((c.len() as i32
                                    - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldc).max(1)
                                    - 1)
                                    / (ldc).max(1))
                                .max(1),
                            );
                            let mut w6_ = mwin(
                                c,
                                k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, l2 - l1)),
                            );
                            let w6_o = w6_.clone();
                            let r_ = ctrsyl(
                                trana,
                                tranb,
                                isgn,
                                k2 - k1,
                                l2 - l1,
                                &w2_,
                                lda,
                                &w4_,
                                ldb,
                                &mut w6_,
                                ldc,
                                &mut scaloc,
                            )?;
                            iinfo = r_;
                            mput_(
                                c,
                                k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, l2 - l1)),
                                &w6_,
                                &w6_o,
                            );
                        }
                        info = imax(info, iinfo);
                        if (scaloc * swork[(k, l)]) == zero {
                            if scaloc == zero {
                                buf = zero;
                            } else {
                                buf *= (lit(2.0)).powi(fexponent(scaloc));
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                jj = lo_;
                                while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            swork[(ll, jj)] = fmin(
                                                bignum,
                                                swork[(ll, jj)]
                                                    / (lit(2.0)).powi(fexponent(scaloc)),
                                            );
                                            ll += st_;
                                        }
                                    }
                                    jj += st_;
                                }
                            }
                        }
                        swork[(k, l)] *= scaloc;
                        xnrm = {
                            let w2_ld = (ldc).max(1);
                            let ow2_ = k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32);
                            let ow4_ = 0;

                            clange(
                                Norm::Inf,
                                k2 - k1,
                                l2 - l1,
                                &mview(
                                    c.get_data(),
                                    ow2_,
                                    w2_ld,
                                    i32::min(
                                        ((c.len() as i32
                                            - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + w2_ld
                                            - 1)
                                            / w2_ld,
                                        i32::max(1, l2 - l1),
                                    ),
                                ),
                                ldc,
                                &mut wview(wnrm.get_data_mut(), ow4_),
                            )
                        };
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((k - 1), 1, -(1));
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                i1 = ((i - 1) * nb) + 1;
                                i2 = imin(i * nb, m) + 1;
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let ow2_ = i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32);
                                    let ow4_ = 0;

                                    clange(
                                        Norm::Inf,
                                        i2 - i1,
                                        l2 - l1,
                                        &mview(
                                            c.get_data(),
                                            ow2_,
                                            w2_ld,
                                            i32::min(
                                                ((c.len() as i32
                                                    - (i1 - 1
                                                        + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                    .max(1)
                                                    + w2_ld
                                                    - 1)
                                                    / w2_ld,
                                                i32::max(1, l2 - l1),
                                            ),
                                        ),
                                        ldc,
                                        &mut wview(wnrm.get_data_mut(), ow4_),
                                    )
                                };
                                scamin = fmin(swork[(i, l)], swork[(k, l)]);
                                cnrm *= scamin / swork[(i, l)];
                                xnrm *= scamin / swork[(k, l)];
                                anrm = swork[(i, (awrk + k))];
                                scaloc = slarmm(anrm, xnrm, cnrm);
                                if (scaloc * scamin) == zero {
                                    buf *= (lit(2.0)).powi(fexponent(scaloc));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc)),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin /= (lit(2.0)).powi(fexponent(scaloc));
                                    scaloc = scaloc / (lit(2.0)).powi(fexponent(scaloc));
                                }
                                xnrm *= scaloc;
                                scal = (scamin / swork[(k, l)]) * scaloc;
                                if scal != one {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let _w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs(1))).max(1);
                                                let ow2_ =
                                                    k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32);

                                                csscal(
                                                    k2 - k1,
                                                    scal,
                                                    &mut wview(c.get_data_mut(), ow2_),
                                                    1,
                                                );
                                            }
                                            jj += st_;
                                        }
                                    }
                                }
                                scal = (scamin / swork[(i, l)]) * scaloc;
                                if scal != one {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let _w2_n =
                                                    (1 + (((i2 - i1) - 1) * i32::abs(1))).max(1);
                                                let ow2_ =
                                                    i1 - 1 + (ll - 1) * (c.get_shape()[0] as i32);

                                                csscal(
                                                    i2 - i1,
                                                    scal,
                                                    &mut wview(c.get_data_mut(), ow2_),
                                                    1,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = scamin * scaloc;
                                swork[(i, l)] = scamin * scaloc;
                                {
                                    let w2_ld = (lda).max(1);
                                    let w4_ld = (ldc).max(1);
                                    let w4_ = mwin(
                                        c,
                                        k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32),
                                        w4_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max(l2 - l1, k2 - k1)),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let ow2_ = i1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32);
                                    let lw2_ = w2_ld;
                                    let cw2_ = i32::min(
                                        ((a.len() as i32
                                            - (i1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)))
                                            .max(1)
                                            + w2_ld
                                            - 1)
                                            / w2_ld,
                                        i32::max(1, i32::max(i2 - i1, k2 - k1)),
                                    );
                                    let ow6_ = i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32);
                                    let lw6_ = w6_ld;
                                    let cw6_ = i32::min(w6_c, i32::max(1, l2 - l1));

                                    cgemm(
                                        Trans::NoTranspose,
                                        Trans::NoTranspose,
                                        i2 - i1,
                                        l2 - l1,
                                        k2 - k1,
                                        neg(cone),
                                        &mview(a.get_data(), ow2_, lw2_, cw2_),
                                        lda,
                                        &w4_,
                                        ldc,
                                        cone,
                                        &mut mwview(c.get_data_mut(), ow6_, lw6_, cw6_),
                                        ldc,
                                    )?;
                                }
                                i += st_;
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((l + 1), nbb, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                j1 = ((j - 1) * nb) + 1;
                                j2 = imin(j * nb, n) + 1;
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let ow2_ = k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32);
                                    let ow4_ = 0;

                                    clange(
                                        Norm::Inf,
                                        k2 - k1,
                                        j2 - j1,
                                        &mview(
                                            c.get_data(),
                                            ow2_,
                                            w2_ld,
                                            i32::min(
                                                ((c.len() as i32
                                                    - (k1 - 1
                                                        + (j1 - 1) * (c.get_shape()[0] as i32)))
                                                    .max(1)
                                                    + w2_ld
                                                    - 1)
                                                    / w2_ld,
                                                i32::max(1, j2 - j1),
                                            ),
                                        ),
                                        ldc,
                                        &mut wview(wnrm.get_data_mut(), ow4_),
                                    )
                                };
                                scamin = fmin(swork[(k, j)], swork[(k, l)]);
                                cnrm *= scamin / swork[(k, j)];
                                xnrm *= scamin / swork[(k, l)];
                                bnrm = swork[(l, (bwrk + j))];
                                scaloc = slarmm(bnrm, xnrm, cnrm);
                                if (scaloc * scamin) == zero {
                                    buf *= (lit(2.0)).powi(fexponent(scaloc));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc)),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin /= (lit(2.0)).powi(fexponent(scaloc));
                                    scaloc = scaloc / (lit(2.0)).powi(fexponent(scaloc));
                                }
                                xnrm *= scaloc;
                                scal = (scamin / swork[(k, l)]) * scaloc;
                                if scal != one {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let _w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs(1))).max(1);
                                                let ow2_ =
                                                    k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32);

                                                csscal(
                                                    k2 - k1,
                                                    scal,
                                                    &mut wview(c.get_data_mut(), ow2_),
                                                    1,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                scal = (scamin / swork[(k, j)]) * scaloc;
                                if scal != one {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (j1, (j2 - 1), 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let _w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs(1))).max(1);
                                                let ow2_ =
                                                    k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32);

                                                csscal(
                                                    k2 - k1,
                                                    scal,
                                                    &mut wview(c.get_data_mut(), ow2_),
                                                    1,
                                                );
                                            }
                                            jj += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = scamin * scaloc;
                                swork[(k, j)] = scamin * scaloc;
                                {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max(k2 - k1, l2 - l1)),
                                        ),
                                    );
                                    let w4_ld = (ldb).max(1);
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let ow4_ = l1 - 1 + (j1 - 1) * (b.get_shape()[0] as i32);
                                    let lw4_ = w4_ld;
                                    let cw4_ = i32::min(
                                        ((b.len() as i32
                                            - (l1 - 1 + (j1 - 1) * (b.get_shape()[0] as i32)))
                                            .max(1)
                                            + w4_ld
                                            - 1)
                                            / w4_ld,
                                        i32::max(1, i32::max(j2 - j1, l2 - l1)),
                                    );
                                    let ow6_ = k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32);
                                    let lw6_ = w6_ld;
                                    let cw6_ = i32::min(w6_c, i32::max(1, j2 - j1));

                                    cgemm(
                                        Trans::NoTranspose,
                                        Trans::NoTranspose,
                                        k2 - k1,
                                        j2 - j1,
                                        l2 - l1,
                                        neg(csgn),
                                        &w2_,
                                        ldc,
                                        &mview(b.get_data(), ow4_, lw4_, cw4_),
                                        ldb,
                                        cone,
                                        &mut mwview(c.get_data_mut(), ow6_, lw6_, cw6_),
                                        ldc,
                                    )?;
                                }
                                j += st_;
                            }
                        }
                        l += st_;
                    }
                }
                k += st_;
            }
        }
    } else if !(notrna) && notrnb {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                k1 = ((k - 1) * nb) + 1;
                k2 = imin(k * nb, m) + 1;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                    l = lo_;
                    while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                        l1 = ((l - 1) * nb) + 1;
                        l2 = imin(l * nb, n) + 1;
                        {
                            let w2_ld = (lda).max(1);
                            let w2_ = mwin(
                                a,
                                k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32),
                                w2_ld,
                                i32::min(
                                    ((a.len() as i32
                                        - (k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, k2 - k1),
                                ),
                            );
                            let w4_ld = (ldb).max(1);
                            let w4_ = mwin(
                                b,
                                l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32),
                                w4_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w4_ld
                                        - 1)
                                        / w4_ld,
                                    i32::max(1, l2 - l1),
                                ),
                            );
                            let (w6_ld, w6_c) = (
                                (ldc).max(1),
                                (((c.len() as i32
                                    - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldc).max(1)
                                    - 1)
                                    / (ldc).max(1))
                                .max(1),
                            );
                            let mut w6_ = mwin(
                                c,
                                k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, l2 - l1)),
                            );
                            let w6_o = w6_.clone();
                            let r_ = ctrsyl(
                                trana,
                                tranb,
                                isgn,
                                k2 - k1,
                                l2 - l1,
                                &w2_,
                                lda,
                                &w4_,
                                ldb,
                                &mut w6_,
                                ldc,
                                &mut scaloc,
                            )?;
                            iinfo = r_;
                            mput_(
                                c,
                                k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, l2 - l1)),
                                &w6_,
                                &w6_o,
                            );
                        }
                        info = imax(info, iinfo);
                        if (scaloc * swork[(k, l)]) == zero {
                            if scaloc == zero {
                                buf = zero;
                            } else {
                                buf *= (lit(2.0)).powi(fexponent(scaloc));
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                jj = lo_;
                                while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            swork[(ll, jj)] = fmin(
                                                bignum,
                                                swork[(ll, jj)]
                                                    / (lit(2.0)).powi(fexponent(scaloc)),
                                            );
                                            ll += st_;
                                        }
                                    }
                                    jj += st_;
                                }
                            }
                        }
                        swork[(k, l)] *= scaloc;
                        xnrm = {
                            let w2_ld = (ldc).max(1);
                            let ow2_ = k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32);
                            let ow4_ = 0;

                            clange(
                                Norm::Inf,
                                k2 - k1,
                                l2 - l1,
                                &mview(
                                    c.get_data(),
                                    ow2_,
                                    w2_ld,
                                    i32::min(
                                        ((c.len() as i32
                                            - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + w2_ld
                                            - 1)
                                            / w2_ld,
                                        i32::max(1, l2 - l1),
                                    ),
                                ),
                                ldc,
                                &mut wview(wnrm.get_data_mut(), ow4_),
                            )
                        };
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((k + 1), nba, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                i1 = ((i - 1) * nb) + 1;
                                i2 = imin(i * nb, m) + 1;
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let ow2_ = i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32);
                                    let ow4_ = 0;

                                    clange(
                                        Norm::Inf,
                                        i2 - i1,
                                        l2 - l1,
                                        &mview(
                                            c.get_data(),
                                            ow2_,
                                            w2_ld,
                                            i32::min(
                                                ((c.len() as i32
                                                    - (i1 - 1
                                                        + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                    .max(1)
                                                    + w2_ld
                                                    - 1)
                                                    / w2_ld,
                                                i32::max(1, l2 - l1),
                                            ),
                                        ),
                                        ldc,
                                        &mut wview(wnrm.get_data_mut(), ow4_),
                                    )
                                };
                                scamin = fmin(swork[(i, l)], swork[(k, l)]);
                                cnrm *= scamin / swork[(i, l)];
                                xnrm *= scamin / swork[(k, l)];
                                anrm = swork[(i, (awrk + k))];
                                scaloc = slarmm(anrm, xnrm, cnrm);
                                if (scaloc * scamin) == zero {
                                    buf *= (lit(2.0)).powi(fexponent(scaloc));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc)),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin /= (lit(2.0)).powi(fexponent(scaloc));
                                    scaloc = scaloc / (lit(2.0)).powi(fexponent(scaloc));
                                }
                                xnrm *= scaloc;
                                scal = (scamin / swork[(k, l)]) * scaloc;
                                if scal != one {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let _w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs(1))).max(1);
                                                let ow2_ =
                                                    k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32);

                                                csscal(
                                                    k2 - k1,
                                                    scal,
                                                    &mut wview(c.get_data_mut(), ow2_),
                                                    1,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                scal = (scamin / swork[(i, l)]) * scaloc;
                                if scal != one {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let _w2_n =
                                                    (1 + (((i2 - i1) - 1) * i32::abs(1))).max(1);
                                                let ow2_ =
                                                    i1 - 1 + (ll - 1) * (c.get_shape()[0] as i32);

                                                csscal(
                                                    i2 - i1,
                                                    scal,
                                                    &mut wview(c.get_data_mut(), ow2_),
                                                    1,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = scamin * scaloc;
                                swork[(i, l)] = scamin * scaloc;
                                {
                                    let w2_ld = (lda).max(1);
                                    let w4_ld = (ldc).max(1);
                                    let w4_ = mwin(
                                        c,
                                        k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32),
                                        w4_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max(l2 - l1, k2 - k1)),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let ow2_ = k1 - 1 + (i1 - 1) * (a.get_shape()[0] as i32);
                                    let lw2_ = w2_ld;
                                    let cw2_ = i32::min(
                                        ((a.len() as i32
                                            - (k1 - 1 + (i1 - 1) * (a.get_shape()[0] as i32)))
                                            .max(1)
                                            + w2_ld
                                            - 1)
                                            / w2_ld,
                                        i32::max(1, i32::max(i2 - i1, k2 - k1)),
                                    );
                                    let ow6_ = i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32);
                                    let lw6_ = w6_ld;
                                    let cw6_ = i32::min(w6_c, i32::max(1, l2 - l1));

                                    cgemm(
                                        Trans::ConjugateTranspose,
                                        Trans::NoTranspose,
                                        i2 - i1,
                                        l2 - l1,
                                        k2 - k1,
                                        neg(cone),
                                        &mview(a.get_data(), ow2_, lw2_, cw2_),
                                        lda,
                                        &w4_,
                                        ldc,
                                        cone,
                                        &mut mwview(c.get_data_mut(), ow6_, lw6_, cw6_),
                                        ldc,
                                    )?;
                                }
                                i += st_;
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((l + 1), nbb, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                j1 = ((j - 1) * nb) + 1;
                                j2 = imin(j * nb, n) + 1;
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let ow2_ = k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32);
                                    let ow4_ = 0;

                                    clange(
                                        Norm::Inf,
                                        k2 - k1,
                                        j2 - j1,
                                        &mview(
                                            c.get_data(),
                                            ow2_,
                                            w2_ld,
                                            i32::min(
                                                ((c.len() as i32
                                                    - (k1 - 1
                                                        + (j1 - 1) * (c.get_shape()[0] as i32)))
                                                    .max(1)
                                                    + w2_ld
                                                    - 1)
                                                    / w2_ld,
                                                i32::max(1, j2 - j1),
                                            ),
                                        ),
                                        ldc,
                                        &mut wview(wnrm.get_data_mut(), ow4_),
                                    )
                                };
                                scamin = fmin(swork[(k, j)], swork[(k, l)]);
                                cnrm *= scamin / swork[(k, j)];
                                xnrm *= scamin / swork[(k, l)];
                                bnrm = swork[(l, (bwrk + j))];
                                scaloc = slarmm(bnrm, xnrm, cnrm);
                                if (scaloc * scamin) == zero {
                                    buf *= (lit(2.0)).powi(fexponent(scaloc));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc)),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin /= (lit(2.0)).powi(fexponent(scaloc));
                                    scaloc = scaloc / (lit(2.0)).powi(fexponent(scaloc));
                                }
                                xnrm *= scaloc;
                                scal = (scamin / swork[(k, l)]) * scaloc;
                                if scal != one {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let _w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs(1))).max(1);
                                                let ow2_ =
                                                    k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32);

                                                csscal(
                                                    k2 - k1,
                                                    scal,
                                                    &mut wview(c.get_data_mut(), ow2_),
                                                    1,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                scal = (scamin / swork[(k, j)]) * scaloc;
                                if scal != one {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (j1, (j2 - 1), 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let _w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs(1))).max(1);
                                                let ow2_ =
                                                    k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32);

                                                csscal(
                                                    k2 - k1,
                                                    scal,
                                                    &mut wview(c.get_data_mut(), ow2_),
                                                    1,
                                                );
                                            }
                                            jj += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = scamin * scaloc;
                                swork[(k, j)] = scamin * scaloc;
                                {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max(k2 - k1, l2 - l1)),
                                        ),
                                    );
                                    let w4_ld = (ldb).max(1);
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let ow4_ = l1 - 1 + (j1 - 1) * (b.get_shape()[0] as i32);
                                    let lw4_ = w4_ld;
                                    let cw4_ = i32::min(
                                        ((b.len() as i32
                                            - (l1 - 1 + (j1 - 1) * (b.get_shape()[0] as i32)))
                                            .max(1)
                                            + w4_ld
                                            - 1)
                                            / w4_ld,
                                        i32::max(1, i32::max(j2 - j1, l2 - l1)),
                                    );
                                    let ow6_ = k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32);
                                    let lw6_ = w6_ld;
                                    let cw6_ = i32::min(w6_c, i32::max(1, j2 - j1));

                                    cgemm(
                                        Trans::NoTranspose,
                                        Trans::NoTranspose,
                                        k2 - k1,
                                        j2 - j1,
                                        l2 - l1,
                                        neg(csgn),
                                        &w2_,
                                        ldc,
                                        &mview(b.get_data(), ow4_, lw4_, cw4_),
                                        ldb,
                                        cone,
                                        &mut mwview(c.get_data_mut(), ow6_, lw6_, cw6_),
                                        ldc,
                                    )?;
                                }
                                j += st_;
                            }
                        }
                        l += st_;
                    }
                }
                k += st_;
            }
        }
    } else if !(notrna) && !(notrnb) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                k1 = ((k - 1) * nb) + 1;
                k2 = imin(k * nb, m) + 1;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (nbb, 1, -(1));
                    l = lo_;
                    while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                        l1 = ((l - 1) * nb) + 1;
                        l2 = imin(l * nb, n) + 1;
                        {
                            let w2_ld = (lda).max(1);
                            let w2_ = mwin(
                                a,
                                k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32),
                                w2_ld,
                                i32::min(
                                    ((a.len() as i32
                                        - (k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, k2 - k1),
                                ),
                            );
                            let w4_ld = (ldb).max(1);
                            let w4_ = mwin(
                                b,
                                l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32),
                                w4_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w4_ld
                                        - 1)
                                        / w4_ld,
                                    i32::max(1, l2 - l1),
                                ),
                            );
                            let (w6_ld, w6_c) = (
                                (ldc).max(1),
                                (((c.len() as i32
                                    - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldc).max(1)
                                    - 1)
                                    / (ldc).max(1))
                                .max(1),
                            );
                            let mut w6_ = mwin(
                                c,
                                k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, l2 - l1)),
                            );
                            let w6_o = w6_.clone();
                            let r_ = ctrsyl(
                                trana,
                                tranb,
                                isgn,
                                k2 - k1,
                                l2 - l1,
                                &w2_,
                                lda,
                                &w4_,
                                ldb,
                                &mut w6_,
                                ldc,
                                &mut scaloc,
                            )?;
                            iinfo = r_;
                            mput_(
                                c,
                                k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, l2 - l1)),
                                &w6_,
                                &w6_o,
                            );
                        }
                        info = imax(info, iinfo);
                        if (scaloc * swork[(k, l)]) == zero {
                            if scaloc == zero {
                                buf = zero;
                            } else {
                                buf *= (lit(2.0)).powi(fexponent(scaloc));
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                jj = lo_;
                                while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            swork[(ll, jj)] = fmin(
                                                bignum,
                                                swork[(ll, jj)]
                                                    / (lit(2.0)).powi(fexponent(scaloc)),
                                            );
                                            ll += st_;
                                        }
                                    }
                                    jj += st_;
                                }
                            }
                        }
                        swork[(k, l)] *= scaloc;
                        xnrm = {
                            let w2_ld = (ldc).max(1);
                            let ow2_ = k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32);
                            let ow4_ = 0;

                            clange(
                                Norm::Inf,
                                k2 - k1,
                                l2 - l1,
                                &mview(
                                    c.get_data(),
                                    ow2_,
                                    w2_ld,
                                    i32::min(
                                        ((c.len() as i32
                                            - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + w2_ld
                                            - 1)
                                            / w2_ld,
                                        i32::max(1, l2 - l1),
                                    ),
                                ),
                                ldc,
                                &mut wview(wnrm.get_data_mut(), ow4_),
                            )
                        };
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((k + 1), nba, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                i1 = ((i - 1) * nb) + 1;
                                i2 = imin(i * nb, m) + 1;
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let ow2_ = i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32);
                                    let ow4_ = 0;

                                    clange(
                                        Norm::Inf,
                                        i2 - i1,
                                        l2 - l1,
                                        &mview(
                                            c.get_data(),
                                            ow2_,
                                            w2_ld,
                                            i32::min(
                                                ((c.len() as i32
                                                    - (i1 - 1
                                                        + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                    .max(1)
                                                    + w2_ld
                                                    - 1)
                                                    / w2_ld,
                                                i32::max(1, l2 - l1),
                                            ),
                                        ),
                                        ldc,
                                        &mut wview(wnrm.get_data_mut(), ow4_),
                                    )
                                };
                                scamin = fmin(swork[(i, l)], swork[(k, l)]);
                                cnrm *= scamin / swork[(i, l)];
                                xnrm *= scamin / swork[(k, l)];
                                anrm = swork[(i, (awrk + k))];
                                scaloc = slarmm(anrm, xnrm, cnrm);
                                if (scaloc * scamin) == zero {
                                    buf *= (lit(2.0)).powi(fexponent(scaloc));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc)),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin /= (lit(2.0)).powi(fexponent(scaloc));
                                    scaloc = scaloc / (lit(2.0)).powi(fexponent(scaloc));
                                }
                                xnrm *= scaloc;
                                scal = (scamin / swork[(k, l)]) * scaloc;
                                if scal != one {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let _w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs(1))).max(1);
                                                let ow2_ =
                                                    k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32);

                                                csscal(
                                                    k2 - k1,
                                                    scal,
                                                    &mut wview(c.get_data_mut(), ow2_),
                                                    1,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                scal = (scamin / swork[(i, l)]) * scaloc;
                                if scal != one {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let _w2_n =
                                                    (1 + (((i2 - i1) - 1) * i32::abs(1))).max(1);
                                                let ow2_ =
                                                    i1 - 1 + (ll - 1) * (c.get_shape()[0] as i32);

                                                csscal(
                                                    i2 - i1,
                                                    scal,
                                                    &mut wview(c.get_data_mut(), ow2_),
                                                    1,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = scamin * scaloc;
                                swork[(i, l)] = scamin * scaloc;
                                {
                                    let w2_ld = (lda).max(1);
                                    let w4_ld = (ldc).max(1);
                                    let w4_ = mwin(
                                        c,
                                        k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32),
                                        w4_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max(l2 - l1, k2 - k1)),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let ow2_ = k1 - 1 + (i1 - 1) * (a.get_shape()[0] as i32);
                                    let lw2_ = w2_ld;
                                    let cw2_ = i32::min(
                                        ((a.len() as i32
                                            - (k1 - 1 + (i1 - 1) * (a.get_shape()[0] as i32)))
                                            .max(1)
                                            + w2_ld
                                            - 1)
                                            / w2_ld,
                                        i32::max(1, i32::max(i2 - i1, k2 - k1)),
                                    );
                                    let ow6_ = i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32);
                                    let lw6_ = w6_ld;
                                    let cw6_ = i32::min(w6_c, i32::max(1, l2 - l1));

                                    cgemm(
                                        Trans::ConjugateTranspose,
                                        Trans::NoTranspose,
                                        i2 - i1,
                                        l2 - l1,
                                        k2 - k1,
                                        neg(cone),
                                        &mview(a.get_data(), ow2_, lw2_, cw2_),
                                        lda,
                                        &w4_,
                                        ldc,
                                        cone,
                                        &mut mwview(c.get_data_mut(), ow6_, lw6_, cw6_),
                                        ldc,
                                    )?;
                                }
                                i += st_;
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (l - 1), 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                j1 = ((j - 1) * nb) + 1;
                                j2 = imin(j * nb, n) + 1;
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let ow2_ = k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32);
                                    let ow4_ = 0;

                                    clange(
                                        Norm::Inf,
                                        k2 - k1,
                                        j2 - j1,
                                        &mview(
                                            c.get_data(),
                                            ow2_,
                                            w2_ld,
                                            i32::min(
                                                ((c.len() as i32
                                                    - (k1 - 1
                                                        + (j1 - 1) * (c.get_shape()[0] as i32)))
                                                    .max(1)
                                                    + w2_ld
                                                    - 1)
                                                    / w2_ld,
                                                i32::max(1, j2 - j1),
                                            ),
                                        ),
                                        ldc,
                                        &mut wview(wnrm.get_data_mut(), ow4_),
                                    )
                                };
                                scamin = fmin(swork[(k, j)], swork[(k, l)]);
                                cnrm *= scamin / swork[(k, j)];
                                xnrm *= scamin / swork[(k, l)];
                                bnrm = swork[(l, (bwrk + j))];
                                scaloc = slarmm(bnrm, xnrm, cnrm);
                                if (scaloc * scamin) == zero {
                                    buf *= (lit(2.0)).powi(fexponent(scaloc));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc)),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin /= (lit(2.0)).powi(fexponent(scaloc));
                                    scaloc = scaloc / (lit(2.0)).powi(fexponent(scaloc));
                                }
                                xnrm *= scaloc;
                                scal = (scamin / swork[(k, l)]) * scaloc;
                                if scal != one {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let _w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs(1))).max(1);
                                                let ow2_ =
                                                    k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32);

                                                csscal(
                                                    k2 - k1,
                                                    scal,
                                                    &mut wview(c.get_data_mut(), ow2_),
                                                    1,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                scal = (scamin / swork[(k, j)]) * scaloc;
                                if scal != one {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (j1, (j2 - 1), 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let _w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs(1))).max(1);
                                                let ow2_ =
                                                    k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32);

                                                csscal(
                                                    k2 - k1,
                                                    scal,
                                                    &mut wview(c.get_data_mut(), ow2_),
                                                    1,
                                                );
                                            }
                                            jj += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = scamin * scaloc;
                                swork[(k, j)] = scamin * scaloc;
                                {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max(k2 - k1, l2 - l1)),
                                        ),
                                    );
                                    let w4_ld = (ldb).max(1);
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let ow4_ = j1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32);
                                    let lw4_ = w4_ld;
                                    let cw4_ = i32::min(
                                        ((b.len() as i32
                                            - (j1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                            .max(1)
                                            + w4_ld
                                            - 1)
                                            / w4_ld,
                                        i32::max(1, i32::max(j2 - j1, l2 - l1)),
                                    );
                                    let ow6_ = k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32);
                                    let lw6_ = w6_ld;
                                    let cw6_ = i32::min(w6_c, i32::max(1, j2 - j1));

                                    cgemm(
                                        Trans::NoTranspose,
                                        Trans::ConjugateTranspose,
                                        k2 - k1,
                                        j2 - j1,
                                        l2 - l1,
                                        neg(csgn),
                                        &w2_,
                                        ldc,
                                        &mview(b.get_data(), ow4_, lw4_, cw4_),
                                        ldb,
                                        cone,
                                        &mut mwview(c.get_data_mut(), ow6_, lw6_, cw6_),
                                        ldc,
                                    )?;
                                }
                                j += st_;
                            }
                        }
                        l += st_;
                    }
                }
                k += st_;
            }
        }
    } else if notrna && !(notrnb) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (nba, 1, -(1));
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                k1 = ((k - 1) * nb) + 1;
                k2 = imin(k * nb, m) + 1;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (nbb, 1, -(1));
                    l = lo_;
                    while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                        l1 = ((l - 1) * nb) + 1;
                        l2 = imin(l * nb, n) + 1;
                        {
                            let w2_ld = (lda).max(1);
                            let w2_ = mwin(
                                a,
                                k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32),
                                w2_ld,
                                i32::min(
                                    ((a.len() as i32
                                        - (k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, k2 - k1),
                                ),
                            );
                            let w4_ld = (ldb).max(1);
                            let w4_ = mwin(
                                b,
                                l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32),
                                w4_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w4_ld
                                        - 1)
                                        / w4_ld,
                                    i32::max(1, l2 - l1),
                                ),
                            );
                            let (w6_ld, w6_c) = (
                                (ldc).max(1),
                                (((c.len() as i32
                                    - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldc).max(1)
                                    - 1)
                                    / (ldc).max(1))
                                .max(1),
                            );
                            let mut w6_ = mwin(
                                c,
                                k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, l2 - l1)),
                            );
                            let w6_o = w6_.clone();
                            let r_ = ctrsyl(
                                trana,
                                tranb,
                                isgn,
                                k2 - k1,
                                l2 - l1,
                                &w2_,
                                lda,
                                &w4_,
                                ldb,
                                &mut w6_,
                                ldc,
                                &mut scaloc,
                            )?;
                            iinfo = r_;
                            mput_(
                                c,
                                k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, l2 - l1)),
                                &w6_,
                                &w6_o,
                            );
                        }
                        info = imax(info, iinfo);
                        if (scaloc * swork[(k, l)]) == zero {
                            if scaloc == zero {
                                buf = zero;
                            } else {
                                buf *= (lit(2.0)).powi(fexponent(scaloc));
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                jj = lo_;
                                while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            swork[(ll, jj)] = fmin(
                                                bignum,
                                                swork[(ll, jj)]
                                                    / (lit(2.0)).powi(fexponent(scaloc)),
                                            );
                                            ll += st_;
                                        }
                                    }
                                    jj += st_;
                                }
                            }
                        }
                        swork[(k, l)] *= scaloc;
                        xnrm = {
                            let w2_ld = (ldc).max(1);
                            let ow2_ = k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32);
                            let ow4_ = 0;

                            clange(
                                Norm::Inf,
                                k2 - k1,
                                l2 - l1,
                                &mview(
                                    c.get_data(),
                                    ow2_,
                                    w2_ld,
                                    i32::min(
                                        ((c.len() as i32
                                            - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + w2_ld
                                            - 1)
                                            / w2_ld,
                                        i32::max(1, l2 - l1),
                                    ),
                                ),
                                ldc,
                                &mut wview(wnrm.get_data_mut(), ow4_),
                            )
                        };
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (k - 1), 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                i1 = ((i - 1) * nb) + 1;
                                i2 = imin(i * nb, m) + 1;
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let ow2_ = i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32);
                                    let ow4_ = 0;

                                    clange(
                                        Norm::Inf,
                                        i2 - i1,
                                        l2 - l1,
                                        &mview(
                                            c.get_data(),
                                            ow2_,
                                            w2_ld,
                                            i32::min(
                                                ((c.len() as i32
                                                    - (i1 - 1
                                                        + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                    .max(1)
                                                    + w2_ld
                                                    - 1)
                                                    / w2_ld,
                                                i32::max(1, l2 - l1),
                                            ),
                                        ),
                                        ldc,
                                        &mut wview(wnrm.get_data_mut(), ow4_),
                                    )
                                };
                                scamin = fmin(swork[(i, l)], swork[(k, l)]);
                                cnrm *= scamin / swork[(i, l)];
                                xnrm *= scamin / swork[(k, l)];
                                anrm = swork[(i, (awrk + k))];
                                scaloc = slarmm(anrm, xnrm, cnrm);
                                if (scaloc * scamin) == zero {
                                    buf *= (lit(2.0)).powi(fexponent(scaloc));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc)),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin /= (lit(2.0)).powi(fexponent(scaloc));
                                    scaloc = scaloc / (lit(2.0)).powi(fexponent(scaloc));
                                }
                                xnrm *= scaloc;
                                scal = (scamin / swork[(k, l)]) * scaloc;
                                if scal != one {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let _w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs(1))).max(1);
                                                let ow2_ =
                                                    k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32);

                                                csscal(
                                                    k2 - k1,
                                                    scal,
                                                    &mut wview(c.get_data_mut(), ow2_),
                                                    1,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                scal = (scamin / swork[(i, l)]) * scaloc;
                                if scal != one {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let _w2_n =
                                                    (1 + (((i2 - i1) - 1) * i32::abs(1))).max(1);
                                                let ow2_ =
                                                    i1 - 1 + (ll - 1) * (c.get_shape()[0] as i32);

                                                csscal(
                                                    i2 - i1,
                                                    scal,
                                                    &mut wview(c.get_data_mut(), ow2_),
                                                    1,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = scamin * scaloc;
                                swork[(i, l)] = scamin * scaloc;
                                {
                                    let w2_ld = (lda).max(1);
                                    let w4_ld = (ldc).max(1);
                                    let w4_ = mwin(
                                        c,
                                        k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32),
                                        w4_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max(l2 - l1, k2 - k1)),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let ow2_ = i1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32);
                                    let lw2_ = w2_ld;
                                    let cw2_ = i32::min(
                                        ((a.len() as i32
                                            - (i1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)))
                                            .max(1)
                                            + w2_ld
                                            - 1)
                                            / w2_ld,
                                        i32::max(1, i32::max(i2 - i1, k2 - k1)),
                                    );
                                    let ow6_ = i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32);
                                    let lw6_ = w6_ld;
                                    let cw6_ = i32::min(w6_c, i32::max(1, l2 - l1));

                                    cgemm(
                                        Trans::NoTranspose,
                                        Trans::NoTranspose,
                                        i2 - i1,
                                        l2 - l1,
                                        k2 - k1,
                                        neg(cone),
                                        &mview(a.get_data(), ow2_, lw2_, cw2_),
                                        lda,
                                        &w4_,
                                        ldc,
                                        cone,
                                        &mut mwview(c.get_data_mut(), ow6_, lw6_, cw6_),
                                        ldc,
                                    )?;
                                }
                                i += st_;
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (l - 1), 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                j1 = ((j - 1) * nb) + 1;
                                j2 = imin(j * nb, n) + 1;
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let ow2_ = k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32);
                                    let ow4_ = 0;

                                    clange(
                                        Norm::Inf,
                                        k2 - k1,
                                        j2 - j1,
                                        &mview(
                                            c.get_data(),
                                            ow2_,
                                            w2_ld,
                                            i32::min(
                                                ((c.len() as i32
                                                    - (k1 - 1
                                                        + (j1 - 1) * (c.get_shape()[0] as i32)))
                                                    .max(1)
                                                    + w2_ld
                                                    - 1)
                                                    / w2_ld,
                                                i32::max(1, j2 - j1),
                                            ),
                                        ),
                                        ldc,
                                        &mut wview(wnrm.get_data_mut(), ow4_),
                                    )
                                };
                                scamin = fmin(swork[(k, j)], swork[(k, l)]);
                                cnrm *= scamin / swork[(k, j)];
                                xnrm *= scamin / swork[(k, l)];
                                bnrm = swork[(l, (bwrk + j))];
                                scaloc = slarmm(bnrm, xnrm, cnrm);
                                if (scaloc * scamin) == zero {
                                    buf *= (lit(2.0)).powi(fexponent(scaloc));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc)),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin /= (lit(2.0)).powi(fexponent(scaloc));
                                    scaloc = scaloc / (lit(2.0)).powi(fexponent(scaloc));
                                }
                                xnrm *= scaloc;
                                scal = (scamin / swork[(k, l)]) * scaloc;
                                if scal != one {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let _w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs(1))).max(1);
                                                let ow2_ =
                                                    k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32);

                                                csscal(
                                                    k2 - k1,
                                                    scal,
                                                    &mut wview(c.get_data_mut(), ow2_),
                                                    1,
                                                );
                                            }
                                            jj += st_;
                                        }
                                    }
                                }
                                scal = (scamin / swork[(k, j)]) * scaloc;
                                if scal != one {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (j1, (j2 - 1), 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let _w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs(1))).max(1);
                                                let ow2_ =
                                                    k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32);

                                                csscal(
                                                    k2 - k1,
                                                    scal,
                                                    &mut wview(c.get_data_mut(), ow2_),
                                                    1,
                                                );
                                            }
                                            jj += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = scamin * scaloc;
                                swork[(k, j)] = scamin * scaloc;
                                {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max(k2 - k1, l2 - l1)),
                                        ),
                                    );
                                    let w4_ld = (ldb).max(1);
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let ow4_ = j1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32);
                                    let lw4_ = w4_ld;
                                    let cw4_ = i32::min(
                                        ((b.len() as i32
                                            - (j1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                            .max(1)
                                            + w4_ld
                                            - 1)
                                            / w4_ld,
                                        i32::max(1, i32::max(j2 - j1, l2 - l1)),
                                    );
                                    let ow6_ = k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32);
                                    let lw6_ = w6_ld;
                                    let cw6_ = i32::min(w6_c, i32::max(1, j2 - j1));

                                    cgemm(
                                        Trans::NoTranspose,
                                        Trans::ConjugateTranspose,
                                        k2 - k1,
                                        j2 - j1,
                                        l2 - l1,
                                        neg(csgn),
                                        &w2_,
                                        ldc,
                                        &mview(b.get_data(), ow4_, lw4_, cw4_),
                                        ldb,
                                        cone,
                                        &mut mwview(c.get_data_mut(), ow6_, lw6_, cw6_),
                                        ldc,
                                    )?;
                                }
                                j += st_;
                            }
                        }
                        l += st_;
                    }
                }
                k += st_;
            }
        }
    }
    scale = swork[(1_i32, 1_i32)];
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
        k = lo_;
        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                l = lo_;
                while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                    scale = fmin(scale, swork[(k, l)]);
                    l += st_;
                }
            }
            k += st_;
        }
    }
    if scale == zero {
        swork[(1_i32, 1_i32)] = fr(imax(nba, nbb));
        swork[(2_i32, 1_i32)] = fr((2 * nbb) + nba);
        {
            return Ok((scale, info));
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
        k = lo_;
        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
            k1 = ((k - 1) * nb) + 1;
            k2 = imin(k * nb, m) + 1;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                l = lo_;
                while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                    l1 = ((l - 1) * nb) + 1;
                    l2 = imin(l * nb, n) + 1;
                    scal = scale / swork[(k, l)];
                    if scal != one {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                            ll = lo_;
                            while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                {
                                    let ow2_ = k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32);

                                    csscal(k2 - k1, scal, &mut wview(c.get_data_mut(), ow2_), 1);
                                }
                                ll += st_;
                            }
                        }
                    }
                    l += st_;
                }
            }
            k += st_;
        }
    }
    if (buf != one) && (buf > zero) {
        scaloc = fmin(scale / smlnum, one / buf);
        buf *= scaloc;
        scale /= scaloc;
    }
    if (buf != one) && (buf > zero) {
        scal = fmax(
            ((c[(1_i32, 1_i32)]).real_part()).abs(),
            ((c[(1_i32, 1_i32)]).imag_part()).abs(),
        );
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    l = lo_;
                    while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                        scal = fmax(
                            fmax(scal, ((c[(k, l)]).real_part()).abs()),
                            ((c[(k, l)]).imag_part()).abs(),
                        );
                        l += st_;
                    }
                }
                k += st_;
            }
        }
        scaloc = fmin(bignum / scal, one / buf);
        buf *= scaloc;
        {
            clascl(MatrixType::General, -(1), -(1), one, scaloc, m, n, c, ldc)?;
        }
    }
    scale *= buf;
    swork[(1_i32, 1_i32)] = fr(imax(nba, nbb));
    swork[(2_i32, 1_i32)] = fr((2 * nbb) + nba);
    Ok((scale, info))
}

/// Complex Single Precision implementation of `clatrs3`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
pub fn clatrs3(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    normin: bool,
    n: i32,
    nrhs: i32,
    a: &Fa<Complex<f32>>,
    lda: i32,
    x: &mut Fa<Complex<f32>>,
    ldx: i32,
    scale: &mut Fa<f32>,
    cnorm: &mut Fa<f32>,
    work: &mut Fa<f32>,
) -> Result<()> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let mut info: i32;

    let mut i: i32;
    let mut ifirst: i32;
    let mut iinc: i32;
    let mut ilast: i32;
    let mut ii: i32;
    let mut i1: i32;
    let mut i2: i32;
    let mut j: i32;
    let mut jfirst: i32;
    let mut jinc: i32;
    let mut jlast: i32;
    let mut j1: i32;
    let mut j2: i32;
    let mut k: i32;
    let mut kk: i32;
    let mut k1: i32;
    let mut k2: i32;

    let mut nb: i32;

    let mut rhs: i32;

    let mut anrm: f32;

    let mut bnrm: f32;
    let mut rscal: f32;
    let mut scal: f32;
    let mut scaloc: f32;
    let mut scamin: f32;

    let mut tmax: f32;
    let mut w_s: Fa<f32> = FortranArray::new(&vec![zero; 64_usize], &[64_usize]);
    let w = &mut w_s;
    let mut xnrm_s: Fa<f32> = FortranArray::new(&[zero; 32_usize], &[32_usize]);
    let xnrm = &mut xnrm_s;
    let lwork: i32 = work.len() as i32;
    info = 0;
    let upper: bool = uplo == Uplo::Upper;
    let notran: bool = trans == Trans::NoTranspose;
    let nounit: bool = diag == Diag::NonUnit;
    let lquery: bool = lwork == -(1);
    nb = imax(8, ilaenv(1, "CLATRS", "", n, n, -(1), -(1)));
    nb = imin(64, nb);
    let nba: i32 = imax(1, ((n + nb) - 1) / nb);
    let nbx: i32 = imax(1, ((nrhs + 32) - 1) / 32);
    let lscale: i32 = nba * imax(nba, imin(nrhs, 32));
    let lds: i32 = nba;
    let lanrm: i32 = nba * nba;
    let awrk: i32 = lscale;
    let lwmin: i32 = if imin(n, nrhs) == 0 {
        1
    } else {
        lscale + lanrm
    };
    work[1_i32] = sroundup_lwork(lwmin);
    if !(upper) && !(uplo == Uplo::Lower) {
        info = -(1);
    } else if (!(notran) && !(trans == Trans::Transpose)) && !(trans == Trans::ConjugateTranspose) {
        info = -(2);
    } else if !(nounit) && !(diag == Diag::Unit) {
        info = -(3);
    } else if !(normin) && !(!normin) {
        info = -(4);
    } else if n < 0 {
        info = -(5);
    } else if nrhs < 0 {
        info = -(6);
    } else if lda < imax(1, n) {
        info = -(8);
    } else if ldx < imax(1, n) {
        info = -(10);
    } else if !(lquery) && (lwork < lwmin) {
        info = -(14);
    }
    if info != 0 {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
    } else if lquery {
        {
            return Ok(());
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        kk = lo_;
        while (st_ > 0 && kk <= hi_) || (st_ < 0 && kk >= hi_) {
            scale[kk] = one;
            kk += st_;
        }
    }
    if imin(n, nrhs) == 0 {
        {
            return Ok(());
        }
    }
    let bignum: f32 = slamch(MachineParam::OverflowThreshold);
    let smlnum: f32 = slamch(MachineParam::SafeMin);
    if nrhs < 2 {
        {
            let w2_n = (n).max(1);
            let mut w2_ = vwin(
                x,
                1 - 1 + (1 - 1) * (x.get_shape()[0] as i32),
                i32::min(w2_n, i32::max(1, n)),
            );
            let w2_o = w2_.clone();
            let r_ = clatrs(uplo, trans, diag, normin, n, a, lda, &mut w2_, cnorm)?;
            scale[1_i32] = r_;
            vput_(
                x,
                1 - 1 + (1 - 1) * (x.get_shape()[0] as i32),
                i32::min(w2_n, i32::max(1, n)),
                &w2_,
                &w2_o,
            );
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, nrhs, 1);
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                {
                    let w2_n = (n).max(1);
                    let mut w2_ = vwin(
                        x,
                        1 - 1 + (k - 1) * (x.get_shape()[0] as i32),
                        i32::min(w2_n, i32::max(1, n)),
                    );
                    let w2_o = w2_.clone();
                    let r_ = clatrs(uplo, trans, diag, true, n, a, lda, &mut w2_, cnorm)?;
                    scale[k] = r_;
                    vput_(
                        x,
                        1 - 1 + (k - 1) * (x.get_shape()[0] as i32),
                        i32::min(w2_n, i32::max(1, n)),
                        &w2_,
                        &w2_o,
                    );
                }
                k += st_;
            }
        }
        {
            return Ok(());
        }
    }
    tmax = zero;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            j1 = ((j - 1) * nb) + 1;
            j2 = imin(j * nb, n) + 1;
            if upper {
                ifirst = 1;
                ilast = j - 1;
            } else {
                ifirst = j + 1;
                ilast = nba;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (ifirst, ilast, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    i1 = ((i - 1) * nb) + 1;
                    i2 = imin(i * nb, n) + 1;
                    if notran {
                        anrm = {
                            let w2_ld = (lda).max(1);
                            let ow2_ = i1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32);
                            let ow4_ = 0;

                            clange(
                                Norm::Inf,
                                i2 - i1,
                                j2 - j1,
                                &mview(
                                    a.get_data(),
                                    ow2_,
                                    w2_ld,
                                    i32::min(
                                        ((a.len() as i32
                                            - (i1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)))
                                            .max(1)
                                            + w2_ld
                                            - 1)
                                            / w2_ld,
                                        i32::max(1, j2 - j1),
                                    ),
                                ),
                                lda,
                                &mut wview(w.get_data_mut(), ow4_),
                            )
                        };
                        work[(awrk + i) + ((j - 1) * nba)] = anrm;
                    } else {
                        anrm = {
                            let w2_ld = (lda).max(1);
                            let ow2_ = i1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32);
                            let ow4_ = 0;

                            clange(
                                Norm::One,
                                i2 - i1,
                                j2 - j1,
                                &mview(
                                    a.get_data(),
                                    ow2_,
                                    w2_ld,
                                    i32::min(
                                        ((a.len() as i32
                                            - (i1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)))
                                            .max(1)
                                            + w2_ld
                                            - 1)
                                            / w2_ld,
                                        i32::max(1, j2 - j1),
                                    ),
                                ),
                                lda,
                                &mut wview(w.get_data_mut(), ow4_),
                            )
                        };
                        work[(awrk + j) + ((i - 1) * nba)] = anrm;
                    }
                    tmax = fmax(tmax, anrm);
                    i += st_;
                }
            }
            j += st_;
        }
    }
    if !(tmax <= slamch(MachineParam::OverflowThreshold)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                {
                    let w2_n = (n).max(1);
                    let mut w2_ = vwin(
                        x,
                        1 - 1 + (k - 1) * (x.get_shape()[0] as i32),
                        i32::min(w2_n, i32::max(1, n)),
                    );
                    let w2_o = w2_.clone();
                    let r_ = clatrs(uplo, trans, diag, false, n, a, lda, &mut w2_, cnorm)?;
                    scale[k] = r_;
                    vput_(
                        x,
                        1 - 1 + (k - 1) * (x.get_shape()[0] as i32),
                        i32::min(w2_n, i32::max(1, n)),
                        &w2_,
                        &w2_o,
                    );
                }
                k += st_;
            }
        }
        {
            return Ok(());
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbx, 1);
        k = lo_;
        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
            k1 = ((k - 1) * 32) + 1;
            k2 = imin(k * 32, nrhs) + 1;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (k2 - k1), 1);
                kk = lo_;
                while (st_ > 0 && kk <= hi_) || (st_ < 0 && kk >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i + (kk * lds)] = one;
                            i += st_;
                        }
                    }
                    kk += st_;
                }
            }
            if notran {
                if upper {
                    jfirst = nba;
                    jlast = 1;
                    jinc = -(1);
                } else {
                    jfirst = 1;
                    jlast = nba;
                    jinc = 1;
                }
            } else {
                if upper {
                    jfirst = 1;
                    jlast = nba;
                    jinc = 1;
                } else {
                    jfirst = nba;
                    jlast = 1;
                    jinc = -(1);
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (jfirst, jlast, jinc);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    j1 = ((j - 1) * nb) + 1;
                    j2 = imin(j * nb, n) + 1;
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (k2 - k1), 1);
                        kk = lo_;
                        while (st_ > 0 && kk <= hi_) || (st_ < 0 && kk >= hi_) {
                            rhs = (k1 + kk) - 1;
                            if kk == 1 {
                                {
                                    let w2_ld = (lda).max(1);
                                    let w2_ = mwin(
                                        a,
                                        j1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32),
                                        w2_ld,
                                        i32::min(
                                            ((a.len() as i32
                                                - (j1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, j2 - j1),
                                        ),
                                    );
                                    let w4_n = (j2 - j1).max(1);
                                    let mut w4_ = vwin(
                                        x,
                                        j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32),
                                        i32::min(w4_n, i32::max(1, j2 - j1)),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = clatrs(
                                        uplo,
                                        trans,
                                        diag,
                                        false,
                                        j2 - j1,
                                        &w2_,
                                        lda,
                                        &mut w4_,
                                        cnorm,
                                    )?;
                                    scaloc = r_;
                                    vput_(
                                        x,
                                        j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32),
                                        i32::min(w4_n, i32::max(1, j2 - j1)),
                                        &w4_,
                                        &w4_o,
                                    );
                                }
                            } else {
                                {
                                    let w2_ld = (lda).max(1);
                                    let w2_ = mwin(
                                        a,
                                        j1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32),
                                        w2_ld,
                                        i32::min(
                                            ((a.len() as i32
                                                - (j1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, j2 - j1),
                                        ),
                                    );
                                    let w4_n = (j2 - j1).max(1);
                                    let mut w4_ = vwin(
                                        x,
                                        j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32),
                                        i32::min(w4_n, i32::max(1, j2 - j1)),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = clatrs(
                                        uplo,
                                        trans,
                                        diag,
                                        true,
                                        j2 - j1,
                                        &w2_,
                                        lda,
                                        &mut w4_,
                                        cnorm,
                                    )?;
                                    scaloc = r_;
                                    vput_(
                                        x,
                                        j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32),
                                        i32::min(w4_n, i32::max(1, j2 - j1)),
                                        &w4_,
                                        &w4_o,
                                    );
                                }
                            }
                            xnrm[kk] = {
                                let w2_ld = (ldx).max(1);
                                let ow2_ = j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32);
                                let ow4_ = 0;

                                clange(
                                    Norm::Inf,
                                    j2 - j1,
                                    1,
                                    &mview(
                                        x.get_data(),
                                        ow2_,
                                        w2_ld,
                                        i32::min(
                                            ((x.len() as i32
                                                - (j1 - 1
                                                    + (rhs - 1) * (x.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, 1),
                                        ),
                                    ),
                                    ldx,
                                    &mut wview(w.get_data_mut(), ow4_),
                                )
                            };
                            if scaloc == zero {
                                scale[rhs] = zero;
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = (1, (j1 - 1), 1);
                                    ii = lo_;
                                    while (st_ > 0 && ii <= hi_) || (st_ < 0 && ii >= hi_) {
                                        x[(ii, kk)] = czero;
                                        ii += st_;
                                    }
                                }
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = (j2, n, 1);
                                    ii = lo_;
                                    while (st_ > 0 && ii <= hi_) || (st_ < 0 && ii >= hi_) {
                                        x[(ii, kk)] = czero;
                                        ii += st_;
                                    }
                                }
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                    ii = lo_;
                                    while (st_ > 0 && ii <= hi_) || (st_ < 0 && ii >= hi_) {
                                        work[ii + (kk * lds)] = one;
                                        ii += st_;
                                    }
                                }
                                scaloc = one;
                            } else if (scaloc * work[j + (kk * lds)]) == zero {
                                scal = work[j + (kk * lds)] / smlnum;
                                scaloc *= scal;
                                work[j + (kk * lds)] = smlnum;
                                rscal = one / scaloc;
                                if (xnrm[kk] * rscal) <= bignum {
                                    xnrm[kk] *= rscal;
                                    {
                                        let ow2_ = j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32);

                                        csscal(
                                            j2 - j1,
                                            rscal,
                                            &mut wview(x.get_data_mut(), ow2_),
                                            1,
                                        );
                                    }
                                    scaloc = one;
                                } else {
                                    scale[rhs] = zero;
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                        ii = lo_;
                                        while (st_ > 0 && ii <= hi_) || (st_ < 0 && ii >= hi_) {
                                            x[(ii, kk)] = czero;
                                            ii += st_;
                                        }
                                    }
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                        ii = lo_;
                                        while (st_ > 0 && ii <= hi_) || (st_ < 0 && ii >= hi_) {
                                            work[ii + (kk * lds)] = one;
                                            ii += st_;
                                        }
                                    }
                                    scaloc = one;
                                }
                            }
                            scaloc *= work[j + (kk * lds)];
                            work[j + (kk * lds)] = scaloc;
                            kk += st_;
                        }
                    }
                    if notran {
                        if upper {
                            ifirst = j - 1;
                            ilast = 1;
                            iinc = -(1);
                        } else {
                            ifirst = j + 1;
                            ilast = nba;
                            iinc = 1;
                        }
                    } else {
                        if upper {
                            ifirst = j + 1;
                            ilast = nba;
                            iinc = 1;
                        } else {
                            ifirst = j - 1;
                            ilast = 1;
                            iinc = -(1);
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (ifirst, ilast, iinc);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            i1 = ((i - 1) * nb) + 1;
                            i2 = imin(i * nb, n) + 1;
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, (k2 - k1), 1);
                                kk = lo_;
                                while (st_ > 0 && kk <= hi_) || (st_ < 0 && kk >= hi_) {
                                    rhs = (k1 + kk) - 1;
                                    scamin = fmin(work[i + (kk * lds)], work[j + (kk * lds)]);
                                    bnrm = {
                                        let w2_ld = (ldx).max(1);
                                        let ow2_ = i1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32);
                                        let ow4_ = 0;

                                        clange(
                                            Norm::Inf,
                                            i2 - i1,
                                            1,
                                            &mview(
                                                x.get_data(),
                                                ow2_,
                                                w2_ld,
                                                i32::min(
                                                    ((x.len() as i32
                                                        - (i1 - 1
                                                            + (rhs - 1)
                                                                * (x.get_shape()[0] as i32)))
                                                        .max(1)
                                                        + w2_ld
                                                        - 1)
                                                        / w2_ld,
                                                    i32::max(1, 1),
                                                ),
                                            ),
                                            ldx,
                                            &mut wview(w.get_data_mut(), ow4_),
                                        )
                                    };
                                    bnrm *= scamin / work[i + (kk * lds)];
                                    xnrm[kk] *= scamin / work[j + (kk * lds)];
                                    anrm = work[(awrk + i) + ((j - 1) * nba)];
                                    scaloc = slarmm(anrm, xnrm[kk], bnrm);
                                    scal = (scamin / work[i + (kk * lds)]) * scaloc;
                                    if scal != one {
                                        {
                                            let _w2_n =
                                                (1 + (((i2 - i1) - 1) * i32::abs(1))).max(1);
                                            let ow2_ =
                                                i1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32);

                                            csscal(
                                                i2 - i1,
                                                scal,
                                                &mut wview(x.get_data_mut(), ow2_),
                                                1,
                                            );
                                        }
                                        work[i + (kk * lds)] = scamin * scaloc;
                                    }
                                    scal = (scamin / work[j + (kk * lds)]) * scaloc;
                                    if scal != one {
                                        {
                                            let _w2_n =
                                                (1 + (((j2 - j1) - 1) * i32::abs(1))).max(1);
                                            let ow2_ =
                                                j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32);

                                            csscal(
                                                j2 - j1,
                                                scal,
                                                &mut wview(x.get_data_mut(), ow2_),
                                                1,
                                            );
                                        }
                                        work[j + (kk * lds)] = scamin * scaloc;
                                    }
                                    kk += st_;
                                }
                            }
                            if notran {
                                {
                                    let w2_ld = (lda).max(1);
                                    let w4_ld = (ldx).max(1);
                                    let w4_ = mwin(
                                        x,
                                        j1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32),
                                        w4_ld,
                                        i32::min(
                                            ((x.len() as i32
                                                - (j1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max(k2 - k1, j2 - j1)),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldx).max(1),
                                        (((x.len() as i32
                                            - (i1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldx).max(1)
                                            - 1)
                                            / (ldx).max(1))
                                        .max(1),
                                    );
                                    let ow2_ = i1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32);
                                    let lw2_ = w2_ld;
                                    let cw2_ = i32::min(
                                        ((a.len() as i32
                                            - (i1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)))
                                            .max(1)
                                            + w2_ld
                                            - 1)
                                            / w2_ld,
                                        i32::max(1, i32::max(i2 - i1, j2 - j1)),
                                    );
                                    let ow6_ = i1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32);
                                    let lw6_ = w6_ld;
                                    let cw6_ = i32::min(w6_c, i32::max(1, k2 - k1));

                                    cgemm(
                                        Trans::NoTranspose,
                                        Trans::NoTranspose,
                                        i2 - i1,
                                        k2 - k1,
                                        j2 - j1,
                                        neg(cone),
                                        &mview(a.get_data(), ow2_, lw2_, cw2_),
                                        lda,
                                        &w4_,
                                        ldx,
                                        cone,
                                        &mut mwview(x.get_data_mut(), ow6_, lw6_, cw6_),
                                        ldx,
                                    )?;
                                }
                            } else if trans == Trans::Transpose {
                                {
                                    let w2_ld = (lda).max(1);
                                    let w4_ld = (ldx).max(1);
                                    let w4_ = mwin(
                                        x,
                                        j1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32),
                                        w4_ld,
                                        i32::min(
                                            ((x.len() as i32
                                                - (j1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max(k2 - k1, j2 - j1)),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldx).max(1),
                                        (((x.len() as i32
                                            - (i1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldx).max(1)
                                            - 1)
                                            / (ldx).max(1))
                                        .max(1),
                                    );
                                    let ow2_ = j1 - 1 + (i1 - 1) * (a.get_shape()[0] as i32);
                                    let lw2_ = w2_ld;
                                    let cw2_ = i32::min(
                                        ((a.len() as i32
                                            - (j1 - 1 + (i1 - 1) * (a.get_shape()[0] as i32)))
                                            .max(1)
                                            + w2_ld
                                            - 1)
                                            / w2_ld,
                                        i32::max(1, i32::max(i2 - i1, j2 - j1)),
                                    );
                                    let ow6_ = i1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32);
                                    let lw6_ = w6_ld;
                                    let cw6_ = i32::min(w6_c, i32::max(1, k2 - k1));

                                    cgemm(
                                        Trans::Transpose,
                                        Trans::NoTranspose,
                                        i2 - i1,
                                        k2 - k1,
                                        j2 - j1,
                                        neg(cone),
                                        &mview(a.get_data(), ow2_, lw2_, cw2_),
                                        lda,
                                        &w4_,
                                        ldx,
                                        cone,
                                        &mut mwview(x.get_data_mut(), ow6_, lw6_, cw6_),
                                        ldx,
                                    )?;
                                }
                            } else {
                                {
                                    let w2_ld = (lda).max(1);
                                    let w4_ld = (ldx).max(1);
                                    let w4_ = mwin(
                                        x,
                                        j1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32),
                                        w4_ld,
                                        i32::min(
                                            ((x.len() as i32
                                                - (j1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max(k2 - k1, j2 - j1)),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldx).max(1),
                                        (((x.len() as i32
                                            - (i1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldx).max(1)
                                            - 1)
                                            / (ldx).max(1))
                                        .max(1),
                                    );
                                    let ow2_ = j1 - 1 + (i1 - 1) * (a.get_shape()[0] as i32);
                                    let lw2_ = w2_ld;
                                    let cw2_ = i32::min(
                                        ((a.len() as i32
                                            - (j1 - 1 + (i1 - 1) * (a.get_shape()[0] as i32)))
                                            .max(1)
                                            + w2_ld
                                            - 1)
                                            / w2_ld,
                                        i32::max(1, i32::max(i2 - i1, j2 - j1)),
                                    );
                                    let ow6_ = i1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32);
                                    let lw6_ = w6_ld;
                                    let cw6_ = i32::min(w6_c, i32::max(1, k2 - k1));

                                    cgemm(
                                        Trans::ConjugateTranspose,
                                        Trans::NoTranspose,
                                        i2 - i1,
                                        k2 - k1,
                                        j2 - j1,
                                        neg(cone),
                                        &mview(a.get_data(), ow2_, lw2_, cw2_),
                                        lda,
                                        &w4_,
                                        ldx,
                                        cone,
                                        &mut mwview(x.get_data_mut(), ow6_, lw6_, cw6_),
                                        ldx,
                                    )?;
                                }
                            }
                            i += st_;
                        }
                    }
                    j += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (k2 - k1), 1);
                kk = lo_;
                while (st_ > 0 && kk <= hi_) || (st_ < 0 && kk >= hi_) {
                    rhs = (k1 + kk) - 1;
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            scale[rhs] = fmin(scale[rhs], work[i + (kk * lds)]);
                            i += st_;
                        }
                    }
                    kk += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (k2 - k1), 1);
                kk = lo_;
                while (st_ > 0 && kk <= hi_) || (st_ < 0 && kk >= hi_) {
                    rhs = (k1 + kk) - 1;
                    if (scale[rhs] != one) && (scale[rhs] != zero) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                i1 = ((i - 1) * nb) + 1;
                                i2 = imin(i * nb, n) + 1;
                                scal = scale[rhs] / work[i + (kk * lds)];
                                if scal != one {
                                    {
                                        let ow2_ = i1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32);

                                        csscal(
                                            i2 - i1,
                                            scal,
                                            &mut wview(x.get_data_mut(), ow2_),
                                            1,
                                        );
                                    }
                                }
                                i += st_;
                            }
                        }
                    }
                    kk += st_;
                }
            }
            k += st_;
        }
    }
    work[1_i32] = sroundup_lwork(lwmin);
    Ok(())
}
