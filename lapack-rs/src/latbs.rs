//! Solves a triangular band system with scaling to prevent overflow
//! (`slatbs`, `dlatbs`, `clatbs`, `zlatbs`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `latbs` solves `A·x = s·b`, `Aᵀ·x = s·b` or `Aᴴ·x = s·b` for a triangular
//! band matrix `A` with a scale factor `s` chosen so `x` cannot overflow;
//! when no overflow is possible it calls `tbsv`.
//!
//! # Arguments
//! - `uplo`, `trans`, `diag`: The triangle, the system and the diagonal kind.
//! - `normin`: `true` if `cnorm` already holds the column norms.
//! - `n`, `kd`, `ab`, `ldab`: The order, the bandwidth and the band storage.
//! - `x`: `[in,out]` the right hand side, overwritten by the solution.
//! - `cnorm`: `[in,out]` the column norms.
//!
//! # Errors
//! Validates `n` (5), `kd` (6) and `ldab` (8).
//!
//! # Returns
//! The scale factor `s`.

#![allow(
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

use crate::helpers::GfMaxMin;
use fortran_array::prelude::*;
use num_core::Float;
use num_core::complex::Complex;

use crate::blas::axpy::axpy_loop;
use crate::blas::dot::dot;
use crate::blas::tbsv::tbsv;
use crate::error::{LapackError, Result};
use crate::helpers::blocks::{vector, vget};
use crate::helpers::jacobi::Ops;
use crate::helpers::jsv::Jsv;
use crate::ladiv::{cladiv, zladiv};
use crate::options::{Diag, Trans, Uplo};

macro_rules! latbs_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $cx:expr, $ladiv:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, trans: Trans, diag: Diag, normin: bool, n: i32, kd: i32, ab: &FortranArray<$t>, ldab: i32,
            x: &mut FortranArray<$t>, cnorm: &mut FortranArray<$r>,
        ) -> Result<$r> {
            if n < 0 {
                return Err(LapackError::invalid_argument(5, "N must be non-negative"));
            } else if kd < 0 {
                return Err(LapackError::invalid_argument(6, "KD must be non-negative"));
            } else if ldab < kd + 1 {
                return Err(LapackError::invalid_argument(8, "LDAB must be at least KD + 1"));
            }
            let nu = n as usize;
            let mut xs = x.get_data()[..nu].to_vec();
            let mut cn = cnorm.get_data()[..nu].to_vec();
            let scale = latbs::<$t>($cx, uplo, trans, diag, normin, nu, kd as usize, ab, ldab as usize, &mut xs, &mut cn, $ladiv);
            x.get_data_mut()[..nu].copy_from_slice(&xs);
            cnorm.get_data_mut()[..nu].copy_from_slice(&cn);
            Ok(scale)
        }
    };
}

latbs_wrapper!(
    /// Real Single Precision implementation of latbs
    slatbs,
    f32,
    f32,
    false,
    |a: f32, b: f32| a / b
);
latbs_wrapper!(
    /// Real Double Precision implementation of latbs
    dlatbs,
    f64,
    f64,
    false,
    |a: f64, b: f64| a / b
);
latbs_wrapper!(
    /// Complex Single Precision implementation of latbs
    clatbs,
    Complex<f32>,
    f32,
    true,
    cladiv
);
latbs_wrapper!(
    /// Complex Double Precision implementation of latbs
    zlatbs,
    Complex<f64>,
    f64,
    true,
    zladiv
);

pub(crate) fn latbs<T>(
    cx: bool,
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    normin: bool,
    n: usize,
    kd: usize,
    ab_fa: &FortranArray<T>,
    ldab: usize,
    x: &mut [T],
    cnorm: &mut [T::Real],
    ladiv: fn(T, T) -> T,
) -> T::Real
where
    T: Scalar + Number + Jsv,
    T::Real: Ops,
{
    type R<T> = <T as Scalar>::Real;
    let ab = ab_fa.get_data();
    let zero = <R<T> as num_core::Zero>::zero();
    let one = <R<T> as num_core::One>::one();
    let two = one + one;
    let half = one / two;
    let (czero, cone) = (T::zero(), T::one());
    let cr = T::from_real;
    let upper = uplo == Uplo::Upper;
    let notran = trans == Trans::NoTranspose;
    let nounit = diag == Diag::NonUnit;
    let conj = cx && trans == Trans::ConjugateTranspose;
    let cj = |z: T| if conj { z.conjugate() } else { z };
    let neg = |z: T| z.scale_real(-one);
    let mut scale = one;
    if n == 0 {
        return scale;
    }
    let smlnum = <R<T> as Ops>::safe_min() / (<R<T> as Ops>::eps() * two);
    let bignum = one / smlnum;
    // 1-based AB(i, j) and X(i)
    let a = |i: usize, j: usize| ab[(i - 1) + (j - 1) * ldab];
    let aoff = |i: usize, j: usize| (i - 1) + (j - 1) * ldab;
    // DASUM / SCASUM / DZASUM
    let asum = |off: usize, len: usize| {
        let mut s = zero;
        for k in 0..len {
            let z = ab[off + k];
            if cx && std::mem::size_of::<R<T>>() == 4 {
                // SCASUM adds |re| and |im| separately; DZASUM adds CABS1
                s = s + z.real_part().abs1() + z.imag_part().abs1();
            } else {
                s = s + z.abs1();
            }
        }
        s
    };
    if !normin {
        if upper {
            for j in 1..=n {
                let jlen = kd.min(j - 1);
                cnorm[j - 1] = asum(aoff(kd + 1 - jlen, j), jlen);
            }
        } else {
            for j in 1..=n {
                let jlen = kd.min(n - j);
                cnorm[j - 1] = if jlen > 0 {
                    asum(aoff(2, j), jlen)
                } else {
                    zero
                };
            }
        }
    }
    let idamax_r = |v: &[R<T>]| {
        let mut ix = 0;
        let mut m = v[0].abs1();
        for i in 1..v.len() {
            if v[i].abs1() > m {
                ix = i;
                m = v[i].abs1();
            }
        }
        ix
    };
    let imax = idamax_r(cnorm);
    let tmax = cnorm[imax];
    let tscal;
    let lim = if cx { bignum * half } else { bignum };
    if tmax <= lim {
        tscal = one;
    } else {
        tscal = (if cx { half } else { one }) / (smlnum * tmax);
        for c in cnorm.iter_mut() {
            *c = *c * tscal;
        }
    }
    let cabs2 = |z: T| (z.real_part() / two).abs1() + (z.imag_part() / two).abs1();
    let mut xmax;
    if cx {
        xmax = zero;
        for &z in x.iter() {
            xmax = xmax.gmax(cabs2(z));
        }
    } else {
        xmax = x[T::iamax(x) - 1].abs1();
    }
    let mut xbnd = xmax;
    let (jfirst, jlast, jinc, maind): (i64, i64, i64, usize);
    let mut grow;
    let base = if cx { half } else { one };
    if notran {
        if upper {
            (jfirst, jlast, jinc, maind) = (n as i64, 1, -1, kd + 1);
        } else {
            (jfirst, jlast, jinc, maind) = (1, n as i64, 1, 1);
        }
        'g: {
            if tscal != one {
                grow = zero;
                break 'g;
            }
            if nounit {
                grow = base / xbnd.max(smlnum);
                xbnd = grow;
                let mut j = jfirst;
                while (jinc > 0 && j <= jlast) || (jinc < 0 && j >= jlast) {
                    if grow <= smlnum {
                        break 'g;
                    }
                    let tjj = a(maind, j as usize).abs1();
                    if cx {
                        if tjj >= smlnum {
                            xbnd = xbnd.min(one.min(tjj) * grow);
                        } else {
                            xbnd = zero;
                        }
                    } else {
                        xbnd = xbnd.min(one.min(tjj) * grow);
                    }
                    let cj_ = cnorm[j as usize - 1];
                    if tjj + cj_ >= smlnum {
                        grow = grow * (tjj / (tjj + cj_));
                    } else {
                        grow = zero;
                    }
                    j += jinc;
                }
                grow = xbnd;
            } else {
                grow = one.min(base / xbnd.max(smlnum));
                let mut j = jfirst;
                while (jinc > 0 && j <= jlast) || (jinc < 0 && j >= jlast) {
                    if grow <= smlnum {
                        break 'g;
                    }
                    grow = grow * (one / (one + cnorm[j as usize - 1]));
                    j += jinc;
                }
            }
        }
    } else {
        if upper {
            (jfirst, jlast, jinc, maind) = (1, n as i64, 1, kd + 1);
        } else {
            (jfirst, jlast, jinc, maind) = (n as i64, 1, -1, 1);
        }
        'g: {
            if tscal != one {
                grow = zero;
                break 'g;
            }
            if nounit {
                grow = base / xbnd.max(smlnum);
                xbnd = grow;
                let mut j = jfirst;
                while (jinc > 0 && j <= jlast) || (jinc < 0 && j >= jlast) {
                    if grow <= smlnum {
                        break 'g;
                    }
                    let xj = one + cnorm[j as usize - 1];
                    grow = grow.min(xbnd / xj);
                    let tjj = a(maind, j as usize).abs1();
                    if cx {
                        if tjj >= smlnum {
                            if xj > tjj {
                                xbnd = xbnd * (tjj / xj);
                            }
                        } else {
                            xbnd = zero;
                        }
                    } else if xj > tjj {
                        xbnd = xbnd * (tjj / xj);
                    }
                    j += jinc;
                }
                grow = grow.min(xbnd);
            } else {
                grow = one.min(base / xbnd.max(smlnum));
                let mut j = jfirst;
                while (jinc > 0 && j <= jlast) || (jinc < 0 && j >= jlast) {
                    if grow <= smlnum {
                        break 'g;
                    }
                    let xj = one + cnorm[j as usize - 1];
                    grow = grow / xj;
                    j += jinc;
                }
            }
        }
    }
    let scal = |x: &mut [T], r: R<T>| {
        for v in x.iter_mut() {
            *v = v.scale_real(r);
        }
    };
    if grow * tscal > smlnum {
        let am = FortranArray::new(ab, &[ldab, (ab.len() / ldab).max(1)]);
        let mut xv = vector(x);
        let _ = tbsv(
            uplo,
            trans,
            diag,
            n as i32,
            kd as i32,
            &am,
            ldab as i32,
            &mut xv,
            1,
        );
        x.copy_from_slice(&xv.get_data()[..n]);
    } else {
        if cx {
            if xmax > bignum * half {
                scale = (bignum * half) / xmax;
                scal(x, scale);
                xmax = bignum;
            } else {
                xmax = xmax * two;
            }
        } else if xmax > bignum {
            scale = bignum / xmax;
            scal(x, scale);
            xmax = bignum;
        }
        let js: Vec<usize> = if jinc > 0 {
            (jfirst as usize..=jlast as usize).collect()
        } else {
            (jlast as usize..=jfirst as usize).rev().collect()
        };
        let mut tjjs;
        if notran {
            for &j in &js {
                let mut xj = x[j - 1].abs1();
                let mut skip = false;
                if nounit {
                    tjjs = a(maind, j) * cr(tscal);
                } else {
                    tjjs = cr(tscal);
                    if tscal == one {
                        skip = true;
                    }
                }
                if !skip {
                    let tjj = tjjs.abs1();
                    if tjj > smlnum {
                        if tjj < one && xj > tjj * bignum {
                            let rec = one / xj;
                            scal(x, rec);
                            scale = scale * rec;
                            xmax = xmax * rec;
                        }
                        x[j - 1] = ladiv(x[j - 1], tjjs);
                        xj = x[j - 1].abs1();
                    } else if tjj > zero {
                        if xj > tjj * bignum {
                            let mut rec = (tjj * bignum) / xj;
                            if cnorm[j - 1] > one {
                                rec = rec / cnorm[j - 1];
                            }
                            scal(x, rec);
                            scale = scale * rec;
                            xmax = xmax * rec;
                        }
                        x[j - 1] = ladiv(x[j - 1], tjjs);
                        xj = x[j - 1].abs1();
                    } else {
                        for v in x.iter_mut() {
                            *v = czero;
                        }
                        x[j - 1] = cone;
                        xj = one;
                        scale = zero;
                        xmax = zero;
                    }
                }
                if xj > one {
                    let mut rec = one / xj;
                    if cnorm[j - 1] > (bignum - xmax) * rec {
                        rec = rec * half;
                        scal(x, rec);
                        scale = scale * rec;
                    }
                } else if xj * cnorm[j - 1] > (bignum - xmax) {
                    scal(x, half);
                    scale = scale * half;
                }
                let alpha = neg(x[j - 1] * cr(tscal));
                if upper {
                    if j > 1 {
                        let jlen = kd.min(j - 1);
                        let col = &ab[aoff(kd + 1 - jlen, j)..aoff(kd + 1 - jlen, j) + jlen];
                        axpy_loop(alpha, col, &mut x[j - jlen - 1..j - 1]);
                        let i = T::iamax(&x[..j - 1]);
                        xmax = x[i - 1].abs1();
                    }
                } else if j < n {
                    let jlen = kd.min(n - j);
                    if jlen > 0 {
                        axpy_loop(
                            alpha,
                            &ab[aoff(2, j)..aoff(2, j) + jlen],
                            &mut x[j..j + jlen],
                        );
                    }
                    let i = j + T::iamax(&x[j..n]);
                    xmax = x[i - 1].abs1();
                }
            }
        } else {
            let minlen = usize::from(cx);
            tjjs = czero;
            for &j in &js {
                let mut xj = x[j - 1].abs1();
                let mut uscal = cr(tscal);
                let mut rec = one / xmax.gmax(one);
                if cnorm[j - 1] > (bignum - xj) * rec {
                    rec = rec * half;
                    tjjs = if nounit {
                        cj(a(maind, j)) * cr(tscal)
                    } else {
                        cr(tscal)
                    };
                    let tjj = tjjs.abs1();
                    if tjj > one {
                        rec = one.min(rec * tjj);
                        uscal = ladiv(uscal, tjjs);
                    }
                    if rec < one {
                        scal(x, rec);
                        scale = scale * rec;
                        xmax = xmax * rec;
                    }
                }
                let mut sumj = czero;
                if uscal == cone {
                    if upper {
                        let jlen = kd.min(j - 1);
                        let av = vget(ab, aoff(kd + 1 - jlen, j), 1, jlen);
                        let xv = vget(x, j - jlen - 1, 1, jlen);
                        sumj = dot(jlen as i32, &av, 1, &xv, 1, conj);
                    } else {
                        let jlen = kd.min(n - j);
                        if jlen > minlen {
                            let av = vget(ab, aoff(2, j), 1, jlen);
                            let xv = vget(x, j, 1, jlen);
                            sumj = dot(jlen as i32, &av, 1, &xv, 1, conj);
                        }
                    }
                } else if upper {
                    let jlen = kd.min(j - 1);
                    for i in 1..=jlen {
                        sumj = sumj + (cj(a(kd + i - jlen, j)) * uscal) * x[j + i - jlen - 2];
                    }
                } else {
                    let jlen = kd.min(n - j);
                    for i in 1..=jlen {
                        sumj = sumj + (cj(a(i + 1, j)) * uscal) * x[j + i - 1];
                    }
                }
                if uscal == cr(tscal) {
                    x[j - 1] = x[j - 1] - sumj;
                    xj = x[j - 1].abs1();
                    let mut skip = false;
                    if nounit {
                        tjjs = cj(a(maind, j)) * cr(tscal);
                    } else {
                        tjjs = cr(tscal);
                        if tscal == one {
                            skip = true;
                        }
                    }
                    if !skip {
                        let tjj = tjjs.abs1();
                        if tjj > smlnum {
                            if tjj < one && xj > tjj * bignum {
                                let rec = one / xj;
                                scal(x, rec);
                                scale = scale * rec;
                                xmax = xmax * rec;
                            }
                            x[j - 1] = ladiv(x[j - 1], tjjs);
                        } else if tjj > zero {
                            if xj > tjj * bignum {
                                let rec = (tjj * bignum) / xj;
                                scal(x, rec);
                                scale = scale * rec;
                                xmax = xmax * rec;
                            }
                            x[j - 1] = ladiv(x[j - 1], tjjs);
                        } else {
                            for v in x.iter_mut() {
                                *v = czero;
                            }
                            x[j - 1] = cone;
                            scale = zero;
                            xmax = zero;
                        }
                    }
                } else {
                    x[j - 1] = ladiv(x[j - 1], tjjs) - sumj;
                }
                xmax = xmax.gmax(x[j - 1].abs1());
            }
        }
        scale = scale / tscal;
    }
    if tscal != one {
        let r = one / tscal;
        for c in cnorm.iter_mut() {
            *c = *c * r;
        }
    }
    scale
}
