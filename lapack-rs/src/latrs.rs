//! Solves a triangular system with scaling to prevent overflow (complex).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `latrs` solves one of the triangular systems `A * x = s*b`,
//! `Aᵀ * x = s*b` or `Aᴴ * x = s*b` with scaling to prevent overflow, where
//! `A` is an upper or lower triangular matrix, `Aᵀ` denotes the transpose of
//! `A`, `Aᴴ` the conjugate transpose, `x` and `b` are `n`-element vectors and
//! `s` is a scaling factor, usually less than or equal to 1, chosen so that
//! the components of `x` will be less than the overflow threshold. If the
//! unscaled problem will not cause overflow, the Level 2 BLAS routine
//! `trsv` is called. If the matrix `A` is singular (`A(j,j) = 0` for some
//! `j`), then `s` is set to 0 and a non-trivial solution to `A*x = 0` is
//! returned.
//!
//! # Arguments
//! - `uplo`, `trans`, `diag`: Which triangle, which system, and whether `A`
//!   is unit triangular.
//! - `normin`: `true` if `cnorm` contains the column norms of `A` on entry,
//!   `false` if they are to be computed (and returned in `cnorm`).
//! - `n`: The order of `A`.
//! - `a`, `lda`: The triangular matrix.
//! - `x`: `[in,out]` the right hand side `b` on entry, the solution `x` on
//!   exit.
//! - `cnorm`: `[in,out]` the 1-norms of the strictly triangular part of each
//!   column of `A`.
//!
//! # Errors
//! Validates `n` (5) and `lda` (7).
//!
//! # Returns
//! The scaling factor `s`.

#![allow(
    clippy::assign_op_pattern,
    clippy::unnecessary_to_owned,
    clippy::type_complexity,
    clippy::int_plus_one,
    clippy::useless_let_if_seq,
    clippy::branches_sharing_code,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::too_long_first_doc_paragraph,
    clippy::needless_range_loop,
    clippy::disallowed_names,
    clippy::needless_late_init,
    clippy::items_after_statements,
    clippy::range_minus_one,
    clippy::ignored_unit_patterns,
    clippy::if_not_else,
    clippy::if_same_then_else,
    clippy::unnecessary_wraps,
    clippy::mut_range_bound,
    clippy::suboptimal_flops,
    clippy::float_cmp
)]

use crate::helpers::GfMaxMin;
use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::asum::{dzasum, scasum};
use crate::blas::axpy::{caxpy, zaxpy};
use crate::blas::dot::{cdotc, cdotu, zdotc, zdotu};
use crate::blas::iamax::{icamax, idamax, isamax, izamax};
use crate::blas::scal::{csscal, dscal, sscal, zdscal};
use crate::blas::trsv::{ctrsv, ztrsv};
use crate::error::{LapackError, Result};
use crate::helpers::blocks::{vget, vput};
use crate::ladiv::{cladiv, zladiv};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::options::{Diag, Trans, Uplo};

type Fa<T> = FortranArray<T>;

#[derive(Clone, Copy)]
struct Kit<T: Number, R: RealScalar> {
    smlnum: R,
    overflow: R,
    asum: fn(i32, &Fa<T>, i32) -> R,
    iamax_c: fn(i32, &Fa<T>, i32) -> i32,
    iamax_r: fn(i32, &Fa<R>, i32) -> i32,
    dotu: fn(i32, &Fa<T>, i32, &Fa<T>, i32) -> T,
    dotc: fn(i32, &Fa<T>, i32, &Fa<T>, i32) -> T,
    axpy: fn(i32, T, &Fa<T>, i32, &mut Fa<T>, i32),
    zdscal: fn(i32, R, &mut Fa<T>, i32),
    dscal: fn(i32, R, &mut Fa<R>, i32),
    trsv: fn(Uplo, Trans, Diag, i32, &Fa<T>, i32, &mut Fa<T>, i32) -> Result<()>,
    ladiv: fn(T, T) -> T,
}

macro_rules! latrs_api {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $lam:ident, $asum:ident, $iamax_c:ident,
     $iamax_r:ident, $dotu:ident, $dotc:ident, $axpy:ident, $zdscal:ident, $dscal:ident,
     $trsv:ident, $ladiv:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo,
            trans: Trans,
            diag: Diag,
            normin: bool,
            n: i32,
            a: &FortranArray<$t>,
            lda: i32,
            x: &mut FortranArray<$t>,
            cnorm: &mut FortranArray<$r>,
        ) -> Result<$r> {
            let kit = Kit::<$t, $r> {
                smlnum: $lam(MachineParam::SafeMin) / $lam(MachineParam::Precision),
                overflow: $lam(MachineParam::OverflowThreshold),
                asum: $asum,
                iamax_c: $iamax_c,
                iamax_r: $iamax_r,
                dotu: $dotu,
                dotc: $dotc,
                axpy: $axpy,
                zdscal: $zdscal,
                dscal: $dscal,
                trsv: $trsv,
                ladiv: $ladiv,
            };
            latrs(uplo, trans, diag, normin, n, a, lda, x, cnorm, &kit)
        }
    };
}

latrs_api!(
    /// Complex Single Precision implementation of `latrs`
    clatrs,
    Complex<f32>,
    f32,
    slamch,
    scasum,
    icamax,
    isamax,
    cdotu,
    cdotc,
    caxpy,
    csscal,
    sscal,
    ctrsv,
    cladiv
);
latrs_api!(
    /// Complex Double Precision implementation of `latrs`
    zlatrs,
    Complex<f64>,
    f64,
    dlamch,
    dzasum,
    izamax,
    idamax,
    zdotu,
    zdotc,
    zaxpy,
    zdscal,
    dscal,
    ztrsv,
    zladiv
);

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::cognitive_complexity,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation
)]
fn latrs<T: Scalar<Real = R> + Number + std::ops::Neg<Output = T>, R: RealScalar>(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    normin: bool,
    n: i32,
    a: &Fa<T>,
    lda: i32,
    x: &mut Fa<T>,
    cnorm: &mut Fa<R>,
    kit: &Kit<T, R>,
) -> Result<R> {
    let (zero, one) = (R::zero(), R::one());
    let half = R::from(0.5_f64).expect("0.5");
    let two = R::from(2.0_f64).expect("2");
    let (czero, cone) = (T::zero(), T::one());
    let cr = T::from_real;
    let cabs1 = |z: T| z.abs1();
    let cabs2 = |z: T| (z.real_part() / two).abs() + (z.imag_part() / two).abs();
    let upper = uplo == Uplo::Upper;
    let notran = trans == Trans::NoTranspose;
    let nounit = diag == Diag::NonUnit;
    if n < 0 {
        return Err(LapackError::invalid_argument(5, "N must be non-negative"));
    }
    if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            7,
            "LDA must be at least max(1, N)",
        ));
    }
    let mut scale = one;
    if n == 0 {
        return Ok(scale);
    }
    let ld = lda as usize;
    let ia = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ld;
    let ix = |i: i32| (i - 1) as usize;
    let ad = a.get_data();
    // Vectors helpers (x and cnorm are 1-D)
    let xvec = |xd: &[T], off: i32, cnt: i32| vget(xd, ix(off), 1, cnt.max(0) as usize);

    // Determine machine dependent parameters to control overflow.
    let smlnum = kit.smlnum;
    let bignum = one / smlnum;

    if !normin {
        // Compute the 1-norm of each column, not including the diagonal.
        if upper {
            // A is upper triangular.
            for j in 1..=n {
                let col = vget(ad, ia(1, j), 1, (j - 1).max(0) as usize);
                cnorm.get_data_mut()[ix(j)] = (kit.asum)(j - 1, &col, 1);
            }
        } else {
            // A is lower triangular.
            for j in 1..n {
                let col = vget(ad, ia(j + 1, j), 1, (n - j) as usize);
                cnorm.get_data_mut()[ix(j)] = (kit.asum)(n - j, &col, 1);
            }
            cnorm.get_data_mut()[ix(n)] = zero;
        }
    }

    // Scale the column norms by TSCAL if the maximum element in CNORM is
    // greater than BIGNUM/2.
    let imax = (kit.iamax_r)(n, cnorm, 1);
    let mut tmax = cnorm.get_data()[ix(imax)];
    let mut tscal;
    if tmax <= bignum * half {
        tscal = one;
    } else {
        // Avoid NaN generation if entries in CNORM exceed the overflow
        // threshold
        if tmax <= kit.overflow {
            // Case 1: All entries in CNORM are valid floating-point numbers
            tscal = half / (smlnum * tmax);
            (kit.dscal)(n, tscal, cnorm, 1);
        } else {
            // Case 2: At least one column norm of A cannot be represented as
            // floating-point number. Find the offending entries and compute
            // the norm based on the max-norm of their entries.
            tmax = zero;
            if upper {
                for j in 2..=n {
                    for i in 1..j {
                        tmax = tmax
                            .max(ad[ia(i, j)].real_part().abs())
                            .max(ad[ia(i, j)].imag_part().abs());
                    }
                }
            } else {
                for j in 1..n {
                    for i in j + 1..=n {
                        tmax = tmax
                            .max(ad[ia(i, j)].real_part().abs())
                            .max(ad[ia(i, j)].imag_part().abs());
                    }
                }
            }
            if tmax <= kit.overflow {
                tscal = one / (smlnum * tmax);
                for j in 1..=n {
                    if cnorm.get_data()[ix(j)] <= kit.overflow {
                        cnorm.get_data_mut()[ix(j)] = cnorm.get_data()[ix(j)] * tscal;
                    } else {
                        // Recompute the 1-norm of each column without
                        // introducing Infinity in the summation.
                        tscal = two * tscal;
                        cnorm.get_data_mut()[ix(j)] = zero;
                        if upper {
                            for i in 1..j {
                                cnorm.get_data_mut()[ix(j)] =
                                    cnorm.get_data()[ix(j)] + tscal * cabs2(ad[ia(i, j)]);
                            }
                        } else {
                            for i in j + 1..=n {
                                cnorm.get_data_mut()[ix(j)] =
                                    cnorm.get_data()[ix(j)] + tscal * cabs2(ad[ia(i, j)]);
                            }
                        }
                        tscal = tscal * half;
                    }
                }
            } else {
                // At least one entry of A is not a valid floating-point
                // entry. Rely on TRSV to propagate Inf and NaN.
                (kit.trsv)(uplo, trans, diag, n, a, lda, x, 1)?;
                return Ok(scale);
            }
        }
    }

    // Compute a bound on the computed solution vector to see if the Level 2
    // BLAS routine ZTRSV can be used.
    let mut xmax = zero;
    for j in 1..=n {
        xmax = xmax.gmax(cabs2(x.get_data()[ix(j)]));
    }
    let mut xbnd = xmax;
    let mut grow;
    let (jfirst, jlast, jinc);
    let order = |jf: i32, jl: i32, ji: i32| -> Vec<i32> {
        if ji > 0 {
            (jf..=jl).collect()
        } else {
            (jl..=jf).rev().collect()
        }
    };
    let cn = |cnorm: &Fa<R>, j: i32| cnorm.get_data()[ix(j)];

    if notran {
        // Compute the growth in A * x = b.
        if upper {
            jfirst = n;
            jlast = 1;
            jinc = -1;
        } else {
            jfirst = 1;
            jlast = n;
            jinc = 1;
        }
        if tscal != one {
            grow = zero;
        } else if nounit {
            // A is non-unit triangular. Compute GROW = 1/G(j) and XBND =
            // 1/M(j). Initially, G(0) = max{x(i), i=1,...,n}.
            grow = half / xbnd.max(smlnum);
            xbnd = grow;
            let mut broke = false;
            for j in order(jfirst, jlast, jinc) {
                // Exit the loop if the growth factor is too small.
                if grow <= smlnum {
                    broke = true;
                    break;
                }
                let tjjs = ad[ia(j, j)];
                let tjj = cabs1(tjjs);
                if tjj >= smlnum {
                    // M(j) = G(j-1) / abs(A(j,j))
                    xbnd = xbnd.min(one.min(tjj) * grow);
                } else {
                    // M(j) could overflow, set XBND to 0.
                    xbnd = zero;
                }
                if tjj + cn(cnorm, j) >= smlnum {
                    // G(j) = G(j-1)*( 1 + CNORM(j) / abs(A(j,j)) )
                    grow = grow * (tjj / (tjj + cn(cnorm, j)));
                } else {
                    // G(j) could overflow, set GROW to 0.
                    grow = zero;
                }
            }
            if !broke {
                grow = xbnd;
            }
        } else {
            // A is unit triangular. Compute GROW = 1/G(j), where G(0) =
            // max{x(i), i=1,...,n}.
            grow = one.min(half / xbnd.max(smlnum));
            for j in order(jfirst, jlast, jinc) {
                // Exit the loop if the growth factor is too small.
                if grow <= smlnum {
                    break;
                }
                // G(j) = G(j-1)*( 1 + CNORM(j) )
                grow = grow * (one / (one + cn(cnorm, j)));
            }
        }
    } else {
        // Compute the growth in A**T * x = b  or  A**H * x = b.
        if upper {
            jfirst = 1;
            jlast = n;
            jinc = 1;
        } else {
            jfirst = n;
            jlast = 1;
            jinc = -1;
        }
        if tscal != one {
            grow = zero;
        } else if nounit {
            // A is non-unit triangular. Compute GROW = 1/G(j) and XBND =
            // 1/M(j). Initially, M(0) = max{x(i), i=1,...,n}.
            grow = half / xbnd.max(smlnum);
            xbnd = grow;
            let mut broke = false;
            for j in order(jfirst, jlast, jinc) {
                // Exit the loop if the growth factor is too small.
                if grow <= smlnum {
                    broke = true;
                    break;
                }
                // G(j) = max( G(j-1), M(j-1)*( 1 + CNORM(j) ) )
                let xj = one + cn(cnorm, j);
                grow = grow.min(xbnd / xj);
                let tjjs = ad[ia(j, j)];
                let tjj = cabs1(tjjs);
                if tjj >= smlnum {
                    // M(j) = M(j-1)*( 1 + CNORM(j) ) / abs(A(j,j))
                    if xj > tjj {
                        xbnd = xbnd * (tjj / xj);
                    }
                } else {
                    // M(j) could overflow, set XBND to 0.
                    xbnd = zero;
                }
            }
            if !broke {
                grow = grow.min(xbnd);
            }
        } else {
            // A is unit triangular. Compute GROW = 1/G(j), where G(0) =
            // max{x(i), i=1,...,n}.
            grow = one.min(half / xbnd.max(smlnum));
            for j in order(jfirst, jlast, jinc) {
                // Exit the loop if the growth factor is too small.
                if grow <= smlnum {
                    break;
                }
                // G(j) = ( 1 + CNORM(j) )*G(j-1)
                let xj = one + cn(cnorm, j);
                grow = grow / xj;
            }
        }
    }

    if grow * tscal > smlnum {
        // Use the Level 2 BLAS solve if the reciprocal of the bound on
        // elements of X is not too small.
        (kit.trsv)(uplo, trans, diag, n, a, lda, x, 1)?;
    } else {
        // Use a Level 1 BLAS solve, scaling intermediate results.
        if xmax > bignum * half {
            // Scale X so that its components are less than or equal to BIGNUM
            // in absolute value.
            scale = (bignum * half) / xmax;
            (kit.zdscal)(n, scale, x, 1);
            xmax = bignum;
        } else {
            xmax = xmax * two;
        }

        if notran {
            // Solve A * x = b
            for j in order(jfirst, jlast, jinc) {
                // Compute x(j) = b(j) / A(j,j), scaling x if necessary.
                let mut xj = cabs1(x.get_data()[ix(j)]);
                let mut skip_div = false;
                let tjjs;
                if nounit {
                    tjjs = ad[ia(j, j)] * cr(tscal);
                } else {
                    tjjs = cr(tscal);
                    if tscal == one {
                        skip_div = true;
                    }
                }
                if !skip_div {
                    let tjj = cabs1(tjjs);
                    if tjj > smlnum {
                        // abs(A(j,j)) > SMLNUM:
                        if tjj < one && xj > tjj * bignum {
                            // Scale x by 1/b(j).
                            let rec = one / xj;
                            (kit.zdscal)(n, rec, x, 1);
                            scale = scale * rec;
                            xmax = xmax * rec;
                        }
                        let q = (kit.ladiv)(x.get_data()[ix(j)], tjjs);
                        x.get_data_mut()[ix(j)] = q;
                        xj = cabs1(q);
                    } else if tjj > zero {
                        // 0 < abs(A(j,j)) <= SMLNUM:
                        if xj > tjj * bignum {
                            // Scale x by (1/abs(x(j)))*abs(A(j,j))*BIGNUM to
                            // avoid overflow when dividing by A(j,j).
                            let mut rec = (tjj * bignum) / xj;
                            if cn(cnorm, j) > one {
                                // Scale by 1/CNORM(j) to avoid overflow when
                                // multiplying x(j) times column j.
                                rec = rec / cn(cnorm, j);
                            }
                            (kit.zdscal)(n, rec, x, 1);
                            scale = scale * rec;
                            xmax = xmax * rec;
                        }
                        let q = (kit.ladiv)(x.get_data()[ix(j)], tjjs);
                        x.get_data_mut()[ix(j)] = q;
                        xj = cabs1(q);
                    } else {
                        // A(j,j) = 0: Set x(1:n) = 0, x(j) = 1, and scale =
                        // 0, and compute a solution to A*x = 0.
                        for i in 1..=n {
                            x.get_data_mut()[ix(i)] = czero;
                        }
                        x.get_data_mut()[ix(j)] = cone;
                        xj = one;
                        scale = zero;
                        xmax = zero;
                    }
                }
                // Scale x if necessary to avoid overflow when adding a
                // multiple of column j of A.
                if xj > one {
                    let mut rec = one / xj;
                    if cn(cnorm, j) > (bignum - xmax) * rec {
                        // Scale x by 1/(2*abs(x(j))).
                        rec = rec * half;
                        (kit.zdscal)(n, rec, x, 1);
                        scale = scale * rec;
                    }
                } else if xj * cn(cnorm, j) > (bignum - xmax) {
                    // Scale x by 1/2.
                    (kit.zdscal)(n, half, x, 1);
                    scale = scale * half;
                }

                if upper {
                    if j > 1 {
                        // Compute the update x(1:j-1) := x(1:j-1) -
                        // x(j)* A(1:j-1,j)
                        let alpha = -(x.get_data()[ix(j)] * cr(tscal));
                        let col = vget(ad, ia(1, j), 1, (j - 1) as usize);
                        let mut xv = xvec(x.get_data(), 1, j - 1);
                        (kit.axpy)(j - 1, alpha, &col, 1, &mut xv, 1);
                        vput(x.get_data_mut(), 0, 1, (j - 1) as usize, &xv);
                        let all = xvec(x.get_data(), 1, j - 1);
                        let i = (kit.iamax_c)(j - 1, &all, 1);
                        xmax = cabs1(x.get_data()[ix(i)]);
                    }
                } else if j < n {
                    // Compute the update x(j+1:n) := x(j+1:n) - x(j)*
                    // A(j+1:n,j)
                    let alpha = -(x.get_data()[ix(j)] * cr(tscal));
                    let col = vget(ad, ia(j + 1, j), 1, (n - j) as usize);
                    let mut xv = xvec(x.get_data(), j + 1, n - j);
                    (kit.axpy)(n - j, alpha, &col, 1, &mut xv, 1);
                    vput(x.get_data_mut(), ix(j + 1), 1, (n - j) as usize, &xv);
                    let all = xvec(x.get_data(), j + 1, n - j);
                    let i = j + (kit.iamax_c)(n - j, &all, 1);
                    xmax = cabs1(x.get_data()[ix(i)]);
                }
            }
        } else {
            // Solve A**T * x = b  (trans == 'T')  or  A**H * x = b ('C')
            let conj = trans == Trans::ConjugateTranspose;
            for j in order(jfirst, jlast, jinc) {
                // Compute x(j) = b(j) - sum A(k,j)*x(k). k<>j
                let mut xj = cabs1(x.get_data()[ix(j)]);
                let mut uscal = cr(tscal);
                let mut rec = one / xmax.gmax(one);
                let diagj = if conj {
                    ad[ia(j, j)].conjugate()
                } else {
                    ad[ia(j, j)]
                };
                let mut tjjs;
                if cn(cnorm, j) > (bignum - xj) * rec {
                    // If x(j) could overflow, scale x by 1/(2*XMAX).
                    rec = rec * half;
                    if nounit {
                        tjjs = diagj * cr(tscal);
                    } else {
                        tjjs = cr(tscal);
                    }
                    let tjj = cabs1(tjjs);
                    if tjj > one {
                        // Divide by A(j,j) when scaling x if A(j,j) > 1.
                        rec = one.min(rec * tjj);
                        uscal = (kit.ladiv)(uscal, tjjs);
                    }
                    if rec < one {
                        (kit.zdscal)(n, rec, x, 1);
                        scale = scale * rec;
                        xmax = xmax * rec;
                    }
                } else {
                    tjjs = czero;
                }
                let _ = &mut tjjs;

                let mut csumj = czero;
                if uscal == cr(one) {
                    // If the scaling needed for A in the dot product is 1,
                    // call ZDOTU to perform the dot product.
                    let dot = if conj { kit.dotc } else { kit.dotu };
                    if upper {
                        let col = vget(ad, ia(1, j), 1, (j - 1).max(0) as usize);
                        let xv = xvec(x.get_data(), 1, j - 1);
                        csumj = dot(j - 1, &col, 1, &xv, 1);
                    } else if j < n {
                        let col = vget(ad, ia(j + 1, j), 1, (n - j) as usize);
                        let xv = xvec(x.get_data(), j + 1, n - j);
                        csumj = dot(n - j, &col, 1, &xv, 1);
                    }
                } else {
                    // Otherwise, use in-line code for the dot product.
                    let aij = |i: i32| {
                        if conj {
                            ad[ia(i, j)].conjugate()
                        } else {
                            ad[ia(i, j)]
                        }
                    };
                    if upper {
                        for i in 1..j {
                            csumj = csumj + (aij(i) * uscal) * x.get_data()[ix(i)];
                        }
                    } else if j < n {
                        for i in j + 1..=n {
                            csumj = csumj + (aij(i) * uscal) * x.get_data()[ix(i)];
                        }
                    }
                }

                if uscal == cr(tscal) {
                    // Compute x(j) := ( x(j) - CSUMJ ) / A(j,j) if 1/A(j,j)
                    // was not used to scale the dotproduct.
                    let xnew = x.get_data()[ix(j)] - csumj;
                    x.get_data_mut()[ix(j)] = xnew;
                    xj = cabs1(xnew);
                    let mut skip = false;
                    if nounit {
                        // Compute x(j) = x(j) / A(j,j), scaling if necessary.
                        tjjs = diagj * cr(tscal);
                    } else {
                        tjjs = cr(tscal);
                        if tscal == one {
                            skip = true;
                        }
                    }
                    if !skip {
                        let tjj = cabs1(tjjs);
                        if tjj > smlnum {
                            // abs(A(j,j)) > SMLNUM:
                            if tjj < one && xj > tjj * bignum {
                                // Scale X by 1/abs(x(j)).
                                let rec = one / xj;
                                (kit.zdscal)(n, rec, x, 1);
                                scale = scale * rec;
                                xmax = xmax * rec;
                            }
                            let q = (kit.ladiv)(x.get_data()[ix(j)], tjjs);
                            x.get_data_mut()[ix(j)] = q;
                        } else if tjj > zero {
                            // 0 < abs(A(j,j)) <= SMLNUM:
                            if xj > tjj * bignum {
                                // Scale x by (1/abs(x(j)))*abs(A(j,j))*BIGNUM.
                                let rec = (tjj * bignum) / xj;
                                (kit.zdscal)(n, rec, x, 1);
                                scale = scale * rec;
                                xmax = xmax * rec;
                            }
                            let q = (kit.ladiv)(x.get_data()[ix(j)], tjjs);
                            x.get_data_mut()[ix(j)] = q;
                        } else {
                            // A(j,j) = 0: Set x(1:n) = 0, x(j) = 1, and scale
                            // = 0 and compute a solution to A**T *x = 0.
                            for i in 1..=n {
                                x.get_data_mut()[ix(i)] = czero;
                            }
                            x.get_data_mut()[ix(j)] = cone;
                            scale = zero;
                            xmax = zero;
                        }
                    }
                } else {
                    // Compute x(j) := x(j) / A(j,j) - CSUMJ if the dot product
                    // has already been divided by 1/A(j,j).
                    let q = (kit.ladiv)(x.get_data()[ix(j)], tjjs) - csumj;
                    x.get_data_mut()[ix(j)] = q;
                }
                xmax = xmax.gmax(cabs1(x.get_data()[ix(j)]));
            }
        }
        scale = scale / tscal;
    }

    // Scale the column norms by 1/TSCAL for return.
    if tscal != one {
        (kit.dscal)(n, one / tscal, cnorm, 1);
    }
    Ok(scale)
}

// ---------------------------------------------------------------------------
// Real single and double precision (`slatrs`, `dlatrs`)
// ---------------------------------------------------------------------------

mod real {
    //! The real `latrs`, on flat slices with 1-based Fortran indexing helpers.

    use fortran_array::prelude::*;

    use crate::blas::trsv::trsv;
    use crate::error::{LapackError, Result};
    use crate::helpers::GfMaxMin;
    use crate::helpers::blocks::{block, vector};
    use crate::helpers::jacobi::Ops;
    use crate::options::{Diag, Trans, Uplo};

    fn asum<R: RealScalar>(x: &[R]) -> R {
        let mut t = R::zero();
        for v in x {
            t = t + v.abs();
        }
        t
    }

    fn idamax<R: Ops>(x: &[R]) -> usize {
        let v = vector(x);
        crate::blas::iamax::iamax_real(x.len() as i32, &v, 1) as usize
    }

    fn scal<R: RealScalar>(sa: R, x: &mut [R]) {
        if sa == R::one() {
            return;
        }
        for v in x {
            *v = *v * sa;
        }
    }

    /// `DLANGE('M', ...)` of a vector: the largest magnitude, NaN-propagating.
    fn lange_max<R: RealScalar>(x: &[R]) -> R {
        let mut value = R::zero();
        for v in x {
            let t = v.abs();
            if value < t || t.is_nan() {
                value = t;
            }
        }
        value
    }

    #[allow(
        clippy::too_many_lines,
        clippy::float_cmp,
        clippy::cognitive_complexity
    )]
    pub(super) fn latrs<R: Ops>(
        uplo: Uplo,
        trans: Trans,
        diag: Diag,
        normin: bool,
        n: i32,
        a: &[R],
        lda: i32,
        x: &mut [R],
        cnorm: &mut [R],
    ) -> Result<R> {
        if n < 0 {
            return Err(LapackError::invalid_argument(5, "N must be non-negative"));
        }
        if lda < 1.max(n) {
            return Err(LapackError::invalid_argument(
                7,
                "LDA must be at least max(1, N)",
            ));
        }
        let (zero, half, one) = (R::zero(), R::from(0.5).unwrap(), R::one());
        let upper = uplo == Uplo::Upper;
        let notran = trans == Trans::NoTranspose;
        let nounit = diag == Diag::NonUnit;
        let mut scale = one;
        if n == 0 {
            return Ok(scale);
        }
        let (nu, ld) = (n as usize, lda as usize);
        let at = |i: usize, j: usize| a[(i - 1) + (j - 1) * ld];
        let col = |j: usize, from: usize, len: usize| {
            &a[(from - 1) + (j - 1) * ld..(from - 1) + (j - 1) * ld + len]
        };
        let smlnum = R::safe_min() / <R as Ops>::eps().mul(R::from(2).unwrap());
        let bignum = one / smlnum;
        if !normin {
            if upper {
                for j in 1..=nu {
                    cnorm[j - 1] = asum(col(j, 1, j - 1));
                }
            } else {
                for j in 1..nu {
                    cnorm[j - 1] = asum(col(j, j + 1, nu - j));
                }
                cnorm[nu - 1] = zero;
            }
        }
        let imax = idamax(&cnorm[..nu]);
        let mut tmax = cnorm[imax - 1];
        let tscal;
        if tmax <= bignum {
            tscal = one;
        } else if tmax <= R::overflow() {
            tscal = one / (smlnum * tmax);
            scal(tscal, &mut cnorm[..nu]);
        } else {
            tmax = zero;
            if upper {
                for j in 2..=nu {
                    tmax = lange_max(col(j, 1, j - 1)).max(tmax);
                }
            } else {
                for j in 1..nu {
                    tmax = lange_max(col(j, j + 1, nu - j)).max(tmax);
                }
            }
            if tmax <= R::overflow() {
                tscal = one / (smlnum * tmax);
                for j in 1..=nu {
                    if cnorm[j - 1] <= R::overflow() {
                        cnorm[j - 1] = cnorm[j - 1] * tscal;
                    } else {
                        cnorm[j - 1] = zero;
                        if upper {
                            for i in 1..j {
                                cnorm[j - 1] = cnorm[j - 1] + tscal * at(i, j).abs();
                            }
                        } else {
                            for i in (j + 1)..=nu {
                                cnorm[j - 1] = cnorm[j - 1] + tscal * at(i, j).abs();
                            }
                        }
                    }
                }
            } else {
                // Overflow is unavoidable: let the Level 2 BLAS try.
                call_trsv(uplo, trans, diag, nu, a, ld, x);
                return Ok(scale);
            }
        }
        let jx = idamax(&x[..nu]);
        let mut xmax = x[jx - 1].abs();
        let mut xbnd = xmax;
        let (jfirst, jlast, jinc): (i64, i64, i64);
        let mut grow;
        let range = |first: i64, last: i64, inc: i64| -> Vec<usize> {
            let mut v = Vec::new();
            let mut j = first;
            while (inc > 0 && j <= last) || (inc < 0 && j >= last) {
                v.push(j as usize);
                j += inc;
            }
            v
        };
        if notran {
            if upper {
                (jfirst, jlast, jinc) = (nu as i64, 1, -1);
            } else {
                (jfirst, jlast, jinc) = (1, nu as i64, 1);
            }
            if tscal != one {
                grow = zero;
            } else if nounit {
                grow = one / xbnd.max(smlnum);
                xbnd = grow;
                let mut completed = true;
                for j in range(jfirst, jlast, jinc) {
                    if grow <= smlnum {
                        completed = false;
                        break;
                    }
                    let tjj = at(j, j).abs();
                    xbnd = xbnd.min(one.min(tjj) * grow);
                    if tjj + cnorm[j - 1] >= smlnum {
                        grow = grow * (tjj / (tjj + cnorm[j - 1]));
                    } else {
                        grow = zero;
                    }
                }
                if completed {
                    grow = xbnd;
                }
            } else {
                grow = one.min(one / xbnd.max(smlnum));
                for j in range(jfirst, jlast, jinc) {
                    if grow <= smlnum {
                        break;
                    }
                    grow = grow * (one / (one + cnorm[j - 1]));
                }
            }
        } else {
            if upper {
                (jfirst, jlast, jinc) = (1, nu as i64, 1);
            } else {
                (jfirst, jlast, jinc) = (nu as i64, 1, -1);
            }
            if tscal != one {
                grow = zero;
            } else if nounit {
                grow = one / xbnd.max(smlnum);
                xbnd = grow;
                let mut completed = true;
                for j in range(jfirst, jlast, jinc) {
                    if grow <= smlnum {
                        completed = false;
                        break;
                    }
                    let xj = one + cnorm[j - 1];
                    grow = grow.min(xbnd / xj);
                    let tjj = at(j, j).abs();
                    if xj > tjj {
                        xbnd = xbnd * (tjj / xj);
                    }
                }
                if completed {
                    grow = grow.min(xbnd);
                }
            } else {
                grow = one.min(one / xbnd.max(smlnum));
                for j in range(jfirst, jlast, jinc) {
                    if grow <= smlnum {
                        break;
                    }
                    let xj = one + cnorm[j - 1];
                    grow = grow / xj;
                }
            }
        }
        if grow * tscal > smlnum {
            call_trsv(uplo, trans, diag, nu, a, ld, x);
        } else {
            if xmax > bignum {
                scale = bignum / xmax;
                scal(scale, &mut x[..nu]);
                xmax = bignum;
            }
            if notran {
                for j in range(jfirst, jlast, jinc) {
                    let mut xj = x[j - 1].abs();
                    let tjjs;
                    let mut skip = false;
                    if nounit {
                        tjjs = at(j, j) * tscal;
                    } else {
                        tjjs = tscal;
                        if tscal == one {
                            skip = true;
                        }
                    }
                    if !skip {
                        let tjj = tjjs.abs();
                        if tjj > smlnum {
                            if tjj < one && xj > tjj * bignum {
                                let rec = one / xj;
                                scal(rec, &mut x[..nu]);
                                scale = scale * rec;
                                xmax = xmax * rec;
                            }
                            x[j - 1] = x[j - 1] / tjjs;
                            xj = x[j - 1].abs();
                        } else if tjj > zero {
                            if xj > tjj * bignum {
                                let mut rec = (tjj * bignum) / xj;
                                if cnorm[j - 1] > one {
                                    rec = rec / cnorm[j - 1];
                                }
                                scal(rec, &mut x[..nu]);
                                scale = scale * rec;
                                xmax = xmax * rec;
                            }
                            x[j - 1] = x[j - 1] / tjjs;
                            xj = x[j - 1].abs();
                        } else {
                            for v in &mut x[..nu] {
                                *v = zero;
                            }
                            x[j - 1] = one;
                            xj = one;
                            scale = zero;
                            xmax = zero;
                        }
                    }
                    if xj > one {
                        let mut rec = one / xj;
                        if cnorm[j - 1] > (bignum - xmax) * rec {
                            rec = rec * half;
                            scal(rec, &mut x[..nu]);
                            scale = scale * rec;
                        }
                    } else if xj * cnorm[j - 1] > (bignum - xmax) {
                        scal(half, &mut x[..nu]);
                        scale = scale * half;
                    }
                    if upper {
                        if j > 1 {
                            let alpha = -x[j - 1] * tscal;
                            if alpha != zero {
                                for i in 1..j {
                                    x[i - 1] = x[i - 1] + alpha * at(i, j);
                                }
                            }
                            let i = idamax(&x[..j - 1]);
                            xmax = x[i - 1].abs();
                        }
                    } else if j < nu {
                        let alpha = -x[j - 1] * tscal;
                        if alpha != zero {
                            for i in (j + 1)..=nu {
                                x[i - 1] = x[i - 1] + alpha * at(i, j);
                            }
                        }
                        let i = j + idamax(&x[j..nu]);
                        xmax = x[i - 1].abs();
                    }
                }
            } else {
                for j in range(jfirst, jlast, jinc) {
                    let mut xj = x[j - 1].abs();
                    let mut uscal = tscal;
                    let mut rec = one / xmax.gmax(one);
                    let mut tjjs = zero;
                    if cnorm[j - 1] > (bignum - xj) * rec {
                        rec = rec * half;
                        if nounit {
                            tjjs = at(j, j) * tscal;
                        } else {
                            tjjs = tscal;
                        }
                        let tjj = tjjs.abs();
                        if tjj > one {
                            rec = one.min(rec * tjj);
                            uscal = uscal / tjjs;
                        }
                        if rec < one {
                            scal(rec, &mut x[..nu]);
                            scale = scale * rec;
                            xmax = xmax * rec;
                        }
                    }
                    let mut sumj = zero;
                    if uscal == one {
                        if upper {
                            for i in 1..j {
                                sumj = sumj + at(i, j) * x[i - 1];
                            }
                        } else if j < nu {
                            for i in (j + 1)..=nu {
                                sumj = sumj + at(i, j) * x[i - 1];
                            }
                        }
                    } else if upper {
                        for i in 1..j {
                            sumj = sumj + (at(i, j) * uscal) * x[i - 1];
                        }
                    } else if j < nu {
                        for i in (j + 1)..=nu {
                            sumj = sumj + (at(i, j) * uscal) * x[i - 1];
                        }
                    }
                    if uscal == tscal {
                        x[j - 1] = x[j - 1] - sumj;
                        xj = x[j - 1].abs();
                        let mut skip = false;
                        if nounit {
                            tjjs = at(j, j) * tscal;
                        } else {
                            tjjs = tscal;
                            if tscal == one {
                                skip = true;
                            }
                        }
                        if !skip {
                            let tjj = tjjs.abs();
                            if tjj > smlnum {
                                if tjj < one && xj > tjj * bignum {
                                    let rec = one / xj;
                                    scal(rec, &mut x[..nu]);
                                    scale = scale * rec;
                                    xmax = xmax * rec;
                                }
                                x[j - 1] = x[j - 1] / tjjs;
                            } else if tjj > zero {
                                if xj > tjj * bignum {
                                    let rec = (tjj * bignum) / xj;
                                    scal(rec, &mut x[..nu]);
                                    scale = scale * rec;
                                    xmax = xmax * rec;
                                }
                                x[j - 1] = x[j - 1] / tjjs;
                            } else {
                                for v in &mut x[..nu] {
                                    *v = zero;
                                }
                                x[j - 1] = one;
                                scale = zero;
                                xmax = zero;
                            }
                        }
                    } else {
                        x[j - 1] = x[j - 1] / tjjs - sumj;
                    }
                    xmax = xmax.gmax(x[j - 1].abs());
                }
            }
            scale = scale / tscal;
        }
        if tscal != one {
            scal(one / tscal, &mut cnorm[..nu]);
        }
        Ok(scale)
    }

    fn call_trsv<R: Ops>(
        uplo: Uplo,
        trans: Trans,
        diag: Diag,
        n: usize,
        a: &[R],
        ld: usize,
        x: &mut [R],
    ) {
        let am = block(a, 0, ld, n, n);
        let mut xv = vector(&x[..n]);
        let _ = trsv(
            uplo,
            trans,
            diag,
            n as i32,
            &am,
            n.max(1) as i32,
            &mut xv,
            1,
        );
        x[..n].copy_from_slice(&xv.get_data()[..n]);
    }
}

macro_rules! latrs_real_api {
    ($(#[$doc:meta])* $name:ident, $r:ty) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo,
            trans: Trans,
            diag: Diag,
            normin: bool,
            n: i32,
            a: &FortranArray<$r>,
            lda: i32,
            x: &mut FortranArray<$r>,
            cnorm: &mut FortranArray<$r>,
        ) -> Result<$r> {
            real::latrs(
                uplo, trans, diag, normin, n, a.get_data(), lda, x.get_data_mut(),
                cnorm.get_data_mut(),
            )
        }
    };
}

latrs_real_api!(
    /// Real Single Precision implementation of latrs
    slatrs,
    f32
);
latrs_real_api!(
    /// Real Double Precision implementation of latrs
    dlatrs,
    f64
);
