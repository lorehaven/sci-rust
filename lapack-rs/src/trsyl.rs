//! Solves the real or complex Sylvester matrix equation.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `trsyl` solves `op(A)*X + X*op(B) = scale*C` (`isgn = 1`) or
//! `op(A)*X - X*op(B) = scale*C` (`isgn = -1`), where `A` (`m` by `m`) and
//! `B` (`n` by `n`) are upper quasi-triangular (real, in canonical Schur
//! form) or upper triangular (complex), and `op(M)` is `M`, `Mᵀ` or `Mᴴ`.
//! `scale` is chosen `<= 1` to avoid overflow in `X`.
//!
//! The real forms are `strsyl`/`dtrsyl`; the complex ones `ctrsyl`/`ztrsyl`
//! (which accept only [`Trans::NoTranspose`] and
//! [`Trans::ConjugateTranspose`]).
//!
//! # Arguments
//! - `trana`, `tranb`: The form of `op(A)` and `op(B)`.
//! - `isgn`: `+1` or `-1`, the sign in the equation.
//! - `m`, `n`: The orders of `A` and `B`.
//! - `a`, `lda`, `b`, `ldb`: The (quasi-)triangular matrices.
//! - `c`, `ldc`: `[in,out]` the right-hand side `C` (`m` by `n`); overwritten
//!   by the solution `X`.
//! - `scale`: `[out]` the scale factor.
//!
//! # Errors
//! Validates `trana` (1), `tranb` (2), `isgn` (3), `m` (4), `n` (5), `lda`
//! (7), `ldb` (9) and `ldc` (11).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(1)` if `A` and `-ISGN*B` have common or very close
//! eigenvalues, so that perturbed values were used to solve the equation.

#![allow(
    clippy::assign_op_pattern,
    clippy::branches_sharing_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cognitive_complexity,
    clippy::explicit_counter_loop,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::many_single_char_names,
    clippy::needless_pass_by_ref_mut,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_wraps
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::helpers::blocks::block;
use crate::ladiv::{cladiv, zladiv};
use crate::laln2::{dlaln2, slaln2};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lange::{clange, dlange, slange, zlange};
use crate::lasy2::{dlasy2, slasy2};
use crate::options::{Norm, Trans};

type Laln2<R> = fn(
    bool,
    i32,
    i32,
    R,
    R,
    &FortranArray<R>,
    i32,
    R,
    R,
    &FortranArray<R>,
    i32,
    R,
    R,
    &mut FortranArray<R>,
    i32,
    &mut R,
    &mut R,
    &mut i32,
);
type Lasy2<R> = fn(
    bool,
    bool,
    i32,
    i32,
    i32,
    &FortranArray<R>,
    i32,
    &FortranArray<R>,
    i32,
    &FortranArray<R>,
    i32,
    &mut R,
    &mut FortranArray<R>,
    i32,
    &mut R,
    &mut i32,
);
type Lange<T, R> = fn(Norm, i32, i32, &FortranArray<T>, i32, &mut FortranArray<R>) -> R;

macro_rules! trsyl_real {
    ($(#[$doc:meta])* $name:ident, $t:ty, $lamch:ident, $lange:ident, $laln2:ident, $lasy2:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            trana: Trans,
            tranb: Trans,
            isgn: i32,
            m: i32,
            n: i32,
            a: &FortranArray<$t>,
            lda: i32,
            b: &FortranArray<$t>,
            ldb: i32,
            c: &mut FortranArray<$t>,
            ldc: i32,
            scale: &mut $t,
        ) -> Result<i32> {
            trsyl_r::<$t>(
                trana, tranb, isgn, m, n, a, lda, b, ldb, c, ldc, scale,
                ($lamch(MachineParam::Precision), $lamch(MachineParam::SafeMin)),
                $lange, $laln2, $lasy2,
            )
        }
    };
}
macro_rules! trsyl_complex {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $lamch:ident, $lange:ident, $ladiv:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            trana: Trans,
            tranb: Trans,
            isgn: i32,
            m: i32,
            n: i32,
            a: &FortranArray<$t>,
            lda: i32,
            b: &FortranArray<$t>,
            ldb: i32,
            c: &mut FortranArray<$t>,
            ldc: i32,
            scale: &mut $r,
        ) -> Result<i32> {
            trsyl_c::<$t, $r>(
                trana, tranb, isgn, m, n, a, lda, b, ldb, c, ldc, scale,
                ($lamch(MachineParam::Precision), $lamch(MachineParam::SafeMin)),
                $lange, $ladiv,
            )
        }
    };
}

trsyl_real!(
    /// Real Single Precision implementation of trsyl
    strsyl,
    f32,
    slamch,
    slange,
    slaln2,
    slasy2
);
trsyl_real!(
    /// Real Double Precision implementation of trsyl
    dtrsyl,
    f64,
    dlamch,
    dlange,
    dlaln2,
    dlasy2
);
trsyl_complex!(
    /// Complex Single Precision implementation of trsyl
    ctrsyl,
    Complex<f32>,
    f32,
    slamch,
    clange,
    cladiv
);
trsyl_complex!(
    /// Complex Double Precision implementation of trsyl
    ztrsyl,
    Complex<f64>,
    f64,
    dlamch,
    zlange,
    zladiv
);

fn validate(
    complex: bool,
    trana: Trans,
    tranb: Trans,
    isgn: i32,
    m: i32,
    n: i32,
    lda: i32,
    ldb: i32,
    ldc: i32,
) -> Result<()> {
    let bad = |t: Trans| complex && t == Trans::Transpose;
    if bad(trana) {
        return Err(LapackError::invalid_argument(
            1,
            "TRANA must be NoTranspose or ConjugateTranspose",
        ));
    }
    if bad(tranb) {
        return Err(LapackError::invalid_argument(
            2,
            "TRANB must be NoTranspose or ConjugateTranspose",
        ));
    }
    if isgn != 1 && isgn != -1 {
        return Err(LapackError::invalid_argument(3, "ISGN must be 1 or -1"));
    }
    if m < 0 {
        return Err(LapackError::invalid_argument(4, "M must be non-negative"));
    }
    if n < 0 {
        return Err(LapackError::invalid_argument(5, "N must be non-negative"));
    }
    if lda < 1.max(m) {
        return Err(LapackError::invalid_argument(
            7,
            "LDA must be at least max(1, M)",
        ));
    }
    if ldb < 1.max(n) {
        return Err(LapackError::invalid_argument(
            9,
            "LDB must be at least max(1, N)",
        ));
    }
    if ldc < 1.max(m) {
        return Err(LapackError::invalid_argument(
            11,
            "LDC must be at least max(1, M)",
        ));
    }
    Ok(())
}

/// Sequential dot product `sum x_i*y_i` over strided slices.
pub(crate) fn dotp<R: RealScalar>(
    n: i32,
    x: &[R],
    xo: usize,
    incx: usize,
    y: &[R],
    yo: usize,
    incy: usize,
) -> R {
    let mut s = R::zero();
    for i in 0..n.max(0) as usize {
        s = s + x[xo + i * incx] * y[yo + i * incy];
    }
    s
}

/// The dot product of complex slices, conjugating `x` when `conj` is set.
fn dotc<T: Scalar + Number>(
    conj: bool,
    n: i32,
    x: &[T],
    xo: usize,
    incx: usize,
    y: &[T],
    yo: usize,
    incy: usize,
) -> T {
    let mut s = T::zero();
    for i in 0..n.max(0) as usize {
        let xv = x[xo + i * incx];
        s += (if conj { xv.conjugate() } else { xv }) * y[yo + i * incy];
    }
    s
}

/// The 1-based `(first, last)` row/column blocks, in processing order.
fn blocks_of<R: RealScalar>(n: usize, ascending: bool, t: &[R], ld: usize) -> Vec<(usize, usize)> {
    let mut v = Vec::new();
    if ascending {
        let mut next = 1;
        for l in 1..=n {
            if l < next {
                continue;
            }
            if l != n && t[(l - 1) * ld + l] != R::zero() {
                v.push((l, l + 1));
                next = l + 2;
            } else {
                v.push((l, l));
                next = l + 1;
            }
        }
    } else {
        let mut next = n as isize;
        for l in (1..=n).rev() {
            if (l as isize) > next {
                continue;
            }
            if l != 1 && t[(l - 2) * ld + l - 1] != R::zero() {
                v.push((l - 1, l));
                next = l as isize - 2;
            } else {
                v.push((l, l));
                next = l as isize - 1;
            }
        }
    }
    v
}

fn trsyl_r<R: RealScalar + Number>(
    trana: Trans,
    tranb: Trans,
    isgn: i32,
    m: i32,
    n: i32,
    a: &FortranArray<R>,
    lda: i32,
    b: &FortranArray<R>,
    ldb: i32,
    c: &mut FortranArray<R>,
    ldc: i32,
    scale: &mut R,
    (eps, safmin): (R, R),
    lange: Lange<R, R>,
    laln2: Laln2<R>,
    lasy2: Lasy2<R>,
) -> Result<i32> {
    validate(false, trana, tranb, isgn, m, n, lda, ldb, ldc)?;
    let notrna = trana == Trans::NoTranspose;
    let notrnb = tranb == Trans::NoTranspose;
    let mut info = 0;
    *scale = R::one();
    if m == 0 || n == 0 {
        return Ok(0);
    }
    let one = R::one();
    let mut smlnum = safmin;
    smlnum = smlnum * R::from(m * n).expect("fits") / eps;
    let bignum = one / smlnum;
    let mut dum = FortranArray::new(&[R::zero()], &[1]);
    let smin = smlnum
        .max(eps * lange(Norm::Max, m, m, a, lda, &mut dum))
        .max(eps * lange(Norm::Max, n, n, b, ldb, &mut dum));
    let sgn = R::from(isgn).expect("fits");
    let (mu, nu, ldau, ldbu, ldcu) = (
        m as usize,
        n as usize,
        lda as usize,
        ldb as usize,
        ldc as usize,
    );
    let ad = a.get_data();
    let bd = b.get_data();
    // Processing order of the row blocks (A) and column blocks (B).
    let lblocks = blocks_of(nu, notrnb, bd, ldbu);
    let kblocks = blocks_of(mu, !notrna, ad, ldau);
    // For the transposed B the column blocks run downward: `blocks_of`
    // treats `ascending = notrnb`; likewise the row blocks are ascending
    // exactly when A is transposed.
    let cd = c.get_data_mut();
    let ci = |i: usize, j: usize| (i - 1) + (j - 1) * ldcu;
    for &(l1, l2) in &lblocks {
        for &(k1, k2) in &kblocks {
            let (nl, nk) = (l2 - l1 + 1, k2 - k1 + 1);
            let mut vec = [R::zero(); 4];
            for i in 0..nk {
                for j in 0..nl {
                    let (kk, ll) = (k1 + i, l1 + j);
                    let suml = if notrna {
                        let col = (k2 + 1).min(mu);
                        dotp(
                            (mu - k2) as i32,
                            ad,
                            (col - 1) * ldau + kk - 1,
                            ldau,
                            cd,
                            ci(col, ll),
                            1,
                        )
                    } else {
                        dotp((k1 - 1) as i32, ad, (kk - 1) * ldau, 1, cd, ci(1, ll), 1)
                    };
                    let sumr = if notrnb {
                        dotp((l1 - 1) as i32, cd, ci(kk, 1), ldcu, bd, (ll - 1) * ldbu, 1)
                    } else {
                        let col = (l2 + 1).min(nu);
                        dotp(
                            (nu - l2) as i32,
                            cd,
                            ci(kk, col),
                            ldcu,
                            bd,
                            (col - 1) * ldbu + ll - 1,
                            ldbu,
                        )
                    };
                    let mut v = cd[ci(kk, ll)] - (suml + sgn * sumr);
                    if nl == 2 && nk == 1 {
                        v = sgn * v;
                    }
                    let slot = if nk == 1 && nl == 2 { j } else { i + 2 * j };
                    vec[slot] = v;
                }
            }
            let bkl = bd[(l1 - 1) * ldbu + l1 - 1];
            let akk = ad[(k1 - 1) * ldau + k1 - 1];
            let mut scaloc = one;
            let mut x = [R::zero(); 4];
            if nl == 1 && nk == 1 {
                let mut a11 = akk + sgn * bkl;
                let mut da11 = a11.abs();
                if da11 <= smin {
                    a11 = smin;
                    da11 = smin;
                    info = 1;
                }
                let db = vec[0].abs();
                if da11 < one && db > one && db > bignum * da11 {
                    scaloc = one / db;
                }
                x[0] = (vec[0] * scaloc) / a11;
            } else if nl == 1 && nk == 2 {
                let ab = block(ad, (k1 - 1) * ldau + k1 - 1, ldau, 2, 2);
                let vv = FortranArray::new(&vec[..2], &[2, 1]);
                let mut xx = FortranArray::new(&[R::zero(); 2], &[2, 1]);
                let (mut xnorm, mut ierr) = (R::zero(), 0);
                laln2(
                    !notrna,
                    2,
                    1,
                    smin,
                    one,
                    &ab,
                    2,
                    one,
                    one,
                    &vv,
                    2,
                    -(sgn * bkl),
                    R::zero(),
                    &mut xx,
                    2,
                    &mut scaloc,
                    &mut xnorm,
                    &mut ierr,
                );
                if ierr != 0 {
                    info = 1;
                }
                x[..2].copy_from_slice(xx.get_data());
            } else if nl == 2 && nk == 1 {
                let bb = block(bd, (l1 - 1) * ldbu + l1 - 1, ldbu, 2, 2);
                let vv = FortranArray::new(&vec[..2], &[2, 1]);
                let mut xx = FortranArray::new(&[R::zero(); 2], &[2, 1]);
                let (mut xnorm, mut ierr) = (R::zero(), 0);
                laln2(
                    notrnb,
                    2,
                    1,
                    smin,
                    one,
                    &bb,
                    2,
                    one,
                    one,
                    &vv,
                    2,
                    -(sgn * akk),
                    R::zero(),
                    &mut xx,
                    2,
                    &mut scaloc,
                    &mut xnorm,
                    &mut ierr,
                );
                if ierr != 0 {
                    info = 1;
                }
                x[..2].copy_from_slice(xx.get_data());
            } else {
                let ab = block(ad, (k1 - 1) * ldau + k1 - 1, ldau, 2, 2);
                let bb = block(bd, (l1 - 1) * ldbu + l1 - 1, ldbu, 2, 2);
                let vv = FortranArray::new(&vec, &[2, 2]);
                let mut xx = FortranArray::new(&[R::zero(); 4], &[2, 2]);
                let (mut xnorm, mut ierr) = (R::zero(), 0);
                lasy2(
                    !notrna,
                    !notrnb,
                    isgn,
                    2,
                    2,
                    &ab,
                    2,
                    &bb,
                    2,
                    &vv,
                    2,
                    &mut scaloc,
                    &mut xx,
                    2,
                    &mut xnorm,
                    &mut ierr,
                );
                if ierr != 0 {
                    info = 1;
                }
                x.copy_from_slice(xx.get_data());
            }
            if scaloc != one {
                for j in 0..nu {
                    for i in 0..mu {
                        cd[i + j * ldcu] = scaloc * cd[i + j * ldcu];
                    }
                }
                *scale = *scale * scaloc;
            }
            if nl == 1 && nk == 1 {
                cd[ci(k1, l1)] = x[0];
            } else if nl == 1 {
                cd[ci(k1, l1)] = x[0];
                cd[ci(k2, l1)] = x[1];
            } else if nk == 1 {
                cd[ci(k1, l1)] = x[0];
                cd[ci(k1, l2)] = x[1];
            } else {
                cd[ci(k1, l1)] = x[0];
                cd[ci(k1, l2)] = x[2];
                cd[ci(k2, l1)] = x[1];
                cd[ci(k2, l2)] = x[3];
            }
        }
    }
    Ok(info)
}

fn trsyl_c<T: Scalar<Real = R> + Number + core::ops::Neg<Output = T>, R: RealScalar>(
    trana: Trans,
    tranb: Trans,
    isgn: i32,
    m: i32,
    n: i32,
    a: &FortranArray<T>,
    lda: i32,
    b: &FortranArray<T>,
    ldb: i32,
    c: &mut FortranArray<T>,
    ldc: i32,
    scale: &mut R,
    (eps, safmin): (R, R),
    lange: Lange<T, R>,
    ladiv: fn(T, T) -> T,
) -> Result<i32> {
    validate(true, trana, tranb, isgn, m, n, lda, ldb, ldc)?;
    let notrna = trana == Trans::NoTranspose;
    let notrnb = tranb == Trans::NoTranspose;
    let mut info = 0;
    *scale = R::one();
    if m == 0 || n == 0 {
        return Ok(0);
    }
    let one = R::one();
    let mut smlnum = safmin;
    smlnum = smlnum * R::from(m * n).expect("fits") / eps;
    let bignum = one / smlnum;
    let mut dum = FortranArray::new(&[R::zero()], &[1]);
    let smin = smlnum
        .max(eps * lange(Norm::Max, m, m, a, lda, &mut dum))
        .max(eps * lange(Norm::Max, n, n, b, ldb, &mut dum));
    let sgn = R::from(isgn).expect("fits");
    let sgn_c = T::from_real(sgn);
    let (mu, nu, ldau, ldbu, ldcu) = (
        m as usize,
        n as usize,
        lda as usize,
        ldb as usize,
        ldc as usize,
    );
    let ad = a.get_data();
    let bd = b.get_data();
    let cd = c.get_data_mut();
    let ci = |i: usize, j: usize| (i - 1) + (j - 1) * ldcu;
    let lorder: Vec<usize> = if notrnb {
        (1..=nu).collect()
    } else {
        (1..=nu).rev().collect()
    };
    let korder: Vec<usize> = if notrna {
        (1..=mu).rev().collect()
    } else {
        (1..=mu).collect()
    };
    for &l in &lorder {
        for &k in &korder {
            let (suml, sumr, vec, mut a11);
            if notrna {
                let col = (k + 1).min(mu);
                suml = dotc(
                    false,
                    (mu - k) as i32,
                    ad,
                    (col - 1) * ldau + k - 1,
                    ldau,
                    cd,
                    ci(col, l),
                    1,
                );
            } else {
                suml = dotc(true, (k - 1) as i32, ad, (k - 1) * ldau, 1, cd, ci(1, l), 1);
            }
            if notrnb {
                sumr = dotc(
                    false,
                    (l - 1) as i32,
                    cd,
                    ci(k, 1),
                    ldcu,
                    bd,
                    (l - 1) * ldbu,
                    1,
                );
                vec = cd[ci(k, l)] - (suml + sgn_c * sumr);
            } else {
                let col = (l + 1).min(nu);
                sumr = dotc(
                    true,
                    (nu - l) as i32,
                    cd,
                    ci(k, col),
                    ldcu,
                    bd,
                    (col - 1) * ldbu + l - 1,
                    ldbu,
                );
                vec = cd[ci(k, l)] - (suml + sgn_c * sumr.conjugate());
            }
            let akk = ad[(k - 1) * ldau + k - 1];
            let bll = bd[(l - 1) * ldbu + l - 1];
            a11 = match (notrna, notrnb) {
                (true, true) => akk + sgn_c * bll,
                (false, true) => akk.conjugate() + sgn_c * bll,
                (false, false) => (akk + sgn_c * bll).conjugate(),
                (true, false) => akk + sgn_c * bll.conjugate(),
            };
            let mut scaloc = one;
            let mut da11 = a11.real_part().abs() + a11.imag_part().abs();
            if da11 <= smin {
                a11 = T::from_real(smin);
                da11 = smin;
                info = 1;
            }
            let db = vec.real_part().abs() + vec.imag_part().abs();
            if da11 < one && db > one && db > bignum * da11 {
                scaloc = one / db;
            }
            let x11 = ladiv(vec * T::from_real(scaloc), a11);
            if scaloc != one {
                for j in 0..nu {
                    for i in 0..mu {
                        cd[i + j * ldcu] = cd[i + j * ldcu].scale_real(scaloc);
                    }
                }
                *scale = *scale * scaloc;
            }
            cd[ci(k, l)] = x11;
        }
    }
    Ok(info)
}
