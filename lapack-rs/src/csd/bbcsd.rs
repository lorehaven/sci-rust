//! `bbcsd` (s, d, c, z) and their workspace queries.

// Literal translation of the Fortran reference: integer casts, float comparisons and constant expressions mirror it and must stay bit-identical.
#![allow(
    clippy::approx_constant,
    clippy::branches_sharing_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::eq_op,
    clippy::erasing_op,
    clippy::float_cmp,
    clippy::fn_params_excessive_bools,
    clippy::identity_op,
    clippy::if_not_else,
    clippy::if_same_then_else,
    clippy::imprecise_flops,
    clippy::items_after_statements,
    clippy::suboptimal_flops,
    clippy::unreadable_literal,
    clippy::while_float,
    unreachable_code
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;
use num_core::{One, Zero};

use crate::blas::scal::{cscal, dscal, sscal, zscal};
use crate::blas::swap::{cswap, dswap, sswap, zswap};
use crate::error::{LapackError, Result};
use crate::helpers::win::{split_windows, sput_, swin, vwin, wview};
use crate::lamch::MachineParam;
use crate::lamch::{dlamch, slamch};
use crate::lartgp::{dlartgp, slartgp};
use crate::lartgs::{dlartgs, slartgs};
use crate::las2::{dlas2, slas2};
use crate::lasr::{clasr, dlasr, slasr, zlasr};
use crate::options::{Direct, Pivot, Side, Trans};

type Fa<T> = FortranArray<T>;

/// Fortran `MAX(a, b)`.
fn fmax<X: PartialOrd>(a: X, b: X) -> X {
    if b > a { b } else { a }
}

/// Fortran `MIN(a, b)`.
fn fmin<X: PartialOrd>(a: X, b: X) -> X {
    if b < a { b } else { a }
}

/// Fortran `INT(x)` of a real.
fn toi<R: RealScalar>(x: R) -> i32 {
    num_core::ToPrimitive::to_i32(&x).unwrap_or(0)
}

/// Real Single Precision implementation of `sbbcsd`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn sbbcsd_work_size(
    jobu1: bool,
    jobu2: bool,
    jobv1t: bool,
    jobv2t: bool,
    trans: Trans,
    m: i32,
    p: i32,
    q: i32,
    ldu1: i32,
    ldu2: i32,
    ldv1t: i32,
    ldv2t: i32,
) -> Result<i32> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut theta_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let theta = &mut theta_s;
    let mut phi_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let phi = &mut phi_s;
    let mut u1_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1, 1]);
    let u1 = &mut u1_s;
    let mut u2_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1, 1]);
    let u2 = &mut u2_s;
    let mut v1t_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1, 1]);
    let v1t = &mut v1t_s;
    let mut v2t_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1, 1]);
    let v2t = &mut v2t_s;
    let mut b11d_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let b11d = &mut b11d_s;
    let mut b11e_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let b11e = &mut b11e_s;
    let mut b12d_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let b12d = &mut b12d_s;
    let mut b12e_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let b12e = &mut b12e_s;
    let mut b21d_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let b21d = &mut b21d_s;
    let mut b21e_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let b21e = &mut b21e_s;
    let mut b22d_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let b22d = &mut b22d_s;
    let mut b22e_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let b22e = &mut b22e_s;
    let mut work_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let work = &mut work_s;
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut colmajor: bool = false;
    let mut lquery: bool = false;
    let mut restart11: bool = false;
    let mut restart12: bool = false;
    let mut restart21: bool = false;
    let mut restart22: bool = false;
    let mut wantu1: bool = false;
    let mut wantu2: bool = false;
    let mut wantv1t: bool = false;
    let mut wantv2t: bool = false;
    let mut i: i32 = 0;
    let mut imin: i32 = 0;
    let mut imax: i32 = 0;
    let mut iter: i32 = 0;
    let mut iu1cs: i32 = 0;
    let mut iu1sn: i32 = 0;
    let mut iu2cs: i32 = 0;
    let mut iu2sn: i32 = 0;
    let mut iv1tcs: i32 = 0;
    let mut iv1tsn: i32 = 0;
    let mut iv2tcs: i32 = 0;
    let mut iv2tsn: i32 = 0;
    let mut j: i32 = 0;
    let mut lworkmin: i32 = 0;
    let mut lworkopt: i32 = 0;
    let mut maxit: i32 = 0;
    let mut mini: i32 = 0;
    let mut b11bulge: f32 = zero;
    let mut b12bulge: f32 = zero;
    let mut b21bulge: f32 = zero;
    let mut b22bulge: f32 = zero;
    let mut dummy: f32 = zero;
    let mut eps: f32 = zero;
    let mut mu: f32 = zero;
    let mut nu: f32 = zero;
    let mut r_: f32 = zero;
    let mut sigma11: f32 = zero;
    let mut sigma21: f32 = zero;
    let mut temp: f32 = zero;
    let mut thetamax: f32 = zero;
    let mut thetamin: f32 = zero;
    let mut thresh: f32 = zero;
    let mut tol: f32 = zero;
    let mut tolmul: f32 = zero;
    let mut unfl: f32 = zero;
    let mut x1: f32 = zero;
    let mut x2: f32 = zero;
    let mut y1: f32 = zero;
    let mut y2: f32 = zero;
    lwork = -1;
    info = 0;
    lquery = (lwork == -(1));
    wantu1 = jobu1;
    wantu2 = jobu2;
    wantv1t = jobv1t;
    wantv2t = jobv2t;
    colmajor = !(trans == Trans::Transpose);
    if (m < 0) {
        info = -(6);
    } else if ((p < 0) || (p > m)) {
        info = -(7);
    } else if ((q < 0) || (q > m)) {
        info = -(8);
    } else if (((q > p) || (q > (m - p))) || (q > (m - q))) {
        info = -(8);
    } else if (wantu1 && (ldu1 < p)) {
        info = -(12);
    } else if (wantu2 && (ldu2 < (m - p))) {
        info = -(14);
    } else if (wantv1t && (ldv1t < q)) {
        info = -(16);
    } else if (wantv2t && (ldv2t < (m - q))) {
        info = -(18);
    }
    if ((info == 0) && (q == 0)) {
        lworkmin = 1;
        work[1_i32] = fr(lworkmin);
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    if (info == 0) {
        iu1cs = 1;
        iu1sn = (iu1cs + q);
        iu2cs = (iu1sn + q);
        iu2sn = (iu2cs + q);
        iv1tcs = (iu2sn + q);
        iv1tsn = (iv1tcs + q);
        iv2tcs = (iv1tsn + q);
        iv2tsn = (iv2tcs + q);
        lworkopt = ((iv2tsn + q) - 1);
        lworkmin = lworkopt;
        work[1_i32] = fr(lworkopt);
        if ((lwork < lworkmin) && !(lquery)) {
            info = -(28);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    } else if lquery {
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    eps = slamch(MachineParam::Eps);
    unfl = slamch(MachineParam::SafeMin);
    tolmul = fmax(lit(10.0), fmin(lit(100.0), (eps).powf(lit(-0.125))));
    tol = (tolmul * eps);
    thresh = fmax(tol, (fr((6 * q) * q) * unfl));
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (theta[i] < thresh) {
                theta[i] = zero;
            } else if (theta[i] > (lit(1.5707963267948966) - thresh)) {
                theta[i] = lit(1.5707963267948966);
            }
            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (q - 1), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (phi[i] < thresh) {
                phi[i] = zero;
            } else if (phi[i] > (lit(1.5707963267948966) - thresh)) {
                phi[i] = lit(1.5707963267948966);
            }
            i += st_;
        }
    }
    imax = q;
    while (imax > 1) {
        if (phi[(imax - 1)] != zero) {
            break;
        }
        imax -= 1;
    }
    imin = (imax - 1);
    if (imin > 1) {
        while (phi[(imin - 1)] != zero) {
            imin -= 1;
            if (imin <= 1) {
                break;
            }
        }
    }
    maxit = ((6 * q) * q);
    iter = 0;
    while (imax > 1) {
        b11d[imin] = (theta[imin]).cos();
        b21d[imin] = -((theta[imin]).sin());
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (imin, (imax - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                b11e[i] = -((theta[i]).sin() * (phi[i]).sin());
                b11d[(i + 1)] = ((theta[(i + 1)]).cos() * (phi[i]).cos());
                b12d[i] = ((theta[i]).sin() * (phi[i]).cos());
                b12e[i] = ((theta[(i + 1)]).cos() * (phi[i]).sin());
                b21e[i] = -((theta[i]).cos() * (phi[i]).sin());
                b21d[(i + 1)] = -((theta[(i + 1)]).sin() * (phi[i]).cos());
                b22d[i] = ((theta[i]).cos() * (phi[i]).cos());
                b22e[i] = -((theta[(i + 1)]).sin() * (phi[i]).sin());
                i += st_;
            }
        }
        b12d[imax] = (theta[imax]).sin();
        b22d[imax] = (theta[imax]).cos();
        if (iter > maxit) {
            info = 0;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    if (phi[i] != zero) {
                        info += 1;
                    }
                    i += st_;
                }
            }
            {
                return Ok(toi(work[1_i32].real_part()));
            }
        }
        iter = ((iter + imax) - imin);
        thetamax = theta[imin];
        thetamin = theta[imin];
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((imin + 1), imax, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (theta[i] > thetamax) {
                    thetamax = theta[i];
                }
                if (theta[i] < thetamin) {
                    thetamin = theta[i];
                }
                i += st_;
            }
        }
        if (thetamax > (lit(1.5707963267948966) - thresh)) {
            mu = zero;
            nu = one;
        } else if (thetamin < thresh) {
            mu = one;
            nu = zero;
        } else {
            {
                slas2(
                    b11d[(imax - 1)],
                    b11e[(imax - 1)],
                    b11d[imax],
                    &mut sigma11,
                    &mut dummy,
                );
            }
            {
                slas2(
                    b21d[(imax - 1)],
                    b21e[(imax - 1)],
                    b21d[imax],
                    &mut sigma21,
                    &mut dummy,
                );
            }
            if (sigma11 <= sigma21) {
                mu = sigma11;
                nu = (one - (mu * mu)).sqrt();
                if (mu < thresh) {
                    mu = zero;
                    nu = one;
                }
            } else {
                nu = sigma21;
                mu = (one - (nu * nu)).sqrt();
                if (nu < thresh) {
                    mu = one;
                    nu = zero;
                }
            }
        }
        if (mu <= nu) {
            {
                let mut t1_ = work[((iv1tcs + imin) - 1)];
                let mut t2_ = work[((iv1tsn + imin) - 1)];
                slartgs(b11d[imin], b11e[imin], mu, &mut t1_, &mut t2_);
                work[((iv1tcs + imin) - 1)] = t1_;
                work[((iv1tsn + imin) - 1)] = t2_;
            }
        } else {
            {
                let mut t1_ = work[((iv1tcs + imin) - 1)];
                let mut t2_ = work[((iv1tsn + imin) - 1)];
                slartgs(b21d[imin], b21e[imin], nu, &mut t1_, &mut t2_);
                work[((iv1tcs + imin) - 1)] = t1_;
                work[((iv1tsn + imin) - 1)] = t2_;
            }
        }
        temp = ((work[((iv1tcs + imin) - 1)] * b11d[imin])
            + (work[((iv1tsn + imin) - 1)] * b11e[imin]));
        b11e[imin] = ((work[((iv1tcs + imin) - 1)] * b11e[imin])
            - (work[((iv1tsn + imin) - 1)] * b11d[imin]));
        b11d[imin] = temp;
        b11bulge = (work[((iv1tsn + imin) - 1)] * b11d[(imin + 1)]);
        b11d[(imin + 1)] *= work[((iv1tcs + imin) - 1)];
        temp = ((work[((iv1tcs + imin) - 1)] * b21d[imin])
            + (work[((iv1tsn + imin) - 1)] * b21e[imin]));
        b21e[imin] = ((work[((iv1tcs + imin) - 1)] * b21e[imin])
            - (work[((iv1tsn + imin) - 1)] * b21d[imin]));
        b21d[imin] = temp;
        b21bulge = (work[((iv1tsn + imin) - 1)] * b21d[(imin + 1)]);
        b21d[(imin + 1)] *= work[((iv1tcs + imin) - 1)];
        theta[imin] = (((b21d[imin] * b21d[imin]) + (b21bulge * b21bulge)).sqrt())
            .atan2(((b11d[imin] * b11d[imin]) + (b11bulge * b11bulge)).sqrt());
        if (((b11d[imin] * b11d[imin]) + (b11bulge * b11bulge))
            > ((thresh * fmax(fmax((b11d[imin]).abs(), (b11d[(imin + 1)]).abs()), unfl))
                * (thresh * fmax(fmax((b11d[imin]).abs(), (b11d[(imin + 1)]).abs()), unfl))))
        {
            {
                let mut t1_ = work[((iu1sn + imin) - 1)];
                let mut t2_ = work[((iu1cs + imin) - 1)];
                slartgp(b11bulge, b11d[imin], &mut t1_, &mut t2_, &mut r_);
                work[((iu1sn + imin) - 1)] = t1_;
                work[((iu1cs + imin) - 1)] = t2_;
            }
        } else if (mu <= nu) {
            {
                let mut t1_ = work[((iu1cs + imin) - 1)];
                let mut t2_ = work[((iu1sn + imin) - 1)];
                slartgs(b11e[imin], b11d[(imin + 1)], mu, &mut t1_, &mut t2_);
                work[((iu1cs + imin) - 1)] = t1_;
                work[((iu1sn + imin) - 1)] = t2_;
            }
        } else {
            {
                let mut t1_ = work[((iu1cs + imin) - 1)];
                let mut t2_ = work[((iu1sn + imin) - 1)];
                slartgs(b12d[imin], b12e[imin], nu, &mut t1_, &mut t2_);
                work[((iu1cs + imin) - 1)] = t1_;
                work[((iu1sn + imin) - 1)] = t2_;
            }
        }
        if (((b21d[imin] * b21d[imin]) + (b21bulge * b21bulge))
            > ((thresh * fmax(fmax((b21d[imin]).abs(), (b21d[(imin + 1)]).abs()), unfl))
                * (thresh * fmax(fmax((b21d[imin]).abs(), (b21d[(imin + 1)]).abs()), unfl))))
        {
            {
                let mut t1_ = work[((iu2sn + imin) - 1)];
                let mut t2_ = work[((iu2cs + imin) - 1)];
                slartgp(b21bulge, b21d[imin], &mut t1_, &mut t2_, &mut r_);
                work[((iu2sn + imin) - 1)] = t1_;
                work[((iu2cs + imin) - 1)] = t2_;
            }
        } else if (nu < mu) {
            {
                let mut t1_ = work[((iu2cs + imin) - 1)];
                let mut t2_ = work[((iu2sn + imin) - 1)];
                slartgs(b21e[imin], b21d[(imin + 1)], nu, &mut t1_, &mut t2_);
                work[((iu2cs + imin) - 1)] = t1_;
                work[((iu2sn + imin) - 1)] = t2_;
            }
        } else {
            {
                let mut t1_ = work[((iu2cs + imin) - 1)];
                let mut t2_ = work[((iu2sn + imin) - 1)];
                slartgs(b22d[imin], b22e[imin], mu, &mut t1_, &mut t2_);
                work[((iu2cs + imin) - 1)] = t1_;
                work[((iu2sn + imin) - 1)] = t2_;
            }
        }
        work[((iu2cs + imin) - 1)] = -(work[((iu2cs + imin) - 1)]);
        work[((iu2sn + imin) - 1)] = -(work[((iu2sn + imin) - 1)]);
        temp = ((work[((iu1cs + imin) - 1)] * b11e[imin])
            + (work[((iu1sn + imin) - 1)] * b11d[(imin + 1)]));
        b11d[(imin + 1)] = ((work[((iu1cs + imin) - 1)] * b11d[(imin + 1)])
            - (work[((iu1sn + imin) - 1)] * b11e[imin]));
        b11e[imin] = temp;
        if (imax > (imin + 1)) {
            b11bulge = (work[((iu1sn + imin) - 1)] * b11e[(imin + 1)]);
            b11e[(imin + 1)] *= work[((iu1cs + imin) - 1)];
        }
        temp =
            ((work[((iu1cs + imin) - 1)] * b12d[imin]) + (work[((iu1sn + imin) - 1)] * b12e[imin]));
        b12e[imin] =
            ((work[((iu1cs + imin) - 1)] * b12e[imin]) - (work[((iu1sn + imin) - 1)] * b12d[imin]));
        b12d[imin] = temp;
        b12bulge = (work[((iu1sn + imin) - 1)] * b12d[(imin + 1)]);
        b12d[(imin + 1)] *= work[((iu1cs + imin) - 1)];
        temp = ((work[((iu2cs + imin) - 1)] * b21e[imin])
            + (work[((iu2sn + imin) - 1)] * b21d[(imin + 1)]));
        b21d[(imin + 1)] = ((work[((iu2cs + imin) - 1)] * b21d[(imin + 1)])
            - (work[((iu2sn + imin) - 1)] * b21e[imin]));
        b21e[imin] = temp;
        if (imax > (imin + 1)) {
            b21bulge = (work[((iu2sn + imin) - 1)] * b21e[(imin + 1)]);
            b21e[(imin + 1)] *= work[((iu2cs + imin) - 1)];
        }
        temp =
            ((work[((iu2cs + imin) - 1)] * b22d[imin]) + (work[((iu2sn + imin) - 1)] * b22e[imin]));
        b22e[imin] =
            ((work[((iu2cs + imin) - 1)] * b22e[imin]) - (work[((iu2sn + imin) - 1)] * b22d[imin]));
        b22d[imin] = temp;
        b22bulge = (work[((iu2sn + imin) - 1)] * b22d[(imin + 1)]);
        b22d[(imin + 1)] *= work[((iu2cs + imin) - 1)];
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((imin + 1), (imax - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                x1 = (((theta[(i - 1)]).sin() * b11e[(i - 1)])
                    + ((theta[(i - 1)]).cos() * b21e[(i - 1)]));
                x2 = (((theta[(i - 1)]).sin() * b11bulge) + ((theta[(i - 1)]).cos() * b21bulge));
                y1 = (((theta[(i - 1)]).sin() * b12d[(i - 1)])
                    + ((theta[(i - 1)]).cos() * b22d[(i - 1)]));
                y2 = (((theta[(i - 1)]).sin() * b12bulge) + ((theta[(i - 1)]).cos() * b22bulge));
                phi[(i - 1)] =
                    (((x1 * x1) + (x2 * x2)).sqrt()).atan2(((y1 * y1) + (y2 * y2)).sqrt());
                restart11 = (((b11e[(i - 1)] * b11e[(i - 1)]) + (b11bulge * b11bulge))
                    <= ((thresh * fmax(fmax((b11d[(i - 1)]).abs(), (b11d[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b11d[(i - 1)]).abs(), (b11d[i]).abs()), unfl))));
                restart21 = (((b21e[(i - 1)] * b21e[(i - 1)]) + (b21bulge * b21bulge))
                    <= ((thresh * fmax(fmax((b21d[(i - 1)]).abs(), (b21d[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b21d[(i - 1)]).abs(), (b21d[i]).abs()), unfl))));
                restart12 = (((b12d[(i - 1)] * b12d[(i - 1)]) + (b12bulge * b12bulge))
                    <= ((thresh * fmax(fmax((b12e[(i - 1)]).abs(), (b12d[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b12e[(i - 1)]).abs(), (b12d[i]).abs()), unfl))));
                restart22 = (((b22d[(i - 1)] * b22d[(i - 1)]) + (b22bulge * b22bulge))
                    <= ((thresh * fmax(fmax((b22e[(i - 1)]).abs(), (b22d[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b22e[(i - 1)]).abs(), (b22d[i]).abs()), unfl))));
                if (!(restart11) && !(restart21)) {
                    {
                        let mut t1_ = work[((iv1tsn + i) - 1)];
                        let mut t2_ = work[((iv1tcs + i) - 1)];
                        slartgp(x2, x1, &mut t1_, &mut t2_, &mut r_);
                        work[((iv1tsn + i) - 1)] = t1_;
                        work[((iv1tcs + i) - 1)] = t2_;
                    }
                } else if (!(restart11) && restart21) {
                    {
                        let mut t1_ = work[((iv1tsn + i) - 1)];
                        let mut t2_ = work[((iv1tcs + i) - 1)];
                        slartgp(b11bulge, b11e[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        work[((iv1tsn + i) - 1)] = t1_;
                        work[((iv1tcs + i) - 1)] = t2_;
                    }
                } else if (restart11 && !(restart21)) {
                    {
                        let mut t1_ = work[((iv1tsn + i) - 1)];
                        let mut t2_ = work[((iv1tcs + i) - 1)];
                        slartgp(b21bulge, b21e[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        work[((iv1tsn + i) - 1)] = t1_;
                        work[((iv1tcs + i) - 1)] = t2_;
                    }
                } else if (mu <= nu) {
                    {
                        let mut t1_ = work[((iv1tcs + i) - 1)];
                        let mut t2_ = work[((iv1tsn + i) - 1)];
                        slartgs(b11d[i], b11e[i], mu, &mut t1_, &mut t2_);
                        work[((iv1tcs + i) - 1)] = t1_;
                        work[((iv1tsn + i) - 1)] = t2_;
                    }
                } else {
                    {
                        let mut t1_ = work[((iv1tcs + i) - 1)];
                        let mut t2_ = work[((iv1tsn + i) - 1)];
                        slartgs(b21d[i], b21e[i], nu, &mut t1_, &mut t2_);
                        work[((iv1tcs + i) - 1)] = t1_;
                        work[((iv1tsn + i) - 1)] = t2_;
                    }
                }
                work[((iv1tcs + i) - 1)] = -(work[((iv1tcs + i) - 1)]);
                work[((iv1tsn + i) - 1)] = -(work[((iv1tsn + i) - 1)]);
                if (!(restart12) && !(restart22)) {
                    {
                        let mut t1_ = work[(((iv2tsn + i) - 1) - 1)];
                        let mut t2_ = work[(((iv2tcs + i) - 1) - 1)];
                        slartgp(y2, y1, &mut t1_, &mut t2_, &mut r_);
                        work[(((iv2tsn + i) - 1) - 1)] = t1_;
                        work[(((iv2tcs + i) - 1) - 1)] = t2_;
                    }
                } else if (!(restart12) && restart22) {
                    {
                        let mut t1_ = work[(((iv2tsn + i) - 1) - 1)];
                        let mut t2_ = work[(((iv2tcs + i) - 1) - 1)];
                        slartgp(b12bulge, b12d[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        work[(((iv2tsn + i) - 1) - 1)] = t1_;
                        work[(((iv2tcs + i) - 1) - 1)] = t2_;
                    }
                } else if (restart12 && !(restart22)) {
                    {
                        let mut t1_ = work[(((iv2tsn + i) - 1) - 1)];
                        let mut t2_ = work[(((iv2tcs + i) - 1) - 1)];
                        slartgp(b22bulge, b22d[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        work[(((iv2tsn + i) - 1) - 1)] = t1_;
                        work[(((iv2tcs + i) - 1) - 1)] = t2_;
                    }
                } else if (nu < mu) {
                    {
                        let mut t1_ = work[(((iv2tcs + i) - 1) - 1)];
                        let mut t2_ = work[(((iv2tsn + i) - 1) - 1)];
                        slartgs(b12e[(i - 1)], b12d[i], nu, &mut t1_, &mut t2_);
                        work[(((iv2tcs + i) - 1) - 1)] = t1_;
                        work[(((iv2tsn + i) - 1) - 1)] = t2_;
                    }
                } else {
                    {
                        let mut t1_ = work[(((iv2tcs + i) - 1) - 1)];
                        let mut t2_ = work[(((iv2tsn + i) - 1) - 1)];
                        slartgs(b22e[(i - 1)], b22d[i], mu, &mut t1_, &mut t2_);
                        work[(((iv2tcs + i) - 1) - 1)] = t1_;
                        work[(((iv2tsn + i) - 1) - 1)] = t2_;
                    }
                }
                temp =
                    ((work[((iv1tcs + i) - 1)] * b11d[i]) + (work[((iv1tsn + i) - 1)] * b11e[i]));
                b11e[i] =
                    ((work[((iv1tcs + i) - 1)] * b11e[i]) - (work[((iv1tsn + i) - 1)] * b11d[i]));
                b11d[i] = temp;
                b11bulge = (work[((iv1tsn + i) - 1)] * b11d[(i + 1)]);
                b11d[(i + 1)] *= work[((iv1tcs + i) - 1)];
                temp =
                    ((work[((iv1tcs + i) - 1)] * b21d[i]) + (work[((iv1tsn + i) - 1)] * b21e[i]));
                b21e[i] =
                    ((work[((iv1tcs + i) - 1)] * b21e[i]) - (work[((iv1tsn + i) - 1)] * b21d[i]));
                b21d[i] = temp;
                b21bulge = (work[((iv1tsn + i) - 1)] * b21d[(i + 1)]);
                b21d[(i + 1)] *= work[((iv1tcs + i) - 1)];
                temp = ((work[(((iv2tcs + i) - 1) - 1)] * b12e[(i - 1)])
                    + (work[(((iv2tsn + i) - 1) - 1)] * b12d[i]));
                b12d[i] = ((work[(((iv2tcs + i) - 1) - 1)] * b12d[i])
                    - (work[(((iv2tsn + i) - 1) - 1)] * b12e[(i - 1)]));
                b12e[(i - 1)] = temp;
                b12bulge = (work[(((iv2tsn + i) - 1) - 1)] * b12e[i]);
                b12e[i] *= work[(((iv2tcs + i) - 1) - 1)];
                temp = ((work[(((iv2tcs + i) - 1) - 1)] * b22e[(i - 1)])
                    + (work[(((iv2tsn + i) - 1) - 1)] * b22d[i]));
                b22d[i] = ((work[(((iv2tcs + i) - 1) - 1)] * b22d[i])
                    - (work[(((iv2tsn + i) - 1) - 1)] * b22e[(i - 1)]));
                b22e[(i - 1)] = temp;
                b22bulge = (work[(((iv2tsn + i) - 1) - 1)] * b22e[i]);
                b22e[i] *= work[(((iv2tcs + i) - 1) - 1)];
                x1 = (((phi[(i - 1)]).cos() * b11d[i]) + ((phi[(i - 1)]).sin() * b12e[(i - 1)]));
                x2 = (((phi[(i - 1)]).cos() * b11bulge) + ((phi[(i - 1)]).sin() * b12bulge));
                y1 = (((phi[(i - 1)]).cos() * b21d[i]) + ((phi[(i - 1)]).sin() * b22e[(i - 1)]));
                y2 = (((phi[(i - 1)]).cos() * b21bulge) + ((phi[(i - 1)]).sin() * b22bulge));
                theta[i] = (((y1 * y1) + (y2 * y2)).sqrt()).atan2(((x1 * x1) + (x2 * x2)).sqrt());
                restart11 = (((b11d[i] * b11d[i]) + (b11bulge * b11bulge))
                    <= ((thresh * fmax(fmax((b11e[i]).abs(), (b11d[(i + 1)]).abs()), unfl))
                        * (thresh * fmax(fmax((b11e[i]).abs(), (b11d[(i + 1)]).abs()), unfl))));
                restart12 = (((b12e[(i - 1)] * b12e[(i - 1)]) + (b12bulge * b12bulge))
                    <= ((thresh * fmax(fmax((b12d[i]).abs(), (b12e[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b12d[i]).abs(), (b12e[i]).abs()), unfl))));
                restart21 = (((b21d[i] * b21d[i]) + (b21bulge * b21bulge))
                    <= ((thresh * fmax(fmax((b21e[i]).abs(), (b21d[(i + 1)]).abs()), unfl))
                        * (thresh * fmax(fmax((b21e[i]).abs(), (b21d[(i + 1)]).abs()), unfl))));
                restart22 = (((b22e[(i - 1)] * b22e[(i - 1)]) + (b22bulge * b22bulge))
                    <= ((thresh * fmax(fmax((b22d[i]).abs(), (b22e[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b22d[i]).abs(), (b22e[i]).abs()), unfl))));
                if (!(restart11) && !(restart12)) {
                    {
                        let mut t1_ = work[((iu1sn + i) - 1)];
                        let mut t2_ = work[((iu1cs + i) - 1)];
                        slartgp(x2, x1, &mut t1_, &mut t2_, &mut r_);
                        work[((iu1sn + i) - 1)] = t1_;
                        work[((iu1cs + i) - 1)] = t2_;
                    }
                } else if (!(restart11) && restart12) {
                    {
                        let mut t1_ = work[((iu1sn + i) - 1)];
                        let mut t2_ = work[((iu1cs + i) - 1)];
                        slartgp(b11bulge, b11d[i], &mut t1_, &mut t2_, &mut r_);
                        work[((iu1sn + i) - 1)] = t1_;
                        work[((iu1cs + i) - 1)] = t2_;
                    }
                } else if (restart11 && !(restart12)) {
                    {
                        let mut t1_ = work[((iu1sn + i) - 1)];
                        let mut t2_ = work[((iu1cs + i) - 1)];
                        slartgp(b12bulge, b12e[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        work[((iu1sn + i) - 1)] = t1_;
                        work[((iu1cs + i) - 1)] = t2_;
                    }
                } else if (mu <= nu) {
                    {
                        let mut t1_ = work[((iu1cs + i) - 1)];
                        let mut t2_ = work[((iu1sn + i) - 1)];
                        slartgs(b11e[i], b11d[(i + 1)], mu, &mut t1_, &mut t2_);
                        work[((iu1cs + i) - 1)] = t1_;
                        work[((iu1sn + i) - 1)] = t2_;
                    }
                } else {
                    {
                        let mut t1_ = work[((iu1cs + i) - 1)];
                        let mut t2_ = work[((iu1sn + i) - 1)];
                        slartgs(b12d[i], b12e[i], nu, &mut t1_, &mut t2_);
                        work[((iu1cs + i) - 1)] = t1_;
                        work[((iu1sn + i) - 1)] = t2_;
                    }
                }
                if (!(restart21) && !(restart22)) {
                    {
                        let mut t1_ = work[((iu2sn + i) - 1)];
                        let mut t2_ = work[((iu2cs + i) - 1)];
                        slartgp(y2, y1, &mut t1_, &mut t2_, &mut r_);
                        work[((iu2sn + i) - 1)] = t1_;
                        work[((iu2cs + i) - 1)] = t2_;
                    }
                } else if (!(restart21) && restart22) {
                    {
                        let mut t1_ = work[((iu2sn + i) - 1)];
                        let mut t2_ = work[((iu2cs + i) - 1)];
                        slartgp(b21bulge, b21d[i], &mut t1_, &mut t2_, &mut r_);
                        work[((iu2sn + i) - 1)] = t1_;
                        work[((iu2cs + i) - 1)] = t2_;
                    }
                } else if (restart21 && !(restart22)) {
                    {
                        let mut t1_ = work[((iu2sn + i) - 1)];
                        let mut t2_ = work[((iu2cs + i) - 1)];
                        slartgp(b22bulge, b22e[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        work[((iu2sn + i) - 1)] = t1_;
                        work[((iu2cs + i) - 1)] = t2_;
                    }
                } else if (nu < mu) {
                    {
                        let mut t1_ = work[((iu2cs + i) - 1)];
                        let mut t2_ = work[((iu2sn + i) - 1)];
                        slartgs(b21e[i], b21d[(i + 1)], nu, &mut t1_, &mut t2_);
                        work[((iu2cs + i) - 1)] = t1_;
                        work[((iu2sn + i) - 1)] = t2_;
                    }
                } else {
                    {
                        let mut t1_ = work[((iu2cs + i) - 1)];
                        let mut t2_ = work[((iu2sn + i) - 1)];
                        slartgs(b22d[i], b22e[i], mu, &mut t1_, &mut t2_);
                        work[((iu2cs + i) - 1)] = t1_;
                        work[((iu2sn + i) - 1)] = t2_;
                    }
                }
                work[((iu2cs + i) - 1)] = -(work[((iu2cs + i) - 1)]);
                work[((iu2sn + i) - 1)] = -(work[((iu2sn + i) - 1)]);
                temp = ((work[((iu1cs + i) - 1)] * b11e[i])
                    + (work[((iu1sn + i) - 1)] * b11d[(i + 1)]));
                b11d[(i + 1)] = ((work[((iu1cs + i) - 1)] * b11d[(i + 1)])
                    - (work[((iu1sn + i) - 1)] * b11e[i]));
                b11e[i] = temp;
                if (i < (imax - 1)) {
                    b11bulge = (work[((iu1sn + i) - 1)] * b11e[(i + 1)]);
                    b11e[(i + 1)] *= work[((iu1cs + i) - 1)];
                }
                temp = ((work[((iu2cs + i) - 1)] * b21e[i])
                    + (work[((iu2sn + i) - 1)] * b21d[(i + 1)]));
                b21d[(i + 1)] = ((work[((iu2cs + i) - 1)] * b21d[(i + 1)])
                    - (work[((iu2sn + i) - 1)] * b21e[i]));
                b21e[i] = temp;
                if (i < (imax - 1)) {
                    b21bulge = (work[((iu2sn + i) - 1)] * b21e[(i + 1)]);
                    b21e[(i + 1)] *= work[((iu2cs + i) - 1)];
                }
                temp = ((work[((iu1cs + i) - 1)] * b12d[i]) + (work[((iu1sn + i) - 1)] * b12e[i]));
                b12e[i] =
                    ((work[((iu1cs + i) - 1)] * b12e[i]) - (work[((iu1sn + i) - 1)] * b12d[i]));
                b12d[i] = temp;
                b12bulge = (work[((iu1sn + i) - 1)] * b12d[(i + 1)]);
                b12d[(i + 1)] *= work[((iu1cs + i) - 1)];
                temp = ((work[((iu2cs + i) - 1)] * b22d[i]) + (work[((iu2sn + i) - 1)] * b22e[i]));
                b22e[i] =
                    ((work[((iu2cs + i) - 1)] * b22e[i]) - (work[((iu2sn + i) - 1)] * b22d[i]));
                b22d[i] = temp;
                b22bulge = (work[((iu2sn + i) - 1)] * b22d[(i + 1)]);
                b22d[(i + 1)] *= work[((iu2cs + i) - 1)];
                i += st_;
            }
        }
        x1 = (((theta[(imax - 1)]).sin() * b11e[(imax - 1)])
            + ((theta[(imax - 1)]).cos() * b21e[(imax - 1)]));
        y1 = (((theta[(imax - 1)]).sin() * b12d[(imax - 1)])
            + ((theta[(imax - 1)]).cos() * b22d[(imax - 1)]));
        y2 = (((theta[(imax - 1)]).sin() * b12bulge) + ((theta[(imax - 1)]).cos() * b22bulge));
        phi[(imax - 1)] = ((x1).abs()).atan2(((y1 * y1) + (y2 * y2)).sqrt());
        restart12 = (((b12d[(imax - 1)] * b12d[(imax - 1)]) + (b12bulge * b12bulge))
            <= ((thresh * fmax((b12e[(imax - 1)]).abs(), unfl))
                * (thresh * fmax((b12e[(imax - 1)]).abs(), unfl))));
        restart22 = (((b22d[(imax - 1)] * b22d[(imax - 1)]) + (b22bulge * b22bulge))
            <= ((thresh * fmax((b22e[(imax - 1)]).abs(), unfl))
                * (thresh * fmax((b22e[(imax - 1)]).abs(), unfl))));
        if (!(restart12) && !(restart22)) {
            {
                let mut t1_ = work[(((iv2tsn + imax) - 1) - 1)];
                let mut t2_ = work[(((iv2tcs + imax) - 1) - 1)];
                slartgp(y2, y1, &mut t1_, &mut t2_, &mut r_);
                work[(((iv2tsn + imax) - 1) - 1)] = t1_;
                work[(((iv2tcs + imax) - 1) - 1)] = t2_;
            }
        } else if (!(restart12) && restart22) {
            {
                let mut t1_ = work[(((iv2tsn + imax) - 1) - 1)];
                let mut t2_ = work[(((iv2tcs + imax) - 1) - 1)];
                slartgp(b12bulge, b12d[(imax - 1)], &mut t1_, &mut t2_, &mut r_);
                work[(((iv2tsn + imax) - 1) - 1)] = t1_;
                work[(((iv2tcs + imax) - 1) - 1)] = t2_;
            }
        } else if (restart12 && !(restart22)) {
            {
                let mut t1_ = work[(((iv2tsn + imax) - 1) - 1)];
                let mut t2_ = work[(((iv2tcs + imax) - 1) - 1)];
                slartgp(b22bulge, b22d[(imax - 1)], &mut t1_, &mut t2_, &mut r_);
                work[(((iv2tsn + imax) - 1) - 1)] = t1_;
                work[(((iv2tcs + imax) - 1) - 1)] = t2_;
            }
        } else if (nu < mu) {
            {
                let mut t1_ = work[(((iv2tcs + imax) - 1) - 1)];
                let mut t2_ = work[(((iv2tsn + imax) - 1) - 1)];
                slartgs(b12e[(imax - 1)], b12d[imax], nu, &mut t1_, &mut t2_);
                work[(((iv2tcs + imax) - 1) - 1)] = t1_;
                work[(((iv2tsn + imax) - 1) - 1)] = t2_;
            }
        } else {
            {
                let mut t1_ = work[(((iv2tcs + imax) - 1) - 1)];
                let mut t2_ = work[(((iv2tsn + imax) - 1) - 1)];
                slartgs(b22e[(imax - 1)], b22d[imax], mu, &mut t1_, &mut t2_);
                work[(((iv2tcs + imax) - 1) - 1)] = t1_;
                work[(((iv2tsn + imax) - 1) - 1)] = t2_;
            }
        }
        temp = ((work[(((iv2tcs + imax) - 1) - 1)] * b12e[(imax - 1)])
            + (work[(((iv2tsn + imax) - 1) - 1)] * b12d[imax]));
        b12d[imax] = ((work[(((iv2tcs + imax) - 1) - 1)] * b12d[imax])
            - (work[(((iv2tsn + imax) - 1) - 1)] * b12e[(imax - 1)]));
        b12e[(imax - 1)] = temp;
        temp = ((work[(((iv2tcs + imax) - 1) - 1)] * b22e[(imax - 1)])
            + (work[(((iv2tsn + imax) - 1) - 1)] * b22d[imax]));
        b22d[imax] = ((work[(((iv2tcs + imax) - 1) - 1)] * b22d[imax])
            - (work[(((iv2tsn + imax) - 1) - 1)] * b22e[(imax - 1)]));
        b22e[(imax - 1)] = temp;
        if wantu1 {
            if colmajor {
                {
                    let w2_ = vwin(
                        work,
                        (((iu1cs + imin) - 1) - 1),
                        work.len() as i32 - (((iu1cs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        work,
                        (((iu1sn + imin) - 1) - 1),
                        work.len() as i32 - (((iu1sn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldu1).max(1),
                        (((u1.len() as i32 - (1 - 1 + (imin - 1) * (u1.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu1).max(1)
                            - 1)
                            / (ldu1).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + (imin - 1) * (u1.get_shape()[0] as i32)).max(0) as usize)
                                .min(u1.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, ((imax - imin) + 1)))) as usize,
                        );
                        slasr(
                            Side::Right,
                            Pivot::Variable,
                            Direct::Forward,
                            p,
                            ((imax - imin) + 1),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut u1.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu1,
                        )?;
                    }
                }
            } else {
                {
                    let w2_ = vwin(
                        work,
                        (((iu1cs + imin) - 1) - 1),
                        work.len() as i32 - (((iu1cs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        work,
                        (((iu1sn + imin) - 1) - 1),
                        work.len() as i32 - (((iu1sn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldu1).max(1),
                        (((u1.len() as i32 - (imin - 1 + (1 - 1) * (u1.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu1).max(1)
                            - 1)
                            / (ldu1).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((imin - 1 + (1 - 1) * (u1.get_shape()[0] as i32)).max(0) as usize)
                                .min(u1.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (p)))) as usize,
                        );
                        slasr(
                            Side::Left,
                            Pivot::Variable,
                            Direct::Forward,
                            ((imax - imin) + 1),
                            p,
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut u1.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu1,
                        )?;
                    }
                }
            }
        }
        if wantu2 {
            if colmajor {
                {
                    let w2_ = vwin(
                        work,
                        (((iu2cs + imin) - 1) - 1),
                        work.len() as i32 - (((iu2cs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        work,
                        (((iu2sn + imin) - 1) - 1),
                        work.len() as i32 - (((iu2sn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldu2).max(1),
                        (((u2.len() as i32 - (1 - 1 + (imin - 1) * (u2.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu2).max(1)
                            - 1)
                            / (ldu2).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + (imin - 1) * (u2.get_shape()[0] as i32)).max(0) as usize)
                                .min(u2.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, ((imax - imin) + 1)))) as usize,
                        );
                        slasr(
                            Side::Right,
                            Pivot::Variable,
                            Direct::Forward,
                            (m - p),
                            ((imax - imin) + 1),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut u2.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu2,
                        )?;
                    }
                }
            } else {
                {
                    let w2_ = vwin(
                        work,
                        (((iu2cs + imin) - 1) - 1),
                        work.len() as i32 - (((iu2cs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        work,
                        (((iu2sn + imin) - 1) - 1),
                        work.len() as i32 - (((iu2sn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldu2).max(1),
                        (((u2.len() as i32 - (imin - 1 + (1 - 1) * (u2.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu2).max(1)
                            - 1)
                            / (ldu2).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((imin - 1 + (1 - 1) * (u2.get_shape()[0] as i32)).max(0) as usize)
                                .min(u2.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (m - p)))) as usize,
                        );
                        slasr(
                            Side::Left,
                            Pivot::Variable,
                            Direct::Forward,
                            ((imax - imin) + 1),
                            (m - p),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut u2.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu2,
                        )?;
                    }
                }
            }
        }
        if wantv1t {
            if colmajor {
                {
                    let w2_ = vwin(
                        work,
                        (((iv1tcs + imin) - 1) - 1),
                        work.len() as i32 - (((iv1tcs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        work,
                        (((iv1tsn + imin) - 1) - 1),
                        work.len() as i32 - (((iv1tsn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldv1t).max(1),
                        (((v1t.len() as i32 - (imin - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv1t).max(1)
                            - 1)
                            / (ldv1t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((imin - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)).max(0) as usize)
                                .min(v1t.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (q)))) as usize,
                        );
                        slasr(
                            Side::Left,
                            Pivot::Variable,
                            Direct::Forward,
                            ((imax - imin) + 1),
                            q,
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut v1t.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv1t,
                        )?;
                    }
                }
            } else {
                {
                    let w2_ = vwin(
                        work,
                        (((iv1tcs + imin) - 1) - 1),
                        work.len() as i32 - (((iv1tcs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        work,
                        (((iv1tsn + imin) - 1) - 1),
                        work.len() as i32 - (((iv1tsn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldv1t).max(1),
                        (((v1t.len() as i32 - (1 - 1 + (imin - 1) * (v1t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv1t).max(1)
                            - 1)
                            / (ldv1t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + (imin - 1) * (v1t.get_shape()[0] as i32)).max(0) as usize)
                                .min(v1t.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, ((imax - imin) + 1)))) as usize,
                        );
                        slasr(
                            Side::Right,
                            Pivot::Variable,
                            Direct::Forward,
                            q,
                            ((imax - imin) + 1),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut v1t.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv1t,
                        )?;
                    }
                }
            }
        }
        if wantv2t {
            if colmajor {
                {
                    let w2_ = vwin(
                        work,
                        (((iv2tcs + imin) - 1) - 1),
                        work.len() as i32 - (((iv2tcs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        work,
                        (((iv2tsn + imin) - 1) - 1),
                        work.len() as i32 - (((iv2tsn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldv2t).max(1),
                        (((v2t.len() as i32 - (imin - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv2t).max(1)
                            - 1)
                            / (ldv2t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((imin - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)).max(0) as usize)
                                .min(v2t.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (m - q)))) as usize,
                        );
                        slasr(
                            Side::Left,
                            Pivot::Variable,
                            Direct::Forward,
                            ((imax - imin) + 1),
                            (m - q),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut v2t.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv2t,
                        )?;
                    }
                }
            } else {
                {
                    let w2_ = vwin(
                        work,
                        (((iv2tcs + imin) - 1) - 1),
                        work.len() as i32 - (((iv2tcs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        work,
                        (((iv2tsn + imin) - 1) - 1),
                        work.len() as i32 - (((iv2tsn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldv2t).max(1),
                        (((v2t.len() as i32 - (1 - 1 + (imin - 1) * (v2t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv2t).max(1)
                            - 1)
                            / (ldv2t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + (imin - 1) * (v2t.get_shape()[0] as i32)).max(0) as usize)
                                .min(v2t.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, ((imax - imin) + 1)))) as usize,
                        );
                        slasr(
                            Side::Right,
                            Pivot::Variable,
                            Direct::Forward,
                            (m - q),
                            ((imax - imin) + 1),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut v2t.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv2t,
                        )?;
                    }
                }
            }
        }
        if ((b11e[(imax - 1)] + b21e[(imax - 1)]) > fr(0)) {
            b11d[imax] = -(b11d[imax]);
            b21d[imax] = -(b21d[imax]);
            if wantv1t {
                if colmajor {
                    {
                        let ow2_ = (imax - 1 + (1 - 1) * (v1t.get_shape()[0] as i32));

                        sscal(q, lit(-1.0), &mut wview(v1t.get_data_mut(), ow2_), ldv1t);
                    }
                } else {
                    {
                        let ow2_ = (1 - 1 + (imax - 1) * (v1t.get_shape()[0] as i32));

                        sscal(q, lit(-1.0), &mut wview(v1t.get_data_mut(), ow2_), 1);
                    }
                }
            }
        }
        x1 =
            (((phi[(imax - 1)]).cos() * b11d[imax]) + ((phi[(imax - 1)]).sin() * b12e[(imax - 1)]));
        y1 =
            (((phi[(imax - 1)]).cos() * b21d[imax]) + ((phi[(imax - 1)]).sin() * b22e[(imax - 1)]));
        theta[imax] = ((y1).abs()).atan2((x1).abs());
        if ((b11d[imax] + b12e[(imax - 1)]) < fr(0)) {
            b12d[imax] = -(b12d[imax]);
            if wantu1 {
                if colmajor {
                    {
                        let ow2_ = (1 - 1 + (imax - 1) * (u1.get_shape()[0] as i32));

                        sscal(p, lit(-1.0), &mut wview(u1.get_data_mut(), ow2_), 1);
                    }
                } else {
                    {
                        let ow2_ = (imax - 1 + (1 - 1) * (u1.get_shape()[0] as i32));

                        sscal(p, lit(-1.0), &mut wview(u1.get_data_mut(), ow2_), ldu1);
                    }
                }
            }
        }
        if ((b21d[imax] + b22e[(imax - 1)]) > fr(0)) {
            b22d[imax] = -(b22d[imax]);
            if wantu2 {
                if colmajor {
                    {
                        let ow2_ = (1 - 1 + (imax - 1) * (u2.get_shape()[0] as i32));

                        sscal((m - p), lit(-1.0), &mut wview(u2.get_data_mut(), ow2_), 1);
                    }
                } else {
                    {
                        let ow2_ = (imax - 1 + (1 - 1) * (u2.get_shape()[0] as i32));

                        sscal(
                            (m - p),
                            lit(-1.0),
                            &mut wview(u2.get_data_mut(), ow2_),
                            ldu2,
                        );
                    }
                }
            }
        }
        if ((b12d[imax] + b22d[imax]) < fr(0)) && wantv2t {
            if colmajor {
                {
                    let ow2_ = (imax - 1 + (1 - 1) * (v2t.get_shape()[0] as i32));

                    sscal(
                        (m - q),
                        lit(-1.0),
                        &mut wview(v2t.get_data_mut(), ow2_),
                        ldv2t,
                    );
                }
            } else {
                {
                    let ow2_ = (1 - 1 + (imax - 1) * (v2t.get_shape()[0] as i32));

                    sscal((m - q), lit(-1.0), &mut wview(v2t.get_data_mut(), ow2_), 1);
                }
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (imin, imax, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (theta[i] < thresh) {
                    theta[i] = zero;
                } else if (theta[i] > (lit(1.5707963267948966) - thresh)) {
                    theta[i] = lit(1.5707963267948966);
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (imin, (imax - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (phi[i] < thresh) {
                    phi[i] = zero;
                } else if (phi[i] > (lit(1.5707963267948966) - thresh)) {
                    phi[i] = lit(1.5707963267948966);
                }
                i += st_;
            }
        }
        if (imax > 1) {
            while (phi[(imax - 1)] == zero) {
                imax -= 1;
                if (imax <= 1) {
                    break;
                }
            }
        }
        if (imin > (imax - 1)) {
            imin = (imax - 1);
        }
        if (imin > 1) {
            while (phi[(imin - 1)] != zero) {
                imin -= 1;
                if (imin <= 1) {
                    break;
                }
            }
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            mini = i;
            thetamin = theta[i];
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), q, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    if (theta[j] < thetamin) {
                        mini = j;
                        thetamin = theta[j];
                    }
                    j += st_;
                }
            }
            if (mini != i) {
                theta[mini] = theta[i];
                theta[i] = thetamin;
                if colmajor {
                    if wantu1 {
                        {
                            let ow2_ = (1 - 1 + (i - 1) * (u1.get_shape()[0] as i32));
                            let ow4_ = (1 - 1 + (mini - 1) * (u1.get_shape()[0] as i32));
                            let [pw2_, pw4_] = split_windows(u1.get_data_mut(), [ow2_, ow4_]);

                            sswap(p, &mut wview(pw2_, 0), 1, &mut wview(pw4_, 0), 1);
                        }
                    }
                    if wantu2 {
                        {
                            let ow2_ = (1 - 1 + (i - 1) * (u2.get_shape()[0] as i32));
                            let ow4_ = (1 - 1 + (mini - 1) * (u2.get_shape()[0] as i32));
                            let [pw2_, pw4_] = split_windows(u2.get_data_mut(), [ow2_, ow4_]);

                            sswap((m - p), &mut wview(pw2_, 0), 1, &mut wview(pw4_, 0), 1);
                        }
                    }
                    if wantv1t {
                        {
                            let w2_n = (1 + (((q) - 1) * i32::abs(ldv1t))).max(1);
                            let mut w2_ = swin(
                                v1t,
                                (i - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)),
                                q,
                                ldv1t,
                            );
                            let w2_o = w2_.clone();
                            let w4_n = (1 + (((q) - 1) * i32::abs(ldv1t))).max(1);
                            let mut w4_ = swin(
                                v1t,
                                (mini - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)),
                                q,
                                ldv1t,
                            );
                            let w4_o = w4_.clone();
                            sswap(
                                q,
                                &mut w2_,
                                i32::signum(ldv1t),
                                &mut w4_,
                                i32::signum(ldv1t),
                            );
                            sput_(
                                v1t,
                                (i - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)),
                                q,
                                ldv1t,
                                &w2_,
                                &w2_o,
                            );
                            sput_(
                                v1t,
                                (mini - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)),
                                q,
                                ldv1t,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                    if wantv2t {
                        {
                            let w2_n = (1 + (((m - q) - 1) * i32::abs(ldv2t))).max(1);
                            let mut w2_ = swin(
                                v2t,
                                (i - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)),
                                (m - q),
                                ldv2t,
                            );
                            let w2_o = w2_.clone();
                            let w4_n = (1 + (((m - q) - 1) * i32::abs(ldv2t))).max(1);
                            let mut w4_ = swin(
                                v2t,
                                (mini - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)),
                                (m - q),
                                ldv2t,
                            );
                            let w4_o = w4_.clone();
                            sswap(
                                (m - q),
                                &mut w2_,
                                i32::signum(ldv2t),
                                &mut w4_,
                                i32::signum(ldv2t),
                            );
                            sput_(
                                v2t,
                                (i - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)),
                                (m - q),
                                ldv2t,
                                &w2_,
                                &w2_o,
                            );
                            sput_(
                                v2t,
                                (mini - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)),
                                (m - q),
                                ldv2t,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                } else {
                    if wantu1 {
                        {
                            let w2_n = (1 + (((p) - 1) * i32::abs(ldu1))).max(1);
                            let mut w2_ =
                                swin(u1, (i - 1 + (1 - 1) * (u1.get_shape()[0] as i32)), p, ldu1);
                            let w2_o = w2_.clone();
                            let w4_n = (1 + (((p) - 1) * i32::abs(ldu1))).max(1);
                            let mut w4_ = swin(
                                u1,
                                (mini - 1 + (1 - 1) * (u1.get_shape()[0] as i32)),
                                p,
                                ldu1,
                            );
                            let w4_o = w4_.clone();
                            sswap(p, &mut w2_, i32::signum(ldu1), &mut w4_, i32::signum(ldu1));
                            sput_(
                                u1,
                                (i - 1 + (1 - 1) * (u1.get_shape()[0] as i32)),
                                p,
                                ldu1,
                                &w2_,
                                &w2_o,
                            );
                            sput_(
                                u1,
                                (mini - 1 + (1 - 1) * (u1.get_shape()[0] as i32)),
                                p,
                                ldu1,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                    if wantu2 {
                        {
                            let w2_n = (1 + (((m - p) - 1) * i32::abs(ldu2))).max(1);
                            let mut w2_ = swin(
                                u2,
                                (i - 1 + (1 - 1) * (u2.get_shape()[0] as i32)),
                                (m - p),
                                ldu2,
                            );
                            let w2_o = w2_.clone();
                            let w4_n = (1 + (((m - p) - 1) * i32::abs(ldu2))).max(1);
                            let mut w4_ = swin(
                                u2,
                                (mini - 1 + (1 - 1) * (u2.get_shape()[0] as i32)),
                                (m - p),
                                ldu2,
                            );
                            let w4_o = w4_.clone();
                            sswap(
                                (m - p),
                                &mut w2_,
                                i32::signum(ldu2),
                                &mut w4_,
                                i32::signum(ldu2),
                            );
                            sput_(
                                u2,
                                (i - 1 + (1 - 1) * (u2.get_shape()[0] as i32)),
                                (m - p),
                                ldu2,
                                &w2_,
                                &w2_o,
                            );
                            sput_(
                                u2,
                                (mini - 1 + (1 - 1) * (u2.get_shape()[0] as i32)),
                                (m - p),
                                ldu2,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                    if wantv1t {
                        {
                            let ow2_ = (1 - 1 + (i - 1) * (v1t.get_shape()[0] as i32));
                            let ow4_ = (1 - 1 + (mini - 1) * (v1t.get_shape()[0] as i32));
                            let [pw2_, pw4_] = split_windows(v1t.get_data_mut(), [ow2_, ow4_]);

                            sswap(q, &mut wview(pw2_, 0), 1, &mut wview(pw4_, 0), 1);
                        }
                    }
                    if wantv2t {
                        {
                            let ow2_ = (1 - 1 + (i - 1) * (v2t.get_shape()[0] as i32));
                            let ow4_ = (1 - 1 + (mini - 1) * (v2t.get_shape()[0] as i32));
                            let [pw2_, pw4_] = split_windows(v2t.get_data_mut(), [ow2_, ow4_]);

                            sswap((m - q), &mut wview(pw2_, 0), 1, &mut wview(pw4_, 0), 1);
                        }
                    }
                }
            }
            i += st_;
        }
    }
    {
        return Ok(toi(work[1_i32].real_part()));
    }

    Ok(toi(work[1_i32].real_part()))
}

/// Real Single Precision implementation of `sbbcsd`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn sbbcsd(
    jobu1: bool,
    jobu2: bool,
    jobv1t: bool,
    jobv2t: bool,
    trans: Trans,
    m: i32,
    p: i32,
    q: i32,
    mut theta: &mut Fa<f32>,
    mut phi: &mut Fa<f32>,
    mut u1: &mut Fa<f32>,
    ldu1: i32,
    mut u2: &mut Fa<f32>,
    ldu2: i32,
    mut v1t: &mut Fa<f32>,
    ldv1t: i32,
    mut v2t: &mut Fa<f32>,
    ldv2t: i32,
    mut b11d: &mut Fa<f32>,
    mut b11e: &mut Fa<f32>,
    mut b12d: &mut Fa<f32>,
    mut b12e: &mut Fa<f32>,
    mut b21d: &mut Fa<f32>,
    mut b21e: &mut Fa<f32>,
    mut b22d: &mut Fa<f32>,
    mut b22e: &mut Fa<f32>,
    mut work: &mut Fa<f32>,
) -> Result<i32> {
    let cap_: i32 = 4 * (m).max(0) + 64;
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut colmajor: bool = false;
    let mut lquery: bool = false;
    let mut restart11: bool = false;
    let mut restart12: bool = false;
    let mut restart21: bool = false;
    let mut restart22: bool = false;
    let mut wantu1: bool = false;
    let mut wantu2: bool = false;
    let mut wantv1t: bool = false;
    let mut wantv2t: bool = false;
    let mut i: i32 = 0;
    let mut imin: i32 = 0;
    let mut imax: i32 = 0;
    let mut iter: i32 = 0;
    let mut iu1cs: i32 = 0;
    let mut iu1sn: i32 = 0;
    let mut iu2cs: i32 = 0;
    let mut iu2sn: i32 = 0;
    let mut iv1tcs: i32 = 0;
    let mut iv1tsn: i32 = 0;
    let mut iv2tcs: i32 = 0;
    let mut iv2tsn: i32 = 0;
    let mut j: i32 = 0;
    let mut lworkmin: i32 = 0;
    let mut lworkopt: i32 = 0;
    let mut maxit: i32 = 0;
    let mut mini: i32 = 0;
    let mut b11bulge: f32 = zero;
    let mut b12bulge: f32 = zero;
    let mut b21bulge: f32 = zero;
    let mut b22bulge: f32 = zero;
    let mut dummy: f32 = zero;
    let mut eps: f32 = zero;
    let mut mu: f32 = zero;
    let mut nu: f32 = zero;
    let mut r_: f32 = zero;
    let mut sigma11: f32 = zero;
    let mut sigma21: f32 = zero;
    let mut temp: f32 = zero;
    let mut thetamax: f32 = zero;
    let mut thetamin: f32 = zero;
    let mut thresh: f32 = zero;
    let mut tol: f32 = zero;
    let mut tolmul: f32 = zero;
    let mut unfl: f32 = zero;
    let mut x1: f32 = zero;
    let mut x2: f32 = zero;
    let mut y1: f32 = zero;
    let mut y2: f32 = zero;
    lwork = work.len() as i32;
    info = 0;
    lquery = (lwork == -(1));
    wantu1 = jobu1;
    wantu2 = jobu2;
    wantv1t = jobv1t;
    wantv2t = jobv2t;
    colmajor = !(trans == Trans::Transpose);
    if (m < 0) {
        info = -(6);
    } else if ((p < 0) || (p > m)) {
        info = -(7);
    } else if ((q < 0) || (q > m)) {
        info = -(8);
    } else if (((q > p) || (q > (m - p))) || (q > (m - q))) {
        info = -(8);
    } else if (wantu1 && (ldu1 < p)) {
        info = -(12);
    } else if (wantu2 && (ldu2 < (m - p))) {
        info = -(14);
    } else if (wantv1t && (ldv1t < q)) {
        info = -(16);
    } else if (wantv2t && (ldv2t < (m - q))) {
        info = -(18);
    }
    if ((info == 0) && (q == 0)) {
        lworkmin = 1;
        work[1_i32] = fr(lworkmin);
        {
            return Ok(info);
        }
    }
    if (info == 0) {
        iu1cs = 1;
        iu1sn = (iu1cs + q);
        iu2cs = (iu1sn + q);
        iu2sn = (iu2cs + q);
        iv1tcs = (iu2sn + q);
        iv1tsn = (iv1tcs + q);
        iv2tcs = (iv1tsn + q);
        iv2tsn = (iv2tcs + q);
        lworkopt = ((iv2tsn + q) - 1);
        lworkmin = lworkopt;
        work[1_i32] = fr(lworkopt);
        if ((lwork < lworkmin) && !(lquery)) {
            info = -(28);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(info);
        }
    } else if lquery {
        {
            return Ok(info);
        }
    }
    eps = slamch(MachineParam::Eps);
    unfl = slamch(MachineParam::SafeMin);
    tolmul = fmax(lit(10.0), fmin(lit(100.0), (eps).powf(lit(-0.125))));
    tol = (tolmul * eps);
    thresh = fmax(tol, (fr((6 * q) * q) * unfl));
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (theta[i] < thresh) {
                theta[i] = zero;
            } else if (theta[i] > (lit(1.5707963267948966) - thresh)) {
                theta[i] = lit(1.5707963267948966);
            }
            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (q - 1), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (phi[i] < thresh) {
                phi[i] = zero;
            } else if (phi[i] > (lit(1.5707963267948966) - thresh)) {
                phi[i] = lit(1.5707963267948966);
            }
            i += st_;
        }
    }
    imax = q;
    while (imax > 1) {
        if (phi[(imax - 1)] != zero) {
            break;
        }
        imax -= 1;
    }
    imin = (imax - 1);
    if (imin > 1) {
        while (phi[(imin - 1)] != zero) {
            imin -= 1;
            if (imin <= 1) {
                break;
            }
        }
    }
    maxit = ((6 * q) * q);
    iter = 0;
    while (imax > 1) {
        b11d[imin] = (theta[imin]).cos();
        b21d[imin] = -((theta[imin]).sin());
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (imin, (imax - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                b11e[i] = -((theta[i]).sin() * (phi[i]).sin());
                b11d[(i + 1)] = ((theta[(i + 1)]).cos() * (phi[i]).cos());
                b12d[i] = ((theta[i]).sin() * (phi[i]).cos());
                b12e[i] = ((theta[(i + 1)]).cos() * (phi[i]).sin());
                b21e[i] = -((theta[i]).cos() * (phi[i]).sin());
                b21d[(i + 1)] = -((theta[(i + 1)]).sin() * (phi[i]).cos());
                b22d[i] = ((theta[i]).cos() * (phi[i]).cos());
                b22e[i] = -((theta[(i + 1)]).sin() * (phi[i]).sin());
                i += st_;
            }
        }
        b12d[imax] = (theta[imax]).sin();
        b22d[imax] = (theta[imax]).cos();
        if (iter > maxit) {
            info = 0;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    if (phi[i] != zero) {
                        info += 1;
                    }
                    i += st_;
                }
            }
            {
                return Ok(info);
            }
        }
        iter = ((iter + imax) - imin);
        thetamax = theta[imin];
        thetamin = theta[imin];
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((imin + 1), imax, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (theta[i] > thetamax) {
                    thetamax = theta[i];
                }
                if (theta[i] < thetamin) {
                    thetamin = theta[i];
                }
                i += st_;
            }
        }
        if (thetamax > (lit(1.5707963267948966) - thresh)) {
            mu = zero;
            nu = one;
        } else if (thetamin < thresh) {
            mu = one;
            nu = zero;
        } else {
            {
                slas2(
                    b11d[(imax - 1)],
                    b11e[(imax - 1)],
                    b11d[imax],
                    &mut sigma11,
                    &mut dummy,
                );
            }
            {
                slas2(
                    b21d[(imax - 1)],
                    b21e[(imax - 1)],
                    b21d[imax],
                    &mut sigma21,
                    &mut dummy,
                );
            }
            if (sigma11 <= sigma21) {
                mu = sigma11;
                nu = (one - (mu * mu)).sqrt();
                if (mu < thresh) {
                    mu = zero;
                    nu = one;
                }
            } else {
                nu = sigma21;
                mu = (one - (nu * nu)).sqrt();
                if (nu < thresh) {
                    mu = one;
                    nu = zero;
                }
            }
        }
        if (mu <= nu) {
            {
                let mut t1_ = work[((iv1tcs + imin) - 1)];
                let mut t2_ = work[((iv1tsn + imin) - 1)];
                slartgs(b11d[imin], b11e[imin], mu, &mut t1_, &mut t2_);
                work[((iv1tcs + imin) - 1)] = t1_;
                work[((iv1tsn + imin) - 1)] = t2_;
            }
        } else {
            {
                let mut t1_ = work[((iv1tcs + imin) - 1)];
                let mut t2_ = work[((iv1tsn + imin) - 1)];
                slartgs(b21d[imin], b21e[imin], nu, &mut t1_, &mut t2_);
                work[((iv1tcs + imin) - 1)] = t1_;
                work[((iv1tsn + imin) - 1)] = t2_;
            }
        }
        temp = ((work[((iv1tcs + imin) - 1)] * b11d[imin])
            + (work[((iv1tsn + imin) - 1)] * b11e[imin]));
        b11e[imin] = ((work[((iv1tcs + imin) - 1)] * b11e[imin])
            - (work[((iv1tsn + imin) - 1)] * b11d[imin]));
        b11d[imin] = temp;
        b11bulge = (work[((iv1tsn + imin) - 1)] * b11d[(imin + 1)]);
        b11d[(imin + 1)] *= work[((iv1tcs + imin) - 1)];
        temp = ((work[((iv1tcs + imin) - 1)] * b21d[imin])
            + (work[((iv1tsn + imin) - 1)] * b21e[imin]));
        b21e[imin] = ((work[((iv1tcs + imin) - 1)] * b21e[imin])
            - (work[((iv1tsn + imin) - 1)] * b21d[imin]));
        b21d[imin] = temp;
        b21bulge = (work[((iv1tsn + imin) - 1)] * b21d[(imin + 1)]);
        b21d[(imin + 1)] *= work[((iv1tcs + imin) - 1)];
        theta[imin] = (((b21d[imin] * b21d[imin]) + (b21bulge * b21bulge)).sqrt())
            .atan2(((b11d[imin] * b11d[imin]) + (b11bulge * b11bulge)).sqrt());
        if (((b11d[imin] * b11d[imin]) + (b11bulge * b11bulge))
            > ((thresh * fmax(fmax((b11d[imin]).abs(), (b11d[(imin + 1)]).abs()), unfl))
                * (thresh * fmax(fmax((b11d[imin]).abs(), (b11d[(imin + 1)]).abs()), unfl))))
        {
            {
                let mut t1_ = work[((iu1sn + imin) - 1)];
                let mut t2_ = work[((iu1cs + imin) - 1)];
                slartgp(b11bulge, b11d[imin], &mut t1_, &mut t2_, &mut r_);
                work[((iu1sn + imin) - 1)] = t1_;
                work[((iu1cs + imin) - 1)] = t2_;
            }
        } else if (mu <= nu) {
            {
                let mut t1_ = work[((iu1cs + imin) - 1)];
                let mut t2_ = work[((iu1sn + imin) - 1)];
                slartgs(b11e[imin], b11d[(imin + 1)], mu, &mut t1_, &mut t2_);
                work[((iu1cs + imin) - 1)] = t1_;
                work[((iu1sn + imin) - 1)] = t2_;
            }
        } else {
            {
                let mut t1_ = work[((iu1cs + imin) - 1)];
                let mut t2_ = work[((iu1sn + imin) - 1)];
                slartgs(b12d[imin], b12e[imin], nu, &mut t1_, &mut t2_);
                work[((iu1cs + imin) - 1)] = t1_;
                work[((iu1sn + imin) - 1)] = t2_;
            }
        }
        if (((b21d[imin] * b21d[imin]) + (b21bulge * b21bulge))
            > ((thresh * fmax(fmax((b21d[imin]).abs(), (b21d[(imin + 1)]).abs()), unfl))
                * (thresh * fmax(fmax((b21d[imin]).abs(), (b21d[(imin + 1)]).abs()), unfl))))
        {
            {
                let mut t1_ = work[((iu2sn + imin) - 1)];
                let mut t2_ = work[((iu2cs + imin) - 1)];
                slartgp(b21bulge, b21d[imin], &mut t1_, &mut t2_, &mut r_);
                work[((iu2sn + imin) - 1)] = t1_;
                work[((iu2cs + imin) - 1)] = t2_;
            }
        } else if (nu < mu) {
            {
                let mut t1_ = work[((iu2cs + imin) - 1)];
                let mut t2_ = work[((iu2sn + imin) - 1)];
                slartgs(b21e[imin], b21d[(imin + 1)], nu, &mut t1_, &mut t2_);
                work[((iu2cs + imin) - 1)] = t1_;
                work[((iu2sn + imin) - 1)] = t2_;
            }
        } else {
            {
                let mut t1_ = work[((iu2cs + imin) - 1)];
                let mut t2_ = work[((iu2sn + imin) - 1)];
                slartgs(b22d[imin], b22e[imin], mu, &mut t1_, &mut t2_);
                work[((iu2cs + imin) - 1)] = t1_;
                work[((iu2sn + imin) - 1)] = t2_;
            }
        }
        work[((iu2cs + imin) - 1)] = -(work[((iu2cs + imin) - 1)]);
        work[((iu2sn + imin) - 1)] = -(work[((iu2sn + imin) - 1)]);
        temp = ((work[((iu1cs + imin) - 1)] * b11e[imin])
            + (work[((iu1sn + imin) - 1)] * b11d[(imin + 1)]));
        b11d[(imin + 1)] = ((work[((iu1cs + imin) - 1)] * b11d[(imin + 1)])
            - (work[((iu1sn + imin) - 1)] * b11e[imin]));
        b11e[imin] = temp;
        if (imax > (imin + 1)) {
            b11bulge = (work[((iu1sn + imin) - 1)] * b11e[(imin + 1)]);
            b11e[(imin + 1)] *= work[((iu1cs + imin) - 1)];
        }
        temp =
            ((work[((iu1cs + imin) - 1)] * b12d[imin]) + (work[((iu1sn + imin) - 1)] * b12e[imin]));
        b12e[imin] =
            ((work[((iu1cs + imin) - 1)] * b12e[imin]) - (work[((iu1sn + imin) - 1)] * b12d[imin]));
        b12d[imin] = temp;
        b12bulge = (work[((iu1sn + imin) - 1)] * b12d[(imin + 1)]);
        b12d[(imin + 1)] *= work[((iu1cs + imin) - 1)];
        temp = ((work[((iu2cs + imin) - 1)] * b21e[imin])
            + (work[((iu2sn + imin) - 1)] * b21d[(imin + 1)]));
        b21d[(imin + 1)] = ((work[((iu2cs + imin) - 1)] * b21d[(imin + 1)])
            - (work[((iu2sn + imin) - 1)] * b21e[imin]));
        b21e[imin] = temp;
        if (imax > (imin + 1)) {
            b21bulge = (work[((iu2sn + imin) - 1)] * b21e[(imin + 1)]);
            b21e[(imin + 1)] *= work[((iu2cs + imin) - 1)];
        }
        temp =
            ((work[((iu2cs + imin) - 1)] * b22d[imin]) + (work[((iu2sn + imin) - 1)] * b22e[imin]));
        b22e[imin] =
            ((work[((iu2cs + imin) - 1)] * b22e[imin]) - (work[((iu2sn + imin) - 1)] * b22d[imin]));
        b22d[imin] = temp;
        b22bulge = (work[((iu2sn + imin) - 1)] * b22d[(imin + 1)]);
        b22d[(imin + 1)] *= work[((iu2cs + imin) - 1)];
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((imin + 1), (imax - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                x1 = (((theta[(i - 1)]).sin() * b11e[(i - 1)])
                    + ((theta[(i - 1)]).cos() * b21e[(i - 1)]));
                x2 = (((theta[(i - 1)]).sin() * b11bulge) + ((theta[(i - 1)]).cos() * b21bulge));
                y1 = (((theta[(i - 1)]).sin() * b12d[(i - 1)])
                    + ((theta[(i - 1)]).cos() * b22d[(i - 1)]));
                y2 = (((theta[(i - 1)]).sin() * b12bulge) + ((theta[(i - 1)]).cos() * b22bulge));
                phi[(i - 1)] =
                    (((x1 * x1) + (x2 * x2)).sqrt()).atan2(((y1 * y1) + (y2 * y2)).sqrt());
                restart11 = (((b11e[(i - 1)] * b11e[(i - 1)]) + (b11bulge * b11bulge))
                    <= ((thresh * fmax(fmax((b11d[(i - 1)]).abs(), (b11d[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b11d[(i - 1)]).abs(), (b11d[i]).abs()), unfl))));
                restart21 = (((b21e[(i - 1)] * b21e[(i - 1)]) + (b21bulge * b21bulge))
                    <= ((thresh * fmax(fmax((b21d[(i - 1)]).abs(), (b21d[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b21d[(i - 1)]).abs(), (b21d[i]).abs()), unfl))));
                restart12 = (((b12d[(i - 1)] * b12d[(i - 1)]) + (b12bulge * b12bulge))
                    <= ((thresh * fmax(fmax((b12e[(i - 1)]).abs(), (b12d[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b12e[(i - 1)]).abs(), (b12d[i]).abs()), unfl))));
                restart22 = (((b22d[(i - 1)] * b22d[(i - 1)]) + (b22bulge * b22bulge))
                    <= ((thresh * fmax(fmax((b22e[(i - 1)]).abs(), (b22d[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b22e[(i - 1)]).abs(), (b22d[i]).abs()), unfl))));
                if (!(restart11) && !(restart21)) {
                    {
                        let mut t1_ = work[((iv1tsn + i) - 1)];
                        let mut t2_ = work[((iv1tcs + i) - 1)];
                        slartgp(x2, x1, &mut t1_, &mut t2_, &mut r_);
                        work[((iv1tsn + i) - 1)] = t1_;
                        work[((iv1tcs + i) - 1)] = t2_;
                    }
                } else if (!(restart11) && restart21) {
                    {
                        let mut t1_ = work[((iv1tsn + i) - 1)];
                        let mut t2_ = work[((iv1tcs + i) - 1)];
                        slartgp(b11bulge, b11e[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        work[((iv1tsn + i) - 1)] = t1_;
                        work[((iv1tcs + i) - 1)] = t2_;
                    }
                } else if (restart11 && !(restart21)) {
                    {
                        let mut t1_ = work[((iv1tsn + i) - 1)];
                        let mut t2_ = work[((iv1tcs + i) - 1)];
                        slartgp(b21bulge, b21e[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        work[((iv1tsn + i) - 1)] = t1_;
                        work[((iv1tcs + i) - 1)] = t2_;
                    }
                } else if (mu <= nu) {
                    {
                        let mut t1_ = work[((iv1tcs + i) - 1)];
                        let mut t2_ = work[((iv1tsn + i) - 1)];
                        slartgs(b11d[i], b11e[i], mu, &mut t1_, &mut t2_);
                        work[((iv1tcs + i) - 1)] = t1_;
                        work[((iv1tsn + i) - 1)] = t2_;
                    }
                } else {
                    {
                        let mut t1_ = work[((iv1tcs + i) - 1)];
                        let mut t2_ = work[((iv1tsn + i) - 1)];
                        slartgs(b21d[i], b21e[i], nu, &mut t1_, &mut t2_);
                        work[((iv1tcs + i) - 1)] = t1_;
                        work[((iv1tsn + i) - 1)] = t2_;
                    }
                }
                work[((iv1tcs + i) - 1)] = -(work[((iv1tcs + i) - 1)]);
                work[((iv1tsn + i) - 1)] = -(work[((iv1tsn + i) - 1)]);
                if (!(restart12) && !(restart22)) {
                    {
                        let mut t1_ = work[(((iv2tsn + i) - 1) - 1)];
                        let mut t2_ = work[(((iv2tcs + i) - 1) - 1)];
                        slartgp(y2, y1, &mut t1_, &mut t2_, &mut r_);
                        work[(((iv2tsn + i) - 1) - 1)] = t1_;
                        work[(((iv2tcs + i) - 1) - 1)] = t2_;
                    }
                } else if (!(restart12) && restart22) {
                    {
                        let mut t1_ = work[(((iv2tsn + i) - 1) - 1)];
                        let mut t2_ = work[(((iv2tcs + i) - 1) - 1)];
                        slartgp(b12bulge, b12d[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        work[(((iv2tsn + i) - 1) - 1)] = t1_;
                        work[(((iv2tcs + i) - 1) - 1)] = t2_;
                    }
                } else if (restart12 && !(restart22)) {
                    {
                        let mut t1_ = work[(((iv2tsn + i) - 1) - 1)];
                        let mut t2_ = work[(((iv2tcs + i) - 1) - 1)];
                        slartgp(b22bulge, b22d[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        work[(((iv2tsn + i) - 1) - 1)] = t1_;
                        work[(((iv2tcs + i) - 1) - 1)] = t2_;
                    }
                } else if (nu < mu) {
                    {
                        let mut t1_ = work[(((iv2tcs + i) - 1) - 1)];
                        let mut t2_ = work[(((iv2tsn + i) - 1) - 1)];
                        slartgs(b12e[(i - 1)], b12d[i], nu, &mut t1_, &mut t2_);
                        work[(((iv2tcs + i) - 1) - 1)] = t1_;
                        work[(((iv2tsn + i) - 1) - 1)] = t2_;
                    }
                } else {
                    {
                        let mut t1_ = work[(((iv2tcs + i) - 1) - 1)];
                        let mut t2_ = work[(((iv2tsn + i) - 1) - 1)];
                        slartgs(b22e[(i - 1)], b22d[i], mu, &mut t1_, &mut t2_);
                        work[(((iv2tcs + i) - 1) - 1)] = t1_;
                        work[(((iv2tsn + i) - 1) - 1)] = t2_;
                    }
                }
                temp =
                    ((work[((iv1tcs + i) - 1)] * b11d[i]) + (work[((iv1tsn + i) - 1)] * b11e[i]));
                b11e[i] =
                    ((work[((iv1tcs + i) - 1)] * b11e[i]) - (work[((iv1tsn + i) - 1)] * b11d[i]));
                b11d[i] = temp;
                b11bulge = (work[((iv1tsn + i) - 1)] * b11d[(i + 1)]);
                b11d[(i + 1)] *= work[((iv1tcs + i) - 1)];
                temp =
                    ((work[((iv1tcs + i) - 1)] * b21d[i]) + (work[((iv1tsn + i) - 1)] * b21e[i]));
                b21e[i] =
                    ((work[((iv1tcs + i) - 1)] * b21e[i]) - (work[((iv1tsn + i) - 1)] * b21d[i]));
                b21d[i] = temp;
                b21bulge = (work[((iv1tsn + i) - 1)] * b21d[(i + 1)]);
                b21d[(i + 1)] *= work[((iv1tcs + i) - 1)];
                temp = ((work[(((iv2tcs + i) - 1) - 1)] * b12e[(i - 1)])
                    + (work[(((iv2tsn + i) - 1) - 1)] * b12d[i]));
                b12d[i] = ((work[(((iv2tcs + i) - 1) - 1)] * b12d[i])
                    - (work[(((iv2tsn + i) - 1) - 1)] * b12e[(i - 1)]));
                b12e[(i - 1)] = temp;
                b12bulge = (work[(((iv2tsn + i) - 1) - 1)] * b12e[i]);
                b12e[i] *= work[(((iv2tcs + i) - 1) - 1)];
                temp = ((work[(((iv2tcs + i) - 1) - 1)] * b22e[(i - 1)])
                    + (work[(((iv2tsn + i) - 1) - 1)] * b22d[i]));
                b22d[i] = ((work[(((iv2tcs + i) - 1) - 1)] * b22d[i])
                    - (work[(((iv2tsn + i) - 1) - 1)] * b22e[(i - 1)]));
                b22e[(i - 1)] = temp;
                b22bulge = (work[(((iv2tsn + i) - 1) - 1)] * b22e[i]);
                b22e[i] *= work[(((iv2tcs + i) - 1) - 1)];
                x1 = (((phi[(i - 1)]).cos() * b11d[i]) + ((phi[(i - 1)]).sin() * b12e[(i - 1)]));
                x2 = (((phi[(i - 1)]).cos() * b11bulge) + ((phi[(i - 1)]).sin() * b12bulge));
                y1 = (((phi[(i - 1)]).cos() * b21d[i]) + ((phi[(i - 1)]).sin() * b22e[(i - 1)]));
                y2 = (((phi[(i - 1)]).cos() * b21bulge) + ((phi[(i - 1)]).sin() * b22bulge));
                theta[i] = (((y1 * y1) + (y2 * y2)).sqrt()).atan2(((x1 * x1) + (x2 * x2)).sqrt());
                restart11 = (((b11d[i] * b11d[i]) + (b11bulge * b11bulge))
                    <= ((thresh * fmax(fmax((b11e[i]).abs(), (b11d[(i + 1)]).abs()), unfl))
                        * (thresh * fmax(fmax((b11e[i]).abs(), (b11d[(i + 1)]).abs()), unfl))));
                restart12 = (((b12e[(i - 1)] * b12e[(i - 1)]) + (b12bulge * b12bulge))
                    <= ((thresh * fmax(fmax((b12d[i]).abs(), (b12e[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b12d[i]).abs(), (b12e[i]).abs()), unfl))));
                restart21 = (((b21d[i] * b21d[i]) + (b21bulge * b21bulge))
                    <= ((thresh * fmax(fmax((b21e[i]).abs(), (b21d[(i + 1)]).abs()), unfl))
                        * (thresh * fmax(fmax((b21e[i]).abs(), (b21d[(i + 1)]).abs()), unfl))));
                restart22 = (((b22e[(i - 1)] * b22e[(i - 1)]) + (b22bulge * b22bulge))
                    <= ((thresh * fmax(fmax((b22d[i]).abs(), (b22e[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b22d[i]).abs(), (b22e[i]).abs()), unfl))));
                if (!(restart11) && !(restart12)) {
                    {
                        let mut t1_ = work[((iu1sn + i) - 1)];
                        let mut t2_ = work[((iu1cs + i) - 1)];
                        slartgp(x2, x1, &mut t1_, &mut t2_, &mut r_);
                        work[((iu1sn + i) - 1)] = t1_;
                        work[((iu1cs + i) - 1)] = t2_;
                    }
                } else if (!(restart11) && restart12) {
                    {
                        let mut t1_ = work[((iu1sn + i) - 1)];
                        let mut t2_ = work[((iu1cs + i) - 1)];
                        slartgp(b11bulge, b11d[i], &mut t1_, &mut t2_, &mut r_);
                        work[((iu1sn + i) - 1)] = t1_;
                        work[((iu1cs + i) - 1)] = t2_;
                    }
                } else if (restart11 && !(restart12)) {
                    {
                        let mut t1_ = work[((iu1sn + i) - 1)];
                        let mut t2_ = work[((iu1cs + i) - 1)];
                        slartgp(b12bulge, b12e[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        work[((iu1sn + i) - 1)] = t1_;
                        work[((iu1cs + i) - 1)] = t2_;
                    }
                } else if (mu <= nu) {
                    {
                        let mut t1_ = work[((iu1cs + i) - 1)];
                        let mut t2_ = work[((iu1sn + i) - 1)];
                        slartgs(b11e[i], b11d[(i + 1)], mu, &mut t1_, &mut t2_);
                        work[((iu1cs + i) - 1)] = t1_;
                        work[((iu1sn + i) - 1)] = t2_;
                    }
                } else {
                    {
                        let mut t1_ = work[((iu1cs + i) - 1)];
                        let mut t2_ = work[((iu1sn + i) - 1)];
                        slartgs(b12d[i], b12e[i], nu, &mut t1_, &mut t2_);
                        work[((iu1cs + i) - 1)] = t1_;
                        work[((iu1sn + i) - 1)] = t2_;
                    }
                }
                if (!(restart21) && !(restart22)) {
                    {
                        let mut t1_ = work[((iu2sn + i) - 1)];
                        let mut t2_ = work[((iu2cs + i) - 1)];
                        slartgp(y2, y1, &mut t1_, &mut t2_, &mut r_);
                        work[((iu2sn + i) - 1)] = t1_;
                        work[((iu2cs + i) - 1)] = t2_;
                    }
                } else if (!(restart21) && restart22) {
                    {
                        let mut t1_ = work[((iu2sn + i) - 1)];
                        let mut t2_ = work[((iu2cs + i) - 1)];
                        slartgp(b21bulge, b21d[i], &mut t1_, &mut t2_, &mut r_);
                        work[((iu2sn + i) - 1)] = t1_;
                        work[((iu2cs + i) - 1)] = t2_;
                    }
                } else if (restart21 && !(restart22)) {
                    {
                        let mut t1_ = work[((iu2sn + i) - 1)];
                        let mut t2_ = work[((iu2cs + i) - 1)];
                        slartgp(b22bulge, b22e[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        work[((iu2sn + i) - 1)] = t1_;
                        work[((iu2cs + i) - 1)] = t2_;
                    }
                } else if (nu < mu) {
                    {
                        let mut t1_ = work[((iu2cs + i) - 1)];
                        let mut t2_ = work[((iu2sn + i) - 1)];
                        slartgs(b21e[i], b21d[(i + 1)], nu, &mut t1_, &mut t2_);
                        work[((iu2cs + i) - 1)] = t1_;
                        work[((iu2sn + i) - 1)] = t2_;
                    }
                } else {
                    {
                        let mut t1_ = work[((iu2cs + i) - 1)];
                        let mut t2_ = work[((iu2sn + i) - 1)];
                        slartgs(b22d[i], b22e[i], mu, &mut t1_, &mut t2_);
                        work[((iu2cs + i) - 1)] = t1_;
                        work[((iu2sn + i) - 1)] = t2_;
                    }
                }
                work[((iu2cs + i) - 1)] = -(work[((iu2cs + i) - 1)]);
                work[((iu2sn + i) - 1)] = -(work[((iu2sn + i) - 1)]);
                temp = ((work[((iu1cs + i) - 1)] * b11e[i])
                    + (work[((iu1sn + i) - 1)] * b11d[(i + 1)]));
                b11d[(i + 1)] = ((work[((iu1cs + i) - 1)] * b11d[(i + 1)])
                    - (work[((iu1sn + i) - 1)] * b11e[i]));
                b11e[i] = temp;
                if (i < (imax - 1)) {
                    b11bulge = (work[((iu1sn + i) - 1)] * b11e[(i + 1)]);
                    b11e[(i + 1)] *= work[((iu1cs + i) - 1)];
                }
                temp = ((work[((iu2cs + i) - 1)] * b21e[i])
                    + (work[((iu2sn + i) - 1)] * b21d[(i + 1)]));
                b21d[(i + 1)] = ((work[((iu2cs + i) - 1)] * b21d[(i + 1)])
                    - (work[((iu2sn + i) - 1)] * b21e[i]));
                b21e[i] = temp;
                if (i < (imax - 1)) {
                    b21bulge = (work[((iu2sn + i) - 1)] * b21e[(i + 1)]);
                    b21e[(i + 1)] *= work[((iu2cs + i) - 1)];
                }
                temp = ((work[((iu1cs + i) - 1)] * b12d[i]) + (work[((iu1sn + i) - 1)] * b12e[i]));
                b12e[i] =
                    ((work[((iu1cs + i) - 1)] * b12e[i]) - (work[((iu1sn + i) - 1)] * b12d[i]));
                b12d[i] = temp;
                b12bulge = (work[((iu1sn + i) - 1)] * b12d[(i + 1)]);
                b12d[(i + 1)] *= work[((iu1cs + i) - 1)];
                temp = ((work[((iu2cs + i) - 1)] * b22d[i]) + (work[((iu2sn + i) - 1)] * b22e[i]));
                b22e[i] =
                    ((work[((iu2cs + i) - 1)] * b22e[i]) - (work[((iu2sn + i) - 1)] * b22d[i]));
                b22d[i] = temp;
                b22bulge = (work[((iu2sn + i) - 1)] * b22d[(i + 1)]);
                b22d[(i + 1)] *= work[((iu2cs + i) - 1)];
                i += st_;
            }
        }
        x1 = (((theta[(imax - 1)]).sin() * b11e[(imax - 1)])
            + ((theta[(imax - 1)]).cos() * b21e[(imax - 1)]));
        y1 = (((theta[(imax - 1)]).sin() * b12d[(imax - 1)])
            + ((theta[(imax - 1)]).cos() * b22d[(imax - 1)]));
        y2 = (((theta[(imax - 1)]).sin() * b12bulge) + ((theta[(imax - 1)]).cos() * b22bulge));
        phi[(imax - 1)] = ((x1).abs()).atan2(((y1 * y1) + (y2 * y2)).sqrt());
        restart12 = (((b12d[(imax - 1)] * b12d[(imax - 1)]) + (b12bulge * b12bulge))
            <= ((thresh * fmax((b12e[(imax - 1)]).abs(), unfl))
                * (thresh * fmax((b12e[(imax - 1)]).abs(), unfl))));
        restart22 = (((b22d[(imax - 1)] * b22d[(imax - 1)]) + (b22bulge * b22bulge))
            <= ((thresh * fmax((b22e[(imax - 1)]).abs(), unfl))
                * (thresh * fmax((b22e[(imax - 1)]).abs(), unfl))));
        if (!(restart12) && !(restart22)) {
            {
                let mut t1_ = work[(((iv2tsn + imax) - 1) - 1)];
                let mut t2_ = work[(((iv2tcs + imax) - 1) - 1)];
                slartgp(y2, y1, &mut t1_, &mut t2_, &mut r_);
                work[(((iv2tsn + imax) - 1) - 1)] = t1_;
                work[(((iv2tcs + imax) - 1) - 1)] = t2_;
            }
        } else if (!(restart12) && restart22) {
            {
                let mut t1_ = work[(((iv2tsn + imax) - 1) - 1)];
                let mut t2_ = work[(((iv2tcs + imax) - 1) - 1)];
                slartgp(b12bulge, b12d[(imax - 1)], &mut t1_, &mut t2_, &mut r_);
                work[(((iv2tsn + imax) - 1) - 1)] = t1_;
                work[(((iv2tcs + imax) - 1) - 1)] = t2_;
            }
        } else if (restart12 && !(restart22)) {
            {
                let mut t1_ = work[(((iv2tsn + imax) - 1) - 1)];
                let mut t2_ = work[(((iv2tcs + imax) - 1) - 1)];
                slartgp(b22bulge, b22d[(imax - 1)], &mut t1_, &mut t2_, &mut r_);
                work[(((iv2tsn + imax) - 1) - 1)] = t1_;
                work[(((iv2tcs + imax) - 1) - 1)] = t2_;
            }
        } else if (nu < mu) {
            {
                let mut t1_ = work[(((iv2tcs + imax) - 1) - 1)];
                let mut t2_ = work[(((iv2tsn + imax) - 1) - 1)];
                slartgs(b12e[(imax - 1)], b12d[imax], nu, &mut t1_, &mut t2_);
                work[(((iv2tcs + imax) - 1) - 1)] = t1_;
                work[(((iv2tsn + imax) - 1) - 1)] = t2_;
            }
        } else {
            {
                let mut t1_ = work[(((iv2tcs + imax) - 1) - 1)];
                let mut t2_ = work[(((iv2tsn + imax) - 1) - 1)];
                slartgs(b22e[(imax - 1)], b22d[imax], mu, &mut t1_, &mut t2_);
                work[(((iv2tcs + imax) - 1) - 1)] = t1_;
                work[(((iv2tsn + imax) - 1) - 1)] = t2_;
            }
        }
        temp = ((work[(((iv2tcs + imax) - 1) - 1)] * b12e[(imax - 1)])
            + (work[(((iv2tsn + imax) - 1) - 1)] * b12d[imax]));
        b12d[imax] = ((work[(((iv2tcs + imax) - 1) - 1)] * b12d[imax])
            - (work[(((iv2tsn + imax) - 1) - 1)] * b12e[(imax - 1)]));
        b12e[(imax - 1)] = temp;
        temp = ((work[(((iv2tcs + imax) - 1) - 1)] * b22e[(imax - 1)])
            + (work[(((iv2tsn + imax) - 1) - 1)] * b22d[imax]));
        b22d[imax] = ((work[(((iv2tcs + imax) - 1) - 1)] * b22d[imax])
            - (work[(((iv2tsn + imax) - 1) - 1)] * b22e[(imax - 1)]));
        b22e[(imax - 1)] = temp;
        if wantu1 {
            if colmajor {
                {
                    let w2_ = vwin(
                        work,
                        (((iu1cs + imin) - 1) - 1),
                        i32::min(work.len() as i32 - (((iu1cs + imin) - 1) - 1), cap_),
                    );
                    let w4_ = vwin(
                        work,
                        (((iu1sn + imin) - 1) - 1),
                        i32::min(work.len() as i32 - (((iu1sn + imin) - 1) - 1), cap_),
                    );
                    let (w6_ld, w6_c) = (
                        (ldu1).max(1),
                        (((u1.len() as i32 - (1 - 1 + (imin - 1) * (u1.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu1).max(1)
                            - 1)
                            / (ldu1).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + (imin - 1) * (u1.get_shape()[0] as i32)).max(0) as usize)
                                .min(u1.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, ((imax - imin) + 1)))) as usize,
                        );
                        slasr(
                            Side::Right,
                            Pivot::Variable,
                            Direct::Forward,
                            p,
                            ((imax - imin) + 1),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut u1.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu1,
                        )?;
                    }
                }
            } else {
                {
                    let w2_ = vwin(
                        work,
                        (((iu1cs + imin) - 1) - 1),
                        i32::min(work.len() as i32 - (((iu1cs + imin) - 1) - 1), cap_),
                    );
                    let w4_ = vwin(
                        work,
                        (((iu1sn + imin) - 1) - 1),
                        i32::min(work.len() as i32 - (((iu1sn + imin) - 1) - 1), cap_),
                    );
                    let (w6_ld, w6_c) = (
                        (ldu1).max(1),
                        (((u1.len() as i32 - (imin - 1 + (1 - 1) * (u1.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu1).max(1)
                            - 1)
                            / (ldu1).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((imin - 1 + (1 - 1) * (u1.get_shape()[0] as i32)).max(0) as usize)
                                .min(u1.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (p)))) as usize,
                        );
                        slasr(
                            Side::Left,
                            Pivot::Variable,
                            Direct::Forward,
                            ((imax - imin) + 1),
                            p,
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut u1.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu1,
                        )?;
                    }
                }
            }
        }
        if wantu2 {
            if colmajor {
                {
                    let w2_ = vwin(
                        work,
                        (((iu2cs + imin) - 1) - 1),
                        i32::min(work.len() as i32 - (((iu2cs + imin) - 1) - 1), cap_),
                    );
                    let w4_ = vwin(
                        work,
                        (((iu2sn + imin) - 1) - 1),
                        i32::min(work.len() as i32 - (((iu2sn + imin) - 1) - 1), cap_),
                    );
                    let (w6_ld, w6_c) = (
                        (ldu2).max(1),
                        (((u2.len() as i32 - (1 - 1 + (imin - 1) * (u2.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu2).max(1)
                            - 1)
                            / (ldu2).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + (imin - 1) * (u2.get_shape()[0] as i32)).max(0) as usize)
                                .min(u2.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, ((imax - imin) + 1)))) as usize,
                        );
                        slasr(
                            Side::Right,
                            Pivot::Variable,
                            Direct::Forward,
                            (m - p),
                            ((imax - imin) + 1),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut u2.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu2,
                        )?;
                    }
                }
            } else {
                {
                    let w2_ = vwin(
                        work,
                        (((iu2cs + imin) - 1) - 1),
                        i32::min(work.len() as i32 - (((iu2cs + imin) - 1) - 1), cap_),
                    );
                    let w4_ = vwin(
                        work,
                        (((iu2sn + imin) - 1) - 1),
                        i32::min(work.len() as i32 - (((iu2sn + imin) - 1) - 1), cap_),
                    );
                    let (w6_ld, w6_c) = (
                        (ldu2).max(1),
                        (((u2.len() as i32 - (imin - 1 + (1 - 1) * (u2.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu2).max(1)
                            - 1)
                            / (ldu2).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((imin - 1 + (1 - 1) * (u2.get_shape()[0] as i32)).max(0) as usize)
                                .min(u2.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (m - p)))) as usize,
                        );
                        slasr(
                            Side::Left,
                            Pivot::Variable,
                            Direct::Forward,
                            ((imax - imin) + 1),
                            (m - p),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut u2.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu2,
                        )?;
                    }
                }
            }
        }
        if wantv1t {
            if colmajor {
                {
                    let w2_ = vwin(
                        work,
                        (((iv1tcs + imin) - 1) - 1),
                        i32::min(work.len() as i32 - (((iv1tcs + imin) - 1) - 1), cap_),
                    );
                    let w4_ = vwin(
                        work,
                        (((iv1tsn + imin) - 1) - 1),
                        i32::min(work.len() as i32 - (((iv1tsn + imin) - 1) - 1), cap_),
                    );
                    let (w6_ld, w6_c) = (
                        (ldv1t).max(1),
                        (((v1t.len() as i32 - (imin - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv1t).max(1)
                            - 1)
                            / (ldv1t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((imin - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)).max(0) as usize)
                                .min(v1t.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (q)))) as usize,
                        );
                        slasr(
                            Side::Left,
                            Pivot::Variable,
                            Direct::Forward,
                            ((imax - imin) + 1),
                            q,
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut v1t.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv1t,
                        )?;
                    }
                }
            } else {
                {
                    let w2_ = vwin(
                        work,
                        (((iv1tcs + imin) - 1) - 1),
                        i32::min(work.len() as i32 - (((iv1tcs + imin) - 1) - 1), cap_),
                    );
                    let w4_ = vwin(
                        work,
                        (((iv1tsn + imin) - 1) - 1),
                        i32::min(work.len() as i32 - (((iv1tsn + imin) - 1) - 1), cap_),
                    );
                    let (w6_ld, w6_c) = (
                        (ldv1t).max(1),
                        (((v1t.len() as i32 - (1 - 1 + (imin - 1) * (v1t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv1t).max(1)
                            - 1)
                            / (ldv1t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + (imin - 1) * (v1t.get_shape()[0] as i32)).max(0) as usize)
                                .min(v1t.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, ((imax - imin) + 1)))) as usize,
                        );
                        slasr(
                            Side::Right,
                            Pivot::Variable,
                            Direct::Forward,
                            q,
                            ((imax - imin) + 1),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut v1t.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv1t,
                        )?;
                    }
                }
            }
        }
        if wantv2t {
            if colmajor {
                {
                    let w2_ = vwin(
                        work,
                        (((iv2tcs + imin) - 1) - 1),
                        i32::min(work.len() as i32 - (((iv2tcs + imin) - 1) - 1), cap_),
                    );
                    let w4_ = vwin(
                        work,
                        (((iv2tsn + imin) - 1) - 1),
                        i32::min(work.len() as i32 - (((iv2tsn + imin) - 1) - 1), cap_),
                    );
                    let (w6_ld, w6_c) = (
                        (ldv2t).max(1),
                        (((v2t.len() as i32 - (imin - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv2t).max(1)
                            - 1)
                            / (ldv2t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((imin - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)).max(0) as usize)
                                .min(v2t.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (m - q)))) as usize,
                        );
                        slasr(
                            Side::Left,
                            Pivot::Variable,
                            Direct::Forward,
                            ((imax - imin) + 1),
                            (m - q),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut v2t.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv2t,
                        )?;
                    }
                }
            } else {
                {
                    let w2_ = vwin(
                        work,
                        (((iv2tcs + imin) - 1) - 1),
                        i32::min(work.len() as i32 - (((iv2tcs + imin) - 1) - 1), cap_),
                    );
                    let w4_ = vwin(
                        work,
                        (((iv2tsn + imin) - 1) - 1),
                        i32::min(work.len() as i32 - (((iv2tsn + imin) - 1) - 1), cap_),
                    );
                    let (w6_ld, w6_c) = (
                        (ldv2t).max(1),
                        (((v2t.len() as i32 - (1 - 1 + (imin - 1) * (v2t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv2t).max(1)
                            - 1)
                            / (ldv2t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + (imin - 1) * (v2t.get_shape()[0] as i32)).max(0) as usize)
                                .min(v2t.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, ((imax - imin) + 1)))) as usize,
                        );
                        slasr(
                            Side::Right,
                            Pivot::Variable,
                            Direct::Forward,
                            (m - q),
                            ((imax - imin) + 1),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut v2t.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv2t,
                        )?;
                    }
                }
            }
        }
        if ((b11e[(imax - 1)] + b21e[(imax - 1)]) > fr(0)) {
            b11d[imax] = -(b11d[imax]);
            b21d[imax] = -(b21d[imax]);
            if wantv1t {
                if colmajor {
                    {
                        let ow2_ = (imax - 1 + (1 - 1) * (v1t.get_shape()[0] as i32));

                        sscal(q, lit(-1.0), &mut wview(v1t.get_data_mut(), ow2_), ldv1t);
                    }
                } else {
                    {
                        let ow2_ = (1 - 1 + (imax - 1) * (v1t.get_shape()[0] as i32));

                        sscal(q, lit(-1.0), &mut wview(v1t.get_data_mut(), ow2_), 1);
                    }
                }
            }
        }
        x1 =
            (((phi[(imax - 1)]).cos() * b11d[imax]) + ((phi[(imax - 1)]).sin() * b12e[(imax - 1)]));
        y1 =
            (((phi[(imax - 1)]).cos() * b21d[imax]) + ((phi[(imax - 1)]).sin() * b22e[(imax - 1)]));
        theta[imax] = ((y1).abs()).atan2((x1).abs());
        if ((b11d[imax] + b12e[(imax - 1)]) < fr(0)) {
            b12d[imax] = -(b12d[imax]);
            if wantu1 {
                if colmajor {
                    {
                        let ow2_ = (1 - 1 + (imax - 1) * (u1.get_shape()[0] as i32));

                        sscal(p, lit(-1.0), &mut wview(u1.get_data_mut(), ow2_), 1);
                    }
                } else {
                    {
                        let ow2_ = (imax - 1 + (1 - 1) * (u1.get_shape()[0] as i32));

                        sscal(p, lit(-1.0), &mut wview(u1.get_data_mut(), ow2_), ldu1);
                    }
                }
            }
        }
        if ((b21d[imax] + b22e[(imax - 1)]) > fr(0)) {
            b22d[imax] = -(b22d[imax]);
            if wantu2 {
                if colmajor {
                    {
                        let ow2_ = (1 - 1 + (imax - 1) * (u2.get_shape()[0] as i32));

                        sscal((m - p), lit(-1.0), &mut wview(u2.get_data_mut(), ow2_), 1);
                    }
                } else {
                    {
                        let ow2_ = (imax - 1 + (1 - 1) * (u2.get_shape()[0] as i32));

                        sscal(
                            (m - p),
                            lit(-1.0),
                            &mut wview(u2.get_data_mut(), ow2_),
                            ldu2,
                        );
                    }
                }
            }
        }
        if ((b12d[imax] + b22d[imax]) < fr(0)) && wantv2t {
            if colmajor {
                {
                    let ow2_ = (imax - 1 + (1 - 1) * (v2t.get_shape()[0] as i32));

                    sscal(
                        (m - q),
                        lit(-1.0),
                        &mut wview(v2t.get_data_mut(), ow2_),
                        ldv2t,
                    );
                }
            } else {
                {
                    let ow2_ = (1 - 1 + (imax - 1) * (v2t.get_shape()[0] as i32));

                    sscal((m - q), lit(-1.0), &mut wview(v2t.get_data_mut(), ow2_), 1);
                }
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (imin, imax, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (theta[i] < thresh) {
                    theta[i] = zero;
                } else if (theta[i] > (lit(1.5707963267948966) - thresh)) {
                    theta[i] = lit(1.5707963267948966);
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (imin, (imax - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (phi[i] < thresh) {
                    phi[i] = zero;
                } else if (phi[i] > (lit(1.5707963267948966) - thresh)) {
                    phi[i] = lit(1.5707963267948966);
                }
                i += st_;
            }
        }
        if (imax > 1) {
            while (phi[(imax - 1)] == zero) {
                imax -= 1;
                if (imax <= 1) {
                    break;
                }
            }
        }
        if (imin > (imax - 1)) {
            imin = (imax - 1);
        }
        if (imin > 1) {
            while (phi[(imin - 1)] != zero) {
                imin -= 1;
                if (imin <= 1) {
                    break;
                }
            }
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            mini = i;
            thetamin = theta[i];
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), q, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    if (theta[j] < thetamin) {
                        mini = j;
                        thetamin = theta[j];
                    }
                    j += st_;
                }
            }
            if (mini != i) {
                theta[mini] = theta[i];
                theta[i] = thetamin;
                if colmajor {
                    if wantu1 {
                        {
                            let ow2_ = (1 - 1 + (i - 1) * (u1.get_shape()[0] as i32));
                            let ow4_ = (1 - 1 + (mini - 1) * (u1.get_shape()[0] as i32));
                            let [pw2_, pw4_] = split_windows(u1.get_data_mut(), [ow2_, ow4_]);

                            sswap(p, &mut wview(pw2_, 0), 1, &mut wview(pw4_, 0), 1);
                        }
                    }
                    if wantu2 {
                        {
                            let ow2_ = (1 - 1 + (i - 1) * (u2.get_shape()[0] as i32));
                            let ow4_ = (1 - 1 + (mini - 1) * (u2.get_shape()[0] as i32));
                            let [pw2_, pw4_] = split_windows(u2.get_data_mut(), [ow2_, ow4_]);

                            sswap((m - p), &mut wview(pw2_, 0), 1, &mut wview(pw4_, 0), 1);
                        }
                    }
                    if wantv1t {
                        {
                            let w2_n = (1 + (((q) - 1) * i32::abs(ldv1t))).max(1);
                            let mut w2_ = swin(
                                v1t,
                                (i - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)),
                                q,
                                ldv1t,
                            );
                            let w2_o = w2_.clone();
                            let w4_n = (1 + (((q) - 1) * i32::abs(ldv1t))).max(1);
                            let mut w4_ = swin(
                                v1t,
                                (mini - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)),
                                q,
                                ldv1t,
                            );
                            let w4_o = w4_.clone();
                            sswap(
                                q,
                                &mut w2_,
                                i32::signum(ldv1t),
                                &mut w4_,
                                i32::signum(ldv1t),
                            );
                            sput_(
                                v1t,
                                (i - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)),
                                q,
                                ldv1t,
                                &w2_,
                                &w2_o,
                            );
                            sput_(
                                v1t,
                                (mini - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)),
                                q,
                                ldv1t,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                    if wantv2t {
                        {
                            let w2_n = (1 + (((m - q) - 1) * i32::abs(ldv2t))).max(1);
                            let mut w2_ = swin(
                                v2t,
                                (i - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)),
                                (m - q),
                                ldv2t,
                            );
                            let w2_o = w2_.clone();
                            let w4_n = (1 + (((m - q) - 1) * i32::abs(ldv2t))).max(1);
                            let mut w4_ = swin(
                                v2t,
                                (mini - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)),
                                (m - q),
                                ldv2t,
                            );
                            let w4_o = w4_.clone();
                            sswap(
                                (m - q),
                                &mut w2_,
                                i32::signum(ldv2t),
                                &mut w4_,
                                i32::signum(ldv2t),
                            );
                            sput_(
                                v2t,
                                (i - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)),
                                (m - q),
                                ldv2t,
                                &w2_,
                                &w2_o,
                            );
                            sput_(
                                v2t,
                                (mini - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)),
                                (m - q),
                                ldv2t,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                } else {
                    if wantu1 {
                        {
                            let w2_n = (1 + (((p) - 1) * i32::abs(ldu1))).max(1);
                            let mut w2_ =
                                swin(u1, (i - 1 + (1 - 1) * (u1.get_shape()[0] as i32)), p, ldu1);
                            let w2_o = w2_.clone();
                            let w4_n = (1 + (((p) - 1) * i32::abs(ldu1))).max(1);
                            let mut w4_ = swin(
                                u1,
                                (mini - 1 + (1 - 1) * (u1.get_shape()[0] as i32)),
                                p,
                                ldu1,
                            );
                            let w4_o = w4_.clone();
                            sswap(p, &mut w2_, i32::signum(ldu1), &mut w4_, i32::signum(ldu1));
                            sput_(
                                u1,
                                (i - 1 + (1 - 1) * (u1.get_shape()[0] as i32)),
                                p,
                                ldu1,
                                &w2_,
                                &w2_o,
                            );
                            sput_(
                                u1,
                                (mini - 1 + (1 - 1) * (u1.get_shape()[0] as i32)),
                                p,
                                ldu1,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                    if wantu2 {
                        {
                            let w2_n = (1 + (((m - p) - 1) * i32::abs(ldu2))).max(1);
                            let mut w2_ = swin(
                                u2,
                                (i - 1 + (1 - 1) * (u2.get_shape()[0] as i32)),
                                (m - p),
                                ldu2,
                            );
                            let w2_o = w2_.clone();
                            let w4_n = (1 + (((m - p) - 1) * i32::abs(ldu2))).max(1);
                            let mut w4_ = swin(
                                u2,
                                (mini - 1 + (1 - 1) * (u2.get_shape()[0] as i32)),
                                (m - p),
                                ldu2,
                            );
                            let w4_o = w4_.clone();
                            sswap(
                                (m - p),
                                &mut w2_,
                                i32::signum(ldu2),
                                &mut w4_,
                                i32::signum(ldu2),
                            );
                            sput_(
                                u2,
                                (i - 1 + (1 - 1) * (u2.get_shape()[0] as i32)),
                                (m - p),
                                ldu2,
                                &w2_,
                                &w2_o,
                            );
                            sput_(
                                u2,
                                (mini - 1 + (1 - 1) * (u2.get_shape()[0] as i32)),
                                (m - p),
                                ldu2,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                    if wantv1t {
                        {
                            let ow2_ = (1 - 1 + (i - 1) * (v1t.get_shape()[0] as i32));
                            let ow4_ = (1 - 1 + (mini - 1) * (v1t.get_shape()[0] as i32));
                            let [pw2_, pw4_] = split_windows(v1t.get_data_mut(), [ow2_, ow4_]);

                            sswap(q, &mut wview(pw2_, 0), 1, &mut wview(pw4_, 0), 1);
                        }
                    }
                    if wantv2t {
                        {
                            let ow2_ = (1 - 1 + (i - 1) * (v2t.get_shape()[0] as i32));
                            let ow4_ = (1 - 1 + (mini - 1) * (v2t.get_shape()[0] as i32));
                            let [pw2_, pw4_] = split_windows(v2t.get_data_mut(), [ow2_, ow4_]);

                            sswap((m - q), &mut wview(pw2_, 0), 1, &mut wview(pw4_, 0), 1);
                        }
                    }
                }
            }
            i += st_;
        }
    }
    {
        return Ok(info);
    }

    Ok(info)
}

/// Real Double Precision implementation of `dbbcsd`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn dbbcsd_work_size(
    jobu1: bool,
    jobu2: bool,
    jobv1t: bool,
    jobv2t: bool,
    trans: Trans,
    m: i32,
    p: i32,
    q: i32,
    ldu1: i32,
    ldu2: i32,
    ldv1t: i32,
    ldv2t: i32,
) -> Result<i32> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut theta_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let theta = &mut theta_s;
    let mut phi_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let phi = &mut phi_s;
    let mut u1_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1, 1]);
    let u1 = &mut u1_s;
    let mut u2_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1, 1]);
    let u2 = &mut u2_s;
    let mut v1t_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1, 1]);
    let v1t = &mut v1t_s;
    let mut v2t_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1, 1]);
    let v2t = &mut v2t_s;
    let mut b11d_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let b11d = &mut b11d_s;
    let mut b11e_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let b11e = &mut b11e_s;
    let mut b12d_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let b12d = &mut b12d_s;
    let mut b12e_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let b12e = &mut b12e_s;
    let mut b21d_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let b21d = &mut b21d_s;
    let mut b21e_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let b21e = &mut b21e_s;
    let mut b22d_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let b22d = &mut b22d_s;
    let mut b22e_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let b22e = &mut b22e_s;
    let mut work_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let work = &mut work_s;
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut colmajor: bool = false;
    let mut lquery: bool = false;
    let mut restart11: bool = false;
    let mut restart12: bool = false;
    let mut restart21: bool = false;
    let mut restart22: bool = false;
    let mut wantu1: bool = false;
    let mut wantu2: bool = false;
    let mut wantv1t: bool = false;
    let mut wantv2t: bool = false;
    let mut i: i32 = 0;
    let mut imin: i32 = 0;
    let mut imax: i32 = 0;
    let mut iter: i32 = 0;
    let mut iu1cs: i32 = 0;
    let mut iu1sn: i32 = 0;
    let mut iu2cs: i32 = 0;
    let mut iu2sn: i32 = 0;
    let mut iv1tcs: i32 = 0;
    let mut iv1tsn: i32 = 0;
    let mut iv2tcs: i32 = 0;
    let mut iv2tsn: i32 = 0;
    let mut j: i32 = 0;
    let mut lworkmin: i32 = 0;
    let mut lworkopt: i32 = 0;
    let mut maxit: i32 = 0;
    let mut mini: i32 = 0;
    let mut b11bulge: f64 = zero;
    let mut b12bulge: f64 = zero;
    let mut b21bulge: f64 = zero;
    let mut b22bulge: f64 = zero;
    let mut dummy: f64 = zero;
    let mut eps: f64 = zero;
    let mut mu: f64 = zero;
    let mut nu: f64 = zero;
    let mut r_: f64 = zero;
    let mut sigma11: f64 = zero;
    let mut sigma21: f64 = zero;
    let mut temp: f64 = zero;
    let mut thetamax: f64 = zero;
    let mut thetamin: f64 = zero;
    let mut thresh: f64 = zero;
    let mut tol: f64 = zero;
    let mut tolmul: f64 = zero;
    let mut unfl: f64 = zero;
    let mut x1: f64 = zero;
    let mut x2: f64 = zero;
    let mut y1: f64 = zero;
    let mut y2: f64 = zero;
    lwork = -1;
    info = 0;
    lquery = (lwork == -(1));
    wantu1 = jobu1;
    wantu2 = jobu2;
    wantv1t = jobv1t;
    wantv2t = jobv2t;
    colmajor = !(trans == Trans::Transpose);
    if (m < 0) {
        info = -(6);
    } else if ((p < 0) || (p > m)) {
        info = -(7);
    } else if ((q < 0) || (q > m)) {
        info = -(8);
    } else if (((q > p) || (q > (m - p))) || (q > (m - q))) {
        info = -(8);
    } else if (wantu1 && (ldu1 < p)) {
        info = -(12);
    } else if (wantu2 && (ldu2 < (m - p))) {
        info = -(14);
    } else if (wantv1t && (ldv1t < q)) {
        info = -(16);
    } else if (wantv2t && (ldv2t < (m - q))) {
        info = -(18);
    }
    if ((info == 0) && (q == 0)) {
        lworkmin = 1;
        work[1_i32] = fr(lworkmin);
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    if (info == 0) {
        iu1cs = 1;
        iu1sn = (iu1cs + q);
        iu2cs = (iu1sn + q);
        iu2sn = (iu2cs + q);
        iv1tcs = (iu2sn + q);
        iv1tsn = (iv1tcs + q);
        iv2tcs = (iv1tsn + q);
        iv2tsn = (iv2tcs + q);
        lworkopt = ((iv2tsn + q) - 1);
        lworkmin = lworkopt;
        work[1_i32] = fr(lworkopt);
        if ((lwork < lworkmin) && !(lquery)) {
            info = -(28);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    } else if lquery {
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    eps = dlamch(MachineParam::Eps);
    unfl = dlamch(MachineParam::SafeMin);
    tolmul = fmax(lit(10.0), fmin(lit(100.0), (eps).powf(lit(-0.125))));
    tol = (tolmul * eps);
    thresh = fmax(tol, (fr((6 * q) * q) * unfl));
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (theta[i] < thresh) {
                theta[i] = zero;
            } else if (theta[i] > (lit(1.5707963267948966) - thresh)) {
                theta[i] = lit(1.5707963267948966);
            }
            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (q - 1), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (phi[i] < thresh) {
                phi[i] = zero;
            } else if (phi[i] > (lit(1.5707963267948966) - thresh)) {
                phi[i] = lit(1.5707963267948966);
            }
            i += st_;
        }
    }
    imax = q;
    while (imax > 1) {
        if (phi[(imax - 1)] != zero) {
            break;
        }
        imax -= 1;
    }
    imin = (imax - 1);
    if (imin > 1) {
        while (phi[(imin - 1)] != zero) {
            imin -= 1;
            if (imin <= 1) {
                break;
            }
        }
    }
    maxit = ((6 * q) * q);
    iter = 0;
    while (imax > 1) {
        b11d[imin] = (theta[imin]).cos();
        b21d[imin] = -((theta[imin]).sin());
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (imin, (imax - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                b11e[i] = -((theta[i]).sin() * (phi[i]).sin());
                b11d[(i + 1)] = ((theta[(i + 1)]).cos() * (phi[i]).cos());
                b12d[i] = ((theta[i]).sin() * (phi[i]).cos());
                b12e[i] = ((theta[(i + 1)]).cos() * (phi[i]).sin());
                b21e[i] = -((theta[i]).cos() * (phi[i]).sin());
                b21d[(i + 1)] = -((theta[(i + 1)]).sin() * (phi[i]).cos());
                b22d[i] = ((theta[i]).cos() * (phi[i]).cos());
                b22e[i] = -((theta[(i + 1)]).sin() * (phi[i]).sin());
                i += st_;
            }
        }
        b12d[imax] = (theta[imax]).sin();
        b22d[imax] = (theta[imax]).cos();
        if (iter > maxit) {
            info = 0;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    if (phi[i] != zero) {
                        info += 1;
                    }
                    i += st_;
                }
            }
            {
                return Ok(toi(work[1_i32].real_part()));
            }
        }
        iter = ((iter + imax) - imin);
        thetamax = theta[imin];
        thetamin = theta[imin];
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((imin + 1), imax, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (theta[i] > thetamax) {
                    thetamax = theta[i];
                }
                if (theta[i] < thetamin) {
                    thetamin = theta[i];
                }
                i += st_;
            }
        }
        if (thetamax > (lit(1.5707963267948966) - thresh)) {
            mu = zero;
            nu = one;
        } else if (thetamin < thresh) {
            mu = one;
            nu = zero;
        } else {
            {
                dlas2(
                    b11d[(imax - 1)],
                    b11e[(imax - 1)],
                    b11d[imax],
                    &mut sigma11,
                    &mut dummy,
                );
            }
            {
                dlas2(
                    b21d[(imax - 1)],
                    b21e[(imax - 1)],
                    b21d[imax],
                    &mut sigma21,
                    &mut dummy,
                );
            }
            if (sigma11 <= sigma21) {
                mu = sigma11;
                nu = (one - (mu * mu)).sqrt();
                if (mu < thresh) {
                    mu = zero;
                    nu = one;
                }
            } else {
                nu = sigma21;
                mu = (one - (nu * nu)).sqrt();
                if (nu < thresh) {
                    mu = one;
                    nu = zero;
                }
            }
        }
        if (mu <= nu) {
            {
                let mut t1_ = work[((iv1tcs + imin) - 1)];
                let mut t2_ = work[((iv1tsn + imin) - 1)];
                dlartgs(b11d[imin], b11e[imin], mu, &mut t1_, &mut t2_);
                work[((iv1tcs + imin) - 1)] = t1_;
                work[((iv1tsn + imin) - 1)] = t2_;
            }
        } else {
            {
                let mut t1_ = work[((iv1tcs + imin) - 1)];
                let mut t2_ = work[((iv1tsn + imin) - 1)];
                dlartgs(b21d[imin], b21e[imin], nu, &mut t1_, &mut t2_);
                work[((iv1tcs + imin) - 1)] = t1_;
                work[((iv1tsn + imin) - 1)] = t2_;
            }
        }
        temp = ((work[((iv1tcs + imin) - 1)] * b11d[imin])
            + (work[((iv1tsn + imin) - 1)] * b11e[imin]));
        b11e[imin] = ((work[((iv1tcs + imin) - 1)] * b11e[imin])
            - (work[((iv1tsn + imin) - 1)] * b11d[imin]));
        b11d[imin] = temp;
        b11bulge = (work[((iv1tsn + imin) - 1)] * b11d[(imin + 1)]);
        b11d[(imin + 1)] *= work[((iv1tcs + imin) - 1)];
        temp = ((work[((iv1tcs + imin) - 1)] * b21d[imin])
            + (work[((iv1tsn + imin) - 1)] * b21e[imin]));
        b21e[imin] = ((work[((iv1tcs + imin) - 1)] * b21e[imin])
            - (work[((iv1tsn + imin) - 1)] * b21d[imin]));
        b21d[imin] = temp;
        b21bulge = (work[((iv1tsn + imin) - 1)] * b21d[(imin + 1)]);
        b21d[(imin + 1)] *= work[((iv1tcs + imin) - 1)];
        theta[imin] = (((b21d[imin] * b21d[imin]) + (b21bulge * b21bulge)).sqrt())
            .atan2(((b11d[imin] * b11d[imin]) + (b11bulge * b11bulge)).sqrt());
        if (((b11d[imin] * b11d[imin]) + (b11bulge * b11bulge))
            > ((thresh * fmax(fmax((b11d[imin]).abs(), (b11d[(imin + 1)]).abs()), unfl))
                * (thresh * fmax(fmax((b11d[imin]).abs(), (b11d[(imin + 1)]).abs()), unfl))))
        {
            {
                let mut t1_ = work[((iu1sn + imin) - 1)];
                let mut t2_ = work[((iu1cs + imin) - 1)];
                dlartgp(b11bulge, b11d[imin], &mut t1_, &mut t2_, &mut r_);
                work[((iu1sn + imin) - 1)] = t1_;
                work[((iu1cs + imin) - 1)] = t2_;
            }
        } else if (mu <= nu) {
            {
                let mut t1_ = work[((iu1cs + imin) - 1)];
                let mut t2_ = work[((iu1sn + imin) - 1)];
                dlartgs(b11e[imin], b11d[(imin + 1)], mu, &mut t1_, &mut t2_);
                work[((iu1cs + imin) - 1)] = t1_;
                work[((iu1sn + imin) - 1)] = t2_;
            }
        } else {
            {
                let mut t1_ = work[((iu1cs + imin) - 1)];
                let mut t2_ = work[((iu1sn + imin) - 1)];
                dlartgs(b12d[imin], b12e[imin], nu, &mut t1_, &mut t2_);
                work[((iu1cs + imin) - 1)] = t1_;
                work[((iu1sn + imin) - 1)] = t2_;
            }
        }
        if (((b21d[imin] * b21d[imin]) + (b21bulge * b21bulge))
            > ((thresh * fmax(fmax((b21d[imin]).abs(), (b21d[(imin + 1)]).abs()), unfl))
                * (thresh * fmax(fmax((b21d[imin]).abs(), (b21d[(imin + 1)]).abs()), unfl))))
        {
            {
                let mut t1_ = work[((iu2sn + imin) - 1)];
                let mut t2_ = work[((iu2cs + imin) - 1)];
                dlartgp(b21bulge, b21d[imin], &mut t1_, &mut t2_, &mut r_);
                work[((iu2sn + imin) - 1)] = t1_;
                work[((iu2cs + imin) - 1)] = t2_;
            }
        } else if (nu < mu) {
            {
                let mut t1_ = work[((iu2cs + imin) - 1)];
                let mut t2_ = work[((iu2sn + imin) - 1)];
                dlartgs(b21e[imin], b21d[(imin + 1)], nu, &mut t1_, &mut t2_);
                work[((iu2cs + imin) - 1)] = t1_;
                work[((iu2sn + imin) - 1)] = t2_;
            }
        } else {
            {
                let mut t1_ = work[((iu2cs + imin) - 1)];
                let mut t2_ = work[((iu2sn + imin) - 1)];
                dlartgs(b22d[imin], b22e[imin], mu, &mut t1_, &mut t2_);
                work[((iu2cs + imin) - 1)] = t1_;
                work[((iu2sn + imin) - 1)] = t2_;
            }
        }
        work[((iu2cs + imin) - 1)] = -(work[((iu2cs + imin) - 1)]);
        work[((iu2sn + imin) - 1)] = -(work[((iu2sn + imin) - 1)]);
        temp = ((work[((iu1cs + imin) - 1)] * b11e[imin])
            + (work[((iu1sn + imin) - 1)] * b11d[(imin + 1)]));
        b11d[(imin + 1)] = ((work[((iu1cs + imin) - 1)] * b11d[(imin + 1)])
            - (work[((iu1sn + imin) - 1)] * b11e[imin]));
        b11e[imin] = temp;
        if (imax > (imin + 1)) {
            b11bulge = (work[((iu1sn + imin) - 1)] * b11e[(imin + 1)]);
            b11e[(imin + 1)] *= work[((iu1cs + imin) - 1)];
        }
        temp =
            ((work[((iu1cs + imin) - 1)] * b12d[imin]) + (work[((iu1sn + imin) - 1)] * b12e[imin]));
        b12e[imin] =
            ((work[((iu1cs + imin) - 1)] * b12e[imin]) - (work[((iu1sn + imin) - 1)] * b12d[imin]));
        b12d[imin] = temp;
        b12bulge = (work[((iu1sn + imin) - 1)] * b12d[(imin + 1)]);
        b12d[(imin + 1)] *= work[((iu1cs + imin) - 1)];
        temp = ((work[((iu2cs + imin) - 1)] * b21e[imin])
            + (work[((iu2sn + imin) - 1)] * b21d[(imin + 1)]));
        b21d[(imin + 1)] = ((work[((iu2cs + imin) - 1)] * b21d[(imin + 1)])
            - (work[((iu2sn + imin) - 1)] * b21e[imin]));
        b21e[imin] = temp;
        if (imax > (imin + 1)) {
            b21bulge = (work[((iu2sn + imin) - 1)] * b21e[(imin + 1)]);
            b21e[(imin + 1)] *= work[((iu2cs + imin) - 1)];
        }
        temp =
            ((work[((iu2cs + imin) - 1)] * b22d[imin]) + (work[((iu2sn + imin) - 1)] * b22e[imin]));
        b22e[imin] =
            ((work[((iu2cs + imin) - 1)] * b22e[imin]) - (work[((iu2sn + imin) - 1)] * b22d[imin]));
        b22d[imin] = temp;
        b22bulge = (work[((iu2sn + imin) - 1)] * b22d[(imin + 1)]);
        b22d[(imin + 1)] *= work[((iu2cs + imin) - 1)];
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((imin + 1), (imax - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                x1 = (((theta[(i - 1)]).sin() * b11e[(i - 1)])
                    + ((theta[(i - 1)]).cos() * b21e[(i - 1)]));
                x2 = (((theta[(i - 1)]).sin() * b11bulge) + ((theta[(i - 1)]).cos() * b21bulge));
                y1 = (((theta[(i - 1)]).sin() * b12d[(i - 1)])
                    + ((theta[(i - 1)]).cos() * b22d[(i - 1)]));
                y2 = (((theta[(i - 1)]).sin() * b12bulge) + ((theta[(i - 1)]).cos() * b22bulge));
                phi[(i - 1)] =
                    (((x1 * x1) + (x2 * x2)).sqrt()).atan2(((y1 * y1) + (y2 * y2)).sqrt());
                restart11 = (((b11e[(i - 1)] * b11e[(i - 1)]) + (b11bulge * b11bulge))
                    <= ((thresh * fmax(fmax((b11d[(i - 1)]).abs(), (b11d[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b11d[(i - 1)]).abs(), (b11d[i]).abs()), unfl))));
                restart21 = (((b21e[(i - 1)] * b21e[(i - 1)]) + (b21bulge * b21bulge))
                    <= ((thresh * fmax(fmax((b21d[(i - 1)]).abs(), (b21d[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b21d[(i - 1)]).abs(), (b21d[i]).abs()), unfl))));
                restart12 = (((b12d[(i - 1)] * b12d[(i - 1)]) + (b12bulge * b12bulge))
                    <= ((thresh * fmax(fmax((b12e[(i - 1)]).abs(), (b12d[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b12e[(i - 1)]).abs(), (b12d[i]).abs()), unfl))));
                restart22 = (((b22d[(i - 1)] * b22d[(i - 1)]) + (b22bulge * b22bulge))
                    <= ((thresh * fmax(fmax((b22e[(i - 1)]).abs(), (b22d[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b22e[(i - 1)]).abs(), (b22d[i]).abs()), unfl))));
                if (!(restart11) && !(restart21)) {
                    {
                        let mut t1_ = work[((iv1tsn + i) - 1)];
                        let mut t2_ = work[((iv1tcs + i) - 1)];
                        dlartgp(x2, x1, &mut t1_, &mut t2_, &mut r_);
                        work[((iv1tsn + i) - 1)] = t1_;
                        work[((iv1tcs + i) - 1)] = t2_;
                    }
                } else if (!(restart11) && restart21) {
                    {
                        let mut t1_ = work[((iv1tsn + i) - 1)];
                        let mut t2_ = work[((iv1tcs + i) - 1)];
                        dlartgp(b11bulge, b11e[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        work[((iv1tsn + i) - 1)] = t1_;
                        work[((iv1tcs + i) - 1)] = t2_;
                    }
                } else if (restart11 && !(restart21)) {
                    {
                        let mut t1_ = work[((iv1tsn + i) - 1)];
                        let mut t2_ = work[((iv1tcs + i) - 1)];
                        dlartgp(b21bulge, b21e[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        work[((iv1tsn + i) - 1)] = t1_;
                        work[((iv1tcs + i) - 1)] = t2_;
                    }
                } else if (mu <= nu) {
                    {
                        let mut t1_ = work[((iv1tcs + i) - 1)];
                        let mut t2_ = work[((iv1tsn + i) - 1)];
                        dlartgs(b11d[i], b11e[i], mu, &mut t1_, &mut t2_);
                        work[((iv1tcs + i) - 1)] = t1_;
                        work[((iv1tsn + i) - 1)] = t2_;
                    }
                } else {
                    {
                        let mut t1_ = work[((iv1tcs + i) - 1)];
                        let mut t2_ = work[((iv1tsn + i) - 1)];
                        dlartgs(b21d[i], b21e[i], nu, &mut t1_, &mut t2_);
                        work[((iv1tcs + i) - 1)] = t1_;
                        work[((iv1tsn + i) - 1)] = t2_;
                    }
                }
                work[((iv1tcs + i) - 1)] = -(work[((iv1tcs + i) - 1)]);
                work[((iv1tsn + i) - 1)] = -(work[((iv1tsn + i) - 1)]);
                if (!(restart12) && !(restart22)) {
                    {
                        let mut t1_ = work[(((iv2tsn + i) - 1) - 1)];
                        let mut t2_ = work[(((iv2tcs + i) - 1) - 1)];
                        dlartgp(y2, y1, &mut t1_, &mut t2_, &mut r_);
                        work[(((iv2tsn + i) - 1) - 1)] = t1_;
                        work[(((iv2tcs + i) - 1) - 1)] = t2_;
                    }
                } else if (!(restart12) && restart22) {
                    {
                        let mut t1_ = work[(((iv2tsn + i) - 1) - 1)];
                        let mut t2_ = work[(((iv2tcs + i) - 1) - 1)];
                        dlartgp(b12bulge, b12d[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        work[(((iv2tsn + i) - 1) - 1)] = t1_;
                        work[(((iv2tcs + i) - 1) - 1)] = t2_;
                    }
                } else if (restart12 && !(restart22)) {
                    {
                        let mut t1_ = work[(((iv2tsn + i) - 1) - 1)];
                        let mut t2_ = work[(((iv2tcs + i) - 1) - 1)];
                        dlartgp(b22bulge, b22d[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        work[(((iv2tsn + i) - 1) - 1)] = t1_;
                        work[(((iv2tcs + i) - 1) - 1)] = t2_;
                    }
                } else if (nu < mu) {
                    {
                        let mut t1_ = work[(((iv2tcs + i) - 1) - 1)];
                        let mut t2_ = work[(((iv2tsn + i) - 1) - 1)];
                        dlartgs(b12e[(i - 1)], b12d[i], nu, &mut t1_, &mut t2_);
                        work[(((iv2tcs + i) - 1) - 1)] = t1_;
                        work[(((iv2tsn + i) - 1) - 1)] = t2_;
                    }
                } else {
                    {
                        let mut t1_ = work[(((iv2tcs + i) - 1) - 1)];
                        let mut t2_ = work[(((iv2tsn + i) - 1) - 1)];
                        dlartgs(b22e[(i - 1)], b22d[i], mu, &mut t1_, &mut t2_);
                        work[(((iv2tcs + i) - 1) - 1)] = t1_;
                        work[(((iv2tsn + i) - 1) - 1)] = t2_;
                    }
                }
                temp =
                    ((work[((iv1tcs + i) - 1)] * b11d[i]) + (work[((iv1tsn + i) - 1)] * b11e[i]));
                b11e[i] =
                    ((work[((iv1tcs + i) - 1)] * b11e[i]) - (work[((iv1tsn + i) - 1)] * b11d[i]));
                b11d[i] = temp;
                b11bulge = (work[((iv1tsn + i) - 1)] * b11d[(i + 1)]);
                b11d[(i + 1)] *= work[((iv1tcs + i) - 1)];
                temp =
                    ((work[((iv1tcs + i) - 1)] * b21d[i]) + (work[((iv1tsn + i) - 1)] * b21e[i]));
                b21e[i] =
                    ((work[((iv1tcs + i) - 1)] * b21e[i]) - (work[((iv1tsn + i) - 1)] * b21d[i]));
                b21d[i] = temp;
                b21bulge = (work[((iv1tsn + i) - 1)] * b21d[(i + 1)]);
                b21d[(i + 1)] *= work[((iv1tcs + i) - 1)];
                temp = ((work[(((iv2tcs + i) - 1) - 1)] * b12e[(i - 1)])
                    + (work[(((iv2tsn + i) - 1) - 1)] * b12d[i]));
                b12d[i] = ((work[(((iv2tcs + i) - 1) - 1)] * b12d[i])
                    - (work[(((iv2tsn + i) - 1) - 1)] * b12e[(i - 1)]));
                b12e[(i - 1)] = temp;
                b12bulge = (work[(((iv2tsn + i) - 1) - 1)] * b12e[i]);
                b12e[i] *= work[(((iv2tcs + i) - 1) - 1)];
                temp = ((work[(((iv2tcs + i) - 1) - 1)] * b22e[(i - 1)])
                    + (work[(((iv2tsn + i) - 1) - 1)] * b22d[i]));
                b22d[i] = ((work[(((iv2tcs + i) - 1) - 1)] * b22d[i])
                    - (work[(((iv2tsn + i) - 1) - 1)] * b22e[(i - 1)]));
                b22e[(i - 1)] = temp;
                b22bulge = (work[(((iv2tsn + i) - 1) - 1)] * b22e[i]);
                b22e[i] *= work[(((iv2tcs + i) - 1) - 1)];
                x1 = (((phi[(i - 1)]).cos() * b11d[i]) + ((phi[(i - 1)]).sin() * b12e[(i - 1)]));
                x2 = (((phi[(i - 1)]).cos() * b11bulge) + ((phi[(i - 1)]).sin() * b12bulge));
                y1 = (((phi[(i - 1)]).cos() * b21d[i]) + ((phi[(i - 1)]).sin() * b22e[(i - 1)]));
                y2 = (((phi[(i - 1)]).cos() * b21bulge) + ((phi[(i - 1)]).sin() * b22bulge));
                theta[i] = (((y1 * y1) + (y2 * y2)).sqrt()).atan2(((x1 * x1) + (x2 * x2)).sqrt());
                restart11 = (((b11d[i] * b11d[i]) + (b11bulge * b11bulge))
                    <= ((thresh * fmax(fmax((b11e[i]).abs(), (b11d[(i + 1)]).abs()), unfl))
                        * (thresh * fmax(fmax((b11e[i]).abs(), (b11d[(i + 1)]).abs()), unfl))));
                restart12 = (((b12e[(i - 1)] * b12e[(i - 1)]) + (b12bulge * b12bulge))
                    <= ((thresh * fmax(fmax((b12d[i]).abs(), (b12e[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b12d[i]).abs(), (b12e[i]).abs()), unfl))));
                restart21 = (((b21d[i] * b21d[i]) + (b21bulge * b21bulge))
                    <= ((thresh * fmax(fmax((b21e[i]).abs(), (b21d[(i + 1)]).abs()), unfl))
                        * (thresh * fmax(fmax((b21e[i]).abs(), (b21d[(i + 1)]).abs()), unfl))));
                restart22 = (((b22e[(i - 1)] * b22e[(i - 1)]) + (b22bulge * b22bulge))
                    <= ((thresh * fmax(fmax((b22d[i]).abs(), (b22e[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b22d[i]).abs(), (b22e[i]).abs()), unfl))));
                if (!(restart11) && !(restart12)) {
                    {
                        let mut t1_ = work[((iu1sn + i) - 1)];
                        let mut t2_ = work[((iu1cs + i) - 1)];
                        dlartgp(x2, x1, &mut t1_, &mut t2_, &mut r_);
                        work[((iu1sn + i) - 1)] = t1_;
                        work[((iu1cs + i) - 1)] = t2_;
                    }
                } else if (!(restart11) && restart12) {
                    {
                        let mut t1_ = work[((iu1sn + i) - 1)];
                        let mut t2_ = work[((iu1cs + i) - 1)];
                        dlartgp(b11bulge, b11d[i], &mut t1_, &mut t2_, &mut r_);
                        work[((iu1sn + i) - 1)] = t1_;
                        work[((iu1cs + i) - 1)] = t2_;
                    }
                } else if (restart11 && !(restart12)) {
                    {
                        let mut t1_ = work[((iu1sn + i) - 1)];
                        let mut t2_ = work[((iu1cs + i) - 1)];
                        dlartgp(b12bulge, b12e[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        work[((iu1sn + i) - 1)] = t1_;
                        work[((iu1cs + i) - 1)] = t2_;
                    }
                } else if (mu <= nu) {
                    {
                        let mut t1_ = work[((iu1cs + i) - 1)];
                        let mut t2_ = work[((iu1sn + i) - 1)];
                        dlartgs(b11e[i], b11d[(i + 1)], mu, &mut t1_, &mut t2_);
                        work[((iu1cs + i) - 1)] = t1_;
                        work[((iu1sn + i) - 1)] = t2_;
                    }
                } else {
                    {
                        let mut t1_ = work[((iu1cs + i) - 1)];
                        let mut t2_ = work[((iu1sn + i) - 1)];
                        dlartgs(b12d[i], b12e[i], nu, &mut t1_, &mut t2_);
                        work[((iu1cs + i) - 1)] = t1_;
                        work[((iu1sn + i) - 1)] = t2_;
                    }
                }
                if (!(restart21) && !(restart22)) {
                    {
                        let mut t1_ = work[((iu2sn + i) - 1)];
                        let mut t2_ = work[((iu2cs + i) - 1)];
                        dlartgp(y2, y1, &mut t1_, &mut t2_, &mut r_);
                        work[((iu2sn + i) - 1)] = t1_;
                        work[((iu2cs + i) - 1)] = t2_;
                    }
                } else if (!(restart21) && restart22) {
                    {
                        let mut t1_ = work[((iu2sn + i) - 1)];
                        let mut t2_ = work[((iu2cs + i) - 1)];
                        dlartgp(b21bulge, b21d[i], &mut t1_, &mut t2_, &mut r_);
                        work[((iu2sn + i) - 1)] = t1_;
                        work[((iu2cs + i) - 1)] = t2_;
                    }
                } else if (restart21 && !(restart22)) {
                    {
                        let mut t1_ = work[((iu2sn + i) - 1)];
                        let mut t2_ = work[((iu2cs + i) - 1)];
                        dlartgp(b22bulge, b22e[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        work[((iu2sn + i) - 1)] = t1_;
                        work[((iu2cs + i) - 1)] = t2_;
                    }
                } else if (nu < mu) {
                    {
                        let mut t1_ = work[((iu2cs + i) - 1)];
                        let mut t2_ = work[((iu2sn + i) - 1)];
                        dlartgs(b21e[i], b21d[(i + 1)], nu, &mut t1_, &mut t2_);
                        work[((iu2cs + i) - 1)] = t1_;
                        work[((iu2sn + i) - 1)] = t2_;
                    }
                } else {
                    {
                        let mut t1_ = work[((iu2cs + i) - 1)];
                        let mut t2_ = work[((iu2sn + i) - 1)];
                        dlartgs(b22d[i], b22e[i], mu, &mut t1_, &mut t2_);
                        work[((iu2cs + i) - 1)] = t1_;
                        work[((iu2sn + i) - 1)] = t2_;
                    }
                }
                work[((iu2cs + i) - 1)] = -(work[((iu2cs + i) - 1)]);
                work[((iu2sn + i) - 1)] = -(work[((iu2sn + i) - 1)]);
                temp = ((work[((iu1cs + i) - 1)] * b11e[i])
                    + (work[((iu1sn + i) - 1)] * b11d[(i + 1)]));
                b11d[(i + 1)] = ((work[((iu1cs + i) - 1)] * b11d[(i + 1)])
                    - (work[((iu1sn + i) - 1)] * b11e[i]));
                b11e[i] = temp;
                if (i < (imax - 1)) {
                    b11bulge = (work[((iu1sn + i) - 1)] * b11e[(i + 1)]);
                    b11e[(i + 1)] *= work[((iu1cs + i) - 1)];
                }
                temp = ((work[((iu2cs + i) - 1)] * b21e[i])
                    + (work[((iu2sn + i) - 1)] * b21d[(i + 1)]));
                b21d[(i + 1)] = ((work[((iu2cs + i) - 1)] * b21d[(i + 1)])
                    - (work[((iu2sn + i) - 1)] * b21e[i]));
                b21e[i] = temp;
                if (i < (imax - 1)) {
                    b21bulge = (work[((iu2sn + i) - 1)] * b21e[(i + 1)]);
                    b21e[(i + 1)] *= work[((iu2cs + i) - 1)];
                }
                temp = ((work[((iu1cs + i) - 1)] * b12d[i]) + (work[((iu1sn + i) - 1)] * b12e[i]));
                b12e[i] =
                    ((work[((iu1cs + i) - 1)] * b12e[i]) - (work[((iu1sn + i) - 1)] * b12d[i]));
                b12d[i] = temp;
                b12bulge = (work[((iu1sn + i) - 1)] * b12d[(i + 1)]);
                b12d[(i + 1)] *= work[((iu1cs + i) - 1)];
                temp = ((work[((iu2cs + i) - 1)] * b22d[i]) + (work[((iu2sn + i) - 1)] * b22e[i]));
                b22e[i] =
                    ((work[((iu2cs + i) - 1)] * b22e[i]) - (work[((iu2sn + i) - 1)] * b22d[i]));
                b22d[i] = temp;
                b22bulge = (work[((iu2sn + i) - 1)] * b22d[(i + 1)]);
                b22d[(i + 1)] *= work[((iu2cs + i) - 1)];
                i += st_;
            }
        }
        x1 = (((theta[(imax - 1)]).sin() * b11e[(imax - 1)])
            + ((theta[(imax - 1)]).cos() * b21e[(imax - 1)]));
        y1 = (((theta[(imax - 1)]).sin() * b12d[(imax - 1)])
            + ((theta[(imax - 1)]).cos() * b22d[(imax - 1)]));
        y2 = (((theta[(imax - 1)]).sin() * b12bulge) + ((theta[(imax - 1)]).cos() * b22bulge));
        phi[(imax - 1)] = ((x1).abs()).atan2(((y1 * y1) + (y2 * y2)).sqrt());
        restart12 = (((b12d[(imax - 1)] * b12d[(imax - 1)]) + (b12bulge * b12bulge))
            <= ((thresh * fmax((b12e[(imax - 1)]).abs(), unfl))
                * (thresh * fmax((b12e[(imax - 1)]).abs(), unfl))));
        restart22 = (((b22d[(imax - 1)] * b22d[(imax - 1)]) + (b22bulge * b22bulge))
            <= ((thresh * fmax((b22e[(imax - 1)]).abs(), unfl))
                * (thresh * fmax((b22e[(imax - 1)]).abs(), unfl))));
        if (!(restart12) && !(restart22)) {
            {
                let mut t1_ = work[(((iv2tsn + imax) - 1) - 1)];
                let mut t2_ = work[(((iv2tcs + imax) - 1) - 1)];
                dlartgp(y2, y1, &mut t1_, &mut t2_, &mut r_);
                work[(((iv2tsn + imax) - 1) - 1)] = t1_;
                work[(((iv2tcs + imax) - 1) - 1)] = t2_;
            }
        } else if (!(restart12) && restart22) {
            {
                let mut t1_ = work[(((iv2tsn + imax) - 1) - 1)];
                let mut t2_ = work[(((iv2tcs + imax) - 1) - 1)];
                dlartgp(b12bulge, b12d[(imax - 1)], &mut t1_, &mut t2_, &mut r_);
                work[(((iv2tsn + imax) - 1) - 1)] = t1_;
                work[(((iv2tcs + imax) - 1) - 1)] = t2_;
            }
        } else if (restart12 && !(restart22)) {
            {
                let mut t1_ = work[(((iv2tsn + imax) - 1) - 1)];
                let mut t2_ = work[(((iv2tcs + imax) - 1) - 1)];
                dlartgp(b22bulge, b22d[(imax - 1)], &mut t1_, &mut t2_, &mut r_);
                work[(((iv2tsn + imax) - 1) - 1)] = t1_;
                work[(((iv2tcs + imax) - 1) - 1)] = t2_;
            }
        } else if (nu < mu) {
            {
                let mut t1_ = work[(((iv2tcs + imax) - 1) - 1)];
                let mut t2_ = work[(((iv2tsn + imax) - 1) - 1)];
                dlartgs(b12e[(imax - 1)], b12d[imax], nu, &mut t1_, &mut t2_);
                work[(((iv2tcs + imax) - 1) - 1)] = t1_;
                work[(((iv2tsn + imax) - 1) - 1)] = t2_;
            }
        } else {
            {
                let mut t1_ = work[(((iv2tcs + imax) - 1) - 1)];
                let mut t2_ = work[(((iv2tsn + imax) - 1) - 1)];
                dlartgs(b22e[(imax - 1)], b22d[imax], mu, &mut t1_, &mut t2_);
                work[(((iv2tcs + imax) - 1) - 1)] = t1_;
                work[(((iv2tsn + imax) - 1) - 1)] = t2_;
            }
        }
        temp = ((work[(((iv2tcs + imax) - 1) - 1)] * b12e[(imax - 1)])
            + (work[(((iv2tsn + imax) - 1) - 1)] * b12d[imax]));
        b12d[imax] = ((work[(((iv2tcs + imax) - 1) - 1)] * b12d[imax])
            - (work[(((iv2tsn + imax) - 1) - 1)] * b12e[(imax - 1)]));
        b12e[(imax - 1)] = temp;
        temp = ((work[(((iv2tcs + imax) - 1) - 1)] * b22e[(imax - 1)])
            + (work[(((iv2tsn + imax) - 1) - 1)] * b22d[imax]));
        b22d[imax] = ((work[(((iv2tcs + imax) - 1) - 1)] * b22d[imax])
            - (work[(((iv2tsn + imax) - 1) - 1)] * b22e[(imax - 1)]));
        b22e[(imax - 1)] = temp;
        if wantu1 {
            if colmajor {
                {
                    let w2_ = vwin(
                        work,
                        (((iu1cs + imin) - 1) - 1),
                        work.len() as i32 - (((iu1cs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        work,
                        (((iu1sn + imin) - 1) - 1),
                        work.len() as i32 - (((iu1sn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldu1).max(1),
                        (((u1.len() as i32 - (1 - 1 + (imin - 1) * (u1.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu1).max(1)
                            - 1)
                            / (ldu1).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + (imin - 1) * (u1.get_shape()[0] as i32)).max(0) as usize)
                                .min(u1.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, ((imax - imin) + 1)))) as usize,
                        );
                        dlasr(
                            Side::Right,
                            Pivot::Variable,
                            Direct::Forward,
                            p,
                            ((imax - imin) + 1),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut u1.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu1,
                        )?;
                    }
                }
            } else {
                {
                    let w2_ = vwin(
                        work,
                        (((iu1cs + imin) - 1) - 1),
                        work.len() as i32 - (((iu1cs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        work,
                        (((iu1sn + imin) - 1) - 1),
                        work.len() as i32 - (((iu1sn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldu1).max(1),
                        (((u1.len() as i32 - (imin - 1 + (1 - 1) * (u1.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu1).max(1)
                            - 1)
                            / (ldu1).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((imin - 1 + (1 - 1) * (u1.get_shape()[0] as i32)).max(0) as usize)
                                .min(u1.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (p)))) as usize,
                        );
                        dlasr(
                            Side::Left,
                            Pivot::Variable,
                            Direct::Forward,
                            ((imax - imin) + 1),
                            p,
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut u1.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu1,
                        )?;
                    }
                }
            }
        }
        if wantu2 {
            if colmajor {
                {
                    let w2_ = vwin(
                        work,
                        (((iu2cs + imin) - 1) - 1),
                        work.len() as i32 - (((iu2cs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        work,
                        (((iu2sn + imin) - 1) - 1),
                        work.len() as i32 - (((iu2sn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldu2).max(1),
                        (((u2.len() as i32 - (1 - 1 + (imin - 1) * (u2.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu2).max(1)
                            - 1)
                            / (ldu2).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + (imin - 1) * (u2.get_shape()[0] as i32)).max(0) as usize)
                                .min(u2.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, ((imax - imin) + 1)))) as usize,
                        );
                        dlasr(
                            Side::Right,
                            Pivot::Variable,
                            Direct::Forward,
                            (m - p),
                            ((imax - imin) + 1),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut u2.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu2,
                        )?;
                    }
                }
            } else {
                {
                    let w2_ = vwin(
                        work,
                        (((iu2cs + imin) - 1) - 1),
                        work.len() as i32 - (((iu2cs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        work,
                        (((iu2sn + imin) - 1) - 1),
                        work.len() as i32 - (((iu2sn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldu2).max(1),
                        (((u2.len() as i32 - (imin - 1 + (1 - 1) * (u2.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu2).max(1)
                            - 1)
                            / (ldu2).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((imin - 1 + (1 - 1) * (u2.get_shape()[0] as i32)).max(0) as usize)
                                .min(u2.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (m - p)))) as usize,
                        );
                        dlasr(
                            Side::Left,
                            Pivot::Variable,
                            Direct::Forward,
                            ((imax - imin) + 1),
                            (m - p),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut u2.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu2,
                        )?;
                    }
                }
            }
        }
        if wantv1t {
            if colmajor {
                {
                    let w2_ = vwin(
                        work,
                        (((iv1tcs + imin) - 1) - 1),
                        work.len() as i32 - (((iv1tcs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        work,
                        (((iv1tsn + imin) - 1) - 1),
                        work.len() as i32 - (((iv1tsn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldv1t).max(1),
                        (((v1t.len() as i32 - (imin - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv1t).max(1)
                            - 1)
                            / (ldv1t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((imin - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)).max(0) as usize)
                                .min(v1t.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (q)))) as usize,
                        );
                        dlasr(
                            Side::Left,
                            Pivot::Variable,
                            Direct::Forward,
                            ((imax - imin) + 1),
                            q,
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut v1t.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv1t,
                        )?;
                    }
                }
            } else {
                {
                    let w2_ = vwin(
                        work,
                        (((iv1tcs + imin) - 1) - 1),
                        work.len() as i32 - (((iv1tcs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        work,
                        (((iv1tsn + imin) - 1) - 1),
                        work.len() as i32 - (((iv1tsn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldv1t).max(1),
                        (((v1t.len() as i32 - (1 - 1 + (imin - 1) * (v1t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv1t).max(1)
                            - 1)
                            / (ldv1t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + (imin - 1) * (v1t.get_shape()[0] as i32)).max(0) as usize)
                                .min(v1t.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, ((imax - imin) + 1)))) as usize,
                        );
                        dlasr(
                            Side::Right,
                            Pivot::Variable,
                            Direct::Forward,
                            q,
                            ((imax - imin) + 1),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut v1t.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv1t,
                        )?;
                    }
                }
            }
        }
        if wantv2t {
            if colmajor {
                {
                    let w2_ = vwin(
                        work,
                        (((iv2tcs + imin) - 1) - 1),
                        work.len() as i32 - (((iv2tcs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        work,
                        (((iv2tsn + imin) - 1) - 1),
                        work.len() as i32 - (((iv2tsn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldv2t).max(1),
                        (((v2t.len() as i32 - (imin - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv2t).max(1)
                            - 1)
                            / (ldv2t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((imin - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)).max(0) as usize)
                                .min(v2t.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (m - q)))) as usize,
                        );
                        dlasr(
                            Side::Left,
                            Pivot::Variable,
                            Direct::Forward,
                            ((imax - imin) + 1),
                            (m - q),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut v2t.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv2t,
                        )?;
                    }
                }
            } else {
                {
                    let w2_ = vwin(
                        work,
                        (((iv2tcs + imin) - 1) - 1),
                        work.len() as i32 - (((iv2tcs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        work,
                        (((iv2tsn + imin) - 1) - 1),
                        work.len() as i32 - (((iv2tsn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldv2t).max(1),
                        (((v2t.len() as i32 - (1 - 1 + (imin - 1) * (v2t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv2t).max(1)
                            - 1)
                            / (ldv2t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + (imin - 1) * (v2t.get_shape()[0] as i32)).max(0) as usize)
                                .min(v2t.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, ((imax - imin) + 1)))) as usize,
                        );
                        dlasr(
                            Side::Right,
                            Pivot::Variable,
                            Direct::Forward,
                            (m - q),
                            ((imax - imin) + 1),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut v2t.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv2t,
                        )?;
                    }
                }
            }
        }
        if ((b11e[(imax - 1)] + b21e[(imax - 1)]) > fr(0)) {
            b11d[imax] = -(b11d[imax]);
            b21d[imax] = -(b21d[imax]);
            if wantv1t {
                if colmajor {
                    {
                        let ow2_ = (imax - 1 + (1 - 1) * (v1t.get_shape()[0] as i32));

                        dscal(q, lit(-1.0), &mut wview(v1t.get_data_mut(), ow2_), ldv1t);
                    }
                } else {
                    {
                        let ow2_ = (1 - 1 + (imax - 1) * (v1t.get_shape()[0] as i32));

                        dscal(q, lit(-1.0), &mut wview(v1t.get_data_mut(), ow2_), 1);
                    }
                }
            }
        }
        x1 =
            (((phi[(imax - 1)]).cos() * b11d[imax]) + ((phi[(imax - 1)]).sin() * b12e[(imax - 1)]));
        y1 =
            (((phi[(imax - 1)]).cos() * b21d[imax]) + ((phi[(imax - 1)]).sin() * b22e[(imax - 1)]));
        theta[imax] = ((y1).abs()).atan2((x1).abs());
        if ((b11d[imax] + b12e[(imax - 1)]) < fr(0)) {
            b12d[imax] = -(b12d[imax]);
            if wantu1 {
                if colmajor {
                    {
                        let ow2_ = (1 - 1 + (imax - 1) * (u1.get_shape()[0] as i32));

                        dscal(p, lit(-1.0), &mut wview(u1.get_data_mut(), ow2_), 1);
                    }
                } else {
                    {
                        let ow2_ = (imax - 1 + (1 - 1) * (u1.get_shape()[0] as i32));

                        dscal(p, lit(-1.0), &mut wview(u1.get_data_mut(), ow2_), ldu1);
                    }
                }
            }
        }
        if ((b21d[imax] + b22e[(imax - 1)]) > fr(0)) {
            b22d[imax] = -(b22d[imax]);
            if wantu2 {
                if colmajor {
                    {
                        let ow2_ = (1 - 1 + (imax - 1) * (u2.get_shape()[0] as i32));

                        dscal((m - p), lit(-1.0), &mut wview(u2.get_data_mut(), ow2_), 1);
                    }
                } else {
                    {
                        let ow2_ = (imax - 1 + (1 - 1) * (u2.get_shape()[0] as i32));

                        dscal(
                            (m - p),
                            lit(-1.0),
                            &mut wview(u2.get_data_mut(), ow2_),
                            ldu2,
                        );
                    }
                }
            }
        }
        if ((b12d[imax] + b22d[imax]) < fr(0)) && wantv2t {
            if colmajor {
                {
                    let ow2_ = (imax - 1 + (1 - 1) * (v2t.get_shape()[0] as i32));

                    dscal(
                        (m - q),
                        lit(-1.0),
                        &mut wview(v2t.get_data_mut(), ow2_),
                        ldv2t,
                    );
                }
            } else {
                {
                    let ow2_ = (1 - 1 + (imax - 1) * (v2t.get_shape()[0] as i32));

                    dscal((m - q), lit(-1.0), &mut wview(v2t.get_data_mut(), ow2_), 1);
                }
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (imin, imax, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (theta[i] < thresh) {
                    theta[i] = zero;
                } else if (theta[i] > (lit(1.5707963267948966) - thresh)) {
                    theta[i] = lit(1.5707963267948966);
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (imin, (imax - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (phi[i] < thresh) {
                    phi[i] = zero;
                } else if (phi[i] > (lit(1.5707963267948966) - thresh)) {
                    phi[i] = lit(1.5707963267948966);
                }
                i += st_;
            }
        }
        if (imax > 1) {
            while (phi[(imax - 1)] == zero) {
                imax -= 1;
                if (imax <= 1) {
                    break;
                }
            }
        }
        if (imin > (imax - 1)) {
            imin = (imax - 1);
        }
        if (imin > 1) {
            while (phi[(imin - 1)] != zero) {
                imin -= 1;
                if (imin <= 1) {
                    break;
                }
            }
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            mini = i;
            thetamin = theta[i];
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), q, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    if (theta[j] < thetamin) {
                        mini = j;
                        thetamin = theta[j];
                    }
                    j += st_;
                }
            }
            if (mini != i) {
                theta[mini] = theta[i];
                theta[i] = thetamin;
                if colmajor {
                    if wantu1 {
                        {
                            let ow2_ = (1 - 1 + (i - 1) * (u1.get_shape()[0] as i32));
                            let ow4_ = (1 - 1 + (mini - 1) * (u1.get_shape()[0] as i32));
                            let [pw2_, pw4_] = split_windows(u1.get_data_mut(), [ow2_, ow4_]);

                            dswap(p, &mut wview(pw2_, 0), 1, &mut wview(pw4_, 0), 1);
                        }
                    }
                    if wantu2 {
                        {
                            let ow2_ = (1 - 1 + (i - 1) * (u2.get_shape()[0] as i32));
                            let ow4_ = (1 - 1 + (mini - 1) * (u2.get_shape()[0] as i32));
                            let [pw2_, pw4_] = split_windows(u2.get_data_mut(), [ow2_, ow4_]);

                            dswap((m - p), &mut wview(pw2_, 0), 1, &mut wview(pw4_, 0), 1);
                        }
                    }
                    if wantv1t {
                        {
                            let w2_n = (1 + (((q) - 1) * i32::abs(ldv1t))).max(1);
                            let mut w2_ = swin(
                                v1t,
                                (i - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)),
                                q,
                                ldv1t,
                            );
                            let w2_o = w2_.clone();
                            let w4_n = (1 + (((q) - 1) * i32::abs(ldv1t))).max(1);
                            let mut w4_ = swin(
                                v1t,
                                (mini - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)),
                                q,
                                ldv1t,
                            );
                            let w4_o = w4_.clone();
                            dswap(
                                q,
                                &mut w2_,
                                i32::signum(ldv1t),
                                &mut w4_,
                                i32::signum(ldv1t),
                            );
                            sput_(
                                v1t,
                                (i - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)),
                                q,
                                ldv1t,
                                &w2_,
                                &w2_o,
                            );
                            sput_(
                                v1t,
                                (mini - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)),
                                q,
                                ldv1t,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                    if wantv2t {
                        {
                            let w2_n = (1 + (((m - q) - 1) * i32::abs(ldv2t))).max(1);
                            let mut w2_ = swin(
                                v2t,
                                (i - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)),
                                (m - q),
                                ldv2t,
                            );
                            let w2_o = w2_.clone();
                            let w4_n = (1 + (((m - q) - 1) * i32::abs(ldv2t))).max(1);
                            let mut w4_ = swin(
                                v2t,
                                (mini - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)),
                                (m - q),
                                ldv2t,
                            );
                            let w4_o = w4_.clone();
                            dswap(
                                (m - q),
                                &mut w2_,
                                i32::signum(ldv2t),
                                &mut w4_,
                                i32::signum(ldv2t),
                            );
                            sput_(
                                v2t,
                                (i - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)),
                                (m - q),
                                ldv2t,
                                &w2_,
                                &w2_o,
                            );
                            sput_(
                                v2t,
                                (mini - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)),
                                (m - q),
                                ldv2t,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                } else {
                    if wantu1 {
                        {
                            let w2_n = (1 + (((p) - 1) * i32::abs(ldu1))).max(1);
                            let mut w2_ =
                                swin(u1, (i - 1 + (1 - 1) * (u1.get_shape()[0] as i32)), p, ldu1);
                            let w2_o = w2_.clone();
                            let w4_n = (1 + (((p) - 1) * i32::abs(ldu1))).max(1);
                            let mut w4_ = swin(
                                u1,
                                (mini - 1 + (1 - 1) * (u1.get_shape()[0] as i32)),
                                p,
                                ldu1,
                            );
                            let w4_o = w4_.clone();
                            dswap(p, &mut w2_, i32::signum(ldu1), &mut w4_, i32::signum(ldu1));
                            sput_(
                                u1,
                                (i - 1 + (1 - 1) * (u1.get_shape()[0] as i32)),
                                p,
                                ldu1,
                                &w2_,
                                &w2_o,
                            );
                            sput_(
                                u1,
                                (mini - 1 + (1 - 1) * (u1.get_shape()[0] as i32)),
                                p,
                                ldu1,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                    if wantu2 {
                        {
                            let w2_n = (1 + (((m - p) - 1) * i32::abs(ldu2))).max(1);
                            let mut w2_ = swin(
                                u2,
                                (i - 1 + (1 - 1) * (u2.get_shape()[0] as i32)),
                                (m - p),
                                ldu2,
                            );
                            let w2_o = w2_.clone();
                            let w4_n = (1 + (((m - p) - 1) * i32::abs(ldu2))).max(1);
                            let mut w4_ = swin(
                                u2,
                                (mini - 1 + (1 - 1) * (u2.get_shape()[0] as i32)),
                                (m - p),
                                ldu2,
                            );
                            let w4_o = w4_.clone();
                            dswap(
                                (m - p),
                                &mut w2_,
                                i32::signum(ldu2),
                                &mut w4_,
                                i32::signum(ldu2),
                            );
                            sput_(
                                u2,
                                (i - 1 + (1 - 1) * (u2.get_shape()[0] as i32)),
                                (m - p),
                                ldu2,
                                &w2_,
                                &w2_o,
                            );
                            sput_(
                                u2,
                                (mini - 1 + (1 - 1) * (u2.get_shape()[0] as i32)),
                                (m - p),
                                ldu2,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                    if wantv1t {
                        {
                            let ow2_ = (1 - 1 + (i - 1) * (v1t.get_shape()[0] as i32));
                            let ow4_ = (1 - 1 + (mini - 1) * (v1t.get_shape()[0] as i32));
                            let [pw2_, pw4_] = split_windows(v1t.get_data_mut(), [ow2_, ow4_]);

                            dswap(q, &mut wview(pw2_, 0), 1, &mut wview(pw4_, 0), 1);
                        }
                    }
                    if wantv2t {
                        {
                            let ow2_ = (1 - 1 + (i - 1) * (v2t.get_shape()[0] as i32));
                            let ow4_ = (1 - 1 + (mini - 1) * (v2t.get_shape()[0] as i32));
                            let [pw2_, pw4_] = split_windows(v2t.get_data_mut(), [ow2_, ow4_]);

                            dswap((m - q), &mut wview(pw2_, 0), 1, &mut wview(pw4_, 0), 1);
                        }
                    }
                }
            }
            i += st_;
        }
    }
    {
        return Ok(toi(work[1_i32].real_part()));
    }

    Ok(toi(work[1_i32].real_part()))
}

/// Real Double Precision implementation of `dbbcsd`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn dbbcsd(
    jobu1: bool,
    jobu2: bool,
    jobv1t: bool,
    jobv2t: bool,
    trans: Trans,
    m: i32,
    p: i32,
    q: i32,
    mut theta: &mut Fa<f64>,
    mut phi: &mut Fa<f64>,
    mut u1: &mut Fa<f64>,
    ldu1: i32,
    mut u2: &mut Fa<f64>,
    ldu2: i32,
    mut v1t: &mut Fa<f64>,
    ldv1t: i32,
    mut v2t: &mut Fa<f64>,
    ldv2t: i32,
    mut b11d: &mut Fa<f64>,
    mut b11e: &mut Fa<f64>,
    mut b12d: &mut Fa<f64>,
    mut b12e: &mut Fa<f64>,
    mut b21d: &mut Fa<f64>,
    mut b21e: &mut Fa<f64>,
    mut b22d: &mut Fa<f64>,
    mut b22e: &mut Fa<f64>,
    mut work: &mut Fa<f64>,
) -> Result<i32> {
    let cap_: i32 = 4 * (m).max(0) + 64;
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut colmajor: bool = false;
    let mut lquery: bool = false;
    let mut restart11: bool = false;
    let mut restart12: bool = false;
    let mut restart21: bool = false;
    let mut restart22: bool = false;
    let mut wantu1: bool = false;
    let mut wantu2: bool = false;
    let mut wantv1t: bool = false;
    let mut wantv2t: bool = false;
    let mut i: i32 = 0;
    let mut imin: i32 = 0;
    let mut imax: i32 = 0;
    let mut iter: i32 = 0;
    let mut iu1cs: i32 = 0;
    let mut iu1sn: i32 = 0;
    let mut iu2cs: i32 = 0;
    let mut iu2sn: i32 = 0;
    let mut iv1tcs: i32 = 0;
    let mut iv1tsn: i32 = 0;
    let mut iv2tcs: i32 = 0;
    let mut iv2tsn: i32 = 0;
    let mut j: i32 = 0;
    let mut lworkmin: i32 = 0;
    let mut lworkopt: i32 = 0;
    let mut maxit: i32 = 0;
    let mut mini: i32 = 0;
    let mut b11bulge: f64 = zero;
    let mut b12bulge: f64 = zero;
    let mut b21bulge: f64 = zero;
    let mut b22bulge: f64 = zero;
    let mut dummy: f64 = zero;
    let mut eps: f64 = zero;
    let mut mu: f64 = zero;
    let mut nu: f64 = zero;
    let mut r_: f64 = zero;
    let mut sigma11: f64 = zero;
    let mut sigma21: f64 = zero;
    let mut temp: f64 = zero;
    let mut thetamax: f64 = zero;
    let mut thetamin: f64 = zero;
    let mut thresh: f64 = zero;
    let mut tol: f64 = zero;
    let mut tolmul: f64 = zero;
    let mut unfl: f64 = zero;
    let mut x1: f64 = zero;
    let mut x2: f64 = zero;
    let mut y1: f64 = zero;
    let mut y2: f64 = zero;
    lwork = work.len() as i32;
    info = 0;
    lquery = (lwork == -(1));
    wantu1 = jobu1;
    wantu2 = jobu2;
    wantv1t = jobv1t;
    wantv2t = jobv2t;
    colmajor = !(trans == Trans::Transpose);
    if (m < 0) {
        info = -(6);
    } else if ((p < 0) || (p > m)) {
        info = -(7);
    } else if ((q < 0) || (q > m)) {
        info = -(8);
    } else if (((q > p) || (q > (m - p))) || (q > (m - q))) {
        info = -(8);
    } else if (wantu1 && (ldu1 < p)) {
        info = -(12);
    } else if (wantu2 && (ldu2 < (m - p))) {
        info = -(14);
    } else if (wantv1t && (ldv1t < q)) {
        info = -(16);
    } else if (wantv2t && (ldv2t < (m - q))) {
        info = -(18);
    }
    if ((info == 0) && (q == 0)) {
        lworkmin = 1;
        work[1_i32] = fr(lworkmin);
        {
            return Ok(info);
        }
    }
    if (info == 0) {
        iu1cs = 1;
        iu1sn = (iu1cs + q);
        iu2cs = (iu1sn + q);
        iu2sn = (iu2cs + q);
        iv1tcs = (iu2sn + q);
        iv1tsn = (iv1tcs + q);
        iv2tcs = (iv1tsn + q);
        iv2tsn = (iv2tcs + q);
        lworkopt = ((iv2tsn + q) - 1);
        lworkmin = lworkopt;
        work[1_i32] = fr(lworkopt);
        if ((lwork < lworkmin) && !(lquery)) {
            info = -(28);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(info);
        }
    } else if lquery {
        {
            return Ok(info);
        }
    }
    eps = dlamch(MachineParam::Eps);
    unfl = dlamch(MachineParam::SafeMin);
    tolmul = fmax(lit(10.0), fmin(lit(100.0), (eps).powf(lit(-0.125))));
    tol = (tolmul * eps);
    thresh = fmax(tol, (fr((6 * q) * q) * unfl));
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (theta[i] < thresh) {
                theta[i] = zero;
            } else if (theta[i] > (lit(1.5707963267948966) - thresh)) {
                theta[i] = lit(1.5707963267948966);
            }
            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (q - 1), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (phi[i] < thresh) {
                phi[i] = zero;
            } else if (phi[i] > (lit(1.5707963267948966) - thresh)) {
                phi[i] = lit(1.5707963267948966);
            }
            i += st_;
        }
    }
    imax = q;
    while (imax > 1) {
        if (phi[(imax - 1)] != zero) {
            break;
        }
        imax -= 1;
    }
    imin = (imax - 1);
    if (imin > 1) {
        while (phi[(imin - 1)] != zero) {
            imin -= 1;
            if (imin <= 1) {
                break;
            }
        }
    }
    maxit = ((6 * q) * q);
    iter = 0;
    while (imax > 1) {
        b11d[imin] = (theta[imin]).cos();
        b21d[imin] = -((theta[imin]).sin());
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (imin, (imax - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                b11e[i] = -((theta[i]).sin() * (phi[i]).sin());
                b11d[(i + 1)] = ((theta[(i + 1)]).cos() * (phi[i]).cos());
                b12d[i] = ((theta[i]).sin() * (phi[i]).cos());
                b12e[i] = ((theta[(i + 1)]).cos() * (phi[i]).sin());
                b21e[i] = -((theta[i]).cos() * (phi[i]).sin());
                b21d[(i + 1)] = -((theta[(i + 1)]).sin() * (phi[i]).cos());
                b22d[i] = ((theta[i]).cos() * (phi[i]).cos());
                b22e[i] = -((theta[(i + 1)]).sin() * (phi[i]).sin());
                i += st_;
            }
        }
        b12d[imax] = (theta[imax]).sin();
        b22d[imax] = (theta[imax]).cos();
        if (iter > maxit) {
            info = 0;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    if (phi[i] != zero) {
                        info += 1;
                    }
                    i += st_;
                }
            }
            {
                return Ok(info);
            }
        }
        iter = ((iter + imax) - imin);
        thetamax = theta[imin];
        thetamin = theta[imin];
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((imin + 1), imax, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (theta[i] > thetamax) {
                    thetamax = theta[i];
                }
                if (theta[i] < thetamin) {
                    thetamin = theta[i];
                }
                i += st_;
            }
        }
        if (thetamax > (lit(1.5707963267948966) - thresh)) {
            mu = zero;
            nu = one;
        } else if (thetamin < thresh) {
            mu = one;
            nu = zero;
        } else {
            {
                dlas2(
                    b11d[(imax - 1)],
                    b11e[(imax - 1)],
                    b11d[imax],
                    &mut sigma11,
                    &mut dummy,
                );
            }
            {
                dlas2(
                    b21d[(imax - 1)],
                    b21e[(imax - 1)],
                    b21d[imax],
                    &mut sigma21,
                    &mut dummy,
                );
            }
            if (sigma11 <= sigma21) {
                mu = sigma11;
                nu = (one - (mu * mu)).sqrt();
                if (mu < thresh) {
                    mu = zero;
                    nu = one;
                }
            } else {
                nu = sigma21;
                mu = (one - (nu * nu)).sqrt();
                if (nu < thresh) {
                    mu = one;
                    nu = zero;
                }
            }
        }
        if (mu <= nu) {
            {
                let mut t1_ = work[((iv1tcs + imin) - 1)];
                let mut t2_ = work[((iv1tsn + imin) - 1)];
                dlartgs(b11d[imin], b11e[imin], mu, &mut t1_, &mut t2_);
                work[((iv1tcs + imin) - 1)] = t1_;
                work[((iv1tsn + imin) - 1)] = t2_;
            }
        } else {
            {
                let mut t1_ = work[((iv1tcs + imin) - 1)];
                let mut t2_ = work[((iv1tsn + imin) - 1)];
                dlartgs(b21d[imin], b21e[imin], nu, &mut t1_, &mut t2_);
                work[((iv1tcs + imin) - 1)] = t1_;
                work[((iv1tsn + imin) - 1)] = t2_;
            }
        }
        temp = ((work[((iv1tcs + imin) - 1)] * b11d[imin])
            + (work[((iv1tsn + imin) - 1)] * b11e[imin]));
        b11e[imin] = ((work[((iv1tcs + imin) - 1)] * b11e[imin])
            - (work[((iv1tsn + imin) - 1)] * b11d[imin]));
        b11d[imin] = temp;
        b11bulge = (work[((iv1tsn + imin) - 1)] * b11d[(imin + 1)]);
        b11d[(imin + 1)] *= work[((iv1tcs + imin) - 1)];
        temp = ((work[((iv1tcs + imin) - 1)] * b21d[imin])
            + (work[((iv1tsn + imin) - 1)] * b21e[imin]));
        b21e[imin] = ((work[((iv1tcs + imin) - 1)] * b21e[imin])
            - (work[((iv1tsn + imin) - 1)] * b21d[imin]));
        b21d[imin] = temp;
        b21bulge = (work[((iv1tsn + imin) - 1)] * b21d[(imin + 1)]);
        b21d[(imin + 1)] *= work[((iv1tcs + imin) - 1)];
        theta[imin] = (((b21d[imin] * b21d[imin]) + (b21bulge * b21bulge)).sqrt())
            .atan2(((b11d[imin] * b11d[imin]) + (b11bulge * b11bulge)).sqrt());
        if (((b11d[imin] * b11d[imin]) + (b11bulge * b11bulge))
            > ((thresh * fmax(fmax((b11d[imin]).abs(), (b11d[(imin + 1)]).abs()), unfl))
                * (thresh * fmax(fmax((b11d[imin]).abs(), (b11d[(imin + 1)]).abs()), unfl))))
        {
            {
                let mut t1_ = work[((iu1sn + imin) - 1)];
                let mut t2_ = work[((iu1cs + imin) - 1)];
                dlartgp(b11bulge, b11d[imin], &mut t1_, &mut t2_, &mut r_);
                work[((iu1sn + imin) - 1)] = t1_;
                work[((iu1cs + imin) - 1)] = t2_;
            }
        } else if (mu <= nu) {
            {
                let mut t1_ = work[((iu1cs + imin) - 1)];
                let mut t2_ = work[((iu1sn + imin) - 1)];
                dlartgs(b11e[imin], b11d[(imin + 1)], mu, &mut t1_, &mut t2_);
                work[((iu1cs + imin) - 1)] = t1_;
                work[((iu1sn + imin) - 1)] = t2_;
            }
        } else {
            {
                let mut t1_ = work[((iu1cs + imin) - 1)];
                let mut t2_ = work[((iu1sn + imin) - 1)];
                dlartgs(b12d[imin], b12e[imin], nu, &mut t1_, &mut t2_);
                work[((iu1cs + imin) - 1)] = t1_;
                work[((iu1sn + imin) - 1)] = t2_;
            }
        }
        if (((b21d[imin] * b21d[imin]) + (b21bulge * b21bulge))
            > ((thresh * fmax(fmax((b21d[imin]).abs(), (b21d[(imin + 1)]).abs()), unfl))
                * (thresh * fmax(fmax((b21d[imin]).abs(), (b21d[(imin + 1)]).abs()), unfl))))
        {
            {
                let mut t1_ = work[((iu2sn + imin) - 1)];
                let mut t2_ = work[((iu2cs + imin) - 1)];
                dlartgp(b21bulge, b21d[imin], &mut t1_, &mut t2_, &mut r_);
                work[((iu2sn + imin) - 1)] = t1_;
                work[((iu2cs + imin) - 1)] = t2_;
            }
        } else if (nu < mu) {
            {
                let mut t1_ = work[((iu2cs + imin) - 1)];
                let mut t2_ = work[((iu2sn + imin) - 1)];
                dlartgs(b21e[imin], b21d[(imin + 1)], nu, &mut t1_, &mut t2_);
                work[((iu2cs + imin) - 1)] = t1_;
                work[((iu2sn + imin) - 1)] = t2_;
            }
        } else {
            {
                let mut t1_ = work[((iu2cs + imin) - 1)];
                let mut t2_ = work[((iu2sn + imin) - 1)];
                dlartgs(b22d[imin], b22e[imin], mu, &mut t1_, &mut t2_);
                work[((iu2cs + imin) - 1)] = t1_;
                work[((iu2sn + imin) - 1)] = t2_;
            }
        }
        work[((iu2cs + imin) - 1)] = -(work[((iu2cs + imin) - 1)]);
        work[((iu2sn + imin) - 1)] = -(work[((iu2sn + imin) - 1)]);
        temp = ((work[((iu1cs + imin) - 1)] * b11e[imin])
            + (work[((iu1sn + imin) - 1)] * b11d[(imin + 1)]));
        b11d[(imin + 1)] = ((work[((iu1cs + imin) - 1)] * b11d[(imin + 1)])
            - (work[((iu1sn + imin) - 1)] * b11e[imin]));
        b11e[imin] = temp;
        if (imax > (imin + 1)) {
            b11bulge = (work[((iu1sn + imin) - 1)] * b11e[(imin + 1)]);
            b11e[(imin + 1)] *= work[((iu1cs + imin) - 1)];
        }
        temp =
            ((work[((iu1cs + imin) - 1)] * b12d[imin]) + (work[((iu1sn + imin) - 1)] * b12e[imin]));
        b12e[imin] =
            ((work[((iu1cs + imin) - 1)] * b12e[imin]) - (work[((iu1sn + imin) - 1)] * b12d[imin]));
        b12d[imin] = temp;
        b12bulge = (work[((iu1sn + imin) - 1)] * b12d[(imin + 1)]);
        b12d[(imin + 1)] *= work[((iu1cs + imin) - 1)];
        temp = ((work[((iu2cs + imin) - 1)] * b21e[imin])
            + (work[((iu2sn + imin) - 1)] * b21d[(imin + 1)]));
        b21d[(imin + 1)] = ((work[((iu2cs + imin) - 1)] * b21d[(imin + 1)])
            - (work[((iu2sn + imin) - 1)] * b21e[imin]));
        b21e[imin] = temp;
        if (imax > (imin + 1)) {
            b21bulge = (work[((iu2sn + imin) - 1)] * b21e[(imin + 1)]);
            b21e[(imin + 1)] *= work[((iu2cs + imin) - 1)];
        }
        temp =
            ((work[((iu2cs + imin) - 1)] * b22d[imin]) + (work[((iu2sn + imin) - 1)] * b22e[imin]));
        b22e[imin] =
            ((work[((iu2cs + imin) - 1)] * b22e[imin]) - (work[((iu2sn + imin) - 1)] * b22d[imin]));
        b22d[imin] = temp;
        b22bulge = (work[((iu2sn + imin) - 1)] * b22d[(imin + 1)]);
        b22d[(imin + 1)] *= work[((iu2cs + imin) - 1)];
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((imin + 1), (imax - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                x1 = (((theta[(i - 1)]).sin() * b11e[(i - 1)])
                    + ((theta[(i - 1)]).cos() * b21e[(i - 1)]));
                x2 = (((theta[(i - 1)]).sin() * b11bulge) + ((theta[(i - 1)]).cos() * b21bulge));
                y1 = (((theta[(i - 1)]).sin() * b12d[(i - 1)])
                    + ((theta[(i - 1)]).cos() * b22d[(i - 1)]));
                y2 = (((theta[(i - 1)]).sin() * b12bulge) + ((theta[(i - 1)]).cos() * b22bulge));
                phi[(i - 1)] =
                    (((x1 * x1) + (x2 * x2)).sqrt()).atan2(((y1 * y1) + (y2 * y2)).sqrt());
                restart11 = (((b11e[(i - 1)] * b11e[(i - 1)]) + (b11bulge * b11bulge))
                    <= ((thresh * fmax(fmax((b11d[(i - 1)]).abs(), (b11d[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b11d[(i - 1)]).abs(), (b11d[i]).abs()), unfl))));
                restart21 = (((b21e[(i - 1)] * b21e[(i - 1)]) + (b21bulge * b21bulge))
                    <= ((thresh * fmax(fmax((b21d[(i - 1)]).abs(), (b21d[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b21d[(i - 1)]).abs(), (b21d[i]).abs()), unfl))));
                restart12 = (((b12d[(i - 1)] * b12d[(i - 1)]) + (b12bulge * b12bulge))
                    <= ((thresh * fmax(fmax((b12e[(i - 1)]).abs(), (b12d[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b12e[(i - 1)]).abs(), (b12d[i]).abs()), unfl))));
                restart22 = (((b22d[(i - 1)] * b22d[(i - 1)]) + (b22bulge * b22bulge))
                    <= ((thresh * fmax(fmax((b22e[(i - 1)]).abs(), (b22d[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b22e[(i - 1)]).abs(), (b22d[i]).abs()), unfl))));
                if (!(restart11) && !(restart21)) {
                    {
                        let mut t1_ = work[((iv1tsn + i) - 1)];
                        let mut t2_ = work[((iv1tcs + i) - 1)];
                        dlartgp(x2, x1, &mut t1_, &mut t2_, &mut r_);
                        work[((iv1tsn + i) - 1)] = t1_;
                        work[((iv1tcs + i) - 1)] = t2_;
                    }
                } else if (!(restart11) && restart21) {
                    {
                        let mut t1_ = work[((iv1tsn + i) - 1)];
                        let mut t2_ = work[((iv1tcs + i) - 1)];
                        dlartgp(b11bulge, b11e[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        work[((iv1tsn + i) - 1)] = t1_;
                        work[((iv1tcs + i) - 1)] = t2_;
                    }
                } else if (restart11 && !(restart21)) {
                    {
                        let mut t1_ = work[((iv1tsn + i) - 1)];
                        let mut t2_ = work[((iv1tcs + i) - 1)];
                        dlartgp(b21bulge, b21e[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        work[((iv1tsn + i) - 1)] = t1_;
                        work[((iv1tcs + i) - 1)] = t2_;
                    }
                } else if (mu <= nu) {
                    {
                        let mut t1_ = work[((iv1tcs + i) - 1)];
                        let mut t2_ = work[((iv1tsn + i) - 1)];
                        dlartgs(b11d[i], b11e[i], mu, &mut t1_, &mut t2_);
                        work[((iv1tcs + i) - 1)] = t1_;
                        work[((iv1tsn + i) - 1)] = t2_;
                    }
                } else {
                    {
                        let mut t1_ = work[((iv1tcs + i) - 1)];
                        let mut t2_ = work[((iv1tsn + i) - 1)];
                        dlartgs(b21d[i], b21e[i], nu, &mut t1_, &mut t2_);
                        work[((iv1tcs + i) - 1)] = t1_;
                        work[((iv1tsn + i) - 1)] = t2_;
                    }
                }
                work[((iv1tcs + i) - 1)] = -(work[((iv1tcs + i) - 1)]);
                work[((iv1tsn + i) - 1)] = -(work[((iv1tsn + i) - 1)]);
                if (!(restart12) && !(restart22)) {
                    {
                        let mut t1_ = work[(((iv2tsn + i) - 1) - 1)];
                        let mut t2_ = work[(((iv2tcs + i) - 1) - 1)];
                        dlartgp(y2, y1, &mut t1_, &mut t2_, &mut r_);
                        work[(((iv2tsn + i) - 1) - 1)] = t1_;
                        work[(((iv2tcs + i) - 1) - 1)] = t2_;
                    }
                } else if (!(restart12) && restart22) {
                    {
                        let mut t1_ = work[(((iv2tsn + i) - 1) - 1)];
                        let mut t2_ = work[(((iv2tcs + i) - 1) - 1)];
                        dlartgp(b12bulge, b12d[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        work[(((iv2tsn + i) - 1) - 1)] = t1_;
                        work[(((iv2tcs + i) - 1) - 1)] = t2_;
                    }
                } else if (restart12 && !(restart22)) {
                    {
                        let mut t1_ = work[(((iv2tsn + i) - 1) - 1)];
                        let mut t2_ = work[(((iv2tcs + i) - 1) - 1)];
                        dlartgp(b22bulge, b22d[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        work[(((iv2tsn + i) - 1) - 1)] = t1_;
                        work[(((iv2tcs + i) - 1) - 1)] = t2_;
                    }
                } else if (nu < mu) {
                    {
                        let mut t1_ = work[(((iv2tcs + i) - 1) - 1)];
                        let mut t2_ = work[(((iv2tsn + i) - 1) - 1)];
                        dlartgs(b12e[(i - 1)], b12d[i], nu, &mut t1_, &mut t2_);
                        work[(((iv2tcs + i) - 1) - 1)] = t1_;
                        work[(((iv2tsn + i) - 1) - 1)] = t2_;
                    }
                } else {
                    {
                        let mut t1_ = work[(((iv2tcs + i) - 1) - 1)];
                        let mut t2_ = work[(((iv2tsn + i) - 1) - 1)];
                        dlartgs(b22e[(i - 1)], b22d[i], mu, &mut t1_, &mut t2_);
                        work[(((iv2tcs + i) - 1) - 1)] = t1_;
                        work[(((iv2tsn + i) - 1) - 1)] = t2_;
                    }
                }
                temp =
                    ((work[((iv1tcs + i) - 1)] * b11d[i]) + (work[((iv1tsn + i) - 1)] * b11e[i]));
                b11e[i] =
                    ((work[((iv1tcs + i) - 1)] * b11e[i]) - (work[((iv1tsn + i) - 1)] * b11d[i]));
                b11d[i] = temp;
                b11bulge = (work[((iv1tsn + i) - 1)] * b11d[(i + 1)]);
                b11d[(i + 1)] *= work[((iv1tcs + i) - 1)];
                temp =
                    ((work[((iv1tcs + i) - 1)] * b21d[i]) + (work[((iv1tsn + i) - 1)] * b21e[i]));
                b21e[i] =
                    ((work[((iv1tcs + i) - 1)] * b21e[i]) - (work[((iv1tsn + i) - 1)] * b21d[i]));
                b21d[i] = temp;
                b21bulge = (work[((iv1tsn + i) - 1)] * b21d[(i + 1)]);
                b21d[(i + 1)] *= work[((iv1tcs + i) - 1)];
                temp = ((work[(((iv2tcs + i) - 1) - 1)] * b12e[(i - 1)])
                    + (work[(((iv2tsn + i) - 1) - 1)] * b12d[i]));
                b12d[i] = ((work[(((iv2tcs + i) - 1) - 1)] * b12d[i])
                    - (work[(((iv2tsn + i) - 1) - 1)] * b12e[(i - 1)]));
                b12e[(i - 1)] = temp;
                b12bulge = (work[(((iv2tsn + i) - 1) - 1)] * b12e[i]);
                b12e[i] *= work[(((iv2tcs + i) - 1) - 1)];
                temp = ((work[(((iv2tcs + i) - 1) - 1)] * b22e[(i - 1)])
                    + (work[(((iv2tsn + i) - 1) - 1)] * b22d[i]));
                b22d[i] = ((work[(((iv2tcs + i) - 1) - 1)] * b22d[i])
                    - (work[(((iv2tsn + i) - 1) - 1)] * b22e[(i - 1)]));
                b22e[(i - 1)] = temp;
                b22bulge = (work[(((iv2tsn + i) - 1) - 1)] * b22e[i]);
                b22e[i] *= work[(((iv2tcs + i) - 1) - 1)];
                x1 = (((phi[(i - 1)]).cos() * b11d[i]) + ((phi[(i - 1)]).sin() * b12e[(i - 1)]));
                x2 = (((phi[(i - 1)]).cos() * b11bulge) + ((phi[(i - 1)]).sin() * b12bulge));
                y1 = (((phi[(i - 1)]).cos() * b21d[i]) + ((phi[(i - 1)]).sin() * b22e[(i - 1)]));
                y2 = (((phi[(i - 1)]).cos() * b21bulge) + ((phi[(i - 1)]).sin() * b22bulge));
                theta[i] = (((y1 * y1) + (y2 * y2)).sqrt()).atan2(((x1 * x1) + (x2 * x2)).sqrt());
                restart11 = (((b11d[i] * b11d[i]) + (b11bulge * b11bulge))
                    <= ((thresh * fmax(fmax((b11e[i]).abs(), (b11d[(i + 1)]).abs()), unfl))
                        * (thresh * fmax(fmax((b11e[i]).abs(), (b11d[(i + 1)]).abs()), unfl))));
                restart12 = (((b12e[(i - 1)] * b12e[(i - 1)]) + (b12bulge * b12bulge))
                    <= ((thresh * fmax(fmax((b12d[i]).abs(), (b12e[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b12d[i]).abs(), (b12e[i]).abs()), unfl))));
                restart21 = (((b21d[i] * b21d[i]) + (b21bulge * b21bulge))
                    <= ((thresh * fmax(fmax((b21e[i]).abs(), (b21d[(i + 1)]).abs()), unfl))
                        * (thresh * fmax(fmax((b21e[i]).abs(), (b21d[(i + 1)]).abs()), unfl))));
                restart22 = (((b22e[(i - 1)] * b22e[(i - 1)]) + (b22bulge * b22bulge))
                    <= ((thresh * fmax(fmax((b22d[i]).abs(), (b22e[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b22d[i]).abs(), (b22e[i]).abs()), unfl))));
                if (!(restart11) && !(restart12)) {
                    {
                        let mut t1_ = work[((iu1sn + i) - 1)];
                        let mut t2_ = work[((iu1cs + i) - 1)];
                        dlartgp(x2, x1, &mut t1_, &mut t2_, &mut r_);
                        work[((iu1sn + i) - 1)] = t1_;
                        work[((iu1cs + i) - 1)] = t2_;
                    }
                } else if (!(restart11) && restart12) {
                    {
                        let mut t1_ = work[((iu1sn + i) - 1)];
                        let mut t2_ = work[((iu1cs + i) - 1)];
                        dlartgp(b11bulge, b11d[i], &mut t1_, &mut t2_, &mut r_);
                        work[((iu1sn + i) - 1)] = t1_;
                        work[((iu1cs + i) - 1)] = t2_;
                    }
                } else if (restart11 && !(restart12)) {
                    {
                        let mut t1_ = work[((iu1sn + i) - 1)];
                        let mut t2_ = work[((iu1cs + i) - 1)];
                        dlartgp(b12bulge, b12e[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        work[((iu1sn + i) - 1)] = t1_;
                        work[((iu1cs + i) - 1)] = t2_;
                    }
                } else if (mu <= nu) {
                    {
                        let mut t1_ = work[((iu1cs + i) - 1)];
                        let mut t2_ = work[((iu1sn + i) - 1)];
                        dlartgs(b11e[i], b11d[(i + 1)], mu, &mut t1_, &mut t2_);
                        work[((iu1cs + i) - 1)] = t1_;
                        work[((iu1sn + i) - 1)] = t2_;
                    }
                } else {
                    {
                        let mut t1_ = work[((iu1cs + i) - 1)];
                        let mut t2_ = work[((iu1sn + i) - 1)];
                        dlartgs(b12d[i], b12e[i], nu, &mut t1_, &mut t2_);
                        work[((iu1cs + i) - 1)] = t1_;
                        work[((iu1sn + i) - 1)] = t2_;
                    }
                }
                if (!(restart21) && !(restart22)) {
                    {
                        let mut t1_ = work[((iu2sn + i) - 1)];
                        let mut t2_ = work[((iu2cs + i) - 1)];
                        dlartgp(y2, y1, &mut t1_, &mut t2_, &mut r_);
                        work[((iu2sn + i) - 1)] = t1_;
                        work[((iu2cs + i) - 1)] = t2_;
                    }
                } else if (!(restart21) && restart22) {
                    {
                        let mut t1_ = work[((iu2sn + i) - 1)];
                        let mut t2_ = work[((iu2cs + i) - 1)];
                        dlartgp(b21bulge, b21d[i], &mut t1_, &mut t2_, &mut r_);
                        work[((iu2sn + i) - 1)] = t1_;
                        work[((iu2cs + i) - 1)] = t2_;
                    }
                } else if (restart21 && !(restart22)) {
                    {
                        let mut t1_ = work[((iu2sn + i) - 1)];
                        let mut t2_ = work[((iu2cs + i) - 1)];
                        dlartgp(b22bulge, b22e[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        work[((iu2sn + i) - 1)] = t1_;
                        work[((iu2cs + i) - 1)] = t2_;
                    }
                } else if (nu < mu) {
                    {
                        let mut t1_ = work[((iu2cs + i) - 1)];
                        let mut t2_ = work[((iu2sn + i) - 1)];
                        dlartgs(b21e[i], b21d[(i + 1)], nu, &mut t1_, &mut t2_);
                        work[((iu2cs + i) - 1)] = t1_;
                        work[((iu2sn + i) - 1)] = t2_;
                    }
                } else {
                    {
                        let mut t1_ = work[((iu2cs + i) - 1)];
                        let mut t2_ = work[((iu2sn + i) - 1)];
                        dlartgs(b22d[i], b22e[i], mu, &mut t1_, &mut t2_);
                        work[((iu2cs + i) - 1)] = t1_;
                        work[((iu2sn + i) - 1)] = t2_;
                    }
                }
                work[((iu2cs + i) - 1)] = -(work[((iu2cs + i) - 1)]);
                work[((iu2sn + i) - 1)] = -(work[((iu2sn + i) - 1)]);
                temp = ((work[((iu1cs + i) - 1)] * b11e[i])
                    + (work[((iu1sn + i) - 1)] * b11d[(i + 1)]));
                b11d[(i + 1)] = ((work[((iu1cs + i) - 1)] * b11d[(i + 1)])
                    - (work[((iu1sn + i) - 1)] * b11e[i]));
                b11e[i] = temp;
                if (i < (imax - 1)) {
                    b11bulge = (work[((iu1sn + i) - 1)] * b11e[(i + 1)]);
                    b11e[(i + 1)] *= work[((iu1cs + i) - 1)];
                }
                temp = ((work[((iu2cs + i) - 1)] * b21e[i])
                    + (work[((iu2sn + i) - 1)] * b21d[(i + 1)]));
                b21d[(i + 1)] = ((work[((iu2cs + i) - 1)] * b21d[(i + 1)])
                    - (work[((iu2sn + i) - 1)] * b21e[i]));
                b21e[i] = temp;
                if (i < (imax - 1)) {
                    b21bulge = (work[((iu2sn + i) - 1)] * b21e[(i + 1)]);
                    b21e[(i + 1)] *= work[((iu2cs + i) - 1)];
                }
                temp = ((work[((iu1cs + i) - 1)] * b12d[i]) + (work[((iu1sn + i) - 1)] * b12e[i]));
                b12e[i] =
                    ((work[((iu1cs + i) - 1)] * b12e[i]) - (work[((iu1sn + i) - 1)] * b12d[i]));
                b12d[i] = temp;
                b12bulge = (work[((iu1sn + i) - 1)] * b12d[(i + 1)]);
                b12d[(i + 1)] *= work[((iu1cs + i) - 1)];
                temp = ((work[((iu2cs + i) - 1)] * b22d[i]) + (work[((iu2sn + i) - 1)] * b22e[i]));
                b22e[i] =
                    ((work[((iu2cs + i) - 1)] * b22e[i]) - (work[((iu2sn + i) - 1)] * b22d[i]));
                b22d[i] = temp;
                b22bulge = (work[((iu2sn + i) - 1)] * b22d[(i + 1)]);
                b22d[(i + 1)] *= work[((iu2cs + i) - 1)];
                i += st_;
            }
        }
        x1 = (((theta[(imax - 1)]).sin() * b11e[(imax - 1)])
            + ((theta[(imax - 1)]).cos() * b21e[(imax - 1)]));
        y1 = (((theta[(imax - 1)]).sin() * b12d[(imax - 1)])
            + ((theta[(imax - 1)]).cos() * b22d[(imax - 1)]));
        y2 = (((theta[(imax - 1)]).sin() * b12bulge) + ((theta[(imax - 1)]).cos() * b22bulge));
        phi[(imax - 1)] = ((x1).abs()).atan2(((y1 * y1) + (y2 * y2)).sqrt());
        restart12 = (((b12d[(imax - 1)] * b12d[(imax - 1)]) + (b12bulge * b12bulge))
            <= ((thresh * fmax((b12e[(imax - 1)]).abs(), unfl))
                * (thresh * fmax((b12e[(imax - 1)]).abs(), unfl))));
        restart22 = (((b22d[(imax - 1)] * b22d[(imax - 1)]) + (b22bulge * b22bulge))
            <= ((thresh * fmax((b22e[(imax - 1)]).abs(), unfl))
                * (thresh * fmax((b22e[(imax - 1)]).abs(), unfl))));
        if (!(restart12) && !(restart22)) {
            {
                let mut t1_ = work[(((iv2tsn + imax) - 1) - 1)];
                let mut t2_ = work[(((iv2tcs + imax) - 1) - 1)];
                dlartgp(y2, y1, &mut t1_, &mut t2_, &mut r_);
                work[(((iv2tsn + imax) - 1) - 1)] = t1_;
                work[(((iv2tcs + imax) - 1) - 1)] = t2_;
            }
        } else if (!(restart12) && restart22) {
            {
                let mut t1_ = work[(((iv2tsn + imax) - 1) - 1)];
                let mut t2_ = work[(((iv2tcs + imax) - 1) - 1)];
                dlartgp(b12bulge, b12d[(imax - 1)], &mut t1_, &mut t2_, &mut r_);
                work[(((iv2tsn + imax) - 1) - 1)] = t1_;
                work[(((iv2tcs + imax) - 1) - 1)] = t2_;
            }
        } else if (restart12 && !(restart22)) {
            {
                let mut t1_ = work[(((iv2tsn + imax) - 1) - 1)];
                let mut t2_ = work[(((iv2tcs + imax) - 1) - 1)];
                dlartgp(b22bulge, b22d[(imax - 1)], &mut t1_, &mut t2_, &mut r_);
                work[(((iv2tsn + imax) - 1) - 1)] = t1_;
                work[(((iv2tcs + imax) - 1) - 1)] = t2_;
            }
        } else if (nu < mu) {
            {
                let mut t1_ = work[(((iv2tcs + imax) - 1) - 1)];
                let mut t2_ = work[(((iv2tsn + imax) - 1) - 1)];
                dlartgs(b12e[(imax - 1)], b12d[imax], nu, &mut t1_, &mut t2_);
                work[(((iv2tcs + imax) - 1) - 1)] = t1_;
                work[(((iv2tsn + imax) - 1) - 1)] = t2_;
            }
        } else {
            {
                let mut t1_ = work[(((iv2tcs + imax) - 1) - 1)];
                let mut t2_ = work[(((iv2tsn + imax) - 1) - 1)];
                dlartgs(b22e[(imax - 1)], b22d[imax], mu, &mut t1_, &mut t2_);
                work[(((iv2tcs + imax) - 1) - 1)] = t1_;
                work[(((iv2tsn + imax) - 1) - 1)] = t2_;
            }
        }
        temp = ((work[(((iv2tcs + imax) - 1) - 1)] * b12e[(imax - 1)])
            + (work[(((iv2tsn + imax) - 1) - 1)] * b12d[imax]));
        b12d[imax] = ((work[(((iv2tcs + imax) - 1) - 1)] * b12d[imax])
            - (work[(((iv2tsn + imax) - 1) - 1)] * b12e[(imax - 1)]));
        b12e[(imax - 1)] = temp;
        temp = ((work[(((iv2tcs + imax) - 1) - 1)] * b22e[(imax - 1)])
            + (work[(((iv2tsn + imax) - 1) - 1)] * b22d[imax]));
        b22d[imax] = ((work[(((iv2tcs + imax) - 1) - 1)] * b22d[imax])
            - (work[(((iv2tsn + imax) - 1) - 1)] * b22e[(imax - 1)]));
        b22e[(imax - 1)] = temp;
        if wantu1 {
            if colmajor {
                {
                    let w2_ = vwin(
                        work,
                        (((iu1cs + imin) - 1) - 1),
                        i32::min(work.len() as i32 - (((iu1cs + imin) - 1) - 1), cap_),
                    );
                    let w4_ = vwin(
                        work,
                        (((iu1sn + imin) - 1) - 1),
                        i32::min(work.len() as i32 - (((iu1sn + imin) - 1) - 1), cap_),
                    );
                    let (w6_ld, w6_c) = (
                        (ldu1).max(1),
                        (((u1.len() as i32 - (1 - 1 + (imin - 1) * (u1.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu1).max(1)
                            - 1)
                            / (ldu1).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + (imin - 1) * (u1.get_shape()[0] as i32)).max(0) as usize)
                                .min(u1.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, ((imax - imin) + 1)))) as usize,
                        );
                        dlasr(
                            Side::Right,
                            Pivot::Variable,
                            Direct::Forward,
                            p,
                            ((imax - imin) + 1),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut u1.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu1,
                        )?;
                    }
                }
            } else {
                {
                    let w2_ = vwin(
                        work,
                        (((iu1cs + imin) - 1) - 1),
                        i32::min(work.len() as i32 - (((iu1cs + imin) - 1) - 1), cap_),
                    );
                    let w4_ = vwin(
                        work,
                        (((iu1sn + imin) - 1) - 1),
                        i32::min(work.len() as i32 - (((iu1sn + imin) - 1) - 1), cap_),
                    );
                    let (w6_ld, w6_c) = (
                        (ldu1).max(1),
                        (((u1.len() as i32 - (imin - 1 + (1 - 1) * (u1.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu1).max(1)
                            - 1)
                            / (ldu1).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((imin - 1 + (1 - 1) * (u1.get_shape()[0] as i32)).max(0) as usize)
                                .min(u1.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (p)))) as usize,
                        );
                        dlasr(
                            Side::Left,
                            Pivot::Variable,
                            Direct::Forward,
                            ((imax - imin) + 1),
                            p,
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut u1.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu1,
                        )?;
                    }
                }
            }
        }
        if wantu2 {
            if colmajor {
                {
                    let w2_ = vwin(
                        work,
                        (((iu2cs + imin) - 1) - 1),
                        i32::min(work.len() as i32 - (((iu2cs + imin) - 1) - 1), cap_),
                    );
                    let w4_ = vwin(
                        work,
                        (((iu2sn + imin) - 1) - 1),
                        i32::min(work.len() as i32 - (((iu2sn + imin) - 1) - 1), cap_),
                    );
                    let (w6_ld, w6_c) = (
                        (ldu2).max(1),
                        (((u2.len() as i32 - (1 - 1 + (imin - 1) * (u2.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu2).max(1)
                            - 1)
                            / (ldu2).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + (imin - 1) * (u2.get_shape()[0] as i32)).max(0) as usize)
                                .min(u2.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, ((imax - imin) + 1)))) as usize,
                        );
                        dlasr(
                            Side::Right,
                            Pivot::Variable,
                            Direct::Forward,
                            (m - p),
                            ((imax - imin) + 1),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut u2.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu2,
                        )?;
                    }
                }
            } else {
                {
                    let w2_ = vwin(
                        work,
                        (((iu2cs + imin) - 1) - 1),
                        i32::min(work.len() as i32 - (((iu2cs + imin) - 1) - 1), cap_),
                    );
                    let w4_ = vwin(
                        work,
                        (((iu2sn + imin) - 1) - 1),
                        i32::min(work.len() as i32 - (((iu2sn + imin) - 1) - 1), cap_),
                    );
                    let (w6_ld, w6_c) = (
                        (ldu2).max(1),
                        (((u2.len() as i32 - (imin - 1 + (1 - 1) * (u2.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu2).max(1)
                            - 1)
                            / (ldu2).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((imin - 1 + (1 - 1) * (u2.get_shape()[0] as i32)).max(0) as usize)
                                .min(u2.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (m - p)))) as usize,
                        );
                        dlasr(
                            Side::Left,
                            Pivot::Variable,
                            Direct::Forward,
                            ((imax - imin) + 1),
                            (m - p),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut u2.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu2,
                        )?;
                    }
                }
            }
        }
        if wantv1t {
            if colmajor {
                {
                    let w2_ = vwin(
                        work,
                        (((iv1tcs + imin) - 1) - 1),
                        i32::min(work.len() as i32 - (((iv1tcs + imin) - 1) - 1), cap_),
                    );
                    let w4_ = vwin(
                        work,
                        (((iv1tsn + imin) - 1) - 1),
                        i32::min(work.len() as i32 - (((iv1tsn + imin) - 1) - 1), cap_),
                    );
                    let (w6_ld, w6_c) = (
                        (ldv1t).max(1),
                        (((v1t.len() as i32 - (imin - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv1t).max(1)
                            - 1)
                            / (ldv1t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((imin - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)).max(0) as usize)
                                .min(v1t.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (q)))) as usize,
                        );
                        dlasr(
                            Side::Left,
                            Pivot::Variable,
                            Direct::Forward,
                            ((imax - imin) + 1),
                            q,
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut v1t.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv1t,
                        )?;
                    }
                }
            } else {
                {
                    let w2_ = vwin(
                        work,
                        (((iv1tcs + imin) - 1) - 1),
                        i32::min(work.len() as i32 - (((iv1tcs + imin) - 1) - 1), cap_),
                    );
                    let w4_ = vwin(
                        work,
                        (((iv1tsn + imin) - 1) - 1),
                        i32::min(work.len() as i32 - (((iv1tsn + imin) - 1) - 1), cap_),
                    );
                    let (w6_ld, w6_c) = (
                        (ldv1t).max(1),
                        (((v1t.len() as i32 - (1 - 1 + (imin - 1) * (v1t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv1t).max(1)
                            - 1)
                            / (ldv1t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + (imin - 1) * (v1t.get_shape()[0] as i32)).max(0) as usize)
                                .min(v1t.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, ((imax - imin) + 1)))) as usize,
                        );
                        dlasr(
                            Side::Right,
                            Pivot::Variable,
                            Direct::Forward,
                            q,
                            ((imax - imin) + 1),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut v1t.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv1t,
                        )?;
                    }
                }
            }
        }
        if wantv2t {
            if colmajor {
                {
                    let w2_ = vwin(
                        work,
                        (((iv2tcs + imin) - 1) - 1),
                        i32::min(work.len() as i32 - (((iv2tcs + imin) - 1) - 1), cap_),
                    );
                    let w4_ = vwin(
                        work,
                        (((iv2tsn + imin) - 1) - 1),
                        i32::min(work.len() as i32 - (((iv2tsn + imin) - 1) - 1), cap_),
                    );
                    let (w6_ld, w6_c) = (
                        (ldv2t).max(1),
                        (((v2t.len() as i32 - (imin - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv2t).max(1)
                            - 1)
                            / (ldv2t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((imin - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)).max(0) as usize)
                                .min(v2t.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (m - q)))) as usize,
                        );
                        dlasr(
                            Side::Left,
                            Pivot::Variable,
                            Direct::Forward,
                            ((imax - imin) + 1),
                            (m - q),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut v2t.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv2t,
                        )?;
                    }
                }
            } else {
                {
                    let w2_ = vwin(
                        work,
                        (((iv2tcs + imin) - 1) - 1),
                        i32::min(work.len() as i32 - (((iv2tcs + imin) - 1) - 1), cap_),
                    );
                    let w4_ = vwin(
                        work,
                        (((iv2tsn + imin) - 1) - 1),
                        i32::min(work.len() as i32 - (((iv2tsn + imin) - 1) - 1), cap_),
                    );
                    let (w6_ld, w6_c) = (
                        (ldv2t).max(1),
                        (((v2t.len() as i32 - (1 - 1 + (imin - 1) * (v2t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv2t).max(1)
                            - 1)
                            / (ldv2t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + (imin - 1) * (v2t.get_shape()[0] as i32)).max(0) as usize)
                                .min(v2t.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, ((imax - imin) + 1)))) as usize,
                        );
                        dlasr(
                            Side::Right,
                            Pivot::Variable,
                            Direct::Forward,
                            (m - q),
                            ((imax - imin) + 1),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut v2t.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv2t,
                        )?;
                    }
                }
            }
        }
        if ((b11e[(imax - 1)] + b21e[(imax - 1)]) > fr(0)) {
            b11d[imax] = -(b11d[imax]);
            b21d[imax] = -(b21d[imax]);
            if wantv1t {
                if colmajor {
                    {
                        let ow2_ = (imax - 1 + (1 - 1) * (v1t.get_shape()[0] as i32));

                        dscal(q, lit(-1.0), &mut wview(v1t.get_data_mut(), ow2_), ldv1t);
                    }
                } else {
                    {
                        let ow2_ = (1 - 1 + (imax - 1) * (v1t.get_shape()[0] as i32));

                        dscal(q, lit(-1.0), &mut wview(v1t.get_data_mut(), ow2_), 1);
                    }
                }
            }
        }
        x1 =
            (((phi[(imax - 1)]).cos() * b11d[imax]) + ((phi[(imax - 1)]).sin() * b12e[(imax - 1)]));
        y1 =
            (((phi[(imax - 1)]).cos() * b21d[imax]) + ((phi[(imax - 1)]).sin() * b22e[(imax - 1)]));
        theta[imax] = ((y1).abs()).atan2((x1).abs());
        if ((b11d[imax] + b12e[(imax - 1)]) < fr(0)) {
            b12d[imax] = -(b12d[imax]);
            if wantu1 {
                if colmajor {
                    {
                        let ow2_ = (1 - 1 + (imax - 1) * (u1.get_shape()[0] as i32));

                        dscal(p, lit(-1.0), &mut wview(u1.get_data_mut(), ow2_), 1);
                    }
                } else {
                    {
                        let ow2_ = (imax - 1 + (1 - 1) * (u1.get_shape()[0] as i32));

                        dscal(p, lit(-1.0), &mut wview(u1.get_data_mut(), ow2_), ldu1);
                    }
                }
            }
        }
        if ((b21d[imax] + b22e[(imax - 1)]) > fr(0)) {
            b22d[imax] = -(b22d[imax]);
            if wantu2 {
                if colmajor {
                    {
                        let ow2_ = (1 - 1 + (imax - 1) * (u2.get_shape()[0] as i32));

                        dscal((m - p), lit(-1.0), &mut wview(u2.get_data_mut(), ow2_), 1);
                    }
                } else {
                    {
                        let ow2_ = (imax - 1 + (1 - 1) * (u2.get_shape()[0] as i32));

                        dscal(
                            (m - p),
                            lit(-1.0),
                            &mut wview(u2.get_data_mut(), ow2_),
                            ldu2,
                        );
                    }
                }
            }
        }
        if ((b12d[imax] + b22d[imax]) < fr(0)) && wantv2t {
            if colmajor {
                {
                    let ow2_ = (imax - 1 + (1 - 1) * (v2t.get_shape()[0] as i32));

                    dscal(
                        (m - q),
                        lit(-1.0),
                        &mut wview(v2t.get_data_mut(), ow2_),
                        ldv2t,
                    );
                }
            } else {
                {
                    let ow2_ = (1 - 1 + (imax - 1) * (v2t.get_shape()[0] as i32));

                    dscal((m - q), lit(-1.0), &mut wview(v2t.get_data_mut(), ow2_), 1);
                }
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (imin, imax, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (theta[i] < thresh) {
                    theta[i] = zero;
                } else if (theta[i] > (lit(1.5707963267948966) - thresh)) {
                    theta[i] = lit(1.5707963267948966);
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (imin, (imax - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (phi[i] < thresh) {
                    phi[i] = zero;
                } else if (phi[i] > (lit(1.5707963267948966) - thresh)) {
                    phi[i] = lit(1.5707963267948966);
                }
                i += st_;
            }
        }
        if (imax > 1) {
            while (phi[(imax - 1)] == zero) {
                imax -= 1;
                if (imax <= 1) {
                    break;
                }
            }
        }
        if (imin > (imax - 1)) {
            imin = (imax - 1);
        }
        if (imin > 1) {
            while (phi[(imin - 1)] != zero) {
                imin -= 1;
                if (imin <= 1) {
                    break;
                }
            }
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            mini = i;
            thetamin = theta[i];
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), q, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    if (theta[j] < thetamin) {
                        mini = j;
                        thetamin = theta[j];
                    }
                    j += st_;
                }
            }
            if (mini != i) {
                theta[mini] = theta[i];
                theta[i] = thetamin;
                if colmajor {
                    if wantu1 {
                        {
                            let ow2_ = (1 - 1 + (i - 1) * (u1.get_shape()[0] as i32));
                            let ow4_ = (1 - 1 + (mini - 1) * (u1.get_shape()[0] as i32));
                            let [pw2_, pw4_] = split_windows(u1.get_data_mut(), [ow2_, ow4_]);

                            dswap(p, &mut wview(pw2_, 0), 1, &mut wview(pw4_, 0), 1);
                        }
                    }
                    if wantu2 {
                        {
                            let ow2_ = (1 - 1 + (i - 1) * (u2.get_shape()[0] as i32));
                            let ow4_ = (1 - 1 + (mini - 1) * (u2.get_shape()[0] as i32));
                            let [pw2_, pw4_] = split_windows(u2.get_data_mut(), [ow2_, ow4_]);

                            dswap((m - p), &mut wview(pw2_, 0), 1, &mut wview(pw4_, 0), 1);
                        }
                    }
                    if wantv1t {
                        {
                            let w2_n = (1 + (((q) - 1) * i32::abs(ldv1t))).max(1);
                            let mut w2_ = swin(
                                v1t,
                                (i - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)),
                                q,
                                ldv1t,
                            );
                            let w2_o = w2_.clone();
                            let w4_n = (1 + (((q) - 1) * i32::abs(ldv1t))).max(1);
                            let mut w4_ = swin(
                                v1t,
                                (mini - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)),
                                q,
                                ldv1t,
                            );
                            let w4_o = w4_.clone();
                            dswap(
                                q,
                                &mut w2_,
                                i32::signum(ldv1t),
                                &mut w4_,
                                i32::signum(ldv1t),
                            );
                            sput_(
                                v1t,
                                (i - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)),
                                q,
                                ldv1t,
                                &w2_,
                                &w2_o,
                            );
                            sput_(
                                v1t,
                                (mini - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)),
                                q,
                                ldv1t,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                    if wantv2t {
                        {
                            let w2_n = (1 + (((m - q) - 1) * i32::abs(ldv2t))).max(1);
                            let mut w2_ = swin(
                                v2t,
                                (i - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)),
                                (m - q),
                                ldv2t,
                            );
                            let w2_o = w2_.clone();
                            let w4_n = (1 + (((m - q) - 1) * i32::abs(ldv2t))).max(1);
                            let mut w4_ = swin(
                                v2t,
                                (mini - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)),
                                (m - q),
                                ldv2t,
                            );
                            let w4_o = w4_.clone();
                            dswap(
                                (m - q),
                                &mut w2_,
                                i32::signum(ldv2t),
                                &mut w4_,
                                i32::signum(ldv2t),
                            );
                            sput_(
                                v2t,
                                (i - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)),
                                (m - q),
                                ldv2t,
                                &w2_,
                                &w2_o,
                            );
                            sput_(
                                v2t,
                                (mini - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)),
                                (m - q),
                                ldv2t,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                } else {
                    if wantu1 {
                        {
                            let w2_n = (1 + (((p) - 1) * i32::abs(ldu1))).max(1);
                            let mut w2_ =
                                swin(u1, (i - 1 + (1 - 1) * (u1.get_shape()[0] as i32)), p, ldu1);
                            let w2_o = w2_.clone();
                            let w4_n = (1 + (((p) - 1) * i32::abs(ldu1))).max(1);
                            let mut w4_ = swin(
                                u1,
                                (mini - 1 + (1 - 1) * (u1.get_shape()[0] as i32)),
                                p,
                                ldu1,
                            );
                            let w4_o = w4_.clone();
                            dswap(p, &mut w2_, i32::signum(ldu1), &mut w4_, i32::signum(ldu1));
                            sput_(
                                u1,
                                (i - 1 + (1 - 1) * (u1.get_shape()[0] as i32)),
                                p,
                                ldu1,
                                &w2_,
                                &w2_o,
                            );
                            sput_(
                                u1,
                                (mini - 1 + (1 - 1) * (u1.get_shape()[0] as i32)),
                                p,
                                ldu1,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                    if wantu2 {
                        {
                            let w2_n = (1 + (((m - p) - 1) * i32::abs(ldu2))).max(1);
                            let mut w2_ = swin(
                                u2,
                                (i - 1 + (1 - 1) * (u2.get_shape()[0] as i32)),
                                (m - p),
                                ldu2,
                            );
                            let w2_o = w2_.clone();
                            let w4_n = (1 + (((m - p) - 1) * i32::abs(ldu2))).max(1);
                            let mut w4_ = swin(
                                u2,
                                (mini - 1 + (1 - 1) * (u2.get_shape()[0] as i32)),
                                (m - p),
                                ldu2,
                            );
                            let w4_o = w4_.clone();
                            dswap(
                                (m - p),
                                &mut w2_,
                                i32::signum(ldu2),
                                &mut w4_,
                                i32::signum(ldu2),
                            );
                            sput_(
                                u2,
                                (i - 1 + (1 - 1) * (u2.get_shape()[0] as i32)),
                                (m - p),
                                ldu2,
                                &w2_,
                                &w2_o,
                            );
                            sput_(
                                u2,
                                (mini - 1 + (1 - 1) * (u2.get_shape()[0] as i32)),
                                (m - p),
                                ldu2,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                    if wantv1t {
                        {
                            let ow2_ = (1 - 1 + (i - 1) * (v1t.get_shape()[0] as i32));
                            let ow4_ = (1 - 1 + (mini - 1) * (v1t.get_shape()[0] as i32));
                            let [pw2_, pw4_] = split_windows(v1t.get_data_mut(), [ow2_, ow4_]);

                            dswap(q, &mut wview(pw2_, 0), 1, &mut wview(pw4_, 0), 1);
                        }
                    }
                    if wantv2t {
                        {
                            let ow2_ = (1 - 1 + (i - 1) * (v2t.get_shape()[0] as i32));
                            let ow4_ = (1 - 1 + (mini - 1) * (v2t.get_shape()[0] as i32));
                            let [pw2_, pw4_] = split_windows(v2t.get_data_mut(), [ow2_, ow4_]);

                            dswap((m - q), &mut wview(pw2_, 0), 1, &mut wview(pw4_, 0), 1);
                        }
                    }
                }
            }
            i += st_;
        }
    }
    {
        return Ok(info);
    }

    Ok(info)
}

/// Complex Single Precision implementation of `cbbcsd`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn cbbcsd_work_size(
    jobu1: bool,
    jobu2: bool,
    jobv1t: bool,
    jobv2t: bool,
    trans: Trans,
    m: i32,
    p: i32,
    q: i32,
    ldu1: i32,
    ldu2: i32,
    ldv1t: i32,
    ldv2t: i32,
) -> Result<i32> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut theta_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let theta = &mut theta_s;
    let mut phi_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let phi = &mut phi_s;
    let mut u1_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let u1 = &mut u1_s;
    let mut u2_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let u2 = &mut u2_s;
    let mut v1t_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let v1t = &mut v1t_s;
    let mut v2t_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let v2t = &mut v2t_s;
    let mut b11d_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let b11d = &mut b11d_s;
    let mut b11e_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let b11e = &mut b11e_s;
    let mut b12d_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let b12d = &mut b12d_s;
    let mut b12e_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let b12e = &mut b12e_s;
    let mut b21d_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let b21d = &mut b21d_s;
    let mut b21e_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let b21e = &mut b21e_s;
    let mut b22d_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let b22d = &mut b22d_s;
    let mut b22e_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let b22e = &mut b22e_s;
    let mut rwork_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let rwork = &mut rwork_s;
    let mut info: i32 = 0;
    let mut lrwork: i32 = 0;
    let mut colmajor: bool = false;
    let mut lquery: bool = false;
    let mut restart11: bool = false;
    let mut restart12: bool = false;
    let mut restart21: bool = false;
    let mut restart22: bool = false;
    let mut wantu1: bool = false;
    let mut wantu2: bool = false;
    let mut wantv1t: bool = false;
    let mut wantv2t: bool = false;
    let mut i: i32 = 0;
    let mut imin: i32 = 0;
    let mut imax: i32 = 0;
    let mut iter: i32 = 0;
    let mut iu1cs: i32 = 0;
    let mut iu1sn: i32 = 0;
    let mut iu2cs: i32 = 0;
    let mut iu2sn: i32 = 0;
    let mut iv1tcs: i32 = 0;
    let mut iv1tsn: i32 = 0;
    let mut iv2tcs: i32 = 0;
    let mut iv2tsn: i32 = 0;
    let mut j: i32 = 0;
    let mut lrworkmin: i32 = 0;
    let mut lrworkopt: i32 = 0;
    let mut maxit: i32 = 0;
    let mut mini: i32 = 0;
    let mut b11bulge: f32 = zero;
    let mut b12bulge: f32 = zero;
    let mut b21bulge: f32 = zero;
    let mut b22bulge: f32 = zero;
    let mut dummy: f32 = zero;
    let mut eps: f32 = zero;
    let mut mu: f32 = zero;
    let mut nu: f32 = zero;
    let mut r_: f32 = zero;
    let mut sigma11: f32 = zero;
    let mut sigma21: f32 = zero;
    let mut temp: f32 = zero;
    let mut thetamax: f32 = zero;
    let mut thetamin: f32 = zero;
    let mut thresh: f32 = zero;
    let mut tol: f32 = zero;
    let mut tolmul: f32 = zero;
    let mut unfl: f32 = zero;
    let mut x1: f32 = zero;
    let mut x2: f32 = zero;
    let mut y1: f32 = zero;
    let mut y2: f32 = zero;
    lrwork = -1;
    info = 0;
    lquery = (lrwork == -(1));
    wantu1 = jobu1;
    wantu2 = jobu2;
    wantv1t = jobv1t;
    wantv2t = jobv2t;
    colmajor = !(trans == Trans::Transpose);
    if (m < 0) {
        info = -(6);
    } else if ((p < 0) || (p > m)) {
        info = -(7);
    } else if ((q < 0) || (q > m)) {
        info = -(8);
    } else if (((q > p) || (q > (m - p))) || (q > (m - q))) {
        info = -(8);
    } else if (wantu1 && (ldu1 < p)) {
        info = -(12);
    } else if (wantu2 && (ldu2 < (m - p))) {
        info = -(14);
    } else if (wantv1t && (ldv1t < q)) {
        info = -(16);
    } else if (wantv2t && (ldv2t < (m - q))) {
        info = -(18);
    }
    if ((info == 0) && (q == 0)) {
        lrworkmin = 1;
        rwork[1_i32] = fr(lrworkmin);
        {
            return Ok(toi(rwork[1_i32].real_part()));
        }
    }
    if (info == 0) {
        iu1cs = 1;
        iu1sn = (iu1cs + q);
        iu2cs = (iu1sn + q);
        iu2sn = (iu2cs + q);
        iv1tcs = (iu2sn + q);
        iv1tsn = (iv1tcs + q);
        iv2tcs = (iv1tsn + q);
        iv2tsn = (iv2tcs + q);
        lrworkopt = ((iv2tsn + q) - 1);
        lrworkmin = lrworkopt;
        rwork[1_i32] = fr(lrworkopt);
        if ((lrwork < lrworkmin) && !(lquery)) {
            info = -(28);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(toi(rwork[1_i32].real_part()));
        }
    } else if lquery {
        {
            return Ok(toi(rwork[1_i32].real_part()));
        }
    }
    eps = slamch(MachineParam::Eps);
    unfl = slamch(MachineParam::SafeMin);
    tolmul = fmax(lit(10.0), fmin(lit(100.0), (eps).powf(lit(-0.125))));
    tol = (tolmul * eps);
    thresh = fmax(tol, (fr((6 * q) * q) * unfl));
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (theta[i] < thresh) {
                theta[i] = zero;
            } else if (theta[i] > (lit(1.5707963267948966) - thresh)) {
                theta[i] = lit(1.5707963267948966);
            }
            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (q - 1), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (phi[i] < thresh) {
                phi[i] = zero;
            } else if (phi[i] > (lit(1.5707963267948966) - thresh)) {
                phi[i] = lit(1.5707963267948966);
            }
            i += st_;
        }
    }
    imax = q;
    while (imax > 1) {
        if (phi[(imax - 1)] != zero) {
            break;
        }
        imax -= 1;
    }
    imin = (imax - 1);
    if (imin > 1) {
        while (phi[(imin - 1)] != zero) {
            imin -= 1;
            if (imin <= 1) {
                break;
            }
        }
    }
    maxit = ((6 * q) * q);
    iter = 0;
    while (imax > 1) {
        b11d[imin] = (theta[imin]).cos();
        b21d[imin] = -((theta[imin]).sin());
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (imin, (imax - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                b11e[i] = -((theta[i]).sin() * (phi[i]).sin());
                b11d[(i + 1)] = ((theta[(i + 1)]).cos() * (phi[i]).cos());
                b12d[i] = ((theta[i]).sin() * (phi[i]).cos());
                b12e[i] = ((theta[(i + 1)]).cos() * (phi[i]).sin());
                b21e[i] = -((theta[i]).cos() * (phi[i]).sin());
                b21d[(i + 1)] = -((theta[(i + 1)]).sin() * (phi[i]).cos());
                b22d[i] = ((theta[i]).cos() * (phi[i]).cos());
                b22e[i] = -((theta[(i + 1)]).sin() * (phi[i]).sin());
                i += st_;
            }
        }
        b12d[imax] = (theta[imax]).sin();
        b22d[imax] = (theta[imax]).cos();
        if (iter > maxit) {
            info = 0;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    if (phi[i] != zero) {
                        info += 1;
                    }
                    i += st_;
                }
            }
            {
                return Ok(toi(rwork[1_i32].real_part()));
            }
        }
        iter = ((iter + imax) - imin);
        thetamax = theta[imin];
        thetamin = theta[imin];
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((imin + 1), imax, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (theta[i] > thetamax) {
                    thetamax = theta[i];
                }
                if (theta[i] < thetamin) {
                    thetamin = theta[i];
                }
                i += st_;
            }
        }
        if (thetamax > (lit(1.5707963267948966) - thresh)) {
            mu = zero;
            nu = one;
        } else if (thetamin < thresh) {
            mu = one;
            nu = zero;
        } else {
            {
                slas2(
                    b11d[(imax - 1)],
                    b11e[(imax - 1)],
                    b11d[imax],
                    &mut sigma11,
                    &mut dummy,
                );
            }
            {
                slas2(
                    b21d[(imax - 1)],
                    b21e[(imax - 1)],
                    b21d[imax],
                    &mut sigma21,
                    &mut dummy,
                );
            }
            if (sigma11 <= sigma21) {
                mu = sigma11;
                nu = (one - (mu * mu)).sqrt();
                if (mu < thresh) {
                    mu = zero;
                    nu = one;
                }
            } else {
                nu = sigma21;
                mu = (one - (nu * nu)).sqrt();
                if (nu < thresh) {
                    mu = one;
                    nu = zero;
                }
            }
        }
        if (mu <= nu) {
            {
                let mut t1_ = rwork[((iv1tcs + imin) - 1)];
                let mut t2_ = rwork[((iv1tsn + imin) - 1)];
                slartgs(b11d[imin], b11e[imin], mu, &mut t1_, &mut t2_);
                rwork[((iv1tcs + imin) - 1)] = t1_;
                rwork[((iv1tsn + imin) - 1)] = t2_;
            }
        } else {
            {
                let mut t1_ = rwork[((iv1tcs + imin) - 1)];
                let mut t2_ = rwork[((iv1tsn + imin) - 1)];
                slartgs(b21d[imin], b21e[imin], nu, &mut t1_, &mut t2_);
                rwork[((iv1tcs + imin) - 1)] = t1_;
                rwork[((iv1tsn + imin) - 1)] = t2_;
            }
        }
        temp = ((rwork[((iv1tcs + imin) - 1)] * b11d[imin])
            + (rwork[((iv1tsn + imin) - 1)] * b11e[imin]));
        b11e[imin] = ((rwork[((iv1tcs + imin) - 1)] * b11e[imin])
            - (rwork[((iv1tsn + imin) - 1)] * b11d[imin]));
        b11d[imin] = temp;
        b11bulge = (rwork[((iv1tsn + imin) - 1)] * b11d[(imin + 1)]);
        b11d[(imin + 1)] *= rwork[((iv1tcs + imin) - 1)];
        temp = ((rwork[((iv1tcs + imin) - 1)] * b21d[imin])
            + (rwork[((iv1tsn + imin) - 1)] * b21e[imin]));
        b21e[imin] = ((rwork[((iv1tcs + imin) - 1)] * b21e[imin])
            - (rwork[((iv1tsn + imin) - 1)] * b21d[imin]));
        b21d[imin] = temp;
        b21bulge = (rwork[((iv1tsn + imin) - 1)] * b21d[(imin + 1)]);
        b21d[(imin + 1)] *= rwork[((iv1tcs + imin) - 1)];
        theta[imin] = (((b21d[imin] * b21d[imin]) + (b21bulge * b21bulge)).sqrt())
            .atan2(((b11d[imin] * b11d[imin]) + (b11bulge * b11bulge)).sqrt());
        if (((b11d[imin] * b11d[imin]) + (b11bulge * b11bulge))
            > ((thresh * fmax(fmax((b11d[imin]).abs(), (b11d[(imin + 1)]).abs()), unfl))
                * (thresh * fmax(fmax((b11d[imin]).abs(), (b11d[(imin + 1)]).abs()), unfl))))
        {
            {
                let mut t1_ = rwork[((iu1sn + imin) - 1)];
                let mut t2_ = rwork[((iu1cs + imin) - 1)];
                slartgp(b11bulge, b11d[imin], &mut t1_, &mut t2_, &mut r_);
                rwork[((iu1sn + imin) - 1)] = t1_;
                rwork[((iu1cs + imin) - 1)] = t2_;
            }
        } else if (mu <= nu) {
            {
                let mut t1_ = rwork[((iu1cs + imin) - 1)];
                let mut t2_ = rwork[((iu1sn + imin) - 1)];
                slartgs(b11e[imin], b11d[(imin + 1)], mu, &mut t1_, &mut t2_);
                rwork[((iu1cs + imin) - 1)] = t1_;
                rwork[((iu1sn + imin) - 1)] = t2_;
            }
        } else {
            {
                let mut t1_ = rwork[((iu1cs + imin) - 1)];
                let mut t2_ = rwork[((iu1sn + imin) - 1)];
                slartgs(b12d[imin], b12e[imin], nu, &mut t1_, &mut t2_);
                rwork[((iu1cs + imin) - 1)] = t1_;
                rwork[((iu1sn + imin) - 1)] = t2_;
            }
        }
        if (((b21d[imin] * b21d[imin]) + (b21bulge * b21bulge))
            > ((thresh * fmax(fmax((b21d[imin]).abs(), (b21d[(imin + 1)]).abs()), unfl))
                * (thresh * fmax(fmax((b21d[imin]).abs(), (b21d[(imin + 1)]).abs()), unfl))))
        {
            {
                let mut t1_ = rwork[((iu2sn + imin) - 1)];
                let mut t2_ = rwork[((iu2cs + imin) - 1)];
                slartgp(b21bulge, b21d[imin], &mut t1_, &mut t2_, &mut r_);
                rwork[((iu2sn + imin) - 1)] = t1_;
                rwork[((iu2cs + imin) - 1)] = t2_;
            }
        } else if (nu < mu) {
            {
                let mut t1_ = rwork[((iu2cs + imin) - 1)];
                let mut t2_ = rwork[((iu2sn + imin) - 1)];
                slartgs(b21e[imin], b21d[(imin + 1)], nu, &mut t1_, &mut t2_);
                rwork[((iu2cs + imin) - 1)] = t1_;
                rwork[((iu2sn + imin) - 1)] = t2_;
            }
        } else {
            {
                let mut t1_ = rwork[((iu2cs + imin) - 1)];
                let mut t2_ = rwork[((iu2sn + imin) - 1)];
                slartgs(b22d[imin], b22e[imin], mu, &mut t1_, &mut t2_);
                rwork[((iu2cs + imin) - 1)] = t1_;
                rwork[((iu2sn + imin) - 1)] = t2_;
            }
        }
        rwork[((iu2cs + imin) - 1)] = -(rwork[((iu2cs + imin) - 1)]);
        rwork[((iu2sn + imin) - 1)] = -(rwork[((iu2sn + imin) - 1)]);
        temp = ((rwork[((iu1cs + imin) - 1)] * b11e[imin])
            + (rwork[((iu1sn + imin) - 1)] * b11d[(imin + 1)]));
        b11d[(imin + 1)] = ((rwork[((iu1cs + imin) - 1)] * b11d[(imin + 1)])
            - (rwork[((iu1sn + imin) - 1)] * b11e[imin]));
        b11e[imin] = temp;
        if (imax > (imin + 1)) {
            b11bulge = (rwork[((iu1sn + imin) - 1)] * b11e[(imin + 1)]);
            b11e[(imin + 1)] *= rwork[((iu1cs + imin) - 1)];
        }
        temp = ((rwork[((iu1cs + imin) - 1)] * b12d[imin])
            + (rwork[((iu1sn + imin) - 1)] * b12e[imin]));
        b12e[imin] = ((rwork[((iu1cs + imin) - 1)] * b12e[imin])
            - (rwork[((iu1sn + imin) - 1)] * b12d[imin]));
        b12d[imin] = temp;
        b12bulge = (rwork[((iu1sn + imin) - 1)] * b12d[(imin + 1)]);
        b12d[(imin + 1)] *= rwork[((iu1cs + imin) - 1)];
        temp = ((rwork[((iu2cs + imin) - 1)] * b21e[imin])
            + (rwork[((iu2sn + imin) - 1)] * b21d[(imin + 1)]));
        b21d[(imin + 1)] = ((rwork[((iu2cs + imin) - 1)] * b21d[(imin + 1)])
            - (rwork[((iu2sn + imin) - 1)] * b21e[imin]));
        b21e[imin] = temp;
        if (imax > (imin + 1)) {
            b21bulge = (rwork[((iu2sn + imin) - 1)] * b21e[(imin + 1)]);
            b21e[(imin + 1)] *= rwork[((iu2cs + imin) - 1)];
        }
        temp = ((rwork[((iu2cs + imin) - 1)] * b22d[imin])
            + (rwork[((iu2sn + imin) - 1)] * b22e[imin]));
        b22e[imin] = ((rwork[((iu2cs + imin) - 1)] * b22e[imin])
            - (rwork[((iu2sn + imin) - 1)] * b22d[imin]));
        b22d[imin] = temp;
        b22bulge = (rwork[((iu2sn + imin) - 1)] * b22d[(imin + 1)]);
        b22d[(imin + 1)] *= rwork[((iu2cs + imin) - 1)];
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((imin + 1), (imax - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                x1 = (((theta[(i - 1)]).sin() * b11e[(i - 1)])
                    + ((theta[(i - 1)]).cos() * b21e[(i - 1)]));
                x2 = (((theta[(i - 1)]).sin() * b11bulge) + ((theta[(i - 1)]).cos() * b21bulge));
                y1 = (((theta[(i - 1)]).sin() * b12d[(i - 1)])
                    + ((theta[(i - 1)]).cos() * b22d[(i - 1)]));
                y2 = (((theta[(i - 1)]).sin() * b12bulge) + ((theta[(i - 1)]).cos() * b22bulge));
                phi[(i - 1)] =
                    (((x1 * x1) + (x2 * x2)).sqrt()).atan2(((y1 * y1) + (y2 * y2)).sqrt());
                restart11 = (((b11e[(i - 1)] * b11e[(i - 1)]) + (b11bulge * b11bulge))
                    <= ((thresh * fmax(fmax((b11d[(i - 1)]).abs(), (b11d[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b11d[(i - 1)]).abs(), (b11d[i]).abs()), unfl))));
                restart21 = (((b21e[(i - 1)] * b21e[(i - 1)]) + (b21bulge * b21bulge))
                    <= ((thresh * fmax(fmax((b21d[(i - 1)]).abs(), (b21d[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b21d[(i - 1)]).abs(), (b21d[i]).abs()), unfl))));
                restart12 = (((b12d[(i - 1)] * b12d[(i - 1)]) + (b12bulge * b12bulge))
                    <= ((thresh * fmax(fmax((b12e[(i - 1)]).abs(), (b12d[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b12e[(i - 1)]).abs(), (b12d[i]).abs()), unfl))));
                restart22 = (((b22d[(i - 1)] * b22d[(i - 1)]) + (b22bulge * b22bulge))
                    <= ((thresh * fmax(fmax((b22e[(i - 1)]).abs(), (b22d[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b22e[(i - 1)]).abs(), (b22d[i]).abs()), unfl))));
                if (!(restart11) && !(restart21)) {
                    {
                        let mut t1_ = rwork[((iv1tsn + i) - 1)];
                        let mut t2_ = rwork[((iv1tcs + i) - 1)];
                        slartgp(x2, x1, &mut t1_, &mut t2_, &mut r_);
                        rwork[((iv1tsn + i) - 1)] = t1_;
                        rwork[((iv1tcs + i) - 1)] = t2_;
                    }
                } else if (!(restart11) && restart21) {
                    {
                        let mut t1_ = rwork[((iv1tsn + i) - 1)];
                        let mut t2_ = rwork[((iv1tcs + i) - 1)];
                        slartgp(b11bulge, b11e[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        rwork[((iv1tsn + i) - 1)] = t1_;
                        rwork[((iv1tcs + i) - 1)] = t2_;
                    }
                } else if (restart11 && !(restart21)) {
                    {
                        let mut t1_ = rwork[((iv1tsn + i) - 1)];
                        let mut t2_ = rwork[((iv1tcs + i) - 1)];
                        slartgp(b21bulge, b21e[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        rwork[((iv1tsn + i) - 1)] = t1_;
                        rwork[((iv1tcs + i) - 1)] = t2_;
                    }
                } else if (mu <= nu) {
                    {
                        let mut t1_ = rwork[((iv1tcs + i) - 1)];
                        let mut t2_ = rwork[((iv1tsn + i) - 1)];
                        slartgs(b11d[i], b11e[i], mu, &mut t1_, &mut t2_);
                        rwork[((iv1tcs + i) - 1)] = t1_;
                        rwork[((iv1tsn + i) - 1)] = t2_;
                    }
                } else {
                    {
                        let mut t1_ = rwork[((iv1tcs + i) - 1)];
                        let mut t2_ = rwork[((iv1tsn + i) - 1)];
                        slartgs(b21d[i], b21e[i], nu, &mut t1_, &mut t2_);
                        rwork[((iv1tcs + i) - 1)] = t1_;
                        rwork[((iv1tsn + i) - 1)] = t2_;
                    }
                }
                rwork[((iv1tcs + i) - 1)] = -(rwork[((iv1tcs + i) - 1)]);
                rwork[((iv1tsn + i) - 1)] = -(rwork[((iv1tsn + i) - 1)]);
                if (!(restart12) && !(restart22)) {
                    {
                        let mut t1_ = rwork[(((iv2tsn + i) - 1) - 1)];
                        let mut t2_ = rwork[(((iv2tcs + i) - 1) - 1)];
                        slartgp(y2, y1, &mut t1_, &mut t2_, &mut r_);
                        rwork[(((iv2tsn + i) - 1) - 1)] = t1_;
                        rwork[(((iv2tcs + i) - 1) - 1)] = t2_;
                    }
                } else if (!(restart12) && restart22) {
                    {
                        let mut t1_ = rwork[(((iv2tsn + i) - 1) - 1)];
                        let mut t2_ = rwork[(((iv2tcs + i) - 1) - 1)];
                        slartgp(b12bulge, b12d[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        rwork[(((iv2tsn + i) - 1) - 1)] = t1_;
                        rwork[(((iv2tcs + i) - 1) - 1)] = t2_;
                    }
                } else if (restart12 && !(restart22)) {
                    {
                        let mut t1_ = rwork[(((iv2tsn + i) - 1) - 1)];
                        let mut t2_ = rwork[(((iv2tcs + i) - 1) - 1)];
                        slartgp(b22bulge, b22d[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        rwork[(((iv2tsn + i) - 1) - 1)] = t1_;
                        rwork[(((iv2tcs + i) - 1) - 1)] = t2_;
                    }
                } else if (nu < mu) {
                    {
                        let mut t1_ = rwork[(((iv2tcs + i) - 1) - 1)];
                        let mut t2_ = rwork[(((iv2tsn + i) - 1) - 1)];
                        slartgs(b12e[(i - 1)], b12d[i], nu, &mut t1_, &mut t2_);
                        rwork[(((iv2tcs + i) - 1) - 1)] = t1_;
                        rwork[(((iv2tsn + i) - 1) - 1)] = t2_;
                    }
                } else {
                    {
                        let mut t1_ = rwork[(((iv2tcs + i) - 1) - 1)];
                        let mut t2_ = rwork[(((iv2tsn + i) - 1) - 1)];
                        slartgs(b22e[(i - 1)], b22d[i], mu, &mut t1_, &mut t2_);
                        rwork[(((iv2tcs + i) - 1) - 1)] = t1_;
                        rwork[(((iv2tsn + i) - 1) - 1)] = t2_;
                    }
                }
                temp =
                    ((rwork[((iv1tcs + i) - 1)] * b11d[i]) + (rwork[((iv1tsn + i) - 1)] * b11e[i]));
                b11e[i] =
                    ((rwork[((iv1tcs + i) - 1)] * b11e[i]) - (rwork[((iv1tsn + i) - 1)] * b11d[i]));
                b11d[i] = temp;
                b11bulge = (rwork[((iv1tsn + i) - 1)] * b11d[(i + 1)]);
                b11d[(i + 1)] *= rwork[((iv1tcs + i) - 1)];
                temp =
                    ((rwork[((iv1tcs + i) - 1)] * b21d[i]) + (rwork[((iv1tsn + i) - 1)] * b21e[i]));
                b21e[i] =
                    ((rwork[((iv1tcs + i) - 1)] * b21e[i]) - (rwork[((iv1tsn + i) - 1)] * b21d[i]));
                b21d[i] = temp;
                b21bulge = (rwork[((iv1tsn + i) - 1)] * b21d[(i + 1)]);
                b21d[(i + 1)] *= rwork[((iv1tcs + i) - 1)];
                temp = ((rwork[(((iv2tcs + i) - 1) - 1)] * b12e[(i - 1)])
                    + (rwork[(((iv2tsn + i) - 1) - 1)] * b12d[i]));
                b12d[i] = ((rwork[(((iv2tcs + i) - 1) - 1)] * b12d[i])
                    - (rwork[(((iv2tsn + i) - 1) - 1)] * b12e[(i - 1)]));
                b12e[(i - 1)] = temp;
                b12bulge = (rwork[(((iv2tsn + i) - 1) - 1)] * b12e[i]);
                b12e[i] *= rwork[(((iv2tcs + i) - 1) - 1)];
                temp = ((rwork[(((iv2tcs + i) - 1) - 1)] * b22e[(i - 1)])
                    + (rwork[(((iv2tsn + i) - 1) - 1)] * b22d[i]));
                b22d[i] = ((rwork[(((iv2tcs + i) - 1) - 1)] * b22d[i])
                    - (rwork[(((iv2tsn + i) - 1) - 1)] * b22e[(i - 1)]));
                b22e[(i - 1)] = temp;
                b22bulge = (rwork[(((iv2tsn + i) - 1) - 1)] * b22e[i]);
                b22e[i] *= rwork[(((iv2tcs + i) - 1) - 1)];
                x1 = (((phi[(i - 1)]).cos() * b11d[i]) + ((phi[(i - 1)]).sin() * b12e[(i - 1)]));
                x2 = (((phi[(i - 1)]).cos() * b11bulge) + ((phi[(i - 1)]).sin() * b12bulge));
                y1 = (((phi[(i - 1)]).cos() * b21d[i]) + ((phi[(i - 1)]).sin() * b22e[(i - 1)]));
                y2 = (((phi[(i - 1)]).cos() * b21bulge) + ((phi[(i - 1)]).sin() * b22bulge));
                theta[i] = (((y1 * y1) + (y2 * y2)).sqrt()).atan2(((x1 * x1) + (x2 * x2)).sqrt());
                restart11 = (((b11d[i] * b11d[i]) + (b11bulge * b11bulge))
                    <= ((thresh * fmax(fmax((b11e[i]).abs(), (b11d[(i + 1)]).abs()), unfl))
                        * (thresh * fmax(fmax((b11e[i]).abs(), (b11d[(i + 1)]).abs()), unfl))));
                restart12 = (((b12e[(i - 1)] * b12e[(i - 1)]) + (b12bulge * b12bulge))
                    <= ((thresh * fmax(fmax((b12d[i]).abs(), (b12e[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b12d[i]).abs(), (b12e[i]).abs()), unfl))));
                restart21 = (((b21d[i] * b21d[i]) + (b21bulge * b21bulge))
                    <= ((thresh * fmax(fmax((b21e[i]).abs(), (b21d[(i + 1)]).abs()), unfl))
                        * (thresh * fmax(fmax((b21e[i]).abs(), (b21d[(i + 1)]).abs()), unfl))));
                restart22 = (((b22e[(i - 1)] * b22e[(i - 1)]) + (b22bulge * b22bulge))
                    <= ((thresh * fmax(fmax((b22d[i]).abs(), (b22e[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b22d[i]).abs(), (b22e[i]).abs()), unfl))));
                if (!(restart11) && !(restart12)) {
                    {
                        let mut t1_ = rwork[((iu1sn + i) - 1)];
                        let mut t2_ = rwork[((iu1cs + i) - 1)];
                        slartgp(x2, x1, &mut t1_, &mut t2_, &mut r_);
                        rwork[((iu1sn + i) - 1)] = t1_;
                        rwork[((iu1cs + i) - 1)] = t2_;
                    }
                } else if (!(restart11) && restart12) {
                    {
                        let mut t1_ = rwork[((iu1sn + i) - 1)];
                        let mut t2_ = rwork[((iu1cs + i) - 1)];
                        slartgp(b11bulge, b11d[i], &mut t1_, &mut t2_, &mut r_);
                        rwork[((iu1sn + i) - 1)] = t1_;
                        rwork[((iu1cs + i) - 1)] = t2_;
                    }
                } else if (restart11 && !(restart12)) {
                    {
                        let mut t1_ = rwork[((iu1sn + i) - 1)];
                        let mut t2_ = rwork[((iu1cs + i) - 1)];
                        slartgp(b12bulge, b12e[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        rwork[((iu1sn + i) - 1)] = t1_;
                        rwork[((iu1cs + i) - 1)] = t2_;
                    }
                } else if (mu <= nu) {
                    {
                        let mut t1_ = rwork[((iu1cs + i) - 1)];
                        let mut t2_ = rwork[((iu1sn + i) - 1)];
                        slartgs(b11e[i], b11d[(i + 1)], mu, &mut t1_, &mut t2_);
                        rwork[((iu1cs + i) - 1)] = t1_;
                        rwork[((iu1sn + i) - 1)] = t2_;
                    }
                } else {
                    {
                        let mut t1_ = rwork[((iu1cs + i) - 1)];
                        let mut t2_ = rwork[((iu1sn + i) - 1)];
                        slartgs(b12d[i], b12e[i], nu, &mut t1_, &mut t2_);
                        rwork[((iu1cs + i) - 1)] = t1_;
                        rwork[((iu1sn + i) - 1)] = t2_;
                    }
                }
                if (!(restart21) && !(restart22)) {
                    {
                        let mut t1_ = rwork[((iu2sn + i) - 1)];
                        let mut t2_ = rwork[((iu2cs + i) - 1)];
                        slartgp(y2, y1, &mut t1_, &mut t2_, &mut r_);
                        rwork[((iu2sn + i) - 1)] = t1_;
                        rwork[((iu2cs + i) - 1)] = t2_;
                    }
                } else if (!(restart21) && restart22) {
                    {
                        let mut t1_ = rwork[((iu2sn + i) - 1)];
                        let mut t2_ = rwork[((iu2cs + i) - 1)];
                        slartgp(b21bulge, b21d[i], &mut t1_, &mut t2_, &mut r_);
                        rwork[((iu2sn + i) - 1)] = t1_;
                        rwork[((iu2cs + i) - 1)] = t2_;
                    }
                } else if (restart21 && !(restart22)) {
                    {
                        let mut t1_ = rwork[((iu2sn + i) - 1)];
                        let mut t2_ = rwork[((iu2cs + i) - 1)];
                        slartgp(b22bulge, b22e[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        rwork[((iu2sn + i) - 1)] = t1_;
                        rwork[((iu2cs + i) - 1)] = t2_;
                    }
                } else if (nu < mu) {
                    {
                        let mut t1_ = rwork[((iu2cs + i) - 1)];
                        let mut t2_ = rwork[((iu2sn + i) - 1)];
                        slartgs(b21e[i], b21d[(i + 1)], nu, &mut t1_, &mut t2_);
                        rwork[((iu2cs + i) - 1)] = t1_;
                        rwork[((iu2sn + i) - 1)] = t2_;
                    }
                } else {
                    {
                        let mut t1_ = rwork[((iu2cs + i) - 1)];
                        let mut t2_ = rwork[((iu2sn + i) - 1)];
                        slartgs(b22d[i], b22e[i], mu, &mut t1_, &mut t2_);
                        rwork[((iu2cs + i) - 1)] = t1_;
                        rwork[((iu2sn + i) - 1)] = t2_;
                    }
                }
                rwork[((iu2cs + i) - 1)] = -(rwork[((iu2cs + i) - 1)]);
                rwork[((iu2sn + i) - 1)] = -(rwork[((iu2sn + i) - 1)]);
                temp = ((rwork[((iu1cs + i) - 1)] * b11e[i])
                    + (rwork[((iu1sn + i) - 1)] * b11d[(i + 1)]));
                b11d[(i + 1)] = ((rwork[((iu1cs + i) - 1)] * b11d[(i + 1)])
                    - (rwork[((iu1sn + i) - 1)] * b11e[i]));
                b11e[i] = temp;
                if (i < (imax - 1)) {
                    b11bulge = (rwork[((iu1sn + i) - 1)] * b11e[(i + 1)]);
                    b11e[(i + 1)] *= rwork[((iu1cs + i) - 1)];
                }
                temp = ((rwork[((iu2cs + i) - 1)] * b21e[i])
                    + (rwork[((iu2sn + i) - 1)] * b21d[(i + 1)]));
                b21d[(i + 1)] = ((rwork[((iu2cs + i) - 1)] * b21d[(i + 1)])
                    - (rwork[((iu2sn + i) - 1)] * b21e[i]));
                b21e[i] = temp;
                if (i < (imax - 1)) {
                    b21bulge = (rwork[((iu2sn + i) - 1)] * b21e[(i + 1)]);
                    b21e[(i + 1)] *= rwork[((iu2cs + i) - 1)];
                }
                temp =
                    ((rwork[((iu1cs + i) - 1)] * b12d[i]) + (rwork[((iu1sn + i) - 1)] * b12e[i]));
                b12e[i] =
                    ((rwork[((iu1cs + i) - 1)] * b12e[i]) - (rwork[((iu1sn + i) - 1)] * b12d[i]));
                b12d[i] = temp;
                b12bulge = (rwork[((iu1sn + i) - 1)] * b12d[(i + 1)]);
                b12d[(i + 1)] *= rwork[((iu1cs + i) - 1)];
                temp =
                    ((rwork[((iu2cs + i) - 1)] * b22d[i]) + (rwork[((iu2sn + i) - 1)] * b22e[i]));
                b22e[i] =
                    ((rwork[((iu2cs + i) - 1)] * b22e[i]) - (rwork[((iu2sn + i) - 1)] * b22d[i]));
                b22d[i] = temp;
                b22bulge = (rwork[((iu2sn + i) - 1)] * b22d[(i + 1)]);
                b22d[(i + 1)] *= rwork[((iu2cs + i) - 1)];
                i += st_;
            }
        }
        x1 = (((theta[(imax - 1)]).sin() * b11e[(imax - 1)])
            + ((theta[(imax - 1)]).cos() * b21e[(imax - 1)]));
        y1 = (((theta[(imax - 1)]).sin() * b12d[(imax - 1)])
            + ((theta[(imax - 1)]).cos() * b22d[(imax - 1)]));
        y2 = (((theta[(imax - 1)]).sin() * b12bulge) + ((theta[(imax - 1)]).cos() * b22bulge));
        phi[(imax - 1)] = ((x1).abs()).atan2(((y1 * y1) + (y2 * y2)).sqrt());
        restart12 = (((b12d[(imax - 1)] * b12d[(imax - 1)]) + (b12bulge * b12bulge))
            <= ((thresh * fmax((b12e[(imax - 1)]).abs(), unfl))
                * (thresh * fmax((b12e[(imax - 1)]).abs(), unfl))));
        restart22 = (((b22d[(imax - 1)] * b22d[(imax - 1)]) + (b22bulge * b22bulge))
            <= ((thresh * fmax((b22e[(imax - 1)]).abs(), unfl))
                * (thresh * fmax((b22e[(imax - 1)]).abs(), unfl))));
        if (!(restart12) && !(restart22)) {
            {
                let mut t1_ = rwork[(((iv2tsn + imax) - 1) - 1)];
                let mut t2_ = rwork[(((iv2tcs + imax) - 1) - 1)];
                slartgp(y2, y1, &mut t1_, &mut t2_, &mut r_);
                rwork[(((iv2tsn + imax) - 1) - 1)] = t1_;
                rwork[(((iv2tcs + imax) - 1) - 1)] = t2_;
            }
        } else if (!(restart12) && restart22) {
            {
                let mut t1_ = rwork[(((iv2tsn + imax) - 1) - 1)];
                let mut t2_ = rwork[(((iv2tcs + imax) - 1) - 1)];
                slartgp(b12bulge, b12d[(imax - 1)], &mut t1_, &mut t2_, &mut r_);
                rwork[(((iv2tsn + imax) - 1) - 1)] = t1_;
                rwork[(((iv2tcs + imax) - 1) - 1)] = t2_;
            }
        } else if (restart12 && !(restart22)) {
            {
                let mut t1_ = rwork[(((iv2tsn + imax) - 1) - 1)];
                let mut t2_ = rwork[(((iv2tcs + imax) - 1) - 1)];
                slartgp(b22bulge, b22d[(imax - 1)], &mut t1_, &mut t2_, &mut r_);
                rwork[(((iv2tsn + imax) - 1) - 1)] = t1_;
                rwork[(((iv2tcs + imax) - 1) - 1)] = t2_;
            }
        } else if (nu < mu) {
            {
                let mut t1_ = rwork[(((iv2tcs + imax) - 1) - 1)];
                let mut t2_ = rwork[(((iv2tsn + imax) - 1) - 1)];
                slartgs(b12e[(imax - 1)], b12d[imax], nu, &mut t1_, &mut t2_);
                rwork[(((iv2tcs + imax) - 1) - 1)] = t1_;
                rwork[(((iv2tsn + imax) - 1) - 1)] = t2_;
            }
        } else {
            {
                let mut t1_ = rwork[(((iv2tcs + imax) - 1) - 1)];
                let mut t2_ = rwork[(((iv2tsn + imax) - 1) - 1)];
                slartgs(b22e[(imax - 1)], b22d[imax], mu, &mut t1_, &mut t2_);
                rwork[(((iv2tcs + imax) - 1) - 1)] = t1_;
                rwork[(((iv2tsn + imax) - 1) - 1)] = t2_;
            }
        }
        temp = ((rwork[(((iv2tcs + imax) - 1) - 1)] * b12e[(imax - 1)])
            + (rwork[(((iv2tsn + imax) - 1) - 1)] * b12d[imax]));
        b12d[imax] = ((rwork[(((iv2tcs + imax) - 1) - 1)] * b12d[imax])
            - (rwork[(((iv2tsn + imax) - 1) - 1)] * b12e[(imax - 1)]));
        b12e[(imax - 1)] = temp;
        temp = ((rwork[(((iv2tcs + imax) - 1) - 1)] * b22e[(imax - 1)])
            + (rwork[(((iv2tsn + imax) - 1) - 1)] * b22d[imax]));
        b22d[imax] = ((rwork[(((iv2tcs + imax) - 1) - 1)] * b22d[imax])
            - (rwork[(((iv2tsn + imax) - 1) - 1)] * b22e[(imax - 1)]));
        b22e[(imax - 1)] = temp;
        if wantu1 {
            if colmajor {
                {
                    let w2_ = vwin(
                        rwork,
                        (((iu1cs + imin) - 1) - 1),
                        rwork.len() as i32 - (((iu1cs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        rwork,
                        (((iu1sn + imin) - 1) - 1),
                        rwork.len() as i32 - (((iu1sn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldu1).max(1),
                        (((u1.len() as i32 - (1 - 1 + (imin - 1) * (u1.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu1).max(1)
                            - 1)
                            / (ldu1).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + (imin - 1) * (u1.get_shape()[0] as i32)).max(0) as usize)
                                .min(u1.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, ((imax - imin) + 1)))) as usize,
                        );
                        clasr(
                            Side::Right,
                            Pivot::Variable,
                            Direct::Forward,
                            p,
                            ((imax - imin) + 1),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut u1.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu1,
                        )?;
                    }
                }
            } else {
                {
                    let w2_ = vwin(
                        rwork,
                        (((iu1cs + imin) - 1) - 1),
                        rwork.len() as i32 - (((iu1cs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        rwork,
                        (((iu1sn + imin) - 1) - 1),
                        rwork.len() as i32 - (((iu1sn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldu1).max(1),
                        (((u1.len() as i32 - (imin - 1 + (1 - 1) * (u1.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu1).max(1)
                            - 1)
                            / (ldu1).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((imin - 1 + (1 - 1) * (u1.get_shape()[0] as i32)).max(0) as usize)
                                .min(u1.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (p)))) as usize,
                        );
                        clasr(
                            Side::Left,
                            Pivot::Variable,
                            Direct::Forward,
                            ((imax - imin) + 1),
                            p,
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut u1.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu1,
                        )?;
                    }
                }
            }
        }
        if wantu2 {
            if colmajor {
                {
                    let w2_ = vwin(
                        rwork,
                        (((iu2cs + imin) - 1) - 1),
                        rwork.len() as i32 - (((iu2cs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        rwork,
                        (((iu2sn + imin) - 1) - 1),
                        rwork.len() as i32 - (((iu2sn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldu2).max(1),
                        (((u2.len() as i32 - (1 - 1 + (imin - 1) * (u2.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu2).max(1)
                            - 1)
                            / (ldu2).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + (imin - 1) * (u2.get_shape()[0] as i32)).max(0) as usize)
                                .min(u2.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, ((imax - imin) + 1)))) as usize,
                        );
                        clasr(
                            Side::Right,
                            Pivot::Variable,
                            Direct::Forward,
                            (m - p),
                            ((imax - imin) + 1),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut u2.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu2,
                        )?;
                    }
                }
            } else {
                {
                    let w2_ = vwin(
                        rwork,
                        (((iu2cs + imin) - 1) - 1),
                        rwork.len() as i32 - (((iu2cs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        rwork,
                        (((iu2sn + imin) - 1) - 1),
                        rwork.len() as i32 - (((iu2sn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldu2).max(1),
                        (((u2.len() as i32 - (imin - 1 + (1 - 1) * (u2.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu2).max(1)
                            - 1)
                            / (ldu2).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((imin - 1 + (1 - 1) * (u2.get_shape()[0] as i32)).max(0) as usize)
                                .min(u2.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (m - p)))) as usize,
                        );
                        clasr(
                            Side::Left,
                            Pivot::Variable,
                            Direct::Forward,
                            ((imax - imin) + 1),
                            (m - p),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut u2.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu2,
                        )?;
                    }
                }
            }
        }
        if wantv1t {
            if colmajor {
                {
                    let w2_ = vwin(
                        rwork,
                        (((iv1tcs + imin) - 1) - 1),
                        rwork.len() as i32 - (((iv1tcs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        rwork,
                        (((iv1tsn + imin) - 1) - 1),
                        rwork.len() as i32 - (((iv1tsn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldv1t).max(1),
                        (((v1t.len() as i32 - (imin - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv1t).max(1)
                            - 1)
                            / (ldv1t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((imin - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)).max(0) as usize)
                                .min(v1t.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (q)))) as usize,
                        );
                        clasr(
                            Side::Left,
                            Pivot::Variable,
                            Direct::Forward,
                            ((imax - imin) + 1),
                            q,
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut v1t.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv1t,
                        )?;
                    }
                }
            } else {
                {
                    let w2_ = vwin(
                        rwork,
                        (((iv1tcs + imin) - 1) - 1),
                        rwork.len() as i32 - (((iv1tcs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        rwork,
                        (((iv1tsn + imin) - 1) - 1),
                        rwork.len() as i32 - (((iv1tsn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldv1t).max(1),
                        (((v1t.len() as i32 - (1 - 1 + (imin - 1) * (v1t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv1t).max(1)
                            - 1)
                            / (ldv1t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + (imin - 1) * (v1t.get_shape()[0] as i32)).max(0) as usize)
                                .min(v1t.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, ((imax - imin) + 1)))) as usize,
                        );
                        clasr(
                            Side::Right,
                            Pivot::Variable,
                            Direct::Forward,
                            q,
                            ((imax - imin) + 1),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut v1t.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv1t,
                        )?;
                    }
                }
            }
        }
        if wantv2t {
            if colmajor {
                {
                    let w2_ = vwin(
                        rwork,
                        (((iv2tcs + imin) - 1) - 1),
                        rwork.len() as i32 - (((iv2tcs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        rwork,
                        (((iv2tsn + imin) - 1) - 1),
                        rwork.len() as i32 - (((iv2tsn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldv2t).max(1),
                        (((v2t.len() as i32 - (imin - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv2t).max(1)
                            - 1)
                            / (ldv2t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((imin - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)).max(0) as usize)
                                .min(v2t.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (m - q)))) as usize,
                        );
                        clasr(
                            Side::Left,
                            Pivot::Variable,
                            Direct::Forward,
                            ((imax - imin) + 1),
                            (m - q),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut v2t.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv2t,
                        )?;
                    }
                }
            } else {
                {
                    let w2_ = vwin(
                        rwork,
                        (((iv2tcs + imin) - 1) - 1),
                        rwork.len() as i32 - (((iv2tcs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        rwork,
                        (((iv2tsn + imin) - 1) - 1),
                        rwork.len() as i32 - (((iv2tsn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldv2t).max(1),
                        (((v2t.len() as i32 - (1 - 1 + (imin - 1) * (v2t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv2t).max(1)
                            - 1)
                            / (ldv2t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + (imin - 1) * (v2t.get_shape()[0] as i32)).max(0) as usize)
                                .min(v2t.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, ((imax - imin) + 1)))) as usize,
                        );
                        clasr(
                            Side::Right,
                            Pivot::Variable,
                            Direct::Forward,
                            (m - q),
                            ((imax - imin) + 1),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut v2t.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv2t,
                        )?;
                    }
                }
            }
        }
        if ((b11e[(imax - 1)] + b21e[(imax - 1)]) > fr(0)) {
            b11d[imax] = -(b11d[imax]);
            b21d[imax] = -(b21d[imax]);
            if wantv1t {
                if colmajor {
                    {
                        let ow2_ = (imax - 1 + (1 - 1) * (v1t.get_shape()[0] as i32));

                        cscal(
                            q,
                            T::new(lit(-1.0), lit(0.0)),
                            &mut wview(v1t.get_data_mut(), ow2_),
                            ldv1t,
                        );
                    }
                } else {
                    {
                        let ow2_ = (1 - 1 + (imax - 1) * (v1t.get_shape()[0] as i32));

                        cscal(
                            q,
                            T::new(lit(-1.0), lit(0.0)),
                            &mut wview(v1t.get_data_mut(), ow2_),
                            1,
                        );
                    }
                }
            }
        }
        x1 =
            (((phi[(imax - 1)]).cos() * b11d[imax]) + ((phi[(imax - 1)]).sin() * b12e[(imax - 1)]));
        y1 =
            (((phi[(imax - 1)]).cos() * b21d[imax]) + ((phi[(imax - 1)]).sin() * b22e[(imax - 1)]));
        theta[imax] = ((y1).abs()).atan2((x1).abs());
        if ((b11d[imax] + b12e[(imax - 1)]) < fr(0)) {
            b12d[imax] = -(b12d[imax]);
            if wantu1 {
                if colmajor {
                    {
                        let ow2_ = (1 - 1 + (imax - 1) * (u1.get_shape()[0] as i32));

                        cscal(
                            p,
                            T::new(lit(-1.0), lit(0.0)),
                            &mut wview(u1.get_data_mut(), ow2_),
                            1,
                        );
                    }
                } else {
                    {
                        let ow2_ = (imax - 1 + (1 - 1) * (u1.get_shape()[0] as i32));

                        cscal(
                            p,
                            T::new(lit(-1.0), lit(0.0)),
                            &mut wview(u1.get_data_mut(), ow2_),
                            ldu1,
                        );
                    }
                }
            }
        }
        if ((b21d[imax] + b22e[(imax - 1)]) > fr(0)) {
            b22d[imax] = -(b22d[imax]);
            if wantu2 {
                if colmajor {
                    {
                        let ow2_ = (1 - 1 + (imax - 1) * (u2.get_shape()[0] as i32));

                        cscal(
                            (m - p),
                            T::new(lit(-1.0), lit(0.0)),
                            &mut wview(u2.get_data_mut(), ow2_),
                            1,
                        );
                    }
                } else {
                    {
                        let ow2_ = (imax - 1 + (1 - 1) * (u2.get_shape()[0] as i32));

                        cscal(
                            (m - p),
                            T::new(lit(-1.0), lit(0.0)),
                            &mut wview(u2.get_data_mut(), ow2_),
                            ldu2,
                        );
                    }
                }
            }
        }
        if ((b12d[imax] + b22d[imax]) < fr(0)) && wantv2t {
            if colmajor {
                {
                    let ow2_ = (imax - 1 + (1 - 1) * (v2t.get_shape()[0] as i32));

                    cscal(
                        (m - q),
                        T::new(lit(-1.0), lit(0.0)),
                        &mut wview(v2t.get_data_mut(), ow2_),
                        ldv2t,
                    );
                }
            } else {
                {
                    let ow2_ = (1 - 1 + (imax - 1) * (v2t.get_shape()[0] as i32));

                    cscal(
                        (m - q),
                        T::new(lit(-1.0), lit(0.0)),
                        &mut wview(v2t.get_data_mut(), ow2_),
                        1,
                    );
                }
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (imin, imax, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (theta[i] < thresh) {
                    theta[i] = zero;
                } else if (theta[i] > (lit(1.5707963267948966) - thresh)) {
                    theta[i] = lit(1.5707963267948966);
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (imin, (imax - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (phi[i] < thresh) {
                    phi[i] = zero;
                } else if (phi[i] > (lit(1.5707963267948966) - thresh)) {
                    phi[i] = lit(1.5707963267948966);
                }
                i += st_;
            }
        }
        if (imax > 1) {
            while (phi[(imax - 1)] == zero) {
                imax -= 1;
                if (imax <= 1) {
                    break;
                }
            }
        }
        if (imin > (imax - 1)) {
            imin = (imax - 1);
        }
        if (imin > 1) {
            while (phi[(imin - 1)] != zero) {
                imin -= 1;
                if (imin <= 1) {
                    break;
                }
            }
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            mini = i;
            thetamin = theta[i];
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), q, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    if (theta[j] < thetamin) {
                        mini = j;
                        thetamin = theta[j];
                    }
                    j += st_;
                }
            }
            if (mini != i) {
                theta[mini] = theta[i];
                theta[i] = thetamin;
                if colmajor {
                    if wantu1 {
                        {
                            let ow2_ = (1 - 1 + (i - 1) * (u1.get_shape()[0] as i32));
                            let ow4_ = (1 - 1 + (mini - 1) * (u1.get_shape()[0] as i32));
                            let [pw2_, pw4_] = split_windows(u1.get_data_mut(), [ow2_, ow4_]);

                            cswap(p, &mut wview(pw2_, 0), 1, &mut wview(pw4_, 0), 1);
                        }
                    }
                    if wantu2 {
                        {
                            let ow2_ = (1 - 1 + (i - 1) * (u2.get_shape()[0] as i32));
                            let ow4_ = (1 - 1 + (mini - 1) * (u2.get_shape()[0] as i32));
                            let [pw2_, pw4_] = split_windows(u2.get_data_mut(), [ow2_, ow4_]);

                            cswap((m - p), &mut wview(pw2_, 0), 1, &mut wview(pw4_, 0), 1);
                        }
                    }
                    if wantv1t {
                        {
                            let w2_n = (1 + (((q) - 1) * i32::abs(ldv1t))).max(1);
                            let mut w2_ = swin(
                                v1t,
                                (i - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)),
                                q,
                                ldv1t,
                            );
                            let w2_o = w2_.clone();
                            let w4_n = (1 + (((q) - 1) * i32::abs(ldv1t))).max(1);
                            let mut w4_ = swin(
                                v1t,
                                (mini - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)),
                                q,
                                ldv1t,
                            );
                            let w4_o = w4_.clone();
                            cswap(
                                q,
                                &mut w2_,
                                i32::signum(ldv1t),
                                &mut w4_,
                                i32::signum(ldv1t),
                            );
                            sput_(
                                v1t,
                                (i - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)),
                                q,
                                ldv1t,
                                &w2_,
                                &w2_o,
                            );
                            sput_(
                                v1t,
                                (mini - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)),
                                q,
                                ldv1t,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                    if wantv2t {
                        {
                            let w2_n = (1 + (((m - q) - 1) * i32::abs(ldv2t))).max(1);
                            let mut w2_ = swin(
                                v2t,
                                (i - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)),
                                (m - q),
                                ldv2t,
                            );
                            let w2_o = w2_.clone();
                            let w4_n = (1 + (((m - q) - 1) * i32::abs(ldv2t))).max(1);
                            let mut w4_ = swin(
                                v2t,
                                (mini - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)),
                                (m - q),
                                ldv2t,
                            );
                            let w4_o = w4_.clone();
                            cswap(
                                (m - q),
                                &mut w2_,
                                i32::signum(ldv2t),
                                &mut w4_,
                                i32::signum(ldv2t),
                            );
                            sput_(
                                v2t,
                                (i - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)),
                                (m - q),
                                ldv2t,
                                &w2_,
                                &w2_o,
                            );
                            sput_(
                                v2t,
                                (mini - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)),
                                (m - q),
                                ldv2t,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                } else {
                    if wantu1 {
                        {
                            let w2_n = (1 + (((p) - 1) * i32::abs(ldu1))).max(1);
                            let mut w2_ =
                                swin(u1, (i - 1 + (1 - 1) * (u1.get_shape()[0] as i32)), p, ldu1);
                            let w2_o = w2_.clone();
                            let w4_n = (1 + (((p) - 1) * i32::abs(ldu1))).max(1);
                            let mut w4_ = swin(
                                u1,
                                (mini - 1 + (1 - 1) * (u1.get_shape()[0] as i32)),
                                p,
                                ldu1,
                            );
                            let w4_o = w4_.clone();
                            cswap(p, &mut w2_, i32::signum(ldu1), &mut w4_, i32::signum(ldu1));
                            sput_(
                                u1,
                                (i - 1 + (1 - 1) * (u1.get_shape()[0] as i32)),
                                p,
                                ldu1,
                                &w2_,
                                &w2_o,
                            );
                            sput_(
                                u1,
                                (mini - 1 + (1 - 1) * (u1.get_shape()[0] as i32)),
                                p,
                                ldu1,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                    if wantu2 {
                        {
                            let w2_n = (1 + (((m - p) - 1) * i32::abs(ldu2))).max(1);
                            let mut w2_ = swin(
                                u2,
                                (i - 1 + (1 - 1) * (u2.get_shape()[0] as i32)),
                                (m - p),
                                ldu2,
                            );
                            let w2_o = w2_.clone();
                            let w4_n = (1 + (((m - p) - 1) * i32::abs(ldu2))).max(1);
                            let mut w4_ = swin(
                                u2,
                                (mini - 1 + (1 - 1) * (u2.get_shape()[0] as i32)),
                                (m - p),
                                ldu2,
                            );
                            let w4_o = w4_.clone();
                            cswap(
                                (m - p),
                                &mut w2_,
                                i32::signum(ldu2),
                                &mut w4_,
                                i32::signum(ldu2),
                            );
                            sput_(
                                u2,
                                (i - 1 + (1 - 1) * (u2.get_shape()[0] as i32)),
                                (m - p),
                                ldu2,
                                &w2_,
                                &w2_o,
                            );
                            sput_(
                                u2,
                                (mini - 1 + (1 - 1) * (u2.get_shape()[0] as i32)),
                                (m - p),
                                ldu2,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                    if wantv1t {
                        {
                            let ow2_ = (1 - 1 + (i - 1) * (v1t.get_shape()[0] as i32));
                            let ow4_ = (1 - 1 + (mini - 1) * (v1t.get_shape()[0] as i32));
                            let [pw2_, pw4_] = split_windows(v1t.get_data_mut(), [ow2_, ow4_]);

                            cswap(q, &mut wview(pw2_, 0), 1, &mut wview(pw4_, 0), 1);
                        }
                    }
                    if wantv2t {
                        {
                            let ow2_ = (1 - 1 + (i - 1) * (v2t.get_shape()[0] as i32));
                            let ow4_ = (1 - 1 + (mini - 1) * (v2t.get_shape()[0] as i32));
                            let [pw2_, pw4_] = split_windows(v2t.get_data_mut(), [ow2_, ow4_]);

                            cswap((m - q), &mut wview(pw2_, 0), 1, &mut wview(pw4_, 0), 1);
                        }
                    }
                }
            }
            i += st_;
        }
    }
    {
        return Ok(toi(rwork[1_i32].real_part()));
    }

    Ok(toi(rwork[1_i32].real_part()))
}

/// Complex Single Precision implementation of `cbbcsd`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn cbbcsd(
    jobu1: bool,
    jobu2: bool,
    jobv1t: bool,
    jobv2t: bool,
    trans: Trans,
    m: i32,
    p: i32,
    q: i32,
    mut theta: &mut Fa<f32>,
    mut phi: &mut Fa<f32>,
    mut u1: &mut Fa<Complex<f32>>,
    ldu1: i32,
    mut u2: &mut Fa<Complex<f32>>,
    ldu2: i32,
    mut v1t: &mut Fa<Complex<f32>>,
    ldv1t: i32,
    mut v2t: &mut Fa<Complex<f32>>,
    ldv2t: i32,
    mut b11d: &mut Fa<f32>,
    mut b11e: &mut Fa<f32>,
    mut b12d: &mut Fa<f32>,
    mut b12e: &mut Fa<f32>,
    mut b21d: &mut Fa<f32>,
    mut b21e: &mut Fa<f32>,
    mut b22d: &mut Fa<f32>,
    mut b22e: &mut Fa<f32>,
    mut rwork: &mut Fa<f32>,
) -> Result<i32> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut lrwork: i32 = 0;
    let mut colmajor: bool = false;
    let mut lquery: bool = false;
    let mut restart11: bool = false;
    let mut restart12: bool = false;
    let mut restart21: bool = false;
    let mut restart22: bool = false;
    let mut wantu1: bool = false;
    let mut wantu2: bool = false;
    let mut wantv1t: bool = false;
    let mut wantv2t: bool = false;
    let mut i: i32 = 0;
    let mut imin: i32 = 0;
    let mut imax: i32 = 0;
    let mut iter: i32 = 0;
    let mut iu1cs: i32 = 0;
    let mut iu1sn: i32 = 0;
    let mut iu2cs: i32 = 0;
    let mut iu2sn: i32 = 0;
    let mut iv1tcs: i32 = 0;
    let mut iv1tsn: i32 = 0;
    let mut iv2tcs: i32 = 0;
    let mut iv2tsn: i32 = 0;
    let mut j: i32 = 0;
    let mut lrworkmin: i32 = 0;
    let mut lrworkopt: i32 = 0;
    let mut maxit: i32 = 0;
    let mut mini: i32 = 0;
    let mut b11bulge: f32 = zero;
    let mut b12bulge: f32 = zero;
    let mut b21bulge: f32 = zero;
    let mut b22bulge: f32 = zero;
    let mut dummy: f32 = zero;
    let mut eps: f32 = zero;
    let mut mu: f32 = zero;
    let mut nu: f32 = zero;
    let mut r_: f32 = zero;
    let mut sigma11: f32 = zero;
    let mut sigma21: f32 = zero;
    let mut temp: f32 = zero;
    let mut thetamax: f32 = zero;
    let mut thetamin: f32 = zero;
    let mut thresh: f32 = zero;
    let mut tol: f32 = zero;
    let mut tolmul: f32 = zero;
    let mut unfl: f32 = zero;
    let mut x1: f32 = zero;
    let mut x2: f32 = zero;
    let mut y1: f32 = zero;
    let mut y2: f32 = zero;
    lrwork = rwork.len() as i32;
    info = 0;
    lquery = (lrwork == -(1));
    wantu1 = jobu1;
    wantu2 = jobu2;
    wantv1t = jobv1t;
    wantv2t = jobv2t;
    colmajor = !(trans == Trans::Transpose);
    if (m < 0) {
        info = -(6);
    } else if ((p < 0) || (p > m)) {
        info = -(7);
    } else if ((q < 0) || (q > m)) {
        info = -(8);
    } else if (((q > p) || (q > (m - p))) || (q > (m - q))) {
        info = -(8);
    } else if (wantu1 && (ldu1 < p)) {
        info = -(12);
    } else if (wantu2 && (ldu2 < (m - p))) {
        info = -(14);
    } else if (wantv1t && (ldv1t < q)) {
        info = -(16);
    } else if (wantv2t && (ldv2t < (m - q))) {
        info = -(18);
    }
    if ((info == 0) && (q == 0)) {
        lrworkmin = 1;
        rwork[1_i32] = fr(lrworkmin);
        {
            return Ok(info);
        }
    }
    if (info == 0) {
        iu1cs = 1;
        iu1sn = (iu1cs + q);
        iu2cs = (iu1sn + q);
        iu2sn = (iu2cs + q);
        iv1tcs = (iu2sn + q);
        iv1tsn = (iv1tcs + q);
        iv2tcs = (iv1tsn + q);
        iv2tsn = (iv2tcs + q);
        lrworkopt = ((iv2tsn + q) - 1);
        lrworkmin = lrworkopt;
        rwork[1_i32] = fr(lrworkopt);
        if ((lrwork < lrworkmin) && !(lquery)) {
            info = -(28);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(info);
        }
    } else if lquery {
        {
            return Ok(info);
        }
    }
    eps = slamch(MachineParam::Eps);
    unfl = slamch(MachineParam::SafeMin);
    tolmul = fmax(lit(10.0), fmin(lit(100.0), (eps).powf(lit(-0.125))));
    tol = (tolmul * eps);
    thresh = fmax(tol, (fr((6 * q) * q) * unfl));
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (theta[i] < thresh) {
                theta[i] = zero;
            } else if (theta[i] > (lit(1.5707963267948966) - thresh)) {
                theta[i] = lit(1.5707963267948966);
            }
            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (q - 1), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (phi[i] < thresh) {
                phi[i] = zero;
            } else if (phi[i] > (lit(1.5707963267948966) - thresh)) {
                phi[i] = lit(1.5707963267948966);
            }
            i += st_;
        }
    }
    imax = q;
    while (imax > 1) {
        if (phi[(imax - 1)] != zero) {
            break;
        }
        imax -= 1;
    }
    imin = (imax - 1);
    if (imin > 1) {
        while (phi[(imin - 1)] != zero) {
            imin -= 1;
            if (imin <= 1) {
                break;
            }
        }
    }
    maxit = ((6 * q) * q);
    iter = 0;
    while (imax > 1) {
        b11d[imin] = (theta[imin]).cos();
        b21d[imin] = -((theta[imin]).sin());
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (imin, (imax - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                b11e[i] = -((theta[i]).sin() * (phi[i]).sin());
                b11d[(i + 1)] = ((theta[(i + 1)]).cos() * (phi[i]).cos());
                b12d[i] = ((theta[i]).sin() * (phi[i]).cos());
                b12e[i] = ((theta[(i + 1)]).cos() * (phi[i]).sin());
                b21e[i] = -((theta[i]).cos() * (phi[i]).sin());
                b21d[(i + 1)] = -((theta[(i + 1)]).sin() * (phi[i]).cos());
                b22d[i] = ((theta[i]).cos() * (phi[i]).cos());
                b22e[i] = -((theta[(i + 1)]).sin() * (phi[i]).sin());
                i += st_;
            }
        }
        b12d[imax] = (theta[imax]).sin();
        b22d[imax] = (theta[imax]).cos();
        if (iter > maxit) {
            info = 0;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    if (phi[i] != zero) {
                        info += 1;
                    }
                    i += st_;
                }
            }
            {
                return Ok(info);
            }
        }
        iter = ((iter + imax) - imin);
        thetamax = theta[imin];
        thetamin = theta[imin];
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((imin + 1), imax, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (theta[i] > thetamax) {
                    thetamax = theta[i];
                }
                if (theta[i] < thetamin) {
                    thetamin = theta[i];
                }
                i += st_;
            }
        }
        if (thetamax > (lit(1.5707963267948966) - thresh)) {
            mu = zero;
            nu = one;
        } else if (thetamin < thresh) {
            mu = one;
            nu = zero;
        } else {
            {
                slas2(
                    b11d[(imax - 1)],
                    b11e[(imax - 1)],
                    b11d[imax],
                    &mut sigma11,
                    &mut dummy,
                );
            }
            {
                slas2(
                    b21d[(imax - 1)],
                    b21e[(imax - 1)],
                    b21d[imax],
                    &mut sigma21,
                    &mut dummy,
                );
            }
            if (sigma11 <= sigma21) {
                mu = sigma11;
                nu = (one - (mu * mu)).sqrt();
                if (mu < thresh) {
                    mu = zero;
                    nu = one;
                }
            } else {
                nu = sigma21;
                mu = (one - (nu * nu)).sqrt();
                if (nu < thresh) {
                    mu = one;
                    nu = zero;
                }
            }
        }
        if (mu <= nu) {
            {
                let mut t1_ = rwork[((iv1tcs + imin) - 1)];
                let mut t2_ = rwork[((iv1tsn + imin) - 1)];
                slartgs(b11d[imin], b11e[imin], mu, &mut t1_, &mut t2_);
                rwork[((iv1tcs + imin) - 1)] = t1_;
                rwork[((iv1tsn + imin) - 1)] = t2_;
            }
        } else {
            {
                let mut t1_ = rwork[((iv1tcs + imin) - 1)];
                let mut t2_ = rwork[((iv1tsn + imin) - 1)];
                slartgs(b21d[imin], b21e[imin], nu, &mut t1_, &mut t2_);
                rwork[((iv1tcs + imin) - 1)] = t1_;
                rwork[((iv1tsn + imin) - 1)] = t2_;
            }
        }
        temp = ((rwork[((iv1tcs + imin) - 1)] * b11d[imin])
            + (rwork[((iv1tsn + imin) - 1)] * b11e[imin]));
        b11e[imin] = ((rwork[((iv1tcs + imin) - 1)] * b11e[imin])
            - (rwork[((iv1tsn + imin) - 1)] * b11d[imin]));
        b11d[imin] = temp;
        b11bulge = (rwork[((iv1tsn + imin) - 1)] * b11d[(imin + 1)]);
        b11d[(imin + 1)] *= rwork[((iv1tcs + imin) - 1)];
        temp = ((rwork[((iv1tcs + imin) - 1)] * b21d[imin])
            + (rwork[((iv1tsn + imin) - 1)] * b21e[imin]));
        b21e[imin] = ((rwork[((iv1tcs + imin) - 1)] * b21e[imin])
            - (rwork[((iv1tsn + imin) - 1)] * b21d[imin]));
        b21d[imin] = temp;
        b21bulge = (rwork[((iv1tsn + imin) - 1)] * b21d[(imin + 1)]);
        b21d[(imin + 1)] *= rwork[((iv1tcs + imin) - 1)];
        theta[imin] = (((b21d[imin] * b21d[imin]) + (b21bulge * b21bulge)).sqrt())
            .atan2(((b11d[imin] * b11d[imin]) + (b11bulge * b11bulge)).sqrt());
        if (((b11d[imin] * b11d[imin]) + (b11bulge * b11bulge))
            > ((thresh * fmax(fmax((b11d[imin]).abs(), (b11d[(imin + 1)]).abs()), unfl))
                * (thresh * fmax(fmax((b11d[imin]).abs(), (b11d[(imin + 1)]).abs()), unfl))))
        {
            {
                let mut t1_ = rwork[((iu1sn + imin) - 1)];
                let mut t2_ = rwork[((iu1cs + imin) - 1)];
                slartgp(b11bulge, b11d[imin], &mut t1_, &mut t2_, &mut r_);
                rwork[((iu1sn + imin) - 1)] = t1_;
                rwork[((iu1cs + imin) - 1)] = t2_;
            }
        } else if (mu <= nu) {
            {
                let mut t1_ = rwork[((iu1cs + imin) - 1)];
                let mut t2_ = rwork[((iu1sn + imin) - 1)];
                slartgs(b11e[imin], b11d[(imin + 1)], mu, &mut t1_, &mut t2_);
                rwork[((iu1cs + imin) - 1)] = t1_;
                rwork[((iu1sn + imin) - 1)] = t2_;
            }
        } else {
            {
                let mut t1_ = rwork[((iu1cs + imin) - 1)];
                let mut t2_ = rwork[((iu1sn + imin) - 1)];
                slartgs(b12d[imin], b12e[imin], nu, &mut t1_, &mut t2_);
                rwork[((iu1cs + imin) - 1)] = t1_;
                rwork[((iu1sn + imin) - 1)] = t2_;
            }
        }
        if (((b21d[imin] * b21d[imin]) + (b21bulge * b21bulge))
            > ((thresh * fmax(fmax((b21d[imin]).abs(), (b21d[(imin + 1)]).abs()), unfl))
                * (thresh * fmax(fmax((b21d[imin]).abs(), (b21d[(imin + 1)]).abs()), unfl))))
        {
            {
                let mut t1_ = rwork[((iu2sn + imin) - 1)];
                let mut t2_ = rwork[((iu2cs + imin) - 1)];
                slartgp(b21bulge, b21d[imin], &mut t1_, &mut t2_, &mut r_);
                rwork[((iu2sn + imin) - 1)] = t1_;
                rwork[((iu2cs + imin) - 1)] = t2_;
            }
        } else if (nu < mu) {
            {
                let mut t1_ = rwork[((iu2cs + imin) - 1)];
                let mut t2_ = rwork[((iu2sn + imin) - 1)];
                slartgs(b21e[imin], b21d[(imin + 1)], nu, &mut t1_, &mut t2_);
                rwork[((iu2cs + imin) - 1)] = t1_;
                rwork[((iu2sn + imin) - 1)] = t2_;
            }
        } else {
            {
                let mut t1_ = rwork[((iu2cs + imin) - 1)];
                let mut t2_ = rwork[((iu2sn + imin) - 1)];
                slartgs(b22d[imin], b22e[imin], mu, &mut t1_, &mut t2_);
                rwork[((iu2cs + imin) - 1)] = t1_;
                rwork[((iu2sn + imin) - 1)] = t2_;
            }
        }
        rwork[((iu2cs + imin) - 1)] = -(rwork[((iu2cs + imin) - 1)]);
        rwork[((iu2sn + imin) - 1)] = -(rwork[((iu2sn + imin) - 1)]);
        temp = ((rwork[((iu1cs + imin) - 1)] * b11e[imin])
            + (rwork[((iu1sn + imin) - 1)] * b11d[(imin + 1)]));
        b11d[(imin + 1)] = ((rwork[((iu1cs + imin) - 1)] * b11d[(imin + 1)])
            - (rwork[((iu1sn + imin) - 1)] * b11e[imin]));
        b11e[imin] = temp;
        if (imax > (imin + 1)) {
            b11bulge = (rwork[((iu1sn + imin) - 1)] * b11e[(imin + 1)]);
            b11e[(imin + 1)] *= rwork[((iu1cs + imin) - 1)];
        }
        temp = ((rwork[((iu1cs + imin) - 1)] * b12d[imin])
            + (rwork[((iu1sn + imin) - 1)] * b12e[imin]));
        b12e[imin] = ((rwork[((iu1cs + imin) - 1)] * b12e[imin])
            - (rwork[((iu1sn + imin) - 1)] * b12d[imin]));
        b12d[imin] = temp;
        b12bulge = (rwork[((iu1sn + imin) - 1)] * b12d[(imin + 1)]);
        b12d[(imin + 1)] *= rwork[((iu1cs + imin) - 1)];
        temp = ((rwork[((iu2cs + imin) - 1)] * b21e[imin])
            + (rwork[((iu2sn + imin) - 1)] * b21d[(imin + 1)]));
        b21d[(imin + 1)] = ((rwork[((iu2cs + imin) - 1)] * b21d[(imin + 1)])
            - (rwork[((iu2sn + imin) - 1)] * b21e[imin]));
        b21e[imin] = temp;
        if (imax > (imin + 1)) {
            b21bulge = (rwork[((iu2sn + imin) - 1)] * b21e[(imin + 1)]);
            b21e[(imin + 1)] *= rwork[((iu2cs + imin) - 1)];
        }
        temp = ((rwork[((iu2cs + imin) - 1)] * b22d[imin])
            + (rwork[((iu2sn + imin) - 1)] * b22e[imin]));
        b22e[imin] = ((rwork[((iu2cs + imin) - 1)] * b22e[imin])
            - (rwork[((iu2sn + imin) - 1)] * b22d[imin]));
        b22d[imin] = temp;
        b22bulge = (rwork[((iu2sn + imin) - 1)] * b22d[(imin + 1)]);
        b22d[(imin + 1)] *= rwork[((iu2cs + imin) - 1)];
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((imin + 1), (imax - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                x1 = (((theta[(i - 1)]).sin() * b11e[(i - 1)])
                    + ((theta[(i - 1)]).cos() * b21e[(i - 1)]));
                x2 = (((theta[(i - 1)]).sin() * b11bulge) + ((theta[(i - 1)]).cos() * b21bulge));
                y1 = (((theta[(i - 1)]).sin() * b12d[(i - 1)])
                    + ((theta[(i - 1)]).cos() * b22d[(i - 1)]));
                y2 = (((theta[(i - 1)]).sin() * b12bulge) + ((theta[(i - 1)]).cos() * b22bulge));
                phi[(i - 1)] =
                    (((x1 * x1) + (x2 * x2)).sqrt()).atan2(((y1 * y1) + (y2 * y2)).sqrt());
                restart11 = (((b11e[(i - 1)] * b11e[(i - 1)]) + (b11bulge * b11bulge))
                    <= ((thresh * fmax(fmax((b11d[(i - 1)]).abs(), (b11d[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b11d[(i - 1)]).abs(), (b11d[i]).abs()), unfl))));
                restart21 = (((b21e[(i - 1)] * b21e[(i - 1)]) + (b21bulge * b21bulge))
                    <= ((thresh * fmax(fmax((b21d[(i - 1)]).abs(), (b21d[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b21d[(i - 1)]).abs(), (b21d[i]).abs()), unfl))));
                restart12 = (((b12d[(i - 1)] * b12d[(i - 1)]) + (b12bulge * b12bulge))
                    <= ((thresh * fmax(fmax((b12e[(i - 1)]).abs(), (b12d[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b12e[(i - 1)]).abs(), (b12d[i]).abs()), unfl))));
                restart22 = (((b22d[(i - 1)] * b22d[(i - 1)]) + (b22bulge * b22bulge))
                    <= ((thresh * fmax(fmax((b22e[(i - 1)]).abs(), (b22d[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b22e[(i - 1)]).abs(), (b22d[i]).abs()), unfl))));
                if (!(restart11) && !(restart21)) {
                    {
                        let mut t1_ = rwork[((iv1tsn + i) - 1)];
                        let mut t2_ = rwork[((iv1tcs + i) - 1)];
                        slartgp(x2, x1, &mut t1_, &mut t2_, &mut r_);
                        rwork[((iv1tsn + i) - 1)] = t1_;
                        rwork[((iv1tcs + i) - 1)] = t2_;
                    }
                } else if (!(restart11) && restart21) {
                    {
                        let mut t1_ = rwork[((iv1tsn + i) - 1)];
                        let mut t2_ = rwork[((iv1tcs + i) - 1)];
                        slartgp(b11bulge, b11e[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        rwork[((iv1tsn + i) - 1)] = t1_;
                        rwork[((iv1tcs + i) - 1)] = t2_;
                    }
                } else if (restart11 && !(restart21)) {
                    {
                        let mut t1_ = rwork[((iv1tsn + i) - 1)];
                        let mut t2_ = rwork[((iv1tcs + i) - 1)];
                        slartgp(b21bulge, b21e[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        rwork[((iv1tsn + i) - 1)] = t1_;
                        rwork[((iv1tcs + i) - 1)] = t2_;
                    }
                } else if (mu <= nu) {
                    {
                        let mut t1_ = rwork[((iv1tcs + i) - 1)];
                        let mut t2_ = rwork[((iv1tsn + i) - 1)];
                        slartgs(b11d[i], b11e[i], mu, &mut t1_, &mut t2_);
                        rwork[((iv1tcs + i) - 1)] = t1_;
                        rwork[((iv1tsn + i) - 1)] = t2_;
                    }
                } else {
                    {
                        let mut t1_ = rwork[((iv1tcs + i) - 1)];
                        let mut t2_ = rwork[((iv1tsn + i) - 1)];
                        slartgs(b21d[i], b21e[i], nu, &mut t1_, &mut t2_);
                        rwork[((iv1tcs + i) - 1)] = t1_;
                        rwork[((iv1tsn + i) - 1)] = t2_;
                    }
                }
                rwork[((iv1tcs + i) - 1)] = -(rwork[((iv1tcs + i) - 1)]);
                rwork[((iv1tsn + i) - 1)] = -(rwork[((iv1tsn + i) - 1)]);
                if (!(restart12) && !(restart22)) {
                    {
                        let mut t1_ = rwork[(((iv2tsn + i) - 1) - 1)];
                        let mut t2_ = rwork[(((iv2tcs + i) - 1) - 1)];
                        slartgp(y2, y1, &mut t1_, &mut t2_, &mut r_);
                        rwork[(((iv2tsn + i) - 1) - 1)] = t1_;
                        rwork[(((iv2tcs + i) - 1) - 1)] = t2_;
                    }
                } else if (!(restart12) && restart22) {
                    {
                        let mut t1_ = rwork[(((iv2tsn + i) - 1) - 1)];
                        let mut t2_ = rwork[(((iv2tcs + i) - 1) - 1)];
                        slartgp(b12bulge, b12d[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        rwork[(((iv2tsn + i) - 1) - 1)] = t1_;
                        rwork[(((iv2tcs + i) - 1) - 1)] = t2_;
                    }
                } else if (restart12 && !(restart22)) {
                    {
                        let mut t1_ = rwork[(((iv2tsn + i) - 1) - 1)];
                        let mut t2_ = rwork[(((iv2tcs + i) - 1) - 1)];
                        slartgp(b22bulge, b22d[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        rwork[(((iv2tsn + i) - 1) - 1)] = t1_;
                        rwork[(((iv2tcs + i) - 1) - 1)] = t2_;
                    }
                } else if (nu < mu) {
                    {
                        let mut t1_ = rwork[(((iv2tcs + i) - 1) - 1)];
                        let mut t2_ = rwork[(((iv2tsn + i) - 1) - 1)];
                        slartgs(b12e[(i - 1)], b12d[i], nu, &mut t1_, &mut t2_);
                        rwork[(((iv2tcs + i) - 1) - 1)] = t1_;
                        rwork[(((iv2tsn + i) - 1) - 1)] = t2_;
                    }
                } else {
                    {
                        let mut t1_ = rwork[(((iv2tcs + i) - 1) - 1)];
                        let mut t2_ = rwork[(((iv2tsn + i) - 1) - 1)];
                        slartgs(b22e[(i - 1)], b22d[i], mu, &mut t1_, &mut t2_);
                        rwork[(((iv2tcs + i) - 1) - 1)] = t1_;
                        rwork[(((iv2tsn + i) - 1) - 1)] = t2_;
                    }
                }
                temp =
                    ((rwork[((iv1tcs + i) - 1)] * b11d[i]) + (rwork[((iv1tsn + i) - 1)] * b11e[i]));
                b11e[i] =
                    ((rwork[((iv1tcs + i) - 1)] * b11e[i]) - (rwork[((iv1tsn + i) - 1)] * b11d[i]));
                b11d[i] = temp;
                b11bulge = (rwork[((iv1tsn + i) - 1)] * b11d[(i + 1)]);
                b11d[(i + 1)] *= rwork[((iv1tcs + i) - 1)];
                temp =
                    ((rwork[((iv1tcs + i) - 1)] * b21d[i]) + (rwork[((iv1tsn + i) - 1)] * b21e[i]));
                b21e[i] =
                    ((rwork[((iv1tcs + i) - 1)] * b21e[i]) - (rwork[((iv1tsn + i) - 1)] * b21d[i]));
                b21d[i] = temp;
                b21bulge = (rwork[((iv1tsn + i) - 1)] * b21d[(i + 1)]);
                b21d[(i + 1)] *= rwork[((iv1tcs + i) - 1)];
                temp = ((rwork[(((iv2tcs + i) - 1) - 1)] * b12e[(i - 1)])
                    + (rwork[(((iv2tsn + i) - 1) - 1)] * b12d[i]));
                b12d[i] = ((rwork[(((iv2tcs + i) - 1) - 1)] * b12d[i])
                    - (rwork[(((iv2tsn + i) - 1) - 1)] * b12e[(i - 1)]));
                b12e[(i - 1)] = temp;
                b12bulge = (rwork[(((iv2tsn + i) - 1) - 1)] * b12e[i]);
                b12e[i] *= rwork[(((iv2tcs + i) - 1) - 1)];
                temp = ((rwork[(((iv2tcs + i) - 1) - 1)] * b22e[(i - 1)])
                    + (rwork[(((iv2tsn + i) - 1) - 1)] * b22d[i]));
                b22d[i] = ((rwork[(((iv2tcs + i) - 1) - 1)] * b22d[i])
                    - (rwork[(((iv2tsn + i) - 1) - 1)] * b22e[(i - 1)]));
                b22e[(i - 1)] = temp;
                b22bulge = (rwork[(((iv2tsn + i) - 1) - 1)] * b22e[i]);
                b22e[i] *= rwork[(((iv2tcs + i) - 1) - 1)];
                x1 = (((phi[(i - 1)]).cos() * b11d[i]) + ((phi[(i - 1)]).sin() * b12e[(i - 1)]));
                x2 = (((phi[(i - 1)]).cos() * b11bulge) + ((phi[(i - 1)]).sin() * b12bulge));
                y1 = (((phi[(i - 1)]).cos() * b21d[i]) + ((phi[(i - 1)]).sin() * b22e[(i - 1)]));
                y2 = (((phi[(i - 1)]).cos() * b21bulge) + ((phi[(i - 1)]).sin() * b22bulge));
                theta[i] = (((y1 * y1) + (y2 * y2)).sqrt()).atan2(((x1 * x1) + (x2 * x2)).sqrt());
                restart11 = (((b11d[i] * b11d[i]) + (b11bulge * b11bulge))
                    <= ((thresh * fmax(fmax((b11e[i]).abs(), (b11d[(i + 1)]).abs()), unfl))
                        * (thresh * fmax(fmax((b11e[i]).abs(), (b11d[(i + 1)]).abs()), unfl))));
                restart12 = (((b12e[(i - 1)] * b12e[(i - 1)]) + (b12bulge * b12bulge))
                    <= ((thresh * fmax(fmax((b12d[i]).abs(), (b12e[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b12d[i]).abs(), (b12e[i]).abs()), unfl))));
                restart21 = (((b21d[i] * b21d[i]) + (b21bulge * b21bulge))
                    <= ((thresh * fmax(fmax((b21e[i]).abs(), (b21d[(i + 1)]).abs()), unfl))
                        * (thresh * fmax(fmax((b21e[i]).abs(), (b21d[(i + 1)]).abs()), unfl))));
                restart22 = (((b22e[(i - 1)] * b22e[(i - 1)]) + (b22bulge * b22bulge))
                    <= ((thresh * fmax(fmax((b22d[i]).abs(), (b22e[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b22d[i]).abs(), (b22e[i]).abs()), unfl))));
                if (!(restart11) && !(restart12)) {
                    {
                        let mut t1_ = rwork[((iu1sn + i) - 1)];
                        let mut t2_ = rwork[((iu1cs + i) - 1)];
                        slartgp(x2, x1, &mut t1_, &mut t2_, &mut r_);
                        rwork[((iu1sn + i) - 1)] = t1_;
                        rwork[((iu1cs + i) - 1)] = t2_;
                    }
                } else if (!(restart11) && restart12) {
                    {
                        let mut t1_ = rwork[((iu1sn + i) - 1)];
                        let mut t2_ = rwork[((iu1cs + i) - 1)];
                        slartgp(b11bulge, b11d[i], &mut t1_, &mut t2_, &mut r_);
                        rwork[((iu1sn + i) - 1)] = t1_;
                        rwork[((iu1cs + i) - 1)] = t2_;
                    }
                } else if (restart11 && !(restart12)) {
                    {
                        let mut t1_ = rwork[((iu1sn + i) - 1)];
                        let mut t2_ = rwork[((iu1cs + i) - 1)];
                        slartgp(b12bulge, b12e[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        rwork[((iu1sn + i) - 1)] = t1_;
                        rwork[((iu1cs + i) - 1)] = t2_;
                    }
                } else if (mu <= nu) {
                    {
                        let mut t1_ = rwork[((iu1cs + i) - 1)];
                        let mut t2_ = rwork[((iu1sn + i) - 1)];
                        slartgs(b11e[i], b11d[(i + 1)], mu, &mut t1_, &mut t2_);
                        rwork[((iu1cs + i) - 1)] = t1_;
                        rwork[((iu1sn + i) - 1)] = t2_;
                    }
                } else {
                    {
                        let mut t1_ = rwork[((iu1cs + i) - 1)];
                        let mut t2_ = rwork[((iu1sn + i) - 1)];
                        slartgs(b12d[i], b12e[i], nu, &mut t1_, &mut t2_);
                        rwork[((iu1cs + i) - 1)] = t1_;
                        rwork[((iu1sn + i) - 1)] = t2_;
                    }
                }
                if (!(restart21) && !(restart22)) {
                    {
                        let mut t1_ = rwork[((iu2sn + i) - 1)];
                        let mut t2_ = rwork[((iu2cs + i) - 1)];
                        slartgp(y2, y1, &mut t1_, &mut t2_, &mut r_);
                        rwork[((iu2sn + i) - 1)] = t1_;
                        rwork[((iu2cs + i) - 1)] = t2_;
                    }
                } else if (!(restart21) && restart22) {
                    {
                        let mut t1_ = rwork[((iu2sn + i) - 1)];
                        let mut t2_ = rwork[((iu2cs + i) - 1)];
                        slartgp(b21bulge, b21d[i], &mut t1_, &mut t2_, &mut r_);
                        rwork[((iu2sn + i) - 1)] = t1_;
                        rwork[((iu2cs + i) - 1)] = t2_;
                    }
                } else if (restart21 && !(restart22)) {
                    {
                        let mut t1_ = rwork[((iu2sn + i) - 1)];
                        let mut t2_ = rwork[((iu2cs + i) - 1)];
                        slartgp(b22bulge, b22e[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        rwork[((iu2sn + i) - 1)] = t1_;
                        rwork[((iu2cs + i) - 1)] = t2_;
                    }
                } else if (nu < mu) {
                    {
                        let mut t1_ = rwork[((iu2cs + i) - 1)];
                        let mut t2_ = rwork[((iu2sn + i) - 1)];
                        slartgs(b21e[i], b21d[(i + 1)], nu, &mut t1_, &mut t2_);
                        rwork[((iu2cs + i) - 1)] = t1_;
                        rwork[((iu2sn + i) - 1)] = t2_;
                    }
                } else {
                    {
                        let mut t1_ = rwork[((iu2cs + i) - 1)];
                        let mut t2_ = rwork[((iu2sn + i) - 1)];
                        slartgs(b22d[i], b22e[i], mu, &mut t1_, &mut t2_);
                        rwork[((iu2cs + i) - 1)] = t1_;
                        rwork[((iu2sn + i) - 1)] = t2_;
                    }
                }
                rwork[((iu2cs + i) - 1)] = -(rwork[((iu2cs + i) - 1)]);
                rwork[((iu2sn + i) - 1)] = -(rwork[((iu2sn + i) - 1)]);
                temp = ((rwork[((iu1cs + i) - 1)] * b11e[i])
                    + (rwork[((iu1sn + i) - 1)] * b11d[(i + 1)]));
                b11d[(i + 1)] = ((rwork[((iu1cs + i) - 1)] * b11d[(i + 1)])
                    - (rwork[((iu1sn + i) - 1)] * b11e[i]));
                b11e[i] = temp;
                if (i < (imax - 1)) {
                    b11bulge = (rwork[((iu1sn + i) - 1)] * b11e[(i + 1)]);
                    b11e[(i + 1)] *= rwork[((iu1cs + i) - 1)];
                }
                temp = ((rwork[((iu2cs + i) - 1)] * b21e[i])
                    + (rwork[((iu2sn + i) - 1)] * b21d[(i + 1)]));
                b21d[(i + 1)] = ((rwork[((iu2cs + i) - 1)] * b21d[(i + 1)])
                    - (rwork[((iu2sn + i) - 1)] * b21e[i]));
                b21e[i] = temp;
                if (i < (imax - 1)) {
                    b21bulge = (rwork[((iu2sn + i) - 1)] * b21e[(i + 1)]);
                    b21e[(i + 1)] *= rwork[((iu2cs + i) - 1)];
                }
                temp =
                    ((rwork[((iu1cs + i) - 1)] * b12d[i]) + (rwork[((iu1sn + i) - 1)] * b12e[i]));
                b12e[i] =
                    ((rwork[((iu1cs + i) - 1)] * b12e[i]) - (rwork[((iu1sn + i) - 1)] * b12d[i]));
                b12d[i] = temp;
                b12bulge = (rwork[((iu1sn + i) - 1)] * b12d[(i + 1)]);
                b12d[(i + 1)] *= rwork[((iu1cs + i) - 1)];
                temp =
                    ((rwork[((iu2cs + i) - 1)] * b22d[i]) + (rwork[((iu2sn + i) - 1)] * b22e[i]));
                b22e[i] =
                    ((rwork[((iu2cs + i) - 1)] * b22e[i]) - (rwork[((iu2sn + i) - 1)] * b22d[i]));
                b22d[i] = temp;
                b22bulge = (rwork[((iu2sn + i) - 1)] * b22d[(i + 1)]);
                b22d[(i + 1)] *= rwork[((iu2cs + i) - 1)];
                i += st_;
            }
        }
        x1 = (((theta[(imax - 1)]).sin() * b11e[(imax - 1)])
            + ((theta[(imax - 1)]).cos() * b21e[(imax - 1)]));
        y1 = (((theta[(imax - 1)]).sin() * b12d[(imax - 1)])
            + ((theta[(imax - 1)]).cos() * b22d[(imax - 1)]));
        y2 = (((theta[(imax - 1)]).sin() * b12bulge) + ((theta[(imax - 1)]).cos() * b22bulge));
        phi[(imax - 1)] = ((x1).abs()).atan2(((y1 * y1) + (y2 * y2)).sqrt());
        restart12 = (((b12d[(imax - 1)] * b12d[(imax - 1)]) + (b12bulge * b12bulge))
            <= ((thresh * fmax((b12e[(imax - 1)]).abs(), unfl))
                * (thresh * fmax((b12e[(imax - 1)]).abs(), unfl))));
        restart22 = (((b22d[(imax - 1)] * b22d[(imax - 1)]) + (b22bulge * b22bulge))
            <= ((thresh * fmax((b22e[(imax - 1)]).abs(), unfl))
                * (thresh * fmax((b22e[(imax - 1)]).abs(), unfl))));
        if (!(restart12) && !(restart22)) {
            {
                let mut t1_ = rwork[(((iv2tsn + imax) - 1) - 1)];
                let mut t2_ = rwork[(((iv2tcs + imax) - 1) - 1)];
                slartgp(y2, y1, &mut t1_, &mut t2_, &mut r_);
                rwork[(((iv2tsn + imax) - 1) - 1)] = t1_;
                rwork[(((iv2tcs + imax) - 1) - 1)] = t2_;
            }
        } else if (!(restart12) && restart22) {
            {
                let mut t1_ = rwork[(((iv2tsn + imax) - 1) - 1)];
                let mut t2_ = rwork[(((iv2tcs + imax) - 1) - 1)];
                slartgp(b12bulge, b12d[(imax - 1)], &mut t1_, &mut t2_, &mut r_);
                rwork[(((iv2tsn + imax) - 1) - 1)] = t1_;
                rwork[(((iv2tcs + imax) - 1) - 1)] = t2_;
            }
        } else if (restart12 && !(restart22)) {
            {
                let mut t1_ = rwork[(((iv2tsn + imax) - 1) - 1)];
                let mut t2_ = rwork[(((iv2tcs + imax) - 1) - 1)];
                slartgp(b22bulge, b22d[(imax - 1)], &mut t1_, &mut t2_, &mut r_);
                rwork[(((iv2tsn + imax) - 1) - 1)] = t1_;
                rwork[(((iv2tcs + imax) - 1) - 1)] = t2_;
            }
        } else if (nu < mu) {
            {
                let mut t1_ = rwork[(((iv2tcs + imax) - 1) - 1)];
                let mut t2_ = rwork[(((iv2tsn + imax) - 1) - 1)];
                slartgs(b12e[(imax - 1)], b12d[imax], nu, &mut t1_, &mut t2_);
                rwork[(((iv2tcs + imax) - 1) - 1)] = t1_;
                rwork[(((iv2tsn + imax) - 1) - 1)] = t2_;
            }
        } else {
            {
                let mut t1_ = rwork[(((iv2tcs + imax) - 1) - 1)];
                let mut t2_ = rwork[(((iv2tsn + imax) - 1) - 1)];
                slartgs(b22e[(imax - 1)], b22d[imax], mu, &mut t1_, &mut t2_);
                rwork[(((iv2tcs + imax) - 1) - 1)] = t1_;
                rwork[(((iv2tsn + imax) - 1) - 1)] = t2_;
            }
        }
        temp = ((rwork[(((iv2tcs + imax) - 1) - 1)] * b12e[(imax - 1)])
            + (rwork[(((iv2tsn + imax) - 1) - 1)] * b12d[imax]));
        b12d[imax] = ((rwork[(((iv2tcs + imax) - 1) - 1)] * b12d[imax])
            - (rwork[(((iv2tsn + imax) - 1) - 1)] * b12e[(imax - 1)]));
        b12e[(imax - 1)] = temp;
        temp = ((rwork[(((iv2tcs + imax) - 1) - 1)] * b22e[(imax - 1)])
            + (rwork[(((iv2tsn + imax) - 1) - 1)] * b22d[imax]));
        b22d[imax] = ((rwork[(((iv2tcs + imax) - 1) - 1)] * b22d[imax])
            - (rwork[(((iv2tsn + imax) - 1) - 1)] * b22e[(imax - 1)]));
        b22e[(imax - 1)] = temp;
        if wantu1 {
            if colmajor {
                {
                    let w2_ = vwin(
                        rwork,
                        (((iu1cs + imin) - 1) - 1),
                        rwork.len() as i32 - (((iu1cs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        rwork,
                        (((iu1sn + imin) - 1) - 1),
                        rwork.len() as i32 - (((iu1sn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldu1).max(1),
                        (((u1.len() as i32 - (1 - 1 + (imin - 1) * (u1.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu1).max(1)
                            - 1)
                            / (ldu1).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + (imin - 1) * (u1.get_shape()[0] as i32)).max(0) as usize)
                                .min(u1.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, ((imax - imin) + 1)))) as usize,
                        );
                        clasr(
                            Side::Right,
                            Pivot::Variable,
                            Direct::Forward,
                            p,
                            ((imax - imin) + 1),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut u1.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu1,
                        )?;
                    }
                }
            } else {
                {
                    let w2_ = vwin(
                        rwork,
                        (((iu1cs + imin) - 1) - 1),
                        rwork.len() as i32 - (((iu1cs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        rwork,
                        (((iu1sn + imin) - 1) - 1),
                        rwork.len() as i32 - (((iu1sn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldu1).max(1),
                        (((u1.len() as i32 - (imin - 1 + (1 - 1) * (u1.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu1).max(1)
                            - 1)
                            / (ldu1).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((imin - 1 + (1 - 1) * (u1.get_shape()[0] as i32)).max(0) as usize)
                                .min(u1.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (p)))) as usize,
                        );
                        clasr(
                            Side::Left,
                            Pivot::Variable,
                            Direct::Forward,
                            ((imax - imin) + 1),
                            p,
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut u1.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu1,
                        )?;
                    }
                }
            }
        }
        if wantu2 {
            if colmajor {
                {
                    let w2_ = vwin(
                        rwork,
                        (((iu2cs + imin) - 1) - 1),
                        rwork.len() as i32 - (((iu2cs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        rwork,
                        (((iu2sn + imin) - 1) - 1),
                        rwork.len() as i32 - (((iu2sn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldu2).max(1),
                        (((u2.len() as i32 - (1 - 1 + (imin - 1) * (u2.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu2).max(1)
                            - 1)
                            / (ldu2).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + (imin - 1) * (u2.get_shape()[0] as i32)).max(0) as usize)
                                .min(u2.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, ((imax - imin) + 1)))) as usize,
                        );
                        clasr(
                            Side::Right,
                            Pivot::Variable,
                            Direct::Forward,
                            (m - p),
                            ((imax - imin) + 1),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut u2.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu2,
                        )?;
                    }
                }
            } else {
                {
                    let w2_ = vwin(
                        rwork,
                        (((iu2cs + imin) - 1) - 1),
                        rwork.len() as i32 - (((iu2cs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        rwork,
                        (((iu2sn + imin) - 1) - 1),
                        rwork.len() as i32 - (((iu2sn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldu2).max(1),
                        (((u2.len() as i32 - (imin - 1 + (1 - 1) * (u2.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu2).max(1)
                            - 1)
                            / (ldu2).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((imin - 1 + (1 - 1) * (u2.get_shape()[0] as i32)).max(0) as usize)
                                .min(u2.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (m - p)))) as usize,
                        );
                        clasr(
                            Side::Left,
                            Pivot::Variable,
                            Direct::Forward,
                            ((imax - imin) + 1),
                            (m - p),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut u2.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu2,
                        )?;
                    }
                }
            }
        }
        if wantv1t {
            if colmajor {
                {
                    let w2_ = vwin(
                        rwork,
                        (((iv1tcs + imin) - 1) - 1),
                        rwork.len() as i32 - (((iv1tcs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        rwork,
                        (((iv1tsn + imin) - 1) - 1),
                        rwork.len() as i32 - (((iv1tsn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldv1t).max(1),
                        (((v1t.len() as i32 - (imin - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv1t).max(1)
                            - 1)
                            / (ldv1t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((imin - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)).max(0) as usize)
                                .min(v1t.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (q)))) as usize,
                        );
                        clasr(
                            Side::Left,
                            Pivot::Variable,
                            Direct::Forward,
                            ((imax - imin) + 1),
                            q,
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut v1t.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv1t,
                        )?;
                    }
                }
            } else {
                {
                    let w2_ = vwin(
                        rwork,
                        (((iv1tcs + imin) - 1) - 1),
                        rwork.len() as i32 - (((iv1tcs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        rwork,
                        (((iv1tsn + imin) - 1) - 1),
                        rwork.len() as i32 - (((iv1tsn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldv1t).max(1),
                        (((v1t.len() as i32 - (1 - 1 + (imin - 1) * (v1t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv1t).max(1)
                            - 1)
                            / (ldv1t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + (imin - 1) * (v1t.get_shape()[0] as i32)).max(0) as usize)
                                .min(v1t.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, ((imax - imin) + 1)))) as usize,
                        );
                        clasr(
                            Side::Right,
                            Pivot::Variable,
                            Direct::Forward,
                            q,
                            ((imax - imin) + 1),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut v1t.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv1t,
                        )?;
                    }
                }
            }
        }
        if wantv2t {
            if colmajor {
                {
                    let w2_ = vwin(
                        rwork,
                        (((iv2tcs + imin) - 1) - 1),
                        rwork.len() as i32 - (((iv2tcs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        rwork,
                        (((iv2tsn + imin) - 1) - 1),
                        rwork.len() as i32 - (((iv2tsn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldv2t).max(1),
                        (((v2t.len() as i32 - (imin - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv2t).max(1)
                            - 1)
                            / (ldv2t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((imin - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)).max(0) as usize)
                                .min(v2t.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (m - q)))) as usize,
                        );
                        clasr(
                            Side::Left,
                            Pivot::Variable,
                            Direct::Forward,
                            ((imax - imin) + 1),
                            (m - q),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut v2t.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv2t,
                        )?;
                    }
                }
            } else {
                {
                    let w2_ = vwin(
                        rwork,
                        (((iv2tcs + imin) - 1) - 1),
                        rwork.len() as i32 - (((iv2tcs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        rwork,
                        (((iv2tsn + imin) - 1) - 1),
                        rwork.len() as i32 - (((iv2tsn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldv2t).max(1),
                        (((v2t.len() as i32 - (1 - 1 + (imin - 1) * (v2t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv2t).max(1)
                            - 1)
                            / (ldv2t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + (imin - 1) * (v2t.get_shape()[0] as i32)).max(0) as usize)
                                .min(v2t.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, ((imax - imin) + 1)))) as usize,
                        );
                        clasr(
                            Side::Right,
                            Pivot::Variable,
                            Direct::Forward,
                            (m - q),
                            ((imax - imin) + 1),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut v2t.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv2t,
                        )?;
                    }
                }
            }
        }
        if ((b11e[(imax - 1)] + b21e[(imax - 1)]) > fr(0)) {
            b11d[imax] = -(b11d[imax]);
            b21d[imax] = -(b21d[imax]);
            if wantv1t {
                if colmajor {
                    {
                        let ow2_ = (imax - 1 + (1 - 1) * (v1t.get_shape()[0] as i32));

                        cscal(
                            q,
                            T::new(lit(-1.0), lit(0.0)),
                            &mut wview(v1t.get_data_mut(), ow2_),
                            ldv1t,
                        );
                    }
                } else {
                    {
                        let ow2_ = (1 - 1 + (imax - 1) * (v1t.get_shape()[0] as i32));

                        cscal(
                            q,
                            T::new(lit(-1.0), lit(0.0)),
                            &mut wview(v1t.get_data_mut(), ow2_),
                            1,
                        );
                    }
                }
            }
        }
        x1 =
            (((phi[(imax - 1)]).cos() * b11d[imax]) + ((phi[(imax - 1)]).sin() * b12e[(imax - 1)]));
        y1 =
            (((phi[(imax - 1)]).cos() * b21d[imax]) + ((phi[(imax - 1)]).sin() * b22e[(imax - 1)]));
        theta[imax] = ((y1).abs()).atan2((x1).abs());
        if ((b11d[imax] + b12e[(imax - 1)]) < fr(0)) {
            b12d[imax] = -(b12d[imax]);
            if wantu1 {
                if colmajor {
                    {
                        let ow2_ = (1 - 1 + (imax - 1) * (u1.get_shape()[0] as i32));

                        cscal(
                            p,
                            T::new(lit(-1.0), lit(0.0)),
                            &mut wview(u1.get_data_mut(), ow2_),
                            1,
                        );
                    }
                } else {
                    {
                        let ow2_ = (imax - 1 + (1 - 1) * (u1.get_shape()[0] as i32));

                        cscal(
                            p,
                            T::new(lit(-1.0), lit(0.0)),
                            &mut wview(u1.get_data_mut(), ow2_),
                            ldu1,
                        );
                    }
                }
            }
        }
        if ((b21d[imax] + b22e[(imax - 1)]) > fr(0)) {
            b22d[imax] = -(b22d[imax]);
            if wantu2 {
                if colmajor {
                    {
                        let ow2_ = (1 - 1 + (imax - 1) * (u2.get_shape()[0] as i32));

                        cscal(
                            (m - p),
                            T::new(lit(-1.0), lit(0.0)),
                            &mut wview(u2.get_data_mut(), ow2_),
                            1,
                        );
                    }
                } else {
                    {
                        let ow2_ = (imax - 1 + (1 - 1) * (u2.get_shape()[0] as i32));

                        cscal(
                            (m - p),
                            T::new(lit(-1.0), lit(0.0)),
                            &mut wview(u2.get_data_mut(), ow2_),
                            ldu2,
                        );
                    }
                }
            }
        }
        if ((b12d[imax] + b22d[imax]) < fr(0)) && wantv2t {
            if colmajor {
                {
                    let ow2_ = (imax - 1 + (1 - 1) * (v2t.get_shape()[0] as i32));

                    cscal(
                        (m - q),
                        T::new(lit(-1.0), lit(0.0)),
                        &mut wview(v2t.get_data_mut(), ow2_),
                        ldv2t,
                    );
                }
            } else {
                {
                    let ow2_ = (1 - 1 + (imax - 1) * (v2t.get_shape()[0] as i32));

                    cscal(
                        (m - q),
                        T::new(lit(-1.0), lit(0.0)),
                        &mut wview(v2t.get_data_mut(), ow2_),
                        1,
                    );
                }
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (imin, imax, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (theta[i] < thresh) {
                    theta[i] = zero;
                } else if (theta[i] > (lit(1.5707963267948966) - thresh)) {
                    theta[i] = lit(1.5707963267948966);
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (imin, (imax - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (phi[i] < thresh) {
                    phi[i] = zero;
                } else if (phi[i] > (lit(1.5707963267948966) - thresh)) {
                    phi[i] = lit(1.5707963267948966);
                }
                i += st_;
            }
        }
        if (imax > 1) {
            while (phi[(imax - 1)] == zero) {
                imax -= 1;
                if (imax <= 1) {
                    break;
                }
            }
        }
        if (imin > (imax - 1)) {
            imin = (imax - 1);
        }
        if (imin > 1) {
            while (phi[(imin - 1)] != zero) {
                imin -= 1;
                if (imin <= 1) {
                    break;
                }
            }
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            mini = i;
            thetamin = theta[i];
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), q, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    if (theta[j] < thetamin) {
                        mini = j;
                        thetamin = theta[j];
                    }
                    j += st_;
                }
            }
            if (mini != i) {
                theta[mini] = theta[i];
                theta[i] = thetamin;
                if colmajor {
                    if wantu1 {
                        {
                            let ow2_ = (1 - 1 + (i - 1) * (u1.get_shape()[0] as i32));
                            let ow4_ = (1 - 1 + (mini - 1) * (u1.get_shape()[0] as i32));
                            let [pw2_, pw4_] = split_windows(u1.get_data_mut(), [ow2_, ow4_]);

                            cswap(p, &mut wview(pw2_, 0), 1, &mut wview(pw4_, 0), 1);
                        }
                    }
                    if wantu2 {
                        {
                            let ow2_ = (1 - 1 + (i - 1) * (u2.get_shape()[0] as i32));
                            let ow4_ = (1 - 1 + (mini - 1) * (u2.get_shape()[0] as i32));
                            let [pw2_, pw4_] = split_windows(u2.get_data_mut(), [ow2_, ow4_]);

                            cswap((m - p), &mut wview(pw2_, 0), 1, &mut wview(pw4_, 0), 1);
                        }
                    }
                    if wantv1t {
                        {
                            let w2_n = (1 + (((q) - 1) * i32::abs(ldv1t))).max(1);
                            let mut w2_ = swin(
                                v1t,
                                (i - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)),
                                q,
                                ldv1t,
                            );
                            let w2_o = w2_.clone();
                            let w4_n = (1 + (((q) - 1) * i32::abs(ldv1t))).max(1);
                            let mut w4_ = swin(
                                v1t,
                                (mini - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)),
                                q,
                                ldv1t,
                            );
                            let w4_o = w4_.clone();
                            cswap(
                                q,
                                &mut w2_,
                                i32::signum(ldv1t),
                                &mut w4_,
                                i32::signum(ldv1t),
                            );
                            sput_(
                                v1t,
                                (i - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)),
                                q,
                                ldv1t,
                                &w2_,
                                &w2_o,
                            );
                            sput_(
                                v1t,
                                (mini - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)),
                                q,
                                ldv1t,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                    if wantv2t {
                        {
                            let w2_n = (1 + (((m - q) - 1) * i32::abs(ldv2t))).max(1);
                            let mut w2_ = swin(
                                v2t,
                                (i - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)),
                                (m - q),
                                ldv2t,
                            );
                            let w2_o = w2_.clone();
                            let w4_n = (1 + (((m - q) - 1) * i32::abs(ldv2t))).max(1);
                            let mut w4_ = swin(
                                v2t,
                                (mini - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)),
                                (m - q),
                                ldv2t,
                            );
                            let w4_o = w4_.clone();
                            cswap(
                                (m - q),
                                &mut w2_,
                                i32::signum(ldv2t),
                                &mut w4_,
                                i32::signum(ldv2t),
                            );
                            sput_(
                                v2t,
                                (i - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)),
                                (m - q),
                                ldv2t,
                                &w2_,
                                &w2_o,
                            );
                            sput_(
                                v2t,
                                (mini - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)),
                                (m - q),
                                ldv2t,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                } else {
                    if wantu1 {
                        {
                            let w2_n = (1 + (((p) - 1) * i32::abs(ldu1))).max(1);
                            let mut w2_ =
                                swin(u1, (i - 1 + (1 - 1) * (u1.get_shape()[0] as i32)), p, ldu1);
                            let w2_o = w2_.clone();
                            let w4_n = (1 + (((p) - 1) * i32::abs(ldu1))).max(1);
                            let mut w4_ = swin(
                                u1,
                                (mini - 1 + (1 - 1) * (u1.get_shape()[0] as i32)),
                                p,
                                ldu1,
                            );
                            let w4_o = w4_.clone();
                            cswap(p, &mut w2_, i32::signum(ldu1), &mut w4_, i32::signum(ldu1));
                            sput_(
                                u1,
                                (i - 1 + (1 - 1) * (u1.get_shape()[0] as i32)),
                                p,
                                ldu1,
                                &w2_,
                                &w2_o,
                            );
                            sput_(
                                u1,
                                (mini - 1 + (1 - 1) * (u1.get_shape()[0] as i32)),
                                p,
                                ldu1,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                    if wantu2 {
                        {
                            let w2_n = (1 + (((m - p) - 1) * i32::abs(ldu2))).max(1);
                            let mut w2_ = swin(
                                u2,
                                (i - 1 + (1 - 1) * (u2.get_shape()[0] as i32)),
                                (m - p),
                                ldu2,
                            );
                            let w2_o = w2_.clone();
                            let w4_n = (1 + (((m - p) - 1) * i32::abs(ldu2))).max(1);
                            let mut w4_ = swin(
                                u2,
                                (mini - 1 + (1 - 1) * (u2.get_shape()[0] as i32)),
                                (m - p),
                                ldu2,
                            );
                            let w4_o = w4_.clone();
                            cswap(
                                (m - p),
                                &mut w2_,
                                i32::signum(ldu2),
                                &mut w4_,
                                i32::signum(ldu2),
                            );
                            sput_(
                                u2,
                                (i - 1 + (1 - 1) * (u2.get_shape()[0] as i32)),
                                (m - p),
                                ldu2,
                                &w2_,
                                &w2_o,
                            );
                            sput_(
                                u2,
                                (mini - 1 + (1 - 1) * (u2.get_shape()[0] as i32)),
                                (m - p),
                                ldu2,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                    if wantv1t {
                        {
                            let ow2_ = (1 - 1 + (i - 1) * (v1t.get_shape()[0] as i32));
                            let ow4_ = (1 - 1 + (mini - 1) * (v1t.get_shape()[0] as i32));
                            let [pw2_, pw4_] = split_windows(v1t.get_data_mut(), [ow2_, ow4_]);

                            cswap(q, &mut wview(pw2_, 0), 1, &mut wview(pw4_, 0), 1);
                        }
                    }
                    if wantv2t {
                        {
                            let ow2_ = (1 - 1 + (i - 1) * (v2t.get_shape()[0] as i32));
                            let ow4_ = (1 - 1 + (mini - 1) * (v2t.get_shape()[0] as i32));
                            let [pw2_, pw4_] = split_windows(v2t.get_data_mut(), [ow2_, ow4_]);

                            cswap((m - q), &mut wview(pw2_, 0), 1, &mut wview(pw4_, 0), 1);
                        }
                    }
                }
            }
            i += st_;
        }
    }
    {
        return Ok(info);
    }

    Ok(info)
}

/// Complex Double Precision implementation of `zbbcsd`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn zbbcsd_work_size(
    jobu1: bool,
    jobu2: bool,
    jobv1t: bool,
    jobv2t: bool,
    trans: Trans,
    m: i32,
    p: i32,
    q: i32,
    ldu1: i32,
    ldu2: i32,
    ldv1t: i32,
    ldv2t: i32,
) -> Result<i32> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut theta_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let theta = &mut theta_s;
    let mut phi_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let phi = &mut phi_s;
    let mut u1_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let u1 = &mut u1_s;
    let mut u2_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let u2 = &mut u2_s;
    let mut v1t_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let v1t = &mut v1t_s;
    let mut v2t_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let v2t = &mut v2t_s;
    let mut b11d_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let b11d = &mut b11d_s;
    let mut b11e_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let b11e = &mut b11e_s;
    let mut b12d_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let b12d = &mut b12d_s;
    let mut b12e_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let b12e = &mut b12e_s;
    let mut b21d_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let b21d = &mut b21d_s;
    let mut b21e_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let b21e = &mut b21e_s;
    let mut b22d_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let b22d = &mut b22d_s;
    let mut b22e_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let b22e = &mut b22e_s;
    let mut rwork_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let rwork = &mut rwork_s;
    let mut info: i32 = 0;
    let mut lrwork: i32 = 0;
    let mut colmajor: bool = false;
    let mut lquery: bool = false;
    let mut restart11: bool = false;
    let mut restart12: bool = false;
    let mut restart21: bool = false;
    let mut restart22: bool = false;
    let mut wantu1: bool = false;
    let mut wantu2: bool = false;
    let mut wantv1t: bool = false;
    let mut wantv2t: bool = false;
    let mut i: i32 = 0;
    let mut imin: i32 = 0;
    let mut imax: i32 = 0;
    let mut iter: i32 = 0;
    let mut iu1cs: i32 = 0;
    let mut iu1sn: i32 = 0;
    let mut iu2cs: i32 = 0;
    let mut iu2sn: i32 = 0;
    let mut iv1tcs: i32 = 0;
    let mut iv1tsn: i32 = 0;
    let mut iv2tcs: i32 = 0;
    let mut iv2tsn: i32 = 0;
    let mut j: i32 = 0;
    let mut lrworkmin: i32 = 0;
    let mut lrworkopt: i32 = 0;
    let mut maxit: i32 = 0;
    let mut mini: i32 = 0;
    let mut b11bulge: f64 = zero;
    let mut b12bulge: f64 = zero;
    let mut b21bulge: f64 = zero;
    let mut b22bulge: f64 = zero;
    let mut dummy: f64 = zero;
    let mut eps: f64 = zero;
    let mut mu: f64 = zero;
    let mut nu: f64 = zero;
    let mut r_: f64 = zero;
    let mut sigma11: f64 = zero;
    let mut sigma21: f64 = zero;
    let mut temp: f64 = zero;
    let mut thetamax: f64 = zero;
    let mut thetamin: f64 = zero;
    let mut thresh: f64 = zero;
    let mut tol: f64 = zero;
    let mut tolmul: f64 = zero;
    let mut unfl: f64 = zero;
    let mut x1: f64 = zero;
    let mut x2: f64 = zero;
    let mut y1: f64 = zero;
    let mut y2: f64 = zero;
    lrwork = -1;
    info = 0;
    lquery = (lrwork == -(1));
    wantu1 = jobu1;
    wantu2 = jobu2;
    wantv1t = jobv1t;
    wantv2t = jobv2t;
    colmajor = !(trans == Trans::Transpose);
    if (m < 0) {
        info = -(6);
    } else if ((p < 0) || (p > m)) {
        info = -(7);
    } else if ((q < 0) || (q > m)) {
        info = -(8);
    } else if (((q > p) || (q > (m - p))) || (q > (m - q))) {
        info = -(8);
    } else if (wantu1 && (ldu1 < p)) {
        info = -(12);
    } else if (wantu2 && (ldu2 < (m - p))) {
        info = -(14);
    } else if (wantv1t && (ldv1t < q)) {
        info = -(16);
    } else if (wantv2t && (ldv2t < (m - q))) {
        info = -(18);
    }
    if ((info == 0) && (q == 0)) {
        lrworkmin = 1;
        rwork[1_i32] = fr(lrworkmin);
        {
            return Ok(toi(rwork[1_i32].real_part()));
        }
    }
    if (info == 0) {
        iu1cs = 1;
        iu1sn = (iu1cs + q);
        iu2cs = (iu1sn + q);
        iu2sn = (iu2cs + q);
        iv1tcs = (iu2sn + q);
        iv1tsn = (iv1tcs + q);
        iv2tcs = (iv1tsn + q);
        iv2tsn = (iv2tcs + q);
        lrworkopt = ((iv2tsn + q) - 1);
        lrworkmin = lrworkopt;
        rwork[1_i32] = fr(lrworkopt);
        if ((lrwork < lrworkmin) && !(lquery)) {
            info = -(28);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(toi(rwork[1_i32].real_part()));
        }
    } else if lquery {
        {
            return Ok(toi(rwork[1_i32].real_part()));
        }
    }
    eps = dlamch(MachineParam::Eps);
    unfl = dlamch(MachineParam::SafeMin);
    tolmul = fmax(lit(10.0), fmin(lit(100.0), (eps).powf(lit(-0.125))));
    tol = (tolmul * eps);
    thresh = fmax(tol, (fr((6 * q) * q) * unfl));
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (theta[i] < thresh) {
                theta[i] = zero;
            } else if (theta[i] > (lit(1.5707963267948966) - thresh)) {
                theta[i] = lit(1.5707963267948966);
            }
            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (q - 1), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (phi[i] < thresh) {
                phi[i] = zero;
            } else if (phi[i] > (lit(1.5707963267948966) - thresh)) {
                phi[i] = lit(1.5707963267948966);
            }
            i += st_;
        }
    }
    imax = q;
    while (imax > 1) {
        if (phi[(imax - 1)] != zero) {
            break;
        }
        imax -= 1;
    }
    imin = (imax - 1);
    if (imin > 1) {
        while (phi[(imin - 1)] != zero) {
            imin -= 1;
            if (imin <= 1) {
                break;
            }
        }
    }
    maxit = ((6 * q) * q);
    iter = 0;
    while (imax > 1) {
        b11d[imin] = (theta[imin]).cos();
        b21d[imin] = -((theta[imin]).sin());
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (imin, (imax - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                b11e[i] = -((theta[i]).sin() * (phi[i]).sin());
                b11d[(i + 1)] = ((theta[(i + 1)]).cos() * (phi[i]).cos());
                b12d[i] = ((theta[i]).sin() * (phi[i]).cos());
                b12e[i] = ((theta[(i + 1)]).cos() * (phi[i]).sin());
                b21e[i] = -((theta[i]).cos() * (phi[i]).sin());
                b21d[(i + 1)] = -((theta[(i + 1)]).sin() * (phi[i]).cos());
                b22d[i] = ((theta[i]).cos() * (phi[i]).cos());
                b22e[i] = -((theta[(i + 1)]).sin() * (phi[i]).sin());
                i += st_;
            }
        }
        b12d[imax] = (theta[imax]).sin();
        b22d[imax] = (theta[imax]).cos();
        if (iter > maxit) {
            info = 0;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    if (phi[i] != zero) {
                        info += 1;
                    }
                    i += st_;
                }
            }
            {
                return Ok(toi(rwork[1_i32].real_part()));
            }
        }
        iter = ((iter + imax) - imin);
        thetamax = theta[imin];
        thetamin = theta[imin];
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((imin + 1), imax, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (theta[i] > thetamax) {
                    thetamax = theta[i];
                }
                if (theta[i] < thetamin) {
                    thetamin = theta[i];
                }
                i += st_;
            }
        }
        if (thetamax > (lit(1.5707963267948966) - thresh)) {
            mu = zero;
            nu = one;
        } else if (thetamin < thresh) {
            mu = one;
            nu = zero;
        } else {
            {
                dlas2(
                    b11d[(imax - 1)],
                    b11e[(imax - 1)],
                    b11d[imax],
                    &mut sigma11,
                    &mut dummy,
                );
            }
            {
                dlas2(
                    b21d[(imax - 1)],
                    b21e[(imax - 1)],
                    b21d[imax],
                    &mut sigma21,
                    &mut dummy,
                );
            }
            if (sigma11 <= sigma21) {
                mu = sigma11;
                nu = (one - (mu * mu)).sqrt();
                if (mu < thresh) {
                    mu = zero;
                    nu = one;
                }
            } else {
                nu = sigma21;
                mu = (one - (nu * nu)).sqrt();
                if (nu < thresh) {
                    mu = one;
                    nu = zero;
                }
            }
        }
        if (mu <= nu) {
            {
                let mut t1_ = rwork[((iv1tcs + imin) - 1)];
                let mut t2_ = rwork[((iv1tsn + imin) - 1)];
                dlartgs(b11d[imin], b11e[imin], mu, &mut t1_, &mut t2_);
                rwork[((iv1tcs + imin) - 1)] = t1_;
                rwork[((iv1tsn + imin) - 1)] = t2_;
            }
        } else {
            {
                let mut t1_ = rwork[((iv1tcs + imin) - 1)];
                let mut t2_ = rwork[((iv1tsn + imin) - 1)];
                dlartgs(b21d[imin], b21e[imin], nu, &mut t1_, &mut t2_);
                rwork[((iv1tcs + imin) - 1)] = t1_;
                rwork[((iv1tsn + imin) - 1)] = t2_;
            }
        }
        temp = ((rwork[((iv1tcs + imin) - 1)] * b11d[imin])
            + (rwork[((iv1tsn + imin) - 1)] * b11e[imin]));
        b11e[imin] = ((rwork[((iv1tcs + imin) - 1)] * b11e[imin])
            - (rwork[((iv1tsn + imin) - 1)] * b11d[imin]));
        b11d[imin] = temp;
        b11bulge = (rwork[((iv1tsn + imin) - 1)] * b11d[(imin + 1)]);
        b11d[(imin + 1)] *= rwork[((iv1tcs + imin) - 1)];
        temp = ((rwork[((iv1tcs + imin) - 1)] * b21d[imin])
            + (rwork[((iv1tsn + imin) - 1)] * b21e[imin]));
        b21e[imin] = ((rwork[((iv1tcs + imin) - 1)] * b21e[imin])
            - (rwork[((iv1tsn + imin) - 1)] * b21d[imin]));
        b21d[imin] = temp;
        b21bulge = (rwork[((iv1tsn + imin) - 1)] * b21d[(imin + 1)]);
        b21d[(imin + 1)] *= rwork[((iv1tcs + imin) - 1)];
        theta[imin] = (((b21d[imin] * b21d[imin]) + (b21bulge * b21bulge)).sqrt())
            .atan2(((b11d[imin] * b11d[imin]) + (b11bulge * b11bulge)).sqrt());
        if (((b11d[imin] * b11d[imin]) + (b11bulge * b11bulge))
            > ((thresh * fmax(fmax((b11d[imin]).abs(), (b11d[(imin + 1)]).abs()), unfl))
                * (thresh * fmax(fmax((b11d[imin]).abs(), (b11d[(imin + 1)]).abs()), unfl))))
        {
            {
                let mut t1_ = rwork[((iu1sn + imin) - 1)];
                let mut t2_ = rwork[((iu1cs + imin) - 1)];
                dlartgp(b11bulge, b11d[imin], &mut t1_, &mut t2_, &mut r_);
                rwork[((iu1sn + imin) - 1)] = t1_;
                rwork[((iu1cs + imin) - 1)] = t2_;
            }
        } else if (mu <= nu) {
            {
                let mut t1_ = rwork[((iu1cs + imin) - 1)];
                let mut t2_ = rwork[((iu1sn + imin) - 1)];
                dlartgs(b11e[imin], b11d[(imin + 1)], mu, &mut t1_, &mut t2_);
                rwork[((iu1cs + imin) - 1)] = t1_;
                rwork[((iu1sn + imin) - 1)] = t2_;
            }
        } else {
            {
                let mut t1_ = rwork[((iu1cs + imin) - 1)];
                let mut t2_ = rwork[((iu1sn + imin) - 1)];
                dlartgs(b12d[imin], b12e[imin], nu, &mut t1_, &mut t2_);
                rwork[((iu1cs + imin) - 1)] = t1_;
                rwork[((iu1sn + imin) - 1)] = t2_;
            }
        }
        if (((b21d[imin] * b21d[imin]) + (b21bulge * b21bulge))
            > ((thresh * fmax(fmax((b21d[imin]).abs(), (b21d[(imin + 1)]).abs()), unfl))
                * (thresh * fmax(fmax((b21d[imin]).abs(), (b21d[(imin + 1)]).abs()), unfl))))
        {
            {
                let mut t1_ = rwork[((iu2sn + imin) - 1)];
                let mut t2_ = rwork[((iu2cs + imin) - 1)];
                dlartgp(b21bulge, b21d[imin], &mut t1_, &mut t2_, &mut r_);
                rwork[((iu2sn + imin) - 1)] = t1_;
                rwork[((iu2cs + imin) - 1)] = t2_;
            }
        } else if (nu < mu) {
            {
                let mut t1_ = rwork[((iu2cs + imin) - 1)];
                let mut t2_ = rwork[((iu2sn + imin) - 1)];
                dlartgs(b21e[imin], b21d[(imin + 1)], nu, &mut t1_, &mut t2_);
                rwork[((iu2cs + imin) - 1)] = t1_;
                rwork[((iu2sn + imin) - 1)] = t2_;
            }
        } else {
            {
                let mut t1_ = rwork[((iu2cs + imin) - 1)];
                let mut t2_ = rwork[((iu2sn + imin) - 1)];
                dlartgs(b22d[imin], b22e[imin], mu, &mut t1_, &mut t2_);
                rwork[((iu2cs + imin) - 1)] = t1_;
                rwork[((iu2sn + imin) - 1)] = t2_;
            }
        }
        rwork[((iu2cs + imin) - 1)] = -(rwork[((iu2cs + imin) - 1)]);
        rwork[((iu2sn + imin) - 1)] = -(rwork[((iu2sn + imin) - 1)]);
        temp = ((rwork[((iu1cs + imin) - 1)] * b11e[imin])
            + (rwork[((iu1sn + imin) - 1)] * b11d[(imin + 1)]));
        b11d[(imin + 1)] = ((rwork[((iu1cs + imin) - 1)] * b11d[(imin + 1)])
            - (rwork[((iu1sn + imin) - 1)] * b11e[imin]));
        b11e[imin] = temp;
        if (imax > (imin + 1)) {
            b11bulge = (rwork[((iu1sn + imin) - 1)] * b11e[(imin + 1)]);
            b11e[(imin + 1)] *= rwork[((iu1cs + imin) - 1)];
        }
        temp = ((rwork[((iu1cs + imin) - 1)] * b12d[imin])
            + (rwork[((iu1sn + imin) - 1)] * b12e[imin]));
        b12e[imin] = ((rwork[((iu1cs + imin) - 1)] * b12e[imin])
            - (rwork[((iu1sn + imin) - 1)] * b12d[imin]));
        b12d[imin] = temp;
        b12bulge = (rwork[((iu1sn + imin) - 1)] * b12d[(imin + 1)]);
        b12d[(imin + 1)] *= rwork[((iu1cs + imin) - 1)];
        temp = ((rwork[((iu2cs + imin) - 1)] * b21e[imin])
            + (rwork[((iu2sn + imin) - 1)] * b21d[(imin + 1)]));
        b21d[(imin + 1)] = ((rwork[((iu2cs + imin) - 1)] * b21d[(imin + 1)])
            - (rwork[((iu2sn + imin) - 1)] * b21e[imin]));
        b21e[imin] = temp;
        if (imax > (imin + 1)) {
            b21bulge = (rwork[((iu2sn + imin) - 1)] * b21e[(imin + 1)]);
            b21e[(imin + 1)] *= rwork[((iu2cs + imin) - 1)];
        }
        temp = ((rwork[((iu2cs + imin) - 1)] * b22d[imin])
            + (rwork[((iu2sn + imin) - 1)] * b22e[imin]));
        b22e[imin] = ((rwork[((iu2cs + imin) - 1)] * b22e[imin])
            - (rwork[((iu2sn + imin) - 1)] * b22d[imin]));
        b22d[imin] = temp;
        b22bulge = (rwork[((iu2sn + imin) - 1)] * b22d[(imin + 1)]);
        b22d[(imin + 1)] *= rwork[((iu2cs + imin) - 1)];
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((imin + 1), (imax - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                x1 = (((theta[(i - 1)]).sin() * b11e[(i - 1)])
                    + ((theta[(i - 1)]).cos() * b21e[(i - 1)]));
                x2 = (((theta[(i - 1)]).sin() * b11bulge) + ((theta[(i - 1)]).cos() * b21bulge));
                y1 = (((theta[(i - 1)]).sin() * b12d[(i - 1)])
                    + ((theta[(i - 1)]).cos() * b22d[(i - 1)]));
                y2 = (((theta[(i - 1)]).sin() * b12bulge) + ((theta[(i - 1)]).cos() * b22bulge));
                phi[(i - 1)] =
                    (((x1 * x1) + (x2 * x2)).sqrt()).atan2(((y1 * y1) + (y2 * y2)).sqrt());
                restart11 = (((b11e[(i - 1)] * b11e[(i - 1)]) + (b11bulge * b11bulge))
                    <= ((thresh * fmax(fmax((b11d[(i - 1)]).abs(), (b11d[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b11d[(i - 1)]).abs(), (b11d[i]).abs()), unfl))));
                restart21 = (((b21e[(i - 1)] * b21e[(i - 1)]) + (b21bulge * b21bulge))
                    <= ((thresh * fmax(fmax((b21d[(i - 1)]).abs(), (b21d[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b21d[(i - 1)]).abs(), (b21d[i]).abs()), unfl))));
                restart12 = (((b12d[(i - 1)] * b12d[(i - 1)]) + (b12bulge * b12bulge))
                    <= ((thresh * fmax(fmax((b12e[(i - 1)]).abs(), (b12d[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b12e[(i - 1)]).abs(), (b12d[i]).abs()), unfl))));
                restart22 = (((b22d[(i - 1)] * b22d[(i - 1)]) + (b22bulge * b22bulge))
                    <= ((thresh * fmax(fmax((b22e[(i - 1)]).abs(), (b22d[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b22e[(i - 1)]).abs(), (b22d[i]).abs()), unfl))));
                if (!(restart11) && !(restart21)) {
                    {
                        let mut t1_ = rwork[((iv1tsn + i) - 1)];
                        let mut t2_ = rwork[((iv1tcs + i) - 1)];
                        dlartgp(x2, x1, &mut t1_, &mut t2_, &mut r_);
                        rwork[((iv1tsn + i) - 1)] = t1_;
                        rwork[((iv1tcs + i) - 1)] = t2_;
                    }
                } else if (!(restart11) && restart21) {
                    {
                        let mut t1_ = rwork[((iv1tsn + i) - 1)];
                        let mut t2_ = rwork[((iv1tcs + i) - 1)];
                        dlartgp(b11bulge, b11e[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        rwork[((iv1tsn + i) - 1)] = t1_;
                        rwork[((iv1tcs + i) - 1)] = t2_;
                    }
                } else if (restart11 && !(restart21)) {
                    {
                        let mut t1_ = rwork[((iv1tsn + i) - 1)];
                        let mut t2_ = rwork[((iv1tcs + i) - 1)];
                        dlartgp(b21bulge, b21e[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        rwork[((iv1tsn + i) - 1)] = t1_;
                        rwork[((iv1tcs + i) - 1)] = t2_;
                    }
                } else if (mu <= nu) {
                    {
                        let mut t1_ = rwork[((iv1tcs + i) - 1)];
                        let mut t2_ = rwork[((iv1tsn + i) - 1)];
                        dlartgs(b11d[i], b11e[i], mu, &mut t1_, &mut t2_);
                        rwork[((iv1tcs + i) - 1)] = t1_;
                        rwork[((iv1tsn + i) - 1)] = t2_;
                    }
                } else {
                    {
                        let mut t1_ = rwork[((iv1tcs + i) - 1)];
                        let mut t2_ = rwork[((iv1tsn + i) - 1)];
                        dlartgs(b21d[i], b21e[i], nu, &mut t1_, &mut t2_);
                        rwork[((iv1tcs + i) - 1)] = t1_;
                        rwork[((iv1tsn + i) - 1)] = t2_;
                    }
                }
                rwork[((iv1tcs + i) - 1)] = -(rwork[((iv1tcs + i) - 1)]);
                rwork[((iv1tsn + i) - 1)] = -(rwork[((iv1tsn + i) - 1)]);
                if (!(restart12) && !(restart22)) {
                    {
                        let mut t1_ = rwork[(((iv2tsn + i) - 1) - 1)];
                        let mut t2_ = rwork[(((iv2tcs + i) - 1) - 1)];
                        dlartgp(y2, y1, &mut t1_, &mut t2_, &mut r_);
                        rwork[(((iv2tsn + i) - 1) - 1)] = t1_;
                        rwork[(((iv2tcs + i) - 1) - 1)] = t2_;
                    }
                } else if (!(restart12) && restart22) {
                    {
                        let mut t1_ = rwork[(((iv2tsn + i) - 1) - 1)];
                        let mut t2_ = rwork[(((iv2tcs + i) - 1) - 1)];
                        dlartgp(b12bulge, b12d[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        rwork[(((iv2tsn + i) - 1) - 1)] = t1_;
                        rwork[(((iv2tcs + i) - 1) - 1)] = t2_;
                    }
                } else if (restart12 && !(restart22)) {
                    {
                        let mut t1_ = rwork[(((iv2tsn + i) - 1) - 1)];
                        let mut t2_ = rwork[(((iv2tcs + i) - 1) - 1)];
                        dlartgp(b22bulge, b22d[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        rwork[(((iv2tsn + i) - 1) - 1)] = t1_;
                        rwork[(((iv2tcs + i) - 1) - 1)] = t2_;
                    }
                } else if (nu < mu) {
                    {
                        let mut t1_ = rwork[(((iv2tcs + i) - 1) - 1)];
                        let mut t2_ = rwork[(((iv2tsn + i) - 1) - 1)];
                        dlartgs(b12e[(i - 1)], b12d[i], nu, &mut t1_, &mut t2_);
                        rwork[(((iv2tcs + i) - 1) - 1)] = t1_;
                        rwork[(((iv2tsn + i) - 1) - 1)] = t2_;
                    }
                } else {
                    {
                        let mut t1_ = rwork[(((iv2tcs + i) - 1) - 1)];
                        let mut t2_ = rwork[(((iv2tsn + i) - 1) - 1)];
                        dlartgs(b22e[(i - 1)], b22d[i], mu, &mut t1_, &mut t2_);
                        rwork[(((iv2tcs + i) - 1) - 1)] = t1_;
                        rwork[(((iv2tsn + i) - 1) - 1)] = t2_;
                    }
                }
                temp =
                    ((rwork[((iv1tcs + i) - 1)] * b11d[i]) + (rwork[((iv1tsn + i) - 1)] * b11e[i]));
                b11e[i] =
                    ((rwork[((iv1tcs + i) - 1)] * b11e[i]) - (rwork[((iv1tsn + i) - 1)] * b11d[i]));
                b11d[i] = temp;
                b11bulge = (rwork[((iv1tsn + i) - 1)] * b11d[(i + 1)]);
                b11d[(i + 1)] *= rwork[((iv1tcs + i) - 1)];
                temp =
                    ((rwork[((iv1tcs + i) - 1)] * b21d[i]) + (rwork[((iv1tsn + i) - 1)] * b21e[i]));
                b21e[i] =
                    ((rwork[((iv1tcs + i) - 1)] * b21e[i]) - (rwork[((iv1tsn + i) - 1)] * b21d[i]));
                b21d[i] = temp;
                b21bulge = (rwork[((iv1tsn + i) - 1)] * b21d[(i + 1)]);
                b21d[(i + 1)] *= rwork[((iv1tcs + i) - 1)];
                temp = ((rwork[(((iv2tcs + i) - 1) - 1)] * b12e[(i - 1)])
                    + (rwork[(((iv2tsn + i) - 1) - 1)] * b12d[i]));
                b12d[i] = ((rwork[(((iv2tcs + i) - 1) - 1)] * b12d[i])
                    - (rwork[(((iv2tsn + i) - 1) - 1)] * b12e[(i - 1)]));
                b12e[(i - 1)] = temp;
                b12bulge = (rwork[(((iv2tsn + i) - 1) - 1)] * b12e[i]);
                b12e[i] *= rwork[(((iv2tcs + i) - 1) - 1)];
                temp = ((rwork[(((iv2tcs + i) - 1) - 1)] * b22e[(i - 1)])
                    + (rwork[(((iv2tsn + i) - 1) - 1)] * b22d[i]));
                b22d[i] = ((rwork[(((iv2tcs + i) - 1) - 1)] * b22d[i])
                    - (rwork[(((iv2tsn + i) - 1) - 1)] * b22e[(i - 1)]));
                b22e[(i - 1)] = temp;
                b22bulge = (rwork[(((iv2tsn + i) - 1) - 1)] * b22e[i]);
                b22e[i] *= rwork[(((iv2tcs + i) - 1) - 1)];
                x1 = (((phi[(i - 1)]).cos() * b11d[i]) + ((phi[(i - 1)]).sin() * b12e[(i - 1)]));
                x2 = (((phi[(i - 1)]).cos() * b11bulge) + ((phi[(i - 1)]).sin() * b12bulge));
                y1 = (((phi[(i - 1)]).cos() * b21d[i]) + ((phi[(i - 1)]).sin() * b22e[(i - 1)]));
                y2 = (((phi[(i - 1)]).cos() * b21bulge) + ((phi[(i - 1)]).sin() * b22bulge));
                theta[i] = (((y1 * y1) + (y2 * y2)).sqrt()).atan2(((x1 * x1) + (x2 * x2)).sqrt());
                restart11 = (((b11d[i] * b11d[i]) + (b11bulge * b11bulge))
                    <= ((thresh * fmax(fmax((b11e[i]).abs(), (b11d[(i + 1)]).abs()), unfl))
                        * (thresh * fmax(fmax((b11e[i]).abs(), (b11d[(i + 1)]).abs()), unfl))));
                restart12 = (((b12e[(i - 1)] * b12e[(i - 1)]) + (b12bulge * b12bulge))
                    <= ((thresh * fmax(fmax((b12d[i]).abs(), (b12e[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b12d[i]).abs(), (b12e[i]).abs()), unfl))));
                restart21 = (((b21d[i] * b21d[i]) + (b21bulge * b21bulge))
                    <= ((thresh * fmax(fmax((b21e[i]).abs(), (b21d[(i + 1)]).abs()), unfl))
                        * (thresh * fmax(fmax((b21e[i]).abs(), (b21d[(i + 1)]).abs()), unfl))));
                restart22 = (((b22e[(i - 1)] * b22e[(i - 1)]) + (b22bulge * b22bulge))
                    <= ((thresh * fmax(fmax((b22d[i]).abs(), (b22e[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b22d[i]).abs(), (b22e[i]).abs()), unfl))));
                if (!(restart11) && !(restart12)) {
                    {
                        let mut t1_ = rwork[((iu1sn + i) - 1)];
                        let mut t2_ = rwork[((iu1cs + i) - 1)];
                        dlartgp(x2, x1, &mut t1_, &mut t2_, &mut r_);
                        rwork[((iu1sn + i) - 1)] = t1_;
                        rwork[((iu1cs + i) - 1)] = t2_;
                    }
                } else if (!(restart11) && restart12) {
                    {
                        let mut t1_ = rwork[((iu1sn + i) - 1)];
                        let mut t2_ = rwork[((iu1cs + i) - 1)];
                        dlartgp(b11bulge, b11d[i], &mut t1_, &mut t2_, &mut r_);
                        rwork[((iu1sn + i) - 1)] = t1_;
                        rwork[((iu1cs + i) - 1)] = t2_;
                    }
                } else if (restart11 && !(restart12)) {
                    {
                        let mut t1_ = rwork[((iu1sn + i) - 1)];
                        let mut t2_ = rwork[((iu1cs + i) - 1)];
                        dlartgp(b12bulge, b12e[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        rwork[((iu1sn + i) - 1)] = t1_;
                        rwork[((iu1cs + i) - 1)] = t2_;
                    }
                } else if (mu <= nu) {
                    {
                        let mut t1_ = rwork[((iu1cs + i) - 1)];
                        let mut t2_ = rwork[((iu1sn + i) - 1)];
                        dlartgs(b11e[i], b11d[(i + 1)], mu, &mut t1_, &mut t2_);
                        rwork[((iu1cs + i) - 1)] = t1_;
                        rwork[((iu1sn + i) - 1)] = t2_;
                    }
                } else {
                    {
                        let mut t1_ = rwork[((iu1cs + i) - 1)];
                        let mut t2_ = rwork[((iu1sn + i) - 1)];
                        dlartgs(b12d[i], b12e[i], nu, &mut t1_, &mut t2_);
                        rwork[((iu1cs + i) - 1)] = t1_;
                        rwork[((iu1sn + i) - 1)] = t2_;
                    }
                }
                if (!(restart21) && !(restart22)) {
                    {
                        let mut t1_ = rwork[((iu2sn + i) - 1)];
                        let mut t2_ = rwork[((iu2cs + i) - 1)];
                        dlartgp(y2, y1, &mut t1_, &mut t2_, &mut r_);
                        rwork[((iu2sn + i) - 1)] = t1_;
                        rwork[((iu2cs + i) - 1)] = t2_;
                    }
                } else if (!(restart21) && restart22) {
                    {
                        let mut t1_ = rwork[((iu2sn + i) - 1)];
                        let mut t2_ = rwork[((iu2cs + i) - 1)];
                        dlartgp(b21bulge, b21d[i], &mut t1_, &mut t2_, &mut r_);
                        rwork[((iu2sn + i) - 1)] = t1_;
                        rwork[((iu2cs + i) - 1)] = t2_;
                    }
                } else if (restart21 && !(restart22)) {
                    {
                        let mut t1_ = rwork[((iu2sn + i) - 1)];
                        let mut t2_ = rwork[((iu2cs + i) - 1)];
                        dlartgp(b22bulge, b22e[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        rwork[((iu2sn + i) - 1)] = t1_;
                        rwork[((iu2cs + i) - 1)] = t2_;
                    }
                } else if (nu < mu) {
                    {
                        let mut t1_ = rwork[((iu2cs + i) - 1)];
                        let mut t2_ = rwork[((iu2sn + i) - 1)];
                        dlartgs(b21e[i], b21d[(i + 1)], nu, &mut t1_, &mut t2_);
                        rwork[((iu2cs + i) - 1)] = t1_;
                        rwork[((iu2sn + i) - 1)] = t2_;
                    }
                } else {
                    {
                        let mut t1_ = rwork[((iu2cs + i) - 1)];
                        let mut t2_ = rwork[((iu2sn + i) - 1)];
                        dlartgs(b22d[i], b22e[i], mu, &mut t1_, &mut t2_);
                        rwork[((iu2cs + i) - 1)] = t1_;
                        rwork[((iu2sn + i) - 1)] = t2_;
                    }
                }
                rwork[((iu2cs + i) - 1)] = -(rwork[((iu2cs + i) - 1)]);
                rwork[((iu2sn + i) - 1)] = -(rwork[((iu2sn + i) - 1)]);
                temp = ((rwork[((iu1cs + i) - 1)] * b11e[i])
                    + (rwork[((iu1sn + i) - 1)] * b11d[(i + 1)]));
                b11d[(i + 1)] = ((rwork[((iu1cs + i) - 1)] * b11d[(i + 1)])
                    - (rwork[((iu1sn + i) - 1)] * b11e[i]));
                b11e[i] = temp;
                if (i < (imax - 1)) {
                    b11bulge = (rwork[((iu1sn + i) - 1)] * b11e[(i + 1)]);
                    b11e[(i + 1)] *= rwork[((iu1cs + i) - 1)];
                }
                temp = ((rwork[((iu2cs + i) - 1)] * b21e[i])
                    + (rwork[((iu2sn + i) - 1)] * b21d[(i + 1)]));
                b21d[(i + 1)] = ((rwork[((iu2cs + i) - 1)] * b21d[(i + 1)])
                    - (rwork[((iu2sn + i) - 1)] * b21e[i]));
                b21e[i] = temp;
                if (i < (imax - 1)) {
                    b21bulge = (rwork[((iu2sn + i) - 1)] * b21e[(i + 1)]);
                    b21e[(i + 1)] *= rwork[((iu2cs + i) - 1)];
                }
                temp =
                    ((rwork[((iu1cs + i) - 1)] * b12d[i]) + (rwork[((iu1sn + i) - 1)] * b12e[i]));
                b12e[i] =
                    ((rwork[((iu1cs + i) - 1)] * b12e[i]) - (rwork[((iu1sn + i) - 1)] * b12d[i]));
                b12d[i] = temp;
                b12bulge = (rwork[((iu1sn + i) - 1)] * b12d[(i + 1)]);
                b12d[(i + 1)] *= rwork[((iu1cs + i) - 1)];
                temp =
                    ((rwork[((iu2cs + i) - 1)] * b22d[i]) + (rwork[((iu2sn + i) - 1)] * b22e[i]));
                b22e[i] =
                    ((rwork[((iu2cs + i) - 1)] * b22e[i]) - (rwork[((iu2sn + i) - 1)] * b22d[i]));
                b22d[i] = temp;
                b22bulge = (rwork[((iu2sn + i) - 1)] * b22d[(i + 1)]);
                b22d[(i + 1)] *= rwork[((iu2cs + i) - 1)];
                i += st_;
            }
        }
        x1 = (((theta[(imax - 1)]).sin() * b11e[(imax - 1)])
            + ((theta[(imax - 1)]).cos() * b21e[(imax - 1)]));
        y1 = (((theta[(imax - 1)]).sin() * b12d[(imax - 1)])
            + ((theta[(imax - 1)]).cos() * b22d[(imax - 1)]));
        y2 = (((theta[(imax - 1)]).sin() * b12bulge) + ((theta[(imax - 1)]).cos() * b22bulge));
        phi[(imax - 1)] = ((x1).abs()).atan2(((y1 * y1) + (y2 * y2)).sqrt());
        restart12 = (((b12d[(imax - 1)] * b12d[(imax - 1)]) + (b12bulge * b12bulge))
            <= ((thresh * fmax((b12e[(imax - 1)]).abs(), unfl))
                * (thresh * fmax((b12e[(imax - 1)]).abs(), unfl))));
        restart22 = (((b22d[(imax - 1)] * b22d[(imax - 1)]) + (b22bulge * b22bulge))
            <= ((thresh * fmax((b22e[(imax - 1)]).abs(), unfl))
                * (thresh * fmax((b22e[(imax - 1)]).abs(), unfl))));
        if (!(restart12) && !(restart22)) {
            {
                let mut t1_ = rwork[(((iv2tsn + imax) - 1) - 1)];
                let mut t2_ = rwork[(((iv2tcs + imax) - 1) - 1)];
                dlartgp(y2, y1, &mut t1_, &mut t2_, &mut r_);
                rwork[(((iv2tsn + imax) - 1) - 1)] = t1_;
                rwork[(((iv2tcs + imax) - 1) - 1)] = t2_;
            }
        } else if (!(restart12) && restart22) {
            {
                let mut t1_ = rwork[(((iv2tsn + imax) - 1) - 1)];
                let mut t2_ = rwork[(((iv2tcs + imax) - 1) - 1)];
                dlartgp(b12bulge, b12d[(imax - 1)], &mut t1_, &mut t2_, &mut r_);
                rwork[(((iv2tsn + imax) - 1) - 1)] = t1_;
                rwork[(((iv2tcs + imax) - 1) - 1)] = t2_;
            }
        } else if (restart12 && !(restart22)) {
            {
                let mut t1_ = rwork[(((iv2tsn + imax) - 1) - 1)];
                let mut t2_ = rwork[(((iv2tcs + imax) - 1) - 1)];
                dlartgp(b22bulge, b22d[(imax - 1)], &mut t1_, &mut t2_, &mut r_);
                rwork[(((iv2tsn + imax) - 1) - 1)] = t1_;
                rwork[(((iv2tcs + imax) - 1) - 1)] = t2_;
            }
        } else if (nu < mu) {
            {
                let mut t1_ = rwork[(((iv2tcs + imax) - 1) - 1)];
                let mut t2_ = rwork[(((iv2tsn + imax) - 1) - 1)];
                dlartgs(b12e[(imax - 1)], b12d[imax], nu, &mut t1_, &mut t2_);
                rwork[(((iv2tcs + imax) - 1) - 1)] = t1_;
                rwork[(((iv2tsn + imax) - 1) - 1)] = t2_;
            }
        } else {
            {
                let mut t1_ = rwork[(((iv2tcs + imax) - 1) - 1)];
                let mut t2_ = rwork[(((iv2tsn + imax) - 1) - 1)];
                dlartgs(b22e[(imax - 1)], b22d[imax], mu, &mut t1_, &mut t2_);
                rwork[(((iv2tcs + imax) - 1) - 1)] = t1_;
                rwork[(((iv2tsn + imax) - 1) - 1)] = t2_;
            }
        }
        temp = ((rwork[(((iv2tcs + imax) - 1) - 1)] * b12e[(imax - 1)])
            + (rwork[(((iv2tsn + imax) - 1) - 1)] * b12d[imax]));
        b12d[imax] = ((rwork[(((iv2tcs + imax) - 1) - 1)] * b12d[imax])
            - (rwork[(((iv2tsn + imax) - 1) - 1)] * b12e[(imax - 1)]));
        b12e[(imax - 1)] = temp;
        temp = ((rwork[(((iv2tcs + imax) - 1) - 1)] * b22e[(imax - 1)])
            + (rwork[(((iv2tsn + imax) - 1) - 1)] * b22d[imax]));
        b22d[imax] = ((rwork[(((iv2tcs + imax) - 1) - 1)] * b22d[imax])
            - (rwork[(((iv2tsn + imax) - 1) - 1)] * b22e[(imax - 1)]));
        b22e[(imax - 1)] = temp;
        if wantu1 {
            if colmajor {
                {
                    let w2_ = vwin(
                        rwork,
                        (((iu1cs + imin) - 1) - 1),
                        rwork.len() as i32 - (((iu1cs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        rwork,
                        (((iu1sn + imin) - 1) - 1),
                        rwork.len() as i32 - (((iu1sn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldu1).max(1),
                        (((u1.len() as i32 - (1 - 1 + (imin - 1) * (u1.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu1).max(1)
                            - 1)
                            / (ldu1).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + (imin - 1) * (u1.get_shape()[0] as i32)).max(0) as usize)
                                .min(u1.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, ((imax - imin) + 1)))) as usize,
                        );
                        zlasr(
                            Side::Right,
                            Pivot::Variable,
                            Direct::Forward,
                            p,
                            ((imax - imin) + 1),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut u1.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu1,
                        )?;
                    }
                }
            } else {
                {
                    let w2_ = vwin(
                        rwork,
                        (((iu1cs + imin) - 1) - 1),
                        rwork.len() as i32 - (((iu1cs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        rwork,
                        (((iu1sn + imin) - 1) - 1),
                        rwork.len() as i32 - (((iu1sn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldu1).max(1),
                        (((u1.len() as i32 - (imin - 1 + (1 - 1) * (u1.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu1).max(1)
                            - 1)
                            / (ldu1).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((imin - 1 + (1 - 1) * (u1.get_shape()[0] as i32)).max(0) as usize)
                                .min(u1.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (p)))) as usize,
                        );
                        zlasr(
                            Side::Left,
                            Pivot::Variable,
                            Direct::Forward,
                            ((imax - imin) + 1),
                            p,
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut u1.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu1,
                        )?;
                    }
                }
            }
        }
        if wantu2 {
            if colmajor {
                {
                    let w2_ = vwin(
                        rwork,
                        (((iu2cs + imin) - 1) - 1),
                        rwork.len() as i32 - (((iu2cs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        rwork,
                        (((iu2sn + imin) - 1) - 1),
                        rwork.len() as i32 - (((iu2sn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldu2).max(1),
                        (((u2.len() as i32 - (1 - 1 + (imin - 1) * (u2.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu2).max(1)
                            - 1)
                            / (ldu2).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + (imin - 1) * (u2.get_shape()[0] as i32)).max(0) as usize)
                                .min(u2.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, ((imax - imin) + 1)))) as usize,
                        );
                        zlasr(
                            Side::Right,
                            Pivot::Variable,
                            Direct::Forward,
                            (m - p),
                            ((imax - imin) + 1),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut u2.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu2,
                        )?;
                    }
                }
            } else {
                {
                    let w2_ = vwin(
                        rwork,
                        (((iu2cs + imin) - 1) - 1),
                        rwork.len() as i32 - (((iu2cs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        rwork,
                        (((iu2sn + imin) - 1) - 1),
                        rwork.len() as i32 - (((iu2sn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldu2).max(1),
                        (((u2.len() as i32 - (imin - 1 + (1 - 1) * (u2.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu2).max(1)
                            - 1)
                            / (ldu2).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((imin - 1 + (1 - 1) * (u2.get_shape()[0] as i32)).max(0) as usize)
                                .min(u2.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (m - p)))) as usize,
                        );
                        zlasr(
                            Side::Left,
                            Pivot::Variable,
                            Direct::Forward,
                            ((imax - imin) + 1),
                            (m - p),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut u2.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu2,
                        )?;
                    }
                }
            }
        }
        if wantv1t {
            if colmajor {
                {
                    let w2_ = vwin(
                        rwork,
                        (((iv1tcs + imin) - 1) - 1),
                        rwork.len() as i32 - (((iv1tcs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        rwork,
                        (((iv1tsn + imin) - 1) - 1),
                        rwork.len() as i32 - (((iv1tsn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldv1t).max(1),
                        (((v1t.len() as i32 - (imin - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv1t).max(1)
                            - 1)
                            / (ldv1t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((imin - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)).max(0) as usize)
                                .min(v1t.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (q)))) as usize,
                        );
                        zlasr(
                            Side::Left,
                            Pivot::Variable,
                            Direct::Forward,
                            ((imax - imin) + 1),
                            q,
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut v1t.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv1t,
                        )?;
                    }
                }
            } else {
                {
                    let w2_ = vwin(
                        rwork,
                        (((iv1tcs + imin) - 1) - 1),
                        rwork.len() as i32 - (((iv1tcs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        rwork,
                        (((iv1tsn + imin) - 1) - 1),
                        rwork.len() as i32 - (((iv1tsn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldv1t).max(1),
                        (((v1t.len() as i32 - (1 - 1 + (imin - 1) * (v1t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv1t).max(1)
                            - 1)
                            / (ldv1t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + (imin - 1) * (v1t.get_shape()[0] as i32)).max(0) as usize)
                                .min(v1t.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, ((imax - imin) + 1)))) as usize,
                        );
                        zlasr(
                            Side::Right,
                            Pivot::Variable,
                            Direct::Forward,
                            q,
                            ((imax - imin) + 1),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut v1t.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv1t,
                        )?;
                    }
                }
            }
        }
        if wantv2t {
            if colmajor {
                {
                    let w2_ = vwin(
                        rwork,
                        (((iv2tcs + imin) - 1) - 1),
                        rwork.len() as i32 - (((iv2tcs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        rwork,
                        (((iv2tsn + imin) - 1) - 1),
                        rwork.len() as i32 - (((iv2tsn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldv2t).max(1),
                        (((v2t.len() as i32 - (imin - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv2t).max(1)
                            - 1)
                            / (ldv2t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((imin - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)).max(0) as usize)
                                .min(v2t.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (m - q)))) as usize,
                        );
                        zlasr(
                            Side::Left,
                            Pivot::Variable,
                            Direct::Forward,
                            ((imax - imin) + 1),
                            (m - q),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut v2t.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv2t,
                        )?;
                    }
                }
            } else {
                {
                    let w2_ = vwin(
                        rwork,
                        (((iv2tcs + imin) - 1) - 1),
                        rwork.len() as i32 - (((iv2tcs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        rwork,
                        (((iv2tsn + imin) - 1) - 1),
                        rwork.len() as i32 - (((iv2tsn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldv2t).max(1),
                        (((v2t.len() as i32 - (1 - 1 + (imin - 1) * (v2t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv2t).max(1)
                            - 1)
                            / (ldv2t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + (imin - 1) * (v2t.get_shape()[0] as i32)).max(0) as usize)
                                .min(v2t.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, ((imax - imin) + 1)))) as usize,
                        );
                        zlasr(
                            Side::Right,
                            Pivot::Variable,
                            Direct::Forward,
                            (m - q),
                            ((imax - imin) + 1),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut v2t.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv2t,
                        )?;
                    }
                }
            }
        }
        if ((b11e[(imax - 1)] + b21e[(imax - 1)]) > fr(0)) {
            b11d[imax] = -(b11d[imax]);
            b21d[imax] = -(b21d[imax]);
            if wantv1t {
                if colmajor {
                    {
                        let ow2_ = (imax - 1 + (1 - 1) * (v1t.get_shape()[0] as i32));

                        zscal(
                            q,
                            T::new(lit(-1.0), lit(0.0)),
                            &mut wview(v1t.get_data_mut(), ow2_),
                            ldv1t,
                        );
                    }
                } else {
                    {
                        let ow2_ = (1 - 1 + (imax - 1) * (v1t.get_shape()[0] as i32));

                        zscal(
                            q,
                            T::new(lit(-1.0), lit(0.0)),
                            &mut wview(v1t.get_data_mut(), ow2_),
                            1,
                        );
                    }
                }
            }
        }
        x1 =
            (((phi[(imax - 1)]).cos() * b11d[imax]) + ((phi[(imax - 1)]).sin() * b12e[(imax - 1)]));
        y1 =
            (((phi[(imax - 1)]).cos() * b21d[imax]) + ((phi[(imax - 1)]).sin() * b22e[(imax - 1)]));
        theta[imax] = ((y1).abs()).atan2((x1).abs());
        if ((b11d[imax] + b12e[(imax - 1)]) < fr(0)) {
            b12d[imax] = -(b12d[imax]);
            if wantu1 {
                if colmajor {
                    {
                        let ow2_ = (1 - 1 + (imax - 1) * (u1.get_shape()[0] as i32));

                        zscal(
                            p,
                            T::new(lit(-1.0), lit(0.0)),
                            &mut wview(u1.get_data_mut(), ow2_),
                            1,
                        );
                    }
                } else {
                    {
                        let ow2_ = (imax - 1 + (1 - 1) * (u1.get_shape()[0] as i32));

                        zscal(
                            p,
                            T::new(lit(-1.0), lit(0.0)),
                            &mut wview(u1.get_data_mut(), ow2_),
                            ldu1,
                        );
                    }
                }
            }
        }
        if ((b21d[imax] + b22e[(imax - 1)]) > fr(0)) {
            b22d[imax] = -(b22d[imax]);
            if wantu2 {
                if colmajor {
                    {
                        let ow2_ = (1 - 1 + (imax - 1) * (u2.get_shape()[0] as i32));

                        zscal(
                            (m - p),
                            T::new(lit(-1.0), lit(0.0)),
                            &mut wview(u2.get_data_mut(), ow2_),
                            1,
                        );
                    }
                } else {
                    {
                        let ow2_ = (imax - 1 + (1 - 1) * (u2.get_shape()[0] as i32));

                        zscal(
                            (m - p),
                            T::new(lit(-1.0), lit(0.0)),
                            &mut wview(u2.get_data_mut(), ow2_),
                            ldu2,
                        );
                    }
                }
            }
        }
        if ((b12d[imax] + b22d[imax]) < fr(0)) && wantv2t {
            if colmajor {
                {
                    let ow2_ = (imax - 1 + (1 - 1) * (v2t.get_shape()[0] as i32));

                    zscal(
                        (m - q),
                        T::new(lit(-1.0), lit(0.0)),
                        &mut wview(v2t.get_data_mut(), ow2_),
                        ldv2t,
                    );
                }
            } else {
                {
                    let ow2_ = (1 - 1 + (imax - 1) * (v2t.get_shape()[0] as i32));

                    zscal(
                        (m - q),
                        T::new(lit(-1.0), lit(0.0)),
                        &mut wview(v2t.get_data_mut(), ow2_),
                        1,
                    );
                }
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (imin, imax, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (theta[i] < thresh) {
                    theta[i] = zero;
                } else if (theta[i] > (lit(1.5707963267948966) - thresh)) {
                    theta[i] = lit(1.5707963267948966);
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (imin, (imax - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (phi[i] < thresh) {
                    phi[i] = zero;
                } else if (phi[i] > (lit(1.5707963267948966) - thresh)) {
                    phi[i] = lit(1.5707963267948966);
                }
                i += st_;
            }
        }
        if (imax > 1) {
            while (phi[(imax - 1)] == zero) {
                imax -= 1;
                if (imax <= 1) {
                    break;
                }
            }
        }
        if (imin > (imax - 1)) {
            imin = (imax - 1);
        }
        if (imin > 1) {
            while (phi[(imin - 1)] != zero) {
                imin -= 1;
                if (imin <= 1) {
                    break;
                }
            }
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            mini = i;
            thetamin = theta[i];
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), q, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    if (theta[j] < thetamin) {
                        mini = j;
                        thetamin = theta[j];
                    }
                    j += st_;
                }
            }
            if (mini != i) {
                theta[mini] = theta[i];
                theta[i] = thetamin;
                if colmajor {
                    if wantu1 {
                        {
                            let ow2_ = (1 - 1 + (i - 1) * (u1.get_shape()[0] as i32));
                            let ow4_ = (1 - 1 + (mini - 1) * (u1.get_shape()[0] as i32));
                            let [pw2_, pw4_] = split_windows(u1.get_data_mut(), [ow2_, ow4_]);

                            zswap(p, &mut wview(pw2_, 0), 1, &mut wview(pw4_, 0), 1);
                        }
                    }
                    if wantu2 {
                        {
                            let ow2_ = (1 - 1 + (i - 1) * (u2.get_shape()[0] as i32));
                            let ow4_ = (1 - 1 + (mini - 1) * (u2.get_shape()[0] as i32));
                            let [pw2_, pw4_] = split_windows(u2.get_data_mut(), [ow2_, ow4_]);

                            zswap((m - p), &mut wview(pw2_, 0), 1, &mut wview(pw4_, 0), 1);
                        }
                    }
                    if wantv1t {
                        {
                            let w2_n = (1 + (((q) - 1) * i32::abs(ldv1t))).max(1);
                            let mut w2_ = swin(
                                v1t,
                                (i - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)),
                                q,
                                ldv1t,
                            );
                            let w2_o = w2_.clone();
                            let w4_n = (1 + (((q) - 1) * i32::abs(ldv1t))).max(1);
                            let mut w4_ = swin(
                                v1t,
                                (mini - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)),
                                q,
                                ldv1t,
                            );
                            let w4_o = w4_.clone();
                            zswap(
                                q,
                                &mut w2_,
                                i32::signum(ldv1t),
                                &mut w4_,
                                i32::signum(ldv1t),
                            );
                            sput_(
                                v1t,
                                (i - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)),
                                q,
                                ldv1t,
                                &w2_,
                                &w2_o,
                            );
                            sput_(
                                v1t,
                                (mini - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)),
                                q,
                                ldv1t,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                    if wantv2t {
                        {
                            let w2_n = (1 + (((m - q) - 1) * i32::abs(ldv2t))).max(1);
                            let mut w2_ = swin(
                                v2t,
                                (i - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)),
                                (m - q),
                                ldv2t,
                            );
                            let w2_o = w2_.clone();
                            let w4_n = (1 + (((m - q) - 1) * i32::abs(ldv2t))).max(1);
                            let mut w4_ = swin(
                                v2t,
                                (mini - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)),
                                (m - q),
                                ldv2t,
                            );
                            let w4_o = w4_.clone();
                            zswap(
                                (m - q),
                                &mut w2_,
                                i32::signum(ldv2t),
                                &mut w4_,
                                i32::signum(ldv2t),
                            );
                            sput_(
                                v2t,
                                (i - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)),
                                (m - q),
                                ldv2t,
                                &w2_,
                                &w2_o,
                            );
                            sput_(
                                v2t,
                                (mini - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)),
                                (m - q),
                                ldv2t,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                } else {
                    if wantu1 {
                        {
                            let w2_n = (1 + (((p) - 1) * i32::abs(ldu1))).max(1);
                            let mut w2_ =
                                swin(u1, (i - 1 + (1 - 1) * (u1.get_shape()[0] as i32)), p, ldu1);
                            let w2_o = w2_.clone();
                            let w4_n = (1 + (((p) - 1) * i32::abs(ldu1))).max(1);
                            let mut w4_ = swin(
                                u1,
                                (mini - 1 + (1 - 1) * (u1.get_shape()[0] as i32)),
                                p,
                                ldu1,
                            );
                            let w4_o = w4_.clone();
                            zswap(p, &mut w2_, i32::signum(ldu1), &mut w4_, i32::signum(ldu1));
                            sput_(
                                u1,
                                (i - 1 + (1 - 1) * (u1.get_shape()[0] as i32)),
                                p,
                                ldu1,
                                &w2_,
                                &w2_o,
                            );
                            sput_(
                                u1,
                                (mini - 1 + (1 - 1) * (u1.get_shape()[0] as i32)),
                                p,
                                ldu1,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                    if wantu2 {
                        {
                            let w2_n = (1 + (((m - p) - 1) * i32::abs(ldu2))).max(1);
                            let mut w2_ = swin(
                                u2,
                                (i - 1 + (1 - 1) * (u2.get_shape()[0] as i32)),
                                (m - p),
                                ldu2,
                            );
                            let w2_o = w2_.clone();
                            let w4_n = (1 + (((m - p) - 1) * i32::abs(ldu2))).max(1);
                            let mut w4_ = swin(
                                u2,
                                (mini - 1 + (1 - 1) * (u2.get_shape()[0] as i32)),
                                (m - p),
                                ldu2,
                            );
                            let w4_o = w4_.clone();
                            zswap(
                                (m - p),
                                &mut w2_,
                                i32::signum(ldu2),
                                &mut w4_,
                                i32::signum(ldu2),
                            );
                            sput_(
                                u2,
                                (i - 1 + (1 - 1) * (u2.get_shape()[0] as i32)),
                                (m - p),
                                ldu2,
                                &w2_,
                                &w2_o,
                            );
                            sput_(
                                u2,
                                (mini - 1 + (1 - 1) * (u2.get_shape()[0] as i32)),
                                (m - p),
                                ldu2,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                    if wantv1t {
                        {
                            let ow2_ = (1 - 1 + (i - 1) * (v1t.get_shape()[0] as i32));
                            let ow4_ = (1 - 1 + (mini - 1) * (v1t.get_shape()[0] as i32));
                            let [pw2_, pw4_] = split_windows(v1t.get_data_mut(), [ow2_, ow4_]);

                            zswap(q, &mut wview(pw2_, 0), 1, &mut wview(pw4_, 0), 1);
                        }
                    }
                    if wantv2t {
                        {
                            let ow2_ = (1 - 1 + (i - 1) * (v2t.get_shape()[0] as i32));
                            let ow4_ = (1 - 1 + (mini - 1) * (v2t.get_shape()[0] as i32));
                            let [pw2_, pw4_] = split_windows(v2t.get_data_mut(), [ow2_, ow4_]);

                            zswap((m - q), &mut wview(pw2_, 0), 1, &mut wview(pw4_, 0), 1);
                        }
                    }
                }
            }
            i += st_;
        }
    }
    {
        return Ok(toi(rwork[1_i32].real_part()));
    }

    Ok(toi(rwork[1_i32].real_part()))
}

/// Complex Double Precision implementation of `zbbcsd`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn zbbcsd(
    jobu1: bool,
    jobu2: bool,
    jobv1t: bool,
    jobv2t: bool,
    trans: Trans,
    m: i32,
    p: i32,
    q: i32,
    mut theta: &mut Fa<f64>,
    mut phi: &mut Fa<f64>,
    mut u1: &mut Fa<Complex<f64>>,
    ldu1: i32,
    mut u2: &mut Fa<Complex<f64>>,
    ldu2: i32,
    mut v1t: &mut Fa<Complex<f64>>,
    ldv1t: i32,
    mut v2t: &mut Fa<Complex<f64>>,
    ldv2t: i32,
    mut b11d: &mut Fa<f64>,
    mut b11e: &mut Fa<f64>,
    mut b12d: &mut Fa<f64>,
    mut b12e: &mut Fa<f64>,
    mut b21d: &mut Fa<f64>,
    mut b21e: &mut Fa<f64>,
    mut b22d: &mut Fa<f64>,
    mut b22e: &mut Fa<f64>,
    mut rwork: &mut Fa<f64>,
) -> Result<i32> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut lrwork: i32 = 0;
    let mut colmajor: bool = false;
    let mut lquery: bool = false;
    let mut restart11: bool = false;
    let mut restart12: bool = false;
    let mut restart21: bool = false;
    let mut restart22: bool = false;
    let mut wantu1: bool = false;
    let mut wantu2: bool = false;
    let mut wantv1t: bool = false;
    let mut wantv2t: bool = false;
    let mut i: i32 = 0;
    let mut imin: i32 = 0;
    let mut imax: i32 = 0;
    let mut iter: i32 = 0;
    let mut iu1cs: i32 = 0;
    let mut iu1sn: i32 = 0;
    let mut iu2cs: i32 = 0;
    let mut iu2sn: i32 = 0;
    let mut iv1tcs: i32 = 0;
    let mut iv1tsn: i32 = 0;
    let mut iv2tcs: i32 = 0;
    let mut iv2tsn: i32 = 0;
    let mut j: i32 = 0;
    let mut lrworkmin: i32 = 0;
    let mut lrworkopt: i32 = 0;
    let mut maxit: i32 = 0;
    let mut mini: i32 = 0;
    let mut b11bulge: f64 = zero;
    let mut b12bulge: f64 = zero;
    let mut b21bulge: f64 = zero;
    let mut b22bulge: f64 = zero;
    let mut dummy: f64 = zero;
    let mut eps: f64 = zero;
    let mut mu: f64 = zero;
    let mut nu: f64 = zero;
    let mut r_: f64 = zero;
    let mut sigma11: f64 = zero;
    let mut sigma21: f64 = zero;
    let mut temp: f64 = zero;
    let mut thetamax: f64 = zero;
    let mut thetamin: f64 = zero;
    let mut thresh: f64 = zero;
    let mut tol: f64 = zero;
    let mut tolmul: f64 = zero;
    let mut unfl: f64 = zero;
    let mut x1: f64 = zero;
    let mut x2: f64 = zero;
    let mut y1: f64 = zero;
    let mut y2: f64 = zero;
    lrwork = rwork.len() as i32;
    info = 0;
    lquery = (lrwork == -(1));
    wantu1 = jobu1;
    wantu2 = jobu2;
    wantv1t = jobv1t;
    wantv2t = jobv2t;
    colmajor = !(trans == Trans::Transpose);
    if (m < 0) {
        info = -(6);
    } else if ((p < 0) || (p > m)) {
        info = -(7);
    } else if ((q < 0) || (q > m)) {
        info = -(8);
    } else if (((q > p) || (q > (m - p))) || (q > (m - q))) {
        info = -(8);
    } else if (wantu1 && (ldu1 < p)) {
        info = -(12);
    } else if (wantu2 && (ldu2 < (m - p))) {
        info = -(14);
    } else if (wantv1t && (ldv1t < q)) {
        info = -(16);
    } else if (wantv2t && (ldv2t < (m - q))) {
        info = -(18);
    }
    if ((info == 0) && (q == 0)) {
        lrworkmin = 1;
        rwork[1_i32] = fr(lrworkmin);
        {
            return Ok(info);
        }
    }
    if (info == 0) {
        iu1cs = 1;
        iu1sn = (iu1cs + q);
        iu2cs = (iu1sn + q);
        iu2sn = (iu2cs + q);
        iv1tcs = (iu2sn + q);
        iv1tsn = (iv1tcs + q);
        iv2tcs = (iv1tsn + q);
        iv2tsn = (iv2tcs + q);
        lrworkopt = ((iv2tsn + q) - 1);
        lrworkmin = lrworkopt;
        rwork[1_i32] = fr(lrworkopt);
        if ((lrwork < lrworkmin) && !(lquery)) {
            info = -(28);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(info);
        }
    } else if lquery {
        {
            return Ok(info);
        }
    }
    eps = dlamch(MachineParam::Eps);
    unfl = dlamch(MachineParam::SafeMin);
    tolmul = fmax(lit(10.0), fmin(lit(100.0), (eps).powf(lit(-0.125))));
    tol = (tolmul * eps);
    thresh = fmax(tol, (fr((6 * q) * q) * unfl));
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (theta[i] < thresh) {
                theta[i] = zero;
            } else if (theta[i] > (lit(1.5707963267948966) - thresh)) {
                theta[i] = lit(1.5707963267948966);
            }
            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (q - 1), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (phi[i] < thresh) {
                phi[i] = zero;
            } else if (phi[i] > (lit(1.5707963267948966) - thresh)) {
                phi[i] = lit(1.5707963267948966);
            }
            i += st_;
        }
    }
    imax = q;
    while (imax > 1) {
        if (phi[(imax - 1)] != zero) {
            break;
        }
        imax -= 1;
    }
    imin = (imax - 1);
    if (imin > 1) {
        while (phi[(imin - 1)] != zero) {
            imin -= 1;
            if (imin <= 1) {
                break;
            }
        }
    }
    maxit = ((6 * q) * q);
    iter = 0;
    while (imax > 1) {
        b11d[imin] = (theta[imin]).cos();
        b21d[imin] = -((theta[imin]).sin());
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (imin, (imax - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                b11e[i] = -((theta[i]).sin() * (phi[i]).sin());
                b11d[(i + 1)] = ((theta[(i + 1)]).cos() * (phi[i]).cos());
                b12d[i] = ((theta[i]).sin() * (phi[i]).cos());
                b12e[i] = ((theta[(i + 1)]).cos() * (phi[i]).sin());
                b21e[i] = -((theta[i]).cos() * (phi[i]).sin());
                b21d[(i + 1)] = -((theta[(i + 1)]).sin() * (phi[i]).cos());
                b22d[i] = ((theta[i]).cos() * (phi[i]).cos());
                b22e[i] = -((theta[(i + 1)]).sin() * (phi[i]).sin());
                i += st_;
            }
        }
        b12d[imax] = (theta[imax]).sin();
        b22d[imax] = (theta[imax]).cos();
        if (iter > maxit) {
            info = 0;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    if (phi[i] != zero) {
                        info += 1;
                    }
                    i += st_;
                }
            }
            {
                return Ok(info);
            }
        }
        iter = ((iter + imax) - imin);
        thetamax = theta[imin];
        thetamin = theta[imin];
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((imin + 1), imax, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (theta[i] > thetamax) {
                    thetamax = theta[i];
                }
                if (theta[i] < thetamin) {
                    thetamin = theta[i];
                }
                i += st_;
            }
        }
        if (thetamax > (lit(1.5707963267948966) - thresh)) {
            mu = zero;
            nu = one;
        } else if (thetamin < thresh) {
            mu = one;
            nu = zero;
        } else {
            {
                dlas2(
                    b11d[(imax - 1)],
                    b11e[(imax - 1)],
                    b11d[imax],
                    &mut sigma11,
                    &mut dummy,
                );
            }
            {
                dlas2(
                    b21d[(imax - 1)],
                    b21e[(imax - 1)],
                    b21d[imax],
                    &mut sigma21,
                    &mut dummy,
                );
            }
            if (sigma11 <= sigma21) {
                mu = sigma11;
                nu = (one - (mu * mu)).sqrt();
                if (mu < thresh) {
                    mu = zero;
                    nu = one;
                }
            } else {
                nu = sigma21;
                mu = (one - (nu * nu)).sqrt();
                if (nu < thresh) {
                    mu = one;
                    nu = zero;
                }
            }
        }
        if (mu <= nu) {
            {
                let mut t1_ = rwork[((iv1tcs + imin) - 1)];
                let mut t2_ = rwork[((iv1tsn + imin) - 1)];
                dlartgs(b11d[imin], b11e[imin], mu, &mut t1_, &mut t2_);
                rwork[((iv1tcs + imin) - 1)] = t1_;
                rwork[((iv1tsn + imin) - 1)] = t2_;
            }
        } else {
            {
                let mut t1_ = rwork[((iv1tcs + imin) - 1)];
                let mut t2_ = rwork[((iv1tsn + imin) - 1)];
                dlartgs(b21d[imin], b21e[imin], nu, &mut t1_, &mut t2_);
                rwork[((iv1tcs + imin) - 1)] = t1_;
                rwork[((iv1tsn + imin) - 1)] = t2_;
            }
        }
        temp = ((rwork[((iv1tcs + imin) - 1)] * b11d[imin])
            + (rwork[((iv1tsn + imin) - 1)] * b11e[imin]));
        b11e[imin] = ((rwork[((iv1tcs + imin) - 1)] * b11e[imin])
            - (rwork[((iv1tsn + imin) - 1)] * b11d[imin]));
        b11d[imin] = temp;
        b11bulge = (rwork[((iv1tsn + imin) - 1)] * b11d[(imin + 1)]);
        b11d[(imin + 1)] *= rwork[((iv1tcs + imin) - 1)];
        temp = ((rwork[((iv1tcs + imin) - 1)] * b21d[imin])
            + (rwork[((iv1tsn + imin) - 1)] * b21e[imin]));
        b21e[imin] = ((rwork[((iv1tcs + imin) - 1)] * b21e[imin])
            - (rwork[((iv1tsn + imin) - 1)] * b21d[imin]));
        b21d[imin] = temp;
        b21bulge = (rwork[((iv1tsn + imin) - 1)] * b21d[(imin + 1)]);
        b21d[(imin + 1)] *= rwork[((iv1tcs + imin) - 1)];
        theta[imin] = (((b21d[imin] * b21d[imin]) + (b21bulge * b21bulge)).sqrt())
            .atan2(((b11d[imin] * b11d[imin]) + (b11bulge * b11bulge)).sqrt());
        if (((b11d[imin] * b11d[imin]) + (b11bulge * b11bulge))
            > ((thresh * fmax(fmax((b11d[imin]).abs(), (b11d[(imin + 1)]).abs()), unfl))
                * (thresh * fmax(fmax((b11d[imin]).abs(), (b11d[(imin + 1)]).abs()), unfl))))
        {
            {
                let mut t1_ = rwork[((iu1sn + imin) - 1)];
                let mut t2_ = rwork[((iu1cs + imin) - 1)];
                dlartgp(b11bulge, b11d[imin], &mut t1_, &mut t2_, &mut r_);
                rwork[((iu1sn + imin) - 1)] = t1_;
                rwork[((iu1cs + imin) - 1)] = t2_;
            }
        } else if (mu <= nu) {
            {
                let mut t1_ = rwork[((iu1cs + imin) - 1)];
                let mut t2_ = rwork[((iu1sn + imin) - 1)];
                dlartgs(b11e[imin], b11d[(imin + 1)], mu, &mut t1_, &mut t2_);
                rwork[((iu1cs + imin) - 1)] = t1_;
                rwork[((iu1sn + imin) - 1)] = t2_;
            }
        } else {
            {
                let mut t1_ = rwork[((iu1cs + imin) - 1)];
                let mut t2_ = rwork[((iu1sn + imin) - 1)];
                dlartgs(b12d[imin], b12e[imin], nu, &mut t1_, &mut t2_);
                rwork[((iu1cs + imin) - 1)] = t1_;
                rwork[((iu1sn + imin) - 1)] = t2_;
            }
        }
        if (((b21d[imin] * b21d[imin]) + (b21bulge * b21bulge))
            > ((thresh * fmax(fmax((b21d[imin]).abs(), (b21d[(imin + 1)]).abs()), unfl))
                * (thresh * fmax(fmax((b21d[imin]).abs(), (b21d[(imin + 1)]).abs()), unfl))))
        {
            {
                let mut t1_ = rwork[((iu2sn + imin) - 1)];
                let mut t2_ = rwork[((iu2cs + imin) - 1)];
                dlartgp(b21bulge, b21d[imin], &mut t1_, &mut t2_, &mut r_);
                rwork[((iu2sn + imin) - 1)] = t1_;
                rwork[((iu2cs + imin) - 1)] = t2_;
            }
        } else if (nu < mu) {
            {
                let mut t1_ = rwork[((iu2cs + imin) - 1)];
                let mut t2_ = rwork[((iu2sn + imin) - 1)];
                dlartgs(b21e[imin], b21d[(imin + 1)], nu, &mut t1_, &mut t2_);
                rwork[((iu2cs + imin) - 1)] = t1_;
                rwork[((iu2sn + imin) - 1)] = t2_;
            }
        } else {
            {
                let mut t1_ = rwork[((iu2cs + imin) - 1)];
                let mut t2_ = rwork[((iu2sn + imin) - 1)];
                dlartgs(b22d[imin], b22e[imin], mu, &mut t1_, &mut t2_);
                rwork[((iu2cs + imin) - 1)] = t1_;
                rwork[((iu2sn + imin) - 1)] = t2_;
            }
        }
        rwork[((iu2cs + imin) - 1)] = -(rwork[((iu2cs + imin) - 1)]);
        rwork[((iu2sn + imin) - 1)] = -(rwork[((iu2sn + imin) - 1)]);
        temp = ((rwork[((iu1cs + imin) - 1)] * b11e[imin])
            + (rwork[((iu1sn + imin) - 1)] * b11d[(imin + 1)]));
        b11d[(imin + 1)] = ((rwork[((iu1cs + imin) - 1)] * b11d[(imin + 1)])
            - (rwork[((iu1sn + imin) - 1)] * b11e[imin]));
        b11e[imin] = temp;
        if (imax > (imin + 1)) {
            b11bulge = (rwork[((iu1sn + imin) - 1)] * b11e[(imin + 1)]);
            b11e[(imin + 1)] *= rwork[((iu1cs + imin) - 1)];
        }
        temp = ((rwork[((iu1cs + imin) - 1)] * b12d[imin])
            + (rwork[((iu1sn + imin) - 1)] * b12e[imin]));
        b12e[imin] = ((rwork[((iu1cs + imin) - 1)] * b12e[imin])
            - (rwork[((iu1sn + imin) - 1)] * b12d[imin]));
        b12d[imin] = temp;
        b12bulge = (rwork[((iu1sn + imin) - 1)] * b12d[(imin + 1)]);
        b12d[(imin + 1)] *= rwork[((iu1cs + imin) - 1)];
        temp = ((rwork[((iu2cs + imin) - 1)] * b21e[imin])
            + (rwork[((iu2sn + imin) - 1)] * b21d[(imin + 1)]));
        b21d[(imin + 1)] = ((rwork[((iu2cs + imin) - 1)] * b21d[(imin + 1)])
            - (rwork[((iu2sn + imin) - 1)] * b21e[imin]));
        b21e[imin] = temp;
        if (imax > (imin + 1)) {
            b21bulge = (rwork[((iu2sn + imin) - 1)] * b21e[(imin + 1)]);
            b21e[(imin + 1)] *= rwork[((iu2cs + imin) - 1)];
        }
        temp = ((rwork[((iu2cs + imin) - 1)] * b22d[imin])
            + (rwork[((iu2sn + imin) - 1)] * b22e[imin]));
        b22e[imin] = ((rwork[((iu2cs + imin) - 1)] * b22e[imin])
            - (rwork[((iu2sn + imin) - 1)] * b22d[imin]));
        b22d[imin] = temp;
        b22bulge = (rwork[((iu2sn + imin) - 1)] * b22d[(imin + 1)]);
        b22d[(imin + 1)] *= rwork[((iu2cs + imin) - 1)];
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((imin + 1), (imax - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                x1 = (((theta[(i - 1)]).sin() * b11e[(i - 1)])
                    + ((theta[(i - 1)]).cos() * b21e[(i - 1)]));
                x2 = (((theta[(i - 1)]).sin() * b11bulge) + ((theta[(i - 1)]).cos() * b21bulge));
                y1 = (((theta[(i - 1)]).sin() * b12d[(i - 1)])
                    + ((theta[(i - 1)]).cos() * b22d[(i - 1)]));
                y2 = (((theta[(i - 1)]).sin() * b12bulge) + ((theta[(i - 1)]).cos() * b22bulge));
                phi[(i - 1)] =
                    (((x1 * x1) + (x2 * x2)).sqrt()).atan2(((y1 * y1) + (y2 * y2)).sqrt());
                restart11 = (((b11e[(i - 1)] * b11e[(i - 1)]) + (b11bulge * b11bulge))
                    <= ((thresh * fmax(fmax((b11d[(i - 1)]).abs(), (b11d[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b11d[(i - 1)]).abs(), (b11d[i]).abs()), unfl))));
                restart21 = (((b21e[(i - 1)] * b21e[(i - 1)]) + (b21bulge * b21bulge))
                    <= ((thresh * fmax(fmax((b21d[(i - 1)]).abs(), (b21d[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b21d[(i - 1)]).abs(), (b21d[i]).abs()), unfl))));
                restart12 = (((b12d[(i - 1)] * b12d[(i - 1)]) + (b12bulge * b12bulge))
                    <= ((thresh * fmax(fmax((b12e[(i - 1)]).abs(), (b12d[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b12e[(i - 1)]).abs(), (b12d[i]).abs()), unfl))));
                restart22 = (((b22d[(i - 1)] * b22d[(i - 1)]) + (b22bulge * b22bulge))
                    <= ((thresh * fmax(fmax((b22e[(i - 1)]).abs(), (b22d[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b22e[(i - 1)]).abs(), (b22d[i]).abs()), unfl))));
                if (!(restart11) && !(restart21)) {
                    {
                        let mut t1_ = rwork[((iv1tsn + i) - 1)];
                        let mut t2_ = rwork[((iv1tcs + i) - 1)];
                        dlartgp(x2, x1, &mut t1_, &mut t2_, &mut r_);
                        rwork[((iv1tsn + i) - 1)] = t1_;
                        rwork[((iv1tcs + i) - 1)] = t2_;
                    }
                } else if (!(restart11) && restart21) {
                    {
                        let mut t1_ = rwork[((iv1tsn + i) - 1)];
                        let mut t2_ = rwork[((iv1tcs + i) - 1)];
                        dlartgp(b11bulge, b11e[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        rwork[((iv1tsn + i) - 1)] = t1_;
                        rwork[((iv1tcs + i) - 1)] = t2_;
                    }
                } else if (restart11 && !(restart21)) {
                    {
                        let mut t1_ = rwork[((iv1tsn + i) - 1)];
                        let mut t2_ = rwork[((iv1tcs + i) - 1)];
                        dlartgp(b21bulge, b21e[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        rwork[((iv1tsn + i) - 1)] = t1_;
                        rwork[((iv1tcs + i) - 1)] = t2_;
                    }
                } else if (mu <= nu) {
                    {
                        let mut t1_ = rwork[((iv1tcs + i) - 1)];
                        let mut t2_ = rwork[((iv1tsn + i) - 1)];
                        dlartgs(b11d[i], b11e[i], mu, &mut t1_, &mut t2_);
                        rwork[((iv1tcs + i) - 1)] = t1_;
                        rwork[((iv1tsn + i) - 1)] = t2_;
                    }
                } else {
                    {
                        let mut t1_ = rwork[((iv1tcs + i) - 1)];
                        let mut t2_ = rwork[((iv1tsn + i) - 1)];
                        dlartgs(b21d[i], b21e[i], nu, &mut t1_, &mut t2_);
                        rwork[((iv1tcs + i) - 1)] = t1_;
                        rwork[((iv1tsn + i) - 1)] = t2_;
                    }
                }
                rwork[((iv1tcs + i) - 1)] = -(rwork[((iv1tcs + i) - 1)]);
                rwork[((iv1tsn + i) - 1)] = -(rwork[((iv1tsn + i) - 1)]);
                if (!(restart12) && !(restart22)) {
                    {
                        let mut t1_ = rwork[(((iv2tsn + i) - 1) - 1)];
                        let mut t2_ = rwork[(((iv2tcs + i) - 1) - 1)];
                        dlartgp(y2, y1, &mut t1_, &mut t2_, &mut r_);
                        rwork[(((iv2tsn + i) - 1) - 1)] = t1_;
                        rwork[(((iv2tcs + i) - 1) - 1)] = t2_;
                    }
                } else if (!(restart12) && restart22) {
                    {
                        let mut t1_ = rwork[(((iv2tsn + i) - 1) - 1)];
                        let mut t2_ = rwork[(((iv2tcs + i) - 1) - 1)];
                        dlartgp(b12bulge, b12d[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        rwork[(((iv2tsn + i) - 1) - 1)] = t1_;
                        rwork[(((iv2tcs + i) - 1) - 1)] = t2_;
                    }
                } else if (restart12 && !(restart22)) {
                    {
                        let mut t1_ = rwork[(((iv2tsn + i) - 1) - 1)];
                        let mut t2_ = rwork[(((iv2tcs + i) - 1) - 1)];
                        dlartgp(b22bulge, b22d[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        rwork[(((iv2tsn + i) - 1) - 1)] = t1_;
                        rwork[(((iv2tcs + i) - 1) - 1)] = t2_;
                    }
                } else if (nu < mu) {
                    {
                        let mut t1_ = rwork[(((iv2tcs + i) - 1) - 1)];
                        let mut t2_ = rwork[(((iv2tsn + i) - 1) - 1)];
                        dlartgs(b12e[(i - 1)], b12d[i], nu, &mut t1_, &mut t2_);
                        rwork[(((iv2tcs + i) - 1) - 1)] = t1_;
                        rwork[(((iv2tsn + i) - 1) - 1)] = t2_;
                    }
                } else {
                    {
                        let mut t1_ = rwork[(((iv2tcs + i) - 1) - 1)];
                        let mut t2_ = rwork[(((iv2tsn + i) - 1) - 1)];
                        dlartgs(b22e[(i - 1)], b22d[i], mu, &mut t1_, &mut t2_);
                        rwork[(((iv2tcs + i) - 1) - 1)] = t1_;
                        rwork[(((iv2tsn + i) - 1) - 1)] = t2_;
                    }
                }
                temp =
                    ((rwork[((iv1tcs + i) - 1)] * b11d[i]) + (rwork[((iv1tsn + i) - 1)] * b11e[i]));
                b11e[i] =
                    ((rwork[((iv1tcs + i) - 1)] * b11e[i]) - (rwork[((iv1tsn + i) - 1)] * b11d[i]));
                b11d[i] = temp;
                b11bulge = (rwork[((iv1tsn + i) - 1)] * b11d[(i + 1)]);
                b11d[(i + 1)] *= rwork[((iv1tcs + i) - 1)];
                temp =
                    ((rwork[((iv1tcs + i) - 1)] * b21d[i]) + (rwork[((iv1tsn + i) - 1)] * b21e[i]));
                b21e[i] =
                    ((rwork[((iv1tcs + i) - 1)] * b21e[i]) - (rwork[((iv1tsn + i) - 1)] * b21d[i]));
                b21d[i] = temp;
                b21bulge = (rwork[((iv1tsn + i) - 1)] * b21d[(i + 1)]);
                b21d[(i + 1)] *= rwork[((iv1tcs + i) - 1)];
                temp = ((rwork[(((iv2tcs + i) - 1) - 1)] * b12e[(i - 1)])
                    + (rwork[(((iv2tsn + i) - 1) - 1)] * b12d[i]));
                b12d[i] = ((rwork[(((iv2tcs + i) - 1) - 1)] * b12d[i])
                    - (rwork[(((iv2tsn + i) - 1) - 1)] * b12e[(i - 1)]));
                b12e[(i - 1)] = temp;
                b12bulge = (rwork[(((iv2tsn + i) - 1) - 1)] * b12e[i]);
                b12e[i] *= rwork[(((iv2tcs + i) - 1) - 1)];
                temp = ((rwork[(((iv2tcs + i) - 1) - 1)] * b22e[(i - 1)])
                    + (rwork[(((iv2tsn + i) - 1) - 1)] * b22d[i]));
                b22d[i] = ((rwork[(((iv2tcs + i) - 1) - 1)] * b22d[i])
                    - (rwork[(((iv2tsn + i) - 1) - 1)] * b22e[(i - 1)]));
                b22e[(i - 1)] = temp;
                b22bulge = (rwork[(((iv2tsn + i) - 1) - 1)] * b22e[i]);
                b22e[i] *= rwork[(((iv2tcs + i) - 1) - 1)];
                x1 = (((phi[(i - 1)]).cos() * b11d[i]) + ((phi[(i - 1)]).sin() * b12e[(i - 1)]));
                x2 = (((phi[(i - 1)]).cos() * b11bulge) + ((phi[(i - 1)]).sin() * b12bulge));
                y1 = (((phi[(i - 1)]).cos() * b21d[i]) + ((phi[(i - 1)]).sin() * b22e[(i - 1)]));
                y2 = (((phi[(i - 1)]).cos() * b21bulge) + ((phi[(i - 1)]).sin() * b22bulge));
                theta[i] = (((y1 * y1) + (y2 * y2)).sqrt()).atan2(((x1 * x1) + (x2 * x2)).sqrt());
                restart11 = (((b11d[i] * b11d[i]) + (b11bulge * b11bulge))
                    <= ((thresh * fmax(fmax((b11e[i]).abs(), (b11d[(i + 1)]).abs()), unfl))
                        * (thresh * fmax(fmax((b11e[i]).abs(), (b11d[(i + 1)]).abs()), unfl))));
                restart12 = (((b12e[(i - 1)] * b12e[(i - 1)]) + (b12bulge * b12bulge))
                    <= ((thresh * fmax(fmax((b12d[i]).abs(), (b12e[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b12d[i]).abs(), (b12e[i]).abs()), unfl))));
                restart21 = (((b21d[i] * b21d[i]) + (b21bulge * b21bulge))
                    <= ((thresh * fmax(fmax((b21e[i]).abs(), (b21d[(i + 1)]).abs()), unfl))
                        * (thresh * fmax(fmax((b21e[i]).abs(), (b21d[(i + 1)]).abs()), unfl))));
                restart22 = (((b22e[(i - 1)] * b22e[(i - 1)]) + (b22bulge * b22bulge))
                    <= ((thresh * fmax(fmax((b22d[i]).abs(), (b22e[i]).abs()), unfl))
                        * (thresh * fmax(fmax((b22d[i]).abs(), (b22e[i]).abs()), unfl))));
                if (!(restart11) && !(restart12)) {
                    {
                        let mut t1_ = rwork[((iu1sn + i) - 1)];
                        let mut t2_ = rwork[((iu1cs + i) - 1)];
                        dlartgp(x2, x1, &mut t1_, &mut t2_, &mut r_);
                        rwork[((iu1sn + i) - 1)] = t1_;
                        rwork[((iu1cs + i) - 1)] = t2_;
                    }
                } else if (!(restart11) && restart12) {
                    {
                        let mut t1_ = rwork[((iu1sn + i) - 1)];
                        let mut t2_ = rwork[((iu1cs + i) - 1)];
                        dlartgp(b11bulge, b11d[i], &mut t1_, &mut t2_, &mut r_);
                        rwork[((iu1sn + i) - 1)] = t1_;
                        rwork[((iu1cs + i) - 1)] = t2_;
                    }
                } else if (restart11 && !(restart12)) {
                    {
                        let mut t1_ = rwork[((iu1sn + i) - 1)];
                        let mut t2_ = rwork[((iu1cs + i) - 1)];
                        dlartgp(b12bulge, b12e[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        rwork[((iu1sn + i) - 1)] = t1_;
                        rwork[((iu1cs + i) - 1)] = t2_;
                    }
                } else if (mu <= nu) {
                    {
                        let mut t1_ = rwork[((iu1cs + i) - 1)];
                        let mut t2_ = rwork[((iu1sn + i) - 1)];
                        dlartgs(b11e[i], b11d[(i + 1)], mu, &mut t1_, &mut t2_);
                        rwork[((iu1cs + i) - 1)] = t1_;
                        rwork[((iu1sn + i) - 1)] = t2_;
                    }
                } else {
                    {
                        let mut t1_ = rwork[((iu1cs + i) - 1)];
                        let mut t2_ = rwork[((iu1sn + i) - 1)];
                        dlartgs(b12d[i], b12e[i], nu, &mut t1_, &mut t2_);
                        rwork[((iu1cs + i) - 1)] = t1_;
                        rwork[((iu1sn + i) - 1)] = t2_;
                    }
                }
                if (!(restart21) && !(restart22)) {
                    {
                        let mut t1_ = rwork[((iu2sn + i) - 1)];
                        let mut t2_ = rwork[((iu2cs + i) - 1)];
                        dlartgp(y2, y1, &mut t1_, &mut t2_, &mut r_);
                        rwork[((iu2sn + i) - 1)] = t1_;
                        rwork[((iu2cs + i) - 1)] = t2_;
                    }
                } else if (!(restart21) && restart22) {
                    {
                        let mut t1_ = rwork[((iu2sn + i) - 1)];
                        let mut t2_ = rwork[((iu2cs + i) - 1)];
                        dlartgp(b21bulge, b21d[i], &mut t1_, &mut t2_, &mut r_);
                        rwork[((iu2sn + i) - 1)] = t1_;
                        rwork[((iu2cs + i) - 1)] = t2_;
                    }
                } else if (restart21 && !(restart22)) {
                    {
                        let mut t1_ = rwork[((iu2sn + i) - 1)];
                        let mut t2_ = rwork[((iu2cs + i) - 1)];
                        dlartgp(b22bulge, b22e[(i - 1)], &mut t1_, &mut t2_, &mut r_);
                        rwork[((iu2sn + i) - 1)] = t1_;
                        rwork[((iu2cs + i) - 1)] = t2_;
                    }
                } else if (nu < mu) {
                    {
                        let mut t1_ = rwork[((iu2cs + i) - 1)];
                        let mut t2_ = rwork[((iu2sn + i) - 1)];
                        dlartgs(b21e[i], b21d[(i + 1)], nu, &mut t1_, &mut t2_);
                        rwork[((iu2cs + i) - 1)] = t1_;
                        rwork[((iu2sn + i) - 1)] = t2_;
                    }
                } else {
                    {
                        let mut t1_ = rwork[((iu2cs + i) - 1)];
                        let mut t2_ = rwork[((iu2sn + i) - 1)];
                        dlartgs(b22d[i], b22e[i], mu, &mut t1_, &mut t2_);
                        rwork[((iu2cs + i) - 1)] = t1_;
                        rwork[((iu2sn + i) - 1)] = t2_;
                    }
                }
                rwork[((iu2cs + i) - 1)] = -(rwork[((iu2cs + i) - 1)]);
                rwork[((iu2sn + i) - 1)] = -(rwork[((iu2sn + i) - 1)]);
                temp = ((rwork[((iu1cs + i) - 1)] * b11e[i])
                    + (rwork[((iu1sn + i) - 1)] * b11d[(i + 1)]));
                b11d[(i + 1)] = ((rwork[((iu1cs + i) - 1)] * b11d[(i + 1)])
                    - (rwork[((iu1sn + i) - 1)] * b11e[i]));
                b11e[i] = temp;
                if (i < (imax - 1)) {
                    b11bulge = (rwork[((iu1sn + i) - 1)] * b11e[(i + 1)]);
                    b11e[(i + 1)] *= rwork[((iu1cs + i) - 1)];
                }
                temp = ((rwork[((iu2cs + i) - 1)] * b21e[i])
                    + (rwork[((iu2sn + i) - 1)] * b21d[(i + 1)]));
                b21d[(i + 1)] = ((rwork[((iu2cs + i) - 1)] * b21d[(i + 1)])
                    - (rwork[((iu2sn + i) - 1)] * b21e[i]));
                b21e[i] = temp;
                if (i < (imax - 1)) {
                    b21bulge = (rwork[((iu2sn + i) - 1)] * b21e[(i + 1)]);
                    b21e[(i + 1)] *= rwork[((iu2cs + i) - 1)];
                }
                temp =
                    ((rwork[((iu1cs + i) - 1)] * b12d[i]) + (rwork[((iu1sn + i) - 1)] * b12e[i]));
                b12e[i] =
                    ((rwork[((iu1cs + i) - 1)] * b12e[i]) - (rwork[((iu1sn + i) - 1)] * b12d[i]));
                b12d[i] = temp;
                b12bulge = (rwork[((iu1sn + i) - 1)] * b12d[(i + 1)]);
                b12d[(i + 1)] *= rwork[((iu1cs + i) - 1)];
                temp =
                    ((rwork[((iu2cs + i) - 1)] * b22d[i]) + (rwork[((iu2sn + i) - 1)] * b22e[i]));
                b22e[i] =
                    ((rwork[((iu2cs + i) - 1)] * b22e[i]) - (rwork[((iu2sn + i) - 1)] * b22d[i]));
                b22d[i] = temp;
                b22bulge = (rwork[((iu2sn + i) - 1)] * b22d[(i + 1)]);
                b22d[(i + 1)] *= rwork[((iu2cs + i) - 1)];
                i += st_;
            }
        }
        x1 = (((theta[(imax - 1)]).sin() * b11e[(imax - 1)])
            + ((theta[(imax - 1)]).cos() * b21e[(imax - 1)]));
        y1 = (((theta[(imax - 1)]).sin() * b12d[(imax - 1)])
            + ((theta[(imax - 1)]).cos() * b22d[(imax - 1)]));
        y2 = (((theta[(imax - 1)]).sin() * b12bulge) + ((theta[(imax - 1)]).cos() * b22bulge));
        phi[(imax - 1)] = ((x1).abs()).atan2(((y1 * y1) + (y2 * y2)).sqrt());
        restart12 = (((b12d[(imax - 1)] * b12d[(imax - 1)]) + (b12bulge * b12bulge))
            <= ((thresh * fmax((b12e[(imax - 1)]).abs(), unfl))
                * (thresh * fmax((b12e[(imax - 1)]).abs(), unfl))));
        restart22 = (((b22d[(imax - 1)] * b22d[(imax - 1)]) + (b22bulge * b22bulge))
            <= ((thresh * fmax((b22e[(imax - 1)]).abs(), unfl))
                * (thresh * fmax((b22e[(imax - 1)]).abs(), unfl))));
        if (!(restart12) && !(restart22)) {
            {
                let mut t1_ = rwork[(((iv2tsn + imax) - 1) - 1)];
                let mut t2_ = rwork[(((iv2tcs + imax) - 1) - 1)];
                dlartgp(y2, y1, &mut t1_, &mut t2_, &mut r_);
                rwork[(((iv2tsn + imax) - 1) - 1)] = t1_;
                rwork[(((iv2tcs + imax) - 1) - 1)] = t2_;
            }
        } else if (!(restart12) && restart22) {
            {
                let mut t1_ = rwork[(((iv2tsn + imax) - 1) - 1)];
                let mut t2_ = rwork[(((iv2tcs + imax) - 1) - 1)];
                dlartgp(b12bulge, b12d[(imax - 1)], &mut t1_, &mut t2_, &mut r_);
                rwork[(((iv2tsn + imax) - 1) - 1)] = t1_;
                rwork[(((iv2tcs + imax) - 1) - 1)] = t2_;
            }
        } else if (restart12 && !(restart22)) {
            {
                let mut t1_ = rwork[(((iv2tsn + imax) - 1) - 1)];
                let mut t2_ = rwork[(((iv2tcs + imax) - 1) - 1)];
                dlartgp(b22bulge, b22d[(imax - 1)], &mut t1_, &mut t2_, &mut r_);
                rwork[(((iv2tsn + imax) - 1) - 1)] = t1_;
                rwork[(((iv2tcs + imax) - 1) - 1)] = t2_;
            }
        } else if (nu < mu) {
            {
                let mut t1_ = rwork[(((iv2tcs + imax) - 1) - 1)];
                let mut t2_ = rwork[(((iv2tsn + imax) - 1) - 1)];
                dlartgs(b12e[(imax - 1)], b12d[imax], nu, &mut t1_, &mut t2_);
                rwork[(((iv2tcs + imax) - 1) - 1)] = t1_;
                rwork[(((iv2tsn + imax) - 1) - 1)] = t2_;
            }
        } else {
            {
                let mut t1_ = rwork[(((iv2tcs + imax) - 1) - 1)];
                let mut t2_ = rwork[(((iv2tsn + imax) - 1) - 1)];
                dlartgs(b22e[(imax - 1)], b22d[imax], mu, &mut t1_, &mut t2_);
                rwork[(((iv2tcs + imax) - 1) - 1)] = t1_;
                rwork[(((iv2tsn + imax) - 1) - 1)] = t2_;
            }
        }
        temp = ((rwork[(((iv2tcs + imax) - 1) - 1)] * b12e[(imax - 1)])
            + (rwork[(((iv2tsn + imax) - 1) - 1)] * b12d[imax]));
        b12d[imax] = ((rwork[(((iv2tcs + imax) - 1) - 1)] * b12d[imax])
            - (rwork[(((iv2tsn + imax) - 1) - 1)] * b12e[(imax - 1)]));
        b12e[(imax - 1)] = temp;
        temp = ((rwork[(((iv2tcs + imax) - 1) - 1)] * b22e[(imax - 1)])
            + (rwork[(((iv2tsn + imax) - 1) - 1)] * b22d[imax]));
        b22d[imax] = ((rwork[(((iv2tcs + imax) - 1) - 1)] * b22d[imax])
            - (rwork[(((iv2tsn + imax) - 1) - 1)] * b22e[(imax - 1)]));
        b22e[(imax - 1)] = temp;
        if wantu1 {
            if colmajor {
                {
                    let w2_ = vwin(
                        rwork,
                        (((iu1cs + imin) - 1) - 1),
                        rwork.len() as i32 - (((iu1cs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        rwork,
                        (((iu1sn + imin) - 1) - 1),
                        rwork.len() as i32 - (((iu1sn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldu1).max(1),
                        (((u1.len() as i32 - (1 - 1 + (imin - 1) * (u1.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu1).max(1)
                            - 1)
                            / (ldu1).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + (imin - 1) * (u1.get_shape()[0] as i32)).max(0) as usize)
                                .min(u1.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, ((imax - imin) + 1)))) as usize,
                        );
                        zlasr(
                            Side::Right,
                            Pivot::Variable,
                            Direct::Forward,
                            p,
                            ((imax - imin) + 1),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut u1.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu1,
                        )?;
                    }
                }
            } else {
                {
                    let w2_ = vwin(
                        rwork,
                        (((iu1cs + imin) - 1) - 1),
                        rwork.len() as i32 - (((iu1cs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        rwork,
                        (((iu1sn + imin) - 1) - 1),
                        rwork.len() as i32 - (((iu1sn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldu1).max(1),
                        (((u1.len() as i32 - (imin - 1 + (1 - 1) * (u1.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu1).max(1)
                            - 1)
                            / (ldu1).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((imin - 1 + (1 - 1) * (u1.get_shape()[0] as i32)).max(0) as usize)
                                .min(u1.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (p)))) as usize,
                        );
                        zlasr(
                            Side::Left,
                            Pivot::Variable,
                            Direct::Forward,
                            ((imax - imin) + 1),
                            p,
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut u1.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu1,
                        )?;
                    }
                }
            }
        }
        if wantu2 {
            if colmajor {
                {
                    let w2_ = vwin(
                        rwork,
                        (((iu2cs + imin) - 1) - 1),
                        rwork.len() as i32 - (((iu2cs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        rwork,
                        (((iu2sn + imin) - 1) - 1),
                        rwork.len() as i32 - (((iu2sn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldu2).max(1),
                        (((u2.len() as i32 - (1 - 1 + (imin - 1) * (u2.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu2).max(1)
                            - 1)
                            / (ldu2).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + (imin - 1) * (u2.get_shape()[0] as i32)).max(0) as usize)
                                .min(u2.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, ((imax - imin) + 1)))) as usize,
                        );
                        zlasr(
                            Side::Right,
                            Pivot::Variable,
                            Direct::Forward,
                            (m - p),
                            ((imax - imin) + 1),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut u2.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu2,
                        )?;
                    }
                }
            } else {
                {
                    let w2_ = vwin(
                        rwork,
                        (((iu2cs + imin) - 1) - 1),
                        rwork.len() as i32 - (((iu2cs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        rwork,
                        (((iu2sn + imin) - 1) - 1),
                        rwork.len() as i32 - (((iu2sn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldu2).max(1),
                        (((u2.len() as i32 - (imin - 1 + (1 - 1) * (u2.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu2).max(1)
                            - 1)
                            / (ldu2).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((imin - 1 + (1 - 1) * (u2.get_shape()[0] as i32)).max(0) as usize)
                                .min(u2.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (m - p)))) as usize,
                        );
                        zlasr(
                            Side::Left,
                            Pivot::Variable,
                            Direct::Forward,
                            ((imax - imin) + 1),
                            (m - p),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut u2.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu2,
                        )?;
                    }
                }
            }
        }
        if wantv1t {
            if colmajor {
                {
                    let w2_ = vwin(
                        rwork,
                        (((iv1tcs + imin) - 1) - 1),
                        rwork.len() as i32 - (((iv1tcs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        rwork,
                        (((iv1tsn + imin) - 1) - 1),
                        rwork.len() as i32 - (((iv1tsn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldv1t).max(1),
                        (((v1t.len() as i32 - (imin - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv1t).max(1)
                            - 1)
                            / (ldv1t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((imin - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)).max(0) as usize)
                                .min(v1t.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (q)))) as usize,
                        );
                        zlasr(
                            Side::Left,
                            Pivot::Variable,
                            Direct::Forward,
                            ((imax - imin) + 1),
                            q,
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut v1t.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv1t,
                        )?;
                    }
                }
            } else {
                {
                    let w2_ = vwin(
                        rwork,
                        (((iv1tcs + imin) - 1) - 1),
                        rwork.len() as i32 - (((iv1tcs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        rwork,
                        (((iv1tsn + imin) - 1) - 1),
                        rwork.len() as i32 - (((iv1tsn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldv1t).max(1),
                        (((v1t.len() as i32 - (1 - 1 + (imin - 1) * (v1t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv1t).max(1)
                            - 1)
                            / (ldv1t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + (imin - 1) * (v1t.get_shape()[0] as i32)).max(0) as usize)
                                .min(v1t.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, ((imax - imin) + 1)))) as usize,
                        );
                        zlasr(
                            Side::Right,
                            Pivot::Variable,
                            Direct::Forward,
                            q,
                            ((imax - imin) + 1),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut v1t.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv1t,
                        )?;
                    }
                }
            }
        }
        if wantv2t {
            if colmajor {
                {
                    let w2_ = vwin(
                        rwork,
                        (((iv2tcs + imin) - 1) - 1),
                        rwork.len() as i32 - (((iv2tcs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        rwork,
                        (((iv2tsn + imin) - 1) - 1),
                        rwork.len() as i32 - (((iv2tsn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldv2t).max(1),
                        (((v2t.len() as i32 - (imin - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv2t).max(1)
                            - 1)
                            / (ldv2t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((imin - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)).max(0) as usize)
                                .min(v2t.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (m - q)))) as usize,
                        );
                        zlasr(
                            Side::Left,
                            Pivot::Variable,
                            Direct::Forward,
                            ((imax - imin) + 1),
                            (m - q),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut v2t.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv2t,
                        )?;
                    }
                }
            } else {
                {
                    let w2_ = vwin(
                        rwork,
                        (((iv2tcs + imin) - 1) - 1),
                        rwork.len() as i32 - (((iv2tcs + imin) - 1) - 1),
                    );
                    let w4_ = vwin(
                        rwork,
                        (((iv2tsn + imin) - 1) - 1),
                        rwork.len() as i32 - (((iv2tsn + imin) - 1) - 1),
                    );
                    let (w6_ld, w6_c) = (
                        (ldv2t).max(1),
                        (((v2t.len() as i32 - (1 - 1 + (imin - 1) * (v2t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv2t).max(1)
                            - 1)
                            / (ldv2t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + (imin - 1) * (v2t.get_shape()[0] as i32)).max(0) as usize)
                                .min(v2t.get_data().len()),
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, ((imax - imin) + 1)))) as usize,
                        );
                        zlasr(
                            Side::Right,
                            Pivot::Variable,
                            Direct::Forward,
                            (m - q),
                            ((imax - imin) + 1),
                            &w2_,
                            &w4_,
                            &mut MatMut::new(&mut v2t.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv2t,
                        )?;
                    }
                }
            }
        }
        if ((b11e[(imax - 1)] + b21e[(imax - 1)]) > fr(0)) {
            b11d[imax] = -(b11d[imax]);
            b21d[imax] = -(b21d[imax]);
            if wantv1t {
                if colmajor {
                    {
                        let ow2_ = (imax - 1 + (1 - 1) * (v1t.get_shape()[0] as i32));

                        zscal(
                            q,
                            T::new(lit(-1.0), lit(0.0)),
                            &mut wview(v1t.get_data_mut(), ow2_),
                            ldv1t,
                        );
                    }
                } else {
                    {
                        let ow2_ = (1 - 1 + (imax - 1) * (v1t.get_shape()[0] as i32));

                        zscal(
                            q,
                            T::new(lit(-1.0), lit(0.0)),
                            &mut wview(v1t.get_data_mut(), ow2_),
                            1,
                        );
                    }
                }
            }
        }
        x1 =
            (((phi[(imax - 1)]).cos() * b11d[imax]) + ((phi[(imax - 1)]).sin() * b12e[(imax - 1)]));
        y1 =
            (((phi[(imax - 1)]).cos() * b21d[imax]) + ((phi[(imax - 1)]).sin() * b22e[(imax - 1)]));
        theta[imax] = ((y1).abs()).atan2((x1).abs());
        if ((b11d[imax] + b12e[(imax - 1)]) < fr(0)) {
            b12d[imax] = -(b12d[imax]);
            if wantu1 {
                if colmajor {
                    {
                        let ow2_ = (1 - 1 + (imax - 1) * (u1.get_shape()[0] as i32));

                        zscal(
                            p,
                            T::new(lit(-1.0), lit(0.0)),
                            &mut wview(u1.get_data_mut(), ow2_),
                            1,
                        );
                    }
                } else {
                    {
                        let ow2_ = (imax - 1 + (1 - 1) * (u1.get_shape()[0] as i32));

                        zscal(
                            p,
                            T::new(lit(-1.0), lit(0.0)),
                            &mut wview(u1.get_data_mut(), ow2_),
                            ldu1,
                        );
                    }
                }
            }
        }
        if ((b21d[imax] + b22e[(imax - 1)]) > fr(0)) {
            b22d[imax] = -(b22d[imax]);
            if wantu2 {
                if colmajor {
                    {
                        let ow2_ = (1 - 1 + (imax - 1) * (u2.get_shape()[0] as i32));

                        zscal(
                            (m - p),
                            T::new(lit(-1.0), lit(0.0)),
                            &mut wview(u2.get_data_mut(), ow2_),
                            1,
                        );
                    }
                } else {
                    {
                        let ow2_ = (imax - 1 + (1 - 1) * (u2.get_shape()[0] as i32));

                        zscal(
                            (m - p),
                            T::new(lit(-1.0), lit(0.0)),
                            &mut wview(u2.get_data_mut(), ow2_),
                            ldu2,
                        );
                    }
                }
            }
        }
        if ((b12d[imax] + b22d[imax]) < fr(0)) && wantv2t {
            if colmajor {
                {
                    let ow2_ = (imax - 1 + (1 - 1) * (v2t.get_shape()[0] as i32));

                    zscal(
                        (m - q),
                        T::new(lit(-1.0), lit(0.0)),
                        &mut wview(v2t.get_data_mut(), ow2_),
                        ldv2t,
                    );
                }
            } else {
                {
                    let ow2_ = (1 - 1 + (imax - 1) * (v2t.get_shape()[0] as i32));

                    zscal(
                        (m - q),
                        T::new(lit(-1.0), lit(0.0)),
                        &mut wview(v2t.get_data_mut(), ow2_),
                        1,
                    );
                }
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (imin, imax, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (theta[i] < thresh) {
                    theta[i] = zero;
                } else if (theta[i] > (lit(1.5707963267948966) - thresh)) {
                    theta[i] = lit(1.5707963267948966);
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (imin, (imax - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (phi[i] < thresh) {
                    phi[i] = zero;
                } else if (phi[i] > (lit(1.5707963267948966) - thresh)) {
                    phi[i] = lit(1.5707963267948966);
                }
                i += st_;
            }
        }
        if (imax > 1) {
            while (phi[(imax - 1)] == zero) {
                imax -= 1;
                if (imax <= 1) {
                    break;
                }
            }
        }
        if (imin > (imax - 1)) {
            imin = (imax - 1);
        }
        if (imin > 1) {
            while (phi[(imin - 1)] != zero) {
                imin -= 1;
                if (imin <= 1) {
                    break;
                }
            }
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            mini = i;
            thetamin = theta[i];
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), q, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    if (theta[j] < thetamin) {
                        mini = j;
                        thetamin = theta[j];
                    }
                    j += st_;
                }
            }
            if (mini != i) {
                theta[mini] = theta[i];
                theta[i] = thetamin;
                if colmajor {
                    if wantu1 {
                        {
                            let ow2_ = (1 - 1 + (i - 1) * (u1.get_shape()[0] as i32));
                            let ow4_ = (1 - 1 + (mini - 1) * (u1.get_shape()[0] as i32));
                            let [pw2_, pw4_] = split_windows(u1.get_data_mut(), [ow2_, ow4_]);

                            zswap(p, &mut wview(pw2_, 0), 1, &mut wview(pw4_, 0), 1);
                        }
                    }
                    if wantu2 {
                        {
                            let ow2_ = (1 - 1 + (i - 1) * (u2.get_shape()[0] as i32));
                            let ow4_ = (1 - 1 + (mini - 1) * (u2.get_shape()[0] as i32));
                            let [pw2_, pw4_] = split_windows(u2.get_data_mut(), [ow2_, ow4_]);

                            zswap((m - p), &mut wview(pw2_, 0), 1, &mut wview(pw4_, 0), 1);
                        }
                    }
                    if wantv1t {
                        {
                            let w2_n = (1 + (((q) - 1) * i32::abs(ldv1t))).max(1);
                            let mut w2_ = swin(
                                v1t,
                                (i - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)),
                                q,
                                ldv1t,
                            );
                            let w2_o = w2_.clone();
                            let w4_n = (1 + (((q) - 1) * i32::abs(ldv1t))).max(1);
                            let mut w4_ = swin(
                                v1t,
                                (mini - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)),
                                q,
                                ldv1t,
                            );
                            let w4_o = w4_.clone();
                            zswap(
                                q,
                                &mut w2_,
                                i32::signum(ldv1t),
                                &mut w4_,
                                i32::signum(ldv1t),
                            );
                            sput_(
                                v1t,
                                (i - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)),
                                q,
                                ldv1t,
                                &w2_,
                                &w2_o,
                            );
                            sput_(
                                v1t,
                                (mini - 1 + (1 - 1) * (v1t.get_shape()[0] as i32)),
                                q,
                                ldv1t,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                    if wantv2t {
                        {
                            let w2_n = (1 + (((m - q) - 1) * i32::abs(ldv2t))).max(1);
                            let mut w2_ = swin(
                                v2t,
                                (i - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)),
                                (m - q),
                                ldv2t,
                            );
                            let w2_o = w2_.clone();
                            let w4_n = (1 + (((m - q) - 1) * i32::abs(ldv2t))).max(1);
                            let mut w4_ = swin(
                                v2t,
                                (mini - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)),
                                (m - q),
                                ldv2t,
                            );
                            let w4_o = w4_.clone();
                            zswap(
                                (m - q),
                                &mut w2_,
                                i32::signum(ldv2t),
                                &mut w4_,
                                i32::signum(ldv2t),
                            );
                            sput_(
                                v2t,
                                (i - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)),
                                (m - q),
                                ldv2t,
                                &w2_,
                                &w2_o,
                            );
                            sput_(
                                v2t,
                                (mini - 1 + (1 - 1) * (v2t.get_shape()[0] as i32)),
                                (m - q),
                                ldv2t,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                } else {
                    if wantu1 {
                        {
                            let w2_n = (1 + (((p) - 1) * i32::abs(ldu1))).max(1);
                            let mut w2_ =
                                swin(u1, (i - 1 + (1 - 1) * (u1.get_shape()[0] as i32)), p, ldu1);
                            let w2_o = w2_.clone();
                            let w4_n = (1 + (((p) - 1) * i32::abs(ldu1))).max(1);
                            let mut w4_ = swin(
                                u1,
                                (mini - 1 + (1 - 1) * (u1.get_shape()[0] as i32)),
                                p,
                                ldu1,
                            );
                            let w4_o = w4_.clone();
                            zswap(p, &mut w2_, i32::signum(ldu1), &mut w4_, i32::signum(ldu1));
                            sput_(
                                u1,
                                (i - 1 + (1 - 1) * (u1.get_shape()[0] as i32)),
                                p,
                                ldu1,
                                &w2_,
                                &w2_o,
                            );
                            sput_(
                                u1,
                                (mini - 1 + (1 - 1) * (u1.get_shape()[0] as i32)),
                                p,
                                ldu1,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                    if wantu2 {
                        {
                            let w2_n = (1 + (((m - p) - 1) * i32::abs(ldu2))).max(1);
                            let mut w2_ = swin(
                                u2,
                                (i - 1 + (1 - 1) * (u2.get_shape()[0] as i32)),
                                (m - p),
                                ldu2,
                            );
                            let w2_o = w2_.clone();
                            let w4_n = (1 + (((m - p) - 1) * i32::abs(ldu2))).max(1);
                            let mut w4_ = swin(
                                u2,
                                (mini - 1 + (1 - 1) * (u2.get_shape()[0] as i32)),
                                (m - p),
                                ldu2,
                            );
                            let w4_o = w4_.clone();
                            zswap(
                                (m - p),
                                &mut w2_,
                                i32::signum(ldu2),
                                &mut w4_,
                                i32::signum(ldu2),
                            );
                            sput_(
                                u2,
                                (i - 1 + (1 - 1) * (u2.get_shape()[0] as i32)),
                                (m - p),
                                ldu2,
                                &w2_,
                                &w2_o,
                            );
                            sput_(
                                u2,
                                (mini - 1 + (1 - 1) * (u2.get_shape()[0] as i32)),
                                (m - p),
                                ldu2,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                    if wantv1t {
                        {
                            let ow2_ = (1 - 1 + (i - 1) * (v1t.get_shape()[0] as i32));
                            let ow4_ = (1 - 1 + (mini - 1) * (v1t.get_shape()[0] as i32));
                            let [pw2_, pw4_] = split_windows(v1t.get_data_mut(), [ow2_, ow4_]);

                            zswap(q, &mut wview(pw2_, 0), 1, &mut wview(pw4_, 0), 1);
                        }
                    }
                    if wantv2t {
                        {
                            let ow2_ = (1 - 1 + (i - 1) * (v2t.get_shape()[0] as i32));
                            let ow4_ = (1 - 1 + (mini - 1) * (v2t.get_shape()[0] as i32));
                            let [pw2_, pw4_] = split_windows(v2t.get_data_mut(), [ow2_, ow4_]);

                            zswap((m - q), &mut wview(pw2_, 0), 1, &mut wview(pw4_, 0), 1);
                        }
                    }
                }
            }
            i += st_;
        }
    }
    {
        return Ok(info);
    }

    Ok(info)
}
