//! Solves a real quasi-triangular system of equations, or a complex
//! quasi-triangular system of special form, in real arithmetic.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `laqtr` solves `op(T)*p = scale*c` (real case, `lreal = true`) or
//! `op(T + iB)*(p + iq) = scale*(c + id)` (complex case), where `T` is upper
//! quasi-triangular and `op(T)` is `T` or `Tᵀ`. Scaling guards against
//! overflow. It is used by [`crate::trsna`] to estimate condition numbers.
//!
//! The forms are `slaqtr` and `dlaqtr`.
//!
//! # Arguments
//! - `ltran`: Solve with `Tᵀ` rather than `T`.
//! - `lreal`: The system is real (`B` and `w` unused).
//! - `n`: The order of `T`.
//! - `t`, `ldt`: The quasi-triangular matrix.
//! - `b`: The vector `b` of the complex case (dimension `n`).
//! - `w`: The scalar `w` of the complex case.
//! - `scale`: `[out]` the scale factor.
//! - `x`: `[in,out]` the right-hand side (length `n`, or `2n` — real parts
//!   then imaginary parts — in the complex case) and the solution.
//! - `work`: Scratch, dimension `n`.
//!
//! # Returns
//! `0` on success, `1` if a diagonal element was perturbed, `2` if a 2-by-2
//! block's system was perturbed.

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
    clippy::useless_let_if_seq
)]

use crate::helpers::GfMaxMin;
use fortran_array::prelude::*;

use crate::helpers::blocks::block;
use crate::ladiv::{dladiv, sladiv};
use crate::laln2::{dlaln2, slaln2};
use crate::lamch::{MachineParam, dlamch, slamch};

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
type Ladiv<R> = fn(R, R, R, R) -> (R, R);

macro_rules! laqtr_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $lamch:ident, $laln2:ident, $ladiv:ident) => {
        $(#[$doc])*
        #[must_use]
        pub fn $name(
            ltran: bool,
            lreal: bool,
            n: i32,
            t: &FortranArray<$t>,
            ldt: i32,
            b: &FortranArray<$t>,
            w: $t,
            scale: &mut $t,
            x: &mut FortranArray<$t>,
            work: &mut FortranArray<$t>,
        ) -> i32 {
            laqtr(
                ltran, lreal, n, t, ldt, b, w, scale, x, work,
                ($lamch(MachineParam::Precision), $lamch(MachineParam::SafeMin)),
                $laln2, $ladiv,
            )
        }
    };
}

laqtr_wrapper!(
    /// Real Single Precision implementation of laqtr
    slaqtr,
    f32,
    slamch,
    slaln2,
    sladiv
);
laqtr_wrapper!(
    /// Real Double Precision implementation of laqtr
    dlaqtr,
    f64,
    dlamch,
    dlaln2,
    dladiv
);

/// Largest absolute value, with the `lange('M')` NaN rule.
fn max_abs<R: RealScalar>(vals: impl Iterator<Item = R>) -> R {
    let mut value = R::zero();
    for v in vals {
        let temp = v.abs();
        if value < temp || temp.is_nan() {
            value = temp;
        }
    }
    value
}

/// First index (1-based) of the entry of largest absolute value.
fn idamax<R: RealScalar>(x: &[R]) -> usize {
    let mut best = 0;
    let mut dmax = x[0].abs();
    for (i, v) in x.iter().enumerate().skip(1) {
        if v.abs() > dmax {
            best = i;
            dmax = v.abs();
        }
    }
    best + 1
}

fn dscal<R: RealScalar>(n: usize, a: R, x: &mut [R]) {
    for v in &mut x[..n] {
        *v = a * *v;
    }
}

/// `y += a*x` with the reference's early return for `a == 0`.
fn daxpy<R: RealScalar>(a: R, x: &[R], y: &mut [R]) {
    if a == R::zero() {
        return;
    }
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi = *yi + a * *xi;
    }
}

fn ddot<R: RealScalar>(n: usize, x: &[R], y: &[R]) -> R {
    let mut s = R::zero();
    for i in 0..n {
        s = s + x[i] * y[i];
    }
    s
}

fn laqtr<R: RealScalar + Number>(
    ltran: bool,
    lreal: bool,
    n: i32,
    t: &FortranArray<R>,
    ldt: i32,
    b: &FortranArray<R>,
    w: R,
    scale: &mut R,
    x: &mut FortranArray<R>,
    work: &mut FortranArray<R>,
    (eps, safmin): (R, R),
    laln2: Laln2<R>,
    ladiv: Ladiv<R>,
) -> i32 {
    let notran = !ltran;
    let mut info = 0;
    if n == 0 {
        return 0;
    }
    let (zero, one) = (R::zero(), R::one());
    let nu = n as usize;
    let ld = ldt as usize;
    let td = t.get_data();
    let bd = b.get_data();
    let xd = x.get_data_mut();
    let wk = work.get_data_mut();
    let tt = |i: usize, j: usize| td[(i - 1) + (j - 1) * ld];

    let smlnum = safmin / eps;
    let bignum = one / smlnum;
    let mut xnorm = max_abs(
        (1..=nu)
            .flat_map(|j| (1..=nu).map(move |i| (i, j)))
            .map(|(i, j)| tt(i, j)),
    );
    if !lreal {
        xnorm = xnorm.max(w.abs()).max(max_abs(bd[..nu].iter().copied()));
    }
    let smin = smlnum.gmax(eps * xnorm);

    wk[0] = zero;
    for j in 2..=nu {
        let mut s = zero;
        for i in 0..j - 1 {
            s = s + td[i + (j - 1) * ld].abs();
        }
        wk[j - 1] = s;
    }
    if !lreal {
        for i in 2..=nu {
            wk[i - 1] = wk[i - 1] + bd[i - 1].abs();
        }
    }
    let n2 = 2 * nu;
    let n1 = if lreal { nu } else { n2 };
    let k = idamax(&xd[..n1]);
    let mut xmax = xd[k - 1].abs();
    *scale = one;
    if xmax > bignum {
        *scale = bignum / xmax;
        dscal(n1, *scale, xd);
        xmax = bignum;
    }

    let dblk = |a: &[R]| FortranArray::new(a, &[2, 2]);
    // Column `j` of T above row `j1-1`, as a slice.
    let tcol = |j: usize, len: usize| &td[(j - 1) * ld..(j - 1) * ld + len];

    if lreal {
        if notran {
            let mut jnext = nu as isize;
            for j in (1..=nu).rev() {
                if (j as isize) > jnext {
                    continue;
                }
                let (mut j1, j2) = (j, j);
                jnext = j as isize - 1;
                if j > 1 && tt(j, j - 1) != zero {
                    j1 = j - 1;
                    jnext = j as isize - 2;
                }
                if j1 == j2 {
                    let mut xj = xd[j1 - 1].abs();
                    let mut tjj = tt(j1, j1).abs();
                    let mut tmp = tt(j1, j1);
                    if tjj < smin {
                        tmp = smin;
                        tjj = smin;
                        info = 1;
                    }
                    if xj == zero {
                        continue;
                    }
                    if tjj < one && xj > bignum * tjj {
                        let rec = one / xj;
                        dscal(nu, rec, xd);
                        *scale = *scale * rec;
                        xmax = xmax * rec;
                    }
                    xd[j1 - 1] = xd[j1 - 1] / tmp;
                    xj = xd[j1 - 1].abs();
                    if xj > one {
                        let rec = one / xj;
                        if wk[j1 - 1] > (bignum - xmax) * rec {
                            dscal(nu, rec, xd);
                            *scale = *scale * rec;
                        }
                    }
                    if j1 > 1 {
                        let a = -xd[j1 - 1];
                        daxpy(a, tcol(j1, j1 - 1), &mut xd[..j1 - 1]);
                        let k = idamax(&xd[..j1 - 1]);
                        xmax = xd[k - 1].abs();
                    }
                } else {
                    let d = dblk(&[xd[j1 - 1], xd[j2 - 1], zero, zero]);
                    let tb = block(td, (j1 - 1) + (j1 - 1) * ld, ld, 2, 2);
                    let mut v = dblk(&[zero; 4]);
                    let (mut scaloc, mut xn, mut ierr) = (zero, zero, 0);
                    laln2(
                        false,
                        2,
                        1,
                        smin,
                        one,
                        &tb,
                        2,
                        one,
                        one,
                        &d,
                        2,
                        zero,
                        zero,
                        &mut v,
                        2,
                        &mut scaloc,
                        &mut xn,
                        &mut ierr,
                    );
                    if ierr != 0 {
                        info = 2;
                    }
                    if scaloc != one {
                        dscal(nu, scaloc, xd);
                        *scale = *scale * scaloc;
                    }
                    let vv = v.get_data();
                    xd[j1 - 1] = vv[0];
                    xd[j2 - 1] = vv[1];
                    let xj = vv[0].abs().gmax(vv[1].abs());
                    if xj > one {
                        let rec = one / xj;
                        if wk[j1 - 1].max(wk[j2 - 1]) > (bignum - xmax) * rec {
                            dscal(nu, rec, xd);
                            *scale = *scale * rec;
                        }
                    }
                    if j1 > 1 {
                        let a = -xd[j1 - 1];
                        daxpy(a, tcol(j1, j1 - 1), &mut xd[..j1 - 1]);
                        let a = -xd[j2 - 1];
                        daxpy(a, tcol(j2, j1 - 1), &mut xd[..j1 - 1]);
                        let k = idamax(&xd[..j1 - 1]);
                        xmax = xd[k - 1].abs();
                    }
                }
            }
        } else {
            let mut jnext = 1usize;
            for j in 1..=nu {
                if j < jnext {
                    continue;
                }
                let (j1, mut j2) = (j, j);
                jnext = j + 1;
                if j < nu && tt(j + 1, j) != zero {
                    j2 = j + 1;
                    jnext = j + 2;
                }
                if j1 == j2 {
                    let mut xj = xd[j1 - 1].abs();
                    if xmax > one {
                        let rec = one / xmax;
                        if wk[j1 - 1] > (bignum - xj) * rec {
                            dscal(nu, rec, xd);
                            *scale = *scale * rec;
                            xmax = xmax * rec;
                        }
                    }
                    let dot = ddot(j1 - 1, tcol(j1, j1 - 1), xd);
                    xd[j1 - 1] = xd[j1 - 1] - dot;
                    xj = xd[j1 - 1].abs();
                    let mut tjj = tt(j1, j1).abs();
                    let mut tmp = tt(j1, j1);
                    if tjj < smin {
                        tmp = smin;
                        tjj = smin;
                        info = 1;
                    }
                    if tjj < one && xj > bignum * tjj {
                        let rec = one / xj;
                        dscal(nu, rec, xd);
                        *scale = *scale * rec;
                        xmax = xmax * rec;
                    }
                    xd[j1 - 1] = xd[j1 - 1] / tmp;
                    xmax = xmax.gmax(xd[j1 - 1].abs());
                } else {
                    let xj = xd[j1 - 1].abs().gmax(xd[j2 - 1].abs());
                    if xmax > one {
                        let rec = one / xmax;
                        if wk[j2 - 1].max(wk[j1 - 1]) > (bignum - xj) * rec {
                            dscal(nu, rec, xd);
                            *scale = *scale * rec;
                            xmax = xmax * rec;
                        }
                    }
                    let d11 = xd[j1 - 1] - ddot(j1 - 1, tcol(j1, j1 - 1), xd);
                    let d21 = xd[j2 - 1] - ddot(j1 - 1, tcol(j2, j1 - 1), xd);
                    let d = dblk(&[d11, d21, zero, zero]);
                    let tb = block(td, (j1 - 1) + (j1 - 1) * ld, ld, 2, 2);
                    let mut v = dblk(&[zero; 4]);
                    let (mut scaloc, mut xn, mut ierr) = (zero, zero, 0);
                    laln2(
                        true,
                        2,
                        1,
                        smin,
                        one,
                        &tb,
                        2,
                        one,
                        one,
                        &d,
                        2,
                        zero,
                        zero,
                        &mut v,
                        2,
                        &mut scaloc,
                        &mut xn,
                        &mut ierr,
                    );
                    if ierr != 0 {
                        info = 2;
                    }
                    if scaloc != one {
                        dscal(nu, scaloc, xd);
                        *scale = *scale * scaloc;
                    }
                    let vv = v.get_data();
                    xd[j1 - 1] = vv[0];
                    xd[j2 - 1] = vv[1];
                    xmax = xd[j1 - 1].abs().gmax(xd[j2 - 1].abs()).gmax(xmax);
                }
            }
        }
    } else {
        let sminw = (eps * w.abs()).max(smin);
        if notran {
            let mut jnext = nu as isize;
            for j in (1..=nu).rev() {
                if (j as isize) > jnext {
                    continue;
                }
                let (mut j1, j2) = (j, j);
                jnext = j as isize - 1;
                if j > 1 && tt(j, j - 1) != zero {
                    j1 = j - 1;
                    jnext = j as isize - 2;
                }
                if j1 == j2 {
                    let mut z = w;
                    if j1 == 1 {
                        z = bd[0];
                    }
                    let mut xj = xd[j1 - 1].abs() + xd[nu + j1 - 1].abs();
                    let mut tjj = tt(j1, j1).abs() + z.abs();
                    let mut tmp = tt(j1, j1);
                    if tjj < sminw {
                        tmp = sminw;
                        tjj = sminw;
                        info = 1;
                    }
                    if xj == zero {
                        continue;
                    }
                    if tjj < one && xj > bignum * tjj {
                        let rec = one / xj;
                        dscal(n2, rec, xd);
                        *scale = *scale * rec;
                        xmax = xmax * rec;
                    }
                    let (sr, si) = ladiv(xd[j1 - 1], xd[nu + j1 - 1], tmp, z);
                    xd[j1 - 1] = sr;
                    xd[nu + j1 - 1] = si;
                    xj = xd[j1 - 1].abs() + xd[nu + j1 - 1].abs();
                    if xj > one {
                        let rec = one / xj;
                        if wk[j1 - 1] > (bignum - xmax) * rec {
                            dscal(n2, rec, xd);
                            *scale = *scale * rec;
                        }
                    }
                    if j1 > 1 {
                        let a = -xd[j1 - 1];
                        daxpy(a, tcol(j1, j1 - 1), &mut xd[..j1 - 1]);
                        let a = -xd[nu + j1 - 1];
                        daxpy(a, tcol(j1, j1 - 1), &mut xd[nu..nu + j1 - 1]);
                        xd[0] = xd[0] + bd[j1 - 1] * xd[nu + j1 - 1];
                        xd[nu] = xd[nu] - bd[j1 - 1] * xd[j1 - 1];
                        xmax = zero;
                        for k in 1..j1 {
                            xmax = xmax.gmax(xd[k - 1].abs() + xd[k - 1 + nu].abs());
                        }
                    }
                } else {
                    let d = dblk(&[xd[j1 - 1], xd[j2 - 1], xd[nu + j1 - 1], xd[nu + j2 - 1]]);
                    let tb = block(td, (j1 - 1) + (j1 - 1) * ld, ld, 2, 2);
                    let mut v = dblk(&[zero; 4]);
                    let (mut scaloc, mut xn, mut ierr) = (zero, zero, 0);
                    laln2(
                        false,
                        2,
                        2,
                        sminw,
                        one,
                        &tb,
                        2,
                        one,
                        one,
                        &d,
                        2,
                        zero,
                        -w,
                        &mut v,
                        2,
                        &mut scaloc,
                        &mut xn,
                        &mut ierr,
                    );
                    if ierr != 0 {
                        info = 2;
                    }
                    if scaloc != one {
                        dscal(2 * nu, scaloc, xd);
                        *scale = scaloc * *scale;
                    }
                    let vv = v.get_data();
                    xd[j1 - 1] = vv[0];
                    xd[j2 - 1] = vv[1];
                    xd[nu + j1 - 1] = vv[2];
                    xd[nu + j2 - 1] = vv[3];
                    let xj = (vv[0].abs() + vv[2].abs()).max(vv[1].abs() + vv[3].abs());
                    if xj > one {
                        let rec = one / xj;
                        if wk[j1 - 1].max(wk[j2 - 1]) > (bignum - xmax) * rec {
                            dscal(n2, rec, xd);
                            *scale = *scale * rec;
                        }
                    }
                    if j1 > 1 {
                        let a = -xd[j1 - 1];
                        daxpy(a, tcol(j1, j1 - 1), &mut xd[..j1 - 1]);
                        let a = -xd[j2 - 1];
                        daxpy(a, tcol(j2, j1 - 1), &mut xd[..j1 - 1]);
                        let a = -xd[nu + j1 - 1];
                        daxpy(a, tcol(j1, j1 - 1), &mut xd[nu..nu + j1 - 1]);
                        let a = -xd[nu + j2 - 1];
                        daxpy(a, tcol(j2, j1 - 1), &mut xd[nu..nu + j1 - 1]);
                        xd[0] = xd[0] + bd[j1 - 1] * xd[nu + j1 - 1] + bd[j2 - 1] * xd[nu + j2 - 1];
                        xd[nu] = xd[nu] - bd[j1 - 1] * xd[j1 - 1] - bd[j2 - 1] * xd[j2 - 1];
                        xmax = zero;
                        for k in 1..j1 {
                            xmax = (xd[k - 1].abs() + xd[k - 1 + nu].abs()).max(xmax);
                        }
                    }
                }
            }
        } else {
            let mut jnext = 1usize;
            for j in 1..=nu {
                if j < jnext {
                    continue;
                }
                let (j1, mut j2) = (j, j);
                jnext = j + 1;
                if j < nu && tt(j + 1, j) != zero {
                    j2 = j + 1;
                    jnext = j + 2;
                }
                if j1 == j2 {
                    let mut xj = xd[j1 - 1].abs() + xd[j1 - 1 + nu].abs();
                    if xmax > one {
                        let rec = one / xmax;
                        if wk[j1 - 1] > (bignum - xj) * rec {
                            dscal(n2, rec, xd);
                            *scale = *scale * rec;
                            xmax = xmax * rec;
                        }
                    }
                    let dot = ddot(j1 - 1, tcol(j1, j1 - 1), xd);
                    xd[j1 - 1] = xd[j1 - 1] - dot;
                    let dot = ddot(j1 - 1, tcol(j1, j1 - 1), &xd[nu..]);
                    xd[nu + j1 - 1] = xd[nu + j1 - 1] - dot;
                    if j1 > 1 {
                        xd[j1 - 1] = xd[j1 - 1] - bd[j1 - 1] * xd[nu];
                        xd[nu + j1 - 1] = xd[nu + j1 - 1] + bd[j1 - 1] * xd[0];
                    }
                    xj = xd[j1 - 1].abs() + xd[j1 - 1 + nu].abs();
                    let mut z = w;
                    if j1 == 1 {
                        z = bd[0];
                    }
                    let mut tjj = tt(j1, j1).abs() + z.abs();
                    let mut tmp = tt(j1, j1);
                    if tjj < sminw {
                        tmp = sminw;
                        tjj = sminw;
                        info = 1;
                    }
                    if tjj < one && xj > bignum * tjj {
                        let rec = one / xj;
                        dscal(n2, rec, xd);
                        *scale = *scale * rec;
                        xmax = xmax * rec;
                    }
                    let (sr, si) = ladiv(xd[j1 - 1], xd[nu + j1 - 1], tmp, -z);
                    xd[j1 - 1] = sr;
                    xd[j1 - 1 + nu] = si;
                    xmax = (xd[j1 - 1].abs() + xd[j1 - 1 + nu].abs()).max(xmax);
                } else {
                    let xj = (xd[j1 - 1].abs() + xd[nu + j1 - 1].abs())
                        .max(xd[j2 - 1].abs() + xd[nu + j2 - 1].abs());
                    if xmax > one {
                        let rec = one / xmax;
                        if wk[j1 - 1].max(wk[j2 - 1]) > (bignum - xj) / xmax {
                            dscal(n2, rec, xd);
                            *scale = *scale * rec;
                            xmax = xmax * rec;
                        }
                    }
                    let mut d11 = xd[j1 - 1] - ddot(j1 - 1, tcol(j1, j1 - 1), xd);
                    let mut d21 = xd[j2 - 1] - ddot(j1 - 1, tcol(j2, j1 - 1), xd);
                    let mut d12 = xd[nu + j1 - 1] - ddot(j1 - 1, tcol(j1, j1 - 1), &xd[nu..]);
                    let mut d22 = xd[nu + j2 - 1] - ddot(j1 - 1, tcol(j2, j1 - 1), &xd[nu..]);
                    d11 = d11 - bd[j1 - 1] * xd[nu];
                    d21 = d21 - bd[j2 - 1] * xd[nu];
                    d12 = d12 + bd[j1 - 1] * xd[0];
                    d22 = d22 + bd[j2 - 1] * xd[0];
                    let d = dblk(&[d11, d21, d12, d22]);
                    let tb = block(td, (j1 - 1) + (j1 - 1) * ld, ld, 2, 2);
                    let mut v = dblk(&[zero; 4]);
                    let (mut scaloc, mut xn, mut ierr) = (zero, zero, 0);
                    laln2(
                        true,
                        2,
                        2,
                        sminw,
                        one,
                        &tb,
                        2,
                        one,
                        one,
                        &d,
                        2,
                        zero,
                        w,
                        &mut v,
                        2,
                        &mut scaloc,
                        &mut xn,
                        &mut ierr,
                    );
                    if ierr != 0 {
                        info = 2;
                    }
                    if scaloc != one {
                        dscal(n2, scaloc, xd);
                        *scale = scaloc * *scale;
                    }
                    let vv = v.get_data();
                    xd[j1 - 1] = vv[0];
                    xd[j2 - 1] = vv[1];
                    xd[nu + j1 - 1] = vv[2];
                    xd[nu + j2 - 1] = vv[3];
                    xmax = (xd[j1 - 1].abs() + xd[nu + j1 - 1].abs())
                        .max(xd[j2 - 1].abs() + xd[nu + j2 - 1].abs())
                        .max(xmax);
                }
            }
        }
    }
    info
}
