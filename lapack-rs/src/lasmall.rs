//! Small auxiliaries: `lagtm`, `lascl2`, `lapll`, `lags2`, `laic1`, `gtts2`, `ptts2`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! - `lagtm`: `B := alpha·op(A)·X + beta·B` for a tridiagonal `A`
//!   (`alpha`, `beta` each `0`, `1` or `-1` as in the reference).
//! - `lascl2`: scales the rows of `X` by a real vector `D`.
//! - `lapll`: the smallest singular value of the `n`-by-2 matrix `(x y)`.
//! - `lags2`: the plane rotations that simultaneously diagonalise (make
//!   parallel) a pair of 2-by-2 triangular matrices.
//! - `laic1`: one step of incremental condition estimation.
//! - `gtts2` / `ptts2`: the solves behind `gttrs` / `pttrs`.
//!
//! # Errors
//! The reference routines validate nothing; neither do these.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::float_cmp,
    clippy::suboptimal_flops,
    clippy::cognitive_complexity,
    clippy::assign_op_pattern,
    clippy::needless_else,
    clippy::redundant_else,
    clippy::imprecise_flops,
    clippy::needless_late_init,
    clippy::useless_let_if_seq,
    clippy::if_same_then_else,
    clippy::branches_sharing_code,
    clippy::cast_precision_loss,
    clippy::items_after_statements
)]

use crate::helpers::GfMaxMin;
use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::axpy::{caxpy, daxpy, saxpy, zaxpy};
use crate::blas::dot::{cdotc, ddot, sdot, zdotc};
use crate::gttrs::gtts2;
use crate::helpers::blocks::{vget, vput};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::larfg::{clarfg, dlarfg, slarfg, zlarfg};
use crate::lartg::{clartg, zlartg};
use crate::las2::{dlas2, slas2};
use crate::lasv2::{dlasv2, slasv2};
use crate::options::Trans;
use crate::pttrs::ptts2;

fn neg<T: Scalar + Number>(x: T) -> T {
    x.scale_real(-<T::Real as num_core::One>::one())
}

/// `LAGTM` kernel. `cx` selects the Hermitian handling of `trans = 'C'`.
fn lagtm_kernel<T: Scalar + Number>(
    trans: Trans,
    cx: bool,
    n: usize,
    nrhs: usize,
    alpha: T::Real,
    dl: &[T],
    d: &[T],
    du: &[T],
    x: &[T],
    ldx: usize,
    beta: T::Real,
    b: &mut [T],
    ldb: usize,
) {
    if n == 0 {
        return;
    }
    let (zr, one) = (
        <T::Real as num_core::Zero>::zero(),
        <T::Real as num_core::One>::one(),
    );
    if beta == zr {
        for j in 0..nrhs {
            for i in 0..n {
                b[i + j * ldb] = T::zero();
            }
        }
    } else if beta == -one {
        for j in 0..nrhs {
            for i in 0..n {
                b[i + j * ldb] = neg(b[i + j * ldb]);
            }
        }
    }
    let sub = alpha == -one;
    if alpha != one && !sub {
        return;
    }
    // transposed (or conjugate transposed) products swap the roles of dl and du
    let notran = trans == Trans::NoTranspose;
    let conj = cx && trans == Trans::ConjugateTranspose;
    let cj = |z: T| if conj { z.conjugate() } else { z };
    let (lo, up) = if notran { (dl, du) } else { (du, dl) };
    let add = |acc: T, term: T| if sub { acc - term } else { acc + term };
    for j in 0..nrhs {
        let xj = |i: usize| x[i + j * ldx];
        if n == 1 {
            let v = add(b[j * ldb], cj(d[0]) * xj(0));
            b[j * ldb] = v;
        } else {
            let v0 = add(add(b[j * ldb], cj(d[0]) * xj(0)), cj(up[0]) * xj(1));
            let vn = add(
                add(b[n - 1 + j * ldb], cj(lo[n - 2]) * xj(n - 2)),
                cj(d[n - 1]) * xj(n - 1),
            );
            b[j * ldb] = v0;
            b[n - 1 + j * ldb] = vn;
            for i in 1..n - 1 {
                let v = add(
                    add(
                        add(b[i + j * ldb], cj(lo[i - 1]) * xj(i - 1)),
                        cj(d[i]) * xj(i),
                    ),
                    cj(up[i]) * xj(i + 1),
                );
                b[i + j * ldb] = v;
            }
        }
    }
}

macro_rules! lagtm_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $cx:expr) => {
        $(#[$doc])*
        pub fn $name(
            trans: Trans, n: i32, nrhs: i32, alpha: $r, dl: &FortranArray<$t>, d: &FortranArray<$t>,
            du: &FortranArray<$t>, x: &FortranArray<$t>, ldx: i32, beta: $r, b: &mut FortranArray<$t>, ldb: i32,
        ) {
            lagtm_kernel::<$t>(
                trans, $cx, n.max(0) as usize, nrhs.max(0) as usize, alpha, dl.get_data(), d.get_data(),
                du.get_data(), x.get_data(), ldx.max(1) as usize, beta, b.get_data_mut(), ldb.max(1) as usize,
            );
        }
    };
}
lagtm_wrapper!(
    /// Real Single Precision implementation of lagtm
    slagtm,
    f32,
    f32,
    false
);
lagtm_wrapper!(
    /// Real Double Precision implementation of lagtm
    dlagtm,
    f64,
    f64,
    false
);
lagtm_wrapper!(
    /// Complex Single Precision implementation of lagtm
    clagtm,
    Complex<f32>,
    f32,
    true
);
lagtm_wrapper!(
    /// Complex Double Precision implementation of lagtm
    zlagtm,
    Complex<f64>,
    f64,
    true
);

macro_rules! lascl2_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty) => {
        $(#[$doc])*
        pub fn $name(m: i32, n: i32, d: &impl AsMat<$r>, x: &mut impl AsMatMut<$t>, ldx: i32) {
            let (d, x) = (&d.as_mat(), &mut x.as_mat_mut());
            let ldx = ldx.max(1) as usize;
            for j in 0..n.max(0) as usize {
                for i in 0..m.max(0) as usize {
                    x.get_data_mut()[i + j * ldx] = <$t as Scalar>::from_real(d.get_data()[i]) * x.get_data()[i + j * ldx];
                }
            }
        }
    };
}
lascl2_wrapper!(
    /// Real Single Precision implementation of lascl2
    slascl2,
    f32,
    f32
);
lascl2_wrapper!(
    /// Real Double Precision implementation of lascl2
    dlascl2,
    f64,
    f64
);
lascl2_wrapper!(
    /// Complex Single Precision implementation of lascl2
    clascl2,
    Complex<f32>,
    f32
);
lascl2_wrapper!(
    /// Complex Double Precision implementation of lascl2
    zlascl2,
    Complex<f64>,
    f64
);

macro_rules! gtts2_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty) => {
        $(#[$doc])*
        pub fn $name(
            itrans: i32, n: i32, nrhs: i32, dl: &FortranArray<$t>, d: &FortranArray<$t>, du: &FortranArray<$t>,
            du2: &FortranArray<$t>, ipiv: &FortranArray<i32>, b: &mut FortranArray<$t>, ldb: i32,
        ) {
            gtts2::<$t>(
                itrans, n.max(0) as usize, nrhs.max(0) as usize, dl.get_data(), d.get_data(), du.get_data(),
                du2.get_data(), ipiv.get_data(), b.get_data_mut(), ldb.max(1) as usize,
            );
        }
    };
}
gtts2_wrapper!(
    /// Real Single Precision implementation of gtts2
    sgtts2,
    f32
);
gtts2_wrapper!(
    /// Real Double Precision implementation of gtts2
    dgtts2,
    f64
);
gtts2_wrapper!(
    /// Complex Single Precision implementation of gtts2
    cgtts2,
    Complex<f32>
);
gtts2_wrapper!(
    /// Complex Double Precision implementation of gtts2
    zgtts2,
    Complex<f64>
);

macro_rules! ptts2_real {
    ($(#[$doc:meta])* $name:ident, $t:ty) => {
        $(#[$doc])*
        pub fn $name(n: i32, nrhs: i32, d: &FortranArray<$t>, e: &FortranArray<$t>, b: &mut FortranArray<$t>, ldb: i32) {
            ptts2::<$t>(
                false, false, n.max(0) as usize, nrhs.max(0) as usize, d.get_data(), e.get_data(), b.get_data_mut(),
                ldb.max(1) as usize,
            );
        }
    };
}
macro_rules! ptts2_cplx {
    ($(#[$doc:meta])* $name:ident, $r:ty) => {
        $(#[$doc])*
        pub fn $name(
            iuplo: i32, n: i32, nrhs: i32, d: &FortranArray<$r>, e: &FortranArray<Complex<$r>>,
            b: &mut FortranArray<Complex<$r>>, ldb: i32,
        ) {
            ptts2::<Complex<$r>>(
                iuplo == 1, true, n.max(0) as usize, nrhs.max(0) as usize, d.get_data(), e.get_data(),
                b.get_data_mut(), ldb.max(1) as usize,
            );
        }
    };
}
ptts2_real!(
    /// Real Single Precision implementation of ptts2
    sptts2,
    f32
);
ptts2_real!(
    /// Real Double Precision implementation of ptts2
    dptts2,
    f64
);
ptts2_cplx!(
    /// Complex Single Precision implementation of ptts2
    cptts2,
    f32
);
ptts2_cplx!(
    /// Complex Double Precision implementation of ptts2
    zptts2,
    f64
);

macro_rules! lapll_real {
    ($(#[$doc:meta])* $name:ident, $t:ty, $larfg:ident, $dot:ident, $axpy:ident, $las2:ident) => {
        $(#[$doc])*
        pub fn $name(
            n: i32, x: &mut FortranArray<$t>, incx: i32, y: &mut FortranArray<$t>, incy: i32, ssmin: &mut $t,
        ) {
            let (zero, one) = (0.0 as $t, 1.0 as $t);
            if n <= 1 {
                *ssmin = zero;
                return;
            }
            let nu = n as usize;
            let (ix, iy) = (incx as usize, incy as usize);
            let mut tau = zero;
            // DLARFG(N, X(1), X(1+INCX), INCX, TAU)
            let mut alpha = x.get_data()[0];
            let mut xv = vget(x.get_data(), ix, ix, nu - 1);
            $larfg(n, &mut alpha, &mut xv, 1, &mut tau);
            vput(x.get_data_mut(), ix, ix, nu - 1, &xv);
            x.get_data_mut()[0] = alpha;
            let a11 = alpha;
            x.get_data_mut()[0] = one;
            let xs = vget(x.get_data(), 0, ix, nu);
            let mut ys = vget(y.get_data(), 0, iy, nu);
            let c = -(tau * $dot(n, &xs, 1, &ys, 1));
            $axpy(n, c, &xs, 1, &mut ys, 1);
            vput(y.get_data_mut(), 0, iy, nu, &ys);
            // DLARFG(N-1, Y(1+INCY), Y(1+2*INCY), INCY, TAU)
            let mut alpha2 = y.get_data()[iy];
            let m = nu - 2;
            let mut yv = vget(y.get_data(), 2 * iy, iy, m);
            $larfg(n - 1, &mut alpha2, &mut yv, 1, &mut tau);
            vput(y.get_data_mut(), 2 * iy, iy, m, &yv);
            y.get_data_mut()[iy] = alpha2;
            let a12 = y.get_data()[0];
            let a22 = alpha2;
            let mut ssmax = zero;
            $las2(a11, a12, a22, ssmin, &mut ssmax);
        }
    };
}
lapll_real!(
    /// Real Single Precision implementation of lapll
    slapll,
    f32,
    slarfg,
    sdot,
    saxpy,
    slas2
);
lapll_real!(
    /// Real Double Precision implementation of lapll
    dlapll,
    f64,
    dlarfg,
    ddot,
    daxpy,
    dlas2
);

macro_rules! lapll_cplx {
    ($(#[$doc:meta])* $name:ident, $r:ty, $larfg:ident, $dotc:ident, $axpy:ident, $las2:ident) => {
        $(#[$doc])*
        pub fn $name(
            n: i32, x: &mut FortranArray<Complex<$r>>, incx: i32, y: &mut FortranArray<Complex<$r>>, incy: i32,
            ssmin: &mut $r,
        ) {
            type C = Complex<$r>;
            let (zero, one) = (0.0 as $r, 1.0 as $r);
            let cone = C::new(one, zero);
            if n <= 1 {
                *ssmin = zero;
                return;
            }
            let nu = n as usize;
            let (ix, iy) = (incx as usize, incy as usize);
            let mut tau = C::new(zero, zero);
            let mut alpha = x.get_data()[0];
            let mut xv = vget(x.get_data(), ix, ix, nu - 1);
            $larfg(n, &mut alpha, &mut xv, 1, &mut tau);
            vput(x.get_data_mut(), ix, ix, nu - 1, &xv);
            let a11 = alpha;
            x.get_data_mut()[0] = cone;
            let xs = vget(x.get_data(), 0, ix, nu);
            let mut ys = vget(y.get_data(), 0, iy, nu);
            let c = neg(tau.conj() * $dotc(n, &xs, 1, &ys, 1));
            $axpy(n, c, &xs, 1, &mut ys, 1);
            vput(y.get_data_mut(), 0, iy, nu, &ys);
            let mut alpha2 = y.get_data()[iy];
            let m = nu - 2;
            let mut yv = vget(y.get_data(), 2 * iy, iy, m);
            $larfg(n - 1, &mut alpha2, &mut yv, 1, &mut tau);
            vput(y.get_data_mut(), 2 * iy, iy, m, &yv);
            y.get_data_mut()[iy] = alpha2;
            let a12 = y.get_data()[0];
            let a22 = alpha2;
            let mut ssmax = zero;
            $las2(a11.norm(), a12.norm(), a22.norm(), ssmin, &mut ssmax);
        }
    };
}
lapll_cplx!(
    /// Complex Single Precision implementation of lapll
    clapll,
    f32,
    clarfg,
    cdotc,
    caxpy,
    slas2
);
lapll_cplx!(
    /// Complex Double Precision implementation of lapll
    zlapll,
    f64,
    zlarfg,
    zdotc,
    zaxpy,
    dlas2
);

macro_rules! lags2_real {
    ($(#[$doc:meta])* $name:ident, $t:ty, $lasv2:ident) => {
        $(#[$doc])*
        ///
        /// Returns `(csu, snu, csv, snv, csq, snq)`.
        #[must_use]
        pub fn $name(upper: bool, a1: $t, a2: $t, a3: $t, b1: $t, b2: $t, b3: $t) -> ($t, $t, $t, $t, $t, $t) {
            let zero = 0.0 as $t;
            let (mut s1, mut s2, mut snr, mut csr, mut snl, mut csl) = (zero, zero, zero, zero, zero, zero);
            let (mut csq, mut snq, mut r) = (zero, zero, zero);
            let (csu, snu, csv, snv);
            if upper {
                let a = a1 * b3;
                let d = a3 * b1;
                let b = a2 * b1 - a1 * b2;
                $lasv2(a, b, d, &mut s1, &mut s2, &mut snr, &mut csr, &mut snl, &mut csl);
                if csl.abs() >= snl.abs() || csr.abs() >= snr.abs() {
                    let ua11r = csl * a1;
                    let ua12 = csl * a2 + snl * a3;
                    let vb11r = csr * b1;
                    let vb12 = csr * b2 + snr * b3;
                    let aua12 = csl.abs() * a2.abs() + snl.abs() * a3.abs();
                    let avb12 = csr.abs() * b2.abs() + snr.abs() * b3.abs();
                    if (ua11r.abs() + ua12.abs()) != zero {
                        if aua12 / (ua11r.abs() + ua12.abs()) <= avb12 / (vb11r.abs() + vb12.abs()) {
                            crate::lartg::lartg(-ua11r, ua12, &mut csq, &mut snq, &mut r);
                        } else {
                            crate::lartg::lartg(-vb11r, vb12, &mut csq, &mut snq, &mut r);
                        }
                    } else {
                        crate::lartg::lartg(-vb11r, vb12, &mut csq, &mut snq, &mut r);
                    }
                    csu = csl;
                    snu = -snl;
                    csv = csr;
                    snv = -snr;
                } else {
                    let ua21 = -snl * a1;
                    let ua22 = -snl * a2 + csl * a3;
                    let vb21 = -snr * b1;
                    let vb22 = -snr * b2 + csr * b3;
                    let aua22 = snl.abs() * a2.abs() + csl.abs() * a3.abs();
                    let avb22 = snr.abs() * b2.abs() + csr.abs() * b3.abs();
                    if (ua21.abs() + ua22.abs()) != zero {
                        if aua22 / (ua21.abs() + ua22.abs()) <= avb22 / (vb21.abs() + vb22.abs()) {
                            crate::lartg::lartg(-ua21, ua22, &mut csq, &mut snq, &mut r);
                        } else {
                            crate::lartg::lartg(-vb21, vb22, &mut csq, &mut snq, &mut r);
                        }
                    } else {
                        crate::lartg::lartg(-vb21, vb22, &mut csq, &mut snq, &mut r);
                    }
                    csu = snl;
                    snu = csl;
                    csv = snr;
                    snv = csr;
                }
            } else {
                let a = a1 * b3;
                let d = a3 * b1;
                let c = a2 * b3 - a3 * b2;
                $lasv2(a, c, d, &mut s1, &mut s2, &mut snr, &mut csr, &mut snl, &mut csl);
                if csr.abs() >= snr.abs() || csl.abs() >= snl.abs() {
                    let ua21 = -snr * a1 + csr * a2;
                    let ua22r = csr * a3;
                    let vb21 = -snl * b1 + csl * b2;
                    let vb22r = csl * b3;
                    let aua21 = snr.abs() * a1.abs() + csr.abs() * a2.abs();
                    let avb21 = snl.abs() * b1.abs() + csl.abs() * b2.abs();
                    if (ua21.abs() + ua22r.abs()) != zero {
                        if aua21 / (ua21.abs() + ua22r.abs()) <= avb21 / (vb21.abs() + vb22r.abs()) {
                            crate::lartg::lartg(ua22r, ua21, &mut csq, &mut snq, &mut r);
                        } else {
                            crate::lartg::lartg(vb22r, vb21, &mut csq, &mut snq, &mut r);
                        }
                    } else {
                        crate::lartg::lartg(vb22r, vb21, &mut csq, &mut snq, &mut r);
                    }
                    csu = csr;
                    snu = -snr;
                    csv = csl;
                    snv = -snl;
                } else {
                    let ua11 = csr * a1 + snr * a2;
                    let ua12 = snr * a3;
                    let vb11 = csl * b1 + snl * b2;
                    let vb12 = snl * b3;
                    let aua11 = csr.abs() * a1.abs() + snr.abs() * a2.abs();
                    let avb11 = csl.abs() * b1.abs() + snl.abs() * b2.abs();
                    if (ua11.abs() + ua12.abs()) != zero {
                        if aua11 / (ua11.abs() + ua12.abs()) <= avb11 / (vb11.abs() + vb12.abs()) {
                            crate::lartg::lartg(ua12, ua11, &mut csq, &mut snq, &mut r);
                        } else {
                            crate::lartg::lartg(vb12, vb11, &mut csq, &mut snq, &mut r);
                        }
                    } else {
                        crate::lartg::lartg(vb12, vb11, &mut csq, &mut snq, &mut r);
                    }
                    csu = snr;
                    snu = csr;
                    csv = snl;
                    snv = csl;
                }
            }
            (csu, snu, csv, snv, csq, snq)
        }
    };
}
lags2_real!(
    /// Real Single Precision implementation of lags2
    slags2,
    f32,
    slasv2
);
lags2_real!(
    /// Real Double Precision implementation of lags2
    dlags2,
    f64,
    dlasv2
);

macro_rules! lags2_cplx {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lasv2:ident, $lartg:ident) => {
        $(#[$doc])*
        ///
        /// Returns `(csu, snu, csv, snv, csq, snq)`.
        #[must_use]
        pub fn $name(
            upper: bool, a1: $r, a2: Complex<$r>, a3: $r, b1: $r, b2: Complex<$r>, b3: $r,
        ) -> ($r, Complex<$r>, $r, Complex<$r>, $r, Complex<$r>) {
            type C = Complex<$r>;
            let (zero, one) = (0.0 as $r, 1.0 as $r);
            let cr = |v: $r| C::new(v, zero);
            let cabs1 = |t: C| t.re.abs() + t.im.abs();
            let (mut s1, mut s2, mut snr, mut csr, mut snl, mut csl) = (zero, zero, zero, zero, zero, zero);
            let mut csq = zero;
            let mut snq = C::new(zero, zero);
            let mut r = C::new(zero, zero);
            let (csu, snu, csv, snv);
            if upper {
                let a = a1 * b3;
                let d = a3 * b1;
                let b = a2 * cr(b1) - cr(a1) * b2;
                let fb = b.norm();
                let mut d1 = cr(one);
                if fb != zero {
                    d1 = b / fb;
                }
                $lasv2(a, fb, d, &mut s1, &mut s2, &mut snr, &mut csr, &mut snl, &mut csl);
                if csl.abs() >= snl.abs() || csr.abs() >= snr.abs() {
                    let ua11r = csl * a1;
                    let ua12 = cr(csl) * a2 + d1 * cr(snl) * cr(a3);
                    let vb11r = csr * b1;
                    let vb12 = cr(csr) * b2 + d1 * cr(snr) * cr(b3);
                    let aua12 = csl.abs() * cabs1(a2) + snl.abs() * a3.abs();
                    let avb12 = csr.abs() * cabs1(b2) + snr.abs() * b3.abs();
                    if (ua11r.abs() + cabs1(ua12)) == zero {
                        $lartg(neg(cr(vb11r)), vb12.conj(), &mut csq, &mut snq, &mut r);
                    } else if (vb11r.abs() + cabs1(vb12)) == zero {
                        $lartg(neg(cr(ua11r)), ua12.conj(), &mut csq, &mut snq, &mut r);
                    } else if aua12 / (ua11r.abs() + cabs1(ua12)) <= avb12 / (vb11r.abs() + cabs1(vb12)) {
                        $lartg(neg(cr(ua11r)), ua12.conj(), &mut csq, &mut snq, &mut r);
                    } else {
                        $lartg(neg(cr(vb11r)), vb12.conj(), &mut csq, &mut snq, &mut r);
                    }
                    csu = csl;
                    snu = neg(d1 * cr(snl));
                    csv = csr;
                    snv = neg(d1 * cr(snr));
                } else {
                    let ua21 = neg(d1.conj() * cr(snl)) * cr(a1);
                    let ua22 = neg(d1.conj() * cr(snl)) * a2 + cr(csl) * cr(a3);
                    let vb21 = neg(d1.conj() * cr(snr)) * cr(b1);
                    let vb22 = neg(d1.conj() * cr(snr)) * b2 + cr(csr) * cr(b3);
                    let aua22 = snl.abs() * cabs1(a2) + csl.abs() * a3.abs();
                    let avb22 = snr.abs() * cabs1(b2) + csr.abs() * b3.abs();
                    if (cabs1(ua21) + cabs1(ua22)) == zero {
                        $lartg(neg(vb21.conj()), vb22.conj(), &mut csq, &mut snq, &mut r);
                    } else if (cabs1(vb21) + vb22.norm()) == zero {
                        $lartg(neg(ua21.conj()), ua22.conj(), &mut csq, &mut snq, &mut r);
                    } else if aua22 / (cabs1(ua21) + cabs1(ua22)) <= avb22 / (cabs1(vb21) + cabs1(vb22)) {
                        $lartg(neg(ua21.conj()), ua22.conj(), &mut csq, &mut snq, &mut r);
                    } else {
                        $lartg(neg(vb21.conj()), vb22.conj(), &mut csq, &mut snq, &mut r);
                    }
                    csu = snl;
                    snu = d1 * cr(csl);
                    csv = snr;
                    snv = d1 * cr(csr);
                }
            } else {
                let a = a1 * b3;
                let d = a3 * b1;
                let c = a2 * cr(b3) - cr(a3) * b2;
                let fc = c.norm();
                let mut d1 = cr(one);
                if fc != zero {
                    d1 = c / fc;
                }
                $lasv2(a, fc, d, &mut s1, &mut s2, &mut snr, &mut csr, &mut snl, &mut csl);
                if csr.abs() >= snr.abs() || csl.abs() >= snl.abs() {
                    let ua21 = neg(d1 * cr(snr)) * cr(a1) + cr(csr) * a2;
                    let ua22r = csr * a3;
                    let vb21 = neg(d1 * cr(snl)) * cr(b1) + cr(csl) * b2;
                    let vb22r = csl * b3;
                    let aua21 = snr.abs() * a1.abs() + csr.abs() * cabs1(a2);
                    let avb21 = snl.abs() * b1.abs() + csl.abs() * cabs1(b2);
                    if (cabs1(ua21) + ua22r.abs()) == zero {
                        $lartg(cr(vb22r), vb21, &mut csq, &mut snq, &mut r);
                    } else if (cabs1(vb21) + vb22r.abs()) == zero {
                        $lartg(cr(ua22r), ua21, &mut csq, &mut snq, &mut r);
                    } else if aua21 / (cabs1(ua21) + ua22r.abs()) <= avb21 / (cabs1(vb21) + vb22r.abs()) {
                        $lartg(cr(ua22r), ua21, &mut csq, &mut snq, &mut r);
                    } else {
                        $lartg(cr(vb22r), vb21, &mut csq, &mut snq, &mut r);
                    }
                    csu = csr;
                    snu = neg(d1.conj() * cr(snr));
                    csv = csl;
                    snv = neg(d1.conj() * cr(snl));
                } else {
                    let ua11 = cr(csr) * cr(a1) + d1.conj() * cr(snr) * a2;
                    let ua12 = d1.conj() * cr(snr) * cr(a3);
                    let vb11 = cr(csl) * cr(b1) + d1.conj() * cr(snl) * b2;
                    let vb12 = d1.conj() * cr(snl) * cr(b3);
                    let aua11 = csr.abs() * a1.abs() + snr.abs() * cabs1(a2);
                    let avb11 = csl.abs() * b1.abs() + snl.abs() * cabs1(b2);
                    if (cabs1(ua11) + cabs1(ua12)) == zero {
                        $lartg(vb12, vb11, &mut csq, &mut snq, &mut r);
                    } else if (cabs1(vb11) + cabs1(vb12)) == zero {
                        $lartg(ua12, ua11, &mut csq, &mut snq, &mut r);
                    } else if aua11 / (cabs1(ua11) + cabs1(ua12)) <= avb11 / (cabs1(vb11) + cabs1(vb12)) {
                        $lartg(ua12, ua11, &mut csq, &mut snq, &mut r);
                    } else {
                        $lartg(vb12, vb11, &mut csq, &mut snq, &mut r);
                    }
                    csu = snr;
                    snu = d1.conj() * cr(csr);
                    csv = snl;
                    snv = d1.conj() * cr(csl);
                }
            }
            (csu, snu, csv, snv, csq, snq)
        }
    };
}
lags2_cplx!(
    /// Complex Single Precision implementation of lags2
    clags2,
    f32,
    slasv2,
    clartg
);
lags2_cplx!(
    /// Complex Double Precision implementation of lags2
    zlags2,
    f64,
    dlasv2,
    zlartg
);

macro_rules! laic1_real {
    ($(#[$doc:meta])* $name:ident, $t:ty, $dot:ident, $lam:ident) => {
        $(#[$doc])*
        ///
        /// Returns `(sestpr, s, c)`.
        #[must_use]
        pub fn $name(job: i32, j: i32, x: &FortranArray<$t>, sest: $t, w: &FortranArray<$t>, gamma: $t) -> ($t, $t, $t) {
            let (zero, one, two, half, four) = (0.0 as $t, 1.0 as $t, 2.0 as $t, 0.5 as $t, 4.0 as $t);
            let eps = $lam(MachineParam::Eps);
            let alpha = $dot(j, x, 1, w, 1);
            let absalp = alpha.abs();
            let absgam = gamma.abs();
            let absest = sest.abs();
            let (mut s, mut c, sestpr);
            if job == 1 {
                if sest == zero {
                    let s1 = absgam.max(absalp);
                    if s1 == zero {
                        return (zero, zero, one);
                    }
                    s = alpha / s1;
                    c = gamma / s1;
                    let tmp = (s * s + c * c).sqrt();
                    return (s1 * tmp, s / tmp, c / tmp);
                } else if absgam <= eps * absest {
                    let tmp = absest.max(absalp);
                    let s1 = absest / tmp;
                    let s2 = absalp / tmp;
                    return (tmp * (s1 * s1 + s2 * s2).sqrt(), one, zero);
                } else if absalp <= eps * absest {
                    let (s1, s2) = (absgam, absest);
                    return if s1 <= s2 { (s2, one, zero) } else { (s1, zero, one) };
                } else if absest <= eps * absalp || absest <= eps * absgam {
                    let (s1, s2) = (absgam, absalp);
                    if s1 <= s2 {
                        let tmp = s1 / s2;
                        s = (one + tmp * tmp).sqrt();
                        sestpr = s2 * s;
                        c = (gamma / s2) / s;
                        s = one.copysign(alpha) / s;
                    } else {
                        let tmp = s2 / s1;
                        c = (one + tmp * tmp).sqrt();
                        sestpr = s1 * c;
                        s = (alpha / s1) / c;
                        c = one.copysign(gamma) / c;
                    }
                    return (sestpr, s, c);
                } else {
                    let zeta1 = alpha / absest;
                    let zeta2 = gamma / absest;
                    let b = (one - zeta1 * zeta1 - zeta2 * zeta2) * half;
                    c = zeta1 * zeta1;
                    let t = if b > zero { c / (b + (b * b + c).sqrt()) } else { (b * b + c).sqrt() - b };
                    let sine = -zeta1 / t;
                    let cosine = -zeta2 / (one + t);
                    let tmp = (sine * sine + cosine * cosine).sqrt();
                    return ((t + one).sqrt() * absest, sine / tmp, cosine / tmp);
                }
            } else if job == 2 {
                if sest == zero {
                    let (sine, cosine) = if absgam.max(absalp) == zero { (one, zero) } else { (-gamma, alpha) };
                    let s1 = sine.abs().gmax(cosine.abs());
                    s = sine / s1;
                    c = cosine / s1;
                    let tmp = (s * s + c * c).sqrt();
                    return (zero, s / tmp, c / tmp);
                } else if absgam <= eps * absest {
                    return (absgam, zero, one);
                } else if absalp <= eps * absest {
                    let (s1, s2) = (absgam, absest);
                    return if s1 <= s2 { (s1, zero, one) } else { (s2, one, zero) };
                } else if absest <= eps * absalp || absest <= eps * absgam {
                    let (s1, s2) = (absgam, absalp);
                    if s1 <= s2 {
                        let tmp = s1 / s2;
                        c = (one + tmp * tmp).sqrt();
                        sestpr = absest * (tmp / c);
                        s = -(gamma / s2) / c;
                        c = one.copysign(alpha) / c;
                    } else {
                        let tmp = s2 / s1;
                        s = (one + tmp * tmp).sqrt();
                        sestpr = absest / s;
                        c = (alpha / s1) / s;
                        s = -one.copysign(gamma) / s;
                    }
                    return (sestpr, s, c);
                } else {
                    let zeta1 = alpha / absest;
                    let zeta2 = gamma / absest;
                    let norma = (one + zeta1 * zeta1 + (zeta1 * zeta2).abs()).max((zeta1 * zeta2).abs() + zeta2 * zeta2);
                    let test = one + two * (zeta1 - zeta2) * (zeta1 + zeta2);
                    let (sine, cosine, sp);
                    if test >= zero {
                        let b = (zeta1 * zeta1 + zeta2 * zeta2 + one) * half;
                        c = zeta2 * zeta2;
                        let t = c / (b + (b * b - c).abs().sqrt());
                        sine = zeta1 / (one - t);
                        cosine = -zeta2 / t;
                        sp = (t + four * eps * eps * norma).sqrt() * absest;
                    } else {
                        let b = (zeta2 * zeta2 + zeta1 * zeta1 - one) * half;
                        c = zeta1 * zeta1;
                        let t = if b >= zero { -c / (b + (b * b + c).sqrt()) } else { b - (b * b + c).sqrt() };
                        sine = -zeta1 / t;
                        cosine = -zeta2 / (one + t);
                        sp = (one + t + four * eps * eps * norma).sqrt() * absest;
                    }
                    let tmp = (sine * sine + cosine * cosine).sqrt();
                    return (sp, sine / tmp, cosine / tmp);
                }
            }
            (zero, zero, zero)
        }
    };
}
laic1_real!(
    /// Real Single Precision implementation of laic1
    slaic1,
    f32,
    sdot,
    slamch
);
laic1_real!(
    /// Real Double Precision implementation of laic1
    dlaic1,
    f64,
    ddot,
    dlamch
);
