//! Shared pieces of the iterative refinement / error bound routines (`gerfs`,
//! `porfs`, `trrfs`): the backward error, the componentwise bound update and
//! the `lacn2` driven forward error estimate.

#![allow(
    clippy::assign_op_pattern,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::needless_range_loop,
    clippy::ptr_arg,
    clippy::redundant_pub_crate,
    clippy::too_many_arguments,
    clippy::type_complexity
)]

use fortran_array::prelude::*;
use num_core::Float;

use crate::helpers::blocks::vector;

/// Machine constants of one refinement run.
pub(crate) struct Consts<R> {
    pub(crate) eps: R,
    pub(crate) safe1: R,
    pub(crate) safe2: R,
    pub(crate) nz: R,
}

impl<R: RealScalar> Consts<R> {
    pub(crate) fn new(n: usize, eps: R, safmin: R) -> Self {
        let nz = R::from(n + 1).unwrap();
        let safe1 = nz * safmin;
        Self {
            eps,
            safe1,
            safe2: safe1 / eps,
            nz,
        }
    }
}

/// `S = max_i |res_i| / bnd_i` with the underflow-safe variant.
pub(crate) fn backward_error<T: Scalar + Number>(
    res: &[T],
    bnd: &[T::Real],
    c: &Consts<T::Real>,
) -> T::Real {
    let mut s = <T::Real as num_core::Zero>::zero();
    for i in 0..res.len() {
        if bnd[i] > c.safe2 {
            s = s.max(res[i].abs1() / bnd[i]);
        } else {
            s = s.max((res[i].abs1() + c.safe1) / (bnd[i] + c.safe1));
        }
    }
    s
}

/// `bnd_i = |res_i| + nz*eps*bnd_i (+ safe1)`.
pub(crate) fn update_bounds<T: Scalar + Number>(
    res: &[T],
    bnd: &mut [T::Real],
    c: &Consts<T::Real>,
) {
    for i in 0..res.len() {
        if bnd[i] > c.safe2 {
            bnd[i] = res[i].abs1() + c.nz * c.eps * bnd[i];
        } else {
            bnd[i] = res[i].abs1() + c.nz * c.eps * bnd[i] + c.safe1;
        }
    }
}

/// `res_i = bnd_i * res_i`.
pub(crate) fn scale_by_bounds<T: Scalar + Number>(res: &mut [T], bnd: &[T::Real]) {
    for i in 0..res.len() {
        res[i] = T::from_real(bnd[i]) * res[i];
    }
}

/// `FERR = FERR / max_i |x_i|` (unless that max is zero).
pub(crate) fn finish_ferr<T: Scalar + Number>(x: &[T], ferr: &mut T::Real) {
    let mut lstres = <T::Real as num_core::Zero>::zero();
    for v in x {
        lstres = lstres.max(v.abs1());
    }
    if lstres != <T::Real as num_core::Zero>::zero() {
        *ferr = *ferr / lstres;
    }
}

/// A dense vector as a `FortranArray`.
pub(crate) fn fa<T: Number>(x: &[T]) -> FortranArray<T> {
    vector(x)
}
