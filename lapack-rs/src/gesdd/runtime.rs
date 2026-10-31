//! Run-time support for the generated `gesdd` control flow.
//!
//! `gesdd` is built from the same blocks as `gesvd` (see
//! [`crate::gesvd::runtime`], whose sub-array addressing scheme it reuses)
//! plus the divide-and-conquer bidiagonal SVD [`crate::bdsdc`] and, for
//! complex data, the real/complex mixed products `lacp2`, `lacrm` and
//! `larcm`. The real factors those produce live in `RWORK`, so besides the
//! matrix-typed windows of `gesvd` this layer needs *real matrix* windows.
//!
//! The scratch space the reference passes along (`WORK( NWORK )`,
//! `RWORK( NRWORK )`) is freshly allocated here: the callees fully
//! initialise it before reading it, so it never influences a result.

#![allow(
    clippy::type_complexity,
    clippy::too_many_arguments,
    clippy::redundant_pub_crate
)]

use fortran_array::prelude::*;
use num_core::Zero;

use crate::error::Result;
use crate::gesvd::runtime::{Buf, CplxCtx, Fns, H, RealCtx, SvdCtx, dim};
use crate::options::{Compz, Uplo};

type Fa<T> = FortranArray<T>;

/// `bdsdc` for one precision.
pub(crate) type BdsdcFn<R> = fn(
    Uplo,
    Compz,
    i32,
    &mut Fa<R>,
    &mut Fa<R>,
    &mut Fa<R>,
    i32,
    &mut Fa<R>,
    i32,
    &mut Fa<R>,
    &mut Fa<i32>,
) -> Result<i32>;

/// The mixed real/complex helpers of the complex driver.
#[derive(Clone, Copy)]
pub(crate) struct CxFns<T: Number, R: Number> {
    pub lacp2: fn(Option<Uplo>, i32, i32, &Fa<R>, i32, &mut Fa<T>, i32),
    pub lacrm: fn(i32, i32, &Fa<T>, i32, &Fa<R>, i32, &mut Fa<T>, i32, &mut Fa<R>),
    pub larcm: fn(i32, i32, &Fa<R>, i32, &Fa<T>, i32, &mut Fa<T>, i32, &mut Fa<R>),
}

/// What `gesdd` needs on top of the `gesvd` building blocks.
pub(crate) trait DdCtx: SvdCtx {
    fn bdsdc_fn(&self) -> BdsdcFn<Self::R>;
    fn iwork(&mut self) -> &mut Fa<i32>;

    /// A `ld x cols` real array holding the `rows x cols` block at `h`.
    fn get_rmat(&mut self, h: H, rows: i32, cols: i32, ld: i32) -> Fa<Self::R> {
        let (rows, cols, ld) = (dim(rows), dim(cols), dim(ld).max(1));
        let mut v = vec![Self::R::zero(); ld * cols.max(1)];
        if h.buf != Buf::Dum {
            let src = self.rb(h.buf);
            for j in 0..cols {
                v[j * ld..j * ld + rows]
                    .copy_from_slice(&src[h.off + j * ld..h.off + j * ld + rows]);
            }
        }
        Fa::new(&v, &[ld, cols.max(1)])
    }

    fn put_rmat(&mut self, h: H, rows: i32, cols: i32, ld: i32, m: &Fa<Self::R>) {
        if h.buf == Buf::Dum {
            return;
        }
        let (rows, cols, ld) = (dim(rows), dim(cols), dim(ld).max(1));
        let src = m.get_data();
        let dst = self.rb(h.buf);
        for j in 0..cols {
            dst[h.off + j * ld..h.off + j * ld + rows].copy_from_slice(&src[j * ld..j * ld + rows]);
        }
    }

    /// `DBDSDC( uplo, compq, n, d, e, u, ldu, vt, ldvt, DUM, IDUM, WORK, IWORK, INFO )`.
    fn bdsdc(
        &mut self,
        uplo: Uplo,
        compq: Compz,
        n: i32,
        d: H,
        e: H,
        u: H,
        ldu: i32,
        vt: H,
        ldvt: i32,
    ) -> Result<i32> {
        let want = compq == Compz::Identity;
        let vn = if want { n } else { 1 };
        let mut dv = self.get_rvec(d, n);
        let mut ev = self.get_rvec(e, n - 1);
        let mut um = self.get_rmat(u, vn, vn, ldu);
        let mut vtm = self.get_rmat(vt, vn, vn, ldvt);
        let wl = dim(3 * n * n + 4 * n).max(8);
        let mut w = Fa::new(&vec![Self::R::zero(); wl], &[wl]);
        let f = self.bdsdc_fn();
        let info = f(
            uplo,
            compq,
            n,
            &mut dv,
            &mut ev,
            &mut um,
            ldu,
            &mut vtm,
            ldvt,
            &mut w,
            self.iwork(),
        )?;
        self.put_rvec(d, n, &dv);
        self.put_rvec(e, n - 1, &ev);
        if want {
            self.put_rmat(u, n, n, ldu, &um);
            self.put_rmat(vt, n, n, ldvt, &vtm);
        }
        Ok(info)
    }
}

/// The complex-only helpers.
pub(crate) trait CxCtx: DdCtx {
    fn cx_fns(&self) -> CxFns<Self::T, Self::R>;

    fn rscratch(len: i32) -> Fa<Self::R> {
        let len = dim(len).max(1);
        Fa::new(&vec![Self::R::zero(); len], &[len])
    }

    /// `ZLACP2`: real `a` into complex `b`.
    fn lacp2(
        &mut self,
        uplo: Option<Uplo>,
        m: i32,
        n: i32,
        a: H,
        lda: i32,
        b: H,
        ldb: i32,
    ) -> Result<()> {
        let am = self.get_rmat(a, m, n, lda);
        let mut bm = self.get_mat(b, m, n, ldb);
        (self.cx_fns().lacp2)(uplo, m, n, &am, lda, &mut bm, ldb);
        self.put_mat(b, m, n, ldb, &bm);
        Ok(())
    }

    /// `ZLACRM`: complex `m x n` times real `n x n`.
    fn lacrm(
        &mut self,
        m: i32,
        n: i32,
        a: H,
        lda: i32,
        b: H,
        ldb: i32,
        c: H,
        ldc: i32,
    ) -> Result<()> {
        let am = self.get_mat(a, m, n, lda);
        let bm = self.get_rmat(b, n, n, ldb);
        let mut cm = self.get_mat(c, m, n, ldc);
        let mut rw = Self::rscratch(2 * m * n);
        (self.cx_fns().lacrm)(m, n, &am, lda, &bm, ldb, &mut cm, ldc, &mut rw);
        self.put_mat(c, m, n, ldc, &cm);
        Ok(())
    }

    /// `ZLARCM`: real `m x m` times complex `m x n`.
    fn larcm(
        &mut self,
        m: i32,
        n: i32,
        a: H,
        lda: i32,
        b: H,
        ldb: i32,
        c: H,
        ldc: i32,
    ) -> Result<()> {
        let am = self.get_rmat(a, m, m, lda);
        let bm = self.get_mat(b, m, n, ldb);
        let mut cm = self.get_mat(c, m, n, ldc);
        let mut rw = Self::rscratch(2 * m * n);
        (self.cx_fns().larcm)(m, n, &am, lda, &bm, ldb, &mut cm, ldc, &mut rw);
        self.put_mat(c, m, n, ldc, &cm);
        Ok(())
    }
}

// ------------------------------------------------------------------ contexts

/// Real data.
pub(crate) struct RealDd<'a, R: RealScalar> {
    pub base: RealCtx<'a, R>,
    pub iw: &'a mut Fa<i32>,
    pub bd: BdsdcFn<R>,
}

impl<R: RealScalar> SvdCtx for RealDd<'_, R> {
    type T = R;
    type R = R;
    fn tb(&mut self, b: Buf) -> &mut [R] {
        self.base.tb(b)
    }
    fn rb(&mut self, b: Buf) -> &mut [R] {
        self.base.rb(b)
    }
    fn fns(&self) -> Fns<R, R> {
        self.base.fns()
    }
}

impl<R: RealScalar> DdCtx for RealDd<'_, R> {
    fn bdsdc_fn(&self) -> BdsdcFn<R> {
        self.bd
    }
    fn iwork(&mut self) -> &mut Fa<i32> {
        self.iw
    }
}

/// Complex data.
pub(crate) struct CplxDd<'a, T: Scalar<Real = R> + Number, R: RealScalar> {
    pub base: CplxCtx<'a, T, R>,
    pub iw: &'a mut Fa<i32>,
    pub bd: BdsdcFn<R>,
    pub cx: CxFns<T, R>,
}

impl<T: Scalar<Real = R> + Number, R: RealScalar> SvdCtx for CplxDd<'_, T, R> {
    type T = T;
    type R = R;
    fn tb(&mut self, b: Buf) -> &mut [T] {
        self.base.tb(b)
    }
    fn rb(&mut self, b: Buf) -> &mut [R] {
        self.base.rb(b)
    }
    fn fns(&self) -> Fns<T, R> {
        self.base.fns()
    }
}

impl<T: Scalar<Real = R> + Number, R: RealScalar> DdCtx for CplxDd<'_, T, R> {
    fn bdsdc_fn(&self) -> BdsdcFn<R> {
        self.bd
    }
    fn iwork(&mut self) -> &mut Fa<i32> {
        self.iw
    }
}

impl<T: Scalar<Real = R> + Number, R: RealScalar> CxCtx for CplxDd<'_, T, R> {
    fn cx_fns(&self) -> CxFns<T, R> {
        self.cx
    }
}
