//! Run-time support for the generated `gesvd` control flow.
//!
//! The reference `GESVD` is ~1,600 lines of nested branches over a handful of
//! building blocks (`GEQRF`, `GEBRD`, `ORGBR`, `BDSQR`, ...), and almost every
//! call addresses a *sub-block of its `WORK` argument* (`WORK( IR )`,
//! `WORK( IU )`, ...) or of `A`, `U`, `VT` (`A( I, 1 )`, `VT( 2, 1 )`). This
//! crate's routines take whole arrays, so each call here goes through a small
//! wrapper that
//!
//! 1. copies the addressed regions out of the flat buffers into compact
//!    arrays,
//! 2. calls the crate's own routine on them, and
//! 3. copies the results back.
//!
//! Because every routine is deterministic in its inputs, this is bit-for-bit
//! the same computation as the reference's in-place call. The flat `WORK`
//! buffer keeps the reference's exact layout (so regions can overlap across
//! *stages* just as in Fortran). The scratch space a callee is given is
//! freshly allocated with the length the reference would pass
//! (`LWORK-IWORK+1`), because that length steers the callee's blocking.
//!
//! The control flow itself is generated from the reference source by
//! `tools/gen_gesvd.py`; see `real_gen.rs` and `complex_gen.rs`.

// The routine table and the reference's long argument lists make some types
// unavoidably wide; naming each one would only obscure the correspondence
// with the reference signatures.
#![allow(
    clippy::type_complexity,
    clippy::too_many_arguments,
    clippy::redundant_pub_crate
)]

use fortran_array::prelude::*;
use num_core::Zero;

use crate::error::Result;
use crate::options::{Side, Trans, Uplo, Vect};

/// Which flat buffer a handle points into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Buf {
    A,
    U,
    Vt,
    /// The `WORK` argument.
    W,
    /// The singular values.
    S,
    /// The `RWORK` argument (complex only).
    Rw,
    /// A placeholder for an argument the callee never touches (`DUM`).
    Dum,
}

/// A buffer plus a 0-based element offset: the reference's `WORK( IR )`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct H {
    pub buf: Buf,
    pub off: usize,
}

impl H {
    pub(crate) const fn a(off: usize) -> Self {
        Self { buf: Buf::A, off }
    }
    pub(crate) const fn u(off: usize) -> Self {
        Self { buf: Buf::U, off }
    }
    pub(crate) const fn vt(off: usize) -> Self {
        Self { buf: Buf::Vt, off }
    }
    pub(crate) const fn w(off: usize) -> Self {
        Self { buf: Buf::W, off }
    }
    pub(crate) const fn s(off: usize) -> Self {
        Self { buf: Buf::S, off }
    }
    pub(crate) const fn rw(off: usize) -> Self {
        Self { buf: Buf::Rw, off }
    }
    pub(crate) const fn dum() -> Self {
        Self {
            buf: Buf::Dum,
            off: 0,
        }
    }
}

type Fa<T> = FortranArray<T>;

/// The routines `gesvd` is built from, for one precision.
#[derive(Clone, Copy)]
pub(crate) struct Fns<T: Number, R: Number> {
    pub geqrf: fn(i32, i32, &mut Fa<T>, i32, &mut Fa<T>, &mut Fa<T>) -> Result<()>,
    pub gelqf: fn(i32, i32, &mut Fa<T>, i32, &mut Fa<T>, &mut Fa<T>) -> Result<()>,
    pub orgqr: fn(i32, i32, i32, &mut Fa<T>, i32, &Fa<T>, &mut Fa<T>) -> Result<()>,
    pub orglq: fn(i32, i32, i32, &mut Fa<T>, i32, &Fa<T>, &mut Fa<T>) -> Result<()>,
    pub gebrd: fn(
        i32,
        i32,
        &mut Fa<T>,
        i32,
        &mut Fa<R>,
        &mut Fa<R>,
        &mut Fa<T>,
        &mut Fa<T>,
        &mut Fa<T>,
    ) -> Result<()>,
    pub orgbr: fn(Vect, i32, i32, i32, &mut Fa<T>, i32, &Fa<T>, &mut Fa<T>) -> Result<()>,
    pub ormbr: fn(
        Vect,
        Side,
        Trans,
        i32,
        i32,
        i32,
        &Fa<T>,
        i32,
        &Fa<T>,
        &mut Fa<T>,
        i32,
        &mut Fa<T>,
    ) -> Result<()>,
    pub bdsqr: fn(
        Uplo,
        i32,
        i32,
        i32,
        i32,
        &mut Fa<R>,
        &mut Fa<R>,
        &mut Fa<T>,
        i32,
        &mut Fa<T>,
        i32,
        &mut Fa<T>,
        i32,
        &mut Fa<R>,
    ) -> Result<i32>,
    pub lacpy: fn(Option<Uplo>, i32, i32, &Fa<T>, i32, &mut Fa<T>, i32),
    pub laset: fn(Option<Uplo>, i32, i32, T, T, &mut Fa<T>, i32),
    pub gemm: fn(
        Trans,
        Trans,
        i32,
        i32,
        i32,
        T,
        &Fa<T>,
        i32,
        &Fa<T>,
        i32,
        T,
        &mut Fa<T>,
        i32,
    ) -> Result<()>,
}

/// The buffers and building blocks of one `gesvd` call.
pub(crate) trait SvdCtx {
    type T: Scalar<Real = Self::R> + Number;
    type R: RealScalar;

    /// The matrix-typed buffers: `A`, `U`, `VT` and `WORK`.
    fn tb(&mut self, b: Buf) -> &mut [Self::T];
    /// The real-typed buffers: `S`, and `RWORK` (or `WORK` for real data).
    fn rb(&mut self, b: Buf) -> &mut [Self::R];
    fn fns(&self) -> Fns<Self::T, Self::R>;

    // ----------------------------------------------------------- copy in/out

    /// A `ld x cols` array holding the `rows x cols` block at `h`.
    fn get_mat(&mut self, h: H, rows: i32, cols: i32, ld: i32) -> Fa<Self::T> {
        let (rows, cols, ld) = (dim(rows), dim(cols), dim(ld).max(1));
        let mut v = vec![Self::T::zero(); ld * cols.max(1)];
        if h.buf != Buf::Dum && rows > 0 {
            let src = self.tb(h.buf);
            // a block the routine never references may be a short dummy array
            for j in 0..cols {
                let (lo, hi) = (h.off + j * ld, h.off + j * ld + rows);
                if hi > src.len() {
                    break;
                }
                v[j * ld..j * ld + rows].copy_from_slice(&src[lo..hi]);
            }
        }
        Fa::new(&v, &[ld, cols.max(1)])
    }

    fn put_mat(&mut self, h: H, rows: i32, cols: i32, ld: i32, m: &Fa<Self::T>) {
        if h.buf == Buf::Dum || rows <= 0 {
            return;
        }
        let (rows, cols, ld) = (dim(rows), dim(cols), dim(ld).max(1));
        let src = m.get_data();
        let dst = self.tb(h.buf);
        for j in 0..cols {
            let (lo, hi) = (h.off + j * ld, h.off + j * ld + rows);
            if hi > dst.len() {
                break;
            }
            dst[lo..hi].copy_from_slice(&src[j * ld..j * ld + rows]);
        }
    }

    fn get_tvec(&mut self, h: H, len: i32) -> Fa<Self::T> {
        let len = dim(len);
        let mut v = vec![Self::T::zero(); len.max(1)];
        if h.buf != Buf::Dum {
            v[..len].copy_from_slice(&self.tb(h.buf)[h.off..h.off + len]);
        }
        Fa::new(&v, &[len.max(1)])
    }

    fn put_tvec(&mut self, h: H, len: i32, v: &Fa<Self::T>) {
        if h.buf != Buf::Dum {
            let len = dim(len);
            self.tb(h.buf)[h.off..h.off + len].copy_from_slice(&v.get_data()[..len]);
        }
    }

    fn get_rvec(&mut self, h: H, len: i32) -> Fa<Self::R> {
        let len = dim(len);
        let mut v = vec![Self::R::zero(); len.max(1)];
        if h.buf != Buf::Dum {
            v[..len].copy_from_slice(&self.rb(h.buf)[h.off..h.off + len]);
        }
        Fa::new(&v, &[len.max(1)])
    }

    fn put_rvec(&mut self, h: H, len: i32, v: &Fa<Self::R>) {
        if h.buf != Buf::Dum {
            let len = dim(len);
            self.rb(h.buf)[h.off..h.off + len].copy_from_slice(&v.get_data()[..len]);
        }
    }

    /// Scratch of exactly the length the reference would hand the callee.
    fn scratch(len: i32) -> Fa<Self::T> {
        let len = dim(len).max(1);
        Fa::new(&vec![Self::T::zero(); len], &[len])
    }

    // ------------------------------------------------------- building blocks

    fn geqrf(&mut self, m: i32, n: i32, a: H, lda: i32, tau: H, lwork: i32) -> Result<()> {
        let k = m.min(n);
        let mut am = self.get_mat(a, m, n, lda);
        let mut t = self.get_tvec(tau, k);
        let mut w = Self::scratch(lwork);
        (self.fns().geqrf)(m, n, &mut am, lda, &mut t, &mut w)?;
        self.put_mat(a, m, n, lda, &am);
        self.put_tvec(tau, k, &t);
        Ok(())
    }

    fn gelqf(&mut self, m: i32, n: i32, a: H, lda: i32, tau: H, lwork: i32) -> Result<()> {
        let k = m.min(n);
        let mut am = self.get_mat(a, m, n, lda);
        let mut t = self.get_tvec(tau, k);
        let mut w = Self::scratch(lwork);
        (self.fns().gelqf)(m, n, &mut am, lda, &mut t, &mut w)?;
        self.put_mat(a, m, n, lda, &am);
        self.put_tvec(tau, k, &t);
        Ok(())
    }

    fn orgqr(&mut self, m: i32, n: i32, k: i32, a: H, lda: i32, tau: H, lwork: i32) -> Result<()> {
        let mut am = self.get_mat(a, m, n, lda);
        let t = self.get_tvec(tau, k);
        let mut w = Self::scratch(lwork);
        (self.fns().orgqr)(m, n, k, &mut am, lda, &t, &mut w)?;
        self.put_mat(a, m, n, lda, &am);
        Ok(())
    }

    fn orglq(&mut self, m: i32, n: i32, k: i32, a: H, lda: i32, tau: H, lwork: i32) -> Result<()> {
        let mut am = self.get_mat(a, m, n, lda);
        let t = self.get_tvec(tau, k);
        let mut w = Self::scratch(lwork);
        (self.fns().orglq)(m, n, k, &mut am, lda, &t, &mut w)?;
        self.put_mat(a, m, n, lda, &am);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn gebrd(
        &mut self,
        m: i32,
        n: i32,
        a: H,
        lda: i32,
        d: H,
        e: H,
        tauq: H,
        taup: H,
        lwork: i32,
    ) -> Result<()> {
        let k = m.min(n);
        let mut am = self.get_mat(a, m, n, lda);
        let mut dv = self.get_rvec(d, k);
        let mut ev = self.get_rvec(e, k - 1);
        let mut tq = self.get_tvec(tauq, k);
        let mut tp = self.get_tvec(taup, k);
        let mut w = Self::scratch(lwork);
        (self.fns().gebrd)(
            m, n, &mut am, lda, &mut dv, &mut ev, &mut tq, &mut tp, &mut w,
        )?;
        self.put_mat(a, m, n, lda, &am);
        self.put_rvec(d, k, &dv);
        self.put_rvec(e, k - 1, &ev);
        self.put_tvec(tauq, k, &tq);
        self.put_tvec(taup, k, &tp);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn orgbr(
        &mut self,
        vect: Vect,
        m: i32,
        n: i32,
        k: i32,
        a: H,
        lda: i32,
        tau: H,
        lwork: i32,
    ) -> Result<()> {
        // `A` holds the reflectors on entry and the m x n result on exit. (For
        // `Q`, `n >= min(m, k)`; for `P`, `m >= min(n, k)`; so the reflectors
        // always fit inside the m x n block, even when `k` exceeds it.)
        let (rows, cols) = (m, n);
        let mut am = self.get_mat(a, rows, cols, lda);
        let t = self.get_tvec(tau, k.min(if vect == Vect::Q { m } else { n }));
        let mut w = Self::scratch(lwork);
        (self.fns().orgbr)(vect, m, n, k, &mut am, lda, &t, &mut w)?;
        self.put_mat(a, rows, cols, lda, &am);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn ormbr(
        &mut self,
        vect: Vect,
        side: Side,
        trans: Trans,
        m: i32,
        n: i32,
        k: i32,
        a: H,
        lda: i32,
        tau: H,
        c: H,
        ldc: i32,
        lwork: i32,
    ) -> Result<()> {
        let nq = if side == Side::Left { m } else { n };
        let (arows, acols) = match vect {
            Vect::Q => (nq, k.min(nq)),
            Vect::P => (nq.min(k), nq),
        };
        let am = self.get_mat(a, arows, acols, lda);
        let t = self.get_tvec(tau, nq.min(k));
        let mut cm = self.get_mat(c, m, n, ldc);
        let mut w = Self::scratch(lwork);
        (self.fns().ormbr)(
            vect, side, trans, m, n, k, &am, lda, &t, &mut cm, ldc, &mut w,
        )?;
        self.put_mat(c, m, n, ldc, &cm);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn bdsqr(
        &mut self,
        uplo: Uplo,
        n: i32,
        ncvt: i32,
        nru: i32,
        ncc: i32,
        d: H,
        e: H,
        vt: H,
        ldvt: i32,
        u: H,
        ldu: i32,
        c: H,
        ldc: i32,
    ) -> Result<i32> {
        let mut dv = self.get_rvec(d, n);
        let mut ev = self.get_rvec(e, n - 1);
        let mut vtm = self.get_mat(vt, n, ncvt, ldvt);
        let mut um = self.get_mat(u, nru, n, ldu);
        let mut cm = self.get_mat(c, n, ncc, ldc);
        let wl = dim(4 * n).max(4);
        let mut w = Fa::new(&vec![Self::R::zero(); wl], &[wl]);
        let info = (self.fns().bdsqr)(
            uplo, n, ncvt, nru, ncc, &mut dv, &mut ev, &mut vtm, ldvt, &mut um, ldu, &mut cm, ldc,
            &mut w,
        )?;
        self.put_rvec(d, n, &dv);
        self.put_rvec(e, n - 1, &ev);
        self.put_mat(vt, n, ncvt, ldvt, &vtm);
        self.put_mat(u, nru, n, ldu, &um);
        self.put_mat(c, n, ncc, ldc, &cm);
        Ok(info)
    }

    #[allow(clippy::too_many_arguments)]
    fn lacpy(
        &mut self,
        uplo: Option<Uplo>,
        m: i32,
        n: i32,
        a: H,
        lda: i32,
        b: H,
        ldb: i32,
    ) -> Result<()> {
        let am = self.get_mat(a, m, n, lda);
        let mut bm = self.get_mat(b, m, n, ldb);
        (self.fns().lacpy)(uplo, m, n, &am, lda, &mut bm, ldb);
        self.put_mat(b, m, n, ldb, &bm);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn laset(
        &mut self,
        uplo: Option<Uplo>,
        m: i32,
        n: i32,
        alpha: Self::T,
        beta: Self::T,
        a: H,
        lda: i32,
    ) -> Result<()> {
        let mut am = self.get_mat(a, m, n, lda);
        (self.fns().laset)(uplo, m, n, alpha, beta, &mut am, lda);
        self.put_mat(a, m, n, lda, &am);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm(
        &mut self,
        ta: Trans,
        tb: Trans,
        m: i32,
        n: i32,
        k: i32,
        alpha: Self::T,
        a: H,
        lda: i32,
        b: H,
        ldb: i32,
        beta: Self::T,
        c: H,
        ldc: i32,
    ) -> Result<()> {
        let am = self.get_mat(a, m, k, lda);
        let bm = self.get_mat(b, k, n, ldb);
        let mut cm = self.get_mat(c, m, n, ldc);
        (self.fns().gemm)(
            ta, tb, m, n, k, alpha, &am, lda, &bm, ldb, beta, &mut cm, ldc,
        )?;
        self.put_mat(c, m, n, ldc, &cm);
        Ok(())
    }
}

#[allow(clippy::cast_sign_loss)]
pub(crate) fn dim(x: i32) -> usize {
    x.max(0) as usize
}

/// Fortran `MAX` / `MIN` over several integers.
pub(crate) fn imax(v: &[i32]) -> i32 {
    v.iter().copied().max().unwrap_or(0)
}
pub(crate) fn imin(v: &[i32]) -> i32 {
    v.iter().copied().min().unwrap_or(0)
}

/// Element offset of `A( i, j )` (1-based) within a column-major array.
#[allow(clippy::cast_sign_loss)]
pub(crate) const fn off(i: i32, j: i32, ld: i32) -> usize {
    ((i - 1) + (j - 1) * ld) as usize
}

/// 0-based offset of the 1-based element `i` of a flat buffer.
#[allow(clippy::cast_sign_loss)]
pub(crate) const fn at(i: i32) -> usize {
    (i - 1) as usize
}

// ------------------------------------------------------------------ contexts

/// Real data: `WORK` also carries the (real) off-diagonal and `bdsqr` scratch.
pub(crate) struct RealCtx<'a, R: RealScalar> {
    pub a: &'a mut [R],
    pub u: &'a mut [R],
    pub vt: &'a mut [R],
    pub w: &'a mut [R],
    pub s: &'a mut [R],
    pub fns: Fns<R, R>,
}

impl<R: RealScalar> SvdCtx for RealCtx<'_, R> {
    type T = R;
    type R = R;
    fn tb(&mut self, b: Buf) -> &mut [R] {
        match b {
            Buf::A => self.a,
            Buf::U => self.u,
            Buf::Vt => self.vt,
            Buf::W => self.w,
            _ => unreachable!("real data has no buffer {b:?} of matrix type"),
        }
    }
    fn rb(&mut self, b: Buf) -> &mut [R] {
        match b {
            Buf::S => self.s,
            Buf::W => self.w,
            // Real data: the matrices are real vectors too (`gesdd` hands
            // `U`/`VT`/`WORK` sub-blocks to the real `bdsdc`).
            Buf::A => self.a,
            Buf::U => self.u,
            Buf::Vt => self.vt,
            _ => unreachable!("real data has no buffer {b:?} of vector type"),
        }
    }
    fn fns(&self) -> Fns<R, R> {
        self.fns
    }
}

/// Complex data: the off-diagonal and `bdsqr` scratch live in `RWORK`.
pub(crate) struct CplxCtx<'a, T: Scalar<Real = R> + Number, R: RealScalar> {
    pub a: &'a mut [T],
    pub u: &'a mut [T],
    pub vt: &'a mut [T],
    pub w: &'a mut [T],
    pub s: &'a mut [R],
    pub rw: &'a mut [R],
    pub fns: Fns<T, R>,
}

impl<T: Scalar<Real = R> + Number, R: RealScalar> SvdCtx for CplxCtx<'_, T, R> {
    type T = T;
    type R = R;
    fn tb(&mut self, b: Buf) -> &mut [T] {
        match b {
            Buf::A => self.a,
            Buf::U => self.u,
            Buf::Vt => self.vt,
            Buf::W => self.w,
            _ => unreachable!("complex data has no buffer {b:?} of matrix type"),
        }
    }
    fn rb(&mut self, b: Buf) -> &mut [R] {
        match b {
            Buf::S => self.s,
            Buf::Rw => self.rw,
            _ => unreachable!("complex data has no buffer {b:?} of vector type"),
        }
    }
    fn fns(&self) -> Fns<T, R> {
        self.fns
    }
}
