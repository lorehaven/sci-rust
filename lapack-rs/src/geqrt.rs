//! Blocked QR factorization with the compact WY representation (`geqrt`),
//! and its panel kernels `geqrt2` and `geqrt3`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `geqrt` computes `A = Q·R` with `Q = I - V·T·Vᴴ` accumulated in
//! `nb`-wide panels; each panel `T` is a (block-)upper triangular factor. The
//! panels are factored with the recursive `geqrt3`.
//!
//! # Arguments
//! - `m`, `n`, `nb`, `a`, `lda`: The matrix (overwritten by `R` and `V`).
//! - `t`, `ldt`: `[out]` the `nb`-by-`min(m,n)` block reflector factors.
//! - `work`: Scratch of `nb * n` entries.
//!
//! # Errors
//! `geqrt`: `m` (1), `n` (2), `nb` (3), `lda` (5), `ldt` (7). `geqrt2`/`geqrt3`:
//! `m` (1), `n` (2), `lda` (4), `ldt` (6).

#![allow(
    clippy::missing_const_for_fn,
    clippy::needless_pass_by_ref_mut,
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

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::gemm::gemm;
use crate::blas::trmm::trmm;
use crate::blas::trmv::trmv;
use crate::error::{LapackError, Result};
use crate::helpers::blocks::{block, put_block, vector, vget, vput};
use crate::helpers::lu::{gemm_buf, trmm_buf};
use crate::larfb::{clarfb, dlarfb, slarfb, zlarfb};
use crate::larfg::{clarfg, dlarfg, slarfg, zlarfg};
use crate::options::{Diag, Direct, Side, Storev, Trans, Uplo};

pub(crate) type Larfg<T> = fn(i32, &mut T, &mut FortranArray<T>, i32, &mut T);
#[allow(clippy::type_complexity)]
type Larfb<T> = fn(
    Side,
    Trans,
    Direct,
    Storev,
    i32,
    i32,
    i32,
    &FortranArray<T>,
    i32,
    &FortranArray<T>,
    i32,
    &mut FortranArray<T>,
    i32,
    &mut FortranArray<T>,
    i32,
) -> Result<()>;

/// `B := alpha·op(A)·B` (or `B·op(A)`) with `A` and `B` in different slices.
#[allow(clippy::too_many_arguments)]
pub(crate) fn trmm_ab<T: Scalar + Number>(
    side: Side,
    uplo: Uplo,
    tr: Trans,
    diag: Diag,
    m: usize,
    n: usize,
    alpha: T,
    a: &[T],
    ao: usize,
    lda: usize,
    b: &mut [T],
    bo: usize,
    ldb: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    let k = if side == Side::Left { m } else { n };
    let am = MatRef::new(&a[ao..], lda, k, k);
    let mut bm = MatMut::new(&mut b[bo..], ldb, m, n);
    let _ = trmm(
        side, uplo, tr, diag, m as i32, n as i32, alpha, &am, lda as i32, &mut bm, ldb as i32,
    );
}

/// `C := alpha·op(A)·op(B) + C` on compact blocks.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_into<T: Scalar + Number>(
    ta: Trans,
    tb: Trans,
    m: usize,
    n: usize,
    k: usize,
    alpha: T,
    am: &impl AsMat<T>,
    bm: &impl AsMat<T>,
    c: &mut [T],
    co: usize,
    ldc: usize,
) {
    let am = &am.as_mat();
    let bm = &bm.as_mat();
    if m == 0 || n == 0 {
        return;
    }
    let (ar, br) = (
        if ta == Trans::NoTranspose { m } else { k },
        if tb == Trans::NoTranspose { k } else { n },
    );
    let mut cm = MatMut::new(&mut c[co..], ldc, m, n);
    let _ = gemm(
        ta,
        tb,
        m as i32,
        n as i32,
        k as i32,
        alpha,
        am,
        ar.max(1) as i32,
        bm,
        br.max(1) as i32,
        T::one(),
        &mut cm,
        ldc as i32,
    );
}

pub(crate) fn conj_trans<T: Scalar>() -> Trans {
    if std::mem::size_of::<T>() == std::mem::size_of::<T::Real>() {
        Trans::Transpose
    } else {
        Trans::ConjugateTranspose
    }
}

/// Recursive panel factorization (`geqrt3`).
pub(crate) fn geqrt3<T: Scalar + Number>(
    m: usize,
    n: usize,
    a: &mut [T],
    lda: usize,
    t: &mut [T],
    ldt: usize,
    larfg: Larfg<T>,
) {
    let one = T::one();
    let mone = one.scale_real(-<T::Real as num_core::One>::one());
    let ct = conj_trans::<T>();
    let ia = |i: usize, j: usize| (i - 1) + (j - 1) * lda;
    let it = |i: usize, j: usize| (i - 1) + (j - 1) * ldt;
    if n == 1 {
        let mut alpha = a[ia(1, 1)];
        let xo = ia(m.min(2), 1);
        let mut x = vget(a, xo, 1, m - 1);
        let mut tau = T::zero();
        larfg(m as i32, &mut alpha, &mut x, 1, &mut tau);
        vput(a, xo, 1, m - 1, &x);
        a[ia(1, 1)] = alpha;
        t[it(1, 1)] = tau;
        return;
    }
    let n1 = n / 2;
    let n2 = n - n1;
    let j1 = (n1 + 1).min(n);
    let i1 = (n + 1).min(m);
    geqrt3(m, n1, a, lda, t, ldt, larfg);
    for j in 1..=n2 {
        for i in 1..=n1 {
            t[it(i, j + n1)] = a[ia(i, j + n1)];
        }
    }
    trmm_ab(
        Side::Left,
        Uplo::Lower,
        ct,
        Diag::Unit,
        n1,
        n2,
        one,
        a,
        ia(1, 1),
        lda,
        t,
        it(1, j1),
        ldt,
    );
    {
        let am = block(a, ia(j1, 1), lda, m - n1, n1);
        let bm = block(a, ia(j1, j1), lda, m - n1, n2);
        gemm_into(
            ct,
            Trans::NoTranspose,
            n1,
            n2,
            m - n1,
            one,
            &am,
            &bm,
            t,
            it(1, j1),
            ldt,
        );
    }
    trmm_buf(
        Side::Left,
        Uplo::Upper,
        ct,
        Diag::NonUnit,
        n1,
        n2,
        one,
        t,
        it(1, 1),
        ldt,
        it(1, j1),
        ldt,
    );
    {
        let am = block(a, ia(j1, 1), lda, m - n1, n1);
        let bm = block(t, it(1, j1), ldt, n1, n2);
        gemm_into(
            Trans::NoTranspose,
            Trans::NoTranspose,
            m - n1,
            n2,
            n1,
            mone,
            &am,
            &bm,
            a,
            ia(j1, j1),
            lda,
        );
    }
    trmm_ab(
        Side::Left,
        Uplo::Lower,
        Trans::NoTranspose,
        Diag::Unit,
        n1,
        n2,
        one,
        a,
        ia(1, 1),
        lda,
        t,
        it(1, j1),
        ldt,
    );
    for j in 1..=n2 {
        for i in 1..=n1 {
            a[ia(i, j + n1)] = a[ia(i, j + n1)] - t[it(i, j + n1)];
        }
    }
    geqrt3(
        m - n1,
        n2,
        &mut a[ia(j1, j1)..],
        lda,
        &mut t[it(j1, j1)..],
        ldt,
        larfg,
    );
    for i in 1..=n1 {
        for j in 1..=n2 {
            t[it(i, j + n1)] = a[ia(j + n1, i)].conjugate();
        }
    }
    // T(1:n1, j1:n) := T(1:n1, j1:n) * A(j1:n, j1:n)  (lower unit)
    trmm_ab(
        Side::Right,
        Uplo::Lower,
        Trans::NoTranspose,
        Diag::Unit,
        n1,
        n2,
        one,
        &a[ia(j1, j1)..],
        0,
        lda,
        t,
        it(1, j1),
        ldt,
    );
    {
        let am = block(a, ia(i1, 1), lda, m - n, n1);
        let bm = block(a, ia(i1, j1), lda, m - n, n2);
        gemm_into(
            ct,
            Trans::NoTranspose,
            n1,
            n2,
            m - n,
            one,
            &am,
            &bm,
            t,
            it(1, j1),
            ldt,
        );
    }
    trmm_buf(
        Side::Left,
        Uplo::Upper,
        Trans::NoTranspose,
        Diag::NonUnit,
        n1,
        n2,
        mone,
        t,
        it(1, 1),
        ldt,
        it(1, j1),
        ldt,
    );
    trmm_buf(
        Side::Right,
        Uplo::Upper,
        Trans::NoTranspose,
        Diag::NonUnit,
        n1,
        n2,
        one,
        t,
        it(j1, j1),
        ldt,
        it(1, j1),
        ldt,
    );
    let _ = gemm_buf::<T>;
}

/// Non-recursive panel factorization (`geqrt2`).
pub(crate) fn geqrt2<T: Scalar + Number>(
    m: usize,
    n: usize,
    a: &mut [T],
    lda: usize,
    t: &mut [T],
    ldt: usize,
    larfg: Larfg<T>,
) {
    let (zero, one) = (T::zero(), T::one());
    let ia = |i: usize, j: usize| (i - 1) + (j - 1) * lda;
    let it = |i: usize, j: usize| (i - 1) + (j - 1) * ldt;
    let ct = conj_trans::<T>();
    let neg = |z: T| z.scale_real(-<T::Real as num_core::One>::one());
    let k = m.min(n);
    for i in 1..=k {
        let mut alpha = a[ia(i, i)];
        let xo = ia((i + 1).min(m), i);
        let mut x = vget(a, xo, 1, m - i);
        let mut tau = T::zero();
        larfg((m - i + 1) as i32, &mut alpha, &mut x, 1, &mut tau);
        vput(a, xo, 1, m - i, &x);
        a[ia(i, i)] = alpha;
        t[it(i, 1)] = tau;
        if i < n {
            let aii = a[ia(i, i)];
            a[ia(i, i)] = one;
            // `x` is column `i`, the block it works on the columns after: two disjoint halves.
            let mm = m - i + 1;
            let (left, right) = a.split_at_mut(ia(1, i + 1));
            let off = ia(i, i + 1) - ia(1, i + 1);
            let mut y = vec![zero; n - i];
            let _ = crate::blas::gemv::gemv_s(
                ct,
                mm as i32,
                (n - i) as i32,
                one,
                right,
                off,
                lda as i32,
                left,
                ia(i, i),
                1,
                zero,
                &mut y,
                0,
                1,
            );
            for (r, v) in y.iter().enumerate() {
                t[it(1 + r, n)] = *v;
            }
            let alpha = neg(t[it(i, 1)].conjugate());
            let _ = crate::blas::ger::ger_s(
                true,
                mm as i32,
                (n - i) as i32,
                alpha,
                left,
                ia(i, i),
                1,
                &y,
                0,
                1,
                right,
                off,
                lda as i32,
            );
            a[ia(i, i)] = aii;
        }
    }
    for i in 2..=n {
        let aii = a[ia(i, i)];
        a[ia(i, i)] = one;
        let alpha = neg(t[it(i, 1)]);
        let mut y = vec![zero; i - 1];
        {
            // columns `1..i` hold the block, column `i` the vector
            let (left, right) = a.split_at(ia(1, i));
            let _ = crate::blas::gemv::gemv_s(
                ct,
                (m - i + 1) as i32,
                (i - 1) as i32,
                alpha,
                left,
                ia(i, 1),
                lda as i32,
                right,
                ia(i, i) - ia(1, i),
                1,
                zero,
                &mut y,
                0,
                1,
            );
        }
        a[ia(i, i)] = aii;
        let tm = MatRef::new(&t[..], ldt, i - 1, i - 1);
        let mut yv = vector(&y);
        let _ = trmv(
            Uplo::Upper,
            Trans::NoTranspose,
            Diag::NonUnit,
            (i - 1) as i32,
            &tm,
            ldt as i32,
            &mut yv,
            1,
        );
        for (r, v) in yv.get_data().iter().take(i - 1).enumerate() {
            t[it(1 + r, i)] = *v;
        }
        t[it(i, i)] = t[it(i, 1)];
        t[it(i, 1)] = zero;
    }
}

macro_rules! geqrt_wrapper {
    ($(#[$doc:meta])* $name:ident, $name2:ident, $name3:ident, $t:ty, $larfg:ident, $larfb:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(m: i32,
    n: i32,
    nb: i32,
    a: &mut impl AsMatMut<$t>,
    lda: i32,
    t: &mut impl AsMatMut<$t>,
    ldt: i32,
    work: &mut impl AsMatMut<$t>,
) -> Result<()> {
            geqrt(m, n, nb, a, lda, t, ldt, work, $larfg, $larfb)
        }

        /// Non-recursive panel kernel (`geqrt2`).
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name2(m: i32,
    n: i32,
    a: &mut impl AsMatMut<$t>,
    lda: i32,
    t: &mut impl AsMatMut<$t>,
    ldt: i32,
) -> Result<()> {
            check_panel(m, n, lda, ldt)?;
            let (a, t) = (&mut a.as_mat_mut(), &mut t.as_mat_mut());
            geqrt2::<$t>(m as usize, n as usize, a.get_data_mut(), lda as usize, t.get_data_mut(), ldt as usize, $larfg);
            Ok(())
        }

        /// Recursive panel kernel (`geqrt3`).
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name3(m: i32,
    n: i32,
    a: &mut impl AsMatMut<$t>,
    lda: i32,
    t: &mut impl AsMatMut<$t>,
    ldt: i32,
) -> Result<()> {
    let a = &mut a.as_mat_mut();
    let t = &mut t.as_mat_mut();
            check_panel(m, n, lda, ldt)?;
            if n > 0 {
                geqrt3::<$t>(m as usize, n as usize, a.get_data_mut(), lda as usize, t.get_data_mut(), ldt as usize, $larfg);
            }
            Ok(())
        }
    };
}

geqrt_wrapper!(
    /// Real Single Precision implementation of geqrt
    sgeqrt,
    sgeqrt2,
    sgeqrt3,
    f32,
    slarfg,
    slarfb
);
geqrt_wrapper!(
    /// Real Double Precision implementation of geqrt
    dgeqrt,
    dgeqrt2,
    dgeqrt3,
    f64,
    dlarfg,
    dlarfb
);
geqrt_wrapper!(
    /// Complex Single Precision implementation of geqrt
    cgeqrt,
    cgeqrt2,
    cgeqrt3,
    Complex<f32>,
    clarfg,
    clarfb
);
geqrt_wrapper!(
    /// Complex Double Precision implementation of geqrt
    zgeqrt,
    zgeqrt2,
    zgeqrt3,
    Complex<f64>,
    zlarfg,
    zlarfb
);

fn check_panel(m: i32, n: i32, lda: i32, ldt: i32) -> Result<()> {
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    } else if m < n {
        return Err(LapackError::invalid_argument(1, "M must be at least N"));
    } else if lda < 1.max(m) {
        return Err(LapackError::invalid_argument(
            4,
            "LDA must be at least max(1, M)",
        ));
    } else if ldt < 1.max(n) {
        return Err(LapackError::invalid_argument(
            6,
            "LDT must be at least max(1, N)",
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn geqrt<T: Scalar + Number>(
    m: i32,
    n: i32,
    nb: i32,
    a: &mut impl AsMatMut<T>,
    lda: i32,
    t: &mut impl AsMatMut<T>,
    ldt: i32,
    work: &mut impl AsMatMut<T>,
    larfg: Larfg<T>,
    larfb: Larfb<T>,
) -> Result<()> {
    let a = &mut a.as_mat_mut();
    let t = &mut t.as_mat_mut();
    let work = &mut work.as_mat_mut();
    if m < 0 {
        return Err(LapackError::invalid_argument(1, "M must be non-negative"));
    } else if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    } else if nb < 1 || (nb > m.min(n) && m.min(n) > 0) {
        return Err(LapackError::invalid_argument(
            3,
            "NB must be in 1..=min(M, N)",
        ));
    } else if lda < 1.max(m) {
        return Err(LapackError::invalid_argument(
            5,
            "LDA must be at least max(1, M)",
        ));
    } else if ldt < nb {
        return Err(LapackError::invalid_argument(7, "LDT must be at least NB"));
    }
    let k = m.min(n);
    if k == 0 {
        return Ok(());
    }
    let ct = conj_trans::<T>();
    let (ld, ldtu) = (lda as usize, ldt as usize);
    let mut i = 1;
    while i <= k {
        let ib = (k - i + 1).min(nb);
        let ibu = ib as usize;
        let ao = (i - 1) as usize + (i - 1) as usize * ld;
        let to = (i - 1) as usize * ldtu;
        geqrt3::<T>(
            (m - i + 1) as usize,
            ibu,
            &mut a.get_data_mut()[ao..],
            ld,
            &mut t.get_data_mut()[to..],
            ldtu,
            larfg,
        );
        if i + ib <= n {
            let rows = (m - i + 1) as usize;
            let cc = (n - i - ib + 1) as usize;
            let ad = a.get_data_mut();
            let v = block(ad, ao, ld, rows, ibu);
            let tm = block(t.get_data(), to, ldtu, ibu, ibu);
            let coff = (i - 1) as usize + (i + ib - 1) as usize * ld;
            let mut c = block(ad, coff, ld, rows, cc);
            let mut w = FortranArray::new(&vec![T::zero(); cc * ibu], &[cc, ibu]);
            larfb(
                Side::Left,
                ct,
                Direct::Forward,
                Storev::Columnwise,
                rows as i32,
                cc as i32,
                ib,
                &v,
                rows as i32,
                &tm,
                ib,
                &mut c,
                rows as i32,
                &mut w,
                cc as i32,
            )?;
            put_block(ad, coff, ld, rows, cc, &c);
        }
        i += nb;
    }
    let _ = work;
    Ok(())
}
