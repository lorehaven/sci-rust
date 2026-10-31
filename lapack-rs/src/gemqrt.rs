//! Multiplies a matrix by the `Q` of a compact-WY QR factorization
//! (`sgemqrt`, `dgemqrt`, `cgemqrt`, `zgemqrt`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Overwrites `C` with `Q·C`, `Qᴴ·C`, `C·Q` or `C·Qᴴ` where `Q` is from
//! [`crate::geqrt`] (`v` holds the reflectors, `t` the block factors).
//!
//! # Arguments
//! - `side`, `trans`, `m`, `n`, `k`, `nb`: Which product, the shapes and the
//!   block size used by `geqrt`.
//! - `v`, `ldv`, `t`, `ldt`: The reflectors and block factors.
//! - `c`, `ldc`: `[in,out]` the matrix.
//! - `work`: Scratch (`n * nb` for `Left`, `m * nb` for `Right`).
//!
//! # Errors
//! Validates `m` (3), `n` (4), `k` (5), `nb` (6), `ldv` (8), `ldt` (10), `ldc`
//! (12).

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

use crate::error::{LapackError, Result};
use crate::helpers::blocks::{block, put_block};
use crate::larfb::{clarfb, dlarfb, slarfb, zlarfb};
use crate::options::{Direct, Side, Storev, Trans};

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

macro_rules! gemqrt_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $bad:expr, $larfb:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            side: Side, trans: Trans, m: i32, n: i32, k: i32, nb: i32, v: &FortranArray<$t>, ldv: i32,
            t: &FortranArray<$t>, ldt: i32, c: &mut FortranArray<$t>, ldc: i32, work: &mut FortranArray<$t>,
        ) -> Result<()> {
            if trans == $bad {
                return Err(LapackError::invalid_argument(2, "wrong TRANS for this precision"));
            }
            gemqrt(side, trans, m, n, k, nb, v, ldv, t, ldt, c, ldc, work, $larfb)
        }
    };
}

gemqrt_wrapper!(
    /// Real Single Precision implementation of gemqrt
    sgemqrt,
    f32,
    Trans::ConjugateTranspose,
    slarfb
);
gemqrt_wrapper!(
    /// Real Double Precision implementation of gemqrt
    dgemqrt,
    f64,
    Trans::ConjugateTranspose,
    dlarfb
);
gemqrt_wrapper!(
    /// Complex Single Precision implementation of gemqrt
    cgemqrt,
    Complex<f32>,
    Trans::Transpose,
    clarfb
);
gemqrt_wrapper!(
    /// Complex Double Precision implementation of gemqrt
    zgemqrt,
    Complex<f64>,
    Trans::Transpose,
    zlarfb
);

#[allow(clippy::too_many_arguments)]
fn gemqrt<T: Scalar + Number>(
    side: Side,
    trans: Trans,
    m: i32,
    n: i32,
    k: i32,
    nb: i32,
    v: &FortranArray<T>,
    ldv: i32,
    t: &FortranArray<T>,
    ldt: i32,
    c: &mut FortranArray<T>,
    ldc: i32,
    _work: &mut FortranArray<T>,
    larfb: Larfb<T>,
) -> Result<()> {
    let left = side == Side::Left;
    let tran = trans != Trans::NoTranspose;
    let q = if left { m } else { n };
    if m < 0 {
        return Err(LapackError::invalid_argument(3, "M must be non-negative"));
    } else if n < 0 {
        return Err(LapackError::invalid_argument(4, "N must be non-negative"));
    } else if k < 0 || k > q {
        return Err(LapackError::invalid_argument(5, "K must be in 0..=Q"));
    } else if nb < 1 || (nb > k && k > 0) {
        return Err(LapackError::invalid_argument(6, "NB must be in 1..=K"));
    } else if ldv < 1.max(q) {
        return Err(LapackError::invalid_argument(
            8,
            "LDV must be at least max(1, Q)",
        ));
    } else if ldt < nb {
        return Err(LapackError::invalid_argument(10, "LDT must be at least NB"));
    } else if ldc < 1.max(m) {
        return Err(LapackError::invalid_argument(
            12,
            "LDC must be at least max(1, M)",
        ));
    }
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let (ldvu, ldtu, ldcu) = (ldv as usize, ldt as usize, ldc as usize);
    let forward = (left && tran) || (!left && !tran);
    let order: Vec<i32> = if forward {
        (1..=k).step_by(nb as usize).collect()
    } else {
        let kf = ((k - 1) / nb) * nb + 1;
        let mut v = Vec::new();
        let mut i = kf;
        while i >= 1 {
            v.push(i);
            i -= nb;
        }
        v
    };
    for i in order {
        let ib = nb.min(k - i + 1);
        let ibu = ib as usize;
        let (rows_v, mi, ni, coff) = if left {
            ((m - i + 1) as usize, m - i + 1, n, (i - 1) as usize)
        } else {
            ((n - i + 1) as usize, m, n - i + 1, (i - 1) as usize * ldcu)
        };
        let vb = block(
            v.get_data(),
            (i - 1) as usize + (i - 1) as usize * ldvu,
            ldvu,
            rows_v,
            ibu,
        );
        let tb = block(t.get_data(), (i - 1) as usize * ldtu, ldtu, ibu, ibu);
        let mut cb = block(c.get_data(), coff, ldcu, mi as usize, ni as usize);
        let ldw = if left { n.max(1) } else { m.max(1) } as usize;
        let mut w = FortranArray::new(&vec![T::zero(); ldw * ibu], &[ldw, ibu]);
        larfb(
            side,
            trans,
            Direct::Forward,
            Storev::Columnwise,
            mi,
            ni,
            ib,
            &vb,
            rows_v as i32,
            &tb,
            ib,
            &mut cb,
            mi.max(1),
            &mut w,
            ldw as i32,
        )?;
        put_block(c.get_data_mut(), coff, ldcu, mi as usize, ni as usize, &cb);
    }
    Ok(())
}
