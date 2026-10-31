//! Computes the `Z` vector determining the rank-one modification of the
//! diagonal matrix (used by [`crate::laed7`]).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `laeda` computes the `Z` vector corresponding to the merge step in the
//! `curlvl`-th step of the merge process with `tlvls` levels, by applying the
//! stored Givens rotations and permutations and the stored eigenvector
//! blocks. The forms are `slaeda` and `dlaeda`.
//!
//! # Arguments
//! See the reference documentation (`prmptr`, `perm`, `givptr`, `givcol`,
//! `givnum`, `q`, `qptr` describe the stored history of the merges; `z` is
//! the output vector of length `n` and `ztemp` workspace of length `n`).
//!
//! # Errors
//! Validates `n` (1).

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
    clippy::if_same_then_else,
    clippy::items_after_statements,
    clippy::manual_memcpy,
    clippy::many_single_char_names,
    clippy::missing_const_for_fn,
    clippy::mut_range_bound,
    clippy::needless_late_init,
    clippy::needless_pass_by_ref_mut,
    clippy::needless_range_loop,
    clippy::suboptimal_flops,
    clippy::suspicious_operation_groupings,
    clippy::too_long_first_doc_paragraph,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_wraps,
    clippy::useless_let_if_seq
)]

use fortran_array::prelude::*;

use crate::blas::gemv::gemv;
use crate::error::{LapackError, Result};
use crate::options::Trans;

macro_rules! laeda_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            n: i32,
            tlvls: i32,
            curlvl: i32,
            curpbm: i32,
            prmptr: &FortranArray<i32>,
            perm: &FortranArray<i32>,
            givptr: &FortranArray<i32>,
            givcol: &FortranArray<i32>,
            givnum: &FortranArray<$t>,
            q: &FortranArray<$t>,
            qptr: &FortranArray<i32>,
            z: &mut FortranArray<$t>,
            ztemp: &mut FortranArray<$t>,
        ) -> Result<()> {
            laeda(
                n, tlvls, curlvl, curpbm, prmptr.get_data(), perm.get_data(), givptr.get_data(),
                givcol.get_data(), givnum.get_data(), q.get_data(), qptr.get_data(),
                z.get_data_mut(), ztemp.get_data_mut(),
            )
        }
    };
}

laeda_wrapper!(
    /// Real Single Precision implementation of laeda
    slaeda,
    f32
);
laeda_wrapper!(
    /// Real Double Precision implementation of laeda
    dlaeda,
    f64
);

/// The kernel on flat slices (`givcol`/`givnum` are `2 x *`, column-major).
pub(crate) fn laeda<R: RealScalar + Number>(
    n: i32,
    tlvls: i32,
    curlvl: i32,
    curpbm: i32,
    prmptr: &[i32],
    perm: &[i32],
    givptr: &[i32],
    givcol: &[i32],
    givnum: &[R],
    q: &[R],
    qptr: &[i32],
    z: &mut [R],
    ztemp: &mut [R],
) -> Result<()> {
    if n < 0 {
        return Err(LapackError::invalid_argument(1, "N must be non-negative"));
    }
    if n == 0 {
        return Ok(());
    }
    let (zero, half, one) = (R::zero(), R::one() / (R::one() + R::one()), R::one());
    let nu = n as usize;
    let pw = |e: i32| 1i32 << e;
    let mid = nu / 2 + 1;
    // Determine location of first number in second half.
    let mut ptr = 1i32;
    // Gather last/first rows of appropriate eigenblocks into center of Z.
    let mut curr = ptr + curpbm * pw(curlvl) + pw(curlvl - 1) - 1;
    let qp = |i: i32| qptr[(i - 1) as usize];
    let bsiz = |a: i32, b: i32| {
        (half + R::from(b - a).expect("fits").sqrt())
            .to_i32()
            .unwrap_or(0)
    };
    let mut bsiz1 = bsiz(qp(curr), qp(curr + 1));
    let mut bsiz2 = bsiz(qp(curr + 1), qp(curr + 2));
    // Zero out the leading and trailing parts of Z.
    for k in 1..(mid as i32 - bsiz1) {
        z[(k - 1) as usize] = zero;
    }
    // DCOPY(BSIZ1, Q(QPTR(CURR)+BSIZ1-1), BSIZ1, Z(MID-BSIZ1), 1)
    for i in 0..bsiz1 {
        z[(mid as i32 - bsiz1 - 1 + i) as usize] =
            q[(qp(curr) + bsiz1 - 1 - 1 + i * bsiz1) as usize];
    }
    // DCOPY(BSIZ2, Q(QPTR(CURR+1)), BSIZ2, Z(MID), 1)
    for i in 0..bsiz2 {
        z[(mid as i32 - 1 + i) as usize] = q[(qp(curr + 1) - 1 + i * bsiz2) as usize];
    }
    for k in (mid as i32 + bsiz2)..=n {
        z[(k - 1) as usize] = zero;
    }
    // Loop through remaining levels 1 -> CURLVL applying the Givens
    // rotations and permutation and then multiplying the center matrices
    // against the current Z.
    ptr = pw(tlvls) + 1;
    for k in 1..curlvl {
        curr = ptr + curpbm * pw(curlvl - k) + pw(curlvl - k - 1) - 1;
        let prm = |i: i32| prmptr[(i - 1) as usize];
        let gp = |i: i32| givptr[(i - 1) as usize];
        let psiz1 = prm(curr + 1) - prm(curr);
        let zptr1 = mid as i32 - psiz1;
        // Apply Givens at CURR and CURR+1
        for i in gp(curr)..gp(curr + 1) {
            let c1 = givcol[(2 * (i - 1)) as usize];
            let c2 = givcol[(2 * (i - 1) + 1) as usize];
            let (c, s) = (
                givnum[(2 * (i - 1)) as usize],
                givnum[(2 * (i - 1) + 1) as usize],
            );
            let (ix, iy) = ((zptr1 + c1 - 2) as usize, (zptr1 + c2 - 2) as usize);
            let temp = c * z[ix] + s * z[iy];
            z[iy] = c * z[iy] - s * z[ix];
            z[ix] = temp;
        }
        for i in gp(curr + 1)..gp(curr + 2) {
            let c1 = givcol[(2 * (i - 1)) as usize];
            let c2 = givcol[(2 * (i - 1) + 1) as usize];
            let (c, s) = (
                givnum[(2 * (i - 1)) as usize],
                givnum[(2 * (i - 1) + 1) as usize],
            );
            let (ix, iy) = (
                (mid as i32 - 1 + c1 - 1) as usize,
                (mid as i32 - 1 + c2 - 1) as usize,
            );
            let temp = c * z[ix] + s * z[iy];
            z[iy] = c * z[iy] - s * z[ix];
            z[ix] = temp;
        }
        let psiz2 = prm(curr + 2) - prm(curr + 1);
        for i in 0..psiz1 {
            ztemp[i as usize] = z[(zptr1 + perm[(prm(curr) + i - 1) as usize] - 2) as usize];
        }
        for i in 0..psiz2 {
            ztemp[(psiz1 + i) as usize] =
                z[(mid as i32 + perm[(prm(curr + 1) + i - 1) as usize] - 2) as usize];
        }
        // Multiply Blocks at CURR and CURR+1
        bsiz1 = bsiz(qp(curr), qp(curr + 1));
        bsiz2 = bsiz(qp(curr + 1), qp(curr + 2));
        if bsiz1 > 0 {
            let a = FortranArray::new(
                &q[(qp(curr) - 1) as usize..(qp(curr) - 1 + bsiz1 * bsiz1) as usize],
                &[bsiz1 as usize, bsiz1 as usize],
            );
            let x = FortranArray::new(&ztemp[..bsiz1 as usize], &[bsiz1 as usize]);
            let mut y = FortranArray::new(&vec![zero; bsiz1 as usize], &[bsiz1 as usize]);
            gemv(
                Trans::Transpose,
                bsiz1,
                bsiz1,
                one,
                &a,
                bsiz1,
                &x,
                1,
                zero,
                &mut y,
                1,
            )?;
            z[(zptr1 - 1) as usize..(zptr1 - 1 + bsiz1) as usize].copy_from_slice(y.get_data());
        }
        for i in 0..(psiz1 - bsiz1) {
            z[(zptr1 + bsiz1 - 1 + i) as usize] = ztemp[(bsiz1 + i) as usize];
        }
        if bsiz2 > 0 {
            let a = FortranArray::new(
                &q[(qp(curr + 1) - 1) as usize..(qp(curr + 1) - 1 + bsiz2 * bsiz2) as usize],
                &[bsiz2 as usize, bsiz2 as usize],
            );
            let x = FortranArray::new(
                &ztemp[psiz1 as usize..(psiz1 + bsiz2) as usize],
                &[bsiz2 as usize],
            );
            let mut y = FortranArray::new(&vec![zero; bsiz2 as usize], &[bsiz2 as usize]);
            gemv(
                Trans::Transpose,
                bsiz2,
                bsiz2,
                one,
                &a,
                bsiz2,
                &x,
                1,
                zero,
                &mut y,
                1,
            )?;
            z[(mid as i32 - 1) as usize..(mid as i32 - 1 + bsiz2) as usize]
                .copy_from_slice(y.get_data());
        }
        for i in 0..(psiz2 - bsiz2) {
            z[(mid as i32 - 1 + bsiz2 + i) as usize] = ztemp[(psiz1 + bsiz2 + i) as usize];
        }
        ptr += pw(tlvls - k);
    }
    Ok(())
}
