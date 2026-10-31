//! Merges two sets of eigenvalues, deflating, for the boundary-row method: `laed8_br`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! The boundary-row variant of [`crate::laed8`]: it carries only the `nbr`
//! boundary rows of the eigenvector matrix (two, in `stebr`) instead of `qsiz`
//! full rows, and `nbr = 0` plays the role of `icompq = 0` (eigenvalues
//! only). Everything else -- sorting, deflation with Givens rotations and the
//! permutations -- is the same computation, so it shares its kernel.
//!
//! # Arguments
//! - `nbr`: The number of rows of `q` carried along. `nbr >= 0`.
//! - `n`: The order of the two merged problems. `n >= 0`.
//! - `d`, `q`, `ldq`, `indxq`, `rho`, `cutpnt`, `z`, `dlambda`, `q2`, `ldq2`,
//!   `w`, `perm`, `givptr`, `givcol`, `givnum`, `indxp`, `indx`: As in
//!   [`crate::laed8`].
//!
//! # Errors
//! Validates `nbr` (1), `n` (3), `ldq` (6), `cutpnt` (9) and `ldq2` (13).
//!
//! # Returns
//! `Ok((k, info))`: the number of non-deflated eigenvalues, and `0`.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::laed8::laed8_core;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lapy2::{dlapy2, slapy2};

macro_rules! laed8_br_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $lamch:ident, $lapy2:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            nbr: i32,
            n: i32,
            d: &mut FortranArray<$t>,
            q: &mut FortranArray<$t>,
            ldq: i32,
            indxq: &mut FortranArray<i32>,
            rho: &mut $t,
            cutpnt: i32,
            z: &mut FortranArray<$t>,
            dlambda: &mut FortranArray<$t>,
            q2: &mut FortranArray<$t>,
            ldq2: i32,
            w: &mut FortranArray<$t>,
            perm: &mut FortranArray<i32>,
            givptr: &mut i32,
            givcol: &mut FortranArray<i32>,
            givnum: &mut FortranArray<$t>,
            indxp: &mut FortranArray<i32>,
            indx: &mut FortranArray<i32>,
        ) -> Result<(i32, i32)> {
            if nbr < 0 {
                return Err(LapackError::invalid_argument(1, "NBR must be non-negative"));
            } else if n < 0 {
                return Err(LapackError::invalid_argument(3, "N must be non-negative"));
            } else if ldq < 1.max(nbr) {
                return Err(LapackError::invalid_argument(6, "LDQ must be at least max(1, NBR)"));
            } else if cutpnt < 1.min(n) || cutpnt > n {
                return Err(LapackError::invalid_argument(9, "CUTPNT is out of range"));
            } else if ldq2 < 1.max(nbr) {
                return Err(LapackError::invalid_argument(13, "LDQ2 must be at least max(1, NBR)"));
            }
            let k = laed8_core(
                i32::from(nbr != 0), n, nbr, d.get_data_mut(), q.get_data_mut(), ldq,
                indxq.get_data_mut(), rho, cutpnt, z.get_data_mut(), dlambda.get_data_mut(),
                q2.get_data_mut(), ldq2, w.get_data_mut(), perm.get_data_mut(), givptr,
                givcol.get_data_mut(), givnum.get_data_mut(), indxp.get_data_mut(),
                indx.get_data_mut(), $lamch(MachineParam::Eps), $lapy2,
            )?;
            Ok((k, 0))
        }
    };
}

laed8_br_wrapper!(
    /// Real Single Precision implementation of `laed8_br`
    slaed8_br,
    f32,
    slamch,
    slapy2
);
laed8_br_wrapper!(
    /// Real Double Precision implementation of `laed8_br`
    dlaed8_br,
    f64,
    dlamch,
    dlapy2
);
