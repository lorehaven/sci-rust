//! Scale factor that avoids overflow in a scaled update: `larmm`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Returns a factor `s` in `(0, 1]` such that `s·(anorm·bnorm + cnorm)` does
//! not overflow: `1` if the update is safe, otherwise `1/2` (for
//! `bnorm <= 1`) or `1/(2·bnorm)`.

use crate::lamch::{MachineParam, dlamch, slamch};

macro_rules! larmm_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $lamch:ident) => {
        $(#[$doc])*
        #[must_use]
        pub fn $name(anorm: $t, bnorm: $t, cnorm: $t) -> $t {
            let smlnum = $lamch(MachineParam::SafeMin) / $lamch(MachineParam::Precision);
            let bignum = (1.0 / smlnum) / 4.0;
            let mut r = 1.0;
            if bnorm <= 1.0 {
                if anorm * bnorm > bignum - cnorm {
                    r = 0.5;
                }
            } else if anorm > (bignum - cnorm) / bnorm {
                r = 0.5 / bnorm;
            }
            r
        }
    };
}

larmm_wrapper!(
    /// Real Single Precision implementation of `larmm`
    slarmm,
    f32,
    slamch
);
larmm_wrapper!(
    /// Real Double Precision implementation of `larmm`
    dlarmm,
    f64,
    dlamch
);
