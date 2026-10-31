//! Reorders the generalized Schur decomposition of a matrix pair
//! (`tgexc`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `tgexc` reorders the generalized (real / complex) Schur decomposition of
//! `(A, B)` so that the diagonal block (or eigenvalue) at `ifst` moves to
//! `ilst`, by a sequence of adjacent swaps ([`crate::tgex2`]); `Q` and `Z`
//! are updated if requested.
//!
//! # Arguments
//! - `wantq`, `wantz`: Whether to update `Q` / `Z`.
//! - `n`, `a`, `lda`, `b`, `ldb`, `q`, `ldq`, `z`, `ldz`: The pair.
//! - `ifst`, `ilst`: Source and target positions; in the real routine both
//!   are in/out (adjusted to the first row of a 2-by-2 block), in the complex
//!   routine only `ilst` is.
//! - `work` (real only): At least `4 * n + 16` entries.
//!
//! # Errors
//! Validates `n` (3), `lda` (5), `ldb` (7), `ldq` (9), `ldz` (11), `ifst`
//! (12), `ilst` (13) and (real) `work` (15).
//!
//! # Returns
//! `Ok(0)`, or `Ok(1)` if a swap was rejected (`ilst` then holds the position
//! reached).

#![allow(
    clippy::int_plus_one,
    clippy::useless_let_if_seq,
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::items_after_statements,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cognitive_complexity,
    clippy::float_cmp,
    clippy::needless_pass_by_value,
    clippy::cast_possible_truncation,
    clippy::type_complexity,
    clippy::while_let_loop,
    clippy::nonminimal_bool,
    unused_variables,
    clippy::assign_op_pattern,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::if_not_else,
    clippy::manual_memcpy,
    clippy::needless_range_loop,
    clippy::ptr_arg,
    clippy::suboptimal_flops,
    clippy::unnecessary_cast,
    clippy::similar_names,
    clippy::many_single_char_names
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::tgex2::{ctgex2, dtgex2, stgex2, ztgex2};

macro_rules! tgexc_real {
    ($(#[$doc:meta])* $name:ident, $t:ty, $tgex2:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            wantq: bool, wantz: bool, n: i32, a: &mut FortranArray<$t>, lda: i32, b: &mut FortranArray<$t>,
            ldb: i32, q: &mut FortranArray<$t>, ldq: i32, z: &mut FortranArray<$t>, ldz: i32, ifst: &mut i32,
            ilst: &mut i32, work: &mut FortranArray<$t>,
        ) -> Result<i32> {
            let bad = |p, r| Err(LapackError::invalid_argument(p, r));
            if n < 0 {
                return bad(3, "N must be non-negative");
            } else if lda < 1.max(n) {
                return bad(5, "LDA must be at least max(1, N)");
            } else if ldb < 1.max(n) {
                return bad(7, "LDB must be at least max(1, N)");
            } else if ldq < 1 || (wantq && ldq < 1.max(n)) {
                return bad(9, "LDQ is too small");
            } else if ldz < 1 || (wantz && ldz < 1.max(n)) {
                return bad(11, "LDZ is too small");
            } else if *ifst < 1 || *ifst > n {
                return bad(12, "IFST must be in 1..=N");
            } else if *ilst < 1 || *ilst > n {
                return bad(13, "ILST must be in 1..=N");
            }
            let lwmin = if n <= 1 { 1 } else { 4 * n + 16 };
            work.get_data_mut()[0] = lwmin as $t;
            if (work.get_data().len() as i32) < lwmin {
                return bad(15, "WORK is too short");
            }
            if n <= 1 {
                return Ok(0);
            }
            let (nu, ldau) = (n as usize, lda as usize);
            let at = |a: &FortranArray<$t>, i: i32, j: i32| a.get_data()[(i - 1) as usize + (j - 1) as usize * ldau] != 0.0;
            let _ = nu;
            if *ifst > 1 && at(a, *ifst, *ifst - 1) {
                *ifst -= 1;
            }
            let mut nbf = 1;
            if *ifst < n && at(a, *ifst + 1, *ifst) {
                nbf = 2;
            }
            if *ilst > 1 && at(a, *ilst, *ilst - 1) {
                *ilst -= 1;
            }
            let mut nbl = 1;
            if *ilst < n && at(a, *ilst + 1, *ilst) {
                nbl = 2;
            }
            if *ifst == *ilst {
                return Ok(0);
            }
            macro_rules! swap {
                ($j1:expr, $n1:expr, $n2:expr) => {
                    $tgex2(wantq, wantz, n, a, lda, b, ldb, q, ldq, z, ldz, $j1, $n1, $n2, work)?
                };
            }
            let mut here;
            if *ifst < *ilst {
                if nbf == 2 && nbl == 1 {
                    *ilst -= 1;
                }
                if nbf == 1 && nbl == 2 {
                    *ilst += 1;
                }
                here = *ifst;
                loop {
                    if nbf == 1 || nbf == 2 {
                        let mut nbnext = 1;
                        if here + nbf + 1 <= n && at(a, here + nbf + 1, here + nbf) {
                            nbnext = 2;
                        }
                        if swap!(here, nbf, nbnext) != 0 {
                            *ilst = here;
                            return Ok(1);
                        }
                        here += nbnext;
                        if nbf == 2 && !at(a, here + 1, here) {
                            nbf = 3;
                        }
                    } else {
                        let mut nbnext = 1;
                        if here + 3 <= n && at(a, here + 3, here + 2) {
                            nbnext = 2;
                        }
                        if swap!(here + 1, 1, nbnext) != 0 {
                            *ilst = here;
                            return Ok(1);
                        }
                        if nbnext == 1 {
                            if swap!(here, 1, 1) != 0 {
                                *ilst = here;
                                return Ok(1);
                            }
                            here += 1;
                        } else {
                            if !at(a, here + 2, here + 1) {
                                nbnext = 1;
                            }
                            if nbnext == 2 {
                                if swap!(here, 1, nbnext) != 0 {
                                    *ilst = here;
                                    return Ok(1);
                                }
                                here += 2;
                            } else {
                                if swap!(here, 1, 1) != 0 {
                                    *ilst = here;
                                    return Ok(1);
                                }
                                here += 1;
                                if swap!(here, 1, 1) != 0 {
                                    *ilst = here;
                                    return Ok(1);
                                }
                                here += 1;
                            }
                        }
                    }
                    if here >= *ilst {
                        break;
                    }
                }
            } else {
                here = *ifst;
                loop {
                    if nbf == 1 || nbf == 2 {
                        let mut nbnext = 1;
                        if here >= 3 && at(a, here - 1, here - 2) {
                            nbnext = 2;
                        }
                        if swap!(here - nbnext, nbnext, nbf) != 0 {
                            *ilst = here;
                            return Ok(1);
                        }
                        here -= nbnext;
                        if nbf == 2 && !at(a, here + 1, here) {
                            nbf = 3;
                        }
                    } else {
                        let mut nbnext = 1;
                        if here >= 3 && at(a, here - 1, here - 2) {
                            nbnext = 2;
                        }
                        if swap!(here - nbnext, nbnext, 1) != 0 {
                            *ilst = here;
                            return Ok(1);
                        }
                        if nbnext == 1 {
                            if swap!(here, nbnext, 1) != 0 {
                                *ilst = here;
                                return Ok(1);
                            }
                            here -= 1;
                        } else {
                            if !at(a, here, here - 1) {
                                nbnext = 1;
                            }
                            if nbnext == 2 {
                                if swap!(here - 1, 2, 1) != 0 {
                                    *ilst = here;
                                    return Ok(1);
                                }
                                here -= 2;
                            } else {
                                if swap!(here, 1, 1) != 0 {
                                    *ilst = here;
                                    return Ok(1);
                                }
                                here -= 1;
                                if swap!(here, 1, 1) != 0 {
                                    *ilst = here;
                                    return Ok(1);
                                }
                                here -= 1;
                            }
                        }
                    }
                    if here <= *ilst {
                        break;
                    }
                }
            }
            *ilst = here;
            work.get_data_mut()[0] = lwmin as $t;
            Ok(0)
        }
    };
}

tgexc_real!(
    /// Real Single Precision implementation of tgexc
    stgexc,
    f32,
    stgex2
);
tgexc_real!(
    /// Real Double Precision implementation of tgexc
    dtgexc,
    f64,
    dtgex2
);

macro_rules! tgexc_cplx {
    ($(#[$doc:meta])* $name:ident, $r:ty, $tgex2:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            wantq: bool, wantz: bool, n: i32, a: &mut FortranArray<Complex<$r>>, lda: i32,
            b: &mut FortranArray<Complex<$r>>, ldb: i32, q: &mut FortranArray<Complex<$r>>, ldq: i32,
            z: &mut FortranArray<Complex<$r>>, ldz: i32, ifst: i32, ilst: &mut i32,
        ) -> Result<i32> {
            let bad = |p, r| Err(LapackError::invalid_argument(p, r));
            if n < 0 {
                return bad(3, "N must be non-negative");
            } else if lda < 1.max(n) {
                return bad(5, "LDA must be at least max(1, N)");
            } else if ldb < 1.max(n) {
                return bad(7, "LDB must be at least max(1, N)");
            } else if ldq < 1 || (wantq && ldq < 1.max(n)) {
                return bad(9, "LDQ is too small");
            } else if ldz < 1 || (wantz && ldz < 1.max(n)) {
                return bad(11, "LDZ is too small");
            } else if ifst < 1 || ifst > n {
                return bad(12, "IFST must be in 1..=N");
            } else if *ilst < 1 || *ilst > n {
                return bad(13, "ILST must be in 1..=N");
            }
            if n <= 1 || ifst == *ilst {
                return Ok(0);
            }
            let mut here;
            if ifst < *ilst {
                here = ifst;
                loop {
                    if $tgex2(wantq, wantz, n, a, lda, b, ldb, q, ldq, z, ldz, here)? != 0 {
                        *ilst = here;
                        return Ok(1);
                    }
                    here += 1;
                    if here >= *ilst {
                        break;
                    }
                }
                here -= 1;
            } else {
                here = ifst - 1;
                loop {
                    if $tgex2(wantq, wantz, n, a, lda, b, ldb, q, ldq, z, ldz, here)? != 0 {
                        *ilst = here;
                        return Ok(1);
                    }
                    here -= 1;
                    if here < *ilst {
                        break;
                    }
                }
                here += 1;
            }
            *ilst = here;
            Ok(0)
        }
    };
}

tgexc_cplx!(
    /// Complex Single Precision implementation of tgexc
    ctgexc,
    f32,
    ctgex2
);
tgexc_cplx!(
    /// Complex Double Precision implementation of tgexc
    ztgexc,
    f64,
    ztgex2
);
