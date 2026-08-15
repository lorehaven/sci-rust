//! Chooses problem- and machine-dependent tuning parameters for the
//! two-stage reduction family, on behalf of the calling `*_2STAGE` routine.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `ilaenv2stage` is the `*_2STAGE` routines' own entry point into
//! [`crate::iparam2stage::iparam2stage`], the same way [`crate::ilaenv`] is
//! the entry point every other routine uses. It re-numbers its own
//! `1..=5` `ispec` space onto `iparam2stage`'s `17..=21` by adding `16`, then
//! delegates outright - there is no tuning logic here of its own.
//!
//! # Arguments
//! - `ispec`: which parameter to return; `1` = the block size `nb` for the
//!   reduction to band form, `2` = the block size `ib` for the
//!   eigenvector/singular-vector update routine, `3` = the length of the
//!   Householder representation array, `4` = the workspace needed, `5` =
//!   reserved for future use. Anything else: `-1`.
//! - `name`: the name of the calling subroutine.
//! - `opts`: the calling subroutine's concatenated `CHARACTER` options.
//! - `n1`, `n2`, `n3`, `n4`: the calling routine's problem dimensions, in
//!   the order they appear in its own argument list; unused ones are `-1`.
//!
//! # Note
//! The reference dispatches via a `GO TO` computed jump over `ispec`
//! `1..=5`, all five of which land on the same `IISPEC = 16 + ISPEC`
//! delegation - reproduced here as the equivalent range match, since there
//! is nothing behaviourally distinct about the five arms to preserve. This
//! function is part of the LAPACK library.

use crate::iparam2stage::iparam2stage;

/// Implementation of `ilaenv2stage`.
#[must_use]
pub fn ilaenv2stage(ispec: i32, name: &str, opts: &str, n1: i32, n2: i32, n3: i32, n4: i32) -> i32 {
    if !(1..=5).contains(&ispec) {
        return -1;
    }
    iparam2stage(16 + ispec, name, opts, n1, n2, n3, n4)
}
