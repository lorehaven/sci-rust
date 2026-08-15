//! Problem- and machine-dependent tuning parameters for the two-stage
//! reduction family.
//!
//! Covers `xHETRD_2STAGE`/`xHETRD_HE2HB`/`xHETRD_HB2ST`,
//! `xGEBRD_2STAGE`/`xGEBRD_GE2GB`/`xGEBRD_GB2BD` and related subroutines,
//! used to solve eigenvalue and SVD problems.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `iparam2stage` returns one tuning parameter, selected by `ispec`, for the
//! two-stage reduction routine `name` is part of. The reference says it is
//! called for `ilaenv` `ispec` `17..=21` and by `ilaenv2stage` (`ispec + 16`
//! for `ilaenv2stage`'s own `1..=5`) - neither exists in this crate yet,
//! since none of the two-stage routines this tunes are implemented, but the
//! tuning function itself has no such dependency.
//!
//! - `ispec = 17`: the block size `NB` for the reduction to band form.
//! - `ispec = 18`: the block size `IB` for the eigenvector/singular-vector
//!   update routine.
//! - `ispec = 19`: the length of the array storing the second stage's
//!   Householder representation (band to tridiagonal/bidiagonal).
//! - `ispec = 20`: the workspace needed by the routine named in `name`.
//! - `ispec = 21`: reserved for future use - returns `nx` unchanged.
//! - anything else: `-1`.
//!
//! # Arguments
//! - `ispec`: which parameter to return (see above).
//! - `name`: the name of the calling subroutine. Unread for `ispec = 19`.
//! - `opts`: for `ispec = 19` only, its first character is `VECT`
//!   (`'N'` means no vectors are wanted).
//! - `n`: the order of the matrix.
//! - `nb`: the block size used in the reduction (e.g. the band width),
//!   needed to compute workspace and the Householder length.
//! - `ib`: the `IB` of the reduction, needed for the same.
//! - `nx`: unused except as `ispec = 21`'s passthrough return value.
//!
//! # Note
//! The reference reads the OpenMP thread count and branches on it for
//! `ispec` `17`/`18`; this crate has no threading, so - like [`crate::ilaenv`]'s
//! `ispec = 7` ("number of processors; fixed at 1") - only the single-thread
//! outcome is reproduced, directly, rather than as dead branches guarded by
//! a constant that can never be anything else. The same substitution applies
//! to `ispec = 20`'s `NBI*NTHREADS` terms. The reference's `NAME`-to-uppercase
//! step has the same EBCDIC/Prime dead branches [`crate::iparmq`]'s
//! equivalent helper does, for the same reason (`ICHAR('Z')` is `90` on
//! every platform this crate's parity harness runs on) - not reproduced
//! here either. This function is part of the LAPACK library.

use crate::blas::lsame::lsame;
use crate::ilaenv::ilaenv;

/// Folds `name`'s first 12 bytes to uppercase ASCII: the reference's
/// `SUBNAM = NAME` (truncate if longer than 12, blank-pad if shorter), then
/// fold-if-the-first-byte-is-lowercase - the same algorithm as
/// [`crate::iparmq`]'s equivalent helper, just a wider window (`CHARACTER*12`
/// here, not `*6`).
fn subnam(name: &str) -> [u8; 12] {
    let mut buf = [b' '; 12];
    for (dst, src) in buf.iter_mut().zip(name.bytes()) {
        *dst = src;
    }
    if buf[0].is_ascii_lowercase() {
        for b in &mut buf {
            if b.is_ascii_lowercase() {
                *b = b.to_ascii_uppercase();
            }
        }
    }
    buf
}

/// `ispec = 17`/`18`: the block sizes `KD`/`IB` - fixed by precision alone
/// once the reference's thread-count branches collapse to the single-thread
/// case (see the module note).
const fn kd_ib(cprec: bool) -> (i32, i32) {
    if cprec { (16, 16) } else { (32, 16) }
}

/// `ispec = 20`: the workspace `LWORK` for one of the six two-stage
/// reduction routines named by `algo`/`stag`, with `NBI*NTHREADS` already
/// folded to `NBI` (see the module note).
fn workspace(algo: [u8; 3], stag: [u8; 5], n: i32, nb: i32, factoptnb: i32) -> i32 {
    let trd = algo == *b"TRD";
    let brd = algo == *b"BRD";

    if trd && stag == *b"2STAG" {
        n * nb + n * (nb + 1).max(factoptnb) + (2 * nb * nb).max(nb) + (nb + 1) * n
    } else if trd && (stag == *b"HE2HB" || stag == *b"SY2SB") {
        n * nb + n * nb.max(factoptnb) + 2 * nb * nb
    } else if trd && (stag == *b"HB2ST" || stag == *b"SB2ST") {
        (2 * nb + 1) * n + nb
    } else if brd && stag == *b"2STAG" {
        2 * n * nb + n * (nb + 1).max(factoptnb) + (2 * nb * nb).max(nb) + (nb + 1) * n
    } else if brd && stag == *b"GE2GB" {
        n * nb + n * nb.max(factoptnb) + 2 * nb * nb
    } else if brd && stag == *b"GB2BD" {
        (3 * nb + 1) * n + nb
    } else {
        -1
    }
}

/// Implementation of `iparam2stage`.
#[must_use]
pub fn iparam2stage(ispec: i32, name: &str, opts: &str, n: i32, nb: i32, ib: i32, nx: i32) -> i32 {
    if !(17..=21).contains(&ispec) {
        return -1;
    }

    // The reference skips NAME entirely for ispec = 19 - VECT (from `opts`)
    // is all that ispec needs.
    let (prec, algo, stag) = if ispec == 19 {
        (0u8, [0u8; 3], [0u8; 5])
    } else {
        let sn = subnam(name);
        let mut algo = [0u8; 3];
        algo.copy_from_slice(&sn[3..6]);
        let mut stag = [0u8; 5];
        stag.copy_from_slice(&sn[7..12]);
        (sn[0], algo, stag)
    };

    let rprec = prec == b'S' || prec == b'D';
    let cprec = prec == b'C' || prec == b'Z';
    if ispec != 19 && !(rprec || cprec) {
        return -1;
    }

    match ispec {
        17 => kd_ib(cprec).0,
        18 => kd_ib(cprec).1,
        19 => {
            let vect = opts.chars().next().unwrap_or(' ');
            let lhous = if lsame(vect, 'N') {
                1.max(4 * n)
            } else {
                1.max(4 * n) + ib
            };
            if lhous >= 0 { lhous } else { -1 }
        }
        20 => {
            let prec_char = prec as char;
            let qroptnb = ilaenv(1, &format!("{prec_char}GEQRF"), " ", n, nb, -1, -1);
            let lqoptnb = ilaenv(1, &format!("{prec_char}GELQF"), " ", nb, n, -1, -1);
            let factoptnb = qroptnb.max(lqoptnb);
            let lwork = 1.max(workspace(algo, stag, n, nb, factoptnb));
            if lwork > 0 { lwork } else { -1 }
        }
        _ => nx, // ispec == 21, the only remaining case in 17..=21
    }
}
