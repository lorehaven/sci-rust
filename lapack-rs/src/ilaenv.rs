//! Chooses problem- and machine-dependent tuning parameters for the calling
//! LAPACK routine.
//!
//! Block sizes, crossover points, and a handful of other environment
//! queries, selected by `ispec` and (for `ispec` in `1..=3`) by the calling
//! routine's own name.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `ilaenv` returns:
//! - `ispec = 1`: the optimal block size (`1` means "use the unblocked
//!   algorithm").
//! - `ispec = 2`: the minimum block size worth blocking for.
//! - `ispec = 3`: the crossover point below which the unblocked algorithm
//!   is used even inside a blocked routine.
//! - `ispec = 4`: number of shifts for the nonsymmetric eigenvalue routines
//!   (deprecated fixed value).
//! - `ispec = 5`: minimum column dimension for blocking (unused; fixed).
//! - `ispec = 6`: the SVD bidiagonalization crossover
//!   (`int(real(min(n1, n2)) * 1.6)`).
//! - `ispec = 7`: number of processors (unused; fixed at `1`).
//! - `ispec = 8`: multishift-QR crossover (deprecated fixed value).
//! - `ispec = 9`: maximum divide-and-conquer subproblem size (fixed).
//! - `ispec = 10`/`11`: whether IEEE infinity/NaN arithmetic can be trusted
//!   (delegates to [`crate::ieeeck::ieeeck`]).
//! - `ispec = 12..=17`: delegates to [`crate::iparmq::iparmq`] outright.
//! - anything else: `-1` ("the `ispec`-th argument had an illegal value",
//!   per the reference's own description of a negative return).
//!
//! # Arguments
//! - `ispec`: Which parameter to return (see above).
//! - `name`: The calling routine's name, upper- or lower-case. Only its
//!   first character (precision/type: `S`/`D`/`C`/`Z`) and characters
//!   `2..=6`/`11` matter, and only for `ispec` in `1..=3`.
//! - `opts`: The calling routine's concatenated `CHARACTER` options.
//!   Forwarded to `iparmq` for `ispec >= 12`; otherwise unread (`ilaenv`
//!   itself never branches on it, despite documenting problem-dependent
//!   parameters as depending on it).
//! - `n1`, `n2`, `n3`, `n4`: The calling routine's problem dimensions, in
//!   the order they appear in its own argument list; unused ones are `-1`.
//!
//! # Note
//! `ispec = 1..=3` share one setup step (case-fold `name`'s first six bytes,
//! decide `SNAME`/`CNAME` from the first byte) *before* branching on
//! `ispec`: if the first byte isn't `S`/`D`/`C`/`Z`, the reference returns
//! `1` **regardless of which of the three `ispec`s was asked for** — not
//! each `ispec`'s own "no match" default (`1`, `2`, `0` respectively),
//! since that per-`ispec` default is only set *after* this shared check
//! passes. This crate's `ilaenv` doesn't itself accept invalid arguments
//! gracefully in any special way — it's advisory-only, like the reference:
//! there is no `INFO` concept here beyond the documented `-1` for an
//! unrecognised `ispec`, which every caller since 1992 has been told to
//! sanity-check the result of rather than trust blindly (see the reference's
//! own `STRTRI` example: `NB = ILAENV(...); IF (NB.LE.1) NB = MAX(1, N)`).
//!
//! Three of the reference's `ispec = 1` (and `2`/`3`) `NAME`-match branches
//! compare `SUBNAM(4:7)` — four characters — against the five-character
//! literal `'QP3RK'`. Fortran pads the shorter operand of a `CHARACTER`
//! comparison with blanks before comparing, so a four-character value can
//! never equal a five-character literal that doesn't itself end in a blank:
//! this branch is dead code in the reference (unreachable for any `NAME`),
//! confirmed against the actual `SRC/ilaenv.f` text rather than assumed, and
//! reproduced faithfully by simply never taking it — an *elseif* is missing
//! a case here, not a checkable end-to-end assertion in the port, since
//! "does the reference contain a comparison that's structurally impossible
//! to satisfy" isn't something a parity sweep over `NAME` strings can prove
//! by omission. This function is part of the LAPACK library.

use crate::ieeeck::ieeeck;
use crate::iparmq::iparmq;

/// Folds `name`'s first 6 bytes to uppercase ASCII exactly like
/// [`crate::iparmq`]'s equivalent helper (same reference algorithm, wider
/// buffer): the reference's `SUBNAM` is `CHARACTER*16`, but only ever
/// case-folds bytes `1..=6` (never `7..=16`, `TWOSTAGE`'s `SUBNAM(11:11)`
/// included) even on a fully lowercase `NAME`.
fn subnam(name: &str) -> [u8; 16] {
    let mut buf = [b' '; 16];
    for (dst, src) in buf.iter_mut().zip(name.bytes()) {
        *dst = src;
    }
    if buf[0].is_ascii_lowercase() {
        for b in &mut buf[..6] {
            if b.is_ascii_lowercase() {
                *b = b.to_ascii_uppercase();
            }
        }
    }
    buf
}

/// `ispec = 1`: the optimal block size `NB`.
#[allow(clippy::too_many_lines)]
fn block_size(buf: &[u8; 16], sname: bool, n1: i32, n2: i32, n3: i32, n4: i32) -> i32 {
    let c2 = &buf[1..3];
    let c3 = &buf[3..6];
    let c4 = &buf[4..6];
    let twostage = buf[10] == b'2';
    let ge_qr_lq_crossover = |n1: i32, n2: i32| {
        // Identical for SNAME and CNAME in the reference (both branches are
        // the same formula, just duplicated) — collapsed here since there's
        // nothing precision-specific to preserve.
        if n1 * n2 <= 131_072 || n1 <= 8192 {
            n1
        } else {
            32768 / n2
        }
    };

    if &buf[1..6] == b"LAORH" {
        32
    } else if &buf[1..6] == b"TZRZF" {
        if sname { 64 } else { 32 }
    } else if &buf[1..6] == b"ORMRZ" {
        64
    } else if &buf[1..6] == b"UNMRZ" {
        32
    } else if c2 == b"GE" {
        if c3 == b"TRF" {
            64
        } else if c3 == b"QRF" || c3 == b"RQF" || c3 == b"LQF" || c3 == b"QLF" {
            32
        } else if c3 == b"QR " {
            if n3 == 1 {
                ge_qr_lq_crossover(n1, n2)
            } else {
                1
            }
        } else if c3 == b"LQ " {
            if n3 == 2 {
                ge_qr_lq_crossover(n1, n2)
            } else {
                1
            }
        } else if c3 == b"HRD" || c3 == b"BRD" {
            32
        } else if c3 == b"TRI" {
            64
        } else {
            // `SUBNAM(4:7) == "QP3RK"` here is the dead branch documented
            // in the module docs — never reachable, so not reproduced.
            1
        }
    } else if c2 == b"PO" {
        if c3 == b"TRF" { 64 } else { 1 }
    } else if c2 == b"SY" {
        if c3 == b"TRF" {
            if twostage { 192 } else { 64 }
        } else if sname && c3 == b"TRD" {
            32
        } else if sname && c3 == b"GST" {
            64
        } else {
            1
        }
    } else if !sname && c2 == b"HE" {
        if c3 == b"TRF" {
            if twostage { 192 } else { 64 }
        } else if c3 == b"TRD" {
            32
        } else if c3 == b"GST" {
            64
        } else {
            1
        }
    } else if (sname && c2 == b"OR") || (!sname && c2 == b"UN") {
        if (c3[0] == b'G' || c3[0] == b'M')
            && (c4 == b"QR"
                || c4 == b"RQ"
                || c4 == b"LQ"
                || c4 == b"QL"
                || c4 == b"HR"
                || c4 == b"TR"
                || c4 == b"BR")
        {
            32
        } else {
            1
        }
    } else if c2 == b"GB" {
        if c3 == b"TRF" {
            if n4 <= 64 { 1 } else { 32 }
        } else {
            1
        }
    } else if c2 == b"PB" {
        if c3 == b"TRF" {
            if n2 <= 64 { 1 } else { 32 }
        } else {
            1
        }
    } else if c2 == b"TR" {
        if c3 == b"TRI" || c3 == b"EVC" {
            64
        } else if c3 == b"SYL" {
            if sname {
                (n1.min(n2) * 16 / 100).clamp(48, 240)
            } else {
                (n1.min(n2) * 8 / 100).clamp(24, 80)
            }
        } else {
            1
        }
    } else if c2 == b"LA" {
        if c3 == b"UUM" || c3 == b"LLM" {
            64
        } else if c3 == b"TRS" {
            32
        } else {
            1
        }
    } else if c2 == b"GG" {
        32
    } else {
        1
    }
}

/// `ispec = 2`: the minimum block size worth blocking for, `NBMIN`. The
/// reference's default is `2`, and — reproduced here, even though it reads
/// oddly on its own — every single one of its `NAME`-matched branches
/// re-affirms that same default explicitly rather than leaving it
/// unmatched; `SY`/`TRF` is the *only* branch that overrides it, to `8`.
fn min_block_size(buf: &[u8; 16]) -> i32 {
    let c2 = &buf[1..3];
    let c3 = &buf[3..6];
    if c2 == b"SY" && c3 == b"TRF" { 8 } else { 2 }
}

/// `ispec = 3`: the crossover point below which the unblocked algorithm is
/// used even inside a blocked routine, `NX`.
fn crossover(buf: &[u8; 16], sname: bool) -> i32 {
    let c2 = &buf[1..3];
    let c3 = &buf[3..6];
    let c4 = &buf[4..6];

    if c2 == b"GE" {
        if c3 == b"QRF"
            || c3 == b"RQF"
            || c3 == b"LQF"
            || c3 == b"QLF"
            || c3 == b"HRD"
            || c3 == b"BRD"
        {
            128
        } else {
            // `SUBNAM(4:7) == "QP3RK"` here is the same dead branch as
            // `block_size`'s — never reachable.
            0
        }
    } else if (sname && c2 == b"SY") || (!sname && c2 == b"HE") {
        if c3 == b"TRD" { 32 } else { 0 }
    } else if (sname && c2 == b"OR") || (!sname && c2 == b"UN") {
        if c3[0] == b'G'
            && (c4 == b"QR"
                || c4 == b"RQ"
                || c4 == b"LQ"
                || c4 == b"QL"
                || c4 == b"HR"
                || c4 == b"TR"
                || c4 == b"BR")
        {
            128
        } else {
            0
        }
    } else if c2 == b"GG" {
        128
    } else if c2 == b"LA" {
        // `*LLM` (matched by `*lallm_recursive`) deliberately keeps NX = 0
        if c3 == b"RFT" || c3 == b"UUM" { 64 } else { 0 }
    } else {
        0
    }
}

/// Implementation of `ilaenv`. Precision-agnostic — the reference has a
/// single form shared by every precision, dispatching internally on `name`'s
/// first character.
///
/// # Errors
///
/// This does not itself validate; see the module docs.
#[must_use]
#[allow(
    clippy::too_many_arguments,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)]
pub fn ilaenv(ispec: i32, name: &str, opts: &str, n1: i32, n2: i32, n3: i32, n4: i32) -> i32 {
    match ispec {
        1..=3 => {
            let buf = subnam(name);
            let c1 = buf[0];
            let sname = c1 == b'S' || c1 == b'D';
            let cname = c1 == b'C' || c1 == b'Z';
            if !(sname || cname) {
                return 1;
            }
            match ispec {
                1 => block_size(&buf, sname, n1, n2, n3, n4),
                2 => min_block_size(&buf),
                _ => crossover(&buf, sname),
            }
        }
        4 => 6,
        5 => 2,
        6 => (n1.min(n2) as f32 * 1.6_f32) as i32,
        7 => 1,
        8 => 50,
        9 => 25,
        10 => ieeeck(1, 0.0, 1.0),
        11 => ieeeck(0, 0.0, 1.0),
        12..=17 => iparmq(ispec, name, opts, n1, n2, n3, n4),
        _ => -1,
    }
}
