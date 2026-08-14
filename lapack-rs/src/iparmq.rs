//! Problem- and machine-dependent tuning parameters for the Hessenberg
//! multishift-QR eigenvalue family (`xLAQR*`/`xHSEQR`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `iparmq` returns one tuning parameter, selected by `ispec`, for the
//! multishift-QR sweep `name` is part of:
//!
//! - `ispec = 12`: the `xLAHQR` vs `xLAQR0` crossover — matrices of order
//!   `n <= NMIN` go to the simpler classic double-shift algorithm.
//! - `ispec = 13`: the deflation window size.
//! - `ispec = 14`: the "nibble" crossover — how much of a deflation window
//!   must have converged before skipping the next QR sweep.
//! - `ispec = 15`: the number of simultaneous shifts, `NS`.
//! - `ispec = 16`: whether/how to accumulate reflections into a block update
//!   (`0`/`1`/`2`), decided by the first 6 characters of `name` (case- and
//!   character-set-folded) and, for some routine families, `NS`/`nh`.
//! - `ispec = 17`: the relative-cost heuristic for blocksize selection.
//! - anything else: `-1`.
//!
//! Unlike `ilaenv` (which delegates here for `ispec >= 12`), this routine is
//! pure heuristic — there is no numerical tolerance concept, only "does this
//! reproduce the exact integer the reference would pick," since downstream
//! routines size workspace and choose algorithms off the result.
//!
//! # Arguments
//! - `ispec`: Which parameter to return (see above).
//! - `name`: The name of the calling subroutine (only its first 6
//!   characters matter, and only for `ispec = 16`).
//! - `opts`: Unused — the reference declares it (a concatenation of the
//!   calling routine's other `CHARACTER` options) but never reads it.
//! - `n`: The order of the Hessenberg matrix.
//! - `ilo`, `ihi`: `H` is already triangular outside rows/columns
//!   `ilo..=ihi`.
//! - `lwork`: Unused for the same reason as `opts` — declared, never read.
//!
//! # Note
//! The reference's `NAME`-to-uppercase step (`ispec = 16` only) has a
//! character-set branch for ASCII vs. EBCDIC vs. "ASCII+128" (Prime)
//! machines, selected at run time from `ICHAR('Z')`. On every platform this
//! crate's parity harness can actually run the reference on, that value is
//! `90` (ASCII), so only that branch is live; the EBCDIC/Prime branches are
//! unreachable dead code on any such system and are not reproduced here.
//! Also unlike the reference's case-folding, which only touches
//! `SUBNAM(2:6)` when the *first* character is lowercase (leaving a
//! `name` like `"Dgghrd"` — uppercase `D`, lowercase rest — un-folded
//! entirely), this is reproduced exactly rather than folding each character
//! independently. This function is part of the LAPACK library.

const NMIN: i32 = 75;
const K22MIN: i32 = 14;
const KACMIN: i32 = 14;
const NIBBLE: i32 = 14;
const KNWSWP: i32 = 500;
const RCOST: i32 = 10;

const INMIN: i32 = 12;
const INWIN: i32 = 13;
const INIBL: i32 = 14;
const ISHFTS: i32 = 15;
const IACC22: i32 = 16;
const ICOST: i32 = 17;

/// The number of simultaneous shifts (`NS`) as a function of `nh`, the
/// Hessenberg active-block order `ihi - ilo + 1` — the ad-hoc staircase
/// shared by `ispec` values `13`, `15`, and `16`.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::suboptimal_flops
)]
fn shift_count(nh: i32) -> i32 {
    let ns = if nh >= 60 {
        10
    } else if nh >= 30 {
        4
    } else {
        2
    };
    let ns = if nh >= 150 {
        // NINT(LOG(REAL(NH))/LOG(TWO)) -- single-precision REAL, and
        // `ln(x)/ln(2)` rather than the `log2`/`log(base)` clippy suggests,
        // matching the reference's literal expression bit for bit rather
        // than a differently-rounded equivalent.
        let denom = ((nh as f32).ln() / 2.0_f32.ln()).round() as i32;
        10.max(nh / denom)
    } else {
        ns
    };
    let ns = if nh >= 590 {
        64
    } else {
        ns
    };
    let ns = if nh >= 3000 {
        128
    } else {
        ns
    };
    let ns = if nh >= 6000 {
        256
    } else {
        ns
    };
    2.max(ns - ns % 2)
}

/// Folds `name`'s first 6 bytes to uppercase ASCII, matching the reference:
/// the whole 6-byte window is left alone unless the *first* byte is
/// lowercase ASCII, in which case every lowercase byte among the 6 (not just
/// the first) is folded. Fortran's fixed-length `SUBNAM = NAME` assignment —
/// truncate if longer than 6, space-pad if shorter — is applied first.
fn subnam(name: &str) -> [u8; 6] {
    let mut buf = [b' '; 6];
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

/// Implementation of `iparmq`. Precision-agnostic — the reference has a
/// single form shared by every precision's `xLAQR*`/`xHSEQR`, not four.
#[must_use]
pub fn iparmq(ispec: i32, name: &str, opts: &str, n: i32, ilo: i32, ihi: i32, lwork: i32) -> i32 {
    let _ = (opts, n, lwork); // declared by the reference, never read

    let nh = ihi - ilo + 1;
    let ns = if ispec == ISHFTS || ispec == INWIN || ispec == IACC22 {
        shift_count(nh)
    } else {
        0
    };

    if ispec == INMIN {
        NMIN
    } else if ispec == INIBL {
        NIBBLE
    } else if ispec == ISHFTS {
        ns
    } else if ispec == INWIN {
        if nh <= KNWSWP {
            ns
        } else {
            3 * ns / 2
        }
    } else if ispec == IACC22 {
        let sn = subnam(name);
        // SUBNAM(2:6), SUBNAM(4:6), SUBNAM(2:5) are 1-based Fortran
        // substrings; `sn` is 0-based, so they're `sn[1..6]`, `sn[3..6]`,
        // `sn[1..5]`.
        if &sn[1..6] == b"GGHRD" || &sn[1..6] == b"GGHD3" {
            if nh >= K22MIN { 2 } else { 1 }
        } else if &sn[3..6] == b"EXC" {
            // Both thresholds are 14, so this collapses to `nh >= 14`, but
            // the reference computes it as two independent steps (a `1`
            // that a second check can raise to `2`), reproduced as such.
            let v = i32::from(nh >= KACMIN);
            if nh >= K22MIN { 2 } else { v }
        } else if &sn[1..6] == b"HSEQR" || &sn[1..5] == b"LAQR" {
            let v = i32::from(ns >= KACMIN);
            if ns >= K22MIN { 2 } else { v }
        } else {
            0
        }
    } else if ispec == ICOST {
        RCOST
    } else {
        -1
    }
}
