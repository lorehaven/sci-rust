//! Unit tests for `ilaenv`, with expected values hand-computed by stepping
//! through the reference `ILAENV`'s exact `NAME`-dispatch logic.

#[cfg(test)]
mod tests {
    use lapack_rs::ilaenv::ilaenv;

    // ---- ispec = 1: block size ------------------------------------------

    #[test]
    fn ispec_1_ge_family() {
        assert_eq!(ilaenv(1, "DGETRF", "", 100, 100, -1, -1), 64);
        assert_eq!(ilaenv(1, "DGEQRF", "", 100, 100, -1, -1), 32);
        assert_eq!(ilaenv(1, "DGELQF", "", 100, 100, -1, -1), 32);
        assert_eq!(ilaenv(1, "DGEHRD", "", 100, 100, -1, -1), 32);
        assert_eq!(ilaenv(1, "DGEBRD", "", 100, 100, -1, -1), 32);
        assert_eq!(ilaenv(1, "DGETRI", "", 100, 100, -1, -1), 64);
    }

    /// `C3 == "QR "` (trailing blank, `N3 == 1`): `NB = N1` when
    /// `N1*N2 <= 131072` or `N1 <= 8192`; otherwise `32768/N2`.
    #[test]
    fn ispec_1_ge_qr_crossover_formula() {
        assert_eq!(ilaenv(1, "SGEQR", "", 100, 50, 1, -1), 100); // 100*50=5000 <= 131072
        assert_eq!(ilaenv(1, "DGEQR", "", 200_000, 4, 1, -1), 32768 / 4); // over both thresholds
        assert_eq!(ilaenv(1, "DGEQR", "", 100, 50, 2, -1), 1); // N3 != 1: falls to NB=1
    }

    /// `C3 == "LQ "` mirrors `"QR "`, but gated on `N3 == 2` instead of `1`.
    #[test]
    fn ispec_1_ge_lq_crossover_formula() {
        assert_eq!(ilaenv(1, "DGELQ", "", 100, 50, 2, -1), 100);
        assert_eq!(ilaenv(1, "DGELQ", "", 100, 50, 1, -1), 1); // wrong N3 for this routine
    }

    #[test]
    fn ispec_1_po_sy_he_family() {
        assert_eq!(ilaenv(1, "DPOTRF", "", 100, -1, -1, -1), 64);
        assert_eq!(ilaenv(1, "DSYTRF", "", 100, -1, -1, -1), 64); // not two-stage
        assert_eq!(ilaenv(1, "DSYTRD", "", 100, -1, -1, -1), 32);
        assert_eq!(ilaenv(1, "DSYGST", "", 100, -1, -1, -1), 64);
        assert_eq!(ilaenv(1, "CHETRF", "", 100, -1, -1, -1), 64); // complex HE, not SY
        assert_eq!(ilaenv(1, "CHETRD", "", 100, -1, -1, -1), 32);
        assert_eq!(ilaenv(1, "CHEGST", "", 100, -1, -1, -1), 64);
        // SY on a complex name (symmetric, not Hermitian) still hits the SY
        // branch, TRD just isn't gated by SNAME there the way HE's is by CNAME.
        assert_eq!(ilaenv(1, "ZSYTRF", "", 100, -1, -1, -1), 64);
    }

    /// `SUBNAM(11:11) == '2'` selects the two-stage `SY`/`HE`/`TRF` block
    /// size (`192`) over the ordinary one (`64`) — position 11 only, not
    /// derived from `TRF` itself.
    #[test]
    fn ispec_1_sy_he_trf_two_stage_flag() {
        // Positions 1-6 = "DSYTRF", 7-10 padding, 11 = '2'.
        assert_eq!(ilaenv(1, "DSYTRF____2", "", 100, -1, -1, -1), 192);
        assert_eq!(ilaenv(1, "CHETRF____2", "", 100, -1, -1, -1), 192);
        // Same name but '2' one position early/late doesn't count.
        assert_eq!(ilaenv(1, "DSYTRF___2X", "", 100, -1, -1, -1), 64);
    }

    /// `OR*`/`UN*` cover *both* the "generate" (`G`) and "multiply" (`M`)
    /// families for `ispec = 1` — unlike `ispec = 3` (see below).
    #[test]
    fn ispec_1_or_un_family_covers_generate_and_multiply() {
        assert_eq!(ilaenv(1, "DORGQR", "", 100, -1, -1, -1), 32);
        assert_eq!(ilaenv(1, "DORMQR", "", 100, -1, -1, -1), 32);
        assert_eq!(ilaenv(1, "ZUNGQR", "", 100, -1, -1, -1), 32);
        assert_eq!(ilaenv(1, "ZUNMQR", "", 100, -1, -1, -1), 32);
        // SNAME required for OR, CNAME for UN — crossed forms don't match.
        assert_eq!(ilaenv(1, "ZORGQR", "", 100, -1, -1, -1), 1);
        assert_eq!(ilaenv(1, "DUNGQR", "", 100, -1, -1, -1), 1);
    }

    #[test]
    fn ispec_1_gb_pb_gate_on_n4_n2() {
        assert_eq!(ilaenv(1, "DGBTRF", "", 1, 1, 1, 30), 1); // N4 <= 64
        assert_eq!(ilaenv(1, "DGBTRF", "", 1, 1, 1, 100), 32);
        assert_eq!(ilaenv(1, "DPBTRF", "", 1, 30, 1, 1), 1); // N2 <= 64
        assert_eq!(ilaenv(1, "DPBTRF", "", 1, 100, 1, 1), 32);
    }

    #[test]
    fn ispec_1_tr_la_gg_family() {
        assert_eq!(ilaenv(1, "DTRTRI", "", 100, -1, -1, -1), 64);
        assert_eq!(ilaenv(1, "DTREVC", "", 100, -1, -1, -1), 64);
        assert_eq!(ilaenv(1, "DLAUUM", "", 100, -1, -1, -1), 64);
        assert_eq!(ilaenv(1, "DLATRS", "", 100, -1, -1, -1), 32);
        assert_eq!(ilaenv(1, "DGGHRD", "", 100, -1, -1, -1), 32);
        assert_eq!(ilaenv(1, "DGGHD3", "", 100, -1, -1, -1), 32);
    }

    /// `TRSYL`'s block size is `min(48/24 max, N1/N2-derived, 240/80 cap)`,
    /// with different constants for real (`16`, `48`, `240`) vs. complex
    /// (`8`, `24`, `80`).
    #[test]
    fn ispec_1_trsyl_min_max_clamp() {
        assert_eq!(ilaenv(1, "DTRSYL", "", 100, 200, -1, -1), 48); // 100*16/100=16, clamped up to 48
        assert_eq!(ilaenv(1, "DTRSYL", "", 2000, 2000, -1, -1), 240); // 320, clamped down to 240
        assert_eq!(ilaenv(1, "CTRSYL", "", 100, 200, -1, -1), 24); // 100*8/100=8, clamped up to 24
        assert_eq!(ilaenv(1, "CTRSYL", "", 2000, 2000, -1, -1), 80); // 160, clamped down to 80
    }

    /// The four special-cased routine names (`*LAORHR_GETRFNP`,
    /// `*TZRZF`, `*ORMRZ`, `*UNMRZ`) checked *before* the generic `C2`
    /// dispatch, keyed off `SUBNAM(2:6)`.
    #[test]
    fn ispec_1_special_cased_names() {
        assert_eq!(ilaenv(1, "DLAORHR_GETRFNP", "", -1, -1, -1, -1), 32);
        // TZRZF splits on SNAME (real, either precision) vs CNAME (complex),
        // not on single vs double: S and D both count as SNAME.
        assert_eq!(ilaenv(1, "STZRZF", "", -1, -1, -1, -1), 64);
        assert_eq!(ilaenv(1, "DTZRZF", "", -1, -1, -1, -1), 64);
        assert_eq!(ilaenv(1, "CTZRZF", "", -1, -1, -1, -1), 32);
        assert_eq!(ilaenv(1, "ZTZRZF", "", -1, -1, -1, -1), 32);
        assert_eq!(ilaenv(1, "DORMRZ", "", -1, -1, -1, -1), 64);
        assert_eq!(ilaenv(1, "ZUNMRZ", "", -1, -1, -1, -1), 32);
    }

    /// The reference's `SUBNAM(4:7) == 'QP3RK'` branches (`ispec` `1`-`3`)
    /// compare a 4-character substring against a 5-character literal —
    /// Fortran blank-pads the shorter operand before comparing, so this can
    /// never be true for any `NAME`. A real `*GEQP3RK`-shaped name falls
    /// through to the generic `GE` default instead of the `QP3RK` branch's
    /// intended `32`/`128`, on *both* sides — the reference and this port
    /// agree, since the port never implements unreachable code either way.
    #[test]
    fn ispec_1_3_qp3rk_branch_is_unreachable_in_the_reference() {
        assert_eq!(ilaenv(1, "DGEQP3RK", "", -1, -1, -1, -1), 1);
        assert_eq!(ilaenv(3, "DGEQP3RK", "", -1, -1, -1, -1), 0);
    }

    /// Lower-case `NAME` is case-folded (first byte lower-case triggers
    /// folding the rest of the 6-byte window), matching upper case exactly.
    #[test]
    fn ispec_1_lowercase_name_is_folded() {
        assert_eq!(ilaenv(1, "dgetrf", "", 100, 100, -1, -1), 64);
    }

    /// A `NAME` whose first byte isn't `S`/`D`/`C`/`Z` returns `1`
    /// **regardless of which of `ispec = 1/2/3` was asked for** — the
    /// reference's shared early return happens before any `ispec`-specific
    /// default (`1`/`2`/`0`) is ever set.
    #[test]
    fn unrecognised_precision_prefix_returns_one_for_ispec_1_2_3_alike() {
        assert_eq!(ilaenv(1, "XXXXXX", "", -1, -1, -1, -1), 1);
        assert_eq!(ilaenv(2, "XXXXXX", "", -1, -1, -1, -1), 1); // not 2
        assert_eq!(ilaenv(3, "XXXXXX", "", -1, -1, -1, -1), 1); // not 0
    }

    // ---- ispec = 2: minimum block size -----------------------------------

    #[test]
    fn ispec_2_default_is_two_except_sy_trf() {
        assert_eq!(ilaenv(2, "DGEQRF", "", -1, -1, -1, -1), 2);
        assert_eq!(ilaenv(2, "DORGQR", "", -1, -1, -1, -1), 2);
        assert_eq!(ilaenv(2, "DGGHRD", "", -1, -1, -1, -1), 2);
        assert_eq!(ilaenv(2, "DSYTRF", "", -1, -1, -1, -1), 8);
        assert_eq!(ilaenv(2, "CHETRF", "", -1, -1, -1, -1), 2); // HE, not SY
    }

    // ---- ispec = 3: crossover point ---------------------------------------

    #[test]
    fn ispec_3_ge_sy_he_gg_la() {
        assert_eq!(ilaenv(3, "DGEQRF", "", -1, -1, -1, -1), 128);
        assert_eq!(ilaenv(3, "DGETRF", "", -1, -1, -1, -1), 0); // TRF has no ispec=3 entry
        assert_eq!(ilaenv(3, "DSYTRD", "", -1, -1, -1, -1), 32);
        assert_eq!(ilaenv(3, "CHETRD", "", -1, -1, -1, -1), 32);
        assert_eq!(ilaenv(3, "DGGHRD", "", -1, -1, -1, -1), 128);
        assert_eq!(ilaenv(3, "DLASWP", "", -1, -1, -1, -1), 0); // C2="LA", C3="SWP" != "RFT"
    }

    /// Unlike `ispec = 1`/`2`, `ispec = 3`'s `OR`/`UN` check only covers the
    /// "generate" (`G`) family, never "multiply" (`M`) — `*ORMQR` gets no
    /// crossover point at all, while `*ORGQR` gets `128`.
    #[test]
    fn ispec_3_or_un_family_covers_generate_only_not_multiply() {
        assert_eq!(ilaenv(3, "DORGQR", "", -1, -1, -1, -1), 128);
        assert_eq!(ilaenv(3, "DORMQR", "", -1, -1, -1, -1), 0);
        assert_eq!(ilaenv(3, "ZUNGQR", "", -1, -1, -1, -1), 128);
        assert_eq!(ilaenv(3, "ZUNMQR", "", -1, -1, -1, -1), 0);
    }

    // ---- ispec = 4..=11: fixed/simple values -------------------------------

    #[test]
    fn ispec_4_through_11_fixed_or_simple_values() {
        assert_eq!(ilaenv(4, "DHSEQR", "", -1, -1, -1, -1), 6);
        assert_eq!(ilaenv(5, "DHSEQR", "", -1, -1, -1, -1), 2);
        assert_eq!(ilaenv(7, "DHSEQR", "", -1, -1, -1, -1), 1);
        assert_eq!(ilaenv(8, "DHSEQR", "", -1, -1, -1, -1), 50);
        assert_eq!(ilaenv(9, "DGELSD", "", -1, -1, -1, -1), 25);
        // Rust guarantees IEEE 754, so both always report "trusted".
        assert_eq!(ilaenv(10, "DHSEQR", "", -1, -1, -1, -1), 1);
        assert_eq!(ilaenv(11, "DHSEQR", "", -1, -1, -1, -1), 1);
    }

    /// `ispec = 6`: `int(real(min(n1, n2)) * 1.6)`, truncated toward zero.
    #[test]
    fn ispec_6_svd_crossover_truncates_toward_zero() {
        assert_eq!(ilaenv(6, "DGESVD", "", 100, 50, -1, -1), 80); // 50*1.6 = 80.0
        assert_eq!(ilaenv(6, "DGESVD", "", 33, 200, -1, -1), 52); // 33*1.6 = 52.8 -> 52
    }

    // ---- ispec = 12..=17: delegates to iparmq ------------------------------

    #[test]
    fn ispec_12_through_17_delegates_to_iparmq() {
        for ispec in 12..=17 {
            let expected = lapack_rs::iparmq::iparmq(ispec, "DHSEQR", "", 100, 1, 100, -1);
            assert_eq!(ilaenv(ispec, "DHSEQR", "", 100, 1, 100, -1), expected);
        }
    }

    // ---- invalid ispec ------------------------------------------------------

    #[test]
    fn unrecognised_ispec_is_negative_one() {
        assert_eq!(ilaenv(0, "DGEQRF", "", -1, -1, -1, -1), -1);
        assert_eq!(ilaenv(18, "DGEQRF", "", -1, -1, -1, -1), -1);
        assert_eq!(ilaenv(-5, "DGEQRF", "", -1, -1, -1, -1), -1);
    }

    /// The exact call `larft.f` makes (`ISPEC = 3`, `NAME = "DLARFT"`) —
    /// `DLARFT` doesn't match any `ispec = 3` branch (`C2 = "LA"`, `C3 =
    /// "RFT"`, and the only `LA` entry checked is `C3 == "RFT"`... which
    /// *is* `"RFT"` here). Worked by hand: `C2 = SUBNAM(2:3) = "LA"`,
    /// `C3 = SUBNAM(4:6) = "RFT"` — this *does* match the `C2 == "LA" AND
    /// C3 == "RFT"` branch, giving `NX = 64`.
    #[test]
    fn larft_ispec_3_call_matches_reference() {
        assert_eq!(ilaenv(3, "DLARFT", "FC", 100, 8, -1, -1), 64);
    }
}
