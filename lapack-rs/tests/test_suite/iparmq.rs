//! Unit tests for `iparmq`, with expected values hand-computed by stepping
//! through the reference `IPARMQ`'s exact arithmetic.

#[cfg(test)]
mod tests {
    use lapack_rs::iparmq::iparmq;

    /// `ISPEC = 12` (`INMIN`) always returns the fixed crossover, regardless
    /// of every other argument.
    #[test]
    fn ispec_12_is_the_fixed_crossover() {
        assert_eq!(iparmq(12, "DGEQRF", "", 100, 1, 100, -1), 75);
        assert_eq!(iparmq(12, "anything", "xyz", 1, 1, 1, 999), 75);
    }

    /// `ISPEC = 14` (`INIBL`) always returns the fixed nibble threshold.
    #[test]
    fn ispec_14_is_the_fixed_nibble() {
        assert_eq!(iparmq(14, "DLAQR0", "", 500, 1, 500, -1), 14);
    }

    /// `ISPEC = 17` (`ICOST`) always returns the fixed relative-cost heuristic.
    #[test]
    fn ispec_17_is_the_fixed_cost() {
        assert_eq!(iparmq(17, "DLAQR0", "", 500, 1, 500, -1), 10);
    }

    /// Anything outside `12..=17` is rejected uniformly.
    #[test]
    fn unrecognised_ispec_is_negative_one() {
        assert_eq!(iparmq(99, "XXXX", "", 1, 1, 1, -1), -1);
        assert_eq!(iparmq(0, "XXXX", "", 1, 1, 1, -1), -1);
        assert_eq!(iparmq(11, "XXXX", "", 1, 1, 1, -1), -1);
    }

    /// `ISPEC = 15` (`ISHFTS`) is the `NS` staircase, `nh = ihi - ilo + 1`.
    /// `nh = 5` is below every threshold, so `NS = 2` (the floor).
    #[test]
    fn ispec_15_below_every_threshold_is_the_floor() {
        assert_eq!(iparmq(15, "DHSEQR", "", 5, 1, 5, -1), 2);
    }

    /// `nh = 200` lands in the `NH >= 150` ad-hoc branch:
    /// `NS = MAX(10, 200 / NINT(LOG(200.0_f32)/LOG(2.0_f32)))`.
    /// `ln(200)/ln(2) ≈ 7.644`, rounds to `8`; `200/8 = 25`; then the
    /// trailing `NS = MAX(2, NS - MOD(NS, 2))` rounds `25` down to the even
    /// `24`.
    #[test]
    fn ispec_15_ad_hoc_branch_rounds_down_to_even() {
        assert_eq!(iparmq(15, "DHSEQR", "", 200, 1, 200, -1), 24);
    }

    /// `nh = 700` crosses the `NH >= 590` threshold, overriding the ad-hoc
    /// formula outright to the fixed `64`.
    #[test]
    fn ispec_15_crosses_the_fixed_64_threshold() {
        assert_eq!(iparmq(15, "DHSEQR", "", 700, 1, 700, -1), 64);
    }

    /// `ISPEC = 13` (`INWIN`) is `NS` itself while `nh <= 500`, and `3*NS/2`
    /// once `nh` exceeds it. `nh = 501` lands in the `>= 150` ad-hoc branch
    /// (not the fixed `>= 590` one), so `NS` is computed the same way as
    /// `ISPEC = 15` — this test cross-checks the `13`/`15` relationship
    /// itself (`3*NS/2` for whatever `NS` turns out to be), independent of
    /// which `NS` sub-formula produced it.
    #[test]
    #[allow(clippy::cast_possible_truncation, clippy::suboptimal_flops)]
    fn ispec_13_scales_up_past_the_knwswp_threshold() {
        let ns_501 = {
            // `NS` for `nh = 501` via the same ad-hoc formula as ISHFTS —
            // `ln(x)/ln(2)`, matching the reference's literal
            // `LOG(REAL(NH))/LOG(TWO)` rather than the differently-rounded
            // `log2`/`log(base)` clippy would otherwise suggest.
            let denom = ((501.0_f32).ln() / 2.0_f32.ln()).round() as i32;
            let raw = 10.max(501 / denom);
            2.max(raw - raw % 2)
        };
        assert_eq!(iparmq(15, "DHSEQR", "", 501, 1, 501, -1), ns_501);
        assert_eq!(iparmq(13, "DHSEQR", "", 501, 1, 501, -1), 3 * ns_501 / 2);
    }

    /// `ISPEC = 16` (`IACC22`), `SUBNAM(2:6) = "GGHRD"` family: `1` below
    /// `K22MIN = 14`, `2` at or above it. Lowercase input is case-folded
    /// (first character lowercase triggers folding the whole 6-byte window).
    #[test]
    fn ispec_16_gghrd_family_thresholds_on_nh() {
        assert_eq!(iparmq(16, "DGGHRD", "", 5, 1, 5, -1), 1);
        assert_eq!(iparmq(16, "dgghrd", "", 20, 1, 20, -1), 2);
        assert_eq!(iparmq(16, "DGGHD3", "", 20, 1, 20, -1), 2);
    }

    /// `ISPEC = 16`, `SUBNAM(4:6) = "EXC"` family (e.g. `*TREXC`/`*TGEXC`):
    /// two independent thresholds, both `14`, so `nh = 14` already reaches
    /// the `2` a single `nh >= 14` check would give — but the reference
    /// computes it as two separate `IF`s (a `0/1` raised to `2`), reproduced
    /// as such rather than collapsed.
    #[test]
    fn ispec_16_exc_family_thresholds_on_nh() {
        assert_eq!(iparmq(16, "DTREXC", "", 5, 1, 5, -1), 0);
        assert_eq!(iparmq(16, "DTREXC", "", 14, 1, 14, -1), 2);
    }

    /// `ISPEC = 16`, `SUBNAM(2:6) = "HSEQR"` or `SUBNAM(2:5) = "LAQR"`
    /// family: thresholds on `NS` (the ISHFTS staircase), not `nh` directly.
    #[test]
    fn ispec_16_hseqr_laqr_family_thresholds_on_ns() {
        assert_eq!(iparmq(16, "DHSEQR", "", 5, 1, 5, -1), 0); // ns=2 < 14
        assert_eq!(iparmq(16, "DLAQR0", "", 500, 1, 500, -1), 2); // ns=54 >= 14
    }

    /// A `NAME` matching none of the recognised families falls through to
    /// `0`, regardless of `nh`/`NS`.
    #[test]
    fn ispec_16_unrecognised_name_is_zero() {
        assert_eq!(iparmq(16, "DGEQRF", "", 500, 1, 500, -1), 0);
    }
}
