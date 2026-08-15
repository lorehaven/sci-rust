//! Unit tests for `iparam2stage`, with expected values hand-computed by
//! stepping through the reference `IPARAM2STAGE`'s exact arithmetic (with
//! `NTHREADS` fixed at `1`, as this crate has no threading).

#[cfg(test)]
mod tests {
    use lapack_rs::iparam2stage::iparam2stage;

    /// `ISPEC = 17`/`18` (`KD`/`IB`): real precision gets `KD = 32`, complex
    /// gets `KD = 16`; `IB` is always `16` either way. `NB`/`IB`/`NX` are
    /// unread for these `ISPEC`s.
    #[test]
    fn ispec_17_18_block_sizes_split_only_on_precision() {
        assert_eq!(iparam2stage(17, "DGEQRF", "", 100, 1, 1, -1), 32);
        assert_eq!(iparam2stage(18, "DGEQRF", "", 100, 1, 1, -1), 16);
        assert_eq!(iparam2stage(17, "ZGEQRF", "", 100, 1, 1, -1), 16);
        assert_eq!(iparam2stage(18, "ZGEQRF", "", 100, 1, 1, -1), 16);
    }

    /// Lowercase `NAME` is case-folded exactly like [`crate::iparmq`]'s and
    /// [`crate::ilaenv`]'s equivalent helpers - only the first character
    /// being lowercase triggers folding the whole window.
    #[test]
    fn name_is_case_folded() {
        assert_eq!(iparam2stage(17, "dgeqrf", "", 100, 1, 1, -1), 32);
        assert_eq!(iparam2stage(17, "zgeqrf", "", 100, 1, 1, -1), 16);
    }

    /// Anything outside `17..=21` is rejected uniformly, before `NAME` is
    /// even read.
    #[test]
    fn unrecognised_ispec_is_negative_one() {
        assert_eq!(iparam2stage(16, "DGEQRF", "", 100, 1, 1, -1), -1);
        assert_eq!(iparam2stage(22, "DGEQRF", "", 100, 1, 1, -1), -1);
        assert_eq!(iparam2stage(0, "DGEQRF", "", 100, 1, 1, -1), -1);
    }

    /// A `NAME` whose first character isn't `S`/`D`/`C`/`Z` is an invalid
    /// precision, rejected for every `ISPEC` that reads `NAME` (everything
    /// but `19`).
    #[test]
    fn unrecognised_precision_is_negative_one() {
        assert_eq!(iparam2stage(17, "XGEQRF", "", 100, 1, 1, -1), -1);
        assert_eq!(iparam2stage(20, "XGEQRF", "", 100, 1, 1, -1), -1);
    }

    /// `ISPEC = 19` (`LHOUS`) never reads `NAME` at all, so an invalid
    /// precision there doesn't matter - only `OPTS`'s first character
    /// (`VECT`) and `N`/`IB` do. `VECT = 'N'` (case-insensitively, via
    /// `lsame`) omits `IBI` from the sum.
    #[test]
    fn ispec_19_lhous_depends_on_vect_and_n() {
        assert_eq!(iparam2stage(19, "XXXXXXXX", "N", 10, 1, 7, -1), 40);
        assert_eq!(iparam2stage(19, "XXXXXXXX", "n", 10, 1, 7, -1), 40);
        assert_eq!(iparam2stage(19, "XXXXXXXX", "V", 10, 1, 7, -1), 47);
    }

    /// `LHOUS`'s `MAX(1, 4*NI)` floor keeps it at `1` even for `NI = 0`.
    #[test]
    fn ispec_19_lhous_floors_at_one() {
        assert_eq!(iparam2stage(19, "XXXXXXXX", "N", 0, 1, 7, -1), 1);
    }

    /// `ISPEC = 21` is a pure passthrough of `NXI` once `NAME`'s precision
    /// is valid - like every other `ISPEC` besides `19`, `21` still runs
    /// the precision check first, so an invalid `NAME` is still rejected.
    #[test]
    fn ispec_21_passes_nx_through_unchanged() {
        assert_eq!(iparam2stage(21, "DGEQRF", "", 1, 1, 1, 999), 999);
        assert_eq!(iparam2stage(21, "ZGEQRF", "", 1, 1, 1, -5), -5);
        assert_eq!(iparam2stage(21, "XGEQRF", "", 1, 1, 1, 999), -1);
    }

    /// `ISPEC = 20` (`LWORK`) for the `TRD` family: `FACTOPTNB` is `32`
    /// unconditionally (both `ilaenv(1, "?GEQRF", ...)` and
    /// `ilaenv(1, "?GELQF", ...)` return the fixed `GE`/`QRF`|`LQF` block
    /// size of `32`, independent of `N`/`NB`), so only `STAG` and `N`/`NB`
    /// vary these hand-computed sums.
    #[test]
    fn ispec_20_lwork_trd_family() {
        // n=10, nb=4, factoptnb=32.
        // 2STAG: n*nb + n*max(nb+1,factoptnb) + max(2*nb*nb,nb) + (nb+1)*n
        //      = 40 + 10*32 + 32 + 50 = 442
        assert_eq!(iparam2stage(20, "DSYTRD_2STAGE", "", 10, 4, -1, -1), 442);
        // HE2HB/SY2SB: n*nb + n*max(nb,factoptnb) + 2*nb*nb = 40+320+32 = 392
        assert_eq!(iparam2stage(20, "DSYTRD_HE2HB", "", 10, 4, -1, -1), 392);
        assert_eq!(iparam2stage(20, "DSYTRD_SY2SB", "", 10, 4, -1, -1), 392);
        // HB2ST/SB2ST: (2*nb+1)*n + nb = 9*10 + 4 = 94
        assert_eq!(iparam2stage(20, "DSYTRD_HB2ST", "", 10, 4, -1, -1), 94);
        assert_eq!(iparam2stage(20, "DSYTRD_SB2ST", "", 10, 4, -1, -1), 94);
    }

    /// `ISPEC = 20` for the `BRD` family - same `FACTOPTNB = 32`, different
    /// (larger, for `2STAG`) formulas than `TRD`'s.
    #[test]
    fn ispec_20_lwork_brd_family() {
        // n=10, nb=4, factoptnb=32.
        // 2STAG: 2*n*nb + n*max(nb+1,factoptnb) + max(2*nb*nb,nb) + (nb+1)*n
        //      = 80 + 320 + 32 + 50 = 482
        assert_eq!(iparam2stage(20, "DGEBRD_2STAGE", "", 10, 4, -1, -1), 482);
        // GE2GB: n*nb + n*max(nb,factoptnb) + 2*nb*nb = 40+320+32 = 392
        assert_eq!(iparam2stage(20, "DGEBRD_GE2GB", "", 10, 4, -1, -1), 392);
        // GB2BD: (3*nb+1)*n + nb = 13*10 + 4 = 134
        assert_eq!(iparam2stage(20, "DGEBRD_GB2BD", "", 10, 4, -1, -1), 134);
    }

    /// A `NAME` whose `ALGO`/`STAG` don't match any recognised combination
    /// falls through to the reference's unconditional `LWORK = MAX(1,
    /// LWORK)` floor, i.e. `1` - never `-1`, since that floor always wins
    /// before the (dead, for this crate) `LWORK.GT.0` check.
    #[test]
    fn ispec_20_unrecognised_algo_stag_floors_at_one() {
        assert_eq!(iparam2stage(20, "DGEQRF", "", 10, 4, -1, -1), 1);
    }
}
