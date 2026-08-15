//! Unit tests for `ilaenv2stage`. Since it's a pure re-numbering delegation
//! to `iparam2stage`, these mostly cross-check `ilaenv2stage(k, ...) ==
//! iparam2stage(16 + k, ...)` rather than re-deriving `iparam2stage`'s own
//! arithmetic (already covered by `iparam2stage`'s own test suite).

#[cfg(test)]
mod tests {
    use lapack_rs::ilaenv2stage::ilaenv2stage;
    use lapack_rs::iparam2stage::iparam2stage;

    /// Every valid `ispec` (`1..=5`) delegates to `iparam2stage` at
    /// `ispec + 16`, with all other arguments forwarded unchanged.
    #[test]
    fn delegates_to_iparam2stage_at_ispec_plus_sixteen() {
        for ispec in 1..=5 {
            assert_eq!(
                ilaenv2stage(ispec, "DSYTRD_2STAGE", "", 10, 4, 1, -1),
                iparam2stage(16 + ispec, "DSYTRD_2STAGE", "", 10, 4, 1, -1),
            );
        }
    }

    /// `ispec = 1` is `iparam2stage`'s `ispec = 17` (`KD`): `32` for real
    /// precision.
    #[test]
    fn ispec_1_is_the_band_block_size() {
        assert_eq!(ilaenv2stage(1, "DGEQRF", "", 100, 1, 1, -1), 32);
    }

    /// Anything outside `1..=5` is rejected before `iparam2stage` is ever
    /// called, regardless of `NAME`'s validity.
    #[test]
    fn unrecognised_ispec_is_negative_one() {
        assert_eq!(ilaenv2stage(0, "DGEQRF", "", 1, 1, 1, -1), -1);
        assert_eq!(ilaenv2stage(6, "DGEQRF", "", 1, 1, 1, -1), -1);
        assert_eq!(ilaenv2stage(99, "XXXXXXXX", "", 1, 1, 1, -1), -1);
    }
}
