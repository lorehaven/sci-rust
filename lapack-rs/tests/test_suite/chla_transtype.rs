//! Unit tests for `chla_transtype`.

#[cfg(test)]
mod tests {
    use lapack_rs::chla_transtype::chla_transtype;

    #[test]
    fn recognised_codes_map_to_their_characters() {
        assert_eq!(chla_transtype(111), 'N');
        assert_eq!(chla_transtype(112), 'T');
        assert_eq!(chla_transtype(113), 'C');
    }

    #[test]
    fn unrecognised_code_is_x() {
        assert_eq!(chla_transtype(0), 'X');
        assert_eq!(chla_transtype(-1), 'X');
        assert_eq!(chla_transtype(999), 'X');
    }

    /// Round-trips through `ilatrans`, its inverse.
    #[test]
    fn round_trips_through_ilatrans() {
        use lapack_rs::ilatrans::ilatrans;
        for c in ['N', 'T', 'C'] {
            assert_eq!(chla_transtype(ilatrans(c)), c);
        }
    }
}
