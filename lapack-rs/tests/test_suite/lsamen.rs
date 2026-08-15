//! Unit tests for `lsamen`.

#[cfg(test)]
mod tests {
    use lapack_rs::lsamen::lsamen;

    #[test]
    fn matching_prefix_case_insensitive() {
        assert!(lsamen(2, "SY", "sy"));
        assert!(lsamen(2, "SYTRF", "SYGST"));
    }

    #[test]
    fn mismatched_prefix_is_false() {
        assert!(!lsamen(2, "SY", "GE"));
        assert!(!lsamen(3, "SYT", "SYG"));
    }

    #[test]
    fn shorter_than_n_is_false() {
        assert!(!lsamen(3, "SY", "SYT"));
        assert!(!lsamen(3, "SYT", "SY"));
    }

    #[test]
    fn n_zero_is_trivially_true() {
        assert!(lsamen(0, "", ""));
        assert!(lsamen(0, "anything", "else"));
    }
}
