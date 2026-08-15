//! Unit tests for `iladiag`.

#[cfg(test)]
mod tests {
    use lapack_rs::iladiag::iladiag;

    #[test]
    fn recognised_chars_map_to_their_codes() {
        assert_eq!(iladiag('N'), 131);
        assert_eq!(iladiag('U'), 132);
    }

    #[test]
    fn is_case_insensitive() {
        assert_eq!(iladiag('n'), 131);
        assert_eq!(iladiag('u'), 132);
    }

    #[test]
    fn unrecognised_char_is_negative_one() {
        assert_eq!(iladiag('X'), -1);
        assert_eq!(iladiag('L'), -1);
    }
}
