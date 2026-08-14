//! Unit tests for `ilaprec`.

#[cfg(test)]
mod tests {
    use lapack_rs::ilaprec::ilaprec;

    #[test]
    fn known_characters() {
        assert_eq!(ilaprec('S'), 211);
        assert_eq!(ilaprec('D'), 212);
        assert_eq!(ilaprec('I'), 213);
    }

    /// `'X'` and `'E'` both mean extra precision.
    #[test]
    fn extra_precision_aliases() {
        assert_eq!(ilaprec('X'), 214);
        assert_eq!(ilaprec('E'), 214);
    }

    #[test]
    fn case_insensitive() {
        assert_eq!(ilaprec('s'), 211);
        assert_eq!(ilaprec('x'), 214);
    }

    #[test]
    fn unrecognised_character_is_negative() {
        assert_eq!(ilaprec('Z'), -1);
    }
}
