//! Unit tests for `ilatrans`.

#[cfg(test)]
mod tests {
    use lapack_rs::ilatrans::ilatrans;

    #[test]
    fn known_characters() {
        assert_eq!(ilatrans('N'), 111);
        assert_eq!(ilatrans('T'), 112);
        assert_eq!(ilatrans('C'), 113);
    }

    #[test]
    fn case_insensitive() {
        assert_eq!(ilatrans('n'), 111);
        assert_eq!(ilatrans('c'), 113);
    }

    #[test]
    fn unrecognised_character_is_negative() {
        assert_eq!(ilatrans('X'), -1);
    }
}
