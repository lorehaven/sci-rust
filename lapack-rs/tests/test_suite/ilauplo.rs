//! Unit tests for `ilauplo`.

#[cfg(test)]
mod tests {
    use lapack_rs::ilauplo::ilauplo;

    #[test]
    fn known_characters() {
        assert_eq!(ilauplo('U'), 121);
        assert_eq!(ilauplo('L'), 122);
    }

    #[test]
    fn case_insensitive() {
        assert_eq!(ilauplo('u'), 121);
        assert_eq!(ilauplo('l'), 122);
    }

    #[test]
    fn unrecognised_character_is_negative() {
        assert_eq!(ilauplo('X'), -1);
    }
}
