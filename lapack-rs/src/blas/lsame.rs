//! Case-insensitive comparison of two characters.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lsame` returns `true` when `ca` and `cb` are the same letter regardless of
//! case. It is how every BLAS and LAPACK routine tests an option argument, so
//! that callers may pass `'U'` or `'u'` interchangeably.
//!
//! # Arguments
//! - `ca`: The first character.
//! - `cb`: The second character.
//!
//! # Note
//! This function is part of the BLAS library.

/// Compares two characters ignoring case
///
/// The reference implementation branches on the character encoding, using
/// `ICHAR('Z')` to detect ASCII (90), EBCDIC (233) or CDC display code (218)
/// and folding case accordingly. Rust's `char` is always Unicode, so `'Z'` is
/// always 90 and only the ASCII branch can ever be taken; the other two are
/// unreachable here and are not reproduced.
///
/// Note that the fold is deliberately restricted to ASCII. The reference
/// shifts by 32 within `'a'..='z'` only, so characters outside that range --
/// including any non-ASCII letter with a case mapping -- compare literally,
/// and that behaviour is preserved.
#[must_use]
pub const fn lsame(ca: char, cb: char) -> bool {
    ca.eq_ignore_ascii_case(&cb)
}

#[cfg(test)]
mod tests {
    use super::lsame;

    #[test]
    fn identical_characters_match() {
        assert!(lsame('U', 'U'));
        assert!(lsame('*', '*'));
    }

    #[test]
    fn case_is_ignored_for_ascii_letters() {
        assert!(lsame('u', 'U'));
        assert!(lsame('U', 'u'));
        assert!(lsame('n', 'N'));
    }

    #[test]
    fn different_letters_do_not_match() {
        assert!(!lsame('U', 'L'));
        assert!(!lsame('n', 'T'));
    }

    /// Case folding must not reach beyond ASCII: the reference only shifts
    /// within 'a'..='z', so anything else compares literally.
    #[test]
    fn non_ascii_is_compared_literally() {
        assert!(!lsame('é', 'É'));
        assert!(lsame('é', 'é'));
    }

    #[test]
    fn digits_and_punctuation_compare_literally() {
        assert!(lsame('1', '1'));
        assert!(!lsame('1', '2'));
    }
}
