//! The reference error message of `xerbla` and `xerbla_array`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! The reference `XERBLA` prints "`** On entry to NAME parameter number I had
//! an illegal value`" and stops the process. This crate reports bad arguments
//! through [`LapackError`](crate::error::LapackError) instead, so nothing here
//! prints or terminates; these functions only build the text the reference
//! would have printed, for callers that want identical diagnostics.
//!
//! # Arguments
//! - `srname`: The name of the routine that detected the error. Trailing
//!   blanks are ignored, as in the reference (`LEN_TRIM`).
//! - `info`: The position of the invalid argument, formatted like Fortran's
//!   `I2` (right-aligned in two columns; wider values are not truncated).
//!
//! `xerbla_array` takes the name as a byte buffer and reads at most 32 bytes
//! of it, mirroring the reference's `CHARACTER*32` copy.

/// Message the reference `XERBLA` writes for `srname` and `info`.
#[must_use]
pub fn xerbla(srname: &str, info: i32) -> String {
    format!(
        " ** On entry to {} parameter number {info:2} had an illegal value",
        srname.trim_end_matches(' ')
    )
}

/// Message the reference `XERBLA_ARRAY` forwards to `XERBLA`.
#[must_use]
pub fn xerbla_array(srname_array: &[u8], info: i32) -> String {
    let n = srname_array.len().min(32);
    let name = String::from_utf8_lossy(&srname_array[..n]);
    xerbla(&name, info)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_like_the_reference() {
        assert_eq!(
            xerbla("DGEMM ", 8),
            " ** On entry to DGEMM parameter number  8 had an illegal value"
        );
        assert_eq!(xerbla_array(b"SPOTRF", 12), xerbla("SPOTRF", 12));
    }
}
