//! Elapsed-time clocks: `second` and `dsecnd`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `second` (single) and `dsecnd` (double) return a time in seconds whose
//! differences measure how long a section of code took; the absolute value
//! has no meaning. The reference bases them on the platform's CPU-time
//! intrinsic (`ETIME`/`CPU_TIME`), which the standard library does not expose.
//! Here the clock is the monotonic wall time since the first call in the
//! process, so differences are elapsed time, not CPU time.

#![allow(clippy::cast_possible_truncation)]

use std::sync::OnceLock;
use std::time::Instant;

fn elapsed() -> f64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64()
}

/// Single precision timer, in seconds.
#[must_use]
pub fn second() -> f32 {
    elapsed() as f32
}

/// Double precision timer, in seconds.
#[must_use]
pub fn dsecnd() -> f64 {
    elapsed()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_monotonic() {
        let (a, b) = (dsecnd(), dsecnd());
        assert!(b >= a);
        assert!(second() >= 0.0);
    }
}
