//! CS decomposition of a partitioned orthogonal or unitary matrix: `orcsd`, `uncsd` and friends.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! The CS decomposition of a partitioned orthogonal (unitary) matrix and the bidiagonalization steps it needs: `orbdb1`..`orbdb6` (`unbdb1`..`unbdb6`), `orbdb` (`unbdb`), `bbcsd`, `orcsd2by1` (`uncsd2by1`) and `orcsd` (`uncsd`).
//!
//! # Arguments
//! As in the reference; character options are typed (`trans`: [`Trans`], `signs`: [`Signs`], the `job*` flags are `bool` for `'Y'`), and `work`'s length is `lwork`.
//!
//! # Errors
//! The dimension arguments and the length of `work`.
//!
//! # Returns
//! `bbcsd`, `orcsd`, `orcsd2by1` (and the complex forms): `Ok(info)`, positive when the iteration did not converge; the others `Ok(())`.

mod bbcsd;
mod bdb;
mod bdb1;
mod bdb2;
mod bdb3;
mod bdb4;
mod bdb5;
mod bdb6;
mod csd2by1;
mod csd_full;

pub use self::bbcsd::*;
pub use self::bdb::*;
pub use self::bdb1::*;
pub use self::bdb2::*;
pub use self::bdb3::*;
pub use self::bdb4::*;
pub use self::bdb5::*;
pub use self::bdb6::*;
pub use self::csd_full::*;
pub use self::csd2by1::*;
