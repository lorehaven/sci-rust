//! `numpy.random`: bit generators (`PCG64`, `MT19937`), `SeedSequence`, `Generator` and the legacy `RandomState`.
//!
//! The streams are NumPy's, bit for bit: the same seed gives the same numbers as `numpy.random.default_rng(seed)`,
//! `numpy.random.Generator(MT19937(seed))` and `numpy.random.RandomState(seed)`.

mod bitgen;
mod bounded;
mod dist;
mod generator;
mod legacy;
mod ziggurat;

pub use bitgen::{BitGenerator, MT19937, PCG64, PCG64DXSM, Philox, SFC64, SeedSequence};
pub use generator::{CovMethod, Generator, RandomInt, default_rng};
pub use legacy::RandomState;
