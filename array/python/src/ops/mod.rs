/// iterator operations implementation
pub mod iter;

/// meta operations implementation
pub mod meta;

/// operators implementation
pub mod operators;

/// zero and one implementations
pub mod zero_one;

/// prelude module
pub mod prelude {
    pub use super::iter::*;
    pub use super::meta::*;
    pub use super::operators::*;
    pub use super::zero_one;
}
