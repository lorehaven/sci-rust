/// The `list` methods.
pub mod meta;

/// `+`, `*`, `+=`, `*=`.
pub mod operators;

/// Stable sorting with Python's rules.
pub mod sort;

/// Built-in functions that take a list: `len`, `sorted`, `min`, `sum`, `zip` ...
pub mod builtins;

/// The names a `use python_array::prelude::*` brings in.
pub mod prelude {
    pub use super::builtins::*;
    pub use super::operators::In;
}
