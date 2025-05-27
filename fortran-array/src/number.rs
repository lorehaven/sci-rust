use std::fmt::{Debug, Display};

/// A trait that extends functionality for numeric types.
///
/// The `Number` trait is a custom addition to the standard numeric traits,
/// combining the properties of being clonable (`Clone`) and copyable (`Copy`)
/// along with the numeric operations provided by `num_traits::Num`.
///
/// This trait can be implemented for any type that satisfies the following constraints:
/// - The type must implement the `Clone` trait, allowing its values to be cloned.
/// - The type must implement the `Copy` trait, meaning its values can be duplicated
///   without requiring explicit memory management.
/// - The type must implement the `num_traits::Num` trait, which includes basic
///   numeric functionality such as addition, subtraction, multiplication, division,
///   and zero/one constants.
///
/// # Purpose
///
/// The `Number` trait provides a convenient way to abstract over numeric types
/// that are lightweight to copy and clone. By using this trait, developers can
/// write generic code that works seamlessly with all numeric types satisfying
/// these constraints.
pub trait Number: Clone + Copy + Display + Debug + num_traits::Num + num::cast::NumCast {}
impl<T> Number for T where T: Clone + Copy + Display + Debug + num_traits::Num + num::cast::NumCast {}
