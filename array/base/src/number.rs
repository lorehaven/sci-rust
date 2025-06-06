/// A trait that extends the functionality for numeric types.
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
pub trait Number: Clone + Copy
+ std::fmt::Display + std::fmt::Debug
+ num_traits::Num + num_traits::NumOps + num_traits::NumAssignOps
+ num::cast::NumCast {}

impl<T> Number for T where T: Clone + Copy
+ std::fmt::Display + std::fmt::Debug
+ num_traits::Num + num_traits::NumOps + num_traits::NumAssignOps
+ num::cast::NumCast {}

/// A trait that extends the functionality for numeric types for array indexing.
pub trait Indexable: Number + PartialEq + PartialOrd {
    
    /// convert index value to usize
    fn to_usize(self) -> usize;
    
    /// convert index value to isize
    fn to_isize(self) -> isize;

    /// convert index value to indexable
    fn from_value<T: Number>(value: T) -> Self
    where
        Self: From<T>,
    {
        value.into()
    }
}

/// Macro to implement Indexable trait for numeric types
macro_rules! impl_indexable {
    ($($t:ty),*) => {
        $(
            impl Indexable for $t {
                #[allow(clippy::cast_sign_loss)]
                #[allow(clippy::cast_possible_truncation)]
                fn to_usize(self) -> usize {
                    self as usize
                }
                
                #[allow(clippy::cast_sign_loss)]
                #[allow(clippy::cast_possible_truncation)]
                #[allow(clippy::cast_possible_wrap)]
                fn to_isize(self) -> isize {
                    self as isize
                }
            }
        )*
    };
}

impl_indexable!(
    u8, u16, u32, u64, u128, usize,
    i8, i16, i32, i64, i128, isize
);
