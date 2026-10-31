//! Additive and multiplicative identities and the arithmetic bounds built on them.

use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Sub, SubAssign};

/// A type with an additive identity.
pub trait Zero: Sized + Add<Self, Output = Self> {
    /// The additive identity.
    #[must_use]
    fn zero() -> Self;

    /// Whether `self` equals the additive identity.
    fn is_zero(&self) -> bool;
}

/// A type with a multiplicative identity.
pub trait One: Sized + Mul<Self, Output = Self> {
    /// The multiplicative identity.
    #[must_use]
    fn one() -> Self;
}

/// The four arithmetic operations, closed over the type.
pub trait NumOps<Rhs = Self, Output = Self>:
    Add<Rhs, Output = Output>
    + Sub<Rhs, Output = Output>
    + Mul<Rhs, Output = Output>
    + Div<Rhs, Output = Output>
{
}

impl<T, Rhs, Output> NumOps<Rhs, Output> for T where
    T: Add<Rhs, Output = Output>
        + Sub<Rhs, Output = Output>
        + Mul<Rhs, Output = Output>
        + Div<Rhs, Output = Output>
{
}

/// The four compound assignment operations.
pub trait NumAssignOps<Rhs = Self>:
    AddAssign<Rhs> + SubAssign<Rhs> + MulAssign<Rhs> + DivAssign<Rhs>
{
}

impl<T, Rhs> NumAssignOps<Rhs> for T where
    T: AddAssign<Rhs> + SubAssign<Rhs> + MulAssign<Rhs> + DivAssign<Rhs>
{
}

/// A number: equality, both identities and the four operations.
///
/// Unlike `num_traits::Num` this has no remainder, which has no useful meaning
/// for the complex type.
pub trait Num: PartialEq + Zero + One + NumOps {}

impl<T> Num for T where T: PartialEq + Zero + One + NumOps {}

macro_rules! impl_identities {
    ($($t:ty => $zero:expr, $one:expr);* $(;)?) => {
        $(
            impl Zero for $t {
                #[inline]
                fn zero() -> Self {
                    $zero
                }
                #[inline]
                fn is_zero(&self) -> bool {
                    *self == $zero
                }
            }
            impl One for $t {
                #[inline]
                fn one() -> Self {
                    $one
                }
            }
        )*
    };
}

impl_identities!(
    u8 => 0, 1; u16 => 0, 1; u32 => 0, 1; u64 => 0, 1; u128 => 0, 1; usize => 0, 1;
    i8 => 0, 1; i16 => 0, 1; i32 => 0, 1; i64 => 0, 1; i128 => 0, 1; isize => 0, 1;
    f32 => 0.0, 1.0; f64 => 0.0, 1.0
);
