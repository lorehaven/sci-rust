//! Result types of operations on two element types: `numpy.result_type`.
//!
//! `i32 + f64` is an `f64` array, `u8 * i8` an `i16` array, as in NumPy. The table is `np.result_type` for every pair of
//! different types (`isize` and `usize` count as `int64` and `uint64`); two values of one type give that type, for any
//! type. `tests/golden/generate.py` checks the table against the NumPy it runs with.

/// A value converted to another number type with `as` (`true` is 1).
pub trait Cast<R>: Copy {
    /// `self as R`.
    fn cast(self) -> R;
}

macro_rules! cast_to {
    ($t:ty => $($r:ty),*) => {$(
        impl Cast<$r> for $t {
            fn cast(self) -> $r {
                self as $r
            }
        }
    )*};
}

macro_rules! cast_from_numbers {
    ($($t:ty),*) => {$(
        cast_to!($t => i8, i16, i32, i64, isize, u8, u16, u32, u64, usize, f32, f64);
    )*};
}

cast_from_numbers!(i8, i16, i32, i64, isize, u8, u16, u32, u64, usize, f32, f64);
cast_to!(bool => i8, i16, i32, i64, isize, u8, u16, u32, u64, usize);

impl Cast<f32> for bool {
    fn cast(self) -> f32 {
        f32::from(u8::from(self))
    }
}

impl Cast<f64> for bool {
    fn cast(self) -> f64 {
        f64::from(u8::from(self))
    }
}

/// The type an operation on a `Self` and a `U` has: `numpy.result_type(self, U)`.
pub trait ResultType<U>: Copy {
    /// The common type.
    type Out: Copy;

    /// The left operand as the common type.
    fn left(self) -> Self::Out;

    /// The right operand as the common type.
    fn right(other: U) -> Self::Out;
}

impl<T: Copy> ResultType<T> for T {
    type Out = T;

    fn left(self) -> T {
        self
    }

    fn right(other: T) -> T {
        other
    }
}

macro_rules! result_types {
    ($($a:ty, $b:ty => $r:ty;)*) => {$(
        impl ResultType<$b> for $a {
            type Out = $r;

            fn left(self) -> $r {
                Cast::<$r>::cast(self)
            }

            fn right(other: $b) -> $r {
                Cast::<$r>::cast(other)
            }
        }
    )*};
}

result_types! {
    bool, i8 => i8;
    bool, i16 => i16;
    bool, i32 => i32;
    bool, i64 => i64;
    bool, isize => i64;
    bool, u8 => u8;
    bool, u16 => u16;
    bool, u32 => u32;
    bool, u64 => u64;
    bool, usize => u64;
    bool, f32 => f32;
    bool, f64 => f64;
    i8, bool => i8;
    i8, i16 => i16;
    i8, i32 => i32;
    i8, i64 => i64;
    i8, isize => i64;
    i8, u8 => i16;
    i8, u16 => i32;
    i8, u32 => i64;
    i8, u64 => f64;
    i8, usize => f64;
    i8, f32 => f32;
    i8, f64 => f64;
    i16, bool => i16;
    i16, i8 => i16;
    i16, i32 => i32;
    i16, i64 => i64;
    i16, isize => i64;
    i16, u8 => i16;
    i16, u16 => i32;
    i16, u32 => i64;
    i16, u64 => f64;
    i16, usize => f64;
    i16, f32 => f32;
    i16, f64 => f64;
    i32, bool => i32;
    i32, i8 => i32;
    i32, i16 => i32;
    i32, i64 => i64;
    i32, isize => i64;
    i32, u8 => i32;
    i32, u16 => i32;
    i32, u32 => i64;
    i32, u64 => f64;
    i32, usize => f64;
    i32, f32 => f64;
    i32, f64 => f64;
    i64, bool => i64;
    i64, i8 => i64;
    i64, i16 => i64;
    i64, i32 => i64;
    i64, isize => i64;
    i64, u8 => i64;
    i64, u16 => i64;
    i64, u32 => i64;
    i64, u64 => f64;
    i64, usize => f64;
    i64, f32 => f64;
    i64, f64 => f64;
    isize, bool => i64;
    isize, i8 => i64;
    isize, i16 => i64;
    isize, i32 => i64;
    isize, i64 => i64;
    isize, u8 => i64;
    isize, u16 => i64;
    isize, u32 => i64;
    isize, u64 => f64;
    isize, usize => f64;
    isize, f32 => f64;
    isize, f64 => f64;
    u8, bool => u8;
    u8, i8 => i16;
    u8, i16 => i16;
    u8, i32 => i32;
    u8, i64 => i64;
    u8, isize => i64;
    u8, u16 => u16;
    u8, u32 => u32;
    u8, u64 => u64;
    u8, usize => u64;
    u8, f32 => f32;
    u8, f64 => f64;
    u16, bool => u16;
    u16, i8 => i32;
    u16, i16 => i32;
    u16, i32 => i32;
    u16, i64 => i64;
    u16, isize => i64;
    u16, u8 => u16;
    u16, u32 => u32;
    u16, u64 => u64;
    u16, usize => u64;
    u16, f32 => f32;
    u16, f64 => f64;
    u32, bool => u32;
    u32, i8 => i64;
    u32, i16 => i64;
    u32, i32 => i64;
    u32, i64 => i64;
    u32, isize => i64;
    u32, u8 => u32;
    u32, u16 => u32;
    u32, u64 => u64;
    u32, usize => u64;
    u32, f32 => f64;
    u32, f64 => f64;
    u64, bool => u64;
    u64, i8 => f64;
    u64, i16 => f64;
    u64, i32 => f64;
    u64, i64 => f64;
    u64, isize => f64;
    u64, u8 => u64;
    u64, u16 => u64;
    u64, u32 => u64;
    u64, usize => u64;
    u64, f32 => f64;
    u64, f64 => f64;
    usize, bool => u64;
    usize, i8 => f64;
    usize, i16 => f64;
    usize, i32 => f64;
    usize, i64 => f64;
    usize, isize => f64;
    usize, u8 => u64;
    usize, u16 => u64;
    usize, u32 => u64;
    usize, u64 => u64;
    usize, f32 => f64;
    usize, f64 => f64;
    f32, bool => f32;
    f32, i8 => f32;
    f32, i16 => f32;
    f32, i32 => f64;
    f32, i64 => f64;
    f32, isize => f64;
    f32, u8 => f32;
    f32, u16 => f32;
    f32, u32 => f64;
    f32, u64 => f64;
    f32, usize => f64;
    f32, f64 => f64;
    f64, bool => f64;
    f64, i8 => f64;
    f64, i16 => f64;
    f64, i32 => f64;
    f64, i64 => f64;
    f64, isize => f64;
    f64, u8 => f64;
    f64, u16 => f64;
    f64, u32 => f64;
    f64, u64 => f64;
    f64, usize => f64;
    f64, f32 => f64;
}

/// Arithmetic as NumPy does it: integers wrap around instead of overflowing.
pub trait Arith: Copy {
    /// `self + other`.
    fn add_(self, other: Self) -> Self;
    /// `self - other`.
    fn sub_(self, other: Self) -> Self;
    /// `self * other`.
    fn mul_(self, other: Self) -> Self;
    /// `-self`.
    fn neg_(self) -> Self;
    /// The complex conjugate; the value itself for a real type.
    #[must_use]
    fn conj_(self) -> Self {
        self
    }
}

macro_rules! arith_int {
    ($($t:ty),*) => {$(impl Arith for $t {
        fn add_(self, o: Self) -> Self { self.wrapping_add(o) }
        fn sub_(self, o: Self) -> Self { self.wrapping_sub(o) }
        fn mul_(self, o: Self) -> Self { self.wrapping_mul(o) }
        fn neg_(self) -> Self { self.wrapping_neg() }
    })*};
}
macro_rules! arith_float {
    ($($t:ty),*) => {$(impl Arith for $t {
        fn add_(self, o: Self) -> Self { self + o }
        fn sub_(self, o: Self) -> Self { self - o }
        fn mul_(self, o: Self) -> Self { self * o }
        fn neg_(self) -> Self { -self }
    })*};
}
arith_int!(i8, i16, i32, i64, isize, u8, u16, u32, u64, usize);
arith_float!(f32, f64);

impl<T: num_core::Float> Arith for num_core::Complex<T> {
    fn add_(self, o: Self) -> Self {
        self + o
    }
    fn sub_(self, o: Self) -> Self {
        self - o
    }
    fn mul_(self, o: Self) -> Self {
        self * o
    }
    fn neg_(self) -> Self {
        -self
    }
    fn conj_(self) -> Self {
        Self::new(self.re, -self.im)
    }
}

/// Division as NumPy's `/` does it: integers are divided as floats.
pub trait TrueDiv: Copy {
    /// The quotient's type.
    type Out: Copy;

    /// `self / other`.
    fn true_div(self, other: Self) -> Self::Out;
}

macro_rules! truediv_int {
    ($($t:ty),*) => {$(impl TrueDiv for $t {
        type Out = <$t as crate::dtype::Promote>::Float;
        fn true_div(self, o: Self) -> Self::Out {
            crate::dtype::Promote::promote(self) / crate::dtype::Promote::promote(o)
        }
    })*};
}
macro_rules! truediv_float {
    ($($t:ty),*) => {$(impl TrueDiv for $t {
        type Out = $t;
        fn true_div(self, o: Self) -> $t { self / o }
    })*};
}
truediv_int!(i8, i16, i32, i64, isize, u8, u16, u32, u64, usize);
truediv_float!(f32, f64);

impl<T: num_core::Float> TrueDiv for num_core::Complex<T> {
    type Out = Self;

    fn true_div(self, o: Self) -> Self {
        self / o
    }
}

/// Element types the product kernels work on: closed under NumPy's arithmetic, with a zero, and safe to share between the
/// threads that split a large product.
pub trait Number: Arith + num_core::Zero + Send + Sync {}

impl<T: Arith + num_core::Zero + Send + Sync> Number for T {}
