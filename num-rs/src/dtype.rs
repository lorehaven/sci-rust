//! `numpy.dtype`: what an element type is called in NumPy.

use num_core::Complex;

/// A description of an element type: NumPy's `dtype`, reduced to what the Rust type already says.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DType {
    name: &'static str,
    kind: char,
    itemsize: usize,
}

impl DType {
    /// `dtype.name`: `float64`, `int32`, `bool`, ...
    #[must_use]
    pub const fn name(&self) -> &'static str {
        self.name
    }

    /// `dtype.kind`: `b` boolean, `i` signed integer, `u` unsigned integer, `f` float, `c` complex.
    #[must_use]
    pub const fn kind(&self) -> char {
        self.kind
    }

    /// `dtype.itemsize`: bytes per element.
    #[must_use]
    pub const fn itemsize(&self) -> usize {
        self.itemsize
    }
}

/// An element type that has a NumPy `dtype`.
pub trait HasDType {
    /// The `dtype` of this type.
    fn dtype() -> DType;
}

macro_rules! has_dtype {
    ($($t:ty => $name:literal, $kind:literal;)*) => {$(
        impl HasDType for $t {
            fn dtype() -> DType {
                DType { name: $name, kind: $kind, itemsize: std::mem::size_of::<$t>() }
            }
        }
    )*};
}

has_dtype! {
    bool => "bool", 'b';
    i8 => "int8", 'i'; i16 => "int16", 'i'; i32 => "int32", 'i'; i64 => "int64", 'i';
    u8 => "uint8", 'u'; u16 => "uint16", 'u'; u32 => "uint32", 'u'; u64 => "uint64", 'u';
    f32 => "float32", 'f'; f64 => "float64", 'f';
    Complex<f32> => "complex64", 'c'; Complex<f64> => "complex128", 'c';
}

#[cfg(target_pointer_width = "64")]
has_dtype! {
    isize => "int64", 'i';
    usize => "uint64", 'u';
}
