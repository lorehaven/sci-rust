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

/// An element type with a byte representation (the machine's byte order): what `frombuffer`, `tobytes` and `byteswap` use.
pub trait Bytes: Sized {
    /// Bytes per element.
    const SIZE: usize;

    /// Bytes per part that a byte swap reverses (a complex number has two).
    const PART: usize = Self::SIZE;

    /// Appends the bytes of this value.
    fn write_bytes(&self, out: &mut Vec<u8>);

    /// The value in the first [`Bytes::SIZE`] bytes of `bytes`.
    fn read_bytes(bytes: &[u8]) -> Self;
}

macro_rules! bytes_of_number {
    ($($t:ty),*) => {$(
        impl Bytes for $t {
            const SIZE: usize = std::mem::size_of::<$t>();

            fn write_bytes(&self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_ne_bytes());
            }

            fn read_bytes(bytes: &[u8]) -> Self {
                let mut raw = [0_u8; std::mem::size_of::<$t>()];
                raw.copy_from_slice(&bytes[..Self::SIZE]);
                Self::from_ne_bytes(raw)
            }
        }
    )*};
}

bytes_of_number!(i8, i16, i32, i64, isize, u8, u16, u32, u64, usize, f32, f64);

impl Bytes for bool {
    const SIZE: usize = 1;

    fn write_bytes(&self, out: &mut Vec<u8>) {
        out.push(u8::from(*self));
    }

    fn read_bytes(bytes: &[u8]) -> Self {
        bytes[0] != 0
    }
}

macro_rules! bytes_of_complex {
    ($($t:ty),*) => {$(
        impl Bytes for Complex<$t> {
            const SIZE: usize = 2 * std::mem::size_of::<$t>();
            const PART: usize = std::mem::size_of::<$t>();

            fn write_bytes(&self, out: &mut Vec<u8>) {
                self.re.write_bytes(out);
                self.im.write_bytes(out);
            }

            fn read_bytes(bytes: &[u8]) -> Self {
                let half = std::mem::size_of::<$t>();
                Complex { re: <$t>::read_bytes(bytes), im: <$t>::read_bytes(&bytes[half..]) }
            }
        }
    )*};
}

bytes_of_complex!(f32, f64);

/// What NumPy's float functions make of an element type: floats keep their type, integers become floats (`float64` for 32
/// and 64 bit integers, `float32` for the smaller ones, where NumPy uses `float16` for 8 bit; there is no `f16` here).
///
/// `sin` of an `i32` array is an `f64` array, `sin` of an `f32` array an `f32` array: `sin<T: Promote>(&NdArray<T>) -> NdArray<T::Float>`.
pub trait Promote: Copy {
    /// The floating-point type the value becomes.
    type Float: num_core::Float;

    /// The value as that float.
    fn promote(self) -> Self::Float;
}

macro_rules! promote_to {
    ($f:ty: $($t:ty),*) => {$(
        impl Promote for $t {
            type Float = $f;

            fn promote(self) -> $f {
                self as $f
            }
        }
    )*};
}

promote_to!(f32: f32, i8, u8, i16, u16);
promote_to!(f64: f64, i32, u32, i64, u64, isize, usize);

impl Promote for bool {
    type Float = f32;

    fn promote(self) -> f32 {
        f32::from(u8::from(self))
    }
}
