//! `numpy.dtypes`: the classes of the dtypes (`Float64DType`, `Int32DType`, ...) and the abstract ones (`NumberAbstractDType`,
//! ...). Each concrete class makes its [`DType`]; each abstract class says which dtypes belong to it.

use crate::dtype::{DType, DTypeClass, Dt, issubdtype};

macro_rules! concrete_dtypes {
    ($($(#[$doc:meta])* $name:ident => $dt:expr;)*) => {$(
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        pub struct $name;

        impl $name {
            /// `Class()`: the dtype.
            #[must_use]
            pub fn dtype() -> DType {
                DType::of($dt)
            }
        }
    )*};
}

concrete_dtypes! {
    /// `numpy.dtypes.BoolDType`.
    BoolDType => Dt::Bool;
    /// `numpy.dtypes.Int8DType`.
    Int8DType => Dt::Int8;
    /// `numpy.dtypes.ByteDType`: `int8`.
    ByteDType => Dt::Int8;
    /// `numpy.dtypes.UInt8DType`.
    UInt8DType => Dt::UInt8;
    /// `numpy.dtypes.UByteDType`: `uint8`.
    UByteDType => Dt::UInt8;
    /// `numpy.dtypes.Int16DType`.
    Int16DType => Dt::Int16;
    /// `numpy.dtypes.ShortDType`: `int16`.
    ShortDType => Dt::Int16;
    /// `numpy.dtypes.UInt16DType`.
    UInt16DType => Dt::UInt16;
    /// `numpy.dtypes.UShortDType`: `uint16`.
    UShortDType => Dt::UInt16;
    /// `numpy.dtypes.Int32DType`.
    Int32DType => Dt::Int32;
    /// `numpy.dtypes.IntDType`: `intc`, `int32`.
    IntDType => Dt::Int32;
    /// `numpy.dtypes.UInt32DType`.
    UInt32DType => Dt::UInt32;
    /// `numpy.dtypes.UIntDType`: `uintc`, `uint32`.
    UIntDType => Dt::UInt32;
    /// `numpy.dtypes.Int64DType`.
    Int64DType => Dt::Int64;
    /// `numpy.dtypes.LongDType`: `int64` on Linux.
    LongDType => Dt::Int64;
    /// `numpy.dtypes.LongLongDType`: `int64`.
    LongLongDType => Dt::Int64;
    /// `numpy.dtypes.UInt64DType`.
    UInt64DType => Dt::UInt64;
    /// `numpy.dtypes.ULongDType`: `uint64` on Linux.
    ULongDType => Dt::UInt64;
    /// `numpy.dtypes.ULongLongDType`: `uint64`.
    ULongLongDType => Dt::UInt64;
    /// `numpy.dtypes.Float16DType`.
    Float16DType => Dt::Float16;
    /// `numpy.dtypes.Float32DType`.
    Float32DType => Dt::Float32;
    /// `numpy.dtypes.Float64DType`.
    Float64DType => Dt::Float64;
    /// `numpy.dtypes.Complex64DType`.
    Complex64DType => Dt::Complex64;
    /// `numpy.dtypes.Complex128DType`.
    Complex128DType => Dt::Complex128;
}

macro_rules! abstract_dtypes {
    ($($(#[$doc:meta])* $name:ident => $class:expr;)*) => {$(
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        pub struct $name;

        impl $name {
            /// Whether the dtype belongs to this class (`issubdtype(dtype, class)`).
            #[must_use]
            pub fn contains(dtype: &DType) -> bool {
                issubdtype(dtype.dt(), $class)
            }
        }
    )*};
}

abstract_dtypes! {
    /// `numpy.dtypes.NumberAbstractDType`: integers, floats and complex numbers.
    NumberAbstractDType => DTypeClass::Number;
    /// `numpy.dtypes.IntegerAbstractDType`.
    IntegerAbstractDType => DTypeClass::Integer;
    /// `numpy.dtypes.SignedIntegerAbstractDType`.
    SignedIntegerAbstractDType => DTypeClass::SignedInteger;
    /// `numpy.dtypes.UnsignedIntegerAbstractDType`.
    UnsignedIntegerAbstractDType => DTypeClass::UnsignedInteger;
    /// `numpy.dtypes.InexactAbstractDType`: floats and complex numbers.
    InexactAbstractDType => DTypeClass::Inexact;
    /// `numpy.dtypes.FloatingAbstractDType`.
    FloatingAbstractDType => DTypeClass::Floating;
    /// `numpy.dtypes.ComplexFloatingAbstractDType`.
    ComplexFloatingAbstractDType => DTypeClass::ComplexFloating;
}

macro_rules! flexible_dtypes {
    ($($(#[$doc:meta])* $name:ident, $kind:literal, $label:literal;)*) => {$(
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        pub struct $name;

        impl $name {
            /// `dtype.kind`.
            pub const KIND: char = $kind;
            /// `dtype.name` of the class before any size or unit (`str`, `bytes`, `void`, `datetime64`, ...).
            pub const NAME: &'static str = $label;
        }
    )*};
}

flexible_dtypes! {
    /// `numpy.dtypes.StrDType`: fixed-width Unicode strings (`U`).
    StrDType, 'U', "str";
    /// `numpy.dtypes.BytesDType`: fixed-width byte strings (`S`).
    BytesDType, 'S', "bytes";
    /// `numpy.dtypes.VoidDType`: raw bytes or records (`V`).
    VoidDType, 'V', "void";
    /// `numpy.dtypes.StringDType`: variable-width UTF-8 strings (`T`); a Rust `String` per element.
    StringDType, 'T', "StringDType";
    /// `numpy.dtypes.DateTime64DType`: dates and times (`M`).
    DateTime64DType, 'M', "datetime64";
    /// `numpy.dtypes.TimeDelta64DType`: time spans (`m`).
    TimeDelta64DType, 'm', "timedelta64";
}
