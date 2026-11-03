//! `numpy.dtype` and the routines about dtypes (`promote_types`, `can_cast`, `result_type`, `finfo`, `iinfo`, ...).

use num_core::Complex;

use crate::error::{NumError, Result};

/// The numeric element types NumPy has (`float16` is only a name here: there is no half-precision arithmetic).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dt {
    /// `bool`
    Bool,
    /// `int8`
    Int8,
    /// `int16`
    Int16,
    /// `int32`
    Int32,
    /// `int64`
    Int64,
    /// `uint8`
    UInt8,
    /// `uint16`
    UInt16,
    /// `uint32`
    UInt32,
    /// `uint64`
    UInt64,
    /// `float16`
    Float16,
    /// `float32`
    Float32,
    /// `float64`
    Float64,
    /// `complex64`
    Complex64,
    /// `complex128`
    Complex128,
}

/// All of them, in the order of NumPy's promotion tables.
pub const ALL_DTYPES: [Dt; 14] = [
    Dt::Bool,
    Dt::Int8,
    Dt::Int16,
    Dt::Int32,
    Dt::Int64,
    Dt::UInt8,
    Dt::UInt16,
    Dt::UInt32,
    Dt::UInt64,
    Dt::Float16,
    Dt::Float32,
    Dt::Float64,
    Dt::Complex64,
    Dt::Complex128,
];

impl Dt {
    const fn index(self) -> usize {
        self as usize
    }
}

/// A description of an element type: NumPy's `dtype`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DType {
    dt: Dt,
}

impl DType {
    /// The dtype of this element type.
    #[must_use]
    pub const fn of(dt: Dt) -> Self {
        Self { dt }
    }

    /// The element type.
    #[must_use]
    pub const fn dt(&self) -> Dt {
        self.dt
    }

    /// `numpy.dtype(name)` for a name (`"float64"`, `"int32"`, `"bool"`) or a character code (`"d"`, `"i"`, `"?"`).
    ///
    /// # Errors
    /// `TypeError` for a name that is not a number type.
    pub fn from_name(name: &str) -> Result<Self> {
        let by_name = ALL_DTYPES.iter().find(|d| Self::of(**d).name() == name);
        let by_char = || {
            ALL_DTYPES
                .iter()
                .find(|d| Self::of(**d).char().to_string() == name)
        };
        let alias = match name {
            "float" | "double" => Some(Dt::Float64),
            "int" | "long" | "intp" | "int_" => Some(Dt::Int64),
            "uint" | "uintp" | "ulong" => Some(Dt::UInt64),
            "complex" | "cdouble" => Some(Dt::Complex128),
            "single" => Some(Dt::Float32),
            "half" => Some(Dt::Float16),
            "csingle" => Some(Dt::Complex64),
            "bool_" => Some(Dt::Bool),
            "q" => Some(Dt::Int64),
            "Q" => Some(Dt::UInt64),
            _ => None,
        };
        by_name
            .copied()
            .or_else(|| by_char().copied())
            .or(alias)
            .map(Self::of)
            .ok_or_else(|| {
                NumError::new(
                    crate::error::ErrorKind::Type,
                    format!("data type '{name}' not understood"),
                )
            })
    }

    /// `dtype.name`: `float64`, `int32`, `bool`, ...
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self.dt {
            Dt::Bool => "bool",
            Dt::Int8 => "int8",
            Dt::Int16 => "int16",
            Dt::Int32 => "int32",
            Dt::Int64 => "int64",
            Dt::UInt8 => "uint8",
            Dt::UInt16 => "uint16",
            Dt::UInt32 => "uint32",
            Dt::UInt64 => "uint64",
            Dt::Float16 => "float16",
            Dt::Float32 => "float32",
            Dt::Float64 => "float64",
            Dt::Complex64 => "complex64",
            Dt::Complex128 => "complex128",
        }
    }

    /// `dtype.kind`: `b` boolean, `i` signed integer, `u` unsigned integer, `f` float, `c` complex.
    #[must_use]
    pub const fn kind(&self) -> char {
        match self.dt {
            Dt::Bool => 'b',
            Dt::Int8 | Dt::Int16 | Dt::Int32 | Dt::Int64 => 'i',
            Dt::UInt8 | Dt::UInt16 | Dt::UInt32 | Dt::UInt64 => 'u',
            Dt::Float16 | Dt::Float32 | Dt::Float64 => 'f',
            Dt::Complex64 | Dt::Complex128 => 'c',
        }
    }

    /// `dtype.itemsize`: bytes per element.
    #[must_use]
    pub const fn itemsize(&self) -> usize {
        match self.dt {
            Dt::Bool | Dt::Int8 | Dt::UInt8 => 1,
            Dt::Int16 | Dt::UInt16 | Dt::Float16 => 2,
            Dt::Int32 | Dt::UInt32 | Dt::Float32 => 4,
            Dt::Int64 | Dt::UInt64 | Dt::Float64 | Dt::Complex64 => 8,
            Dt::Complex128 => 16,
        }
    }

    /// `dtype.char`: the type code (`d` for `float64`, `l` for `int64`).
    #[must_use]
    pub const fn char(&self) -> char {
        match self.dt {
            Dt::Bool => '?',
            Dt::Int8 => 'b',
            Dt::UInt8 => 'B',
            Dt::Int16 => 'h',
            Dt::UInt16 => 'H',
            Dt::Int32 => 'i',
            Dt::UInt32 => 'I',
            Dt::Int64 => 'l',
            Dt::UInt64 => 'L',
            Dt::Float16 => 'e',
            Dt::Float32 => 'f',
            Dt::Float64 => 'd',
            Dt::Complex64 => 'F',
            Dt::Complex128 => 'D',
        }
    }

    /// `dtype.num`: NumPy's type number.
    #[must_use]
    pub const fn num(&self) -> u8 {
        match self.dt {
            Dt::Bool => 0,
            Dt::Int8 => 1,
            Dt::UInt8 => 2,
            Dt::Int16 => 3,
            Dt::UInt16 => 4,
            Dt::Int32 => 5,
            Dt::UInt32 => 6,
            Dt::Int64 => 7,
            Dt::UInt64 => 8,
            Dt::Float16 => 23,
            Dt::Float32 => 11,
            Dt::Float64 => 12,
            Dt::Complex64 => 14,
            Dt::Complex128 => 15,
        }
    }

    /// `dtype.byteorder`: `|` for one byte, `=` otherwise (native).
    #[must_use]
    pub const fn byteorder(&self) -> char {
        if self.itemsize() == 1 { '|' } else { '=' }
    }

    /// `dtype.str`: the array-protocol string, `<f8`, `|b1`.
    #[must_use]
    pub fn str(&self) -> String {
        let order = if self.itemsize() == 1 {
            '|'
        } else if cfg!(target_endian = "little") {
            '<'
        } else {
            '>'
        };
        let kind = if self.dt == Dt::Bool {
            'b'
        } else {
            self.kind()
        };
        format!("{order}{kind}{}", self.itemsize())
    }

    /// `dtype.alignment`: the alignment in bytes.
    #[must_use]
    pub const fn alignment(&self) -> usize {
        match self.dt {
            Dt::Complex64 => 4,
            Dt::Complex128 => 8,
            _ => self.itemsize(),
        }
    }

    /// `dtype.isnative`.
    #[must_use]
    pub const fn isnative(&self) -> bool {
        true
    }

    /// `dtype.isbuiltin`: 1 for NumPy's own types.
    #[must_use]
    pub const fn isbuiltin(&self) -> u8 {
        1
    }

    /// `dtype.hasobject`.
    #[must_use]
    pub const fn hasobject(&self) -> bool {
        false
    }

    /// `dtype.flags`.
    #[must_use]
    pub const fn flags(&self) -> u8 {
        0
    }

    /// `dtype.shape`: always empty (no sub-array).
    #[must_use]
    pub const fn shape(&self) -> &'static [usize] {
        &[]
    }

    /// `dtype.names`: `None` (not a structured type).
    #[must_use]
    pub const fn names(&self) -> Option<&'static [&'static str]> {
        None
    }

    /// `dtype.fields`: `None`.
    #[must_use]
    pub const fn fields(&self) -> Option<()> {
        None
    }

    /// `dtype.subdtype`: `None`.
    #[must_use]
    pub const fn subdtype(&self) -> Option<(Self, &'static [usize])> {
        None
    }

    /// `dtype.metadata`: `None`.
    #[must_use]
    pub const fn metadata(&self) -> Option<()> {
        None
    }

    /// `dtype.base`: itself.
    #[must_use]
    pub const fn base(&self) -> Self {
        *self
    }

    /// `dtype.descr`: `[("", "<f8")]`.
    #[must_use]
    pub fn descr(&self) -> Vec<(String, String)> {
        vec![(String::new(), self.str())]
    }

    /// `dtype.type`: the name of the scalar type, `numpy.float64`.
    #[must_use]
    pub fn type_name(&self) -> String {
        format!(
            "numpy.{}",
            if self.dt == Dt::Bool {
                "bool"
            } else {
                self.name()
            }
        )
    }

    /// `dtype.newbyteorder()`: the same type in the native order (the only one here).
    #[must_use]
    pub const fn newbyteorder(&self) -> Self {
        *self
    }

    /// Whether the type is complex.
    #[must_use]
    pub const fn is_complex(&self) -> bool {
        self.kind() == 'c'
    }
}

/// `numpy.promote_types(type1, type2)`: the smallest type both can be safely converted to.
#[must_use]
pub fn promote_types(type1: Dt, type2: Dt) -> Dt {
    const PROMOTE: [[usize; 14]; 14] = [
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
        [1, 1, 2, 3, 4, 2, 3, 4, 11, 9, 10, 11, 12, 13],
        [2, 2, 2, 3, 4, 2, 3, 4, 11, 10, 10, 11, 12, 13],
        [3, 3, 3, 3, 4, 3, 3, 4, 11, 11, 11, 11, 13, 13],
        [4, 4, 4, 4, 4, 4, 4, 4, 11, 11, 11, 11, 13, 13],
        [5, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
        [6, 3, 3, 3, 4, 6, 6, 7, 8, 10, 10, 11, 12, 13],
        [7, 4, 4, 4, 4, 7, 7, 7, 8, 11, 11, 11, 13, 13],
        [8, 11, 11, 11, 11, 8, 8, 8, 8, 11, 11, 11, 13, 13],
        [9, 9, 10, 11, 11, 9, 10, 11, 11, 9, 10, 11, 12, 13],
        [10, 10, 10, 11, 11, 10, 10, 11, 11, 10, 10, 11, 12, 13],
        [11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 13, 13],
        [12, 12, 12, 13, 13, 12, 12, 13, 13, 12, 12, 13, 12, 13],
        [13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13],
    ];
    ALL_DTYPES[PROMOTE[type1.index()][type2.index()]]
}

/// How much conversion [`can_cast`] allows (`casting=` in NumPy).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Casting {
    /// Only the same type.
    No,
    /// Only the same type (byte order may differ in NumPy).
    Equiv,
    /// Only conversions that lose nothing.
    Safe,
    /// Safe conversions and those within a kind (`float64` to `float32`).
    SameKind,
    /// Anything.
    Unsafe,
}

impl PartialOrd for DType {
    /// `dtype1 < dtype2` and the others: `a <= b` when every value of `a` can be safely cast to `b` (`numpy.can_cast`).
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        if self == other {
            Some(std::cmp::Ordering::Equal)
        } else if can_cast(self.dt, other.dt, Casting::Safe) {
            Some(std::cmp::Ordering::Less)
        } else if can_cast(other.dt, self.dt, Casting::Safe) {
            Some(std::cmp::Ordering::Greater)
        } else {
            None
        }
    }
}

/// `numpy.can_cast(from_, to, casting)`.
#[must_use]
pub fn can_cast(from: Dt, to: Dt, casting: Casting) -> bool {
    const NO: [u16; 14] = [
        1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192,
    ];
    const SAFE: [u16; 14] = [
        16383, 15902, 15388, 10264, 10256, 16380, 15832, 10640, 10496, 15872, 15360, 10240, 12288,
        8192,
    ];
    const SAME_KIND: [u16; 14] = [
        16383, 15902, 15902, 15902, 15902, 16382, 16382, 16382, 16382, 15872, 15872, 15872, 12288,
        12288,
    ];
    let table = match casting {
        Casting::No | Casting::Equiv => &NO,
        Casting::Safe => &SAFE,
        Casting::SameKind => &SAME_KIND,
        Casting::Unsafe => return true,
    };
    table[from.index()] >> to.index() & 1 == 1
}

/// An argument of [`result_type`]: an array's dtype, or a Python scalar (which adapts to the types it is combined with).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResultArg {
    /// A type of definite width.
    Dtype(Dt),
    /// A Python `int`.
    PyInt,
    /// A Python `float`.
    PyFloat,
    /// A Python `complex`.
    PyComplex,
}

/// `numpy.result_type(*arrays_and_dtypes)`.
///
/// # Errors
/// `ValueError` for no arguments.
pub fn result_type(args: &[ResultArg]) -> Result<Dt> {
    if args.is_empty() {
        return Err(NumError::value("at least one array or dtype is required"));
    }
    let strong = args
        .iter()
        .filter_map(|a| {
            if let ResultArg::Dtype(d) = a {
                Some(*d)
            } else {
                None
            }
        })
        .reduce(promote_types);
    let weak_kind = args.iter().fold(0, |k, a| match a {
        ResultArg::PyInt => k.max(1),
        ResultArg::PyFloat => k.max(2),
        ResultArg::PyComplex => k.max(3),
        ResultArg::Dtype(_) => k,
    });
    let Some(base) = strong else {
        return Ok(match weak_kind {
            1 => Dt::Int64,
            2 => Dt::Float64,
            _ => Dt::Complex128,
        });
    };
    let kind = DType::of(base).kind();
    Ok(match (weak_kind, kind) {
        (0, _) | (1, 'i' | 'u' | 'f' | 'c') | (2, 'f' | 'c') | (3, 'c') => base,
        (1, _) => Dt::Int64,
        (2, _) => Dt::Float64,
        (3, 'f') => match base {
            Dt::Float64 => Dt::Complex128,
            _ => Dt::Complex64,
        },
        _ => Dt::Complex128,
    })
}

/// A scalar value for [`min_scalar_type`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ScalarValue {
    /// A boolean.
    Bool,
    /// An integer.
    Int(i128),
    /// A float.
    Float(f64),
    /// A complex number (real and imaginary part).
    Complex(f64, f64),
}

/// `numpy.min_scalar_type(a)`: the smallest type that holds the value (`None` for an integer beyond `uint64`).
#[must_use]
pub fn min_scalar_type(a: ScalarValue) -> Option<Dt> {
    match a {
        ScalarValue::Bool => Some(min_scalar_type_bool()),
        ScalarValue::Int(v) => min_scalar_type_int(v),
        ScalarValue::Float(v) => Some(min_scalar_type_float(v)),
        ScalarValue::Complex(re, im) => Some(min_scalar_type_complex(re, im)),
    }
}

/// `numpy.min_scalar_type(a)` for an integer.
#[must_use]
pub fn min_scalar_type_int(value: i128) -> Option<Dt> {
    if value >= 0 {
        Some(match value {
            0..=255 => Dt::UInt8,
            256..=65_535 => Dt::UInt16,
            65_536..=4_294_967_295 => Dt::UInt32,
            4_294_967_296..=18_446_744_073_709_551_615 => Dt::UInt64,
            _ => return None,
        })
    } else {
        Some(match value {
            -128.. => Dt::Int8,
            -32_768.. => Dt::Int16,
            -2_147_483_648.. => Dt::Int32,
            -9_223_372_036_854_775_808.. => Dt::Int64,
            _ => return None,
        })
    }
}

/// `numpy.min_scalar_type(a)` for a boolean.
#[must_use]
pub const fn min_scalar_type_bool() -> Dt {
    Dt::Bool
}

/// `numpy.min_scalar_type(a)` for a float: `float16` below 65000, `float32` below 3.4e38, else `float64` (infinities and NaN
/// fit `float16`).
#[must_use]
pub fn min_scalar_type_float(value: f64) -> Dt {
    let a = value.abs();
    if !a.is_finite() || a < 65_000.0 {
        Dt::Float16
    } else if a < 3.4e38 {
        Dt::Float32
    } else {
        Dt::Float64
    }
}

/// `numpy.min_scalar_type(a)` for a complex number.
#[must_use]
pub fn min_scalar_type_complex(re: f64, im: f64) -> Dt {
    let widest = re.abs().max(im.abs());
    if widest.is_finite() && widest >= 3.4e38 {
        Dt::Complex128
    } else {
        Dt::Complex64
    }
}

/// Classes of types, for [`issubdtype`] (`numpy.generic`, `numpy.number`, `numpy.floating`, ...).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DTypeClass {
    /// One type.
    Concrete(Dt),
    /// `numpy.generic`: any.
    Generic,
    /// `numpy.number`: integers, floats and complex numbers.
    Number,
    /// `numpy.integer`.
    Integer,
    /// `numpy.signedinteger`.
    SignedInteger,
    /// `numpy.unsignedinteger`.
    UnsignedInteger,
    /// `numpy.inexact`: floats and complex numbers.
    Inexact,
    /// `numpy.floating`.
    Floating,
    /// `numpy.complexfloating`.
    ComplexFloating,
}

/// `numpy.issubdtype(arg1, arg2)`.
#[must_use]
pub fn issubdtype(arg1: Dt, arg2: DTypeClass) -> bool {
    let kind = DType::of(arg1).kind();
    match arg2 {
        DTypeClass::Concrete(d) => arg1 == d,
        DTypeClass::Generic => true,
        DTypeClass::Number => kind != 'b',
        DTypeClass::Integer => matches!(kind, 'i' | 'u'),
        DTypeClass::SignedInteger => kind == 'i',
        DTypeClass::UnsignedInteger => kind == 'u',
        DTypeClass::Inexact => matches!(kind, 'f' | 'c'),
        DTypeClass::Floating => kind == 'f',
        DTypeClass::ComplexFloating => kind == 'c',
    }
}

/// The kinds `numpy.isdtype` knows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IsDtypeKind {
    /// `'bool'`.
    Bool,
    /// `'signed integer'`.
    SignedInteger,
    /// `'unsigned integer'`.
    UnsignedInteger,
    /// `'integral'`.
    Integral,
    /// `'real floating'`.
    RealFloating,
    /// `'complex floating'`.
    ComplexFloating,
    /// `'numeric'`.
    Numeric,
    /// This type.
    Dtype(Dt),
}

/// `numpy.isdtype(dtype, kind)`.
#[must_use]
pub fn isdtype(dtype: Dt, kind: IsDtypeKind) -> bool {
    let k = DType::of(dtype).kind();
    match kind {
        IsDtypeKind::Bool => k == 'b',
        IsDtypeKind::SignedInteger => k == 'i',
        IsDtypeKind::UnsignedInteger => k == 'u',
        IsDtypeKind::Integral => matches!(k, 'i' | 'u'),
        IsDtypeKind::RealFloating => k == 'f',
        IsDtypeKind::ComplexFloating => k == 'c',
        IsDtypeKind::Numeric => k != 'b',
        IsDtypeKind::Dtype(d) => d == dtype,
    }
}

/// `numpy.common_type(*arrays)`: the floating-point type that all of these arrays' types fit in (integers count as
/// `float64`).
///
/// # Errors
/// `TypeError` for a boolean array.
pub fn common_type(dtypes: &[Dt]) -> Result<Dt> {
    let (mut complex, mut precision) = (false, 0);
    for &d in dtypes {
        let k = DType::of(d).kind();
        let p = match d {
            Dt::Float16 => 0,
            Dt::Float32 | Dt::Complex64 => 1,
            Dt::Float64 | Dt::Complex128 => 2,
            _ if matches!(k, 'i' | 'u') => 2,
            _ => {
                return Err(NumError::new(
                    crate::error::ErrorKind::Type,
                    "can't get common type for non-numeric array",
                ));
            }
        };
        complex |= k == 'c';
        precision = precision.max(p);
    }
    Ok(match (complex, precision) {
        (false, 0) => Dt::Float16,
        (false, 1) => Dt::Float32,
        (false, _) => Dt::Float64,
        (true, 0 | 1) => Dt::Complex64,
        (true, _) => Dt::Complex128,
    })
}

/// `numpy.mintypecode(typechars, typeset, default)`: the type code in `typeset` that all of `typechars` fit in (the one
/// that comes first in the order of size, `GDFgdfQqLlIiHhBb?`).
#[must_use]
pub fn mintypecode(typechars: &str, typeset: &str, default: char) -> char {
    const BY_SIZE: &str = "GDFgdfQqLlIiHhBb?";
    let present: Vec<char> = typechars.chars().filter(|c| typeset.contains(*c)).collect();
    if present.is_empty() {
        return default;
    }
    if present.contains(&'F') && present.contains(&'d') {
        return 'D';
    }
    present
        .into_iter()
        .min_by_key(|&c| BY_SIZE.chars().position(|t| t == c).unwrap_or(usize::MAX))
        .unwrap_or(default)
}

/// `numpy.typename(char)`: a description of a type code.
#[must_use]
pub fn typename(code: char) -> Option<&'static str> {
    Some(match code {
        '?' => "bool",
        'b' => "signed char",
        'B' => "unsigned char",
        'h' => "short",
        'H' => "unsigned short",
        'i' => "integer",
        'I' => "unsigned integer",
        'l' => "long integer",
        'L' => "unsigned long integer",
        'q' => "long long integer",
        'Q' => "unsigned long long integer",
        'f' => "single precision",
        'd' => "double precision",
        'g' => "long precision",
        'F' => "complex single precision",
        'D' => "complex double precision",
        'G' => "complex long double precision",
        'S' => "string",
        'U' => "unicode",
        'V' => "void",
        'O' => "object",
        _ => return None,
    })
}

/// `numpy.finfo(dtype)`: the numerical properties of a floating-point type (a complex type gives those of its parts).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Finfo {
    /// The floating-point type described.
    pub dtype: Dt,
    /// Bits in the type.
    pub bits: u32,
    /// The distance from 1.0 to the next number.
    pub eps: f64,
    /// The distance from 1.0 to the previous number.
    pub epsneg: f64,
    /// The largest finite number.
    pub max: f64,
    /// The smallest finite number (`-max`).
    pub min: f64,
    /// The smallest positive normal number.
    pub tiny: f64,
    /// The smallest positive number, subnormal.
    pub smallest_subnormal: f64,
    /// Decimal digits the type holds.
    pub precision: i32,
    /// The approximate decimal resolution, `10**-precision`.
    pub resolution: f64,
    /// Bits of the mantissa (fraction).
    pub nmant: i32,
    /// Bits of the exponent.
    pub nexp: i32,
    /// Bits of the exponent (`iexp`).
    pub iexp: i32,
    /// The exponent that gives overflow.
    pub maxexp: i32,
    /// The most negative normal exponent.
    pub minexp: i32,
    /// The exponent of `eps`.
    pub machep: i32,
    /// The exponent of `epsneg`.
    pub negep: i32,
}

/// `numpy.finfo(dtype)`.
///
/// # Errors
/// `ValueError` for a type that is not floating-point or complex.
pub fn finfo(dtype: Dt) -> Result<Finfo> {
    let real = match dtype {
        Dt::Float16 => Dt::Float16,
        Dt::Float32 | Dt::Complex64 => Dt::Float32,
        Dt::Float64 | Dt::Complex128 => Dt::Float64,
        _ => {
            return Err(NumError::value(format!(
                "data type {} not inexact",
                DType::of(dtype).name()
            )));
        }
    };
    Ok(match real {
        Dt::Float16 => Finfo {
            dtype: real,
            bits: 16,
            eps: 2.0_f64.powi(-10),
            epsneg: 2.0_f64.powi(-11),
            max: 65_504.0,
            min: -65_504.0,
            tiny: 2.0_f64.powi(-14),
            smallest_subnormal: 2.0_f64.powi(-24),
            precision: 3,
            resolution: f64::from_bits(0x3F50_6400_0000_0000),
            nmant: 10,
            nexp: 5,
            iexp: 5,
            maxexp: 16,
            minexp: -14,
            machep: -10,
            negep: -11,
        },
        Dt::Float32 => Finfo {
            dtype: real,
            bits: 32,
            eps: f64::from(f32::EPSILON),
            epsneg: f64::from(f32::EPSILON) / 2.0,
            max: f64::from(f32::MAX),
            min: f64::from(f32::MIN),
            tiny: f64::from(f32::MIN_POSITIVE),
            smallest_subnormal: f64::from(f32::from_bits(1)),
            precision: 6,
            resolution: f64::from(1e-6_f32),
            nmant: 23,
            nexp: 8,
            iexp: 8,
            maxexp: 128,
            minexp: -126,
            machep: -23,
            negep: -24,
        },
        _ => Finfo {
            dtype: real,
            bits: 64,
            eps: f64::EPSILON,
            epsneg: f64::EPSILON / 2.0,
            max: f64::MAX,
            min: f64::MIN,
            tiny: f64::MIN_POSITIVE,
            smallest_subnormal: f64::from_bits(1),
            precision: 15,
            resolution: 1e-15,
            nmant: 52,
            nexp: 11,
            iexp: 11,
            maxexp: 1024,
            minexp: -1022,
            machep: -52,
            negep: -53,
        },
    })
}

/// `numpy.iinfo(dtype)`: the limits of an integer type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Iinfo {
    /// The integer type described.
    pub dtype: Dt,
    /// Bits in the type.
    pub bits: u32,
    /// The smallest value.
    pub min: i128,
    /// The largest value.
    pub max: u128,
    /// `'i'` or `'u'`.
    pub kind: char,
}

/// `numpy.iinfo(dtype)`.
///
/// # Errors
/// `ValueError` for a type that is not an integer.
pub fn iinfo(dtype: Dt) -> Result<Iinfo> {
    let d = DType::of(dtype);
    if !matches!(d.kind(), 'i' | 'u') {
        return Err(NumError::value(format!(
            "Invalid integer data type '{}'.",
            d.kind()
        )));
    }
    let bits = u32::try_from(d.itemsize() * 8).unwrap_or(0);
    let (min, max) = if d.kind() == 'i' {
        (-(1_i128 << (bits - 1)), (1_u128 << (bits - 1)) - 1)
    } else {
        (0, (1_u128 << bits) - 1)
    };
    Ok(Iinfo {
        dtype,
        bits,
        min,
        max,
        kind: d.kind(),
    })
}

/// An element type that has a NumPy `dtype`.
pub trait HasDType {
    /// The `dtype` of this type.
    fn dtype() -> DType;
}

macro_rules! has_dtype {
    ($($t:ty => $dt:expr;)*) => {$(
        impl HasDType for $t {
            fn dtype() -> DType {
                DType::of($dt)
            }
        }
    )*};
}

has_dtype! {
    bool => Dt::Bool;
    i8 => Dt::Int8; i16 => Dt::Int16; i32 => Dt::Int32; i64 => Dt::Int64;
    u8 => Dt::UInt8; u16 => Dt::UInt16; u32 => Dt::UInt32; u64 => Dt::UInt64;
    f32 => Dt::Float32; f64 => Dt::Float64;
    Complex<f32> => Dt::Complex64; Complex<f64> => Dt::Complex128;
}

#[cfg(target_pointer_width = "64")]
has_dtype! {
    isize => Dt::Int64;
    usize => Dt::UInt64;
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
