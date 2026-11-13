//! The constants of the `numpy` namespace: `pi`, `e`, `inf`, `nan`, `euler_gamma`, `newaxis`, `little_endian`, `False_`,
//! `True_`, and the dictionaries `typecodes`, `sctypeDict`, `ScalarType`.

use std::collections::BTreeMap;

use crate::dtype::{ALL_DTYPES, DType};
use crate::ndarray::Idx;

/// `numpy.pi`.
#[allow(non_upper_case_globals)]
pub const pi: f64 = std::f64::consts::PI;
/// `numpy.e`.
#[allow(non_upper_case_globals)]
pub const e: f64 = std::f64::consts::E;
/// `numpy.inf` (also `Inf`, `Infinity`, `PINF`).
#[allow(non_upper_case_globals)]
pub const inf: f64 = f64::INFINITY;
/// `numpy.nan` (also `NaN`).
#[allow(non_upper_case_globals)]
pub const nan: f64 = f64::NAN;
/// `numpy.euler_gamma`.
#[allow(non_upper_case_globals)]
pub const euler_gamma: f64 = std::f64::consts::EULER_GAMMA;
/// `numpy.newaxis`: `None` in an index, a new axis of length one.
#[allow(non_upper_case_globals)]
pub const newaxis: Idx = Idx::NewAxis;
/// `numpy.little_endian`: whether this machine stores the least significant byte first.
#[allow(non_upper_case_globals)]
pub const little_endian: bool = cfg!(target_endian = "little");
/// `numpy.False_`.
#[allow(non_upper_case_globals)]
pub const False_: bool = false;
/// `numpy.True_`.
#[allow(non_upper_case_globals)]
pub const True_: bool = true;
/// `numpy.__version__`: the NumPy version that the results are checked against.
#[allow(non_upper_case_globals)]
pub const __version__: &str = "2.5.4";

/// `numpy.typecodes`: the type characters of each kind.
#[must_use]
pub fn typecodes() -> BTreeMap<&'static str, &'static str> {
    BTreeMap::from([
        ("Character", "c"),
        ("Integer", "bhilqnp"),
        ("UnsignedInteger", "BHILQNP"),
        ("Float", "efdg"),
        ("Complex", "FDG"),
        ("AllInteger", "bBhHiIlLqQnNpP"),
        ("AllFloat", "efdgFDG"),
        ("Datetime", "Mm"),
        ("All", "?bhilqnpBHILQNPefdgFDGSUVOMm"),
    ])
}

/// `numpy.sctypeDict`: the names under which the scalar types are known, and their dtypes.
#[must_use]
pub fn sctype_dict() -> BTreeMap<String, DType> {
    let mut out = BTreeMap::new();
    for dt in ALL_DTYPES {
        let d = DType::of(dt);
        out.insert(d.name().to_string(), d);
    }
    for (alias, name) in [
        ("bool_", "bool"),
        ("byte", "int8"),
        ("ubyte", "uint8"),
        ("short", "int16"),
        ("ushort", "uint16"),
        ("intc", "int32"),
        ("uintc", "uint32"),
        ("int_", "int64"),
        ("long", "int64"),
        ("uint", "uint64"),
        ("ulong", "uint64"),
        ("longlong", "int64"),
        ("ulonglong", "uint64"),
        ("half", "float16"),
        ("single", "float32"),
        ("double", "float64"),
        ("float_", "float64"),
        ("csingle", "complex64"),
        ("cdouble", "complex128"),
        ("complex_", "complex128"),
        ("intp", "int64"),
        ("uintp", "uint64"),
    ] {
        if let Ok(d) = DType::from_name(name) {
            out.insert(alias.to_string(), d);
        }
    }
    out
}

/// `numpy.ScalarType`: the dtype of each scalar type (the Python types `int`, `float`, `complex`, `bool` first).
#[must_use]
pub fn scalar_type() -> Vec<DType> {
    ALL_DTYPES.iter().map(|&dt| DType::of(dt)).collect()
}
