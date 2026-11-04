//! The exceptions NumPy raises, as values.

use std::fmt;

/// Which exception NumPy would raise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    /// `ValueError`: shapes that do not fit, a bad argument.
    Value,
    /// `IndexError`: an index out of bounds, too many indices.
    Index,
    /// `numpy.exceptions.AxisError`: an axis out of range.
    Axis,
    /// `TypeError`: a value that cannot be converted.
    Type,
    /// `OSError`: a file that cannot be read or written.
    Os,
    /// `ZeroDivisionError`: weights that sum to zero.
    ZeroDivision,
    /// `numpy.linalg.LinAlgError`: a singular matrix, a failed factorisation.
    LinAlg,
    /// `RuntimeError`: an invalid explicit `einsum_path`.
    Runtime,
    /// `FloatingPointError`: a floating-point error with the handling set to `raise`.
    FloatingPoint,
    /// `KeyError`: a name that is not in a `.npz` archive.
    Key,
    /// `OverflowError`: a range that does not fit.
    Overflow,
    /// `re.PatternError`: a regular expression that does not compile.
    Pattern,
    /// `AssertionError`: a failed `numpy.testing` assertion.
    Assertion,
    /// `UnicodeEncodeError`: a string that the codec cannot encode.
    UnicodeEncode,
    /// `UnicodeDecodeError`: bytes that the codec cannot decode.
    UnicodeDecode,
    /// `NotImplementedError`: an operation NumPy leaves out for the type.
    NotImplemented,
}

impl ErrorKind {
    /// The exception's name in Python.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Value => "ValueError",
            Self::Index => "IndexError",
            Self::Axis => "AxisError",
            Self::Type => "TypeError",
            Self::Os => "OSError",
            Self::ZeroDivision => "ZeroDivisionError",
            Self::LinAlg => "LinAlgError",
            Self::Runtime => "RuntimeError",
            Self::FloatingPoint => "FloatingPointError",
            Self::Key => "KeyError",
            Self::Overflow => "OverflowError",
            Self::Pattern => "PatternError",
            Self::Assertion => "AssertionError",
            Self::UnicodeEncode => "UnicodeEncodeError",
            Self::UnicodeDecode => "UnicodeDecodeError",
            Self::NotImplemented => "NotImplementedError",
        }
    }
}

/// An exception of NumPy, with its message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NumError {
    kind: ErrorKind,
    message: String,
}

impl NumError {
    /// An error of the given kind with a message: for the crates built on `num-rs` (`sci-rs` raises NumPy's exceptions too).
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }

    pub(crate) fn value(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Value, message)
    }

    pub(crate) fn index(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Index, message)
    }

    pub(crate) fn axis(axis: isize, ndim: usize) -> Self {
        Self::new(
            ErrorKind::Axis,
            format!("axis {axis} is out of bounds for array of dimension {ndim}"),
        )
    }

    /// Which exception it is.
    #[must_use]
    pub const fn kind(&self) -> ErrorKind {
        self.kind
    }

    /// The message, as NumPy words it.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for NumError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.kind.name(), self.message)
    }
}

impl std::error::Error for NumError {}

/// `Result` with a [`NumError`].
pub type Result<T> = std::result::Result<T, NumError>;
