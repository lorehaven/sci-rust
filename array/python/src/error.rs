//! The exceptions a list operation can raise.

use std::fmt;

/// Which Python exception an operation raised.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    /// `IndexError`: an index outside the list, `pop` from an empty list.
    Index,
    /// `ValueError`: a value that is not in the list, a slice step of zero, a size mismatch in an extended slice.
    Value,
}

impl ErrorKind {
    /// The name Python gives the exception.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Index => "IndexError",
            Self::Value => "ValueError",
        }
    }
}

/// An exception raised by a list operation, with the message `CPython` gives it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListError {
    kind: ErrorKind,
    message: String,
}

impl ListError {
    pub(crate) fn index(message: &str) -> Self {
        Self {
            kind: ErrorKind::Index,
            message: message.to_string(),
        }
    }

    pub(crate) fn value(message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::Value,
            message: message.into(),
        }
    }

    /// Which exception it is.
    #[must_use]
    pub const fn kind(&self) -> ErrorKind {
        self.kind
    }

    /// The message, as `CPython` words it (`list index out of range`).
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for ListError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.kind.name(), self.message)
    }
}

impl std::error::Error for ListError {}

/// The result of a list operation that can raise.
pub type Result<T> = std::result::Result<T, ListError>;
