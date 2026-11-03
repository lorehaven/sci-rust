//! `numpy.exceptions`: the exceptions and warnings of NumPy as values.
//!
//! Every function here returns a [`NumError`](crate::error::NumError) whose [`ErrorKind`](crate::error::ErrorKind)
//! names the exception; these types are the ones to build one from, or to put in a log.

use std::fmt;

use crate::error::{ErrorKind, NumError};

/// `numpy.exceptions.AxisError(axis, ndim, msg_prefix)`: an axis out of range (an `IndexError` and a `ValueError`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AxisError {
    /// The axis that was asked for.
    pub axis: isize,
    /// The number of dimensions of the array.
    pub ndim: usize,
    /// Put in front of the message, when given.
    pub msg_prefix: Option<String>,
}

impl AxisError {
    /// `AxisError(axis, ndim)`.
    #[must_use]
    pub const fn new(axis: isize, ndim: usize) -> Self {
        Self {
            axis,
            ndim,
            msg_prefix: None,
        }
    }

    /// `AxisError(axis, ndim, msg_prefix)`.
    #[must_use]
    pub fn with_prefix(axis: isize, ndim: usize, msg_prefix: impl Into<String>) -> Self {
        Self {
            axis,
            ndim,
            msg_prefix: Some(msg_prefix.into()),
        }
    }
}

impl fmt::Display for AxisError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = format!(
            "axis {} is out of bounds for array of dimension {}",
            self.axis, self.ndim
        );
        match &self.msg_prefix {
            Some(prefix) => write!(f, "{prefix}: {message}"),
            None => f.write_str(&message),
        }
    }
}

impl std::error::Error for AxisError {}

impl From<AxisError> for NumError {
    fn from(e: AxisError) -> Self {
        Self::new(ErrorKind::Axis, e.to_string())
    }
}

macro_rules! message_exception {
    ($($(#[$doc:meta])* $name:ident => $kind:expr;)*) => {$(
        $(#[$doc])*
        #[derive(Clone, Debug, PartialEq, Eq, Default)]
        pub struct $name(pub String);

        impl $name {
            /// With this message.
            #[must_use]
            pub fn new(message: impl Into<String>) -> Self {
                Self(message.into())
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.0)
            }
        }

        impl std::error::Error for $name {}

        impl From<$name> for NumError {
            fn from(e: $name) -> Self {
                Self::new($kind, e.0)
            }
        }
    )*};
}

message_exception! {
    /// `numpy.exceptions.DTypePromotionError`: dtypes that cannot be promoted to a common one (a `TypeError`).
    DTypePromotionError => ErrorKind::Type;
    /// `numpy.exceptions.TooHardError`: a problem too hard for the algorithm, such as `may_share_memory` with `max_work`
    /// (a `RuntimeError`).
    TooHardError => ErrorKind::Runtime;
    /// `numpy.exceptions.ComplexWarning`: a complex number turned into a real one, losing the imaginary part.
    ComplexWarning => ErrorKind::Type;
    /// `numpy.exceptions.VisibleDeprecationWarning`: a deprecation that users should see.
    VisibleDeprecationWarning => ErrorKind::Runtime;
    /// `numpy.exceptions.ModuleDeprecationWarning`: a module that is going away.
    ModuleDeprecationWarning => ErrorKind::Runtime;
    /// `numpy.exceptions.RankWarning`: a polynomial fit that is poorly conditioned.
    RankWarning => ErrorKind::Runtime;
}
