//! Floating-point error handling: `seterr`, `geterr`, `errstate`, `seterrcall`, `geterrcall`.
//!
//! The settings are per thread. The functions that report floating-point errors ([`crate::divide`] and
//! [`crate::true_divide`], and the `/` operator on arrays) consult them: division by zero, invalid operations (`0 / 0`) and
//! overflow are ignored, collected as warnings ([`take_warnings`]), reported through the error callback, or raised as a
//! `FloatingPointError`.

use std::cell::RefCell;

use crate::error::{ErrorKind, NumError, Result};

/// What to do when a floating-point error happens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrMode {
    /// Nothing.
    Ignore,
    /// Remember a warning (see [`take_warnings`]).
    Warn,
    /// Return a `FloatingPointError`.
    Raise,
    /// Call the function set with [`seterrcall`].
    Call,
    /// Write a message to standard error.
    Print,
    /// Remember a message (the same list as the warnings).
    Log,
}

/// The kinds of floating-point errors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FpError {
    /// Division by zero.
    Divide,
    /// Overflow.
    Over,
    /// Underflow.
    Under,
    /// An invalid operation, such as `0 / 0`.
    Invalid,
}

impl FpError {
    const fn flag(self) -> i32 {
        match self {
            Self::Divide => 1,
            Self::Over => 2,
            Self::Under => 4,
            Self::Invalid => 8,
        }
    }

    const fn text(self) -> &'static str {
        match self {
            Self::Divide => "divide by zero",
            Self::Over => "overflow",
            Self::Under => "underflow",
            Self::Invalid => "invalid value",
        }
    }
}

/// The handling of each kind of error (what [`geterr`] returns).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ErrSettings {
    /// Division by zero.
    pub divide: ErrMode,
    /// Overflow.
    pub over: ErrMode,
    /// Underflow.
    pub under: ErrMode,
    /// Invalid operation.
    pub invalid: ErrMode,
}

impl Default for ErrSettings {
    /// NumPy's defaults: warn on divide, overflow and invalid; ignore underflow.
    fn default() -> Self {
        Self {
            divide: ErrMode::Warn,
            over: ErrMode::Warn,
            under: ErrMode::Ignore,
            invalid: ErrMode::Warn,
        }
    }
}

impl ErrSettings {
    fn mode(&self, error: FpError) -> ErrMode {
        match error {
            FpError::Divide => self.divide,
            FpError::Over => self.over,
            FpError::Under => self.under,
            FpError::Invalid => self.invalid,
        }
    }
}

/// A function called with the text and the flag of an error (`seterrcall`).
pub type ErrCall = Box<dyn Fn(&str, i32)>;

thread_local! {
    static SETTINGS: RefCell<ErrSettings> = RefCell::new(ErrSettings::default());
    static WARNINGS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    static CALL: RefCell<Option<ErrCall>> = const { RefCell::new(None) };
    static BUFSIZE: RefCell<usize> = const { RefCell::new(8192) };
}

/// `numpy.geterr()`.
#[must_use]
pub fn geterr() -> ErrSettings {
    SETTINGS.with(|s| *s.borrow())
}

/// `numpy.seterr(all, divide, over, under, invalid)`: changes the handling (`all` first, then the specific ones) and gives
/// back the old settings.
pub fn seterr(
    all: Option<ErrMode>,
    divide: Option<ErrMode>,
    over: Option<ErrMode>,
    under: Option<ErrMode>,
    invalid: Option<ErrMode>,
) -> ErrSettings {
    SETTINGS.with(|cell| {
        let old = *cell.borrow();
        let mut new = old;
        if let Some(m) = all {
            new = ErrSettings {
                divide: m,
                over: m,
                under: m,
                invalid: m,
            };
        }
        new.divide = divide.unwrap_or(new.divide);
        new.over = over.unwrap_or(new.over);
        new.under = under.unwrap_or(new.under);
        new.invalid = invalid.unwrap_or(new.invalid);
        *cell.borrow_mut() = new;
        old
    })
}

/// The guard of [`errstate`]: restores the previous settings when dropped.
#[derive(Debug)]
pub struct ErrstateGuard {
    old: ErrSettings,
}

impl Drop for ErrstateGuard {
    fn drop(&mut self) {
        SETTINGS.with(|s| *s.borrow_mut() = self.old);
    }
}

/// `numpy.errstate(all, divide, over, under, invalid)`: the settings change until the returned guard is dropped.
#[must_use]
pub fn errstate(
    all: Option<ErrMode>,
    divide: Option<ErrMode>,
    over: Option<ErrMode>,
    under: Option<ErrMode>,
    invalid: Option<ErrMode>,
) -> ErrstateGuard {
    ErrstateGuard {
        old: seterr(all, divide, over, under, invalid),
    }
}

/// `numpy.seterrcall(func)`: the function that `ErrMode::Call` calls; gives back the old one.
pub fn seterrcall(func: Option<ErrCall>) -> Option<ErrCall> {
    CALL.with(|c| std::mem::replace(&mut *c.borrow_mut(), func))
}

/// `numpy.geterrcall()`: whether a callback is set.
#[must_use]
pub fn geterrcall() -> bool {
    CALL.with(|c| c.borrow().is_some())
}

/// The warnings and log messages collected so far (and forgets them).
#[must_use]
pub fn take_warnings() -> Vec<String> {
    WARNINGS.with(|w| std::mem::take(&mut *w.borrow_mut()))
}

/// `numpy.getbufsize()`.
#[must_use]
pub fn getbufsize() -> usize {
    BUFSIZE.with(|b| *b.borrow())
}

/// `numpy.setbufsize(size)`: gives back the old size.
pub fn setbufsize(size: usize) -> usize {
    BUFSIZE.with(|b| std::mem::replace(&mut *b.borrow_mut(), size))
}

/// Reports a floating-point error from the function `ufunc` as the settings say.
///
/// # Errors
/// `FloatingPointError` when the mode for this kind of error is [`ErrMode::Raise`].
pub fn report(error: FpError, ufunc: &str) -> Result<()> {
    let message = format!("{} encountered in {ufunc}", error.text());
    match geterr().mode(error) {
        ErrMode::Ignore => Ok(()),
        ErrMode::Warn | ErrMode::Log => {
            WARNINGS.with(|w| w.borrow_mut().push(message));
            Ok(())
        }
        ErrMode::Print => {
            eprintln!("Warning: {message}");
            Ok(())
        }
        ErrMode::Call => {
            CALL.with(|c| {
                if let Some(f) = c.borrow().as_ref() {
                    f(error.text(), error.flag());
                }
            });
            Ok(())
        }
        ErrMode::Raise => Err(NumError::new(ErrorKind::FloatingPoint, message)),
    }
}
