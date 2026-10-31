//! Checked conversion between the primitive numeric types.

/// Conversion of a value to each primitive numeric type, `None` when it does
/// not fit. Floating-point values truncate toward zero; `NaN` and values out
/// of range give `None`.
pub trait ToPrimitive {
    /// Converts to `i64`.
    fn to_i64(&self) -> Option<i64>;
    /// Converts to `u64`.
    fn to_u64(&self) -> Option<u64>;
    /// Converts to `isize`.
    fn to_isize(&self) -> Option<isize> {
        self.to_i64().and_then(|v| isize::try_from(v).ok())
    }
    /// Converts to `i8`.
    fn to_i8(&self) -> Option<i8> {
        self.to_i64().and_then(|v| i8::try_from(v).ok())
    }
    /// Converts to `i16`.
    fn to_i16(&self) -> Option<i16> {
        self.to_i64().and_then(|v| i16::try_from(v).ok())
    }
    /// Converts to `i32`.
    fn to_i32(&self) -> Option<i32> {
        self.to_i64().and_then(|v| i32::try_from(v).ok())
    }
    /// Converts to `i128`.
    fn to_i128(&self) -> Option<i128> {
        self.to_i64().map(<i128 as From<i64>>::from)
    }
    /// Converts to `usize`.
    fn to_usize(&self) -> Option<usize> {
        self.to_u64().and_then(|v| usize::try_from(v).ok())
    }
    /// Converts to `u8`.
    fn to_u8(&self) -> Option<u8> {
        self.to_u64().and_then(|v| u8::try_from(v).ok())
    }
    /// Converts to `u16`.
    fn to_u16(&self) -> Option<u16> {
        self.to_u64().and_then(|v| u16::try_from(v).ok())
    }
    /// Converts to `u32`.
    fn to_u32(&self) -> Option<u32> {
        self.to_u64().and_then(|v| u32::try_from(v).ok())
    }
    /// Converts to `u128`.
    fn to_u128(&self) -> Option<u128> {
        self.to_u64().map(<u128 as From<u64>>::from)
    }
    /// Converts to `f32`.
    fn to_f32(&self) -> Option<f32> {
        self.to_f64().map(|v| v as f32)
    }
    /// Converts to `f64`.
    fn to_f64(&self) -> Option<f64> {
        self.to_i64()
            .map(|v| v as f64)
            .or_else(|| self.to_u64().map(|v| v as f64))
    }
}

/// Conversion from any [`ToPrimitive`] value, `None` when it does not fit.
pub trait NumCast: Sized + ToPrimitive {
    /// Converts `n` to `Self`.
    fn from<T: ToPrimitive>(n: T) -> Option<Self>;
}

/// Converts between two numeric types: `None` when the value does not fit.
#[inline]
pub fn cast<T: NumCast, U: NumCast>(n: T) -> Option<U> {
    U::from(n)
}

macro_rules! int_to_primitive {
    ($t:ty) => {
        impl ToPrimitive for $t {
            #[inline]
            fn to_i64(&self) -> Option<i64> {
                i64::try_from(*self).ok()
            }
            #[inline]
            fn to_u64(&self) -> Option<u64> {
                u64::try_from(*self).ok()
            }
            #[inline]
            fn to_isize(&self) -> Option<isize> {
                isize::try_from(*self).ok()
            }
            #[inline]
            fn to_i8(&self) -> Option<i8> {
                i8::try_from(*self).ok()
            }
            #[inline]
            fn to_i16(&self) -> Option<i16> {
                i16::try_from(*self).ok()
            }
            #[inline]
            fn to_i32(&self) -> Option<i32> {
                i32::try_from(*self).ok()
            }
            #[inline]
            fn to_i128(&self) -> Option<i128> {
                i128::try_from(*self).ok()
            }
            #[inline]
            fn to_usize(&self) -> Option<usize> {
                usize::try_from(*self).ok()
            }
            #[inline]
            fn to_u8(&self) -> Option<u8> {
                u8::try_from(*self).ok()
            }
            #[inline]
            fn to_u16(&self) -> Option<u16> {
                u16::try_from(*self).ok()
            }
            #[inline]
            fn to_u32(&self) -> Option<u32> {
                u32::try_from(*self).ok()
            }
            #[inline]
            fn to_u128(&self) -> Option<u128> {
                u128::try_from(*self).ok()
            }
            #[inline]
            fn to_f32(&self) -> Option<f32> {
                Some(*self as f32)
            }
            #[inline]
            fn to_f64(&self) -> Option<f64> {
                Some(*self as f64)
            }
        }

        impl NumCast for $t {
            #[inline]
            fn from<N: ToPrimitive>(n: N) -> Option<Self> {
                // widest-first: a value that fits the type fits one of these
                if let Some(v) = n.to_i128() {
                    <$t>::try_from(v).ok()
                } else {
                    n.to_u128().and_then(|v| <$t>::try_from(v).ok())
                }
            }
        }
    };
}

int_to_primitive!(u8);
int_to_primitive!(u16);
int_to_primitive!(u32);
int_to_primitive!(u64);
int_to_primitive!(u128);
int_to_primitive!(usize);
int_to_primitive!(i8);
int_to_primitive!(i16);
int_to_primitive!(i32);
int_to_primitive!(i64);
int_to_primitive!(i128);
int_to_primitive!(isize);

/// `x` truncated toward zero as `$int`, if it fits.
macro_rules! float_to_int {
    ($x:expr, $f:ty, $int:ty) => {{
        let t = $x.trunc();
        if t >= <$int>::MIN as $f && t < (<$int>::MAX as $f) + 1.0 {
            Some(t as $int)
        } else {
            None
        }
    }};
}

macro_rules! float_to_primitive {
    ($t:ty) => {
        impl ToPrimitive for $t {
            #[inline]
            fn to_i64(&self) -> Option<i64> {
                float_to_int!(*self, $t, i64)
            }
            #[inline]
            fn to_u64(&self) -> Option<u64> {
                float_to_int!(*self, $t, u64)
            }
            #[inline]
            fn to_isize(&self) -> Option<isize> {
                float_to_int!(*self, $t, isize)
            }
            #[inline]
            fn to_i8(&self) -> Option<i8> {
                float_to_int!(*self, $t, i8)
            }
            #[inline]
            fn to_i16(&self) -> Option<i16> {
                float_to_int!(*self, $t, i16)
            }
            #[inline]
            fn to_i32(&self) -> Option<i32> {
                float_to_int!(*self, $t, i32)
            }
            #[inline]
            fn to_i128(&self) -> Option<i128> {
                float_to_int!(*self, $t, i128)
            }
            #[inline]
            fn to_usize(&self) -> Option<usize> {
                float_to_int!(*self, $t, usize)
            }
            #[inline]
            fn to_u8(&self) -> Option<u8> {
                float_to_int!(*self, $t, u8)
            }
            #[inline]
            fn to_u16(&self) -> Option<u16> {
                float_to_int!(*self, $t, u16)
            }
            #[inline]
            fn to_u32(&self) -> Option<u32> {
                float_to_int!(*self, $t, u32)
            }
            #[inline]
            fn to_u128(&self) -> Option<u128> {
                float_to_int!(*self, $t, u128)
            }
            #[inline]
            fn to_f32(&self) -> Option<f32> {
                Some(*self as f32)
            }
            #[inline]
            fn to_f64(&self) -> Option<f64> {
                Some(*self as f64)
            }
        }
    };
}

float_to_primitive!(f32);
float_to_primitive!(f64);

impl NumCast for f32 {
    #[inline]
    fn from<N: ToPrimitive>(n: N) -> Option<Self> {
        n.to_f32()
    }
}

impl NumCast for f64 {
    #[inline]
    fn from<N: ToPrimitive>(n: N) -> Option<Self> {
        n.to_f64()
    }
}
