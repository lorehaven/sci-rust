//! Bit-wise operations: `bitwise_and`, `invert`, shifts, `bitwise_count`, `binary_repr`, `packbits`, `unpackbits`.

use crate::error::{NumError, Result};
use crate::math::mixed;
use crate::ndarray::NdArray;
use crate::promotion::ResultType;

/// Integer and boolean types that `&`, `|`, `^` and `~` work on.
pub trait BitOps: Copy {
    /// `self & other`.
    fn and_(self, other: Self) -> Self;
    /// `self | other`.
    fn or_(self, other: Self) -> Self;
    /// `self ^ other`.
    fn xor_(self, other: Self) -> Self;
    /// `~self` (the logical not for `bool`).
    fn not_(self) -> Self;
}

macro_rules! bitops_int {
    ($($t:ty),*) => {$(impl BitOps for $t {
        fn and_(self, o: Self) -> Self { self & o }
        fn or_(self, o: Self) -> Self { self | o }
        fn xor_(self, o: Self) -> Self { self ^ o }
        fn not_(self) -> Self { !self }
    })*};
}
bitops_int!(i8, i16, i32, i64, isize, u8, u16, u32, u64, usize, bool);

/// Integer types that can be shifted and have bits to count.
pub trait Shift: Copy {
    /// `self << n`; zero if `n` is not below the number of bits (as NumPy gives).
    fn shl_(self, n: Self) -> Self;
    /// `self >> n`; zero (or -1 for a negative value) if `n` is not below the number of bits.
    fn shr_(self, n: Self) -> Self;
    /// The number of one bits of the absolute value.
    fn count_(self) -> u8;
}

macro_rules! shift_signed {
    ($($t:ty),*) => {$(impl Shift for $t {
        fn shl_(self, n: Self) -> Self {
            if (n as u64) < u64::from(<$t>::BITS) { self.wrapping_shl(n as u32) } else { 0 }
        }
        fn shr_(self, n: Self) -> Self {
            if (n as u64) < u64::from(<$t>::BITS) { self >> (n as u32) } else if self < 0 { -1 } else { 0 }
        }
        fn count_(self) -> u8 { self.unsigned_abs().count_ones() as u8 }
    })*};
}
macro_rules! shift_unsigned {
    ($($t:ty),*) => {$(impl Shift for $t {
        fn shl_(self, n: Self) -> Self {
            if (n as u64) < u64::from(<$t>::BITS) { self.wrapping_shl(n as u32) } else { 0 }
        }
        fn shr_(self, n: Self) -> Self {
            if (n as u64) < u64::from(<$t>::BITS) { self >> (n as u32) } else { 0 }
        }
        fn count_(self) -> u8 { self.count_ones() as u8 }
    })*};
}
shift_signed!(i8, i16, i32, i64, isize);
shift_unsigned!(u8, u16, u32, u64, usize);

macro_rules! bitwise_binary {
    ($name:ident, $what:literal, $method:ident) => {
        #[doc = concat!("`numpy.", stringify!($name), "(x1, x2)`: ", $what, " The arrays become their common type first.")]
        ///
        /// # Errors
        /// `ValueError` if the shapes do not broadcast.
        pub fn $name<T: ResultType<U>, U: Copy>(x1: &NdArray<T>, x2: &NdArray<U>) -> Result<NdArray<T::Out>>
        where
            T::Out: BitOps,
        {
            mixed(x1, x2, BitOps::$method)
        }
    };
}

bitwise_binary!(bitwise_and, "`x1 & x2`.", and_);
bitwise_binary!(bitwise_or, "`x1 | x2`.", or_);
bitwise_binary!(bitwise_xor, "`x1 ^ x2`.", xor_);

/// `numpy.invert(x)`: `~x` (logical not for booleans).
#[must_use]
pub fn invert<T: BitOps>(x: &NdArray<T>) -> NdArray<T> {
    x.map(|&v| v.not_())
}

/// `numpy.bitwise_invert(x)`: the same as [`invert`].
#[must_use]
pub fn bitwise_invert<T: BitOps>(x: &NdArray<T>) -> NdArray<T> {
    invert(x)
}

/// `numpy.left_shift(x1, x2)`: `x1 << x2`, zero when the shift is not below the number of bits.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn left_shift<T: ResultType<U>, U: Copy>(
    x1: &NdArray<T>,
    x2: &NdArray<U>,
) -> Result<NdArray<T::Out>>
where
    T::Out: Shift,
{
    mixed(x1, x2, Shift::shl_)
}

/// `numpy.bitwise_left_shift(x1, x2)`: the same as [`left_shift`].
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn bitwise_left_shift<T: ResultType<U>, U: Copy>(
    x1: &NdArray<T>,
    x2: &NdArray<U>,
) -> Result<NdArray<T::Out>>
where
    T::Out: Shift,
{
    left_shift(x1, x2)
}

/// `numpy.right_shift(x1, x2)`: `x1 >> x2` (arithmetic for signed types).
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn right_shift<T: ResultType<U>, U: Copy>(
    x1: &NdArray<T>,
    x2: &NdArray<U>,
) -> Result<NdArray<T::Out>>
where
    T::Out: Shift,
{
    mixed(x1, x2, Shift::shr_)
}

/// `numpy.bitwise_right_shift(x1, x2)`: the same as [`right_shift`].
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn bitwise_right_shift<T: ResultType<U>, U: Copy>(
    x1: &NdArray<T>,
    x2: &NdArray<U>,
) -> Result<NdArray<T::Out>>
where
    T::Out: Shift,
{
    right_shift(x1, x2)
}

/// `numpy.bitwise_count(x)`: the number of one bits in the absolute value of each element.
#[must_use]
pub fn bitwise_count<T: Shift>(x: &NdArray<T>) -> NdArray<u8> {
    x.map(|&v| v.count_())
}

/// `numpy.binary_repr(num, width)`: the binary digits of an integer; negative numbers are in two's complement when a
/// `width` is given, else written with a minus sign.
///
/// # Errors
/// `ValueError` if `width` is too small.
pub fn binary_repr(num: i64, width: Option<usize>) -> Result<String> {
    let insufficient = |width: usize, binwidth: usize| {
        NumError::value(format!(
            "Insufficient bit width={width} provided for binwidth={binwidth}"
        ))
    };
    if num == 0 {
        return Ok("0".repeat(width.unwrap_or(1)));
    }
    if num > 0 {
        let binary = format!("{num:b}");
        let out = width.map_or(binary.len(), |w| w.max(binary.len()));
        if width.is_some_and(|w| w < binary.len()) {
            return Err(insufficient(width.unwrap_or(0), binary.len()));
        }
        return Ok(format!("{binary:0>out$}"));
    }
    let magnitude = i128::from(num).unsigned_abs();
    let Some(width) = width else {
        return Ok(format!("-{magnitude:b}"));
    };
    let mut poswidth = format!("{magnitude:b}").len();
    if 1_u128 << (poswidth - 1) == magnitude {
        poswidth -= 1;
    }
    let twocomp = (1_i128 << (poswidth + 1)) + i128::from(num);
    let binary = format!("{twocomp:b}");
    if width < binary.len() {
        return Err(insufficient(width, binary.len()));
    }
    Ok(format!("{}{binary}", "1".repeat(width - binary.len())))
}

/// The order bits take within a byte for [`packbits`] and [`unpackbits`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BitOrder {
    /// The first element is the most significant bit.
    Big,
    /// The first element is the least significant bit.
    Little,
}

/// `numpy.packbits(a, axis, bitorder)`: the elements (non-zero is one) packed into bytes along `axis` (the flattened array
/// for `None`), padded with zeros at the end.
///
/// # Errors
/// `AxisError` if the axis is out of range.
pub fn packbits<T: crate::logic::Truthy + Clone>(
    a: &NdArray<T>,
    axis: Option<isize>,
    bitorder: BitOrder,
) -> Result<NdArray<u8>> {
    let (source, ax) = a.flat_or_axis(axis)?;
    let len = source.shape()[ax];
    let bytes = len.div_ceil(8);
    source.along_axis(ax, bytes, |lane| {
        lane.chunks(8)
            .map(|chunk| {
                chunk.iter().enumerate().fold(0_u8, |acc, (i, v)| {
                    let shift = match bitorder {
                        BitOrder::Big => 7 - i,
                        BitOrder::Little => i,
                    };
                    acc | (u8::from(v.truthy()) << shift)
                })
            })
            .collect()
    })
}

/// `numpy.unpackbits(a, axis, count, bitorder)`: the bits of each byte along `axis` (the flattened array for `None`). A
/// positive `count` gives that many bits per lane (padded with zeros), a negative one removes that many from the end.
///
/// # Errors
/// `AxisError` if the axis is out of range.
pub fn unpackbits(
    a: &NdArray<u8>,
    axis: Option<isize>,
    count: Option<isize>,
    bitorder: BitOrder,
) -> Result<NdArray<u8>> {
    let (source, ax) = a.flat_or_axis(axis)?;
    let full = source.shape()[ax] * 8;
    let out_len = match count {
        None => full,
        Some(c) if c >= 0 => usize::try_from(c).unwrap_or(0),
        Some(c) => full.saturating_sub(usize::try_from(-c).unwrap_or(0)),
    };
    source.along_axis(ax, out_len, |lane| {
        let mut bits: Vec<u8> = lane
            .iter()
            .flat_map(|&byte| {
                (0..8).map(move |i| match bitorder {
                    BitOrder::Big => (byte >> (7 - i)) & 1,
                    BitOrder::Little => (byte >> i) & 1,
                })
            })
            .collect();
        bits.resize(out_len, 0);
        bits
    })
}
