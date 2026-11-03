//! Integer indexes, as Python takes them: negative ones count from the end.

/// An integer type that can index a list.
///
/// All the primitive integers do. A value too large for `isize` saturates, which is out of range for every list.
pub trait PyInt: Copy {
    /// The value as a signed index.
    fn to_isize(self) -> isize;
}

macro_rules! impl_pyint {
    (signed: $($t:ty),*) => {$(
        impl PyInt for $t {
            fn to_isize(self) -> isize {
                isize::try_from(self).unwrap_or(if self < 0 { isize::MIN } else { isize::MAX })
            }
        }
    )*};
    (unsigned: $($t:ty),*) => {$(
        impl PyInt for $t {
            fn to_isize(self) -> isize {
                isize::try_from(self).unwrap_or(isize::MAX)
            }
        }
    )*};
}

impl_pyint!(signed: i8, i16, i32, i64, i128, isize);
impl_pyint!(unsigned: u8, u16, u32, u64, u128, usize);

fn len_isize(len: usize) -> isize {
    isize::try_from(len).unwrap_or(isize::MAX)
}

/// The position `i` stands for in a list of `len` elements, if it is inside: `-1` is the last element.
pub(crate) fn position(len: usize, i: isize) -> Option<usize> {
    let j = if i < 0 { i + len_isize(len) } else { i };
    if j < 0 || j >= len_isize(len) {
        None
    } else {
        usize::try_from(j).ok()
    }
}

/// The position `i` stands for, clamped into `0..=len` (the way `insert`, `index(x, start, end)` and slices read an index).
pub(crate) fn clamp(len: usize, i: isize) -> usize {
    let j = if i < 0 { i + len_isize(len) } else { i };
    usize::try_from(j.max(0)).map_or(len, |p| p.min(len))
}
