//! `numpy.ndarray`: a shape, strides and an offset over a buffer that views share.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use crate::dtype::{DType, HasDType};
use crate::error::{NumError, Result};

mod data;
mod display;
mod index;
mod methods;
mod operators;
mod ops;
mod reduce;
mod shape;

pub use data::ArrayData;
pub use index::Idx;

/// Nested lists as `ndarray.tolist()` builds them.
#[derive(Clone, Debug, PartialEq)]
pub enum Nested<T> {
    /// An element.
    Item(T),
    /// A list of what is one dimension down.
    List(Vec<Nested<T>>),
}

/// `ndarray.flags`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Flags {
    /// The elements lie in C order without gaps.
    pub c_contiguous: bool,
    /// The elements lie in Fortran order without gaps.
    pub f_contiguous: bool,
    /// The array is the only user of its buffer, and all of it.
    pub owndata: bool,
    /// Always true here.
    pub writeable: bool,
}
pub use ops::broadcast_shapes;

/// NumPy's pairwise summation, for the statistics that add floats.
pub(crate) fn pairwise_sum_public<T: Clone + num_core::Zero + std::ops::Add<Output = T>>(
    a: &[T],
) -> T {
    reduce::pairwise_sum(a)
}

/// `axis` (negative from the end) as a position in `0..ndim`.
/// [`reduce::pairwise_by`] for the other modules.
pub(crate) fn pairwise_by_public<T: Clone + num_core::Zero + std::ops::Add<Output = T>>(
    n: usize,
    get: &impl Fn(usize) -> T,
) -> T {
    reduce::pairwise_by(n, get)
}

pub(crate) fn normalize_axis_public(axis: isize, ndim: usize) -> Result<usize> {
    shape::normalize_axis(axis, ndim)
}

/// The strides, in elements, of a C-contiguous array of this shape.
pub(crate) fn c_strides_of(shape: &[usize]) -> Vec<isize> {
    c_strides(shape)
}

/// An N-dimensional array of `T`.
///
/// Slicing, `transpose`, `reshape` of a contiguous array, `broadcast_to`, `squeeze` and `expand_dims` give *views*: another
/// `NdArray` over the same buffer, so that [`NdArray::fill`], [`NdArray::set`] and [`NdArray::assign`] through the view
/// change the array it came from (as in NumPy). `clone()` and [`NdArray::copy`] give an independent array.
///
/// Strides are counted in elements; [`NdArray::strides`] gives NumPy's, in bytes.
#[derive(Debug)]
pub struct NdArray<T> {
    buf: Rc<RefCell<Vec<T>>>,
    shape: Vec<usize>,
    strides: Vec<isize>,
    offset: usize,
    writeable: Cell<bool>,
}

/// The strides, in elements, of a C-contiguous array of this shape.
pub(crate) fn c_strides(shape: &[usize]) -> Vec<isize> {
    let mut strides = vec![0_isize; shape.len()];
    let mut step = 1_isize;
    for (stride, &n) in strides.iter_mut().zip(shape).rev() {
        *stride = step;
        step *= isize::try_from(n.max(1)).unwrap_or(isize::MAX);
    }
    strides
}

/// A shape written as a Python tuple: `(3,)`, `(2, 3)`, `()`.
pub(crate) fn shape_repr(shape: &[usize]) -> String {
    match shape {
        [n] => format!("({n},)"),
        _ => format!(
            "({})",
            shape
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// The offsets into the buffer of the elements of a layout, in C order.
fn offsets(shape: &[usize], strides: &[isize], offset: usize) -> Vec<usize> {
    let count: usize = shape.iter().product();
    let mut out = Vec::with_capacity(count);
    if count == 0 {
        return out;
    }
    let mut index = vec![0_usize; shape.len()];
    let mut position = isize::try_from(offset).unwrap_or(isize::MAX);
    for _ in 0..count {
        out.push(usize::try_from(position).unwrap_or(0));
        for axis in (0..shape.len()).rev() {
            index[axis] += 1;
            position += strides[axis];
            if index[axis] < shape[axis] {
                break;
            }
            position -= strides[axis] * isize::try_from(shape[axis]).unwrap_or(0);
            index[axis] = 0;
        }
    }
    out
}

impl<T> NdArray<T> {
    /// An array of this shape over `data`, which is in C order.
    ///
    /// # Errors
    /// `ValueError` if `data` does not have as many elements as the shape.
    pub fn from_vec(data: Vec<T>, shape: &[usize]) -> Result<Self> {
        let size: usize = shape.iter().product();
        if data.len() != size {
            return Err(NumError::value(format!(
                "cannot reshape array of size {} into shape {}",
                data.len(),
                shape_repr(shape)
            )));
        }
        Ok(Self {
            buf: Rc::new(RefCell::new(data)),
            strides: c_strides(shape),
            shape: shape.to_vec(),
            offset: 0,
            writeable: Cell::new(true),
        })
    }

    /// A one-dimensional array of these values: `numpy.array([...])`.
    #[must_use]
    pub fn from_values(data: Vec<T>) -> Self {
        let shape = [data.len()];
        Self::from_vec(data, &shape).unwrap_or_else(|_| unreachable!("the length is the size"))
    }

    /// An array of this shape, each element made from its index.
    pub fn from_fn(shape: &[usize], mut f: impl FnMut(&[usize]) -> T) -> Self {
        let size: usize = shape.iter().product();
        let mut data = Vec::with_capacity(size);
        let mut index = vec![0_usize; shape.len()];
        for _ in 0..size {
            data.push(f(&index));
            for axis in (0..shape.len()).rev() {
                index[axis] += 1;
                if index[axis] < shape[axis] {
                    break;
                }
                index[axis] = 0;
            }
        }
        Self::from_vec(data, shape).unwrap_or_else(|_| unreachable!("one element per index"))
    }

    /// A view with this shape and these strides (in elements, from the start of the array) over the same buffer; an error
    /// if some element it would reach lies outside the buffer.
    pub(crate) fn strided_view(&self, shape: Vec<usize>, strides: Vec<isize>) -> Result<Self> {
        let len = isize::try_from(self.buf.borrow().len()).unwrap_or(isize::MAX);
        let start = isize::try_from(self.offset).unwrap_or(0);
        if shape.iter().all(|&n| n > 0) {
            let (mut lo, mut hi) = (start, start);
            for (&n, &st) in shape.iter().zip(&strides) {
                let reach = isize::try_from(n - 1).unwrap_or(0) * st;
                if reach < 0 { lo += reach } else { hi += reach }
            }
            if lo < 0 || hi >= len {
                return Err(NumError::value(
                    "the strided view would reach outside the array's buffer",
                ));
            }
        }
        Ok(self.with_layout(shape, strides, self.offset))
    }

    /// A view with this layout over the same buffer.
    pub(crate) fn with_layout(
        &self,
        shape: Vec<usize>,
        strides: Vec<isize>,
        offset: usize,
    ) -> Self {
        Self {
            buf: Rc::clone(&self.buf),
            shape,
            strides,
            offset,
            writeable: Cell::new(self.writeable.get()),
        }
    }

    /// `ndarray.shape`.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// `ndarray.ndim`.
    #[must_use]
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// `ndarray.size`: the number of elements.
    #[must_use]
    pub fn size(&self) -> usize {
        self.shape.iter().product()
    }

    /// `len(a)`: the length of the first axis.
    ///
    /// # Errors
    /// `TypeError` for a zero-dimensional array.
    pub fn len(&self) -> Result<usize> {
        self.shape
            .first()
            .copied()
            .ok_or_else(|| NumError::new(crate::error::ErrorKind::Type, "len() of unsized object"))
    }

    /// Whether it has no elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.size() == 0
    }

    /// `ndarray.itemsize`: bytes per element.
    #[must_use]
    pub const fn itemsize(&self) -> usize {
        std::mem::size_of::<T>()
    }

    /// `ndarray.nbytes`.
    #[must_use]
    pub fn nbytes(&self) -> usize {
        self.size() * self.itemsize()
    }

    /// `ndarray.strides`: bytes to step along each axis.
    #[must_use]
    pub fn strides(&self) -> Vec<isize> {
        let item = isize::try_from(self.itemsize()).unwrap_or(isize::MAX);
        self.strides.iter().map(|s| s * item).collect()
    }

    /// The strides in elements.
    #[must_use]
    pub fn element_strides(&self) -> &[isize] {
        &self.strides
    }

    /// `ndarray.flags.c_contiguous`: the elements lie in C order without gaps.
    #[must_use]
    pub fn is_c_contiguous(&self) -> bool {
        let mut expected = 1_isize;
        for (&n, &stride) in self.shape.iter().zip(&self.strides).rev() {
            if n != 1 && stride != expected {
                return self.size() == 0;
            }
            expected *= isize::try_from(n).unwrap_or(0);
        }
        true
    }

    /// The axis along which neighbouring elements are closest in memory (the one NumPy's inner loop runs over): the smallest
    /// stride among axes longer than one, the last such axis on a tie.
    #[must_use]
    pub fn fastest_axis(&self) -> usize {
        let mut best: Option<(usize, isize)> = None;
        for (d, (&n, &st)) in self.shape.iter().zip(&self.strides).enumerate() {
            if n > 1 && best.is_none_or(|(_, b)| st.abs() <= b) {
                best = Some((d, st.abs()));
            }
        }
        best.map_or_else(|| self.shape.len().saturating_sub(1), |(d, _)| d)
    }

    /// `ndarray.flags.f_contiguous`: the elements lie in Fortran order without gaps.
    #[must_use]
    pub fn is_f_contiguous(&self) -> bool {
        let mut expected = 1_isize;
        for (&n, &stride) in self.shape.iter().zip(&self.strides) {
            if n != 1 && stride != expected {
                return self.size() == 0;
            }
            expected *= isize::try_from(n).unwrap_or(0);
        }
        true
    }

    /// `ndarray.view()`: another array over the same buffer.
    #[must_use]
    pub fn view(&self) -> Self {
        self.with_layout(self.shape.clone(), self.strides.clone(), self.offset)
    }

    /// `numpy.shares_memory`: whether the two are over the same buffer.
    #[must_use]
    pub fn shares_memory_with(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.buf, &other.buf)
    }

    pub(crate) fn same_buffer<U>(&self, other: &NdArray<U>) -> bool {
        std::ptr::addr_eq(Rc::as_ptr(&self.buf), Rc::as_ptr(&other.buf))
    }

    pub(crate) fn offsets(&self) -> Vec<usize> {
        offsets(&self.shape, &self.strides, self.offset)
    }

    /// `ndarray.setflags(write=...)`: makes the array (not the views already taken from it) read-only or writeable.
    pub fn setflags(&self, write: Option<bool>) {
        if let Some(w) = write {
            self.writeable.set(w);
        }
    }

    pub(crate) fn ensure_writeable(&self) -> Result<()> {
        if self.writeable.get() {
            Ok(())
        } else {
            Err(NumError::value("assignment destination is read-only"))
        }
    }

    /// `ndarray.base`: the whole buffer, as a one-dimensional array, if this array is a view of (part of) it; `None` for
    /// an array that has a buffer to itself.
    #[must_use]
    pub fn base(&self) -> Option<Self> {
        let whole = self.buf.borrow().len();
        if Rc::strong_count(&self.buf) == 1 && self.offset == 0 && whole == self.size() {
            None
        } else {
            Some(Self {
                buf: Rc::clone(&self.buf),
                shape: vec![whole],
                strides: vec![1],
                offset: 0,
                writeable: Cell::new(self.writeable.get()),
            })
        }
    }

    /// `ndarray.dtype`.
    #[must_use]
    pub fn dtype(&self) -> DType
    where
        T: HasDType,
    {
        T::dtype()
    }
}

/// The elements of an array in C order: borrowed from the buffer when it lies that way, else a copy.
pub(crate) enum CData<'a, T> {
    /// The buffer itself.
    Borrowed(std::cell::Ref<'a, [T]>),
    /// A gathered copy.
    Owned(Vec<T>),
}

impl<T> std::ops::Deref for CData<'_, T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        match self {
            Self::Borrowed(r) => r,
            Self::Owned(v) => v,
        }
    }
}

impl<T: Clone> NdArray<T> {
    /// The elements in C order without a copy when the array is C-contiguous.
    pub(crate) fn c_data(&self) -> CData<'_, T> {
        if self.is_c_contiguous() {
            let (start, n) = (self.offset, self.size());
            CData::Borrowed(std::cell::Ref::map(self.buf.borrow(), |b| {
                &b[start..start + n]
            }))
        } else {
            CData::Owned(self.to_vec())
        }
    }

    /// `ndarray.tolist()` flattened: the elements in C order.
    #[must_use]
    pub fn to_vec(&self) -> Vec<T> {
        let mut out = Vec::with_capacity(self.size());
        self.append_to(&mut out);
        out
    }

    /// [`Self::append_to`] for a matrix (not empty) whose rows are far apart in memory, over the buffer `buf`.
    #[cfg(not(feature = "unsafe"))]
    fn append_transposed(&self, buf: &[T], out: &mut Vec<T>) {
        let (start, size) = (out.len(), self.size());
        out.resize(start + size, buf[self.offset].clone());
        self.for_each_tile_row(buf, &mut out[start..], |slot, value| slot.clone_from(value));
    }

    /// [`Self::append_to`] for a matrix (not empty) whose rows are far apart in memory, over the buffer `buf`: written into
    /// the spare capacity of `out`, with no pass that fills it first.
    #[cfg(feature = "unsafe")]
    fn append_transposed(&self, buf: &[T], out: &mut Vec<T>) {
        let (start, size) = (out.len(), self.size());
        out.reserve(size);
        self.for_each_tile_row(buf, &mut out.spare_capacity_mut()[..size], |slot, value| {
            slot.write(value.clone());
        });
        // SAFETY: `reserve` made room for `size` more elements, and `for_each_tile_row` has written every one of them: its
        // tiles cover each row and column of the `n0` by `n1 = size / n0` matrix, so each of the `size` slots. Should a
        // `clone` panic the length is unchanged and what was written is only leaked.
        unsafe { out.set_len(start + size) };
    }

    /// Calls `put(&mut dst[i * n1 + j], element (i, j))` for every element of the `n0` by `n1` matrix, in tiles of 32 by 32:
    /// the source lines that one row of a tile reads are read again by the next rows while they are still in the cache.
    #[inline(always)]
    fn for_each_tile_row<D>(&self, buf: &[T], dst: &mut [D], put: impl Fn(&mut D, &T)) {
        const TILE: usize = 32;
        let (n0, n1) = (self.shape[0], self.shape[1]);
        let (s0, s1) = (self.strides[0], self.strides[1]);
        let origin = isize::try_from(self.offset).unwrap_or(0);
        // the lowest and highest index of the layout, checked once: every element lies between them
        let reach = |n: usize, s: isize| isize::try_from(n - 1).unwrap_or(isize::MAX) * s;
        let (r0, r1) = (reach(n0, s0), reach(n1, s1));
        assert!(
            origin + r0.min(0) + r1.min(0) >= 0
                && usize::try_from(origin + r0.max(0) + r1.max(0)).is_ok_and(|hi| hi < buf.len()),
            "a view reaches outside its buffer"
        );
        for i0 in (0..n0).step_by(TILE) {
            for j0 in (0..n1).step_by(TILE) {
                let j1 = (j0 + TILE).min(n1);
                for i in i0..(i0 + TILE).min(n0) {
                    let mut q = origin
                        + isize::try_from(i).unwrap_or(0) * s0
                        + isize::try_from(j0).unwrap_or(0) * s1;
                    for r in &mut dst[i * n1 + j0..i * n1 + j1] {
                        #[cfg(not(feature = "unsafe"))]
                        let value = &buf[q as usize];
                        // SAFETY: `q` is the index of element `(i, j)` of the matrix for an `i < n0` and a `j < n1`, so it
                        // lies between the lowest and the highest index of the layout, which the `assert!` above has
                        // checked to be inside `buf`.
                        #[cfg(feature = "unsafe")]
                        let value = unsafe { buf.get_unchecked(q as usize) };
                        put(r, value);
                        q = q.wrapping_add(s1);
                    }
                }
            }
        }
    }

    /// The elements in C order, appended to `out`.
    pub(crate) fn append_to(&self, out: &mut Vec<T>) {
        let buf = self.buf.borrow();
        let size = self.size();
        if size == 0 {
            return;
        }
        if self.is_c_contiguous() {
            out.extend_from_slice(&buf[self.offset..self.offset + size]);
            return;
        }
        let nd = self.ndim();
        // a transposed matrix: the last axis is not the one that is close together in memory, so a row of the result reads one
        // element from each of many lines of the source.
        if nd == 2
            && size >= 4096
            && self.strides[1].unsigned_abs() > self.strides[0].unsigned_abs()
            && self.strides[0] != 0
        {
            self.append_transposed(&buf, out);
            return;
        }
        // walk the outer axes with an odometer and gather each run along the last axis in a tight loop
        let (inner_n, inner_stride) = (self.shape[nd - 1], self.strides[nd - 1]);
        let outer = size / inner_n;
        let mut index = vec![0_usize; nd - 1];
        let mut position = isize::try_from(self.offset).unwrap_or(0);
        for _ in 0..outer {
            let p = usize::try_from(position).unwrap_or(0);
            match inner_stride {
                1 => out.extend_from_slice(&buf[p..p + inner_n]),
                0 => out.extend(std::iter::repeat_n(buf[p].clone(), inner_n)),
                -1 => out.extend(buf[p + 1 - inner_n..=p].iter().rev().cloned()),
                stride => {
                    let mut q = position;
                    for _ in 0..inner_n {
                        out.push(buf[usize::try_from(q).unwrap_or(0)].clone());
                        q += stride;
                    }
                }
            }
            for axis in (0..nd - 1).rev() {
                index[axis] += 1;
                position += self.strides[axis];
                if index[axis] < self.shape[axis] {
                    break;
                }
                position -= self.strides[axis] * isize::try_from(self.shape[axis]).unwrap_or(0);
                index[axis] = 0;
            }
        }
    }

    /// Runs `f` on the elements as they lie in the buffer when the array is C- or Fortran-contiguous (no copy), else `None`.
    pub(crate) fn with_contiguous<R>(&self, f: impl FnOnce(&[T]) -> R) -> Option<R> {
        if self.is_c_contiguous() || self.is_f_contiguous() {
            let buf = self.buf.borrow();
            Some(f(&buf[self.offset..self.offset + self.size()]))
        } else {
            None
        }
    }

    /// The elements in the order they lie in memory, for an array that is C- or Fortran-contiguous (C order otherwise).
    #[must_use]
    pub fn to_vec_memory_order(&self) -> Vec<T> {
        if self.is_f_contiguous() && !self.is_c_contiguous() {
            self.t().to_vec()
        } else {
            self.to_vec()
        }
    }

    /// `ndarray.copy()`: an independent, C-contiguous array.
    #[must_use]
    pub fn copy(&self) -> Self {
        Self::from_vec(self.to_vec(), &self.shape).unwrap_or_else(|_| unreachable!("same shape"))
    }

    /// A Fortran-ordered copy (`numpy.asfortranarray`): the same elements, stored column by column.
    #[must_use]
    pub fn to_fortran(&self) -> Self {
        let data = self.t().to_vec();
        let mut strides = vec![1_isize; self.shape.len()];
        for d in 1..self.shape.len() {
            strides[d] = strides[d - 1] * isize::try_from(self.shape[d - 1].max(1)).unwrap_or(1);
        }
        Self {
            buf: Rc::new(RefCell::new(data)),
            shape: self.shape.clone(),
            strides,
            offset: 0,
            writeable: Cell::new(true),
        }
    }

    /// `ndarray.fill(value)`: every element of this array (or view) becomes `value`.
    ///
    /// # Errors
    /// `ValueError` if the array is read-only (see [`NdArray::setflags`]).
    pub fn fill(&self, value: T) -> Result<()> {
        self.ensure_writeable()?;
        let mut buf = self.buf.borrow_mut();
        for o in self.offsets() {
            buf[o] = value.clone();
        }
        Ok(())
    }

    /// `ndarray.item()`: the only element of a one-element array.
    ///
    /// # Errors
    /// `ValueError` unless the array has exactly one element.
    pub fn item(&self) -> Result<T> {
        if self.size() == 1 {
            Ok(self.buf.borrow()[self.offset].clone())
        } else {
            Err(NumError::value(
                "can only convert an array of size 1 to a Python scalar",
            ))
        }
    }

    /// The elements converted by a plain `as` for the pairs of types where the conversion cannot fail.
    fn cast_fast<U: 'static>(&self) -> Option<Vec<U>>
    where
        T: 'static,
    {
        use std::any::Any;
        macro_rules! pair {
            ($from:ty, $to:ty) => {
                if std::any::TypeId::of::<T>() == std::any::TypeId::of::<$from>()
                    && std::any::TypeId::of::<U>() == std::any::TypeId::of::<$to>()
                {
                    let typed = (self as &dyn Any).downcast_ref::<NdArray<$from>>()?;
                    let src = typed.c_data();
                    let out: Vec<$to> = src.iter().map(|&x| x as $to).collect();
                    let out: Box<dyn Any> = Box::new(out);
                    return out.downcast::<Vec<U>>().ok().map(|b| *b);
                }
            };
        }
        pair!(f64, f32);
        pair!(f32, f64);
        pair!(i64, f64);
        pair!(i32, f64);
        pair!(i64, f32);
        pair!(i32, f32);
        pair!(u8, f64);
        pair!(f64, f64);
        pair!(f32, f32);
        // float to integer: a plain `as` loop (which truncates, as the checked cast does) once one pass has seen that every
        // value is in range and not NaN; otherwise the checked cast reports the value that does not fit
        macro_rules! checked {
            ($from:ty, $to:ty, $lo:expr, $hi:expr) => {
                if std::any::TypeId::of::<T>() == std::any::TypeId::of::<$from>()
                    && std::any::TypeId::of::<U>() == std::any::TypeId::of::<$to>()
                {
                    let typed = (self as &dyn Any).downcast_ref::<NdArray<$from>>()?;
                    let src = typed.c_data();
                    let mut ok = true;
                    for &x in src.iter() {
                        ok &= x > $lo && x < $hi;
                    }
                    if !ok {
                        return None;
                    }
                    let out: Vec<$to> = src.iter().map(|&x| x as $to).collect();
                    let out: Box<dyn Any> = Box::new(out);
                    return out.downcast::<Vec<U>>().ok().map(|b| *b);
                }
            };
        }
        // f64 to i64 of values below 2^51 in size: the truncated value plus 1.5 * 2^52 holds the integer in its low bits, which
        // vectorises (a conversion to a 64 bit integer does not, before AVX-512)
        if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>()
            && std::any::TypeId::of::<U>() == std::any::TypeId::of::<i64>()
        {
            const MAGIC: f64 = 6_755_399_441_055_744.0;
            let typed = (self as &dyn Any).downcast_ref::<NdArray<f64>>()?;
            let src = typed.c_data();
            let mut small = true;
            for &x in src.iter() {
                small &= x.abs() < 2_251_799_813_685_248.0; // false for NaN
            }
            if small {
                let out: Vec<i64> = src
                    .iter()
                    .map(|&x| (x.trunc() + MAGIC).to_bits().wrapping_sub(MAGIC.to_bits()) as i64)
                    .collect();
                let out: Box<dyn Any> = Box::new(out);
                return out.downcast::<Vec<U>>().ok().map(|b| *b);
            }
        }
        checked!(
            f64,
            i64,
            -9.223_372_036_854_775e18,
            9.223_372_036_854_775e18
        );
        checked!(f64, i32, -2_147_483_648.0, 2_147_483_648.0);
        checked!(f32, i32, -2_147_483_000.0, 2_147_483_000.0);
        None
    }

    /// `ndarray.astype(...)`: the elements converted to another type.
    ///
    /// # Errors
    /// `ValueError` if an element does not fit the new type (NumPy would wrap or give `nan`).
    pub fn astype<U: num_core::NumCast + 'static>(&self) -> Result<NdArray<U>>
    where
        T: num_core::NumCast + 'static,
    {
        // the common conversions between floats and from integers to floats always succeed: plain `as` loops
        if let Some(data) = self.cast_fast::<U>() {
            return NdArray::from_vec(data, &self.shape);
        }
        let data = self
            .to_vec()
            .into_iter()
            .map(num_core::cast::<T, U>)
            .collect::<Option<Vec<U>>>()
            .ok_or_else(|| NumError::value("value cannot be converted"))?;
        NdArray::from_vec(data, &self.shape)
    }
}

impl<T: Clone> Clone for NdArray<T> {
    /// An independent copy; use [`NdArray::view`] to share the buffer.
    fn clone(&self) -> Self {
        self.copy()
    }
}

impl<T: PartialEq> PartialEq for NdArray<T> {
    /// Same shape and equal elements. (NumPy's `==` is elementwise: see [`crate::ndarray::NdArray::equal`].)
    fn eq(&self, other: &Self) -> bool {
        if self.shape != other.shape {
            return false;
        }
        let (a, b) = (self.buf.borrow(), other.buf.borrow());
        self.offsets()
            .into_iter()
            .zip(other.offsets())
            .all(|(i, j)| a[i] == b[j])
    }
}

#[cfg(test)]
mod astype_tests {
    use super::*;

    #[test]
    fn f64_to_i64_by_the_fast_loop_matches_as() {
        let vals = [
            0.0,
            -0.0,
            0.5,
            -0.5,
            1.9999999999999998,
            -1.9999999999999998,
            2.5,
            -2.5,
            123_456_789.987,
            -123_456_789.987,
            2_251_799_813_685_247.0,
            -2_251_799_813_685_247.0,
            2_251_799_813_685_248.0, // the first value that the slower loop takes
            -2_251_799_813_685_248.0,
            4.5e15,
            -9.0e18,
            9.0e18,
            1e-300,
            5e-324,
        ];
        for v in vals {
            let a = NdArray::from_values(vec![v, 1.0, -3.7]);
            let got = a.astype::<i64>().unwrap().to_vec();
            assert_eq!(got, [v as i64, 1, -3], "{v}");
        }
        let many: Vec<f64> = (0..1000).map(|i| (f64::from(i) - 500.0) * 1.37).collect();
        let a = NdArray::from_values(many.clone());
        assert_eq!(
            a.astype::<i64>().unwrap().to_vec(),
            many.iter().map(|&x| x as i64).collect::<Vec<_>>()
        );
        // not contiguous, empty, and the values that do not fit
        let m = NdArray::from_vec(vec![1.5, -2.5, 3.5, -4.5], &[2, 2]).unwrap();
        assert_eq!(m.t().astype::<i64>().unwrap().to_vec(), [1, 3, -2, -4]);
        let e: NdArray<f64> = NdArray::from_values(vec![]);
        assert!(e.astype::<i64>().unwrap().to_vec().is_empty());
        assert!(
            NdArray::from_values(vec![1.0, f64::NAN])
                .astype::<i64>()
                .is_err()
        );
        assert!(
            NdArray::from_values(vec![f64::INFINITY])
                .astype::<i64>()
                .is_err()
        );
        assert!(NdArray::from_values(vec![1e19]).astype::<i64>().is_err());
    }
}

#[cfg(test)]
mod transposed_copy_tests {
    use super::*;

    #[test]
    fn every_element_of_a_transposed_copy_is_where_it_belongs() {
        // below and above the size from which the copy is tiled, sides that are not whole tiles, a single row or column
        for (r, c) in [
            (0, 5),
            (1, 1),
            (64, 64),
            (63, 66),
            (1, 5000),
            (5000, 1),
            (129, 33),
        ] {
            let a =
                NdArray::from_vec((0..r * c).map(|i| i.to_string()).collect(), &[r, c]).unwrap();
            let got = a.t().to_vec();
            assert_eq!(got.len(), r * c);
            for (p, v) in got.iter().enumerate() {
                let (i, j) = (p / r.max(1), p % r.max(1));
                assert_eq!(v, &(j * c + i).to_string(), "{r} {c} {p}");
            }
            // a view with negative strides
            let back = crate::flip(&a, None).unwrap().t().to_vec();
            assert!(back.iter().eq(got.iter().rev()), "{r} {c}");
        }
    }
}
