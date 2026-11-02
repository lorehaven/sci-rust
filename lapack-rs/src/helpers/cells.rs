//! Strided views over one flat slice, so that two "vectors" living in the same
//! array can be handed to a kernel without copying them out.
//!
//! The translated routines pass `A( I, J )`-style sub-arrays by copying them
//! (`win.rs`). A kernel written against [`Vec1`] instead reads and writes the
//! parent array in place; [`CellView`] lets several views of one slice coexist
//! (they share `&[Cell<T>]`), which is what `DLARTV( n, AB(..), inca,
//! AB(..), inca, WORK(..), WORK(..), incc )` needs.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::collapsible_if,
    clippy::missing_const_for_fn
)]

use std::cell::Cell;

use fortran_array::prelude::*;

/// A 1-based vector of `T` that can be read and written element by element.
pub trait Vec1<T: Copy> {
    /// Element `i` (1-based).
    fn at(&self, i: i32) -> T;
    /// Sets element `i` (1-based).
    fn put(&mut self, i: i32, v: T);
}

impl<T: Number> Vec1<T> for FortranArray<T> {
    #[inline]
    fn at(&self, i: i32) -> T {
        self[i]
    }
    #[inline]
    fn put(&mut self, i: i32, v: T) {
        self[i] = v;
    }
}

/// The elements of `d` as shareable cells.
pub fn cells_of<T>(d: &mut [T]) -> &[Cell<T>] {
    Cell::from_mut(d).as_slice_of_cells()
}

/// Element `i` (1-based) of the view is `cells[off + i - 1]`; reads outside
/// the slice give zero and writes outside it are dropped, as the zero-padded
/// windows of `win.rs` do.
pub struct CellView<'a, T> {
    cells: &'a [Cell<T>],
    off: i64,
}

impl<'a, T> CellView<'a, T> {
    /// A view whose first element is `cells[off]` (0-based `off`).
    #[must_use]
    pub fn new(cells: &'a [Cell<T>], off: i32) -> Self {
        Self {
            cells,
            off: i64::from(off),
        }
    }
}

impl<T: Copy + Default> Vec1<T> for CellView<'_, T> {
    #[inline]
    fn at(&self, i: i32) -> T {
        let k = self.off + i64::from(i) - 1;
        if k >= 0 {
            self.cells
                .get(k as usize)
                .map_or_else(T::default, Cell::get)
        } else {
            T::default()
        }
    }
    #[inline]
    fn put(&mut self, i: i32, v: T) {
        let k = self.off + i64::from(i) - 1;
        if k >= 0 {
            if let Some(c) = self.cells.get(k as usize) {
                c.set(v);
            }
        }
    }
}

/// Whether the `n` elements `off, off + inc, ...` (0-based) all lie inside an array of `len`.
#[must_use]
pub fn inside(len: usize, off: i32, inc: i32, n: i32) -> bool {
    if n <= 0 {
        return true;
    }
    // a negative position wraps to a huge unsigned one and fails the comparison with `len`
    let first = i64::from(off);
    let last = first + i64::from(n - 1) * i64::from(inc);
    (first as u64) < len as u64 && (last as u64) < len as u64
}

/// [`CellView`] for vectors known to lie inside the array: plain indexing, no defaults.
pub struct FastView<'a, T> {
    cells: &'a [Cell<T>],
    off: isize,
}

impl<'a, T> FastView<'a, T> {
    #[must_use]
    pub const fn new(cells: &'a [Cell<T>], off: i32) -> Self {
        Self {
            cells,
            off: off as isize,
        }
    }
}

impl<T: Copy> Vec1<T> for FastView<'_, T> {
    #[inline]
    fn at(&self, i: i32) -> T {
        self.cells[(self.off + i as isize - 1) as usize].get()
    }
    #[inline]
    fn put(&mut self, i: i32, v: T) {
        self.cells[(self.off + i as isize - 1) as usize].set(v);
    }
}
