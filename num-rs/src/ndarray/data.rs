//! Moving an array to another thread.
//!
//! An [`NdArray`] is not `Send`: views share one buffer behind `Rc<RefCell<..>>`, so that writing through a view changes the
//! array it came from, as in NumPy, and two threads could write the same element. [`ArrayData`] is the other half of the
//! arrangement: a shape and a `Vec` of elements that nobody else holds. It is `Send` (and `Sync`) when the element type is,
//! so an array is turned into one, moved to a worker, worked on there (as a slice, or wrapped in an `NdArray` of the worker's
//! own), and sent back the same way.
//!
//! ```
//! use num_rs::prelude::*;
//!
//! let a = arange(0.0_f64, 6.0, 1.0).unwrap().reshape(&[2, 3]).unwrap();
//! let data = a.into_data(); // no copy: the array owned its whole buffer
//! let doubled = std::thread::spawn(move || {
//!     let mut data = data;
//!     data.as_mut_slice().iter_mut().for_each(|x| *x *= 2.0);
//!     data
//! })
//! .join()
//! .unwrap();
//! let b = doubled.into_array().unwrap();
//! assert_eq!(b.to_vec(), [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]);
//! ```
//!
//! # Settings are per thread
//!
//! Three pieces of global state are thread-local here, where NumPy's are process-wide: the floating-point error settings
//! (`errstate`, `seterr`), the print options (`set_printoptions`, `printoptions`) and the global random generator
//! (`random::seed`, `random::standard_normal`, ...). A worker thread starts with the defaults (divide, overflow and
//! invalid operations warn, NumPy's print options, a generator seeded from the operating system) and does not see what the
//! thread that spawned it set: set them inside the worker if it needs them, and seed the generator there. The thread
//! count of the threaded kernels ([`set_num_threads`](crate::set_num_threads), or the environment variable
//! `NUM_RS_THREADS`) is the exception: it is one setting for the whole process.
//!
//! ```
//! use num_rs::prelude::*;
//!
//! let _quiet = errstate(Some(ErrMode::Ignore), None, None, None, None); // this thread only
//! let seen_by_worker = std::thread::spawn(|| geterr().divide).join().unwrap();
//! assert_eq!(seen_by_worker, ErrMode::Warn); // the default, not Ignore
//! assert_eq!(geterr().divide, ErrMode::Ignore);
//! ```

use std::cell::RefCell;
use std::rc::Rc;

use super::NdArray;
use crate::error::{NumError, Result};

/// The elements of an array in C order and its shape, owned: the form in which an array crosses a thread boundary.
#[derive(Clone, Debug, PartialEq)]
pub struct ArrayData<T> {
    data: Vec<T>,
    shape: Vec<usize>,
}

impl<T> ArrayData<T> {
    /// Elements in C order with the shape they form.
    ///
    /// # Errors
    /// `ValueError` if `data` does not have as many elements as the shape.
    pub fn new(data: Vec<T>, shape: &[usize]) -> Result<Self> {
        let size: usize = shape.iter().product();
        if data.len() != size {
            return Err(NumError::value(format!(
                "cannot reshape array of size {} into shape {shape:?}",
                data.len()
            )));
        }
        Ok(Self {
            data,
            shape: shape.to_vec(),
        })
    }

    /// The shape.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// The number of elements.
    #[must_use]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Whether there are no elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// The elements in C order.
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    /// The elements in C order, to write: split it with `chunks_mut` to give every thread its part.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// The elements and the shape.
    #[must_use]
    pub fn into_parts(self) -> (Vec<T>, Vec<usize>) {
        (self.data, self.shape)
    }

    /// An array over these elements (a new buffer of its own).
    ///
    /// # Errors
    /// Never in practice: the elements fit the shape by construction.
    pub fn into_array(self) -> Result<NdArray<T>> {
        NdArray::from_vec(self.data, &self.shape)
    }
}

impl<T: Clone> NdArray<T> {
    /// A copy of the elements in C order, in the form that can be sent to another thread.
    #[must_use]
    pub fn to_data(&self) -> ArrayData<T> {
        ArrayData {
            data: self.to_vec(),
            shape: self.shape.clone(),
        }
    }

    /// The elements in C order, in the form that can be sent to another thread. An array that has its buffer to itself
    /// (no view of it is alive) and is all of it hands the buffer over without a copy; any other array is copied, as
    /// [`NdArray::to_data`] does.
    #[must_use]
    pub fn into_data(self) -> ArrayData<T> {
        let whole = self.offset == 0
            && self.is_c_contiguous()
            && Rc::strong_count(&self.buf) == 1
            && self.buf.borrow().len() == self.size();
        if !whole {
            return self.to_data();
        }
        let Self { buf, shape, .. } = self;
        let data =
            Rc::try_unwrap(buf).map_or_else(|shared| shared.borrow().clone(), RefCell::into_inner);
        ArrayData { data, shape }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn is_send_and_sync<X: Send + Sync>() {}

    #[test]
    fn array_data_is_send_and_sync() {
        is_send_and_sync::<ArrayData<f64>>();
        is_send_and_sync::<ArrayData<i64>>();
    }

    #[test]
    fn round_trip_through_a_thread_keeps_shape_and_values() {
        let a = NdArray::from_vec((0..12).map(f64::from).collect(), &[3, 4]).unwrap();
        let sent = a.into_data();
        assert_eq!(sent.shape(), &[3, 4]);
        let back = std::thread::spawn(move || {
            let mut d = sent;
            for x in d.as_mut_slice() {
                *x += 1.0;
            }
            d
        })
        .join()
        .unwrap()
        .into_array()
        .unwrap();
        assert_eq!(back.shape(), &[3, 4]);
        assert_eq!(back.to_vec(), (1..13).map(f64::from).collect::<Vec<_>>());
    }

    #[test]
    fn a_view_or_a_shared_buffer_is_copied_not_taken() {
        let a = NdArray::from_vec((0..6).map(i64::from).collect(), &[2, 3]).unwrap();
        let view = a.t();
        let data = a.clone().into_data(); // clone is independent: still the whole buffer
        assert_eq!(data.as_slice(), &[0, 1, 2, 3, 4, 5]);
        let from_view = view.into_data(); // a transposed view: C order of the view, a copy
        assert_eq!(from_view.shape(), &[3, 2]);
        assert_eq!(from_view.as_slice(), &[0, 3, 1, 4, 2, 5]);
        assert_eq!(a.to_vec(), [0, 1, 2, 3, 4, 5]); // the original is untouched
    }

    #[test]
    fn new_checks_the_length() {
        assert!(ArrayData::new(vec![1, 2, 3], &[2, 2]).is_err());
        assert_eq!(ArrayData::new(vec![1, 2, 3, 4], &[2, 2]).unwrap().len(), 4);
        assert!(ArrayData::<f64>::new(vec![], &[0, 3]).unwrap().is_empty());
    }
}
