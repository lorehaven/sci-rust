//! `numpy.lib`: the namespace of the library functions. Most of them live at the top level here as in `numpy`; this module
//! has the submodules (`array_utils`, `stride_tricks`, `format`, `npyio`, `scimath`) and re-exports the classes.

pub use crate::iterators::{Arrayterator, NumpyVersion};

/// `numpy.lib.array_utils`.
pub mod array_utils {
    use crate::error::{NumError, Result};

    /// `numpy.lib.array_utils.normalize_axis_index(axis, ndim, msg_prefix)`: a negative axis counted from the end.
    ///
    /// # Errors
    /// `AxisError` if the axis is out of range.
    pub fn normalize_axis_index(
        axis: isize,
        ndim: usize,
        msg_prefix: Option<&str>,
    ) -> Result<usize> {
        crate::ndarray::normalize_axis_public(axis, ndim).map_err(|_| {
            let e = crate::exceptions::AxisError {
                axis,
                ndim,
                msg_prefix: msg_prefix.map(str::to_string),
            };
            NumError::from(e)
        })
    }

    /// `numpy.lib.array_utils.normalize_axis_tuple(axis, ndim, argname, allow_duplicate)`.
    ///
    /// # Errors
    /// `AxisError` for an axis out of range, `ValueError` for a repeated axis (unless allowed).
    pub fn normalize_axis_tuple(
        axis: &[isize],
        ndim: usize,
        argname: Option<&str>,
        allow_duplicate: bool,
    ) -> Result<Vec<usize>> {
        let out = axis
            .iter()
            .map(|&a| normalize_axis_index(a, ndim, argname))
            .collect::<Result<Vec<_>>>()?;
        if !allow_duplicate {
            let mut seen = out.clone();
            seen.sort_unstable();
            seen.dedup();
            if seen.len() != out.len() {
                return Err(NumError::value(match argname {
                    Some(name) => format!("repeated axis in `{name}` argument"),
                    None => "repeated axis".to_string(),
                }));
            }
        }
        Ok(out)
    }
}

/// `numpy.lib.stride_tricks`.
pub mod stride_tricks {
    pub use crate::ndarray::broadcast_shapes;
    pub use crate::{broadcast_arrays, broadcast_to};

    use crate::error::{NumError, Result};
    use crate::ndarray::NdArray;

    /// `numpy.lib.stride_tricks.sliding_window_view(x, window_shape, axis)`: a view of all the windows of the given shape;
    /// the window axes come last.
    ///
    /// # Errors
    /// `ValueError` for a window larger than the array, or mismatched `axis` and `window_shape`.
    pub fn sliding_window_view<T: Clone>(
        x: &NdArray<T>,
        window_shape: &[usize],
        axis: Option<&[isize]>,
    ) -> Result<NdArray<T>> {
        let axes: Vec<usize> = match axis {
            None => {
                if window_shape.len() != x.ndim() {
                    return Err(NumError::value(format!(
                        "Since axis is `None`, must provide window_shape for all dimensions of `x`; got {} window_shape elements and `x.ndim` is {}.",
                        window_shape.len(),
                        x.ndim()
                    )));
                }
                (0..x.ndim()).collect()
            }
            Some(a) => {
                if a.len() != window_shape.len() {
                    return Err(NumError::value(format!(
                        "Must provide matching length window_shape and axis; got {} window_shape elements and {} axes elements.",
                        window_shape.len(),
                        a.len()
                    )));
                }
                a.iter()
                    .map(|&i| crate::ndarray::normalize_axis_public(i, x.ndim()))
                    .collect::<Result<_>>()?
            }
        };
        let step = x
            .strides()
            .iter()
            .map(|s| s / isize::try_from(x.itemsize()).unwrap_or(1))
            .collect::<Vec<_>>();
        let (mut shape, mut strides) = (x.shape().to_vec(), step.clone());
        for (&ax, &w) in axes.iter().zip(window_shape) {
            if x.shape()[ax] < w {
                return Err(NumError::value(
                    "window shape cannot be larger than input array shape",
                ));
            }
            shape[ax] = x.shape()[ax] - w + 1;
        }
        for (&ax, &w) in axes.iter().zip(window_shape) {
            shape.push(w);
            strides.push(step[ax]);
        }
        x.strided_view(shape, strides)
    }

    /// `numpy.lib.stride_tricks.as_strided(x, shape, strides)`, checked: a view with that shape and these strides in bytes.
    ///
    /// # Errors
    /// `ValueError` if a stride is not a multiple of the item size or the view would reach outside the array's buffer
    /// (NumPy lets that through and reads whatever memory is there).
    pub fn as_strided<T: Clone>(
        x: &NdArray<T>,
        shape: Option<&[usize]>,
        strides: Option<&[isize]>,
    ) -> Result<NdArray<T>> {
        let shape = shape.map_or_else(|| x.shape().to_vec(), <[usize]>::to_vec);
        let bytes = strides.map_or_else(|| x.strides(), <[isize]>::to_vec);
        let item = isize::try_from(x.itemsize()).unwrap_or(1);
        if bytes.iter().any(|s| s % item != 0) {
            return Err(NumError::value(
                "strides must be a multiple of the item size",
            ));
        }
        x.strided_view(shape, bytes.iter().map(|s| s / item).collect())
    }
}

/// `numpy.lib.format`: the `.npy` file format.
pub mod format {
    use crate::dtype::{Bytes, HasDType};
    use crate::error::Result;
    use crate::ndarray::NdArray;

    /// `numpy.lib.format.MAGIC_PREFIX`.
    pub const MAGIC_PREFIX: &[u8] = b"\x93NUMPY";

    /// `numpy.lib.format.magic(major, minor)`: the first eight bytes of a `.npy` file.
    #[must_use]
    pub fn magic(major: u8, minor: u8) -> Vec<u8> {
        let mut out = MAGIC_PREFIX.to_vec();
        out.extend_from_slice(&[major, minor]);
        out
    }

    /// `numpy.lib.format.read_magic(fp)`: the version of a `.npy` file.
    ///
    /// # Errors
    /// `ValueError` if the bytes do not start with the magic string.
    pub fn read_magic(bytes: &[u8]) -> Result<(u8, u8)> {
        if bytes.len() < 8 || &bytes[..6] != MAGIC_PREFIX {
            return Err(crate::error::NumError::value(
                "the file is not a NumPy .npy file (the magic string is missing)",
            ));
        }
        Ok((bytes[6], bytes[7]))
    }

    /// `numpy.lib.format.write_array(fp, array)`: the bytes of the `.npy` file.
    #[must_use]
    pub fn write_array<T: Bytes + HasDType + Clone>(a: &NdArray<T>) -> Vec<u8> {
        crate::save_bytes(a)
    }

    /// `numpy.lib.format.read_array(fp)`.
    ///
    /// # Errors
    /// `ValueError` for bytes that are not a `.npy` file of that type.
    pub fn read_array<T: Bytes + HasDType + Clone>(bytes: &[u8]) -> Result<NdArray<T>> {
        crate::load_bytes(bytes)
    }
}

/// `numpy.lib.npyio`.
pub mod npyio {
    pub use crate::{NpzFile, genfromtxt, load, loadtxt, save, savetxt, savez, savez_compressed};
}

/// `numpy.lib.scimath`: the same functions as `numpy.emath`.
pub mod scimath {
    pub use crate::emath::*;
}
