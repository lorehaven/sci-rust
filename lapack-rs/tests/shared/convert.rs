use fortran_array::{FortranArray, number::Number};

/// Converts a `FortranArray` of one numeric type into another numeric type.
///
/// # Type Parameters
/// - `S`: The numeric type of the source `FortranArray`.
/// - `T`: The numeric type of the destination `FortranArray`. Both `S` and `T` must implement the `Number` trait.
///
/// # Parameters
/// - `array`: A reference to the `FortranArray` to be converted. It contains elements of type `S`.
///
/// # Returns
/// A new `FortranArray` with the same shape as the input but with elements converted to type `T`.
///
/// # Panics
/// The function will panic if the numeric conversion of any element fails. This happens if the conversion
/// from type `S` to type `T` cannot be performed due to limitations in `num::cast`.
///
/// # Example
/// ```
/// use some_crate::{FortranArray, convert};
///
/// let source_array: FortranArray<f32> = FortranArray::new(&[1.0, 2.0, 3.0], &[3]);
/// let target_array: FortranArray<f64> = convert(&source_array);
///
/// assert_eq!(target_array.shape(), &[3]);
/// assert_eq!(target_array.data(), &[1.0f64, 2.0, 3.0]);
/// ```
///
/// # Note
/// - Ensure that both `S` and `T` implement the `Number` trait and are compatible with numeric
///   conversions.
/// - This function assumes that the shape of the source array is directly transferable
///   to the destination array without modification.
#[must_use]
pub fn convert<S: Number, T: Number>(array: &FortranArray<S>) -> FortranArray<T> {
    let converted_data: Vec<T> = array.data()
        .iter()
        .map(|&x| num::cast(x).expect("Numeric conversion failed"))
        .collect();

    FortranArray::<T>::new(&converted_data, &array.shape())
}

#[cfg(test)] mod convert_test {
    use fortran_array::FortranArray;
    use crate::shared::convert::convert;

    #[test] fn test() {
        let array = FortranArray::<f32>::new(&[1., 2., 3., 4.], &[2]);
        let array_converted = convert::<f32, f64>(&array);
        assert_eq!(array_converted.data(), &[1., 2., 3., 4.]);
    }
}
