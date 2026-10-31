use fortran_array::prelude::*;

/// Converts a `FortranArray` of one numeric type into another numeric type.
///
/// # Panics
#[must_use]
pub fn convert<M: Number + num_core::NumCast, N: Number + num_core::NumCast>(
    array: &FortranArray<M>,
) -> FortranArray<N> {
    let converted_data: Vec<N> = array
        .get_data()
        .iter()
        .map(|&x| num_core::cast(x).expect("Numeric conversion failed"))
        .collect();

    FortranArray::<N>::new(&converted_data, array.get_shape())
}

#[cfg(test)]
mod convert_test {
    use crate::shared::convert::convert;
    use fortran_array::prelude::*;

    #[test]
    fn test() {
        let array = FortranArray::<f32>::new(&[1., 2., 3., 4.], &[2]);
        let array_converted = convert::<f32, f64>(&array);
        assert_eq!(array_converted.get_data(), &[1., 2., 3., 4.]);
    }
}
