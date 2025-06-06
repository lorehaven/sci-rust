use fortran_array::prelude::*;

/// Converts a `FortranArray` of one numeric type into another numeric type.
#[must_use]
pub fn convert<S: Number + num::NumCast, T: Number + num::NumCast>(array: &FortranArray<S>) -> FortranArray<T> {
    let converted_data: Vec<T> = array.get_data()
        .iter()
        .map(|&x| num::cast(x).expect("Numeric conversion failed"))
        .collect();

    FortranArray::<T>::new(&converted_data, array.get_shape())
}

#[cfg(test)] mod convert_test {
    use fortran_array::prelude::*;
    use crate::shared::convert::convert;

    #[test] fn test() {
        let array = FortranArray::<f32>::new(&[1., 2., 3., 4.], &[2]);
        let array_converted = convert::<f32, f64>(&array);
        assert_eq!(array_converted.get_data(), &[1., 2., 3., 4.]);
    }
}
