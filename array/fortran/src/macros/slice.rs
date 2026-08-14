/// Macro to get a slice from a `FortranArray` with Fortran-like syntax
#[macro_export]
macro_rules! slice {
    // Immutable access: slice!(arr, [slice])
    ($arr:expr, [$($idx:tt $(: $end:literal $(: $step:literal)?)?),+ $(,)?]) => {
        $arr.get_slice(&[$($crate::slice_index!($idx $(: $end $(: $step)?)?)),+])
    };

    // Mutable access: slice!(arr, [slice], mut)
    ($arr:expr, [$($idx:tt $(: $end:literal $(: $step:literal)?)?),+ $(,)?], mut) => {
        &mut $arr.get_slice(&[$($crate::slice_index!($idx $(: $end $(: $step)?)?)),+])
    };

    // Mutable update: Immutable access: slice!(arr, [slice], mut, = value)
    ($arr:expr, [$($idx:tt $(: $end:literal $(: $step:literal)?)?),+ $(,)?], mut, = $values:expr) => {
        {
            let arr = &mut $arr;
            arr.update_slice(&[$($crate::slice_index!($idx $(: $end $(: $step)?)?)),+], &$values);
        }
    };
}

/// Helper macro to convert tokens to `SliceIndex`
#[macro_export]
macro_rules! slice_index {
    (:) => {
        base_array::slice::SliceIndex::Whole::<usize>
    };
    ($start:literal : $end:literal) => {
        base_array::slice::SliceIndex::Slice(base_array::slice::Slice::new(
            $start as usize,
            $end as usize,
        ))
    };
    ($start:literal : $end:literal : $step:literal) => {
        base_array::slice::SliceIndex::Slice(base_array::slice::Slice::with_step(
            $start as usize,
            $end as usize,
            $step as usize,
        ))
    };
    ($idx:expr) => {
        base_array::slice::SliceIndex::Single($idx)
    };
}
