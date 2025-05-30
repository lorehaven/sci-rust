/// Macro to get a value from a `FortranArray` with Fortran-like syntax
#[macro_export]
macro_rules! get {
    // Immutable access: get!(arr, (i, j))
    ($arr:expr, $($idx:expr),+ $(,)?) => {
        $arr[($($idx),+)]
    };

    // Mutable access: get!(arr, (i, j), mut)
    ($arr:expr, $($idx:expr),+ , mut $(,)?) => {
        &mut $arr[($($idx),+)]
    };

    // Mutable update: get!(arr, (i, j), mut, = value)
    ($arr:expr, $($idx:expr),+ , mut, = $val:expr $(,)?) => {{
        let slot = &mut $arr[($($idx),+)];
        *slot = $val;
    }};
}
