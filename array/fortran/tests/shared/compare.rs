#[macro_export]
macro_rules! assert_eq_float {
    ($a:expr, $b:expr) => {{
        let (left, right) = ($a, $b);
        let epsilon = 1e-6;
        assert!(
            (left - right).abs() < epsilon,
            "assertion failed: `(left ≈ right)`\n left: `{:?}`,\nright: `{:?}`,\n with epsilon: `{}`",
            left,
            right,
            epsilon
        );
    }};
    ($a:expr, $b:expr, $epsilon:expr) => {{
        let (left, right, epsilon) = ($a, $b, $epsilon);
        assert!(
            (left - right).abs() < epsilon,
            "assertion failed: `(left ≈ right)`\n left: `{:?}`,\nright: `{:?}`,\n with epsilon: `{}`",
            left,
            right,
            epsilon
        );
    }};
}
