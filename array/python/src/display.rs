use crate::array::PythonArray;
use base_array::prelude::*;

impl<E: Element> std::fmt::Display for PythonArray<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_empty() {
            return write!(f, "[]");
        }

        let mut offset = 0;
        write!(
            f,
            "{}",
            format_recursive(self.get_data(), self.get_shape(), &mut offset)
        )
    }
}

fn format_recursive<E: Element>(data: &[E], shape: &[usize], offset: &mut usize) -> String {
    if shape.is_empty() {
        return data[*offset].to_string();
    }

    let mut result = String::from("[");
    let current_dim = shape[0];
    let remaining_dims = &shape[1..];

    for i in 0..current_dim {
        if i > 0 {
            result.push_str(", ");
        }
        result.push_str(&format_recursive(data, remaining_dims, offset));
        *offset += usize::from(remaining_dims.is_empty());
    }
    result.push(']');
    result
}
