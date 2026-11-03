//! `str(a)`: the nested brackets of NumPy, elements right-aligned in columns.

use std::fmt;

use super::NdArray;

impl<T: fmt::Display> fmt::Display for NdArray<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let buf = self.buf.borrow();
        let cells: Vec<String> = self
            .offsets()
            .into_iter()
            .map(|o| buf[o].to_string())
            .collect();
        if self.shape.is_empty() {
            return f.write_str(cells.first().map_or("", String::as_str));
        }
        let width = cells.iter().map(String::len).max().unwrap_or(0);
        let mut at = 0;
        write_level(f, &self.shape, &cells, width, &mut at, 0)
    }
}

fn write_level(
    f: &mut fmt::Formatter<'_>,
    shape: &[usize],
    cells: &[String],
    width: usize,
    at: &mut usize,
    depth: usize,
) -> fmt::Result {
    f.write_str("[")?;
    for k in 0..shape[0] {
        if k > 0 {
            if shape.len() == 1 {
                f.write_str(" ")?;
            } else {
                f.write_str(&"\n".repeat(shape.len() - 1))?;
                f.write_str(&" ".repeat(depth + 1))?;
            }
        }
        if shape.len() == 1 {
            write!(f, "{:>width$}", cells[*at])?;
            *at += 1;
        } else {
            write_level(f, &shape[1..], cells, width, at, depth + 1)?;
        }
    }
    f.write_str("]")
}
