use crate::array::FortranArray;
use base_array::prelude::*;

impl<N: Number> std::fmt::Display for FortranArray<N> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let p = f.precision().unwrap_or(2);

        if self.get_shape().is_empty() {
            return Ok(());
        }

        if self.get_shape().len() == 2 && f.alternate() {
            for row in 0..self.get_shape()[0] {
                for col in 0..self.get_shape()[1] {
                    if col != 0 {
                        write!(f, " ")?;
                    }
                    let idx = col * self.get_shape()[0] + row; // Column-major index
                    write!(f, "{:.p$}", self.get_data()[idx])?;
                }
                if row != self.get_shape()[0] - 1 {
                    writeln!(f)?;
                }
            }
        } else {
            for (i, value) in self.get_data().iter().enumerate() {
                if i != 0 {
                    write!(f, " ")?;
                }
                write!(f, "{value:.p$}")?;
            }
        }
        Ok(())
    }
}
