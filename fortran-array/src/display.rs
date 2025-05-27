use std::fmt;

use crate::FortranArray;
use crate::number::Number;

impl <T: Number> fmt::Display for FortranArray<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let p = f.precision().unwrap_or(2);
        
        if self.shape.is_empty() {
            return Ok(());
        }
        
        if self.shape.len() == 2 && f.alternate() {
            for row in 0..self.shape[0] {
                for col in 0..self.shape[1] {
                    if col != 0 {
                        write!(f, " ")?;
                    }
                    let idx = col * self.shape[0] + row; // Column-major index
                    write!(f, "{:.p$}", self.data[idx])?;
                }
                if row != self.shape[0] - 1 {
                    writeln!(f)?;
                }
            }
        } else {
            for (i, value) in self.data.iter().enumerate() {
                if i != 0 { write!(f, " ")?; }
                write!(f, "{value:.p$}")?;
            }
        }
        Ok(())
    }
}
