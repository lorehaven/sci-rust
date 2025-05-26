use crate::FortranArray;

#[derive(Debug, Clone, Copy)]
pub struct Slice {
    pub start: usize,
    pub end: usize,
    pub step: usize,
}

impl Slice {
    #[must_use]
    pub const fn new(start: usize, end: usize) -> Self {
        Self { start, end, step: 1 }
    }

    #[must_use]
    pub const fn with_step(start: usize, end: usize, step: usize) -> Self {
        Self { start, end, step }
    }

    #[must_use]
    pub fn indices(&self) -> Vec<usize> {
        (self.start..=self.end).step_by(self.step).collect()
    }
}

#[derive(Debug)]
pub enum FortranIndex {
    Single(usize),
    Slice(Slice),
    Whole,
}

impl FortranArray {
    #[must_use]
    pub fn get_slice(&self, indices: &[FortranIndex]) -> Self {
        assert_eq!(self.shape.len(), indices.len(), "Indices length must match array shape length");

        match indices {
            [FortranIndex::Slice(slice)] => {
                let data = slice.indices().iter().map(|&i| self[i]).collect::<Vec<_>>();
                Self::new(&data, &[data.len()])
            }
            [FortranIndex::Whole] => {
                self.get_slice(&[FortranIndex::Slice(Slice::new(1, self.shape[0]))])
            }
            [FortranIndex::Single(i), FortranIndex::Slice(slice)] => {
                let data = slice.indices().iter().map(|&j| self[(*i, j)]).collect::<Vec<_>>();
                Self::new(&data, &[data.len()])
            }
            [FortranIndex::Slice(slice1), FortranIndex::Single(j)] => {
                let data = slice1.indices().iter().map(|&i| self[(i, *j)]).collect::<Vec<_>>();
                Self::new(&data, &[data.len()])
            }
            [FortranIndex::Slice(slice1), FortranIndex::Slice(slice2)] => {
                let mut data = Vec::new();
                for j in slice2.indices() {
                    for i in slice1.indices() {
                        data.push(self[(i, j)]);
                    }
                }
                Self::new(&data, &[slice1.indices().len(), slice2.indices().len()])
            }
            [FortranIndex::Single(i), FortranIndex::Whole] => {
                self.get_slice(&[FortranIndex::Single(*i), FortranIndex::Slice(Slice::new(1, self.shape[1]))])
            }
            [FortranIndex::Whole, FortranIndex::Single(j)] => {
                self.get_slice(&[FortranIndex::Slice(Slice::new(1, self.shape[0])), FortranIndex::Single(*j)])
            }
            [FortranIndex::Whole, FortranIndex::Whole] => {
                Self::new(&self.data, &self.shape)
            }
            _ => panic!("Unsupported slice dimensions: {indices:?}"),
        }
    }

    pub fn update_slice(&mut self, indices: &[FortranIndex], values: &[f64]) {
        assert_eq!(self.shape.len(), indices.len(), "Indices length must match array shape length");

        match indices.len() {
            1 => {
                let range = match &indices[0] {
                    FortranIndex::Single(s) => (*s..=*s).step_by(1),
                    FortranIndex::Slice(s) => (s.start..=s.end).step_by(s.step),
                    FortranIndex::Whole => (1..=self.len()).step_by(1),
                };

                assert_eq!(range.clone().count(), values.len(), "Mismatch between number of indices and values");
                for (i, &val) in range.zip(values.iter()) {
                    self[i] = val;
                }
            }
            2 => {
                let row_range = match &indices[0] {
                    FortranIndex::Single(r) => (*r..=*r).step_by(1),
                    FortranIndex::Slice(s) => (s.start..=s.end).step_by(s.step),
                    FortranIndex::Whole => (1..=self.shape[0]).step_by(1),
                };
                let col_range = match &indices[1] {
                    FortranIndex::Single(c) => (*c..=*c).step_by(1),
                    FortranIndex::Slice(s) => (s.start..=s.end).step_by(s.step),
                    FortranIndex::Whole => (1..=self.shape[1]).step_by(1),
                };

                let row_vec: Vec<usize> = row_range.collect();
                let col_vec: Vec<usize> = col_range.collect();
                let total_indices = row_vec.len() * col_vec.len();
                assert_eq!(total_indices, values.len(), "Mismatch between number of indices and values");

                for ((&row, col), &val) in row_vec
                    .iter()
                    .cycle()
                    .zip(col_vec.iter().flat_map(|&c| std::iter::repeat(c).take(row_vec.len())))
                    .zip(values.iter())
                {
                    self[(row, col)] = val;
                }
            }
            _ => panic!("Unsupported slice dimensions: {indices:?}"),
        }
    }
}
