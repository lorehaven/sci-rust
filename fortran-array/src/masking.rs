use crate::FortranArray;

impl FortranArray {
    pub fn pack<F>(&self, predicate: F) -> Vec<f64> 
    where
        F: Fn(&f64) -> bool,
    {
        self.data.iter()
            .filter(|&val| predicate(val))
            .copied()
            .collect()
    }

    pub fn r#where<F, G>(&mut self, predicate: F, mut update_fn: G)
    where
        F: Fn(&f64) -> bool,
        G: FnMut(&mut f64),
    {
        for val in &mut self.data {
            if predicate(val) {
                update_fn(val);
            }
        }
    }
}
