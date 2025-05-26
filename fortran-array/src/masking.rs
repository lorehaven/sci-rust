use crate::FortranArray;

impl FortranArray {
    /// Filters the array elements using the given predicate and returns a new vector
    /// containing only the elements that satisfy the predicate.
    ///
    /// # Arguments
    ///
    /// * `predicate` - A function that takes a reference to an f64 and returns a boolean
    ///
    /// # Returns
    ///
    /// A new vector containing only the elements for which the predicate returns true
    pub fn pack<F>(&self, predicate: F) -> Vec<f64> 
    where
        F: Fn(&f64) -> bool,
    {
        self.data.iter()
            .filter(|&val| predicate(val))
            .copied()
            .collect()
    }

    /// Updates elements in-place that satisfy the given predicate using the provided update function.
    ///
    /// # Arguments
    ///
    /// * `predicate` - A function that takes a reference to an f64 and returns a boolean
    /// * `update_fn` - A mutable function that takes a mutable reference to an f64 and updates its value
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
