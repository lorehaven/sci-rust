use crate::array::BaseArray;
use crate::element::Number;

/// A trait `Masking` that provides methods for conditional packing and in-place updates
/// of elements in a collection based on predicates.
///
/// # Type Parameters
/// - `T`: A type that implements the `Number` trait.
///
/// # Required Methods
///
/// ## `pack`
/// ## `where`
pub trait Masking <N: Number> {
    
    /// Packs elements from the collection into a new `Vec` based on a provided predicate function.
    ///
    /// ### Arguments
    /// * `predicate`: A closure or function that takes a reference to an element of type `T`
    ///   and returns a `bool`. The predicate determines whether the element is included in the
    ///   resulting `Vec`.
    ///
    /// ### Returns
    /// A `Vec<T>` containing elements for which the predicate returned `true`.
    fn pack<F>(&self, predicate: F) -> Vec<N>
    where
        F: Fn(&N) -> bool;

    /// Updates elements in the collection in-place based on a provided predicate function
    /// and an update function.
    ///
    /// ### Arguments
    /// * `predicate`: A closure or function that takes a reference to an element of type `T`
    ///   and returns a `bool`. The predicate determines which elements will be updated.
    /// * `update_fn`: A mutable closure or function that takes a mutable reference to an element of
    ///   type `T`. It defines how the selected elements are updated.
    fn r#where<F, G>(&mut self, predicate: F, update_fn: G)
    where
        F: Fn(&N) -> bool,
        G: FnMut(&mut N);
}

impl <N, A> Masking<N> for A
where
    N: Number,
    A: BaseArray<N>,
{
    fn pack<F>(&self, predicate: F) -> Vec<N>
    where
        F: Fn(&N) -> bool
    {
        self.get_data()
            .iter()
            .filter(|&val| predicate(val))
            .copied()
            .collect()
    }

    fn r#where<F, G>(&mut self, predicate: F, mut update_fn: G)
    where
        F: Fn(&N) -> bool,
        G: FnMut(&mut N)
    {
        for val in self.get_data_mut() {
            if predicate(val) {
                update_fn(val);
            }
        }
    }
}
