use crate::array::PythonArray;

/// The order a stable sort puts `keys` in, using only `<` as Python does, so that NaNs and partial orders cannot make it
/// misbehave. `reverse` is `CPython`'s way: reverse the list, sort, reverse again, which keeps equal keys in their original
/// order.
fn order<K: PartialOrd>(keys: &[K], reverse: bool) -> Vec<usize> {
    let n = keys.len();
    let mut from: Vec<usize> = if reverse {
        (0..n).rev().collect()
    } else {
        (0..n).collect()
    };
    let mut into = from.clone();
    // bottom-up merge sort, runs of `width` merged into runs of `2 * width`
    let mut width = 1;
    while width < n {
        let mut start = 0;
        while start < n {
            let mid = (start + width).min(n);
            let end = (start + 2 * width).min(n);
            let (mut l, mut r) = (start, mid);
            for slot in &mut into[start..end] {
                // take from the right run only when it is strictly smaller: equal keys keep their order
                let take_right = l >= mid || (r < end && keys[from[r]] < keys[from[l]]);
                if take_right {
                    *slot = from[r];
                    r += 1;
                } else {
                    *slot = from[l];
                    l += 1;
                }
            }
            start = end;
        }
        std::mem::swap(&mut from, &mut into);
        width *= 2;
    }
    if reverse {
        from.reverse();
    }
    from
}

fn permute<T>(data: &mut Vec<T>, order: &[usize]) {
    let mut slots: Vec<Option<T>> = data.drain(..).map(Some).collect();
    data.extend(order.iter().filter_map(|&i| slots[i].take()));
}

impl<T> PythonArray<T> {
    /// `a.sort(reverse=reverse)`: in place, stable, by `<`.
    pub fn sort(&mut self, reverse: bool)
    where
        T: PartialOrd,
    {
        let order = order(&self.data, reverse);
        permute(&mut self.data, &order);
    }

    /// `a.sort(key=key_fn, reverse=reverse)`: in place, stable, by the keys (each computed once).
    pub fn sort_by<K: PartialOrd>(&mut self, key_fn: impl FnMut(&T) -> K, reverse: bool) {
        let keys: Vec<K> = self.data.iter().map(key_fn).collect();
        let order = order(&keys, reverse);
        permute(&mut self.data, &order);
    }

    /// `sorted(a, reverse=reverse)`: a new sorted list; `a` stays as it is.
    #[must_use]
    pub fn sorted(&self, reverse: bool) -> Self
    where
        T: PartialOrd + Clone,
    {
        let mut copy = self.clone();
        copy.sort(reverse);
        copy
    }

    /// `sorted(a, key=key_fn, reverse=reverse)`.
    #[must_use]
    pub fn sorted_by<K: PartialOrd>(&self, key_fn: impl FnMut(&T) -> K, reverse: bool) -> Self
    where
        T: Clone,
    {
        let mut copy = self.clone();
        copy.sort_by(key_fn, reverse);
        copy
    }
}
