---
title: python-array
parent: Crates
nav_order: 4
has_children: true
---

# python-array

A Python `list` in Rust.

## What and why

`PythonArray<T>` has the list's operations and the list's semantics: `append`, `insert`, `remove`, `pop`, `index`, `count`, `sort`, `reverse`, `copy`, `clear`, `+`, `*`, `in`, negative indexes, slices with steps (`a[::-1]`), slice assignment and deletion, comparison and `repr`, plus the built-ins that take a list (`len`, `sorted`, `reversed`, `min`, `max`, `sum`, `any`, `all`, `zip`, `enumerate`, `map`, `filter`, `reduce`, `range`).

It is the list, not a NumPy array: one dimension, any element type, no shape. A list of lists is a `PythonArray<PythonArray<T>>`. Where Python raises an exception the method returns a `ListError` with the exception's name and message (`a[i]` panics, like `Vec`'s indexing); where Python would share an object the list holds a clone.

## Facts

| | |
|---|---|
| Version | 0.1.0, edition 2024, BSD-3-Clause |
| Features | none |
| Dependencies | none (dev: `rstest`) |
| Unsafe | forbidden |
| Public items | 40 |

## Example

```rust
use python_array::prelude::*;

let mut a = list![3, 1, 2];
a.append(5);
a.sort(false);
assert_eq!(a.to_string(), "[1, 2, 3, 5]");
assert_eq!(a.slice(Slice::all().by(-1)).unwrap().to_string(), "[5, 3, 2, 1]");
assert_eq!(a.pop().unwrap(), 5);
assert!(a.remove(&9).is_err());              // ValueError: list.remove(x): x not in list
```

## Testing

Held to CPython by golden cases: [Parity and testing](../../guides/parity-and-testing.md). Reference: [API](api.md).
