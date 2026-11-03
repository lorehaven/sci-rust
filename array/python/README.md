# python-array

`PythonArray<T>`: Python's `list` in Rust. A `Vec<T>` that answers to the list's rules: signed indexes (`a[-1]`), Python's
slices (`Slice::all().by(-1)` is `a[::-1]`), `append`/`extend`/`insert`/`remove`/`pop`/`index`/`count`/`sort`, `+` and `*`,
and `IndexError` / `ValueError` as `Result`s with CPython's messages. Elements can be anything (numbers, strings, bools,
tuples, other lists). `Display` prints Python's `repr`.

```rust
use python_array::prelude::*;

let mut a = list![3, 1, 2];
a.append(0);
a.sort(false);
assert_eq!(a.repr(), "[0, 1, 2, 3]");
assert_eq!(a.slice(Slice::all().by(-1)).unwrap(), [3, 2, 1, 0]);
assert!(a.remove(&9).is_err()); // ValueError: list.remove(x): x not in list
```

This is the list, not NumPy's array; that is a separate crate. [ops.md](ops.md) is the checklist of list operations,
[PARITY.md](PARITY.md) the differences that Rust forces.

## Tests

`tests/golden/generate.py` runs 137 small cases through CPython and writes `tests/golden/list_cases.tsv`; `tests/test_suite/python_parity.rs`
runs the same cases, by name, through `PythonArray` and fails on any difference (results, `repr` text and exception names).
To add a case, add it to both and run `python3 tests/golden/generate.py` from this directory.
