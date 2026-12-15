# python-array

On crates.io: `scirust-python-array` (`cargo add scirust-python-array`), imported as `python_array`. Part of [sci-rust](https://github.com/lorehaven/sci-rust); documentation: <https://lorehaven.github.io/sci-rust/>.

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

This is the list, not NumPy's array; that is a separate crate. [ops.md](ops.md) is the checklist of list operations.

## Tests

`tests/golden/generate.py` runs 137 small cases through CPython and writes `tests/golden/list_cases.tsv`; `tests/test_suite/python_parity.rs`
runs the same cases, by name, through `PythonArray` and fails on any difference (results, `repr` text and exception names).
To add a case, add it to both and run `python3 tests/golden/generate.py` from this directory.

## What differs

What does not match is what Rust cannot say the same way:

| Python | `PythonArray` | why |
|---|---|---|
| `a[i]` raises `IndexError` | `a[i]` panics (`list index out of range`); `a.get(i)` gives `Option`, `a.set(i, x)` / `a.del(i)` give `Result` | `Index` must return a reference |
| `a[i:j]` is `a[i:j]` | `a.slice(i..j)` / `a.slice(Slice::new(..))`, `set_slice`, `del_slice` | no slice syntax with steps and negatives |
| a list holds references; `b = a` shares it; `copy()` is shallow | values: `clone()` / `copy()` copy nested lists too | ownership |
| `map`, `filter`, `zip`, `enumerate`, `reversed`, `range` are lazy iterators | eager: they return a list | simplicity; the iterator adapters of `std` are there through `iter()` |
| `zip(*lists)`, `reduce(f, a)` without an initial value, `sum(a, start)`, `min(a, key=)` | `zip` of two, `reduce` with an initial value, `sum` without a start | fixed arity; use `sort_by`/iterators for the rest |
| `x in a` | `a.contains(&x)` and `x._in(&a)` | no `__contains__` in Rust |
| mixed element types in one list | one type per `PythonArray<T>` (use an enum or a tuple) | static typing |
| `bool(a)`, `any`/`all` on any value | `a.truthy()`, `Truthy` for numbers, bool, strings, lists, `Option` | the trait covers the common types |
| `repr` of complex numbers, dicts, sets, bytes | not implemented (`PyRepr` covers ints, floats, bool, strings, chars, `Option` as `None`, tuples of 1 to 3, lists) | no such types here |
| sorting with a `NaN` | does not panic and uses only `<`, as Python does; the order is whatever that gives | the same algorithm class (a stable merge sort); not claimed bit for bit for `NaN` |
| `int` is unbounded | indexes are `isize` (any primitive integer is accepted and saturated); elements are what you choose | machine integers |

Not planned here: NumPy's `ndarray` semantics (broadcasting, dtypes, views); they are for the num-rs crate.
