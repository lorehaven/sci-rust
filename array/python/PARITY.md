# python-array against Python's `list`

`PythonArray` is meant to behave as a Python `list` does, not as a NumPy array. This is the audit of what it does today,
against the documented behaviour of `list` (the Python tutorial's "More on lists", the library reference's sequence and
mutable-sequence operations) and against Python 3.14 run side by side. The checklist in [ops.md](ops.md) says which
operations exist; this says which of them behave the same.

Each row: what Python does, what `PythonArray` does. Rows are ordered by how much they matter.

## 1. The array does not keep its own shape

`data` and `shape` are separate fields, and only `new` sets the shape. Every mutator changes `data` alone.

| operation | Python | `PythonArray` |
|---|---|---|
| `a.append(5)`, then `str(a)` | `[1, 2, 3, 4, 5]` | `"[1, 2, 3, 4]"` (the shape still says 4) |
| `a.pop()`, then `str(a)` | `[1, 2, 3]` | panics in `Display` (shape says 4, data has 3) |
| `a.remove(1)`, then `str(a)` | `[1, 3, 4]` | panics in `Display` |
| `a.clear()`, then the shape | `[]` | `get_shape() == [4]` |
| `a.append(5); a == [1, 2, 3, 4, 5]` | `True` | `false`: the derived `==` compares the stale shape too |
| `a + b`, `a * n` | | build a new array, shape right |

Everything else rests on this: `Display`, `==`, `<`, `len`-based code and `flatten`. A list has one length; the array has
two that can disagree. The fix is to make a list's length the one thing (`shape == [data.len()]`, derived, not stored) or to
have every mutator keep it in step; the former is simpler.

## 2. Methods that do something else than their Python namesake

| method | Python | `PythonArray` |
|---|---|---|
| `remove(x)` | removes the first element equal to `x`; `ValueError` if none | `remove(idx)` removes the element at position `idx` (it is `del`); panics out of range |
| `index(x)` | the position of the first element equal to `x` (`start`, `end` optional); `ValueError` if none | `index(idx)` returns the element at position `idx` as `Option` (it is `a[idx]`); the doc comment says "clear the array" |
| `pop(i)` | removes and returns element `i` (default last, negative allowed); `IndexError` if empty or out of range | `pop()` only, no index; `None` when empty |
| `del a[i]` | `IndexError` if `i` is out of range | out-of-range indices are silently ignored |

`ops.md` had `remove`, `index`, `pop` and `delete` ticked; they are marked partial now.

## 3. Indexes

Python indexes count from the end when negative, clamp for `insert`, and raise `IndexError` out of range.

| operation | Python | `PythonArray` |
|---|---|---|
| `a[-1]` | `4` | panics (`-1i32` becomes `usize::MAX`); `Index<i32>` and `IndexMut<i32>` exist only to be used with a positive index |
| `a[4]` on 4 elements | `IndexError` | panics (the same, in Rust terms) |
| `a.insert(10, 9)` | `[1, 2, 3, 4, 9]` | panics |
| `a.insert(-1, 9)` | `[1, 2, 3, 9, 4]` | panics |
| `a.insert(-10, 9)` | `[9, 1, 2, 3, 4]` | panics |
| `a * -1` | `[]` | panics (the count wraps to a huge `usize`) |
| `a * 0` | `[]` | `[]` |
| `n * a` | the same as `a * n` | not available (`Mul` is implemented with the array on the left only) |

## 4. Slices

`a[start:stop:step]`, slice assignment and `del a[i:j]` are not implemented, and `ops.md` says so. But the blanket
`Slicing` trait of `base-array` applies to `PythonArray<N>` whenever `N` is a number, with Fortran's rules:

| operation | Python | `PythonArray` |
|---|---|---|
| `a[1:3]` | `[2, 3]` (0-based, end excluded) | `get_slice(&[Slice::new(1, 3)])` gives `[2, 3, 4]` (Fortran's rule: both ends included, so indices 1, 2 and 3 of a 0-based array) |
| `a[::-1]`, `a[-3:]` | `[4, 3, 2, 1]`, `[2, 3, 4]` | not expressible: no negative or open-ended bounds, `step` cannot go backwards |

A user of `PythonArray<f64>` finds `get_slice` and gets Fortran's meaning. Either `PythonArray` implements Python's slicing
under that name, or the trait must not apply to it.

## 5. What a list can hold, and what you can do with it

| | Python | `PythonArray` |
|---|---|---|
| element type | anything: `'a'`, `True`, tuples, other lists | `E: Element` = `Clone + Display + Debug + Zero + One + PartialEq`: numbers, and arrays of numbers. A `String`, a `bool` or a `char` cannot be an element |
| `sorted([2.5, 1.5])` | `[1.5, 2.5]` | does not compile: `sort`, `sorted`, `sort_by`, `sorted_by` need `Ord`, and `f64` is not |
| `sort(key=..., reverse=True)` | stable: elements with equal keys keep their order; `[11, 12, 3]` with `key=lambda p: p // 10` gives `[11, 12, 3]` | sorts, then reverses: `[12, 11, 3]`. `sort_by` also asks for `E: Ord` although only the key needs it |
| `sorted(a, ...)` | does not change `a` | needs `&mut self` |
| `extend(iterable)` | any iterable | `&PythonArray` only |
| `for x in a` | iterates | no `IntoIterator`, `Extend`, `FromIterator` |
| `len(a)` for nested data | the number of rows (`2` for `[[1, 2, 3], [4, 5, 6]]`) | `len()` is the length of the flat data (`6` for shape `[2, 3]`); nested lists are `PythonArray<PythonArray<T>>`, which does give `2`, so there are two ways to build the same thing |
| `str([1.0])`, `str(['a'])` | `[1.0]`, `['a']` (the repr of each element) | `[1]`, and strings cannot be elements; `Display` of an element is used where Python uses `repr` |
| `a.count(x)`, `a.index(x)` | do not change `a` | take `&mut self` |
| `a.copy()` | shallow: nested lists are shared | a deep clone; there is no sharing between arrays in Rust, so this cannot be matched, only documented |
| `a + b` | leaves `a` and `b` alone | consumes both (`Add<Self>`); `&a + &b` is not available |
| `bool(a)`, `min`, `max`, `sum`, `any`, `all`, `zip`, `enumerate`, `reduce`, comprehensions | | missing (`ops.md` lists them unticked) |

## 6. What matches

`append` (when the shape is not read afterwards), `insert` with an in-range non-negative index, `clear` (the data),
`reverse`, `copy` of flat data, `count`, concatenation and repetition by a non-negative count (the data and the shape),
`contains` / `_in` by `==`, comparison by data (lexicographic, shorter first on a tie: `[1, 2] < [1, 2, 0]`, as Python),
`Display` of integers and nested arrays (`[[1, 2], [3]]`), `empty()`.

## Suggested order of work

1. **One length.** Make `shape` of a list derived from `data` (or keep it in step in every mutator), so that §1 cannot
   happen; add the tests that were missing (append, pop, remove, clear, then `Display`, `==`, `get_shape`).
2. **Names that mean what Python means.** `remove(&E)` and `index(&E, start, end)` by value, with `Result` or `Option` for the
   `ValueError`; `pop(Option<isize>)`; `del` that fails like `IndexError`; keep the positional removal under another name
   (`remove_at`) if it is wanted.
3. **Signed indexes** everywhere an index is taken (`a[-1]`, `insert`, `pop`, `del`, `index`), through one function that
   normalises a signed index against the length, with Python's clamping where Python clamps and an error where Python raises.
4. **Python slices** for `PythonArray`, with `Slice { start, stop, step }` of `Option<isize>`, and keep the Fortran `Slicing`
   trait off it.
5. **Element type.** Decide what a list holds: relax `Element` for `PythonArray` (it needs `Clone + PartialEq`, and
   `Display`/`Debug` for printing) so that strings, booleans and tuples work; the `Zero`/`One` bound exists for the numeric
   arrays and has no meaning for a list.
6. **Sorting** on `PartialOrd` with a total-order helper for floats, stable under `reverse`, `key` separate from the element's
   own ordering; `sorted` on `&self`.
7. **Iteration traits** (`IntoIterator`, `Extend`, `FromIterator`), then `extend(iterable)`, `min`, `max`, `sum`, `any`, `all`,
   `zip`, `enumerate`, `reduce` from `ops.md`.
8. **Differential tests against Python.** The probes behind this audit are a handful of lines each: generate the expected
   results with `python3` (it is on every CI image that has Python) into a golden file per operation, as `../../external/lapack-tests`
   does for LAPACK, and compare.
