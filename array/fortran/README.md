# fortran-array

On crates.io: `scirust-fortran-array` (`cargo add scirust-fortran-array`), imported as `fortran_array`. Part of [sci-rust](https://github.com/lorehaven/sci-rust); documentation: <https://lorehaven.github.io/sci-rust/>.

Fortran-style arrays for code translated from Fortran, so the translation can keep the original's
subscripts and storage rules.

## What follows the Fortran standard

* **Array element order**: column-major, `A(I, J)` is `data[(I - lb1) + (J - lb2) * extent1]`.
* **Rank**: one to four dimensions, each with its own extent and **lower bound**
  (`FortranArray::with_bounds(data, &[(0, 3), (-1, 2)])` is `DIMENSION A(0:3, -1:2)`; the default
  lower bound is 1).
* **Sequence association**: one subscript on an array of any rank is the element's position in
  array element order, starting at 1 (a rank-1 array uses its own lower bound). This is how an
  actual argument of one rank is passed to a dummy of another.
* **Zero-size arrays**: an extent of 0 (`with_bounds(vec![], &[(1, 0)])`) holds no elements.
* **Dummy arguments** declare their own shape. `A(LDA, *)` is a `MatRef` / `MatMut` view with an
  explicit leading dimension, 1-based whatever the actual array declared.

## What it checks

A subscript is checked against its dimension's *lower* bound (in debug builds; a release build
lets it wrap to a position the storage check rejects, as a reference BLAS checks nothing) and the
resulting position against the storage. It is deliberately not checked against its own extent, because Fortran code addresses
`A(I, J)` through a leading dimension larger than the row count, and the rows between are valid
storage. Reading past the end of the storage panics where Fortran would read whatever is in
memory (undefined behaviour); a routine that does so has broken its documented array contract.
