import sys
sys.path.insert(0,'.')
from asm_generic import *
build('gbbrd', 'Reduces a general band matrix to bidiagonal form: `gbbrd`.',
 '//! # Purpose\n//! Reduces a general `m`-by-`n` band matrix `A` to real upper bidiagonal form `B` by an orthogonal (unitary) transformation `Q^H * A * P = B`, optionally forming `Q`, `P^H` and applying `Q^H` to a matrix `C`.\n//!\n//! # Arguments\n//! `vect`, the band matrix `ab`, the outputs `d`, `e`, `q`, `pt`, `c` and `work` (plus `rwork` for the complex forms).\n//!\n//! # Errors\n//! The dimension arguments.\n',
 [dict(src='gbbrd', kwargs=dict(drop=('INFO',)))],
 'sdcz')
