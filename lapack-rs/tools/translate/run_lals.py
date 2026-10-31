import sys
sys.path.insert(0,'.')
from asm_generic import *
doc = '''//! # Purpose
//! `lals0` applies back the multiplying factors of either the left or right singular vector matrix of a diagonal matrix appended by a row to the right hand side matrix `B` in solving the least squares problem using the divide-and-conquer SVD approach; `lalsa` is the intermediate step in solving the least squares problem by computing the SVD of the coefficient matrix in compact form; `lalsd` uses the singular value decomposition of `A` to solve the least squares problem of finding `X` to minimize the Euclidean norm of each column of `A*X - B`, where `A` is `n`-by-`n` upper bidiagonal.
//!
//! # Arguments
//! As in the reference; `work`/`iwork`/`rwork` are workspace arrays.
//!
//! # Errors
//! The dimension arguments.
//!
//! # Returns
//! `lals0`, `lalsa`: `Ok(())`; `lalsd`: `Ok((rank, info))` with a positive `info` when the SVD did not converge.
'''
build('lals', 'Divide-and-conquer least squares kernels: `lals0`, `lalsa`, `lalsd`.', doc,
 [dict(src='lals0', kwargs=dict(drop=('INFO',))),
  dict(src='lalsa', kwargs=dict(drop=('INFO',))),
  dict(src='lalsd', kwargs=dict(returns=('RANK','INFO')))],
 'sdcz')
