import sys
sys.path.insert(0,'.')
from asm_generic import *
doc = '''//! # Purpose
//! `dsgesv`/`zcgesv` solve `A*X = B` for a general matrix by LU factorization in single precision followed by iterative refinement in double precision; `dsposv`/`zcposv` do the same for a symmetric (Hermitian) positive definite matrix with Cholesky. When the single precision step does not converge they fall back to a full double precision solve (`iter < 0`).
//!
//! # Arguments
//! The matrices, `ipiv` (general), `work` (`n`-by-`nrhs`, double) and `swork` (single).
//!
//! # Errors
//! The dimension arguments.
//!
//! # Returns
//! `Ok((iter, info))`: the refinement iteration count (negative on fallback) and the factorization `info`.
'''
build('mixed', 'Mixed-precision iterative refinement solvers: `dsgesv`, `dsposv`, `zcgesv`, `zcposv`.', doc,
 [dict(src='sgesv', precs='d', kwargs=dict(returns=('ITER','INFO'))),
  dict(src='sposv', precs='d', kwargs=dict(returns=('ITER','INFO'))),
  dict(src='cgesv', precs='z', kwargs=dict(returns=('ITER','INFO'))),
  dict(src='cposv', precs='z', kwargs=dict(returns=('ITER','INFO')))],
 'dz')
