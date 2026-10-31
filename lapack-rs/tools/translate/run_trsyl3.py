import sys
sys.path.insert(0,'.')
from asm_generic import *
doc = '''//! # Purpose
//! `trsyl3` solves the real or complex Sylvester matrix equation `op(A)*X + X*op(B) = scale*C` or `op(A)*X - X*op(B) = scale*C` for quasi-triangular (triangular) `A` and `B` with a blocked algorithm that prevents overflow by scaling blocks; `latrs3` solves `A*x = s*b` or `A^T*x = s*b` (or the conjugate transpose) for `x` with a triangular `A` and several right hand sides, with scaling to prevent overflow (a level-3 variant of `latrs`).
//!
//! # Arguments
//! As in the reference; `swork` (`trsyl3`) and `work` (`latrs3`, whose length is `lwork`) are workspace.
//!
//! # Errors
//! The dimension arguments and the workspace sizes.
//!
//! # Returns
//! `trsyl3`: `Ok((scale, info))`; `latrs3`: `Ok(())`.
'''
build('trsyl3', 'Blocked Sylvester equation solver and multiple right hand side triangular solver: `trsyl3`, `latrs3`.', doc,
 [dict(src='trsyl3', precs='sd', kwargs=dict(drop=('LIWORK','LDSWORK'), returns=('SCALE','INFO'), prologue=['liwork = iwork.len() as i32;', 'ldswork = swork.get_shape()[0] as i32;'])),
  dict(src='trsyl3', precs='cz', kwargs=dict(drop=('LDSWORK',), returns=('SCALE','INFO'), prologue=['ldswork = swork.get_shape()[0] as i32;'])),
  dict(src='latrs3', precs='sdcz', kwargs=dict(drop=('LWORK','INFO'), prologue=['lwork = work.len() as i32;']))],
 'sdcz')
