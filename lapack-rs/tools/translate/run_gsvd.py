import sys
sys.path.insert(0,'.')
from asm_generic import *
from autocall import ENUMS
GV = ENUMS['GsvdVec']
EA = {'TRANS': 'Trans', 'UPLO': 'Uplo', 'DIAG': 'Diag', 'SIDE': 'Side', 'JOBU': 'GsvdVec', 'JOBV': 'GsvdVec', 'JOBQ': 'GsvdVec'}
LO = {'JOBU': ('enum', GV), 'JOBV': ('enum', GV), 'JOBQ': ('enum', GV)}
doc = '''//! # Purpose
//! `tgsja` computes the generalized singular value decomposition of two real (complex) upper triangular (trapezoidal) matrices `A` and `B` by an iterative Jacobi-type procedure; `ggsvp3` reduces a pair `(A, B)` to the triangular form `tgsja` needs; `ggsvd3` computes the generalized SVD of a general pair using both.
//!
//! # Arguments
//! `jobu`, `jobv`, `jobq`: [`GsvdVec`]; the matrices, `alpha`, `beta`, `iwork`, `tau`, `work` (whose length is `lwork`).
//!
//! # Errors
//! The dimension arguments and the length of `work`.
//!
//! # Returns
//! `tgsja`: `Ok((ncycle, info))`; `ggsvp3`: `Ok((k, l))`; `ggsvd3`: `Ok((k, l, info))`.
'''
build('gsvd', 'Generalized singular value decomposition: `tgsja`, `ggsvp3`, `ggsvd3`.', doc,
 [dict(src='tgsja', precs='sdcz', kwargs=dict(drop=('INFO',), returns=('NCYCLE','INFO'), enum_args=EA, lsame_over=LO)),
  dict(src='ggsvp3', precs='sdcz', kwargs=dict(drop=('LWORK','INFO'), returns=('K','L'), enum_args=EA, lsame_over=LO, prologue=['lwork = work.len() as i32;']), query=True),
  dict(src='ggsvd3', precs='sdcz', kwargs=dict(drop=('LWORK',), returns=('K','L','INFO'), enum_args=EA, lsame_over=LO, prologue=['lwork = work.len() as i32;']), query=True)],
 'sdcz')
