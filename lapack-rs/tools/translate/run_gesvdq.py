import sys
sys.path.insert(0,'.')
from asm_generic import *
EA = {'TRANS': 'Trans', 'UPLO': 'Uplo', 'DIAG': 'Diag', 'SIDE': 'Side', 'JOBA': 'char', 'JOBP': 'char', 'JOBR': 'char', 'JOBU': 'char', 'JOBV': 'char'}
LO = {k: ('char',) for k in ('JOBA', 'JOBP', 'JOBR', 'JOBU', 'JOBV')}
doc = '''//! # Purpose
//! Computes the singular value decomposition of a general `m`-by-`n` matrix `A` (`m >= n`) with a preconditioned approach: a QR factorization with column pivoting, optionally an LQ factorization of the triangular factor, and then `gesvd`. Optionally the numerical rank is determined and the singular values are returned with a requested accuracy.
//!
//! # Arguments
//! `joba`, `jobp`, `jobr`, `jobu`, `jobv` are the reference option characters (kept as `char`); `work`/`cwork`, `rwork` and `iwork` are workspaces whose lengths are the reference's `lwork` and friends.
//!
//! # Errors
//! The dimension arguments and the workspace lengths.
//!
//! # Returns
//! `Ok((numrank, info))`.
//!
//! The `*_work_size` functions return the reference's workspace-query results `(iwork(1), work(1), work(2), rwork(1))`: the minimal `liwork`, the optimal and the minimal `lwork` (`lcwork`), and the minimal `lrwork`.
'''
build('gesvdq', 'SVD with a QR preconditioner and rank determination: `gesvdq`.', doc,
 [dict(src='gesvdq', precs='sd', query=True, qkw=dict(qsize=2, qrets='(iwork[1_i32], work[1_i32], work[2_i32], rwork[1_i32])', qret_ty='(i32, {T}, {T}, {R})', prologue=['liwork = -1;', 'lrwork = -1;']), kwargs=dict(drop=('LIWORK','LWORK','LRWORK'), returns=('NUMRANK','INFO'), enum_args=EA, lsame_over=LO, prologue=['liwork = iwork.len() as i32;', 'lwork = work.len() as i32;', 'lrwork = rwork.len() as i32;'])),
  dict(src='gesvdq', precs='cz', query=True, qkw=dict(qwork='cwork', qlw='lcwork', qsize=2, qrets='(iwork[1_i32], cwork[1_i32], cwork[2_i32], rwork[1_i32])', qret_ty='(i32, {T}, {T}, {R})', prologue=['liwork = -1;', 'lrwork = -1;']), kwargs=dict(drop=('LIWORK','LCWORK','LRWORK'), returns=('NUMRANK','INFO'), enum_args=EA, lsame_over=LO, prologue=['liwork = iwork.len() as i32;', 'lcwork = cwork.len() as i32;', 'lrwork = rwork.len() as i32;']))],
 'sdcz')
