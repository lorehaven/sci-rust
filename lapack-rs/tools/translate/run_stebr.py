import sys
sys.path.insert(0,'.')
from asm_generic import *
kw = dict(returns=('INFO',))
names = ['steqr_boundary_br', 'laed4_br', 'laed9_br', 'laed7_br', 'laed0_merge_pair', 'laed0_br', 'stebr']
per = {'stebr': dict(drop=('LWORK', 'LIWORK'), returns=('INFO',), prologue=['lwork = work.len() as i32;', 'liwork = iwork.len() as i32;']),
       'laed0_merge_pair': dict(returns=('SUBMAT', 'MATSIZ', 'MSD2', 'WRKBASE', 'IWBASE', 'KDEFL', 'INFO')),
       'laed7_br': dict(returns=('INFO',), out_scalars=('RHO', 'KDEFL')),
       'laed4_br': dict(returns=('DLAM', 'ORG', 'TAU', 'NEAR1', 'NEAR2', 'INFO'))}
items = [dict(src=n, kwargs=dict(per.get(n, kw))) for n in names]
for it in items:
    if it['src'] == 'stebr':
        it['query'] = True
        it['qkw'] = dict(qsize=1, qrets='(work[1_i32], iwork[1_i32])', qret_ty='({T}, i32)', prologue=['lwork = -1;', 'liwork = -1;'])
build('stebr', 'Values-only boundary-row divide and conquer: `stebr` and its `*_br` helpers.',
 '//! # Purpose\n//! `stebr` computes all eigenvalues of a symmetric tridiagonal matrix with a values-only divide-and-conquer method that propagates just the first and last boundary rows of each local eigenvector block (STEBR = Symmetric Tridiagonal Eigenvalues, Boundary-Row). Unlike `stedc` with `compz = N` it does not keep full secular eigenvector blocks across merge levels. Problems of order up to the `ilaenv` small-problem size use `sterf`; larger ones are scaled, split at negligible off-diagonals and solved by `laed0_br`.\n//!\n//! The `*_br` routines are its building blocks and mirror the `laed*` family: `steqr_boundary_br` (leaf solve returning the boundary rows), `laed4_br` (one secular root with the shifted representation), `laed9_br` (all roots and their boundary rows), `laed7_br` (one merge: deflate with [`crate::laed8_br`], solve, update), `laed0_merge_pair` (locate and perform one merge of the tree) and `laed0_br` (the driver).\n//!\n//! # Arguments\n//! - `n`, `d`, `e`: the order, diagonal and off-diagonal of `T`; `d` is overwritten by the eigenvalues in ascending order and `e` is destroyed.\n//! - `work`, `iwork`: workspaces of length at least the values returned by `stebr_work_size` (`1` and `1` for `n` up to the small-problem size, else `max(16n, 2n + smlsiz^2 + 2 smlsiz - 2)` and `7n`).\n//!\n//! # Errors\n//! Validates `n` (1) and the workspace lengths.\n//!\n//! # Returns\n//! `Ok(info)`: `0` on success, `> 0` if the algorithm failed to converge (the reference `INFO`).\n', items, 'sd')
