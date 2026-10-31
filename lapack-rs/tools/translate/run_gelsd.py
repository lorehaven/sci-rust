import sys
sys.path.insert(0,'.')
from asm_generic import *
build('gelsd', 'Minimum-norm least squares by the divide-and-conquer SVD: `gelsd`.',
 '//! # Purpose\n//! Computes the minimum-norm solution to `min ||A*X - B||` using the singular value decomposition of `A` by divide and conquer, with singular values below `rcond * s(1)` treated as zero.\n//!\n//! # Arguments\n//! The matrices, `s`, `rcond`, `work` (whose length is `lwork`), `rwork` (complex) and `iwork`.\n//!\n//! # Errors\n//! The dimension arguments and the length of `work`.\n//!\n//! # Returns\n//! `Ok((rank, info))`: the effective rank, and a positive `info` when the SVD did not converge.\n',
 [dict(src='gelsd', kwargs=dict(drop=('LWORK',), returns=('RANK','INFO'), prologue=['lwork = work.len() as i32;']))],
 'sdcz')
