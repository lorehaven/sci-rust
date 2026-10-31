import sys
sys.path.insert(0,'.')
from asm_generic import *
build('gelss', 'Minimum-norm least squares by the singular value decomposition: `gelss`.',
 '//! # Purpose\n//! Computes the minimum-norm solution to `min ||A*X - B||` using the SVD of `A`, with singular values below `rcond * s(1)` treated as zero.\n//!\n//! # Arguments\n//! The matrices, `s` (the singular values), `rcond` and `work` (whose length is `lwork`; `rwork` for complex).\n//!\n//! # Errors\n//! The dimension arguments and the length of `work`.\n//!\n//! # Returns\n//! `Ok((rank, info))`: the effective rank, and a positive `info` when the SVD did not converge.\n',
 [dict(src='gelss', kwargs=dict(drop=('LWORK',), returns=('RANK','INFO'), prologue=['lwork = work.len() as i32;']))],
 'sdcz')
