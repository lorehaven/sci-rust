import sys
sys.path.insert(0,'.')
from asm_generic import *
build('gelsy', 'Minimum-norm least squares by complete orthogonal factorization: `gelsy`.',
 '//! # Purpose\n//! Computes the minimum-norm solution to `min ||A*X - B||` using a complete orthogonal factorization of `A` (QR with column pivoting followed by an RZ factorization).\n//!\n//! # Arguments\n//! The matrices, `jpvt`, `rcond` and `work` (whose length is `lwork`).\n//!\n//! # Errors\n//! The dimension arguments and the length of `work`.\n//!\n//! # Returns\n//! `Ok(rank)`, the effective rank of `A`.\n',
 [dict(src='gelsy', kwargs=dict(drop=('LWORK','INFO'), returns=('RANK',), prologue=['lwork = work.len() as i32;']))],
 'sdcz')
