import sys
sys.path.insert(0,'.')
from asm_generic import *
build('gelst', 'Least squares with a full-rank matrix by blocked QR or LQ: `gelst`.',
 '//! # Purpose\n//! Solves overdetermined or underdetermined real/complex linear systems involving an `m`-by-`n` matrix `A` of full rank, using a QR or LQ factorization of `A` (compact WY blocked form).\n//!\n//! # Arguments\n//! `trans`, the matrices and `work` (whose length is `lwork`).\n//!\n//! # Errors\n//! The dimension arguments and the length of `work`.\n//!\n//! # Returns\n//! `Ok(info)`: positive when `A` is rank deficient.\n',
 [dict(src='gelst', kwargs=dict(drop=('LWORK',), returns=('INFO',), prologue=['lwork = work.len() as i32;']))],
 'sdcz')
