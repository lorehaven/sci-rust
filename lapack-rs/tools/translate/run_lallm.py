import sys
sys.path.insert(0,'.')
from asm_generic import *
kw = dict(drop=('INFO',))
items = [dict(src=n, kwargs=dict(kw)) for n in ('lall2', 'lallm_blocked', 'lallm_recursive', 'lallm')]
build('lallm', 'Triangular products `L*L^H` / `U^H*U`: `lall2`, `lallm_blocked`, `lallm_recursive`, `lallm`.',
 '//! # Purpose\n//! Computes the product `L * L^H` (`uplo = Lower`) or `U^H * U` (`uplo = Upper`) of a triangular factor stored in `A`, overwriting the factor with the corresponding triangle of the result; the other triangle is not referenced. The mirror image of `lauum`: `lall2` is the unblocked kernel, `lallm_blocked` and `lallm_recursive` the two level-3 algorithms, and `lallm` the driver (which uses the recursive one).\n//!\n//! # Arguments\n//! - `uplo`: Which triangle of `a` holds the factor.\n//! - `n`: The order of the factor. `n >= 0`.\n//! - `a`: `[in,out]` the factor, overwritten by the product (`lda >= max(1, n)`).\n//!\n//! # Errors\n//! `uplo` (1), `n` (2) and `lda` (4).\n',
 items, 'sdcz')
