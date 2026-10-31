import sys
sys.path.insert(0,'.')
from asm_generic import *
from xblas_adapters import xblas_adapters
kw = dict(returns=('INFO',))
items = [dict(src=f'la_{f}rfsx_extended', junk=('CHLA_TRANSTYPE',), kwargs=dict(kw), adapters=xblas_adapters, **({'precs': 'cz'} if f == 'he' else {})) for f in ('ge', 'gb', 'po', 'sy', 'he')]
build('la_rfsx_extended', 'Extra-precise iterative refinement: `la_gerfsx_extended`, `la_gbrfsx_extended`, `la_porfsx_extended`, `la_syrfsx_extended`, `la_herfsx_extended`.',
 '//! # Purpose\n//! Improves the computed solution `Y` of `A*Y = B` (general, general band, symmetric/Hermitian positive definite, symmetric indefinite or Hermitian indefinite) by iterative refinement whose residuals are accumulated in extra precision (see [`crate::xblas`]), and bounds the error: a normwise and a componentwise bound per right-hand side in `err_bnds_norm`/`err_bnds_comp`, and the componentwise backward error in `berr_out`.\n//!\n//! # Arguments\n//! These are the workhorses behind the `*rfsx` drivers. `prec_type` and `trans_type` (or `uplo`) carry the BLAST constants the drivers obtain from `ilaprec`, `ilatrans` and `ilauplo` (`214` extra precision; `111`/`112`/`113` for no-transpose/transpose/conjugate-transpose; `121`/`122` for upper/lower). `res`, `ayb`, `dy` and `y_tail` are workspaces of length `n`.\n//!\n//! # Errors\n//! Never fails on valid dimensions; the `Result` carries the crate-wide argument checks of the callees.\n//!\n//! # Returns\n//! `Ok(info)`: `0` on success.\n',
 items, 'sdcz', extra_uses='use crate::xblas::{blas_trans_, blas_uplo_};')
