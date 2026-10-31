import sys
sys.path.insert(0,'.')
from asm_generic import *
from xblas_adapters import laq_adapters
EQ = {'N': 'Equed::None', 'R': 'Equed::Row', 'C': 'Equed::Column', 'B': 'Equed::Both'}
FC = {'F': 'Fact::Factored', 'N': 'Fact::NotFactored', 'E': 'Fact::Equilibrate'}
EA = {'TRANS': 'Trans', 'UPLO': 'Uplo', 'EQUED': 'Equed', 'FACT': 'Fact'}
kw = dict(returns=('RCOND', 'RPVGRW', 'INFO'), out_scalars=('EQUED',), enum_args=EA, lsame_over={'EQUED': ('enum', EQ), 'FACT': ('enum', FC)})
EAy = dict(EA, EQUED='bool')
kwy = dict(returns=('RCOND', 'RPVGRW', 'INFO'), out_scalars=('EQUED',), enum_args=EAy, lsame_over={'EQUED': ('bool', 'Y'), 'FACT': ('enum', FC)})
items = [dict(src=f'{f}svxx', adapters=laq_adapters, kwargs=dict(kw if f in ('ge', 'gb') else kwy), **({'precs': 'cz'} if f == 'he' else {})) for f in ('ge', 'gb', 'po', 'sy', 'he')]
build('svxx', 'Expert drivers with extra-precise refinement: `gesvxx`, `gbsvxx`, `posvxx`, `sysvxx`, `hesvxx`.', '//! # Purpose\n//! Expert drivers `gesvxx`, `gbsvxx`, `posvxx`, `sysvxx` and `hesvxx`: optionally equilibrate `A` (`fact`), factor it, solve `op(A)*X = B`, then refine the solution with extra-precise residuals (see [`crate::rfsx`]) and return error bounds and the reciprocal pivot growth factor.\n//!\n//! # Arguments\n//! - `fact`: whether `af`/`ipiv` hold the factorization already (`Factored`), `A` is to be factored as is (`NotFactored`), or equilibrated first (`Equilibrate`).\n//! - `equed`: `[in,out]` the equilibration applied, as in [`crate::rfsx`]; `a` and `b` are scaled in place when it is not none.\n//! - Everything else follows [`crate::rfsx`]: `x`, `berr`, `err_bnds_norm`, `err_bnds_comp`, `params`, `work`, `iwork` / `rwork`.\n//!\n//! # Errors\n//! Rejects invalid arguments, as the reference does through `XERBLA`.\n//!\n//! # Returns\n//! `Ok((rcond, rpvgrw, info))`: the reciprocal condition number, the reciprocal pivot growth, and the status (`0` on success; `1..=n` for an exactly singular factor, `n+1` when `rcond` is below machine precision).\n', items, 'sdcz', extra_uses='use crate::xblas::{blas_trans_, blas_uplo_};')
