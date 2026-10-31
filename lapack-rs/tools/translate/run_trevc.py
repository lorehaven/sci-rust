import sys
sys.path.insert(0,'.')
from asm_generic import *
from autocall import ENUMS
EA = {'TRANS': 'Trans', 'UPLO': 'Uplo', 'DIAG': 'Diag', 'SIDE': 'EigSide', 'HOWMNY': 'Howmny', 'EIGSRC': 'bool', 'INITV': 'bool'}
LO = {'SIDE': ('enum', ENUMS['EigSide']), 'HOWMNY': ('enum', ENUMS['Howmny']), 'EIGSRC': ('bool', 'Q'), 'INITV': ('bool', 'U')}
doc = '''//! # Purpose
//! `trevc` computes some or all of the right and/or left eigenvectors of an upper quasi-triangular (triangular) matrix `T` (the Schur form from `hseqr`), optionally back-transforming them with the Schur vectors; `hsein` uses inverse iteration to find specified right and/or left eigenvectors of an upper Hessenberg matrix `H`.
//!
//! # Arguments
//! `side`: [`EigSide`], `howmny`: [`Howmny`] (`trevc`); `eigsrc` is `true` when the eigenvalues come from `hseqr` and `initv` is `true` when starting vectors are supplied (`hsein`); `select` marks the requested eigenvectors; `work` (`rwork` for the complex forms).
//!
//! # Errors
//! The dimension arguments.
//!
//! # Returns
//! `trevc`: `Ok(m)`, the number of columns used; `hsein`: `Ok((m, info))` with a positive `info` counting vectors that failed to converge.
'''
build('trevc', 'Eigenvectors of quasi-triangular and Hessenberg matrices: `trevc`, `hsein`.', doc,
 [dict(src='trevc', precs='sdcz', kwargs=dict(drop=('INFO',), returns=('M',), enum_args=EA, lsame_over=LO)),
  dict(src='hsein', precs='sdcz', kwargs=dict(returns=('M', 'INFO'), enum_args=EA, lsame_over=LO))],
 'sdcz')
