import sys
sys.path.insert(0,'.')
from asm_generic import *
build('rfsx_ge_try', 'try', '//! try\n', [dict(src='la_gerfsx_extended', kwargs=dict(returns=('INFO',)), adapters=__import__('xblas_adapters').xblas_adapters)], 'd', extra_uses='use crate::xblas::{blas_trans_, blas_uplo_};')
