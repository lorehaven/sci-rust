/// asum implementation
pub mod asum;

pub(crate) mod dots;

pub(crate) mod kernel;

/// axpby implementation
pub mod axpby;

/// axpy implementation
pub mod axpy;

/// cabs1 implementation
pub mod cabs1;

/// copy implementation
pub mod copy;

/// dot implementation
pub mod dot;

/// gemm implementation
pub mod gemm;

/// gemmtr implementation
pub mod gemmtr;

/// gemv implementation
pub mod gemv;

/// gbmv implementation
pub mod gbmv;

/// herk implementation
pub mod herk;

/// ger, geru and gerc (rank-1 update) implementation
pub mod ger;

/// iamax implementation
pub mod iamax;

/// lsame implementation
pub mod lsame;

/// nrm2 implementation
pub mod nrm2;

/// rot implementation
pub mod rot;

/// rotg implementation
pub mod rotg;

/// rotm and rotmg implementation
pub mod rotm;

/// scal implementation
pub mod scal;

/// swap implementation
pub mod swap;

/// sbmv and hbmv implementation
pub mod sbmv;

/// spmv and hpmv implementation
pub mod spmv;

/// spr and hpr implementation
pub mod spr;

/// spr2 and hpr2 implementation
pub mod spr2;

/// skewsymv, skewsyr2, skewsymm and skewsyr2k implementation
pub mod skewsym;

/// symm and hemm implementation
pub mod symm;

/// symv and hemv implementation
pub mod symv;

/// syr and her implementation
pub mod syr;

/// syr2 and her2 implementation
pub mod syr2;

/// syr2k and her2k implementation
pub mod syr2k;

/// syrk implementation
pub mod syrk;

/// tbmv implementation
pub mod tbmv;

/// tbsv implementation
pub mod tbsv;

/// tpmv implementation
pub mod tpmv;

/// tpsv implementation
pub mod tpsv;

/// trmm implementation
pub mod trmm;

/// trmv implementation
pub mod trmv;

/// trsm implementation
pub mod trsm;

/// trsv implementation
pub mod trsv;

/// First index of a vector traversed with stride `inc`.
///
/// A negative increment walks the vector backwards, so traversal starts at the
/// far end. The reference spells this as
/// `IF (INCX.LT.0) IX = (-N+1)*INCX + 1` in every Level-1 routine that accepts
/// a negative stride; it is factored out here so the expression exists once.
pub(crate) const fn start_index(n: i32, inc: i32) -> i32 {
    if inc < 0 { (-n + 1) * inc + 1 } else { 1 }
}
