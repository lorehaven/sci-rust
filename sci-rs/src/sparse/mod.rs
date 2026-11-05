//! `scipy.sparse`: sparse matrices (`CooMatrix`, `CsrMatrix`, `CscMatrix`), construction (`eye`, `diags`, `kron`, `hstack`, `vstack`,
//! `tril`, `triu`) and `scipy.sparse.linalg` solvers (`spsolve`, `cg`, `bicgstab`, `gmres`, `eigsh`, `svds`, `norm`).

pub mod csgraph;
mod extras;
mod formats;
mod linalg;
mod matrix;

pub use extras::{
    SpNorm, Splu, bicg, block_diag, bmat, cgs, expm, expm_multiply, factorized, find, identity,
    inv, is_sptriangular, kronsum, lsqr, matrix_power, minres, norm, spbandwidth, spdiags, splu,
    spsolve_triangular,
};
pub use formats::{BsrMatrix, DiaMatrix, DokMatrix, LilMatrix};
pub use linalg::{
    EigshResult, IterativeResult, Which, WhichEigs, bicgstab, cg, eigs, eigsh, gmres, norm_fro,
    norm_one, spsolve, svds,
};
pub use matrix::{CooMatrix, CscMatrix, CsrMatrix, diags, eye, hstack, kron, tril, triu, vstack};
