//! `scipy.sparse`: sparse matrices (`CooMatrix`, `CsrMatrix`, `CscMatrix`), construction (`eye`, `diags`, `kron`, `hstack`, `vstack`,
//! `tril`, `triu`) and `scipy.sparse.linalg` solvers (`spsolve`, `cg`, `bicgstab`, `gmres`, `norm`).

mod linalg;
mod matrix;

pub use linalg::{IterativeResult, bicgstab, cg, gmres, norm_fro, norm_one, spsolve};
pub use matrix::{CooMatrix, CscMatrix, CsrMatrix, diags, eye, hstack, kron, tril, triu, vstack};
