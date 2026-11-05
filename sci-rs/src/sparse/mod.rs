//! `scipy.sparse`: sparse matrices (`CooMatrix`, `CsrMatrix`, `CscMatrix`), construction (`eye`, `diags`, `kron`, `hstack`, `vstack`,
//! `tril`, `triu`) and `scipy.sparse.linalg` solvers (`spsolve`, `cg`, `bicgstab`, `gmres`, `eigsh`, `svds`, `norm`).

pub mod csgraph;
mod extras;
mod formats;
pub mod linalg;
mod matrix;
mod operator;

pub use extras::{
    CooNd, LaplacianBc, LaplacianNd, PermType, SpNorm, Splu, bicg, block_diag, bmat, cgs,
    expand_dims, expm, expm_multiply, factorized, find, funm_multiply_krylov, gcrotmk, identity,
    inv, is_sptriangular, kronsum, lgmres, load_npz, lobpcg, lsmr, lsqr, matrix_power,
    matrix_transpose, maximum_bipartite_matching, min_weight_full_bipartite_matching, minres, norm,
    onenormest, permute_dims, qmr, rand, random, random_array, reverse_cuthill_mckee, save_npz,
    spbandwidth, spdiags, spilu, splu, spsolve_triangular, swapaxes, tfqmr,
};
pub use formats::{BsrMatrix, DiaMatrix, DokMatrix, LilMatrix};
pub use linalg::{
    EigshResult, IterativeResult, Which, WhichEigs, bicgstab, cg, eigs, eigsh, gmres, norm_fro,
    norm_one, spsolve, svds,
};
pub use matrix::{CooMatrix, CscMatrix, CsrMatrix, diags, eye, hstack, kron, tril, triu, vstack};
pub use operator::{LinearOperator, aslinearoperator, aslinearoperator_dense};
