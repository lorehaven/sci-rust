//! Typed replacements for LAPACK's `CHARACTER*1` option arguments.
//!
//! Reference LAPACK selects behaviour with single characters: `UPLO = 'U'`,
//! `TRANS = 'N'`, and so on. Every routine that takes one validates it at
//! entry and reports `INFO = -k` if it is not recognised — roughly 1425
//! routines do this.
//!
//! Here those arguments are enums. An unrecognised option becomes impossible
//! to construct rather than something to check for, which removes that entire
//! class of error from the API: `tbmv` has nine arguments and the reference
//! validates six of them, but three of those checks are for option characters
//! and simply do not exist here.
//!
//! [`from_char`](Uplo::from_char) is provided on each type for callers holding
//! a character — reading a driver file, or bridging from Fortran-shaped code.
//! It applies the same case-insensitive matching as [`crate::blas::lsame`], so
//! `'u'` and `'U'` are both accepted.

use crate::blas::lsame::lsame;

/// Which triangle of a matrix is referenced.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Uplo {
    /// Upper triangle (`'U'`).
    Upper,
    /// Lower triangle (`'L'`).
    Lower,
}

/// Whether and how a matrix is transposed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Trans {
    /// Use the matrix as-is (`'N'`).
    NoTranspose,
    /// Use its transpose (`'T'`).
    Transpose,
    /// Use its conjugate transpose (`'C'`).
    ///
    /// For real element types this is the same operation as
    /// [`Trans::Transpose`], but for complex ones it conjugates the entries as
    /// well — a distinction the reference is easy to get wrong on.
    ConjugateTranspose,
}

/// What the Jacobi SVD driver does with the left singular vectors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum JacobiU {
    /// Compute `U`, overwriting `A` (`'U'`).
    Compute,
    /// Compute `U` with a caller-supplied threshold `ctol` in `WORK(1)` (`'C'`).
    Control,
    /// Do not compute `U` (`'N'`).
    NoVectors,
}

/// Accuracy and pivoting strategy of `gejsv` (`JOBA`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum JsvAccuracy {
    /// Conservative: highest accuracy, rank decisions by a safe tolerance (`'C'`).
    Conservative,
    /// Like `Conservative`, plus an estimate of the scaled condition number (`'E'`).
    Estimate,
    /// Row pivoting in the preconditioning QR factorization (`'F'`).
    RowPivot,
    /// `Estimate` and `RowPivot` together (`'G'`).
    EstimatePivot,
    /// Aggressive: rank is decided with a looser tolerance (`'A'`).
    Aggressive,
    /// Rank revealing: small diagonal entries of `R` are treated as zero (`'R'`).
    RankRevealing,
}

/// What `gejsv` does with the left singular vectors (`JOBU`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum JsvLeft {
    /// Compute the `m`-by-`n` matrix `U` (`'U'`).
    Thin,
    /// Compute the full `m`-by-`m` matrix `U` (`'F'`).
    Full,
    /// Do not compute `U`, but let its array serve as workspace (`'W'`).
    Workspace,
    /// Do not compute `U` (`'N'`).
    None,
}

/// What `gejsv` does with the right singular vectors (`JOBV`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum JsvRight {
    /// Compute `V` (`'V'`).
    Vectors,
    /// Compute `V` with Jacobi rotations on the triangular factor (`'J'`).
    Jacobi,
    /// Do not compute `V`, but let its array serve as workspace (`'W'`).
    Workspace,
    /// Do not compute `V` (`'N'`).
    None,
}

/// Whether `gejsv` deflates tiny columns (`JOBR`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum JsvRange {
    /// Keep all columns whose norm is not negligible (`'N'`).
    Keep,
    /// Treat columns with norm below `sqrt(sfmin)` as zero (`'R'`).
    Kill,
}

/// Which scalings an equilibration routine applied (`EQUED`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Equed {
    /// No equilibration (`'N'`).
    None,
    /// Row equilibration, `diag(R)·A` (`'R'`).
    Row,
    /// Column equilibration, `A·diag(C)` (`'C'`).
    Column,
    /// Both row and column equilibration, `diag(R)·A·diag(C)` (`'B'`).
    Both,
}

/// Whether an expert driver factors (and equilibrates) the matrix (`FACT`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Fact {
    /// The factors are supplied in `af` (`'F'`).
    Factored,
    /// Factor `A` without equilibrating (`'N'`).
    NotFactored,
    /// Equilibrate if needed, then factor (`'E'`).
    Equilibrate,
}

/// How the right singular vectors are handled by the Jacobi SVD routines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum JacobiV {
    /// Accumulate the rotations into an `n`-by-`n` matrix `V` (`'V'`).
    Accumulate,
    /// Apply the rotations to the `mv`-by-`n` matrix `V` supplied (`'A'`).
    Apply,
    /// Do not compute or apply `V` (`'N'`).
    NoVectors,
}

/// Whether a triangular matrix is assumed to have a unit diagonal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Diag {
    /// The diagonal is stored and used (`'N'`).
    NonUnit,
    /// The diagonal is assumed to be all ones and is not referenced (`'U'`).
    Unit,
}

/// Which side of a product a matrix appears on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Side {
    /// The matrix multiplies from the left (`'L'`).
    Left,
    /// The matrix multiplies from the right (`'R'`).
    Right,
}

/// Which order a sequence of elementary reflectors is applied in
/// (`larft`/`larfb` and the block-reflector family).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Direct {
    /// `H = H(1) H(2) ... H(k)` (`'F'`).
    Forward,
    /// `H = H(k) ... H(2) H(1)` (`'B'`).
    Backward,
    /// The transposed counterpart of the backward row-wise case (`'T'`).
    ///
    /// Accepted only by `larft`/`larft_lvl2`, together with
    /// [`Storev::Rowwise`]; every other routine treats it as not forward.
    Transposed,
}

/// How the individual reflector vectors are stored in the `V` matrix
/// (`larft`/`larfb` and the block-reflector family).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Storev {
    /// Each reflector's vector is a column of `V` (`'C'`).
    Columnwise,
    /// Each reflector's vector is a row of `V` (`'R'`).
    Rowwise,
    /// Rows of `V`, producing the transpose of the usual `T` (`'T'`).
    ///
    /// Accepted only by `larft`/`larft_lvl2`, with [`Direct::Forward`];
    /// every other routine treats it like [`Storev::Rowwise`].
    Transposed,
}

/// The order `lasrt` sorts into.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SortOrder {
    /// Sort into increasing order (`'I'`).
    Increasing,
    /// Sort into decreasing order (`'D'`).
    Decreasing,
}

/// The storage structure of the matrix `lascl` scales.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MatrixType {
    /// A full matrix (`'G'`).
    General,
    /// A lower triangular matrix (`'L'`).
    LowerTriangular,
    /// An upper triangular matrix (`'U'`).
    UpperTriangular,
    /// An upper Hessenberg matrix (`'H'`).
    UpperHessenberg,
    /// A symmetric band matrix with lower bandwidth `kl` and upper bandwidth
    /// `ku`, only the lower half stored (`'B'`).
    SymmetricBandLower,
    /// A symmetric band matrix, only the upper half stored (`'Q'`).
    SymmetricBandUpper,
    /// A band matrix in the `gbtrf` layout, with `kl` extra rows of fill-in
    /// space (`'Z'`).
    Band,
}

/// The pivot plane of a sequence of plane rotations (`lasr`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Pivot {
    /// Variable pivot: rotation `j` acts in the plane `(j, j+1)` (`'V'`).
    Variable,
    /// Top pivot: rotation `j` acts in the plane `(1, j+1)` (`'T'`).
    Top,
    /// Bottom pivot: rotation `j` acts in the plane `(j, last)` (`'B'`).
    Bottom,
}

/// Which of the two orthogonal/unitary matrices from a bidiagonal reduction
/// (`gebrd`) a routine such as `orgbr` or `ormbr` works with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Vect {
    /// `Q`, the left transformation (`'Q'`).
    Q,
    /// `Pᴴ`, the right transformation (`'P'`).
    P,
}

/// How `gesvd` returns one set of singular vectors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SvdJob {
    /// All `m` columns of `U` (or all `n` rows of `Vᴴ`) are returned (`'A'`).
    All,
    /// Only the first `min(m, n)` singular vectors are returned (`'S'`).
    Leading,
    /// The first `min(m, n)` singular vectors overwrite `A` (`'O'`).
    Overwrite,
    /// No singular vectors are computed (`'N'`).
    NoVectors,
}

/// Whether and how a tridiagonal eigensolver forms eigenvectors (`steqr`,
/// `stedc`, ...).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Compz {
    /// Compute eigenvalues only (`'N'`).
    NoVectors,
    /// Compute eigenvectors of the original matrix, updating the input
    /// orthogonal matrix `Z` (`'V'`).
    Update,
    /// Compute eigenvectors of the tridiagonal matrix, starting from the
    /// identity (`'I'`).
    Identity,
}

/// Whether a band-to-tridiagonal reduction (`sbtrd`, `hbtrd`) forms or
/// updates the orthogonal/unitary matrix `Q`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BandVect {
    /// Do not form `Q` (`'N'`).
    NoQ,
    /// Form `Q` from the identity (`'V'`).
    Form,
    /// Update the matrix `Q` supplied on entry (`'U'`).
    Update,
}

impl BandVect {
    /// The reference LAPACK character.
    #[must_use]
    pub const fn to_char(self) -> char {
        match self {
            Self::NoQ => 'N',
            Self::Form => 'V',
            Self::Update => 'U',
        }
    }
}

/// How a generalized SVD routine (`ggsvd3`, `ggsvp3`, `tgsja`) treats one of
/// its orthogonal/unitary matrices `U`, `V`, `Q`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GsvdVec {
    /// The matrix is not computed (`'N'`).
    None,
    /// The matrix is computed (`'U'`, `'V'` or `'Q'`); `tgsja` updates the
    /// matrix supplied on entry.
    Compute,
    /// The matrix is initialized to the identity first (`'I'`, `tgsja` only).
    Identity,
}

/// The sign convention of a CS decomposition (`orbdb`, `orcsd`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Signs {
    /// The upper-right block is made nonpositive (`'D'`).
    Default,
    /// The lower-left block is made nonpositive (`'O'`).
    Other,
}

impl Signs {
    /// The reference LAPACK character.
    #[must_use]
    pub const fn to_char(self) -> char {
        match self {
            Self::Default => 'D',
            Self::Other => 'O',
        }
    }
}

/// Which orthogonal/unitary transformations a band bidiagonal reduction
/// (`gbbrd`) forms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BidiagVect {
    /// Neither `Q` nor `Pᴴ` (`'N'`).
    None,
    /// `Q` only (`'Q'`).
    Q,
    /// `Pᴴ` only (`'P'`).
    P,
    /// Both (`'B'`).
    Both,
}

impl BidiagVect {
    /// The reference LAPACK character.
    #[must_use]
    pub const fn to_char(self) -> char {
        match self {
            Self::None => 'N',
            Self::Q => 'Q',
            Self::P => 'P',
            Self::Both => 'B',
        }
    }
}

/// Which quantity `disna` computes reciprocal condition numbers for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DisnaJob {
    /// Eigenvectors of a symmetric/Hermitian matrix (`'E'`).
    Eigen,
    /// Left singular vectors (`'L'`).
    Left,
    /// Right singular vectors (`'R'`).
    Right,
}

impl DisnaJob {
    /// The reference LAPACK character.
    #[must_use]
    pub const fn to_char(self) -> char {
        match self {
            Self::Eigen => 'E',
            Self::Left => 'L',
            Self::Right => 'R',
        }
    }
}

/// Whether a symmetric/Hermitian eigensolver (`syev`, `heev`, ...) computes
/// eigenvectors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EigJob {
    /// Eigenvalues only (`'N'`).
    NoVectors,
    /// Eigenvalues and eigenvectors (`'V'`).
    Vectors,
}

/// Whether a Hessenberg QR routine (`hseqr`, `trevc3`'s callers) computes
/// the full Schur form or just the eigenvalues.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SchurJob {
    /// Eigenvalues only (`'E'`).
    Eigenvalues,
    /// Eigenvalues and the Schur form `T` (`'S'`).
    Schur,
}

/// Which eigenvectors of a (quasi-)triangular matrix `trevc3` computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EigSide {
    /// Right eigenvectors only (`'R'`).
    Right,
    /// Left eigenvectors only (`'L'`).
    Left,
    /// Both left and right eigenvectors (`'B'`).
    Both,
}

/// Which of the computed eigenvectors `trevc3` returns / how.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Howmny {
    /// All eigenvectors (`'A'`).
    All,
    /// All eigenvectors, backtransformed by the matrix in `VR` / `VL`
    /// (`'B'`).
    Backtransform,
    /// The eigenvectors selected by `select` (`'S'`).
    Selected,
}

/// Which condition numbers `trsna`, `trsen` and `geevx` compute (the
/// reference's `JOB` / `SENSE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Sense {
    /// None (`'N'`); not valid for `trsna`.
    None,
    /// For eigenvalues (reciprocal condition numbers `s`) only (`'E'`).
    Eigenvalues,
    /// For the invariant subspace / eigenvectors (`sep`) only (`'V'`).
    Subspace,
    /// For both (`'B'`).
    Both,
}

/// Whether `gees` / `geesx` orders the eigenvalues on the Schur form (the
/// reference's `SORT`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SortEig {
    /// Eigenvalues are not ordered (`'N'`).
    NotSorted,
    /// Eigenvalues are ordered by the selection function (`'S'`).
    Sorted,
}

/// Which eigenvalues a selective eigensolver computes (`stebz`, `syevx`,
/// ...; the reference's `RANGE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EigRange {
    /// All eigenvalues (`'A'`).
    All,
    /// The eigenvalues in the half-open interval `(vl, vu]` (`'V'`).
    Value,
    /// The `il`-th through `iu`-th eigenvalues (`'I'`).
    Index,
}

/// How `stebz` orders the eigenvalues it returns (the reference's `ORDER`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EigOrder {
    /// Grouped by the split-off block of the matrix they belong to (`'B'`).
    Block,
    /// Sorted over the entire matrix (`'E'`).
    Entire,
}

/// What a balancing routine (`gebal`, `gebak`) does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BalanceJob {
    /// Neither permute nor scale (`'N'`).
    None,
    /// Permute only (`'P'`).
    Permute,
    /// Scale only (`'S'`).
    Scale,
    /// Both permute and scale (`'B'`).
    Both,
}

/// Which matrix (or vector) norm a `lan*` routine should compute.
///
/// Unlike the other option enums, several variants accept more than one
/// reference character — `'1'` and `'O'` both select the one-norm, `'F'` and
/// `'E'` the Frobenius norm — so this type spells out `from_char`/`to_char` by
/// hand rather than through [`option_enum`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Norm {
    /// `'M'` — `max|a_ij|`, the largest absolute entry. Not a true matrix norm
    /// (it is not submultiplicative), but useful and cheap.
    Max,
    /// `'1'` or `'O'` — the one-norm: the largest absolute column sum.
    One,
    /// `'I'` — the infinity-norm: the largest absolute row sum.
    Inf,
    /// `'F'` or `'E'` — the Frobenius norm: `sqrt(sum |a_ij|^2)`.
    Frobenius,
}

impl Norm {
    /// Parses the reference LAPACK character for a norm, case-insensitively.
    ///
    /// Accepts every alias the reference does: `'M'`; `'1'`/`'O'`; `'I'`;
    /// `'F'`/`'E'`. Returns `None` for anything else.
    #[must_use]
    pub const fn from_char(c: char) -> Option<Self> {
        if lsame(c, 'M') {
            Some(Self::Max)
        } else if lsame(c, 'O') || c == '1' {
            Some(Self::One)
        } else if lsame(c, 'I') {
            Some(Self::Inf)
        } else if lsame(c, 'F') || lsame(c, 'E') {
            Some(Self::Frobenius)
        } else {
            None
        }
    }

    /// The canonical reference LAPACK character for this norm (`'M'`, `'O'`,
    /// `'I'`, `'F'`).
    #[must_use]
    pub const fn to_char(self) -> char {
        match self {
            Self::Max => 'M',
            Self::One => 'O',
            Self::Inf => 'I',
            Self::Frobenius => 'F',
        }
    }
}

macro_rules! option_enum {
    ($t:ty, $doc:literal, $($variant:path => $ch:literal),+ $(,)?) => {
        impl $t {
            #[doc = concat!("Parses the reference LAPACK character for ", $doc, ".")]
            ///
            /// Matching is case-insensitive, as `lsame` does. Returns `None`
            /// for any other character.
            #[must_use]
            pub const fn from_char(c: char) -> Option<Self> {
                $(if lsame(c, $ch) { return Some($variant); })+
                None
            }

            #[doc = concat!("The reference LAPACK character for this ", $doc, ".")]
            #[must_use]
            pub const fn to_char(self) -> char {
                match self {
                    $($variant => $ch,)+
                }
            }
        }
    };
}

option_enum!(
    EigRange,
    "eigenvalue range",
    Self::All => 'A',
    Self::Value => 'V',
    Self::Index => 'I',
);
option_enum!(
    EigOrder,
    "eigenvalue order",
    Self::Block => 'B',
    Self::Entire => 'E',
);
option_enum!(
    Sense,
    "condition-number job",
    Self::None => 'N',
    Self::Eigenvalues => 'E',
    Self::Subspace => 'V',
    Self::Both => 'B',
);
option_enum!(
    SortEig,
    "eigenvalue ordering",
    Self::NotSorted => 'N',
    Self::Sorted => 'S',
);
option_enum!(
    BalanceJob,
    "balancing job",
    Self::None => 'N',
    Self::Permute => 'P',
    Self::Scale => 'S',
    Self::Both => 'B',
);
option_enum!(
    SchurJob,
    "Schur job",
    Self::Eigenvalues => 'E',
    Self::Schur => 'S',
);
option_enum!(
    EigSide,
    "eigenvector side",
    Self::Right => 'R',
    Self::Left => 'L',
    Self::Both => 'B',
);
option_enum!(
    Howmny,
    "eigenvector selection",
    Self::All => 'A',
    Self::Backtransform => 'B',
    Self::Selected => 'S',
);
option_enum!(Uplo, "triangle", Self::Upper => 'U', Self::Lower => 'L');
option_enum!(
    Trans,
    "transposition",
    Self::NoTranspose => 'N',
    Self::Transpose => 'T',
    Self::ConjugateTranspose => 'C',
);
option_enum!(Diag, "diagonal", Self::NonUnit => 'N', Self::Unit => 'U');
option_enum!(Side, "side", Self::Left => 'L', Self::Right => 'R');
option_enum!(Direct, "reflector direction", Self::Forward => 'F', Self::Backward => 'B', Self::Transposed => 'T');
option_enum!(SortOrder, "sort order", Self::Increasing => 'I', Self::Decreasing => 'D');
option_enum!(
    MatrixType,
    "matrix type",
    Self::General => 'G',
    Self::LowerTriangular => 'L',
    Self::UpperTriangular => 'U',
    Self::UpperHessenberg => 'H',
    Self::SymmetricBandLower => 'B',
    Self::SymmetricBandUpper => 'Q',
    Self::Band => 'Z',
);
option_enum!(Pivot, "pivot", Self::Variable => 'V', Self::Top => 'T', Self::Bottom => 'B');
option_enum!(Vect, "bidiagonal reduction matrix", Self::Q => 'Q', Self::P => 'P');
option_enum!(
    SvdJob,
    "singular vector job",
    Self::All => 'A',
    Self::Leading => 'S',
    Self::Overwrite => 'O',
    Self::NoVectors => 'N',
);
option_enum!(
    Compz,
    "eigenvector mode",
    Self::NoVectors => 'N',
    Self::Update => 'V',
    Self::Identity => 'I',
);
option_enum!(
    JsvAccuracy,
    "gejsv accuracy",
    Self::Conservative => 'C',
    Self::Estimate => 'E',
    Self::RowPivot => 'F',
    Self::EstimatePivot => 'G',
    Self::Aggressive => 'A',
    Self::RankRevealing => 'R',
);
option_enum!(
    JsvLeft,
    "gejsv left vectors job",
    Self::Thin => 'U',
    Self::Full => 'F',
    Self::Workspace => 'W',
    Self::None => 'N',
);
option_enum!(
    JsvRight,
    "gejsv right vectors job",
    Self::Vectors => 'V',
    Self::Jacobi => 'J',
    Self::Workspace => 'W',
    Self::None => 'N',
);
option_enum!(JsvRange, "gejsv range job", Self::Keep => 'N', Self::Kill => 'R');
option_enum!(Fact, "factorization", Self::Factored => 'F', Self::NotFactored => 'N', Self::Equilibrate => 'E');
option_enum!(
    Equed,
    "equilibration",
    Self::None => 'N',
    Self::Row => 'R',
    Self::Column => 'C',
    Self::Both => 'B',
);
option_enum!(
    JacobiU,
    "Jacobi left vectors job",
    Self::Compute => 'U',
    Self::Control => 'C',
    Self::NoVectors => 'N',
);
option_enum!(
    JacobiV,
    "Jacobi right vectors job",
    Self::Accumulate => 'V',
    Self::Apply => 'A',
    Self::NoVectors => 'N',
);
option_enum!(EigJob, "eigenvector job", Self::NoVectors => 'N', Self::Vectors => 'V');
option_enum!(Storev, "reflector storage", Self::Columnwise => 'C', Self::Rowwise => 'R', Self::Transposed => 'T');

#[cfg(test)]
mod tests {
    use super::{Diag, Direct, Norm, Side, Storev, Trans, Uplo};

    #[test]
    fn norm_characters_round_trip_and_alias() {
        for v in [Norm::Max, Norm::One, Norm::Inf, Norm::Frobenius] {
            assert_eq!(Norm::from_char(v.to_char()), Some(v));
        }
        // Aliases and case-insensitivity.
        assert_eq!(Norm::from_char('1'), Some(Norm::One));
        assert_eq!(Norm::from_char('o'), Some(Norm::One));
        assert_eq!(Norm::from_char('e'), Some(Norm::Frobenius));
        assert_eq!(Norm::from_char('m'), Some(Norm::Max));
        assert_eq!(Norm::from_char('X'), None);
    }

    #[test]
    fn characters_round_trip() {
        for v in [Uplo::Upper, Uplo::Lower] {
            assert_eq!(Uplo::from_char(v.to_char()), Some(v));
        }
        for v in [
            Trans::NoTranspose,
            Trans::Transpose,
            Trans::ConjugateTranspose,
        ] {
            assert_eq!(Trans::from_char(v.to_char()), Some(v));
        }
        for v in [Diag::NonUnit, Diag::Unit] {
            assert_eq!(Diag::from_char(v.to_char()), Some(v));
        }
        for v in [Side::Left, Side::Right] {
            assert_eq!(Side::from_char(v.to_char()), Some(v));
        }
        for v in [Direct::Forward, Direct::Backward] {
            assert_eq!(Direct::from_char(v.to_char()), Some(v));
        }
        for v in [Storev::Columnwise, Storev::Rowwise] {
            assert_eq!(Storev::from_char(v.to_char()), Some(v));
        }
    }

    /// Case-insensitive, matching lsame.
    #[test]
    fn lowercase_is_accepted() {
        assert_eq!(Uplo::from_char('u'), Some(Uplo::Upper));
        assert_eq!(Trans::from_char('c'), Some(Trans::ConjugateTranspose));
        assert_eq!(Side::from_char('r'), Some(Side::Right));
    }

    #[test]
    fn unrecognised_characters_are_rejected() {
        assert_eq!(Uplo::from_char('X'), None);
        assert_eq!(Trans::from_char('Z'), None);
        assert_eq!(Diag::from_char('L'), None);
    }

    /// `Diag` and `Uplo` share the letter 'U' with different meanings, so
    /// parsing must be per-type rather than through a shared table.
    #[test]
    fn u_means_different_things_per_option() {
        assert_eq!(Uplo::from_char('U'), Some(Uplo::Upper));
        assert_eq!(Diag::from_char('U'), Some(Diag::Unit));
    }
}
