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
}

/// How the individual reflector vectors are stored in the `V` matrix
/// (`larft`/`larfb` and the block-reflector family).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Storev {
    /// Each reflector's vector is a column of `V` (`'C'`).
    Columnwise,
    /// Each reflector's vector is a row of `V` (`'R'`).
    Rowwise,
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
option_enum!(Direct, "reflector direction", Self::Forward => 'F', Self::Backward => 'B');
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
option_enum!(EigJob, "eigenvector job", Self::NoVectors => 'N', Self::Vectors => 'V');
option_enum!(Storev, "reflector storage", Self::Columnwise => 'C', Self::Rowwise => 'R');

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
