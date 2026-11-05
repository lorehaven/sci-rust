//! `scipy.spatial`: distances, nearest-neighbour search, rotations.

mod distance;
mod extras;
mod hull;
mod kdtree;
mod rotation;

pub use distance::{
    Metric, braycurtis, canberra, cdist, chebyshev, cityblock, correlation, cosine, dice,
    distance_matrix, euclidean, hamming, jaccard, jensenshannon, kulczynski1, mahalanobis,
    minkowski, pdist, rogerstanimoto, russellrao, seuclidean, sokalmichener, sokalsneath,
    sqeuclidean, squareform, squareform_to_condensed, yule,
};
pub use extras::{
    HalfspaceIntersection, Procrustes, Rectangle, directed_hausdorff, geometric_slerp, is_valid_dm,
    is_valid_y, minkowski_distance, minkowski_distance_p, num_obs_dm, num_obs_y, procrustes,
};
pub use hull::{ConvexHull, Delaunay, Voronoi, tsearch};
pub use kdtree::{KdTree, Neighbors};
pub use rotation::{Rotation, Slerp};
