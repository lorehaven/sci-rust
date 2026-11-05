//! `scipy.cluster`: vector quantisation, k-means from given centroids, hierarchical clustering.

mod hierarchy;
mod vq;

pub use hierarchy::{
    ClusterNode, Criterion, Dendrogram, DisjointSet, LinkOrder, Linkage, average, centroid,
    complete, cophenet, correspond, cut_tree, dendrogram, fcluster, fcluster_distance,
    fcluster_maxclust, fclusterdata, from_mlab_linkage, inconsistent, is_isomorphic, is_monotonic,
    is_valid_im, is_valid_linkage, leaders, leaves_list, linkage, max_rstat, maxdists, maxinconsts,
    median, num_obs_linkage, optimal_leaf_ordering, single, to_mlab_linkage, to_tree, ward,
    weighted,
};
pub use vq::{kmeans, kmeans2, vq, whiten};
