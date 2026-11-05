//! `scipy.cluster`: vector quantisation, k-means from given centroids, hierarchical clustering.

mod hierarchy;
mod vq;

pub use hierarchy::{
    Linkage, cophenet, cut_tree, fcluster_distance, fcluster_maxclust, leaves_list, linkage,
};
pub use vq::{kmeans, kmeans2, vq, whiten};
