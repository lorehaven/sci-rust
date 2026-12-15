//! `scipy.sparse.csgraph`: connected components, shortest paths (Dijkstra, Floyd-Warshall, Bellman-Ford, Johnson), the minimum
//! spanning tree, the Laplacian, maximum flow and the breadth-first and depth-first orders. A graph is a square [`CsrMatrix`]; a
//! stored entry is an edge with that weight, an absent entry no edge.

#![allow(clippy::needless_range_loop)]

use crate::widest::widened;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

use super::matrix::CsrMatrix;
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

fn square(g: &CsrMatrix) -> Result<usize> {
    if g.nrows != g.ncols {
        return Err(value_error(
            "graph should have two dimensions with equal length",
        ));
    }
    Ok(g.nrows)
}

/// The edges `(from, to, weight)` in row-major order.
fn edges(g: &CsrMatrix) -> Vec<(usize, usize, f64)> {
    let mut out = Vec::with_capacity(g.data.len());
    for i in 0..g.nrows {
        for k in g.indptr[i]..g.indptr[i + 1] {
            out.push((i, g.indices[k], g.data[k]));
        }
    }
    out
}

/// The adjacency lists (sorted by target), with every edge also reversed when the graph is undirected (keeping the smaller weight
/// of an edge present in both directions).
fn adjacency(g: &CsrMatrix, directed: bool) -> Vec<Vec<(usize, f64)>> {
    let mut adj = vec![Vec::<(usize, f64)>::new(); g.nrows];
    for (i, j, w) in edges(g) {
        adj[i].push((j, w));
        if !directed {
            adj[j].push((i, w));
        }
    }
    for row in &mut adj {
        row.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
        row.dedup_by(|later, earlier| later.0 == earlier.0);
    }
    adj
}

/// The neighbours in the order a search visits them: the outgoing edges by target, then (for an undirected search) the incoming by
/// source, as SciPy walks the compressed rows and then the columns.
fn search_adjacency(g: &CsrMatrix, directed: bool) -> Vec<Vec<(usize, f64)>> {
    let mut adj = vec![Vec::<(usize, f64)>::new(); g.nrows];
    for (i, j, w) in edges(g) {
        adj[i].push((j, w));
    }
    if !directed {
        let mut incoming = vec![Vec::<(usize, f64)>::new(); g.nrows];
        for (i, j, w) in edges(g) {
            incoming[j].push((i, w));
        }
        for (row, inc) in adj.iter_mut().zip(incoming) {
            let mut inc = inc;
            inc.sort_by_key(|e| e.0);
            row.extend(inc);
        }
    }
    adj
}

/// `connected_components(csgraph, directed, connection)`: the number of components and the label of each node (numbered in order
/// of the first node of each component).
///
/// # Errors
/// `ValueError` for a graph that is not square.
pub fn connected_components(
    g: &CsrMatrix,
    directed: bool,
    strong: bool,
) -> Result<(usize, Vec<usize>)> {
    let n = square(g)?;
    let weak = !directed || !strong;
    if weak {
        // union-find over the edges (a stored entry is an edge, whichever way it points); the components are numbered in order of
        // their first node
        let mut parent: Vec<usize> = (0..n).collect();
        let find = |parent: &mut Vec<usize>, mut x: usize| {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        };
        for i in 0..n {
            for &j in &g.indices[g.indptr[i]..g.indptr[i + 1]] {
                let (a, b) = (find(&mut parent, i), find(&mut parent, j));
                if a != b {
                    parent[a.max(b)] = a.min(b);
                }
            }
        }
        let mut label = vec![usize::MAX; n];
        let mut count = 0;
        for s in 0..n {
            let r = find(&mut parent, s);
            if label[r] == usize::MAX {
                label[r] = count;
                count += 1;
            }
            label[s] = label[r];
        }
        return Ok((count, label));
    }
    // strong components (Tarjan, with an explicit stack so that a long path cannot overflow the call stack): linear in nodes
    // plus edges. The components are then numbered in order of their first node.
    if n >= u32::MAX as usize {
        return Err(value_error("the graph has too many nodes"));
    }
    // 32-bit indices keep the arrays small. `index[v]` is the order in which `v` was reached; once `v` has its component it is set
    // to DONE, which no `min` with a reached node's index can pick, so a neighbour that is done needs no test of its own. Each
    // frame of the call stack carries the next edge and the lowlink of its node, so the edges of a node are scanned in one loop
    // without touching the arrays between them.
    const UNSEEN: u32 = u32::MAX;
    const DONE: u32 = u32::MAX - 1;
    struct Frame {
        node: u32,
        at: u32,
        low: u32,
    }
    let indptr = &g.indptr[..=n];
    let indices = &g.indices[..indptr[n]];
    let mut index = vec![UNSEEN; n];
    let mut comp = vec![0_u32; n];
    // at most every node is on either stack
    let mut stack: Vec<u32> = Vec::with_capacity(n);
    let mut call: Vec<Frame> = Vec::with_capacity(n);
    let (mut next_index, mut ncomp) = (0_u32, 0_u32);
    for root in 0..n {
        if index[root] != UNSEEN {
            continue;
        }
        index[root] = next_index;
        stack.push(root as u32);
        call.push(Frame {
            node: root as u32,
            at: indptr[root] as u32,
            low: next_index,
        });
        next_index += 1;
        while let Some(frame) = call.last_mut() {
            let u = frame.node as usize;
            let end = indptr[u + 1];
            let mut at = frame.at as usize;
            let mut low = frame.low;
            let mut child = None;
            while at < end {
                let v = indices[at];
                at += 1;
                let iv = index[v];
                if iv == UNSEEN {
                    child = Some(v);
                    break;
                }
                low = low.min(iv);
            }
            if let Some(v) = child {
                frame.at = at as u32;
                frame.low = low;
                index[v] = next_index;
                stack.push(v as u32);
                call.push(Frame {
                    node: v as u32,
                    at: indptr[v] as u32,
                    low: next_index,
                });
                next_index += 1;
                continue;
            }
            call.pop();
            if low == index[u] {
                while let Some(w) = stack.pop() {
                    comp[w as usize] = ncomp;
                    index[w as usize] = DONE;
                    if w as usize == u {
                        break;
                    }
                }
                ncomp += 1;
            }
            if let Some(parent) = call.last_mut() {
                parent.low = parent.low.min(low);
            }
        }
    }
    const NONE: u32 = u32::MAX;
    let mut renumber = vec![NONE; ncomp as usize];
    let mut label = vec![0usize; n];
    let mut count = 0_u32;
    for s in 0..n {
        let c = comp[s] as usize;
        if renumber[c] == NONE {
            renumber[c] = count;
            count += 1;
        }
        label[s] = renumber[c] as usize;
    }
    Ok((count as usize, label))
}

/// The method of [`shortest_path`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PathMethod {
    /// Dijkstra (non-negative weights).
    Dijkstra,
    /// Floyd-Warshall.
    FloydWarshall,
    /// Bellman-Ford (negative weights allowed).
    BellmanFord,
    /// Johnson (negative weights allowed).
    Johnson,
}

#[derive(PartialEq)]
struct Node(f64, usize);

impl Eq for Node {}

impl Ord for Node {
    fn cmp(&self, other: &Self) -> Ordering {
        other.0.total_cmp(&self.0).then(other.1.cmp(&self.1))
    }
}

impl PartialOrd for Node {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn dijkstra_from(adj: &[Vec<(usize, f64)>], s: usize) -> (Vec<f64>, Vec<Option<usize>>) {
    let n = adj.len();
    let mut dist = vec![f64::INFINITY; n];
    let mut pred = vec![None; n];
    let mut heap = BinaryHeap::new();
    dist[s] = 0.0;
    heap.push(Node(0.0, s));
    while let Some(Node(d, u)) = heap.pop() {
        if d > dist[u] {
            continue;
        }
        for &(v, w) in &adj[u] {
            if d + w < dist[v] {
                dist[v] = d + w;
                pred[v] = Some(u);
                heap.push(Node(d + w, v));
            }
        }
    }
    (dist, pred)
}

fn bellman_ford_from(
    adj: &[Vec<(usize, f64)>],
    s: usize,
) -> Result<(Vec<f64>, Vec<Option<usize>>)> {
    let n = adj.len();
    let mut dist = vec![f64::INFINITY; n];
    let mut pred = vec![None; n];
    dist[s] = 0.0;
    for _ in 0..n {
        let mut changed = false;
        for u in 0..n {
            if dist[u].is_finite() {
                for &(v, w) in &adj[u] {
                    if dist[u] + w < dist[v] {
                        dist[v] = dist[u] + w;
                        pred[v] = Some(u);
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            return Ok((dist, pred));
        }
    }
    Err(NumError::new(
        ErrorKind::Value,
        "Negative cycle detected on graph",
    ))
}

/// The distances and predecessors from the given sources (all nodes if `None`); a predecessor of `None` marks the source and the
/// unreachable.
pub type Paths = (Vec<Vec<f64>>, Vec<Vec<Option<usize>>>);

/// `scipy.sparse.csgraph.shortest_path(csgraph, method, directed, unweighted)`: the distance matrix (infinite for no path) and the
/// predecessors (`None` for none; with ties the predecessor depends on the method).
///
/// # Errors
/// `ValueError` for a graph that is not square or has a negative cycle (or a negative weight with `Dijkstra`).
pub fn shortest_path(
    g: &CsrMatrix,
    method: PathMethod,
    directed: bool,
    unweighted: bool,
) -> Result<Paths> {
    let n = square(g)?;
    let mut adj = adjacency(g, directed);
    if unweighted {
        for row in &mut adj {
            for e in row {
                e.1 = 1.0;
            }
        }
    }
    let negative = adj.iter().flatten().any(|e| e.1 < 0.0);
    match method {
        PathMethod::Dijkstra => {
            if negative {
                return Err(value_error(
                    "Graph has negative weights: dijkstra requires non-negative weights",
                ));
            }
            Ok((0..n).map(|s| dijkstra_from(&adj, s)).unzip())
        }
        PathMethod::BellmanFord => {
            let mut d = Vec::new();
            let mut p = Vec::new();
            for s in 0..n {
                let (dd, pp) = bellman_ford_from(&adj, s)?;
                d.push(dd);
                p.push(pp);
            }
            Ok((d, p))
        }
        PathMethod::Johnson => {
            // reweight with the Bellman-Ford potentials from a virtual source, then Dijkstra
            let mut aug = adj.clone();
            aug.push((0..n).map(|v| (v, 0.0)).collect());
            let (h, _) = bellman_ford_from(&aug, n)?;
            let rew: Vec<Vec<(usize, f64)>> = adj
                .iter()
                .enumerate()
                .map(|(u, row)| row.iter().map(|&(v, w)| (v, w + h[u] - h[v])).collect())
                .collect();
            let mut d = Vec::new();
            let mut p = Vec::new();
            for s in 0..n {
                let (dd, pp) = dijkstra_from(&rew, s);
                d.push(
                    (0..n)
                        .map(|t| {
                            if dd[t].is_finite() {
                                dd[t] - h[s] + h[t]
                            } else {
                                dd[t]
                            }
                        })
                        .collect(),
                );
                p.push(pp);
            }
            Ok((d, p))
        }
        PathMethod::FloydWarshall => floyd_all_pairs(&adj, n),
    }
}

widened! {
    /// The relaxations of Floyd-Warshall on the `n x n` distances `d` and predecessors `pred`.
    fn floyd_relax(d: &mut [f64], pred: &mut [u64], n: usize) {
        // the row and the predecessors of the intermediate node: a pass through `k` does not change them unless `k` lies on a
        // negative cycle, which is an error whatever the distances
        let (mut through, mut before) = (vec![0.0; n], vec![0; n]);
        for k in 0..n {
            through.copy_from_slice(&d[k * n..(k + 1) * n]);
            before.copy_from_slice(&pred[k * n..(k + 1) * n]);
            for (row, from) in d.chunks_exact_mut(n).zip(pred.chunks_exact_mut(n)) {
                let first = row[k];
                if first == f64::INFINITY {
                    continue;
                }
                for (((d, p), &rest), &q) in row.iter_mut().zip(from).zip(&through).zip(&before) {
                    let via = first + rest;
                    let shorter = via < *d;
                    *d = if shorter { via } else { *d };
                    *p = if shorter { q } else { *p };
                }
            }
        }
    }
}

/// Floyd-Warshall on the adjacency lists: the distances and predecessors between all pairs.
fn floyd_all_pairs(adj: &[Vec<(usize, f64)>], n: usize) -> Result<Paths> {
    // no predecessor
    const NONE: u64 = u64::MAX;
    let mut d = vec![f64::INFINITY; n * n];
    let mut pred = vec![NONE; n * n];
    for u in 0..n {
        d[u * n + u] = 0.0;
        for &(v, w) in &adj[u] {
            if u != v && w < d[u * n + v] {
                d[u * n + v] = w;
                pred[u * n + v] = u as u64;
            }
        }
    }
    floyd_relax(&mut d, &mut pred, n);
    if (0..n).any(|i| d[i * n + i] < 0.0) {
        return Err(value_error("Negative cycle detected on graph"));
    }
    let size = n.max(1);
    Ok((
        d.chunks(size).map(<[f64]>::to_vec).collect(),
        pred.chunks(size)
            .map(|r| {
                r.iter()
                    .map(|&p| (p != NONE).then_some(p as usize))
                    .collect()
            })
            .collect(),
    ))
}

/// `minimum_spanning_tree(csgraph)`: the edges `(i, j, weight)` of a minimum spanning forest, taking the graph as undirected, by
/// Kruskal's algorithm (edges in order of weight, then position).
///
/// # Errors
/// `ValueError` for a graph that is not square or has a negative weight.
pub fn minimum_spanning_tree(g: &CsrMatrix) -> Result<Vec<(usize, usize, f64)>> {
    let n = square(g)?;
    let mut es = edges(g);
    es.sort_by(|a, b| a.2.total_cmp(&b.2));
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    let mut tree = Vec::new();
    for (i, j, w) in es {
        let (a, b) = (find(&mut parent, i), find(&mut parent, j));
        if a != b {
            parent[a] = b;
            tree.push((i, j, w));
        }
    }
    tree.sort_by_key(|e| (e.0, e.1));
    Ok(tree)
}

/// `laplacian(csgraph, normed)` of a symmetric graph, dense: `D - A`, or `I - D^{-1/2} A D^{-1/2}` when `normed`.
///
/// # Errors
/// `ValueError` for a graph that is not square.
pub fn laplacian(g: &CsrMatrix, normed: bool) -> Result<Vec<Vec<f64>>> {
    let n = square(g)?;
    let a = g.to_dense();
    let mut a2 = a.clone();
    for i in 0..n {
        a2[i][i] = 0.0;
    }
    let deg: Vec<f64> = a2.iter().map(|r| r.iter().sum()).collect();
    let mut l = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            if normed {
                let (di, dj) = (
                    if deg[i] == 0.0 { 1.0 } else { deg[i].sqrt() },
                    if deg[j] == 0.0 { 1.0 } else { deg[j].sqrt() },
                );
                l[i][j] = -a2[i][j] / (di * dj);
                if i == j {
                    l[i][j] += if deg[i] == 0.0 { 0.0 } else { 1.0 };
                }
            } else {
                l[i][j] = -a2[i][j];
                if i == j {
                    l[i][j] += deg[i];
                }
            }
        }
    }
    Ok(l)
}

/// `maximum_flow(csgraph, source, sink).flow_value` for integer capacities (Edmonds-Karp).
///
/// # Errors
/// `ValueError` for a graph that is not square, equal source and sink, or nodes out of range.
pub fn maximum_flow(g: &CsrMatrix, source: usize, sink: usize) -> Result<f64> {
    let n = square(g)?;
    if source == sink {
        return Err(value_error("source and sink vertices must differ"));
    }
    if source >= n || sink >= n {
        return Err(value_error(
            "source and sink vertices must be within the graph",
        ));
    }
    let mut cap = g.to_dense();
    let mut flow = 0.0;
    loop {
        let mut pred = vec![usize::MAX; n];
        pred[source] = source;
        let mut queue = std::collections::VecDeque::from([source]);
        while let Some(u) = queue.pop_front() {
            for v in 0..n {
                if pred[v] == usize::MAX && cap[u][v] > 0.0 {
                    pred[v] = u;
                    queue.push_back(v);
                }
            }
        }
        if pred[sink] == usize::MAX {
            return Ok(flow);
        }
        let mut bottleneck = f64::INFINITY;
        let mut v = sink;
        while v != source {
            bottleneck = bottleneck.min(cap[pred[v]][v]);
            v = pred[v];
        }
        v = sink;
        while v != source {
            cap[pred[v]][v] -= bottleneck;
            cap[v][pred[v]] += bottleneck;
            v = pred[v];
        }
        flow += bottleneck;
    }
}

/// `breadth_first_order(csgraph, i_start, directed)`: the nodes in the order a breadth-first search reaches them, and each node's
/// predecessor (`None` for the start and the unreached).
///
/// # Errors
/// `ValueError` for a graph that is not square or a start out of range.
pub fn breadth_first_order(
    g: &CsrMatrix,
    start: usize,
    directed: bool,
) -> Result<(Vec<usize>, Vec<Option<usize>>)> {
    let n = square(g)?;
    if start >= n {
        return Err(value_error("i_start must be within the graph"));
    }
    // the outgoing edges in the order stored, then (undirected) the incoming by source: the rows of the transpose
    let incoming = (!directed).then(|| g.transpose());
    let mut seen = vec![false; n];
    let mut pred = vec![None; n];
    let mut order = vec![start];
    seen[start] = true;
    let mut head = 0;
    while head < order.len() {
        let u = order[head];
        head += 1;
        let outgoing = &g.indices[g.indptr[u]..g.indptr[u + 1]];
        let back: &[usize] = incoming
            .as_ref()
            .map_or(&[], |t| &t.indices[t.indptr[u]..t.indptr[u + 1]]);
        for &v in outgoing.iter().chain(back) {
            if !seen[v] {
                seen[v] = true;
                pred[v] = Some(u);
                order.push(v);
            }
        }
    }
    Ok((order, pred))
}

/// `depth_first_order(csgraph, i_start, directed)`: the nodes in the order a depth-first search (visiting neighbours in index order)
/// reaches them, and the predecessors.
///
/// # Errors
/// As [`breadth_first_order`].
pub fn depth_first_order(
    g: &CsrMatrix,
    start: usize,
    directed: bool,
) -> Result<(Vec<usize>, Vec<Option<usize>>)> {
    let n = square(g)?;
    if start >= n {
        return Err(value_error("i_start must be within the graph"));
    }
    let adj = search_adjacency(g, directed);
    let mut seen = vec![false; n];
    let mut pred = vec![None; n];
    let mut order = vec![start];
    seen[start] = true;
    let mut stack = vec![(start, 0usize)];
    while let Some(&(u, next)) = stack.last() {
        if let Some(&(v, _)) = adj[u][next..].iter().find(|(v, _)| !seen[*v]) {
            let pos = adj[u].iter().position(|e| e.0 == v).unwrap_or(next);
            if let Some(top) = stack.last_mut() {
                top.1 = pos + 1;
            }
            seen[v] = true;
            pred[v] = Some(u);
            order.push(v);
            stack.push((v, 0));
        } else {
            stack.pop();
        }
    }
    Ok((order, pred))
}

fn edge_weight(g: &CsrMatrix, i: usize, j: usize) -> Option<f64> {
    let row = &g.indices[g.indptr[i]..g.indptr[i + 1]];
    row.binary_search(&j).ok().map(|k| g.data[g.indptr[i] + k])
}

fn pick_rows(paths: Paths, indices: Option<&[usize]>) -> Result<Paths> {
    let Some(idx) = indices else { return Ok(paths) };
    let n = paths.0.len();
    if idx.iter().any(|&i| i >= n) {
        return Err(value_error("indices out of range"));
    }
    Ok((
        idx.iter().map(|&i| paths.0[i].clone()).collect(),
        idx.iter().map(|&i| paths.1[i].clone()).collect(),
    ))
}

/// `scipy.sparse.csgraph.dijkstra(csgraph, directed, indices, unweighted, limit)`: distances and predecessors from the given
/// sources (all nodes if `None`); distances beyond `limit` are infinite.
///
/// # Errors
/// As [`shortest_path`].
pub fn dijkstra(
    g: &CsrMatrix,
    directed: bool,
    indices: Option<&[usize]>,
    unweighted: bool,
    limit: f64,
) -> Result<Paths> {
    let (mut d, p) = pick_rows(
        shortest_path(g, PathMethod::Dijkstra, directed, unweighted)?,
        indices,
    )?;
    let mut p = p;
    for (row, prow) in d.iter_mut().zip(p.iter_mut()) {
        for (v, pv) in row.iter_mut().zip(prow.iter_mut()) {
            if *v > limit {
                *v = f64::INFINITY;
                *pv = None;
            }
        }
    }
    Ok((d, p))
}

/// `scipy.sparse.csgraph.bellman_ford(csgraph, directed, indices, unweighted)`.
///
/// # Errors
/// As [`shortest_path`].
pub fn bellman_ford(
    g: &CsrMatrix,
    directed: bool,
    indices: Option<&[usize]>,
    unweighted: bool,
) -> Result<Paths> {
    pick_rows(
        shortest_path(g, PathMethod::BellmanFord, directed, unweighted)?,
        indices,
    )
}

/// `scipy.sparse.csgraph.johnson(csgraph, directed, indices, unweighted)`.
///
/// # Errors
/// As [`shortest_path`].
pub fn johnson(
    g: &CsrMatrix,
    directed: bool,
    indices: Option<&[usize]>,
    unweighted: bool,
) -> Result<Paths> {
    pick_rows(
        shortest_path(g, PathMethod::Johnson, directed, unweighted)?,
        indices,
    )
}

/// `scipy.sparse.csgraph.floyd_warshall(csgraph, directed, unweighted)`.
///
/// # Errors
/// As [`shortest_path`].
pub fn floyd_warshall(g: &CsrMatrix, directed: bool, unweighted: bool) -> Result<Paths> {
    shortest_path(g, PathMethod::FloydWarshall, directed, unweighted)
}

fn tree_from(g: &CsrMatrix, pred: &[Option<usize>], directed: bool) -> CsrMatrix {
    let n = g.nrows;
    let mut dense = vec![vec![0.0; n]; n];
    for (child, p) in pred.iter().enumerate() {
        if let Some(parent) = *p {
            let w = edge_weight(g, parent, child).or_else(|| {
                if directed {
                    None
                } else {
                    edge_weight(g, child, parent)
                }
            });
            dense[parent][child] = w.unwrap_or(0.0);
        }
    }
    CsrMatrix::from_dense(&dense)
}

/// `scipy.sparse.csgraph.breadth_first_tree(csgraph, i_start, directed)`: the edges the breadth-first search used, as a graph.
///
/// # Errors
/// As [`breadth_first_order`].
pub fn breadth_first_tree(g: &CsrMatrix, start: usize, directed: bool) -> Result<CsrMatrix> {
    let (_, pred) = breadth_first_order(g, start, directed)?;
    Ok(tree_from(g, &pred, directed))
}

/// `scipy.sparse.csgraph.depth_first_tree(csgraph, i_start, directed)`.
///
/// # Errors
/// As [`depth_first_order`].
pub fn depth_first_tree(g: &CsrMatrix, start: usize, directed: bool) -> Result<CsrMatrix> {
    let (_, pred) = depth_first_order(g, start, directed)?;
    Ok(tree_from(g, &pred, directed))
}

/// `scipy.sparse.csgraph.reconstruct_path(csgraph, predecessors, directed)`: the tree given by a predecessor row.
///
/// # Errors
/// `ValueError` if the predecessors do not fit the graph.
pub fn reconstruct_path(
    g: &CsrMatrix,
    predecessors: &[Option<usize>],
    directed: bool,
) -> Result<CsrMatrix> {
    if predecessors.len() != square(g)? {
        return Err(value_error(
            "Graph and predecessors must have the same size",
        ));
    }
    Ok(tree_from(g, predecessors, directed))
}

/// `scipy.sparse.csgraph.construct_dist_matrix(graph, predecessors, directed, null_value)`: the distances implied by predecessor
/// rows (`null_value` where there is no path).
///
/// # Errors
/// `ValueError` if the predecessors do not fit the graph.
pub fn construct_dist_matrix(
    g: &CsrMatrix,
    predecessors: &[Vec<Option<usize>>],
    directed: bool,
    null_value: f64,
) -> Result<Vec<Vec<f64>>> {
    let n = square(g)?;
    if predecessors.iter().any(|r| r.len() != n) || predecessors.is_empty() {
        return Err(value_error(
            "Graph and predecessors must have the same size",
        ));
    }
    let mut out = vec![vec![null_value; n]; predecessors.len()];
    for (i, prow) in predecessors.iter().enumerate() {
        for j in 0..n {
            if j == i {
                out[i][j] = 0.0;
                continue;
            }
            let (mut total, mut node, mut ok) = (0.0, j, true);
            let mut steps = 0;
            while node != i {
                let Some(p) = prow[node] else {
                    ok = false;
                    break;
                };
                let w = edge_weight(g, p, node).or_else(|| {
                    if directed {
                        None
                    } else {
                        edge_weight(g, node, p)
                    }
                });
                let Some(w) = w else {
                    ok = false;
                    break;
                };
                total += w;
                node = p;
                steps += 1;
                if steps > n {
                    ok = false;
                    break;
                }
            }
            if ok {
                out[i][j] = total;
            }
        }
    }
    Ok(out)
}

/// `scipy.sparse.csgraph.csgraph_from_dense(graph, null_value, nan_null, infinity_null)`.
#[must_use]
pub fn csgraph_from_dense(
    dense: &[Vec<f64>],
    null_value: f64,
    nan_null: bool,
    infinity_null: bool,
) -> CsrMatrix {
    let kept: Vec<Vec<f64>> = dense
        .iter()
        .map(|r| {
            r.iter()
                .map(|&v| {
                    let null = v == null_value
                        || (nan_null && v.is_nan())
                        || (infinity_null && v.is_infinite());
                    if null { 0.0 } else { v }
                })
                .collect()
        })
        .collect();
    CsrMatrix::from_dense(&kept)
}

/// `scipy.sparse.csgraph.csgraph_to_dense(csgraph, null_value)`.
#[must_use]
pub fn csgraph_to_dense(g: &CsrMatrix, null_value: f64) -> Vec<Vec<f64>> {
    let mut out = vec![vec![null_value; g.ncols]; g.nrows];
    for (i, j, w) in edges(g) {
        out[i][j] = w;
    }
    out
}

/// `scipy.sparse.csgraph.structural_rank(A)`: the size of a maximum matching of the rows to the columns of the sparsity pattern.
#[must_use]
pub fn structural_rank(a: &CsrMatrix) -> usize {
    let mut match_col: Vec<Option<usize>> = vec![None; a.ncols];
    fn augment(
        a: &CsrMatrix,
        row: usize,
        seen: &mut [bool],
        match_col: &mut [Option<usize>],
    ) -> bool {
        for k in a.indptr[row]..a.indptr[row + 1] {
            let c = a.indices[k];
            if seen[c] {
                continue;
            }
            seen[c] = true;
            if match_col[c].is_none_or(|r| augment(a, r, seen, match_col)) {
                match_col[c] = Some(row);
                return true;
            }
        }
        false
    }
    (0..a.nrows)
        .filter(|&r| {
            let mut seen = vec![false; a.ncols];
            augment(a, r, &mut seen, &mut match_col)
        })
        .count()
}

/// The cheapest path from `src` to `dst` that avoids the removed nodes and edges (Dijkstra, ties to the lower node), as the nodes
/// along it and its length.
fn restricted_path(
    adj: &[Vec<(usize, f64)>],
    src: usize,
    dst: usize,
    banned_nodes: &[bool],
    banned_edges: &[(usize, usize)],
) -> Option<(Vec<usize>, f64)> {
    let n = adj.len();
    let mut dist = vec![f64::INFINITY; n];
    let mut pred = vec![usize::MAX; n];
    let mut done = vec![false; n];
    dist[src] = 0.0;
    for _ in 0..n {
        let u = (0..n)
            .filter(|&v| !done[v] && dist[v].is_finite())
            .min_by(|&a, &b| dist[a].total_cmp(&dist[b]).then(a.cmp(&b)))?;
        if u == dst {
            break;
        }
        done[u] = true;
        for &(v, w) in &adj[u] {
            if banned_nodes[v] || banned_edges.contains(&(u, v)) {
                continue;
            }
            if dist[u] + w < dist[v] {
                dist[v] = dist[u] + w;
                pred[v] = u;
            }
        }
    }
    if !dist[dst].is_finite() {
        return None;
    }
    let mut path = vec![dst];
    while *path.last()? != src {
        path.push(pred[*path.last()?]);
    }
    path.reverse();
    Some((path, dist[dst]))
}

/// `scipy.sparse.csgraph.yen(csgraph, source, sink, K, directed, unweighted)`: the `K` shortest loop-free paths from `source` to
/// `sink`, as their lengths and, for each path, the predecessor row (`-9999` off the path and at the source).
///
/// # Errors
/// `ValueError` for a graph that is not square or a node out of range.
pub fn yen(
    g: &CsrMatrix,
    source: usize,
    sink: usize,
    k: usize,
    directed: bool,
    unweighted: bool,
) -> Result<(Vec<f64>, Vec<Vec<i64>>)> {
    let n = square(g)?;
    if source >= n || sink >= n {
        return Err(value_error("source and sink must be nodes of the graph"));
    }
    let mut adj = adjacency(g, directed);
    if unweighted {
        for row in &mut adj {
            for e in row.iter_mut() {
                e.1 = 1.0;
            }
        }
    }
    let no_nodes = vec![false; n];
    let Some(first) = restricted_path(&adj, source, sink, &no_nodes, &[]) else {
        return Ok((Vec::new(), Vec::new()));
    };
    let mut accepted: Vec<(Vec<usize>, f64)> = vec![first];
    let mut candidates: Vec<(Vec<usize>, f64)> = Vec::new();
    while accepted.len() < k {
        let last = accepted[accepted.len() - 1].0.clone();
        for i in 0..last.len().saturating_sub(1) {
            let spur = last[i];
            let root = &last[..=i];
            let root_len: f64 = root
                .windows(2)
                .map(|w| adj[w[0]].iter().find(|e| e.0 == w[1]).map_or(0.0, |e| e.1))
                .sum();
            let mut banned_edges = Vec::new();
            for (p, _) in &accepted {
                if p.len() > i + 1 && p[..=i] == *root {
                    banned_edges.push((p[i], p[i + 1]));
                }
            }
            let mut banned_nodes = vec![false; n];
            for &r in &root[..i] {
                banned_nodes[r] = true;
            }
            if let Some((tail, tail_len)) =
                restricted_path(&adj, spur, sink, &banned_nodes, &banned_edges)
            {
                let mut total = root[..i].to_vec();
                total.extend(tail);
                let cand = (total, root_len + tail_len);
                if !candidates.iter().any(|c| c.0 == cand.0)
                    && !accepted.iter().any(|c| c.0 == cand.0)
                {
                    candidates.push(cand);
                }
            }
        }
        if candidates.is_empty() {
            break;
        }
        let best = (0..candidates.len())
            .min_by(|&a, &b| candidates[a].1.total_cmp(&candidates[b].1).then(a.cmp(&b)))
            .unwrap_or(0);
        accepted.push(candidates.remove(best));
    }
    let dists = accepted.iter().map(|p| p.1).collect();
    let preds = accepted
        .iter()
        .map(|(p, _)| {
            let mut row = vec![-9999_i64; n];
            for w in p.windows(2) {
                row[w[1]] = w[0] as i64;
            }
            row
        })
        .collect();
    Ok((dists, preds))
}

/// A dense graph with a mask, as `numpy.ma.MaskedArray` holds the output of the `csgraph_*masked*` functions: `mask[i][j]` is
/// true where there is no edge.
#[derive(Clone, Debug, PartialEq)]
pub struct MaskedGraph {
    /// The weights (the values under the mask are kept as given).
    pub data: Vec<Vec<f64>>,
    /// True where the entry is masked, that is, where there is no edge.
    pub mask: Vec<Vec<bool>>,
}

/// `scipy.sparse.csgraph.csgraph_masked_from_dense(graph, null_value, nan_null, infinity_null)`.
///
/// # Errors
/// `ValueError` for a graph that is not square.
pub fn csgraph_masked_from_dense(
    graph: &[Vec<f64>],
    null_value: f64,
    nan_null: bool,
    infinity_null: bool,
) -> Result<MaskedGraph> {
    if graph.iter().any(|r| r.len() != graph.len()) {
        return Err(NumError::new(
            ErrorKind::Value,
            "compressed-sparse graph must be shape (N, N)",
        ));
    }
    let is_null = |v: f64| {
        (null_value.is_nan() && v.is_nan())
            || v == null_value
            || (nan_null && v.is_nan())
            || (infinity_null && v.is_infinite())
    };
    Ok(MaskedGraph {
        data: graph.to_vec(),
        mask: graph
            .iter()
            .map(|r| r.iter().map(|&v| is_null(v)).collect())
            .collect(),
    })
}

/// `scipy.sparse.csgraph.csgraph_from_masked(graph)`: the sparse graph of the unmasked entries.
///
/// # Errors
/// `ValueError` for a graph that is not square or whose mask has the wrong shape.
pub fn csgraph_from_masked(graph: &MaskedGraph) -> Result<CsrMatrix> {
    let n = graph.data.len();
    if graph.data.iter().any(|r| r.len() != n)
        || graph.mask.len() != n
        || graph.mask.iter().any(|r| r.len() != n)
    {
        return Err(NumError::new(
            ErrorKind::Value,
            "compressed-sparse graph must be shape (N, N)",
        ));
    }
    let mut indptr = vec![0];
    let (mut indices, mut data) = (Vec::new(), Vec::new());
    for i in 0..n {
        for j in 0..n {
            if !graph.mask[i][j] {
                indices.push(j);
                data.push(graph.data[i][j]);
            }
        }
        indptr.push(indices.len());
    }
    Ok(CsrMatrix {
        nrows: n,
        ncols: n,
        indptr,
        indices,
        data,
    })
}

/// `scipy.sparse.csgraph.csgraph_to_masked(csgraph)`: the dense graph with the absent entries masked (NaN underneath).
#[must_use]
pub fn csgraph_to_masked(graph: &CsrMatrix) -> MaskedGraph {
    let mut data = vec![vec![f64::NAN; graph.ncols]; graph.nrows];
    let mut mask = vec![vec![true; graph.ncols]; graph.nrows];
    for i in 0..graph.nrows {
        for k in graph.indptr[i]..graph.indptr[i + 1] {
            let slot = &mut data[i][graph.indices[k]];
            *slot = if slot.is_nan() {
                graph.data[k]
            } else {
                *slot + graph.data[k]
            };
            mask[i][graph.indices[k]] = false;
        }
    }
    MaskedGraph { data, mask }
}
