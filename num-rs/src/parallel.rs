//! Splitting the work on an array among threads, for the elementwise kernels whose arithmetic is heavy enough to repay it.
//!
//! The output is cut into disjoint parts with `chunks_mut`-style splitting, one per thread, so no two threads touch the same
//! element and no `unsafe` is needed. A thread costs about ten microseconds to start, so a part must hold enough work to be
//! worth that: the callers say how many elements make a part.

/// The most threads one call uses (the cores, not the hyper-threads, of a large machine).
const MAX_THREADS: usize = 16;

/// The threads a call may use: the cores, capped. Asking the system costs several microseconds (it reads the control groups),
/// which is more than the whole of a small call, so it is asked once.
pub(crate) fn cores() -> usize {
    static CORES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CORES.get_or_init(|| {
        std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(MAX_THREADS)
    })
}

/// Runs `f(start, part)` on parts of `out`, where `part` is `out[start..start + part.len()]`; on the calling thread alone if
/// `out` is too short to give each of two threads `per_thread` elements. Parts start at multiples of 256, the block size the
/// kernels work in.
pub(crate) fn fill_parallel(
    out: &mut [f64],
    per_thread: usize,
    f: impl Fn(usize, &mut [f64]) + Sync,
) {
    let n = out.len();
    let threads = cores().min(n / per_thread.max(1));
    if threads < 2 {
        f(0, out);
        return;
    }
    let share = n.div_ceil(threads).div_ceil(256) * 256;
    let f = &f;
    std::thread::scope(|scope| {
        let mut rest = out;
        let mut start = 0;
        while rest.len() > share {
            let (head, tail) = rest.split_at_mut(share);
            scope.spawn(move || f(start, head));
            start += share;
            rest = tail;
        }
        // the last part is the calling thread's own
        f(start, rest);
    });
}
