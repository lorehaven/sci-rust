//! Splitting the work on an array among threads, for the elementwise kernels whose arithmetic is heavy enough to repay it.
//!
//! The output is cut into disjoint parts with `chunks_mut`-style splitting, one per thread, so no two threads touch the same
//! element. A thread costs about ten microseconds to start, so a part must hold enough work to be worth that: the callers
//! say how many elements make a part. With the `unsafe` feature the parts go to the threads of [`crate::pool`], which are
//! started once, so that a part can be much smaller.
//!
//! How many threads there are is [`num_threads`], which [`set_num_threads`] and the environment variable `NUM_RS_THREADS`
//! set.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The most threads one call uses when nothing says otherwise (the cores, not the hyper-threads, of a large machine).
const MAX_THREADS: usize = 16;

/// What [`set_num_threads`] set; zero while nothing has.
static SETTING: AtomicUsize = AtomicUsize::new(0);

/// The threads the system offers, and `NUM_RS_THREADS` if it names a count. Asking the system costs several microseconds
/// (it reads the control groups), which is more than the whole of a small call, so both are asked once.
fn defaults() -> (usize, Option<usize>) {
    static DEFAULTS: OnceLock<(usize, Option<usize>)> = OnceLock::new();
    *DEFAULTS.get_or_init(|| {
        let system = std::thread::available_parallelism().map_or(1, usize::from);
        let env = std::env::var("NUM_RS_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n > 0);
        (system, env)
    })
}

/// The number of threads the threaded kernels (matrix products, sorting, the heavy elementwise functions) may use:
/// [`set_num_threads`] if it was called, else the environment variable `NUM_RS_THREADS` if it holds a positive number,
/// else every thread the system offers. One means no thread is spawned. Results do not depend on it: the work is split
/// so that each output element is computed in the same order whatever the count.
#[must_use]
pub fn num_threads() -> usize {
    let set = SETTING.load(Ordering::Relaxed);
    if set != 0 {
        return set;
    }
    let (system, env) = defaults();
    env.unwrap_or(system)
}

/// Sets the number of threads the threaded kernels may use, for the whole process (`0` is read as one). It takes effect
/// at the next call. Overrides `NUM_RS_THREADS`.
pub fn set_num_threads(n: usize) {
    SETTING.store(n.max(1), Ordering::Relaxed);
}

/// The threads an elementwise or sorting call may use: [`num_threads`] when it was set (by the function or the
/// environment), else the system's, capped at 16 (the cores, not the hyper-threads, of a large machine).
pub(crate) fn cores() -> usize {
    let (system, env) = defaults();
    if SETTING.load(Ordering::Relaxed) != 0 || env.is_some() {
        num_threads()
    } else {
        system.min(MAX_THREADS)
    }
}

/// Runs `f(start, part)` on parts of `out`, where `part` is `out[start..start + part.len()]`; on the calling thread alone if
/// `out` is too short to give each of two threads `per_thread` elements. Parts start at multiples of 256, the block size the
/// kernels work in.
pub(crate) fn fill_parallel<U: Send>(
    out: &mut [U],
    per_thread: usize,
    f: impl Fn(usize, &mut [U]) + Sync,
) {
    let n = out.len();
    let threads = cores().min(n / per_thread.max(1));
    if threads < 2 {
        f(0, out);
        return;
    }
    let share = n.div_ceil(threads).div_ceil(256) * 256;
    #[cfg(not(feature = "unsafe"))]
    split(out, 0, share, &f);
    // the pool's workers are already there: the parts are handed to them directly
    #[cfg(feature = "unsafe")]
    crate::pool::map(out.chunks_mut(share).enumerate().collect(), |(i, part)| {
        f(i * share, part);
    });
}

/// Fills `out` (which starts at `start` in the whole) in parts of at most `share`: halves it, hands the upper half to a new
/// thread, and goes on with the lower, so that the threads are started in a tree (a start takes 20 to 30 microseconds, and a
/// line of sixteen of them would cost as much as the work of a cheap kernel).
#[cfg(not(feature = "unsafe"))]
fn split<U: Send>(
    out: &mut [U],
    start: usize,
    share: usize,
    f: &(impl Fn(usize, &mut [U]) + Sync),
) {
    if out.len() <= share {
        f(start, out);
        return;
    }
    let parts = out.len().div_ceil(share);
    let mid = (parts / 2) * share;
    let (low, high) = out.split_at_mut(mid);
    std::thread::scope(|scope| {
        scope.spawn(move || split(high, start + mid, share, f));
        split(low, start, share, f);
    });
}

/// From this many values in all on, the lanes of an array are shared among threads by [`map_lanes`].
const LANES_PER_THREAD: usize = 1 << 14;

/// `f(lane, out)` for each lane of `len` values in `data` and its `out_len` values of `out`, the lanes shared among threads
/// when there is enough of them. Each lane is handled by one thread, so the results do not depend on the thread count.
pub(crate) fn map_lanes<T: Send, U: Send>(
    data: &mut [T],
    len: usize,
    out: &mut [U],
    out_len: usize,
    f: impl Fn(&mut [T], &mut [U]) + Sync,
) {
    if len == 0 || out_len == 0 {
        return;
    }
    let lanes = data.len() / len;
    let threads = cores().min(data.len() / LANES_PER_THREAD).min(lanes);
    let share = lanes.div_ceil(threads.max(1)).max(1);
    let run = |(data, out): (&mut [T], &mut [U])| {
        for (lane, out) in data.chunks_mut(len).zip(out.chunks_mut(out_len)) {
            f(lane, out);
        }
    };
    if threads < 2 {
        run((data, out));
        return;
    }
    let parts = data
        .chunks_mut(share * len)
        .zip(out.chunks_mut(share * out_len))
        .collect();
    crate::pool::map(parts, run);
}

/// Held by the tests that change the thread count, which is one for the whole process.
#[cfg(test)]
static SETTING_IN_TEST: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ndarray::NdArray;

    #[test]
    fn the_thread_count_does_not_change_results() {
        let n = 300;
        let a: Vec<f64> = (0..n * n)
            .map(|i| f64::from((i * 7919 % 1013) as u32) / 97.0)
            .collect();
        let b: Vec<f64> = (0..n * n)
            .map(|i| f64::from((i * 104_729 % 997) as u32) / 89.0)
            .collect();
        let (a, b) = (
            NdArray::from_vec(a, &[n, n]).unwrap(),
            NdArray::from_vec(b, &[n, n]).unwrap(),
        );
        let _setting = SETTING_IN_TEST
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let saved = SETTING.load(Ordering::Relaxed);
        set_num_threads(1);
        assert_eq!(num_threads(), 1);
        let one = crate::products::matmul(&a, &b).unwrap().to_vec();
        set_num_threads(7);
        assert_eq!(num_threads(), 7);
        let seven = crate::products::matmul(&a, &b).unwrap().to_vec();
        set_num_threads(0); // read as one
        assert_eq!(num_threads(), 1);
        SETTING.store(saved, Ordering::Relaxed);
        assert_eq!(one, seven);
    }
}

#[cfg(test)]
mod split_tests {
    use super::*;

    #[test]
    fn every_element_is_filled_once_with_its_own_start() {
        for n in [0, 1, 255, 256, 257, 5000, 40_000, 100_003] {
            for per_thread in [1, 100, 1000, 20_000] {
                let mut out = vec![u64::MAX; n];
                fill_parallel(&mut out, per_thread, |start, part| {
                    for (i, slot) in part.iter_mut().enumerate() {
                        assert_eq!(*slot, u64::MAX, "written twice");
                        *slot = (start + i) as u64;
                    }
                });
                assert!(
                    out.iter().enumerate().all(|(i, &v)| v == i as u64),
                    "n {n} per {per_thread}"
                );
            }
        }
    }

    #[test]
    fn the_thread_count_may_change_between_calls_and_is_kept_to() {
        let _setting = SETTING_IN_TEST
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let saved = SETTING.load(Ordering::Relaxed);
        for threads in [1, 16, 2, 40, 1, 3, 300, 4] {
            set_num_threads(threads);
            let users = std::sync::Mutex::new(std::collections::HashSet::new());
            let mut out = vec![0_usize; 100_000];
            fill_parallel(&mut out, 1, |start, part| {
                users.lock().unwrap().insert(std::thread::current().id());
                for (i, slot) in part.iter_mut().enumerate() {
                    *slot = start + i;
                }
            });
            assert!(users.lock().unwrap().len() <= threads, "{threads} threads");
            assert!(out.iter().enumerate().all(|(i, &v)| v == i));
        }
        SETTING.store(saved, Ordering::Relaxed);
    }

    #[test]
    fn results_do_not_depend_on_the_thread_count_and_nested_calls_run() {
        use crate::ndarray::NdArray;
        let n = 200_003;
        let xs: Vec<f64> = (0..n).map(|i| (i % 4093) as f64 * 0.003 - 6.0).collect();
        let a = NdArray::from_vec(xs, &[n]).unwrap();
        let _setting = SETTING_IN_TEST
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let saved = SETTING.load(Ordering::Relaxed);
        set_num_threads(1);
        let reference: Vec<Vec<f64>> = vec![
            crate::math::tan(&a).to_vec(),
            crate::math::tanh(&a).to_vec(),
            crate::math::arctan(&a).to_vec(),
            crate::math::exp(&a).to_vec(),
        ];
        for threads in [2, 3, 7, 16] {
            set_num_threads(threads);
            let got = [
                crate::math::tan(&a).to_vec(),
                crate::math::tanh(&a).to_vec(),
                crate::math::arctan(&a).to_vec(),
                crate::math::exp(&a).to_vec(),
            ];
            for (g, r) in got.iter().zip(&reference) {
                assert!(
                    g.iter().zip(r).all(|(x, y)| x.to_bits() == y.to_bits()),
                    "{threads} threads"
                );
            }
            // a kernel called from inside the parts of another call
            let mut out = vec![0.0_f64; n];
            fill_parallel(&mut out, 1000, |start, part| {
                let inner =
                    NdArray::from_vec(vec![start as f64 * 1e-6; 70_000], &[70_000]).unwrap();
                let t = crate::math::tanh(&inner).to_vec();
                part.fill(t[0]);
            });
            assert!(out.iter().all(|v| !v.is_nan()));
        }
        SETTING.store(saved, Ordering::Relaxed);
    }
}
