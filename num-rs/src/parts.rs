//! Running the parts of one call side by side: [`map`], which the threaded kernels use in place of [`std::thread::scope`].
//!
//! Each part but the first gets a thread of its own, started for the call and joined at its end. The calling thread runs a
//! part itself, a panic in a part reaches the caller, and the call returns only when every part has finished (which is what
//! lets a part borrow from the caller).

/// `f` of every part, in order of the parts. The parts run side by side (see the module documentation).
pub(crate) fn map<P: Send, R: Send>(parts: Vec<P>, f: impl Fn(P) -> R + Sync) -> Vec<R> {
    if parts.len() < 2 {
        return parts.into_iter().map(f).collect();
    }
    let mut parts = parts.into_iter();
    let first = parts.next();
    let f = &f;
    std::thread::scope(|scope| {
        let handles: Vec<_> = parts.map(|p| scope.spawn(move || f(p))).collect();
        let mut out: Vec<R> = first.map(f).into_iter().collect();
        for handle in handles {
            match handle.join() {
                Ok(r) => out.push(r),
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
        out
    })
}

#[cfg(test)]
mod tests {
    use super::map;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn results_come_in_the_order_of_the_parts_and_parts_may_borrow() {
        let data: Vec<u64> = (0..1000).collect();
        for parts in [0, 1, 2, 3, 17, 64, 300] {
            let mut out = vec![0_u64; parts * 3];
            let jobs: Vec<(usize, &mut [u64])> = out.chunks_mut(3).enumerate().collect();
            let got = map(jobs, |(i, chunk)| {
                chunk.fill(data[i]);
                i * 2
            });
            assert_eq!(got, (0..parts).map(|i| i * 2).collect::<Vec<_>>());
            assert!(out.iter().enumerate().all(|(j, &v)| v == (j / 3) as u64));
        }
    }

    #[test]
    fn a_panic_reaches_the_caller_after_every_part_has_finished() {
        for bad in [0, 1, 6] {
            let ran = AtomicUsize::new(0);
            let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                map((0..8).collect(), |i: usize| {
                    assert!(i != bad, "part {bad} fails");
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    ran.fetch_add(1, Ordering::Relaxed);
                });
            }));
            let message = caught.expect_err("the panic of a part must reach the caller");
            assert_eq!(
                message.downcast_ref::<String>(),
                Some(&format!("part {bad} fails"))
            );
            assert_eq!(ran.load(Ordering::Relaxed), 7);
            // and the next call works
            assert_eq!(map((0..8).collect(), |i: usize| i).len(), 8);
        }
        // several parts panicking at once
        let all = std::panic::catch_unwind(|| map((0..8).collect(), |i: usize| panic!("{i}")));
        assert!(all.map(|_: Vec<()>| ()).is_err());
        assert_eq!(map(vec![1, 2, 3], |i: usize| i), [1, 2, 3]);
    }

    #[test]
    fn nested_calls_run() {
        let got = map((0..6).collect(), |i: usize| {
            map((0..5).collect(), |j: usize| {
                map(vec![i, j], |v: usize| v).iter().sum::<usize>()
            })
            .iter()
            .sum::<usize>()
        });
        assert_eq!(got, (0..6).map(|i| 5 * i + 10).collect::<Vec<_>>());
    }

    #[test]
    fn callers_on_several_threads_do_not_disturb_one_another() {
        std::thread::scope(|scope| {
            for t in 0..8_usize {
                scope.spawn(move || {
                    for round in 0..200 {
                        // the number of parts, and so of workers wanted, changes from call to call
                        let parts = 1 + (t + round) % 13;
                        let mut out = vec![0_usize; parts * 64];
                        let jobs: Vec<(usize, &mut [usize])> =
                            out.chunks_mut(64).enumerate().collect();
                        map(jobs, |(i, chunk)| {
                            chunk.fill(t * 1_000_000 + round * 100 + i)
                        });
                        for (j, &v) in out.iter().enumerate() {
                            assert_eq!(v, t * 1_000_000 + round * 100 + j / 64);
                        }
                    }
                });
            }
        });
    }
}
