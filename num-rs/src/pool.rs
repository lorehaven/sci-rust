//! Running the parts of one call side by side: [`map`], which the threaded kernels use in place of [`std::thread::scope`].
//!
//! In the default build each part but the first gets a thread of its own, started for the call and joined at its end. With
//! the `unsafe` feature the parts are run by a pool of worker threads that are started once and sleep between calls, which
//! makes a call cost a few microseconds in place of tens per thread.
//!
//! In both builds the calling thread runs a part itself, a panic in a part reaches the caller, and the call returns only when
//! every part has finished (which is what lets a part borrow from the caller). Parts must not wait for one another: the pool
//! may run any number of them one after the other on one thread.

/// `f` of every part, in order of the parts. The parts run side by side (see the module documentation).
pub(crate) fn map<P: Send, R: Send>(parts: Vec<P>, f: impl Fn(P) -> R + Sync) -> Vec<R> {
    if parts.len() < 2 {
        return parts.into_iter().map(f).collect();
    }
    map_threaded(parts, &f)
}

#[cfg(not(feature = "unsafe"))]
fn map_threaded<P: Send, R: Send>(parts: Vec<P>, f: &(impl Fn(P) -> R + Sync)) -> Vec<R> {
    let mut parts = parts.into_iter();
    let first = parts.next();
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

/// One part to run, and the place for its result.
#[cfg(feature = "unsafe")]
type Slot<P, R> = (std::sync::Mutex<Option<P>>, std::sync::Mutex<Option<R>>);

#[cfg(feature = "unsafe")]
fn map_threaded<P: Send, R: Send>(parts: Vec<P>, f: &(impl Fn(P) -> R + Sync)) -> Vec<R> {
    use std::sync::Mutex;
    // each part is taken, and its result put down, by the one thread that runs it: the locks are never contended
    let slots: Vec<Slot<P, R>> = parts
        .into_iter()
        .map(|p| (Mutex::new(Some(p)), Mutex::new(None)))
        .collect();
    workers::run(slots.len(), &|i| {
        let (part, result) = &slots[i];
        if let Some(part) = workers::lock(part).take() {
            let r = f(part);
            *workers::lock(result) = Some(r);
        }
    });
    slots
        .into_iter()
        .map(|(_, result)| {
            result
                .into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .unwrap_or_else(|| unreachable!("every part has run"))
        })
        .collect()
}

/// The pool: worker threads that sleep until a job is queued.
///
/// A job is a borrowed closure and a count of parts. Workers, and the thread that queued the job, claim part numbers from a
/// shared counter until there are none left. Because the queuing thread claims parts too, a job finishes even if every
/// worker is busy elsewhere (or none could be started), so callers on several threads cannot deadlock one another. A job
/// queued from inside a part (a nested call) runs its parts one after the other on the thread it is on.
#[cfg(feature = "unsafe")]
mod workers {
    use std::any::Any;
    use std::cell::Cell;
    use std::collections::VecDeque;
    use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
    use std::thread::Thread;

    /// The most workers there ever are, whatever thread count is asked for.
    const MAX_WORKERS: usize = 255;

    /// What a job runs, its borrow's lifetime erased.
    type Task = *const (dyn Fn(usize) + Sync + 'static);

    struct Job {
        /// The caller's closure. Valid while `unfinished` is not zero; see [`Job::work`].
        task: Task,
        parts: usize,
        /// The next part number to claim.
        next: AtomicUsize,
        /// Parts that have not finished (claimed or not).
        unfinished: AtomicUsize,
        /// The thread waiting in [`run`].
        caller: Thread,
        /// What the parts that panicked threw.
        panics: Mutex<Vec<Box<dyn Any + Send>>>,
    }

    // SAFETY: every field but `task` is `Send`; `task` points to a closure that is `Sync`, so calling it from the thread the
    // job is moved to is sound, and `run` keeps the closure alive for as long as any thread may call it.
    unsafe impl Send for Job {}
    // SAFETY: as above: `task` is only used to call a `Sync` closure through a shared reference; the other fields are `Sync`.
    unsafe impl Sync for Job {}

    struct Queue {
        jobs: VecDeque<Arc<Job>>,
        workers: usize,
    }

    static QUEUE: Mutex<Queue> = Mutex::new(Queue {
        jobs: VecDeque::new(),
        workers: 0,
    });
    static WAKE: Condvar = Condvar::new();

    thread_local! {
        /// Whether this thread is running a part of a job.
        static IN_PART: Cell<bool> = const { Cell::new(false) };
    }

    /// The lock of `m`; a panic elsewhere while it was held leaves nothing half-done here, so the poison is ignored.
    pub(super) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
        m.lock().unwrap_or_else(PoisonError::into_inner)
    }

    impl Job {
        /// Claims and runs parts until none are left. Does not unwind: a panic of a part is caught and kept for the caller.
        fn work(&self) {
            let outer = IN_PART.replace(true);
            loop {
                let i = self.next.fetch_add(1, Ordering::Relaxed);
                if i >= self.parts {
                    break;
                }
                // SAFETY: part `i` is below `parts`, is claimed by this thread alone, and is still counted in `unfinished`
                // (only this thread takes it off, below). `run` does not return or unwind before `unfinished` is zero, so
                // the closure that `task` points to, and all it borrows, is alive for the whole of this use.
                let task = unsafe { &*self.task };
                if let Err(panic) = catch_unwind(AssertUnwindSafe(|| task(i))) {
                    lock(&self.panics).push(panic);
                }
                // releases what the part wrote to the caller, whose load of `unfinished` acquires it
                if self.unfinished.fetch_sub(1, Ordering::AcqRel) == 1 {
                    self.caller.unpark();
                }
            }
            IN_PART.set(outer);
        }
    }

    fn worker() {
        loop {
            let job = {
                let mut queue = lock(&QUEUE);
                loop {
                    while queue
                        .jobs
                        .front()
                        .is_some_and(|j| j.next.load(Ordering::Relaxed) >= j.parts)
                    {
                        queue.jobs.pop_front();
                    }
                    if let Some(job) = queue.jobs.front() {
                        break Arc::clone(job);
                    }
                    queue = WAKE.wait(queue).unwrap_or_else(PoisonError::into_inner);
                }
            };
            job.work();
        }
    }

    /// The closure's address with the lifetime of its borrow forgotten.
    fn erase<'a>(task: &'a (dyn Fn(usize) + Sync + 'a)) -> Task {
        let task: *const (dyn Fn(usize) + Sync + 'a) = task;
        // SAFETY: the two pointer types differ only in the trait object's lifetime bound, so they have one layout. The result
        // is a raw pointer, which asserts nothing about how long its target lives; `Job::work` states why its use is sound.
        unsafe { std::mem::transmute::<*const (dyn Fn(usize) + Sync + 'a), Task>(task) }
    }

    /// Runs `task(i)` for every `i < parts`, on this thread and up to `parts - 1` workers, and returns when all have
    /// finished. A panic of any part is raised again here, after the others have finished.
    pub(super) fn run(parts: usize, task: &(dyn Fn(usize) + Sync)) {
        if parts < 2 || IN_PART.get() {
            (0..parts).for_each(task);
            return;
        }
        let job = Arc::new(Job {
            task: erase(task),
            parts,
            next: AtomicUsize::new(0),
            unfinished: AtomicUsize::new(parts),
            caller: std::thread::current(),
            panics: Mutex::new(Vec::new()),
        });
        let helpers = (parts - 1).min(MAX_WORKERS);
        {
            let mut queue = lock(&QUEUE);
            while queue.workers < helpers {
                let started = std::thread::Builder::new()
                    .name("num-rs worker".to_owned())
                    .spawn(worker);
                if started.is_err() {
                    break; // fewer helpers: this thread runs what is left
                }
                queue.workers += 1;
            }
            queue.jobs.push_back(Arc::clone(&job));
        }
        for _ in 0..helpers {
            WAKE.notify_one();
        }
        // nothing from here to the end of the wait unwinds, which the soundness of `task` rests on
        job.work();
        while job.unfinished.load(Ordering::Acquire) != 0 {
            std::thread::park(); // may return early, hence the loop
        }
        lock(&QUEUE).jobs.retain(|j| !Arc::ptr_eq(j, &job));
        let panic = lock(&job.panics).pop();
        if let Some(panic) = panic {
            resume_unwind(panic);
        }
    }

    /// How many workers have been started.
    #[cfg(test)]
    pub(super) fn count() -> usize {
        lock(&QUEUE).workers
    }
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

    #[cfg(feature = "unsafe")]
    #[test]
    fn the_workers_are_kept() {
        let _ = map((0..4).collect(), |i: usize| i);
        assert!(super::workers::count() >= 3);
        let ids = || {
            map((0..4).collect(), |_: usize| {
                std::thread::sleep(std::time::Duration::from_millis(2));
                std::thread::current().name().map(str::to_owned)
            })
        };
        let caller = std::thread::current().name().map(str::to_owned);
        for name in ids().into_iter().chain(ids()) {
            assert!(name == caller || name.as_deref() == Some("num-rs worker"));
        }
    }
}
