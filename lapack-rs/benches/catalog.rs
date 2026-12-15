//! Rust-versus-Fortran timings for every routine the generator could build a
//! call for (`benches/catalog/generated.rs`, produced by
//! `tools/gen_bench_catalog.py`).
//!
//! The reference archive must be optimised for the comparison to mean
//! anything, so run it with
//!
//! ```sh
//! LAPACK_BENCH=1 cargo bench -p scirust-lapack --bench catalog -- --out target/catalog.tsv
//! python3 lapack-rs/tools/catalog_report.py target/catalog.tsv
//! ```
//!
//! Each (routine, side) is timed in a child process of this binary, so a case
//! that crashes, hangs or calls `XERBLA` (which stops the process) costs only
//! its own row. Options: `--filter REGEX`, `--out FILE`, `--list`,
//! `--timeout SECONDS`.

#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::nursery,
    dead_code,
    non_snake_case,
    unused_mut,
    unused_variables,
    unused_parens
)]

use std::hint::black_box;
use std::io::Write;
use std::os::raw::c_char;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use fortran_array::prelude::*;
use lapack_rs::larfb_gett::Ident;
use lapack_rs::options::*;
use num_core::complex::Complex;

type Fa<T> = FortranArray<T>;

// -------------------------------------------------------------- elements

pub trait El: Copy + Default + 'static {
    fn mk(re: f64, im: f64) -> Self;
    fn abs_sum(self) -> f64;
    fn is_complex() -> bool;
    /// The lower triangle of the dense column-major `a` in RFP storage (`TRANSR = 'N'`).
    fn to_rfp(a: &[Self], n: usize) -> Vec<Self>;
}

macro_rules! real_el {
    ($t:ty, $trttf:ident) => {
        impl El for $t {
            fn mk(re: f64, _im: f64) -> Self {
                re as $t
            }
            fn abs_sum(self) -> f64 {
                f64::from(self).abs()
            }
            fn is_complex() -> bool {
                false
            }
            fn to_rfp(a: &[Self], n: usize) -> Vec<Self> {
                let mut arf =
                    FortranArray::new(&vec![Self::default(); n * (n + 1) / 2], &[n * (n + 1) / 2]);
                lapack_rs::rfp::$trttf(
                    Trans::NoTranspose,
                    Uplo::Lower,
                    n as i32,
                    &FortranArray::new(a, &[n, n]),
                    n as i32,
                    &mut arf,
                )
                .unwrap();
                arf.get_data().to_vec()
            }
        }
    };
}
macro_rules! cplx_el {
    ($r:ty, $trttf:ident) => {
        impl El for Complex<$r> {
            fn mk(re: f64, im: f64) -> Self {
                Complex::new(re as $r, im as $r)
            }
            fn abs_sum(self) -> f64 {
                f64::from(self.re).abs() + f64::from(self.im).abs()
            }
            fn is_complex() -> bool {
                true
            }
            fn to_rfp(a: &[Self], n: usize) -> Vec<Self> {
                let mut arf =
                    FortranArray::new(&vec![Self::default(); n * (n + 1) / 2], &[n * (n + 1) / 2]);
                lapack_rs::rfp::$trttf(
                    Trans::NoTranspose,
                    Uplo::Lower,
                    n as i32,
                    &FortranArray::new(a, &[n, n]),
                    n as i32,
                    &mut arf,
                )
                .unwrap();
                arf.get_data().to_vec()
            }
        }
    };
}
real_el!(f32, strttf);
real_el!(f64, dtrttf);
cplx_el!(f32, ctrttf);
cplx_el!(f64, ztrttf);

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
    }
}

pub fn zeros<T: El>(n: usize) -> Vec<T> {
    vec![T::default(); n]
}

pub fn random_vec<T: El>(n: usize) -> Vec<T> {
    let mut r = Rng(0x9E37_79B9_7F4A_7C15 ^ n as u64);
    (0..n)
        .map(|_| T::mk(r.next(), if T::is_complex() { r.next() } else { 0.0 }))
        .collect()
}

/// Entries of magnitude at most `1/(2n)`: with a diagonal of order one the
/// matrix is safely nonsingular, and positive definite when symmetric.
pub fn small_vec<T: El>(n: usize) -> Vec<T> {
    let mut r = Rng(0xD1B5_4A32_D192_ED03 ^ n as u64);
    (0..n)
        .map(|_| {
            T::mk(
                0.1 * r.next(),
                if T::is_complex() { 0.1 * r.next() } else { 0.0 },
            )
        })
        .collect()
}

pub fn diag_vec<T: El>(n: usize, dom: usize) -> Vec<T> {
    let mut r = Rng(0xA076_1D64_78BD_642F ^ n as u64);
    (0..n)
        .map(|_| T::mk(2.0 + (dom as f64).sqrt() + r.next(), 0.0))
        .collect()
}

/// A diagonally dominant positive definite matrix in RFP storage (`TRANSR = 'N'`, `UPLO = 'L'`).
pub fn rfp_dominant<T: El>(n: usize) -> Vec<T> {
    T::to_rfp(&dominant::<T>(n), n)
}

/// Upper triangular `n x n` matrix (column-major, zero below the diagonal) with the diagonal
/// near `diag` and off-diagonal entries of order `1/n`.
pub fn upper_tri<T: El>(n: usize, diag: f64) -> Vec<T> {
    let mut r = Rng(0x6C62_272E_07BB_0142 ^ n as u64);
    let mut a = vec![T::default(); n * n];
    for j in 0..n {
        for i in 0..j {
            a[j * n + i] = T::mk(r.next() / n as f64, 0.0);
        }
        a[j * n + j] = T::mk(diag + r.next(), 0.0);
    }
    a
}

/// Symmetric (Hermitian) diagonally dominant `n x n` matrix, column-major.
pub fn dominant<T: El>(n: usize) -> Vec<T> {
    let mut r = Rng(0xE703_7ED1_A0B4_28DB ^ n as u64);
    let mut a = vec![T::default(); n * n];
    for j in 0..n {
        for i in 0..=j {
            if i == j {
                a[j * n + j] = T::mk(n as f64 + 1.0 + r.next(), 0.0);
            } else {
                let (re, im) = (r.next(), if T::is_complex() { r.next() } else { 0.0 });
                a[j * n + i] = T::mk(re, im);
                a[i * n + j] = T::mk(re, -im);
            }
        }
    }
    a
}

/// Band storage `ab(ld, n)`: random entries with a dominant `0`-th and
/// `2*bw`-th row (the diagonal of symmetric lower and of general band storage).
pub fn band_dominant<T: El>(ld: usize, cols: usize, bw: usize, n: usize) -> Vec<T> {
    let mut r = Rng(0x8EBC_6AF0_9C88_C6E3 ^ ld as u64);
    let mut a: Vec<T> = (0..ld * cols)
        .map(|_| {
            T::mk(
                0.5 * r.next(),
                if T::is_complex() { 0.5 * r.next() } else { 0.0 },
            )
        })
        .collect();
    for j in 0..cols {
        for row in [0usize, 2 * bw] {
            if row < ld {
                a[j * ld + row] = T::mk(n as f64 + 1.0, 0.0);
            }
        }
    }
    a
}

/// Packed lower triangle with a dominant diagonal.
pub fn packed_dominant<T: El>(len: usize, n: usize) -> Vec<T> {
    let mut r = Rng(0x589F_2A1C_E5D4_B3A7 ^ len as u64);
    let mut a: Vec<T> = (0..len)
        .map(|_| {
            T::mk(
                0.5 * r.next(),
                if T::is_complex() { 0.5 * r.next() } else { 0.0 },
            )
        })
        .collect();
    let mut idx = 0usize;
    for j in 0..n {
        if idx < len {
            a[idx] = T::mk(n as f64 + 1.0, 0.0);
        }
        idx += n - j;
    }
    a
}

/// Real data that rises within each half (`0..cut` and `cut..n`), as the merge steps of the
/// divide and conquer eigensolvers expect their two sorted eigenvalue lists.
pub fn ascending_halves<T: El>(n: usize, cut: usize) -> Vec<T> {
    (0..n)
        .map(|i| {
            let k = if i < cut { i } else { i - cut };
            T::mk(1.0 + k as f64 * 0.5 + (i < cut) as usize as f64 * 0.25, 0.0)
        })
        .collect()
}

/// The identity permutation within each half (`1..=cut` and `1..=n-cut`), the sorting
/// permutations that go with [`ascending_halves`].
pub fn perm_halves(n: usize, cut: usize) -> Vec<i32> {
    (0..n)
        .map(|i| {
            if i < cut {
                i as i32 + 1
            } else {
                (i - cut) as i32 + 1
            }
        })
        .collect()
}

/// Positive entries of order one, for routines that take squares and square roots of their data.
pub fn positive_vec<T: El>(n: usize) -> Vec<T> {
    let mut r = Rng(0x2545_F491_4F6C_DD1D ^ n as u64);
    (0..n)
        .map(|_| T::mk(1.0 + 0.5 * (r.next() + 1.0), 0.0))
        .collect()
}

/// An `n`-long split array with a single block ending at `n`, zeros after.
pub fn split_one(total: usize, n: usize) -> Vec<i32> {
    let mut v = vec![0i32; total];
    v[0] = n as i32;
    v
}

/// Workspace whose second and third entries carry the block sizes `mb` and `nb`, as the
/// `GEQR`/`GELQ` family stores them in `T`.
pub fn qr_header<T: El>(total: usize, mb: usize, nb: usize) -> Vec<T> {
    let mut v = vec![T::default(); total];
    v[1] = T::mk(mb as f64, 0.0);
    v[2] = T::mk(nb as f64, 0.0);
    v
}

/// `n` values rising from `lo` to `hi`.
pub fn ascending_range<T: El>(n: usize, lo: f64, hi: f64) -> Vec<T> {
    (0..n)
        .map(|i| T::mk(lo + (hi - lo) * i as f64 / n.max(1) as f64, 0.0))
        .collect()
}

/// `n` copies of `v`.
pub fn constant_vec<T: El>(n: usize, v: f64) -> Vec<T> {
    vec![T::mk(v, 0.0); n]
}

/// Real data rising within `0..cut` and within `cut + 1..n`, with the junction entry `cut`
/// between them (the layout of the `lasd*` merge steps).
pub fn ascending_mid<T: El>(n: usize, cut: usize) -> Vec<T> {
    (0..n)
        .map(|i| {
            let k = if i < cut {
                i
            } else if i == cut {
                0
            } else {
                i - cut - 1
            };
            T::mk(1.0 + k as f64 * 0.5 + (i < cut) as usize as f64 * 0.25, 0.0)
        })
        .collect()
}

/// The identity permutation within `0..cut` and within `cut + 1..n`, the junction entry 0.
pub fn perm_mid(n: usize, cut: usize) -> Vec<i32> {
    (0..n)
        .map(|i| {
            if i < cut {
                i as i32 + 1
            } else if i == cut {
                0
            } else {
                (i - cut - 1) as i32 + 1
            }
        })
        .collect()
}

/// `total` entries alternating between `a` and `b` (Gershgorin bounds: lower, upper, lower, ...).
pub fn alternating_vec<T: El>(total: usize, a: f64, b: f64) -> Vec<T> {
    (0..total)
        .map(|i| T::mk(if i % 2 == 0 { a } else { b }, 0.0))
        .collect()
}

/// The selection routine handed to the reference `?gees`/`?gges` family, which never calls it with `SORT = 'N'`.
pub extern "C" fn dummy_select() -> i32 {
    0
}

pub fn pad<T: El>(mut v: Vec<T>) -> Vec<T> {
    v.extend(std::iter::repeat(T::default()).take(64));
    v
}

pub fn padi(mut v: Vec<i32>) -> Vec<i32> {
    v.extend(std::iter::repeat(0).take(64));
    v
}

pub fn fa<T: Number>(v: &[T], shape: &[usize]) -> Fa<T> {
    FortranArray::new(v, shape)
}

pub fn sum_abs<T: El>(v: &[T]) -> f64 {
    v.iter()
        .map(|x| x.abs_sum())
        .filter(|x| x.is_finite())
        .sum()
}

// ------------------------------------------------------- hardware counters

/// Hardware performance counters for one batch of calls, read through `perf_event_open` (user space only,
/// so `perf_event_paranoid <= 2` is enough). A diagnostic for the catalog (`LAPACK_COUNTERS=1`); none of it is
/// part of the library.
mod counters {
    use std::os::raw::{c_int, c_long, c_ulong, c_void};

    unsafe extern "C" {
        fn syscall(num: c_long, ...) -> c_long;
        fn ioctl(fd: c_int, req: c_ulong, ...) -> c_int;
        fn read(fd: c_int, buf: *mut c_void, n: usize) -> isize;
        fn close(fd: c_int) -> c_int;
    }

    const SYS_PERF_EVENT_OPEN: c_long = 298;
    const IOC_ENABLE: c_ulong = 0x2400;
    const IOC_DISABLE: c_ulong = 0x2401;
    const IOC_RESET: c_ulong = 0x2403;
    const FLAG_GROUP: c_ulong = 1;

    /// (name, perf type, config)
    const HW: u32 = 0;
    const SW: u32 = 1;
    const CACHE: u32 = 3;
    /// The PMU holds only a few events at once, so they come in groups that are measured one after the other.
    pub const GROUPS: &[&[(&str, u32, u64)]] = &[
        &[
            ("cycles", HW, 0),
            ("instructions", HW, 1),
            ("branch-misses", HW, 5),
            ("L1D-read-miss", CACHE, 0x1_0000),
            ("page-faults", SW, 2),
        ],
        &[
            ("cycles2", HW, 0),
            ("dTLB-read-miss", CACHE, 0x1_0003),
            ("stall-frontend", HW, 7),
            ("stall-backend", HW, 8),
        ],
    ];

    pub struct Counters {
        leader: c_int,
        events: &'static [(&'static str, u32, u64)],
        fds: Vec<(usize, c_int)>,
    }

    fn open(kind: u32, config: u64, group: c_int) -> c_int {
        // struct perf_event_attr, VER5 (112 bytes)
        let mut attr = [0u8; 112];
        attr[0..4].copy_from_slice(&kind.to_ne_bytes());
        attr[4..8].copy_from_slice(&112u32.to_ne_bytes());
        attr[8..16].copy_from_slice(&config.to_ne_bytes());
        // read_format: TOTAL_TIME_ENABLED | TOTAL_TIME_RUNNING | GROUP
        attr[32..40].copy_from_slice(&((1u64 << 0) | (1 << 1) | (1 << 3)).to_ne_bytes());
        // flags: disabled (bit 0) for the leader only, exclude_kernel (5), exclude_hv (6)
        let flags: u64 = (if group < 0 { 1 } else { 0 }) | (1 << 5) | (1 << 6);
        attr[40..48].copy_from_slice(&flags.to_ne_bytes());
        // SAFETY: plain syscall with a valid attr buffer.
        unsafe {
            syscall(
                SYS_PERF_EVENT_OPEN,
                attr.as_ptr(),
                0 as c_int,
                -1 as c_int,
                group,
                0 as c_ulong,
            ) as c_int
        }
    }

    impl Counters {
        /// The events that this CPU accepts, in one group.
        pub fn new(group: usize) -> Option<Self> {
            let events = GROUPS[group];
            let mut leader = -1;
            let mut fds = Vec::new();
            for (i, &(_, kind, config)) in events.iter().enumerate() {
                let fd = open(kind, config, leader);
                if fd < 0 {
                    continue;
                }
                if leader < 0 {
                    leader = fd;
                }
                fds.push((i, fd));
            }
            (leader >= 0).then_some(Self {
                leader,
                events,
                fds,
            })
        }

        pub fn start(&self) {
            // SAFETY: ioctls on our own descriptors.
            unsafe {
                ioctl(self.leader, IOC_RESET, FLAG_GROUP);
                ioctl(self.leader, IOC_ENABLE, FLAG_GROUP);
            }
        }

        /// Stops and returns `(name, count)` for each event, scaled for multiplexing.
        pub fn stop(&self) -> Vec<(&'static str, f64)> {
            // SAFETY: ioctl and read on our own descriptors into a buffer of the documented size.
            unsafe { ioctl(self.leader, IOC_DISABLE, FLAG_GROUP) };
            let mut buf = vec![0u64; 3 + self.fds.len()];
            // SAFETY: as above.
            let got = unsafe { read(self.leader, buf.as_mut_ptr().cast(), buf.len() * 8) };
            if got < 24 {
                return Vec::new();
            }
            let (enabled, running) = (buf[1] as f64, buf[2] as f64);
            let scale = if running > 0.0 {
                enabled / running
            } else {
                1.0
            };
            self.fds
                .iter()
                .enumerate()
                .map(|(slot, &(i, _))| (self.events[i].0, buf[3 + slot] as f64 * scale))
                .collect()
        }
    }

    impl Drop for Counters {
        fn drop(&mut self) {
            for &(_, fd) in &self.fds {
                // SAFETY: closing descriptors that this value opened.
                unsafe { close(fd) };
            }
        }
    }
}

// -------------------------------------------------------------- runner

#[derive(Clone, Copy, PartialEq)]
pub enum Which {
    Rust,
    Fortran,
}

pub struct Runner {
    pub side: Which,
}

impl Runner {
    fn measure<T: Clone>(
        &self,
        name: &str,
        n: usize,
        d0: &T,
        go: impl Fn(&mut T) -> i32,
        ck: impl Fn(&T) -> f64,
    ) {
        // first call: result and a cold-cache time
        let mut d = d0.clone();
        let t = Instant::now();
        let info = go(&mut d);
        let first = t.elapsed();
        let checksum = ck(&d);
        drop(d);
        // warm up and re-estimate
        let mut est = first;
        for _ in 0..2 {
            let mut d = d0.clone();
            let t = Instant::now();
            black_box(go(&mut d));
            est = t.elapsed().min(est).max(Duration::from_nanos(1));
        }
        let k = ((2_000_000.0 / est.as_nanos() as f64).ceil() as usize).clamp(1, 4096);
        let budget = Duration::from_millis(400);
        let start = Instant::now();
        let mut samples: Vec<f64> = Vec::new();
        while samples.len() < 40 && (samples.len() < 5 || start.elapsed() < budget) {
            let mut batch: Vec<T> = (0..k).map(|_| d0.clone()).collect();
            let t = Instant::now();
            for d in batch.iter_mut() {
                black_box(go(d));
            }
            let e = t.elapsed();
            samples.push(e.as_nanos() as f64 / k as f64);
            drop(batch);
        }
        if std::env::var_os("LAPACK_COUNTERS").is_some() {
            let side = if self.side == Which::Rust {
                "rust"
            } else {
                "fortran"
            };
            let mut sums: Vec<(&str, f64)> = Vec::new();
            let rounds = 10;
            for group in 0..counters::GROUPS.len() {
                let Some(c) = counters::Counters::new(group) else {
                    continue;
                };
                let mut acc: Vec<(&str, f64)> = Vec::new();
                for _ in 0..rounds {
                    let mut batch: Vec<T> = (0..k).map(|_| d0.clone()).collect();
                    c.start();
                    for d in batch.iter_mut() {
                        black_box(go(d));
                    }
                    let got = c.stop();
                    for (j, (n, v)) in got.into_iter().enumerate() {
                        if acc.len() <= j {
                            acc.push((n, 0.0));
                        }
                        acc[j].1 += v;
                    }
                    drop(batch);
                }
                sums.extend(acc);
            }
            if sums.is_empty() {
                println!("COUNTERS\t{name}\tunavailable");
            } else {
                let per_call: Vec<String> = sums
                    .iter()
                    .map(|(n, v)| format!("{n}={:.1}", v / (rounds * k) as f64))
                    .collect();
                println!("COUNTERS\t{name}\t{side}\t{}", per_call.join("\t"));
            }
        }
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median = samples[samples.len() / 2];
        let side = if self.side == Which::Rust {
            "rust"
        } else {
            "fortran"
        };
        println!(
            "RESULT\t{name}\t{side}\t{n}\t{info}\t{checksum:e}\t{median:.1}\t{:.1}\t{k}\t{}",
            samples[0],
            samples.len()
        );
    }

    pub fn run<F: Clone, R: Clone>(
        &mut self,
        name: &str,
        n: usize,
        f0: F,
        r0: R,
        ff: impl Fn(&mut F) -> i32,
        rf: impl Fn(&mut R) -> i32,
        cf: impl Fn(&F) -> f64,
        cr: impl Fn(&R) -> f64,
    ) {
        match self.side {
            Which::Fortran => self.measure(name, n, &f0, ff, cf),
            Which::Rust => self.measure(name, n, &r0, rf, cr),
        }
    }
}

mod generated {
    use super::*;
    include!("catalog/generated.rs");
}

// ---------------------------------------------------------------- driver

fn child(name: &str, side: &str) {
    let side = if side == "rust" {
        Which::Rust
    } else {
        Which::Fortran
    };
    let mut r = Runner { side };
    for (n, f) in generated::CASES {
        if *n == name {
            f(&mut r);
            return;
        }
    }
    eprintln!("no such case: {name}");
    std::process::exit(2);
}

fn run_child(exe: &std::path::Path, name: &str, side: &str, timeout: Duration) -> (String, String) {
    let mut cmd = Command::new(exe);
    cmd.args(["--child", name, side])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut ch = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return ("spawn".into(), e.to_string()),
    };
    let start = Instant::now();
    loop {
        match ch.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {
                if start.elapsed() > timeout {
                    let _ = ch.kill();
                    let _ = ch.wait();
                    return ("timeout".into(), String::new());
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            Err(e) => return ("wait".into(), e.to_string()),
        }
    }
    let out = ch.wait_with_output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    if let Some(line) = stdout.lines().find(|l| l.starts_with("RESULT\t")) {
        return ("ok".into(), line.to_string());
    }
    let err = String::from_utf8_lossy(&out.stderr);
    let first = err
        .lines()
        .find(|l| !l.trim().is_empty())
        .unwrap_or("")
        .to_string();
    (
        format!(
            "crash({})",
            out.status.code().map_or("signal".into(), |c| c.to_string())
        ),
        first,
    )
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if let Some(i) = args.iter().position(|a| a == "--child") {
        child(&args[i + 1], &args[i + 2]);
        return;
    }
    let get = |flag: &str| {
        args.iter()
            .position(|a| a == flag)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let filter = get("--filter").map(regex_lite);
    let out_path = get("--out").unwrap_or_else(|| "catalog.tsv".into());
    let timeout = Duration::from_secs(get("--timeout").and_then(|t| t.parse().ok()).unwrap_or(40));
    if args.iter().any(|a| a == "--list") {
        for (n, _) in generated::CASES {
            println!("{n}");
        }
        return;
    }
    let exe = std::env::current_exe().unwrap();
    let mut out = std::fs::File::create(&out_path).unwrap();
    writeln!(
        out,
        "name\tside\tn\tstatus\tinfo\tchecksum\tmedian_ns\tmin_ns\tk\tsamples\tdetail"
    )
    .unwrap();
    let total = generated::CASES.len();
    for (idx, (name, _)) in generated::CASES.iter().enumerate() {
        if let Some(f) = &filter {
            if !f(name) {
                continue;
            }
        }
        for side in ["fortran", "rust"] {
            let (status, line) = run_child(&exe, name, side, timeout);
            if status == "ok" {
                let f: Vec<&str> = line.split('\t').collect();
                writeln!(
                    out,
                    "{name}\t{side}\t{}\tok\t{}\t{}\t{}\t{}\t{}\t{}\t",
                    f[3], f[4], f[5], f[6], f[7], f[8], f[9]
                )
                .unwrap();
            } else {
                writeln!(
                    out,
                    "{name}\t{side}\t0\t{status}\t0\t0\t0\t0\t0\t0\t{}",
                    line.replace('\t', " ")
                )
                .unwrap();
            }
            out.flush().unwrap();
        }
        if idx % 50 == 0 {
            eprintln!("catalog: {}/{total}", idx + 1);
        }
    }
    eprintln!("catalog: wrote {out_path}");
}

/// Tiny matcher: `a|b|c` alternatives of plain substrings, or `^prefix`.
fn regex_lite(p: String) -> impl Fn(&str) -> bool {
    let alts: Vec<String> = p.split('|').map(str::to_string).collect();
    move |s: &str| {
        alts.iter().any(|a| match a.strip_prefix('^') {
            Some(pre) => s.starts_with(pre),
            None => s.contains(a.as_str()),
        })
    }
}
