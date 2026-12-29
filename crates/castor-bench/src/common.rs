use std::process::{Command, Stdio};

use binius_field::Ghash128b;
use castor::{
    InnerSchedulePreset,
    algebra::fields::{BinaryField, Poly128},
};
use clap::ValueEnum;
use flock_field::F128;
use flock_merkle::HashKind;
use rand::{RngExt, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};

/// Configurable 256-bit cryptographic hash primitive across all benchmark suites.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HashChoice {
    Blake3,
    Sha256,
}

impl HashChoice {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Blake3 => "blake3",
            Self::Sha256 => "sha256",
        }
    }

    pub fn to_flock(self) -> HashKind {
        match self {
            Self::Blake3 => HashKind::Blake3,
            Self::Sha256 => HashKind::Sha256,
        }
    }
}

/// CLI argument wrapper for Castor's inner rate-reduction schedule presets.
#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum ScheduleArg {
    Balanced,
    Fast,
    Asymptotic,
}

impl ScheduleArg {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Balanced => "balanced",
            Self::Fast => "fast",
            Self::Asymptotic => "asymptotic",
        }
    }
}

impl From<ScheduleArg> for InnerSchedulePreset {
    fn from(value: ScheduleArg) -> Self {
        match value {
            ScheduleArg::Balanced => InnerSchedulePreset::Balanced,
            ScheduleArg::Fast => InnerSchedulePreset::Fast,
            ScheduleArg::Asymptotic => InnerSchedulePreset::Asymptotic,
        }
    }
}

/// Parse a comma-separated list of `usize` CLI arguments.
pub fn parse_usize_list(s: &str) -> Vec<usize> {
    s.split(',')
        .filter(|x| !x.trim().is_empty())
        .map(|x| x.trim().parse::<usize>().expect("invalid usize list"))
        .collect()
}

/// Bit-for-bit zero-cost conversion `Poly128 -> flock_field::F128`.
/// Both represent `GF(2)[X] / (X^128 + X^7 + X^2 + X + 1)` in little-endian `[lo, hi]` order.
#[inline(always)]
pub fn poly128_to_f128(x: Poly128) -> F128 {
    F128::new(x.lo(), x.hi())
}

/// Bit-for-bit zero-cost conversion `flock_field::F128 -> Poly128`.
#[inline(always)]
pub fn f128_to_poly128(x: F128) -> Poly128 {
    Poly128::from_lo_hi(x.lo, x.hi)
}

/// Bit-for-bit zero-cost conversion `Poly128 -> binius_field::Ghash128b`.
/// Both represent `GF(2)[X] / (X^128 + X^7 + X^2 + X + 1)` in identical little-endian order
/// (`X^127 * X = X^7 + X^2 + X + 1 = 0x87`).
#[inline(always)]
pub fn poly128_to_ghash(x: Poly128) -> Ghash128b {
    Ghash128b::new(x.to_repr())
}

/// Bit-for-bit zero-cost conversion `binius_field::Ghash128b -> Poly128`.
#[inline(always)]
pub fn ghash_to_poly128(x: Ghash128b) -> Poly128 {
    Poly128::from_repr(u128::from(x))
}

/// Zero-copy slice view `Poly128` as `flock_field::F128`.
#[inline]
pub fn poly128_slice_as_f128(src: &[Poly128]) -> &[F128] {
    const {
        assert!(core::mem::size_of::<Poly128>() == core::mem::size_of::<F128>());
        assert!(core::mem::align_of::<Poly128>() >= core::mem::align_of::<F128>());
        assert!(cfg!(target_endian = "little"));
    }
    // SAFETY: Both are 16-byte little-endian representations of `(lo: u64, hi: u64)` with
    // identical algebraic meaning in `GF(2)[X]/(X^128 + X^7 + X^2 + X + 1)`.
    unsafe { core::slice::from_raw_parts(src.as_ptr().cast::<F128>(), src.len()) }
}

/// Zero-copy mutable slice view `Poly128` as `flock_field::F128`.
#[inline]
pub fn poly128_slice_as_f128_mut(src: &mut [Poly128]) -> &mut [F128] {
    const {
        assert!(core::mem::size_of::<Poly128>() == core::mem::size_of::<F128>());
        assert!(core::mem::align_of::<Poly128>() >= core::mem::align_of::<F128>());
        assert!(cfg!(target_endian = "little"));
    }
    // SAFETY: Same layout guarantees as `poly128_slice_as_f128`.
    unsafe { core::slice::from_raw_parts_mut(src.as_mut_ptr().cast::<F128>(), src.len()) }
}

/// Deterministic dense `Poly128` vector of length `n`.
pub fn random_poly128_vec(n: usize, seed: u64) -> Vec<Poly128> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut out = Poly128::zero_vec(n);
    for v in &mut out {
        *v = Poly128::from_repr(rng.random::<u128>());
    }
    out
}

/// Deterministic evaluation point of `m` `Poly128` coordinates.
pub fn random_point(m: usize, seed: u64) -> Vec<Poly128> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..m)
        .map(|_| Poly128::from_repr(rng.random::<u128>()))
        .collect()
}

/// Evaluate a multilinear polynomial `evals[0..2^m]` at `point[0..m]` in standard LSB-first order:
/// `i = sum_{j=0}^{m-1} b_j 2^j`, returning `sum_b evals[b] * prod_j ((1-b_j)(1-r_j) + b_j r_j)`.
pub fn evaluate_multilinear_lsb(evals: &[Poly128], point: &[Poly128]) -> Poly128 {
    let n = 1usize << point.len();
    assert_eq!(evals.len(), n);
    let mut cur = evals.to_vec();
    for &r in point {
        let half = cur.len() >> 1;
        for i in 0..half {
            let a = cur[2 * i];
            let b = cur[2 * i + 1];
            cur[i] = a + r * (a + b);
        }
        cur.truncate(half);
    }
    cur[0]
}

/// Current process peak resident set size (`ru_maxrss`) in MiB.
pub fn self_peak_rss_mib() -> f64 {
    #[cfg(target_os = "linux")]
    unsafe {
        let mut usage: libc::rusage = core::mem::zeroed();
        if libc::getrusage(libc::RUSAGE_SELF, &mut usage) == 0 {
            return usage.ru_maxrss as f64 / 1024.0;
        }
    }
    0.0
}

/// Result of running the current binary in `--worker` mode as an isolated subprocess so Linux
/// `wait4` reports the exact per-run peak RSS (`ru_maxrss`).
#[derive(Debug, Clone)]
pub struct WorkerExecOutput {
    pub stdout: String,
    pub stderr: String,
    pub peak_rss_mib: f64,
    pub exit_code: Option<i32>,
    pub signal: Option<i32>,
}

/// Spawn the current executable with `args` and wait via `wait4` to measure exact child peak RSS.
pub fn spawn_self_worker(args: &[String], num_threads: usize) -> std::io::Result<WorkerExecOutput> {
    let exe = std::env::current_exe()?;
    let mut cmd = Command::new(exe);
    cmd.args(args)
        .env("RAYON_NUM_THREADS", num_threads.to_string())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn()?;

    let mut stdout_pipe = child.stdout.take().expect("piped stdout");
    let mut stderr_pipe = child.stderr.take().expect("piped stderr");
    let t_out = std::thread::spawn(move || {
        let mut buf = String::new();
        let _ = std::io::Read::read_to_string(&mut stdout_pipe, &mut buf);
        buf
    });
    let t_err = std::thread::spawn(move || {
        let mut buf = String::new();
        let _ = std::io::Read::read_to_string(&mut stderr_pipe, &mut buf);
        buf
    });

    #[cfg(target_os = "linux")]
    let (peak_rss_mib, exit_code, signal) = {
        let pid = child.id() as libc::pid_t;
        let mut status: libc::c_int = 0;
        let mut usage: libc::rusage = unsafe { core::mem::zeroed() };
        let waited = unsafe { libc::wait4(pid, &mut status, 0, &mut usage) };
        assert_eq!(waited, pid, "wait4 failed for worker pid {pid}");
        let peak_mib = usage.ru_maxrss as f64 / 1024.0;
        let exit_code = if libc::WIFEXITED(status) {
            Some(libc::WEXITSTATUS(status))
        } else {
            None
        };
        let signal = if libc::WIFSIGNALED(status) {
            Some(libc::WTERMSIG(status))
        } else {
            None
        };
        (peak_mib, exit_code, signal)
    };

    #[cfg(not(target_os = "linux"))]
    let (peak_rss_mib, exit_code, signal) = {
        let st = child.wait()?;
        (0.0, st.code(), None)
    };

    let stdout = t_out.join().unwrap_or_default();
    let stderr = t_err.join().unwrap_or_default();
    Ok(WorkerExecOutput {
        stdout,
        stderr,
        peak_rss_mib,
        exit_code,
        signal,
    })
}

/// Restrict this worker process to the first `threads` CPUs within its inherited CPU affinity set.
///
/// Prevents a 1T–16T worker launched under a wide NUMA mask (e.g. `taskset -c 0-31`) from
/// migrating onto idle low-frequency cores parked by `schedutil` or borrowing extra L3 slices from
/// unrelated CCXs.
#[cfg(target_os = "linux")]
fn restrict_affinity_to_threads(threads: usize) {
    let target = threads.max(1);
    unsafe {
        let mut current: libc::cpu_set_t = core::mem::zeroed();
        if libc::sched_getaffinity(0, core::mem::size_of::<libc::cpu_set_t>(), &mut current) != 0 {
            return;
        }
        let max_cpus = libc::CPU_SETSIZE as usize;
        let mut restricted: libc::cpu_set_t = core::mem::zeroed();
        libc::CPU_ZERO(&mut restricted);
        let mut kept = 0usize;
        for cpu in 0..max_cpus {
            if libc::CPU_ISSET(cpu, &current) {
                libc::CPU_SET(cpu, &mut restricted);
                kept += 1;
                if kept >= target {
                    break;
                }
            }
        }
        if kept > 0 {
            let _ =
                libc::sched_setaffinity(0, core::mem::size_of::<libc::cpu_set_t>(), &restricted);
        }
    }
}

/// Configure global rayon thread pool (best-effort if not yet initialized) and match process CPU
/// affinity to the worker thread count on Linux.
pub fn init_rayon_threads(threads: usize) {
    #[cfg(target_os = "linux")]
    restrict_affinity_to_threads(threads);

    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .stack_size(16 << 20)
        .build_global();
}

/// Pin the calling OS thread to the first CPU in this process's affinity mask (typically CPU 0,
/// which just ran active prover work at full boost), preventing a single-threaded verifier pool
/// thread from waking onto a parked `1.5 GHz` core under `schedutil`.
pub fn pin_current_thread_to_first_cpu() {
    #[cfg(target_os = "linux")]
    unsafe {
        let mut current: libc::cpu_set_t = core::mem::zeroed();
        if libc::sched_getaffinity(0, core::mem::size_of::<libc::cpu_set_t>(), &mut current) != 0 {
            return;
        }
        let max_cpus = libc::CPU_SETSIZE as usize;
        for cpu in 0..max_cpus {
            if libc::CPU_ISSET(cpu, &current) {
                let mut single: libc::cpu_set_t = core::mem::zeroed();
                libc::CPU_ZERO(&mut single);
                libc::CPU_SET(cpu, &mut single);
                let _ = libc::pthread_setaffinity_np(
                    libc::pthread_self(),
                    core::mem::size_of::<libc::cpu_set_t>(),
                    &single,
                );
                break;
            }
        }
    }
}

/// Run a short register-only ALU spin on the current thread so dynamic frequency governors
/// (such as `acpi-cpufreq` + `schedutil`) ramp an idle/woken core to its active boost P-state
/// before a short timed call, without touching or pre-warming benchmark data caches.
pub fn stabilize_current_cpu_clock(duration_ms: u64) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(duration_ms);
    let mut acc: u64 = 0x9E37_79B9_7F4A_7C15;
    while std::time::Instant::now() < deadline {
        for _ in 0..4096 {
            acc = acc.wrapping_mul(0xBF58_476D_1CE4_E5B9).wrapping_add(1);
        }
        std::hint::black_box(acc);
    }
}

/// Stabilize active CPU clocks across all threads in the global Rayon pool before timed runs.
pub fn stabilize_rayon_pool_clocks(duration_ms: u64) {
    rayon::broadcast(|_| stabilize_current_cpu_clock(duration_ms));
}

/// Return `(lo_idx, hi_idx)` of the middle sample(s) when sorting `values` ascending.
/// For odd lengths `lo_idx == hi_idx` (the exact median run); for even lengths they are the two
/// central runs whose field-wise average equals the exact median while preserving phase additivity.
pub fn median_pair_indices(values: &[f64]) -> (usize, usize) {
    assert!(!values.is_empty(), "median requires at least one sample");
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
    let n = order.len();
    (order[(n - 1) / 2], order[n / 2])
}

/// Exact sample median of a non-empty slice of finite `f64` values.
pub fn median_f64(values: &[f64]) -> f64 {
    let (lo, hi) = median_pair_indices(values);
    0.5 * (values[lo] + values[hi])
}

/// Derive a companion CSV path from a summary CSV path (e.g. `foo.csv` + `"runs"` -> `foo_runs.csv`).
pub fn sibling_csv_path(summary_csv: &str, suffix: &str) -> String {
    if let Some(stem) = summary_csv.strip_suffix(".csv") {
        format!("{stem}_{suffix}.csv")
    } else {
        format!("{summary_csv}_{suffix}.csv")
    }
}

#[cfg(test)]
mod tests {
    use binius_field::Field as BiniusField;

    use super::*;

    #[test]
    fn poly128_matches_flock_f128_bit_for_bit() {
        let mut rng = StdRng::seed_from_u64(0x1234_5678_9ABC_DEF0);
        for _ in 0..1024 {
            let a = Poly128::from_repr(rng.random::<u128>());
            let b = Poly128::from_repr(rng.random::<u128>());
            let fa = poly128_to_f128(a);
            let fb = poly128_to_f128(b);
            assert_eq!(poly128_to_f128(a + b), fa + fb);
            assert_eq!(poly128_to_f128(a * b), fa * fb);
            assert_eq!(f128_to_poly128(fa * fb), a * b);
        }
    }

    #[test]
    fn poly128_matches_binius64_ghash128b_bit_for_bit() {
        assert_eq!(poly128_to_ghash(Poly128::ZERO), Ghash128b::ZERO);
        assert_eq!(poly128_to_ghash(Poly128::ONE), Ghash128b::ONE);
        assert_eq!(ghash_to_poly128(Ghash128b::ONE), Poly128::ONE);

        let mut rng = StdRng::seed_from_u64(0xCAFE_BABE_1280);
        for _ in 0..1024 {
            let a = Poly128::from_repr(rng.random::<u128>());
            let b = Poly128::from_repr(rng.random::<u128>());
            let ga = poly128_to_ghash(a);
            let gb = poly128_to_ghash(b);
            assert_eq!(ghash_to_poly128(ga), a);
            assert_eq!(ghash_to_poly128(gb), b);
            assert_eq!(poly128_to_ghash(a + b), ga + gb);
            assert_eq!(poly128_to_ghash(a * b), ga * gb);
            assert_eq!(ghash_to_poly128(ga * gb), a * b);
        }
    }

    #[test]
    fn median_and_sibling_csv_helpers_work() {
        assert_eq!(median_pair_indices(&[7.0]), (0, 0));
        assert_eq!(median_f64(&[7.0]), 7.0);
        assert_eq!(median_pair_indices(&[30.0, 10.0, 12.0]), (2, 2));
        assert_eq!(median_f64(&[30.0, 10.0, 12.0]), 12.0);
        assert_eq!(median_pair_indices(&[40.0, 10.0, 14.0, 12.0]), (3, 2));
        assert_eq!(median_f64(&[40.0, 10.0, 14.0, 12.0]), 13.0);
        assert_eq!(
            sibling_csv_path("out/pcs_scale.csv", "runs"),
            "out/pcs_scale_runs.csv"
        );
        assert_eq!(
            sibling_csv_path("out/pcs_scale", "runs"),
            "out/pcs_scale_runs.csv"
        );
    }
}
