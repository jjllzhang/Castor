//! Unified Flock Boolean-R1CS PIOP (`SHA-256` and `BLAKE3` compression functions) + standalone
//! Ring-Switching + pluggable dense `GF(2^128)` multilinear PCS backends benchmark, compared
//! against single-threaded scalar software `Native` hashing.
//!
//! Spawns isolated `--worker` subprocesses per `(workload, kappa, scheme, threads)` point so Linux
//! `wait4` reports exact Peak RSS (`ru_maxrss`) and catches `N/A` / `OOM` cleanly.

use std::collections::BTreeMap;

use castor_bench::{
    common::{
        HashChoice, ScheduleArg, init_rayon_threads, median_f64, median_pair_indices,
        parse_usize_list, pin_current_thread_to_first_cpu, self_peak_rss_mib, sibling_csv_path,
        spawn_self_worker, stabilize_current_cpu_clock, stabilize_rayon_pool_clocks,
    },
    flock_snark::{
        FlockHashCircuit, HashBatchInputs, HashWorkload, measure_native_1t_samples,
        prove_flock_snark, verify_flock_snark,
    },
    pcs::{PcsBackendConfig, PcsScheme, build_pcs},
};
use clap::Parser;
use serde::{Deserialize, Serialize};

#[derive(Parser, Debug)]
#[command(
    name = "bench_flock_snark",
    about = "Flock SHA-256 / BLAKE3 SNARK benchmark across binary-field PCS backends"
)]
struct Args {
    /// Comma-separated hash workloads (sha256,blake3).
    #[arg(long, default_value = "sha256,blake3")]
    workloads: String,

    /// Comma-separated log2(K_batch) exponents (default: 10,12,14,16,18).
    #[arg(long, default_value = "10,12,14,16,18")]
    kappas: String,

    /// Representative batch exponent for Markdown summary (K_* = 2^kstar, default 18).
    #[arg(long, default_value_t = 18)]
    kstar: usize,

    /// Comma-separated PCS schemes or 'all'.
    #[arg(long, default_value = "all")]
    schemes: String,

    /// Unified 256-bit hash primitive for commitments & Fiat-Shamir (blake3 or sha256).
    #[arg(long, value_enum, default_value_t = HashChoice::Blake3)]
    hash: HashChoice,

    /// Castor inner rate-reduction schedule preset.
    #[arg(long, value_enum, default_value_t = ScheduleArg::Balanced)]
    schedule: ScheduleArg,

    /// Target pure-RBR security parameter (0-bit PoW).
    #[arg(long, default_value_t = 100)]
    security_bits: usize,

    /// Castor log2(rows) (`h = 2^r`, default 5 => h=32).
    #[arg(long, default_value_t = 5)]
    castor_log_rows: usize,

    /// Multi-threaded prover thread count (1T is always measured alongside mt-threads).
    #[arg(long, default_value_t = 32)]
    mt_threads: usize,

    /// Warmup iterations before timing.
    #[arg(long, default_value_t = 1)]
    warmup: usize,

    /// Timed iterations (median run reported as representative value; every run written to *_runs.csv).
    #[arg(long, default_value_t = 3)]
    iters: usize,

    /// Deterministic PRNG seed.
    #[arg(long, default_value_t = 20261119)]
    seed: u64,

    /// Optional CSV output file path.
    #[arg(long)]
    csv_out: Option<String>,

    // Internal worker flags
    #[arg(long, hide = true)]
    worker: bool,

    #[arg(long, hide = true)]
    worker_native: bool,

    #[arg(long, hide = true)]
    worker_workload: Option<HashWorkload>,

    #[arg(long, hide = true)]
    worker_kappa: Option<usize>,

    #[arg(long, hide = true)]
    worker_scheme: Option<PcsScheme>,

    #[arg(long, hide = true)]
    worker_threads: Option<usize>,

    #[arg(long, hide = true)]
    worker_verify: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct NativeWorkerResult {
    workload: String,
    kappa: usize,
    native_1t_ms: f64,
    native_1t_mops: f64,
    runs_ms: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SnarkIterSample {
    iter: usize,
    witgen_ms: f64,
    pcs_commit_ms: f64,
    zerocheck_ms: f64,
    lincheck_ms: f64,
    ring_switch_ms: f64,
    pcs_eval_ms: f64,
    total_prove_ms: f64,
    dense_pcs_share_pct: f64,
    verify_zc_ms: f64,
    verify_lc_ms: f64,
    verify_rs_ms: f64,
    verify_pcs_ms: f64,
    total_verify_ms: f64,
    pcs_pi_bytes: usize,
    total_bytes: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SnarkWorkerResult {
    workload: String,
    kappa: usize,
    log_n0: usize,
    scheme: String,
    display_name: String,
    hash: String,
    threads: usize,
    status: String, // "OK" | "N/A" | "OOM" | "ERR"
    status_note: String,
    witgen_ms: f64,
    pcs_commit_ms: f64,
    zerocheck_ms: f64,
    lincheck_ms: f64,
    ring_switch_ms: f64,
    pcs_eval_ms: f64,
    total_prove_ms: f64,
    dense_pcs_share_pct: f64,
    verify_zc_ms: f64,
    verify_lc_ms: f64,
    verify_rs_ms: f64,
    verify_pcs_ms: f64,
    total_verify_ms: f64,
    cm_bytes: usize,
    piop_bytes: usize,
    ring_switch_bytes: usize,
    pcs_pi_bytes: usize,
    total_bytes: usize,
    peak_rss_mib: f64,
    runs: Vec<SnarkIterSample>,
}

#[derive(Debug, Clone)]
struct CombinedRow {
    workload: HashWorkload,
    kappa: usize,
    log_n0: usize,
    scheme: PcsScheme,
    native_1t_ms: f64,
    t1: SnarkWorkerResult,
    mt: SnarkWorkerResult,
}

fn parse_workloads(s: &str) -> Vec<HashWorkload> {
    s.split(',')
        .filter(|x| !x.trim().is_empty())
        .map(|x| match x.trim().to_ascii_lowercase().as_str() {
            "sha256" | "sha-256" => HashWorkload::Sha256,
            "blake3" => HashWorkload::Blake3,
            other => panic!("unknown workload '{other}'"),
        })
        .collect()
}

fn run_native_worker(args: &Args) {
    let workload = args.worker_workload.expect("--worker-workload required");
    let kappa = args.worker_kappa.expect("--worker-kappa required");
    init_rayon_threads(1);

    let inputs = HashBatchInputs::generate(workload, kappa, args.seed);
    let runs_ms = measure_native_1t_samples(&inputs, args.warmup.max(1), args.iters.max(5));
    let ms = median_f64(&runs_ms);
    let k_batch = (1usize << kappa) as f64;
    let mops = k_batch / (ms * 1e3); // compressions / (ms * 1e-3 s) / 1e6 = k_batch / (ms * 1e3)
    let out = NativeWorkerResult {
        workload: workload.as_str().to_string(),
        kappa,
        native_1t_ms: ms,
        native_1t_mops: mops,
        runs_ms,
    };
    println!("{}", serde_json::to_string(&out).unwrap());
}

fn run_snark_worker(args: &Args) {
    let workload = args.worker_workload.expect("--worker-workload required");
    let kappa = args.worker_kappa.expect("--worker-kappa required");
    let scheme = args.worker_scheme.expect("--worker-scheme required");
    let threads = args.worker_threads.expect("--worker-threads required");
    init_rayon_threads(threads);

    let log_n0 = workload.packed_log_n0(kappa);
    let cfg = PcsBackendConfig {
        hash: args.hash,
        schedule: args.schedule.into(),
        target_security_bits: args.security_bits,
        castor_log_rows: args.castor_log_rows,
        seed: args.seed,
    };

    let pcs = match build_pcs(scheme, log_n0, cfg) {
        Ok(p) => p,
        Err(audit) => {
            let rec = SnarkWorkerResult {
                workload: workload.as_str().to_string(),
                kappa,
                log_n0,
                scheme: scheme.id().to_string(),
                display_name: scheme.display_name().to_string(),
                hash: args.hash.as_str().to_string(),
                threads,
                status: "N/A".to_string(),
                status_note: audit.na_reason.unwrap_or_default(),
                witgen_ms: 0.0,
                pcs_commit_ms: 0.0,
                zerocheck_ms: 0.0,
                lincheck_ms: 0.0,
                ring_switch_ms: 0.0,
                pcs_eval_ms: 0.0,
                total_prove_ms: 0.0,
                dense_pcs_share_pct: 0.0,
                verify_zc_ms: 0.0,
                verify_lc_ms: 0.0,
                verify_rs_ms: 0.0,
                verify_pcs_ms: 0.0,
                total_verify_ms: 0.0,
                cm_bytes: 0,
                piop_bytes: 0,
                ring_switch_bytes: 0,
                pcs_pi_bytes: 0,
                total_bytes: 0,
                peak_rss_mib: self_peak_rss_mib(),
                runs: Vec::new(),
            };
            println!("{}", serde_json::to_string(&rec).unwrap());
            return;
        }
    };

    let circuit = FlockHashCircuit::setup(workload, kappa);
    let inputs = HashBatchInputs::generate(workload, kappa, args.seed);
    // Avoid creating a separate sleeping 1-thread verify pool when the worker itself runs with 1T;
    // waking an idle pool thread under `schedutil` can land on a low-frequency core and cause 2x
    // verify jitter.
    let verify_pool = if args.worker_verify && threads > 1 {
        Some(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .stack_size(16 << 20)
                .start_handler(|_| pin_current_thread_to_first_cpu())
                .build()
                .expect("1T verify pool"),
        )
    } else {
        None
    };

    let run_verify = |proof: &_| {
        if let Some(pool) = &verify_pool {
            pool.install(|| {
                stabilize_current_cpu_clock(100);
                verify_flock_snark(&circuit, pcs.as_ref(), proof, args.hash).expect("verify")
            })
        } else {
            stabilize_current_cpu_clock(25);
            verify_flock_snark(&circuit, pcs.as_ref(), proof, args.hash).expect("verify")
        }
    };

    // Warmup
    if args.warmup > 0 {
        stabilize_rayon_pool_clocks(35);
    }
    for _ in 0..args.warmup {
        let (proof, _) =
            prove_flock_snark(&circuit, &inputs, pcs.as_ref(), args.hash).expect("warmup prove");
        if args.worker_verify {
            let _ = run_verify(&proof);
        }
    }

    let mut cm_bytes = 0usize;
    let mut piop_bytes = 0usize;
    let mut ring_switch_bytes = 0usize;
    let mut runs: Vec<SnarkIterSample> = Vec::with_capacity(args.iters.max(1));

    for iter_idx in 0..args.iters.max(1) {
        let (proof, t) =
            prove_flock_snark(&circuit, &inputs, pcs.as_ref(), args.hash).expect("prove");

        cm_bytes = proof.cm_bytes();
        piop_bytes = proof.piop_bytes();
        ring_switch_bytes = proof.ring_switch_bytes();

        let (vzc, vlc, vrs, vpcs, vtot) = if args.worker_verify {
            run_verify(&proof)
        } else {
            (0.0, 0.0, 0.0, 0.0, 0.0)
        };

        runs.push(SnarkIterSample {
            iter: iter_idx,
            witgen_ms: t.witgen_ms,
            pcs_commit_ms: t.pcs_commit_ms,
            zerocheck_ms: t.zerocheck_ms,
            lincheck_ms: t.lincheck_ms,
            ring_switch_ms: t.ring_switch_ms,
            pcs_eval_ms: t.pcs_eval_ms,
            total_prove_ms: t.total_prove_ms,
            dense_pcs_share_pct: t.dense_pcs_share_pct,
            verify_zc_ms: vzc,
            verify_lc_ms: vlc,
            verify_rs_ms: vrs,
            verify_pcs_ms: vpcs,
            total_verify_ms: vtot,
            pcs_pi_bytes: proof.pcs_pi_bytes(),
            total_bytes: proof.total_bytes(),
        });
    }

    let prove_totals: Vec<f64> = runs.iter().map(|s| s.total_prove_ms).collect();
    let (p_lo, p_hi) = median_pair_indices(&prove_totals);
    let witgen_ms = 0.5 * (runs[p_lo].witgen_ms + runs[p_hi].witgen_ms);
    let pcs_commit_ms = 0.5 * (runs[p_lo].pcs_commit_ms + runs[p_hi].pcs_commit_ms);
    let zerocheck_ms = 0.5 * (runs[p_lo].zerocheck_ms + runs[p_hi].zerocheck_ms);
    let lincheck_ms = 0.5 * (runs[p_lo].lincheck_ms + runs[p_hi].lincheck_ms);
    let ring_switch_ms = 0.5 * (runs[p_lo].ring_switch_ms + runs[p_hi].ring_switch_ms);
    let pcs_eval_ms = 0.5 * (runs[p_lo].pcs_eval_ms + runs[p_hi].pcs_eval_ms);
    let total_prove_ms = 0.5 * (runs[p_lo].total_prove_ms + runs[p_hi].total_prove_ms);
    let dense_pcs_share_pct = 100.0 * (pcs_commit_ms + pcs_eval_ms) / total_prove_ms;
    let pcs_pi_bytes = runs[p_lo].pcs_pi_bytes;
    let total_bytes = runs[p_lo].total_bytes;

    let (verify_zc_ms, verify_lc_ms, verify_rs_ms, verify_pcs_ms, total_verify_ms) =
        if args.worker_verify {
            let verify_totals: Vec<f64> = runs.iter().map(|s| s.total_verify_ms).collect();
            let (v_lo, v_hi) = median_pair_indices(&verify_totals);
            (
                0.5 * (runs[v_lo].verify_zc_ms + runs[v_hi].verify_zc_ms),
                0.5 * (runs[v_lo].verify_lc_ms + runs[v_hi].verify_lc_ms),
                0.5 * (runs[v_lo].verify_rs_ms + runs[v_hi].verify_rs_ms),
                0.5 * (runs[v_lo].verify_pcs_ms + runs[v_hi].verify_pcs_ms),
                0.5 * (runs[v_lo].total_verify_ms + runs[v_hi].total_verify_ms),
            )
        } else {
            (0.0, 0.0, 0.0, 0.0, 0.0)
        };

    let rec = SnarkWorkerResult {
        workload: workload.as_str().to_string(),
        kappa,
        log_n0,
        scheme: scheme.id().to_string(),
        display_name: scheme.display_name().to_string(),
        hash: args.hash.as_str().to_string(),
        threads,
        status: "OK".to_string(),
        status_note: String::new(),
        witgen_ms,
        pcs_commit_ms,
        zerocheck_ms,
        lincheck_ms,
        ring_switch_ms,
        pcs_eval_ms,
        total_prove_ms,
        dense_pcs_share_pct,
        verify_zc_ms,
        verify_lc_ms,
        verify_rs_ms,
        verify_pcs_ms,
        total_verify_ms,
        cm_bytes,
        piop_bytes,
        ring_switch_bytes,
        pcs_pi_bytes,
        total_bytes,
        peak_rss_mib: self_peak_rss_mib(),
        runs,
    };
    println!("{}", serde_json::to_string(&rec).unwrap());
}

fn spawn_snark_worker(
    args: &Args,
    workload: HashWorkload,
    kappa: usize,
    scheme: PcsScheme,
    threads: usize,
    do_verify: bool,
) -> SnarkWorkerResult {
    let mut wargs = vec![
        "--worker".to_string(),
        "--worker-workload".to_string(),
        workload.as_str().to_string(),
        "--worker-kappa".to_string(),
        kappa.to_string(),
        "--worker-scheme".to_string(),
        scheme.id().to_string(),
        "--worker-threads".to_string(),
        threads.to_string(),
        "--hash".to_string(),
        args.hash.as_str().to_string(),
        "--schedule".to_string(),
        args.schedule.as_str().to_string(),
        "--security-bits".to_string(),
        args.security_bits.to_string(),
        "--castor-log-rows".to_string(),
        args.castor_log_rows.to_string(),
        "--warmup".to_string(),
        args.warmup.to_string(),
        "--iters".to_string(),
        args.iters.to_string(),
        "--seed".to_string(),
        args.seed.to_string(),
    ];
    if do_verify {
        wargs.push("--worker-verify".to_string());
    }
    let out = spawn_self_worker(&wargs, threads).expect("spawn snark worker");
    if out.exit_code == Some(0) {
        let mut r: SnarkWorkerResult =
            serde_json::from_str(out.stdout.trim()).expect("invalid snark worker JSON");
        r.peak_rss_mib = out.peak_rss_mib.max(r.peak_rss_mib);
        r
    } else {
        let status = if out.signal == Some(9) || out.stderr.contains("memory allocation") {
            "OOM"
        } else {
            "ERR"
        };
        SnarkWorkerResult {
            workload: workload.as_str().to_string(),
            kappa,
            log_n0: workload.packed_log_n0(kappa),
            scheme: scheme.id().to_string(),
            display_name: scheme.display_name().to_string(),
            hash: args.hash.as_str().to_string(),
            threads,
            status: status.to_string(),
            status_note: format!(
                "exit={:?} sig={:?} {}",
                out.exit_code,
                out.signal,
                out.stderr.lines().last().unwrap_or("")
            ),
            witgen_ms: 0.0,
            pcs_commit_ms: 0.0,
            zerocheck_ms: 0.0,
            lincheck_ms: 0.0,
            ring_switch_ms: 0.0,
            pcs_eval_ms: 0.0,
            total_prove_ms: 0.0,
            dense_pcs_share_pct: 0.0,
            verify_zc_ms: 0.0,
            verify_lc_ms: 0.0,
            verify_rs_ms: 0.0,
            verify_pcs_ms: 0.0,
            total_verify_ms: 0.0,
            cm_bytes: 0,
            piop_bytes: 0,
            ring_switch_bytes: 0,
            pcs_pi_bytes: 0,
            total_bytes: 0,
            peak_rss_mib: out.peak_rss_mib,
            runs: Vec::new(),
        }
    }
}

fn main() {
    let args = Args::parse();
    if args.worker_native {
        run_native_worker(&args);
        return;
    }
    if args.worker {
        run_snark_worker(&args);
        return;
    }

    let workloads = parse_workloads(&args.workloads);
    let kappas = parse_usize_list(&args.kappas);
    let schemes = PcsScheme::parse_list(&args.schemes);

    let mut native_map: BTreeMap<(String, usize), NativeWorkerResult> = BTreeMap::new();
    let mut rows: Vec<CombinedRow> = Vec::new();

    for &workload in &workloads {
        for &kappa in &kappas {
            let nat_args = vec![
                "--worker-native".to_string(),
                "--worker-workload".to_string(),
                workload.as_str().to_string(),
                "--worker-kappa".to_string(),
                kappa.to_string(),
                "--warmup".to_string(),
                args.warmup.to_string(),
                "--iters".to_string(),
                args.iters.to_string(),
                "--seed".to_string(),
                args.seed.to_string(),
            ];
            let nat_out = spawn_self_worker(&nat_args, 1).expect("spawn native worker");
            assert_eq!(
                nat_out.exit_code,
                Some(0),
                "native worker failed: {}",
                nat_out.stderr
            );
            let nat: NativeWorkerResult =
                serde_json::from_str(nat_out.stdout.trim()).expect("invalid native JSON");
            eprintln!(
                "=== {} K=2^{} (N0=2^{}) | Native 1T = {:.3} ms ({:.2} M/s) ===",
                workload.display_name(),
                kappa,
                workload.packed_log_n0(kappa),
                nat.native_1t_ms,
                nat.native_1t_mops
            );
            native_map.insert((workload.as_str().to_string(), kappa), nat.clone());

            for &scheme in &schemes {
                let t1 = spawn_snark_worker(&args, workload, kappa, scheme, 1, true);
                let mt = if args.mt_threads > 1 {
                    spawn_snark_worker(&args, workload, kappa, scheme, args.mt_threads, false)
                } else {
                    t1.clone()
                };

                let k_batch = (1usize << kappa) as f64;
                if t1.status == "OK" {
                    let ratio = t1.total_prove_ms / nat.native_1t_ms;
                    let ks_1t = k_batch / t1.total_prove_ms; // (K / (ms/1000)) / 1000 = K / ms
                    let ks_mt = if mt.status == "OK" {
                        k_batch / mt.total_prove_ms
                    } else {
                        0.0
                    };
                    eprintln!(
                        "  {:14} | 1T/Nat={:>7.1}x | 1T={:>7.2} k/s | {}T={:>7.2} k/s | PCS(1T)={:>5.1}% | PCS({}T)={:>5.1}% | V1T={:>6.2} ms | Proof={:>7.2} KiB",
                        scheme.id(),
                        ratio,
                        ks_1t,
                        args.mt_threads,
                        ks_mt,
                        t1.dense_pcs_share_pct,
                        args.mt_threads,
                        mt.dense_pcs_share_pct,
                        t1.total_verify_ms,
                        t1.total_bytes as f64 / 1024.0
                    );
                } else {
                    eprintln!("  {:14} | {} ({})", scheme.id(), t1.status, t1.status_note);
                }

                rows.push(CombinedRow {
                    workload,
                    kappa,
                    log_n0: workload.packed_log_n0(kappa),
                    scheme,
                    native_1t_ms: nat.native_1t_ms,
                    t1,
                    mt,
                });
            }
        }
    }

    // Print Markdown summary for kstar (if present; otherwise largest kappa).
    let summary_kappa = if kappas.contains(&args.kstar) {
        args.kstar
    } else {
        *kappas.last().unwrap()
    };

    println!(
        "\n### Flock Hash Compression SNARK Summary (median over iters={}, K_* = 2^{}, hash={}, {}T, lambda={}b pure RBR, 0-bit PoW)\n",
        args.iters,
        summary_kappa,
        args.hash.as_str(),
        args.mt_threads,
        args.security_bits
    );
    for &workload in &workloads {
        if let Some(nat) = native_map.get(&(workload.as_str().to_string(), summary_kappa)) {
            println!(
                "- Native 1T scalar software `{}` (K=2^{}): **{:.2} M/s** (`T_native,1T = {:.3} ms`)",
                workload.display_name(),
                summary_kappa,
                nat.native_1t_mops,
                nat.native_1t_ms
            );
        }
    }
    println!();
    println!(
        "| Hash | Dense PCS Backend | 1T Prove/Native | 1T Throughput (k/s) | {}T Throughput (k/s) | 1T Dense PCS Share (%) | 1T Verify (ms) | Total Proof (KiB) |",
        args.mt_threads
    );
    println!("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |");
    for r in rows.iter().filter(|r| r.kappa == summary_kappa) {
        let k_batch = (1usize << r.kappa) as f64;
        if r.t1.status == "OK" {
            let ratio = r.t1.total_prove_ms / r.native_1t_ms;
            let ks_1t = k_batch / r.t1.total_prove_ms;
            let ks_mt_str = if r.mt.status == "OK" {
                format!("{:.2}", k_batch / r.mt.total_prove_ms)
            } else {
                r.mt.status.clone()
            };
            println!(
                "| `{}` | {} | {:.1}x | {:.2} | {} | {:.1}% | {:.2} | {:.2} |",
                r.workload.display_name(),
                r.scheme.display_name(),
                ratio,
                ks_1t,
                ks_mt_str,
                r.t1.dense_pcs_share_pct,
                r.t1.total_verify_ms,
                r.t1.total_bytes as f64 / 1024.0
            );
        } else {
            println!(
                "| `{}` | {} | {} | — | — | — | — | — |",
                r.workload.display_name(),
                r.scheme.display_name(),
                r.t1.status
            );
        }
    }

    if let Some(csv_path) = &args.csv_out {
        let mut csv = String::from(
            "workload,kappa,k_batch,log_n0,scheme,display_name,hash,mt_threads,iters,status_1t,status_mt,native_1t_ms,ratio_1t_native,throughput_1t_ks,throughput_mt_ks,prove_1t_ms,prove_mt_ms,dense_pcs_share_1t_pct,dense_pcs_share_mt_pct,verify_1t_ms,verify_zc_ms,verify_lc_ms,verify_rs_ms,verify_pcs_ms,cm_bytes,piop_bytes,ring_switch_bytes,pcs_pi_bytes,total_bytes,witgen_1t_ms,pcs_commit_1t_ms,zerocheck_1t_ms,lincheck_1t_ms,ring_switch_1t_ms,pcs_eval_1t_ms,witgen_mt_ms,pcs_commit_mt_ms,zerocheck_mt_ms,lincheck_mt_ms,ring_switch_mt_ms,pcs_eval_mt_ms,peak_rss_1t_mib,peak_rss_mt_mib\n",
        );
        for r in &rows {
            let k_batch = 1usize << r.kappa;
            let ratio = if r.t1.status == "OK" {
                r.t1.total_prove_ms / r.native_1t_ms
            } else {
                0.0
            };
            let ks_1t = if r.t1.status == "OK" {
                k_batch as f64 / r.t1.total_prove_ms
            } else {
                0.0
            };
            let ks_mt = if r.mt.status == "OK" {
                k_batch as f64 / r.mt.total_prove_ms
            } else {
                0.0
            };
            csv.push_str(&format!(
                "{},{},{},{},{},\"{}\",{},{},{},{},{},{:.4},{:.3},{:.3},{:.3},{:.3},{:.3},{:.2},{:.2},{:.4},{:.4},{:.4},{:.4},{:.4},{},{},{},{},{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.2},{:.2}\n",
                r.workload.as_str(),
                r.kappa,
                k_batch,
                r.log_n0,
                r.scheme.id(),
                r.scheme.display_name(),
                args.hash.as_str(),
                args.mt_threads,
                r.t1.runs.len(),
                r.t1.status,
                r.mt.status,
                r.native_1t_ms,
                ratio,
                ks_1t,
                ks_mt,
                r.t1.total_prove_ms,
                r.mt.total_prove_ms,
                r.t1.dense_pcs_share_pct,
                r.mt.dense_pcs_share_pct,
                r.t1.total_verify_ms,
                r.t1.verify_zc_ms,
                r.t1.verify_lc_ms,
                r.t1.verify_rs_ms,
                r.t1.verify_pcs_ms,
                r.t1.cm_bytes,
                r.t1.piop_bytes,
                r.t1.ring_switch_bytes,
                r.t1.pcs_pi_bytes,
                r.t1.total_bytes,
                r.t1.witgen_ms,
                r.t1.pcs_commit_ms,
                r.t1.zerocheck_ms,
                r.t1.lincheck_ms,
                r.t1.ring_switch_ms,
                r.t1.pcs_eval_ms,
                r.mt.witgen_ms,
                r.mt.pcs_commit_ms,
                r.mt.zerocheck_ms,
                r.mt.lincheck_ms,
                r.mt.ring_switch_ms,
                r.mt.pcs_eval_ms,
                r.t1.peak_rss_mib,
                r.mt.peak_rss_mib,
            ));
        }
        std::fs::write(csv_path, csv).expect("failed to write CSV");
        eprintln!("Wrote median summary CSV to {csv_path}");

        let runs_path = sibling_csv_path(csv_path, "runs");
        let mut runs_csv = String::from(
            "workload,kappa,k_batch,log_n0,scheme,display_name,hash,threads,iter,witgen_ms,pcs_commit_ms,zerocheck_ms,lincheck_ms,ring_switch_ms,pcs_eval_ms,total_prove_ms,dense_pcs_share_pct,verify_zc_ms,verify_lc_ms,verify_rs_ms,verify_pcs_ms,total_verify_ms,pcs_pi_bytes,total_bytes\n",
        );
        for r in &rows {
            let k_batch = 1usize << r.kappa;
            let emit_worker = |out: &mut String, w: &SnarkWorkerResult| {
                for s in &w.runs {
                    out.push_str(&format!(
                        "{},{},{},{},{},\"{}\",{},{},{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.2},{:.4},{:.4},{:.4},{:.4},{:.4},{},{}\n",
                        r.workload.as_str(),
                        r.kappa,
                        k_batch,
                        r.log_n0,
                        r.scheme.id(),
                        r.scheme.display_name(),
                        args.hash.as_str(),
                        w.threads,
                        s.iter,
                        s.witgen_ms,
                        s.pcs_commit_ms,
                        s.zerocheck_ms,
                        s.lincheck_ms,
                        s.ring_switch_ms,
                        s.pcs_eval_ms,
                        s.total_prove_ms,
                        s.dense_pcs_share_pct,
                        s.verify_zc_ms,
                        s.verify_lc_ms,
                        s.verify_rs_ms,
                        s.verify_pcs_ms,
                        s.total_verify_ms,
                        s.pcs_pi_bytes,
                        s.total_bytes
                    ));
                }
            };
            emit_worker(&mut runs_csv, &r.t1);
            if args.mt_threads > 1 {
                emit_worker(&mut runs_csv, &r.mt);
            }
        }
        std::fs::write(&runs_path, runs_csv).expect("failed to write runs CSV");
        eprintln!("Wrote per-iteration SNARK runs CSV to {runs_path}");

        let native_runs_path = sibling_csv_path(csv_path, "native_runs");
        let mut nat_csv = String::from("workload,kappa,k_batch,iter,native_1t_ms,native_1t_mops\n");
        for ((wl, kappa), nat) in &native_map {
            let k_batch = 1usize << *kappa;
            for (iter_idx, &ms) in nat.runs_ms.iter().enumerate() {
                let mops = k_batch as f64 / (ms * 1e3);
                nat_csv.push_str(&format!(
                    "{},{},{},{},{:.4},{:.3}\n",
                    wl, kappa, k_batch, iter_idx, ms, mops
                ));
            }
        }
        std::fs::write(&native_runs_path, nat_csv).expect("failed to write native runs CSV");
        eprintln!("Wrote per-iteration native runs CSV to {native_runs_path}");
    }
}
