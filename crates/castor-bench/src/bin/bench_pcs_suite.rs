//! Dense `GF(2^128)` multilinear PCS scale-up (`N = 2^20..2^30`), Castor internal breakdown,
//! and `1..32` thread parallel scaling benchmark.
//!
//! Spawns isolated `--worker` subprocesses so Linux `wait4` reports exact Peak RSS (`ru_maxrss`)
//! per `(scheme, log_n, threads)` point and captures OOM / `N/A` boundaries cleanly.

use std::time::Instant;

use castor_bench::{
    common::{
        HashChoice, ScheduleArg, init_rayon_threads, median_f64, median_pair_indices,
        parse_usize_list, pin_current_thread_to_first_cpu, random_point, random_poly128_vec,
        self_peak_rss_mib, sibling_csv_path, spawn_self_worker, stabilize_current_cpu_clock,
        stabilize_rayon_pool_clocks,
    },
    pcs::{CastorInternalBreakdown, PcsBackendConfig, PcsScheme, build_pcs},
};
use clap::Parser;
use serde::{Deserialize, Serialize};

#[derive(Parser, Debug)]
#[command(
    name = "bench_pcs_suite",
    about = "Binary-field dense multilinear PCS benchmark suite"
)]
struct Args {
    /// Comma-separated log2(N) polynomial sizes (default: 20,22,24,26,28,30).
    #[arg(long, default_value = "20,22,24,26,28,30")]
    n_logs: String,

    /// Comma-separated PCS schemes or 'all' (binius,blaze,ligerito,fri-binius,castor-half,castor-quarter).
    #[arg(long, default_value = "all")]
    schemes: String,

    /// Comma-separated thread counts (e.g. '32' for scale-up, or '1,2,4,8,16,32' for thread scaling).
    #[arg(long, default_value = "32")]
    threads: String,

    /// Unified 256-bit hash primitive (blake3 or sha256).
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

    /// Internal isolated worker mode.
    #[arg(long, hide = true)]
    worker: bool,

    #[arg(long, hide = true)]
    worker_scheme: Option<PcsScheme>,

    #[arg(long, hide = true)]
    worker_log_n: Option<usize>,

    #[arg(long, hide = true)]
    worker_threads: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PcsIterSample {
    iter: usize,
    commit_ms: f64,
    eval_ms: f64,
    verify_ms: f64,
    pi_bytes: usize,
    breakdown: Option<CastorInternalBreakdown>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PcsBenchRecord {
    scheme: String,
    display_name: String,
    hash: String,
    log_n: usize,
    threads: usize,
    status: String, // "OK" | "N/A" | "OOM" | "ERR"
    status_note: String,
    setup_ms: f64,
    commit_ms: f64,
    eval_ms: f64,
    verify_ms: f64,
    cm_bytes: usize,
    pi_bytes: usize,
    peak_rss_mib: f64,
    breakdown: Option<CastorInternalBreakdown>,
    runs: Vec<PcsIterSample>,
}

fn run_worker(args: &Args) {
    let scheme = args.worker_scheme.expect("--worker-scheme required");
    let log_n = args.worker_log_n.expect("--worker-log-n required");
    let threads = args.worker_threads.expect("--worker-threads required");
    init_rayon_threads(threads);

    let cfg = PcsBackendConfig {
        hash: args.hash,
        schedule: args.schedule.into(),
        target_security_bits: args.security_bits,
        castor_log_rows: args.castor_log_rows,
        seed: args.seed,
    };

    let t_setup = Instant::now();
    let pcs = match build_pcs(scheme, log_n, cfg) {
        Ok(p) => p,
        Err(audit) => {
            let rec = PcsBenchRecord {
                scheme: scheme.id().to_string(),
                display_name: scheme.display_name().to_string(),
                hash: args.hash.as_str().to_string(),
                log_n,
                threads,
                status: "N/A".to_string(),
                status_note: audit.na_reason.unwrap_or_default(),
                setup_ms: 0.0,
                commit_ms: 0.0,
                eval_ms: 0.0,
                verify_ms: 0.0,
                cm_bytes: 0,
                pi_bytes: 0,
                peak_rss_mib: self_peak_rss_mib(),
                breakdown: None,
                runs: Vec::new(),
            };
            println!("{}", serde_json::to_string(&rec).unwrap());
            return;
        }
    };
    let setup_ms = t_setup.elapsed().as_secs_f64() * 1e3;

    let n = 1usize << log_n;
    let mut evals = random_poly128_vec(n, args.seed ^ (log_n as u64));
    let prep = pcs.prepare_witness(&evals);
    if pcs.uses_prepared_witness_only() {
        // Release raw `Poly128` witness buffer once the backend owns its prepared layout
        // (avoids double-counting witness RSS for backends like FRI-Binius).
        evals = Vec::new();
    }
    let point = random_point(log_n, args.seed ^ 0x9999 ^ (log_n as u64));

    // Only construct an isolated 1-thread verify pool when the prover pool uses multiple threads;
    // when `threads == 1`, verifying directly on the active main thread avoids waking an idle
    // thread onto a cold low-frequency core under dynamic frequency scaling (`schedutil`).
    let verify_pool = if threads > 1 {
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

    let run_verify = |cm: &_, pt: &[castor::algebra::fields::Poly128], val, proof: &_| -> f64 {
        if let Some(pool) = &verify_pool {
            pool.install(|| {
                stabilize_current_cpu_clock(100);
                pcs.verify(cm, pt, val, proof, &[]).expect("verify")
            })
        } else {
            stabilize_current_cpu_clock(25);
            pcs.verify(cm, pt, val, proof, &[]).expect("verify")
        }
    };

    // Warmup
    if args.warmup > 0 {
        stabilize_rayon_pool_clocks(35);
    }
    for _ in 0..args.warmup {
        let (cm, _, _) = pcs.commit(&evals, &prep).expect("warmup commit");
        let (val, proof, _, _) = pcs
            .eval(&cm, &evals, &prep, &point, &[])
            .expect("warmup eval");
        let _ = run_verify(&cm, &point, val, &proof);
    }

    let mut cm_bytes = 0usize;
    let mut runs: Vec<PcsIterSample> = Vec::with_capacity(args.iters.max(1));

    for iter_idx in 0..args.iters.max(1) {
        let pt = random_point(
            log_n,
            args.seed ^ 0xABCD ^ ((iter_idx as u64) << 8) ^ (log_n as u64),
        );
        let (cm, c_ms, c_split) = pcs.commit(&evals, &prep).expect("commit");
        let (val, proof, e_ms, mut bd) = pcs.eval(&cm, &evals, &prep, &pt, &[]).expect("eval");
        let v_ms = run_verify(&cm, &pt, val, &proof);

        if let (Some(b), Some((enc_mk, tags))) = (bd.as_mut(), c_split) {
            b.commit_encode_merkle_ms = enc_mk;
            b.commit_outer_tags_ms = tags;
        }
        cm_bytes = cm.cm_bytes;
        runs.push(PcsIterSample {
            iter: iter_idx,
            commit_ms: c_ms,
            eval_ms: e_ms,
            verify_ms: v_ms,
            pi_bytes: proof.pi_bytes,
            breakdown: bd,
        });
    }

    let c_vals: Vec<f64> = runs.iter().map(|s| s.commit_ms).collect();
    let e_vals: Vec<f64> = runs.iter().map(|s| s.eval_ms).collect();
    let v_vals: Vec<f64> = runs.iter().map(|s| s.verify_ms).collect();
    let (c_lo, c_hi) = median_pair_indices(&c_vals);
    let (e_lo, e_hi) = median_pair_indices(&e_vals);
    let commit_ms = 0.5 * (runs[c_lo].commit_ms + runs[c_hi].commit_ms);
    let eval_ms = 0.5 * (runs[e_lo].eval_ms + runs[e_hi].eval_ms);
    let verify_ms = median_f64(&v_vals);
    let pi_bytes = runs[e_lo].pi_bytes;

    let breakdown = match (
        &runs[c_lo].breakdown,
        &runs[c_hi].breakdown,
        &runs[e_lo].breakdown,
        &runs[e_hi].breakdown,
    ) {
        (Some(cb_lo), Some(cb_hi), Some(eb_lo), Some(eb_hi)) => Some(CastorInternalBreakdown {
            commit_encode_merkle_ms: 0.5
                * (cb_lo.commit_encode_merkle_ms + cb_hi.commit_encode_merkle_ms),
            commit_outer_tags_ms: 0.5 * (cb_lo.commit_outer_tags_ms + cb_hi.commit_outer_tags_ms),
            eval_row_folds_ms: 0.5 * (eb_lo.eval_row_folds_ms + eb_hi.eval_row_folds_ms),
            eval_fft_ms: 0.5 * (eb_lo.eval_fft_ms + eb_hi.eval_fft_ms),
            eval_spec_commit_ms: 0.5 * (eb_lo.eval_spec_commit_ms + eb_hi.eval_spec_commit_ms),
            eval_cubic_ms: 0.5 * (eb_lo.eval_cubic_ms + eb_hi.eval_cubic_ms),
            eval_inner_ms: 0.5 * (eb_lo.eval_inner_ms + eb_hi.eval_inner_ms),
            eval_other_ms: 0.5 * (eb_lo.eval_other_ms + eb_hi.eval_other_ms),
            pi_outer_bytes: eb_lo.pi_outer_bytes,
            pi_inner_bytes: eb_lo.pi_inner_bytes,
        }),
        _ => None,
    };

    let rec = PcsBenchRecord {
        scheme: scheme.id().to_string(),
        display_name: scheme.display_name().to_string(),
        hash: args.hash.as_str().to_string(),
        log_n,
        threads,
        status: "OK".to_string(),
        status_note: String::new(),
        setup_ms,
        commit_ms,
        eval_ms,
        verify_ms,
        cm_bytes,
        pi_bytes,
        peak_rss_mib: self_peak_rss_mib(),
        breakdown,
        runs,
    };
    println!("{}", serde_json::to_string(&rec).unwrap());
}

fn main() {
    let args = Args::parse();
    if args.worker {
        run_worker(&args);
        return;
    }

    let n_logs = parse_usize_list(&args.n_logs);
    let threads_list = parse_usize_list(&args.threads);
    let schemes = PcsScheme::parse_list(&args.schemes);

    let mut records: Vec<PcsBenchRecord> = Vec::new();
    for &log_n in &n_logs {
        for &threads in &threads_list {
            for &scheme in &schemes {
                let sched_str = args.schedule.as_str();
                let worker_args = vec![
                    "--worker".to_string(),
                    "--worker-scheme".to_string(),
                    scheme.id().to_string(),
                    "--worker-log-n".to_string(),
                    log_n.to_string(),
                    "--worker-threads".to_string(),
                    threads.to_string(),
                    "--hash".to_string(),
                    args.hash.as_str().to_string(),
                    "--schedule".to_string(),
                    sched_str.to_string(),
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
                let out = spawn_self_worker(&worker_args, threads)
                    .expect("failed to spawn bench_pcs_suite worker");
                let rec = if out.exit_code == Some(0) {
                    let mut r: PcsBenchRecord =
                        serde_json::from_str(out.stdout.trim()).expect("invalid worker JSON");
                    r.peak_rss_mib = out.peak_rss_mib.max(r.peak_rss_mib);
                    r
                } else {
                    let status =
                        if out.signal == Some(9) || out.stderr.contains("memory allocation") {
                            "OOM"
                        } else {
                            "ERR"
                        };
                    PcsBenchRecord {
                        scheme: scheme.id().to_string(),
                        display_name: scheme.display_name().to_string(),
                        hash: args.hash.as_str().to_string(),
                        log_n,
                        threads,
                        status: status.to_string(),
                        status_note: format!(
                            "exit={:?} sig={:?} {}",
                            out.exit_code,
                            out.signal,
                            out.stderr.lines().last().unwrap_or("")
                        ),
                        setup_ms: 0.0,
                        commit_ms: 0.0,
                        eval_ms: 0.0,
                        verify_ms: 0.0,
                        cm_bytes: 0,
                        pi_bytes: 0,
                        peak_rss_mib: out.peak_rss_mib,
                        breakdown: None,
                        runs: Vec::new(),
                    }
                };
                if rec.status == "OK" {
                    eprintln!(
                        "  {:14} N=2^{:<2} {:>2}T ({}) | Commit={:>9.2} ms | Eval={:>9.2} ms | Verify={:>7.3} ms | |cm|={:>5} B | |pi|={:>8.2} KiB | RSS={:>7.1} MiB",
                        rec.scheme,
                        rec.log_n,
                        rec.threads,
                        rec.hash,
                        rec.commit_ms,
                        rec.eval_ms,
                        rec.verify_ms,
                        rec.cm_bytes,
                        rec.pi_bytes as f64 / 1024.0,
                        rec.peak_rss_mib
                    );
                } else {
                    eprintln!(
                        "  {:14} N=2^{:<2} {:>2}T ({}) | {} ({})",
                        rec.scheme, rec.log_n, rec.threads, rec.hash, rec.status, rec.status_note
                    );
                }
                records.push(rec);
            }
        }
    }

    println!(
        "\n### Dense Multilinear PCS Summary (median over iters={}, hash={}, lambda={}b pure RBR, 0-bit PoW)\n",
        args.iters,
        args.hash.as_str(),
        args.security_bits
    );
    println!(
        "| N | Threads | Scheme | Status | Commit (ms) | Eval (ms) | Verify (ms) | |cm| (B) | |pi| (KiB) | Peak RSS (MiB) |"
    );
    println!("| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |");
    for r in &records {
        if r.status == "OK" {
            println!(
                "| 2^{} | {} | {} | OK | {:.2} | {:.2} | {:.3} | {} | {:.2} | {:.1} |",
                r.log_n,
                r.threads,
                r.display_name,
                r.commit_ms,
                r.eval_ms,
                r.verify_ms,
                r.cm_bytes,
                r.pi_bytes as f64 / 1024.0,
                r.peak_rss_mib
            );
        } else {
            println!(
                "| 2^{} | {} | {} | {} | — | — | — | — | — | {:.1} |",
                r.log_n, r.threads, r.display_name, r.status, r.peak_rss_mib
            );
        }
    }

    if let Some(csv_path) = &args.csv_out {
        let mut csv = String::from(
            "scheme,display_name,hash,log_n,threads,iters,status,setup_ms,commit_ms,eval_ms,verify_ms,cm_bytes,pi_bytes,peak_rss_mib,c_enc_mk_ms,c_tags_ms,e_row_folds_ms,e_fft_ms,e_spec_ms,e_cubic_ms,e_inner_ms,e_other_ms,pi_outer_bytes,pi_inner_bytes\n",
        );
        for r in &records {
            let (b0, b1, b2, b3, b4, b5, b6, b7, b8, b9) = match &r.breakdown {
                Some(b) => (
                    b.commit_encode_merkle_ms,
                    b.commit_outer_tags_ms,
                    b.eval_row_folds_ms,
                    b.eval_fft_ms,
                    b.eval_spec_commit_ms,
                    b.eval_cubic_ms,
                    b.eval_inner_ms,
                    b.eval_other_ms,
                    b.pi_outer_bytes,
                    b.pi_inner_bytes,
                ),
                None => (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0),
            };
            csv.push_str(&format!(
                "{},\"{}\",{},{},{},{},{},{:.3},{:.3},{:.3},{:.4},{},{},{:.2},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{},{}\n",
                r.scheme,
                r.display_name,
                r.hash,
                r.log_n,
                r.threads,
                r.runs.len(),
                r.status,
                r.setup_ms,
                r.commit_ms,
                r.eval_ms,
                r.verify_ms,
                r.cm_bytes,
                r.pi_bytes,
                r.peak_rss_mib,
                b0,
                b1,
                b2,
                b3,
                b4,
                b5,
                b6,
                b7,
                b8,
                b9
            ));
        }
        std::fs::write(csv_path, csv).expect("failed to write CSV");
        eprintln!("Wrote median summary CSV to {csv_path}");

        let runs_path = sibling_csv_path(csv_path, "runs");
        let mut runs_csv = String::from(
            "scheme,display_name,hash,log_n,threads,iter,commit_ms,eval_ms,verify_ms,pi_bytes,c_enc_mk_ms,c_tags_ms,e_row_folds_ms,e_fft_ms,e_spec_ms,e_cubic_ms,e_inner_ms,e_other_ms,pi_outer_bytes,pi_inner_bytes\n",
        );
        for r in &records {
            for s in &r.runs {
                let (b0, b1, b2, b3, b4, b5, b6, b7, b8, b9) = match &s.breakdown {
                    Some(b) => (
                        b.commit_encode_merkle_ms,
                        b.commit_outer_tags_ms,
                        b.eval_row_folds_ms,
                        b.eval_fft_ms,
                        b.eval_spec_commit_ms,
                        b.eval_cubic_ms,
                        b.eval_inner_ms,
                        b.eval_other_ms,
                        b.pi_outer_bytes,
                        b.pi_inner_bytes,
                    ),
                    None => (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0),
                };
                runs_csv.push_str(&format!(
                    "{},\"{}\",{},{},{},{},{:.3},{:.3},{:.4},{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{},{}\n",
                    r.scheme,
                    r.display_name,
                    r.hash,
                    r.log_n,
                    r.threads,
                    s.iter,
                    s.commit_ms,
                    s.eval_ms,
                    s.verify_ms,
                    s.pi_bytes,
                    b0,
                    b1,
                    b2,
                    b3,
                    b4,
                    b5,
                    b6,
                    b7,
                    b8,
                    b9
                ));
            }
        }
        std::fs::write(&runs_path, runs_csv).expect("failed to write runs CSV");
        eprintln!("Wrote per-iteration runs CSV to {runs_path}");
    }
}
