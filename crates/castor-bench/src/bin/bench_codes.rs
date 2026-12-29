//! Pure online binary-field linear-code matrix encoding benchmark over `Poly128`.
//!
//! Measures single-threaded (`1T`) and multi-threaded (default `32T`) encoding wall-clock time
//! across `N in {2^20, 2^24, 2^28}` (default `h = 32` rows), excluding offline setup and Merkle
//! hashing. Spawns isolated `--worker` subprocesses by default to also record exact kernel Peak RSS.

use std::{hint::black_box, time::Instant};

use castor_bench::{
    codes::{CodeScheme, build_encoder},
    common::{
        init_rayon_threads, median_f64, parse_usize_list, random_poly128_vec, self_peak_rss_mib,
        sibling_csv_path, spawn_self_worker, stabilize_rayon_pool_clocks,
    },
};
use clap::Parser;
use serde::{Deserialize, Serialize};

#[derive(Parser, Debug)]
#[command(
    name = "bench_codes",
    about = "Binary-field linear code encoding microbenchmark"
)]
struct Args {
    /// Comma-separated log2(N) message sizes (default: 20,24,28).
    #[arg(long, default_value = "20,24,28")]
    n_logs: String,

    /// Interleaved matrix row count h (default: 32).
    #[arg(long, default_value_t = 32)]
    rows: usize,

    /// Comma-separated thread counts (default: 1,32).
    #[arg(long, default_value = "1,32")]
    threads: String,

    /// Comma-separated schemes or 'all' (additive-rs,ternary-qa,bolt-max,blaze-raa,castor-half,castor-quarter).
    #[arg(long, default_value = "all")]
    schemes: String,

    /// Warmup iterations before timing.
    #[arg(long, default_value_t = 1)]
    warmup: usize,

    /// Timed iterations (median reported as representative value; every run written to *_runs.csv).
    #[arg(long, default_value_t = 5)]
    iters: usize,

    /// Deterministic PRNG seed.
    #[arg(long, default_value_t = 20261119)]
    seed: u64,

    /// Output CSV file path (optional).
    #[arg(long)]
    csv_out: Option<String>,

    /// Internal worker mode: run a single (scheme, log_n, threads) measurement and print JSON.
    #[arg(long, hide = true)]
    worker: bool,

    #[arg(long, hide = true)]
    worker_scheme: Option<CodeScheme>,

    #[arg(long, hide = true)]
    worker_log_n: Option<usize>,

    #[arg(long, hide = true)]
    worker_threads: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CodeBenchRecord {
    scheme: String,
    display_name: String,
    rate: String,
    log_n: usize,
    rows: usize,
    cols: usize,
    codeword_cols: usize,
    threads: usize,
    setup_ms: f64,
    encode_ms_median: f64,
    throughput_melem_s: f64,
    peak_rss_mib: f64,
    runs_ms: Vec<f64>,
}

fn parse_schemes(s: &str) -> Vec<CodeScheme> {
    if s.trim().eq_ignore_ascii_case("all") {
        return CodeScheme::ALL.to_vec();
    }
    s.split(',')
        .filter(|x| !x.trim().is_empty())
        .map(|x| match x.trim() {
            "additive-rs" => CodeScheme::AdditiveRs,
            "ternary-qa" => CodeScheme::TernaryQa,
            "bolt-max" => CodeScheme::BoltMax,
            "blaze-raa" => CodeScheme::BlazeRaa,
            "castor-half" => CodeScheme::CastorHalf,
            "castor-quarter" => CodeScheme::CastorQuarter,
            other => panic!("unknown scheme '{other}'"),
        })
        .collect()
}

fn run_worker(args: &Args) {
    let scheme = args.worker_scheme.expect("--worker-scheme required");
    let log_n = args.worker_log_n.expect("--worker-log-n required");
    let threads = args.worker_threads.expect("--worker-threads required");
    init_rayon_threads(threads);

    let rows = args.rows;
    let total_n = 1usize << log_n;
    assert_eq!(total_n % rows, 0, "N must be divisible by rows");
    let cols = total_n / rows;

    let msg = random_poly128_vec(total_n, args.seed ^ (log_n as u64));

    let t_setup = Instant::now();
    let encoder = build_encoder(scheme, rows, cols, args.seed);
    let setup_ms = t_setup.elapsed().as_secs_f64() * 1e3;

    if args.warmup > 0 {
        stabilize_rayon_pool_clocks(35);
    }
    for _ in 0..args.warmup {
        let out = encoder.encode(&msg);
        black_box(out);
    }

    let iters = args.iters.max(1);
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let out = encoder.encode(&msg);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        black_box(out);
        samples.push(ms);
    }

    let encode_ms_median = median_f64(&samples);
    let throughput_melem_s = (total_n as f64) / (encode_ms_median * 1e3);

    let rec = CodeBenchRecord {
        scheme: scheme.id().to_string(),
        display_name: scheme.display_name().to_string(),
        rate: scheme.rate_label().to_string(),
        log_n,
        rows,
        cols,
        codeword_cols: encoder.codeword_cols(),
        threads,
        setup_ms,
        encode_ms_median,
        throughput_melem_s,
        peak_rss_mib: self_peak_rss_mib(),
        runs_ms: samples,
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
    let schemes = parse_schemes(&args.schemes);

    let mut records: Vec<CodeBenchRecord> = Vec::new();
    for &scheme in &schemes {
        for &log_n in &n_logs {
            for &threads in &threads_list {
                let worker_args = vec![
                    "--worker".to_string(),
                    "--worker-scheme".to_string(),
                    scheme.id().to_string(),
                    "--worker-log-n".to_string(),
                    log_n.to_string(),
                    "--worker-threads".to_string(),
                    threads.to_string(),
                    "--rows".to_string(),
                    args.rows.to_string(),
                    "--warmup".to_string(),
                    args.warmup.to_string(),
                    "--iters".to_string(),
                    args.iters.to_string(),
                    "--seed".to_string(),
                    args.seed.to_string(),
                ];
                let out = spawn_self_worker(&worker_args, threads)
                    .expect("failed to spawn bench_codes worker");
                if out.exit_code != Some(0) {
                    eprintln!(
                        "ERROR: scheme={} log_n={} threads={} exit={:?} sig={:?}\n{}",
                        scheme.id(),
                        log_n,
                        threads,
                        out.exit_code,
                        out.signal,
                        out.stderr
                    );
                    continue;
                }
                let mut rec: CodeBenchRecord =
                    serde_json::from_str(out.stdout.trim()).expect("invalid worker JSON");
                rec.peak_rss_mib = out.peak_rss_mib.max(rec.peak_rss_mib);
                eprintln!(
                    "  {:15} N=2^{:<2} {:>2}T | encode(med)={:>9.2} ms ({:>7.2} MElem/s, n={}) | setup={:>7.1} ms | rss={:>7.1} MiB",
                    rec.scheme,
                    rec.log_n,
                    rec.threads,
                    rec.encode_ms_median,
                    rec.throughput_melem_s,
                    rec.runs_ms.len(),
                    rec.setup_ms,
                    rec.peak_rss_mib
                );
                records.push(rec);
            }
        }
    }

    // Print Markdown summary (median representative values).
    println!(
        "\n### Linear Code Encoding Summary (h = {}, GF(2^128), online matrix encoding median ms, iters={})\n",
        args.rows, args.iters
    );
    print!("| Scheme | Rate |");
    for &log_n in &n_logs {
        for &t in &threads_list {
            print!(" N=2^{log_n} ({t}T) |");
        }
    }
    println!();
    print!("| :--- | :---: |");
    for _ in 0..(n_logs.len() * threads_list.len()) {
        print!(" :---: |");
    }
    println!();
    for &scheme in &schemes {
        print!("| {} | {} |", scheme.display_name(), scheme.rate_label());
        for &log_n in &n_logs {
            for &t in &threads_list {
                if let Some(r) = records
                    .iter()
                    .find(|r| r.scheme == scheme.id() && r.log_n == log_n && r.threads == t)
                {
                    print!(" {:.2} ms |", r.encode_ms_median);
                } else {
                    print!(" — |");
                }
            }
        }
        println!();
    }

    if let Some(csv_path) = &args.csv_out {
        let mut csv = String::from(
            "scheme,display_name,rate,log_n,rows,cols,codeword_cols,threads,iters,setup_ms,encode_ms_median,throughput_melem_s,peak_rss_mib\n",
        );
        for r in &records {
            csv.push_str(&format!(
                "{},\"{}\",{},{},{},{},{},{},{},{:.3},{:.3},{:.3},{:.2}\n",
                r.scheme,
                r.display_name,
                r.rate,
                r.log_n,
                r.rows,
                r.cols,
                r.codeword_cols,
                r.threads,
                r.runs_ms.len(),
                r.setup_ms,
                r.encode_ms_median,
                r.throughput_melem_s,
                r.peak_rss_mib
            ));
        }
        std::fs::write(csv_path, csv).expect("failed to write CSV");
        eprintln!("Wrote median summary CSV to {csv_path}");

        let runs_path = sibling_csv_path(csv_path, "runs");
        let mut runs_csv = String::from(
            "scheme,display_name,rate,log_n,rows,cols,codeword_cols,threads,iter,encode_ms,throughput_melem_s\n",
        );
        for r in &records {
            let total_n = (1usize << r.log_n) as f64;
            for (iter_idx, &ms) in r.runs_ms.iter().enumerate() {
                let tp = total_n / (ms * 1e3);
                runs_csv.push_str(&format!(
                    "{},\"{}\",{},{},{},{},{},{},{},{:.3},{:.3}\n",
                    r.scheme,
                    r.display_name,
                    r.rate,
                    r.log_n,
                    r.rows,
                    r.cols,
                    r.codeword_cols,
                    r.threads,
                    iter_idx,
                    ms,
                    tp
                ));
            }
        }
        std::fs::write(&runs_path, runs_csv).expect("failed to write runs CSV");
        eprintln!("Wrote per-iteration runs CSV to {runs_path}");
    }
}
