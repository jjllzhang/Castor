//! Reproducible per-phase benchmark of Castor PCS openings.

use std::error::Error;
use std::time::{Duration, Instant};

use castor::{
    BinaryField, ChallengeField as F, EmbedInto, EvalTimings, F4Poly16, F4Poly32, F4Poly64,
    FriConfig, JohnsonRadiusMode, PcsParams, ProofSizeBreakdown, ProximityBudget, QuasarQaPcs,
    Transcript, VerifyTimings,
};
use clap::{Parser, ValueEnum};
use rand::{SeedableRng, rngs::StdRng};

#[derive(Clone, Copy, Debug, ValueEnum)]
enum RadiusMode {
    Endpoint,
    Interior,
}

impl From<RadiusMode> for JohnsonRadiusMode {
    fn from(mode: RadiusMode) -> Self {
        match mode {
            RadiusMode::Endpoint => Self::Endpoint,
            RadiusMode::Interior => Self::Interior,
        }
    }
}

#[derive(Parser)]
#[command(about = "Benchmark QA multilinear commitments and authenticated evaluations")]
struct Args {
    #[arg(long, default_value_t = 20)]
    m: usize,
    #[arg(long, default_value_t = 5)]
    r: usize,
    #[arg(long, default_value_t = 2)]
    c: usize,
    #[arg(long, default_value_t = 32)]
    witness_bits: usize,
    #[arg(long)]
    delta: Option<f64>,
    #[arg(long, value_enum, default_value = "endpoint")]
    radius_mode: RadiusMode,
    #[arg(long, default_value_t = 100)]
    rbr_bits: usize,
    #[arg(long)]
    queries: Option<usize>,
    #[arg(long)]
    outer_tags: Option<usize>,
    #[arg(long, default_value_t = 0)]
    main_cap_log: usize,
    #[arg(long, default_value_t = 1)]
    fri_log_blowup: usize,
    #[arg(long, default_value_t = 2)]
    fri_fold_step: usize,
    #[arg(long, default_value_t = 320)]
    fri_queries: usize,
    #[arg(long, default_value_t = 0)]
    fri_cap_log: usize,
    #[arg(long, default_value_t = 8)]
    threads: usize,
    #[arg(long, default_value_t = 1)]
    warmup: usize,
    #[arg(long, default_value_t = 3)]
    iters: usize,
    #[arg(long, default_value_t = 20261119)]
    seed: u64,
}

fn samples<W: BinaryField>(rng: &mut StdRng, count: usize) -> Vec<W> {
    (0..count).map(|_| W::random(rng)).collect()
}

fn geometry(args: &Args) -> Result<(PcsParams, ProximityBudget), Box<dyn Error>> {
    if args.r + 2 > args.m {
        return Err("at least two column variables are required".into());
    }
    let budget = ProximityBudget::derive(
        args.r,
        args.m - args.r,
        args.c,
        args.radius_mode.into(),
        args.rbr_bits,
        args.delta,
    )?;
    let params = PcsParams::new(
        args.m,
        args.r,
        args.c.ilog2() as usize,
        args.queries.unwrap_or(budget.queries),
        args.outer_tags.unwrap_or(budget.outer_tags),
        args.main_cap_log,
    )?;
    Ok((params, budget))
}

fn print_config(args: &Args, params: PcsParams, budget: ProximityBudget) {
    println!(
        "\nQuasar | m={} N={} h={} K={} c={} L={} | threads={} seed={}",
        params.ell(),
        params.num_values(),
        params.rows(),
        params.cols(),
        params.inv_rate(),
        params.encoded_cols(),
        p3_maybe_rayon::prelude::current_num_threads(),
        args.seed
    );
    println!(
        "  field bits  witness={} commitment=128 challenge=128",
        args.witness_bits
    );
    println!(
        "  bounds  mode={:?} delta={:.5} d={} e={} L={} s={} u={} outer_rbr_bits={:.3} setup_bits={:.3}",
        args.radius_mode,
        budget.distance,
        budget.abs_distance,
        budget.radius,
        budget.list_bound,
        params.num_queries(),
        params.num_outer_tags(),
        budget.outer_rbr_bits,
        budget.distance_failure_bits
    );
    println!(
        "  main Merkle cap log={}  benchmark warmup={} iters={}",
        args.main_cap_log, args.warmup, args.iters
    );
    if args.queries.is_some() {
        println!(
            "  explicit query override (calculated t={})",
            budget.queries
        );
    }
}

fn ms(t: Duration) -> f64 {
    t.as_secs_f64() * 1000.0
}

fn print_size(size: ProofSizeBreakdown) {
    for (label, bytes) in [
        ("Row evaluations", size.row_evaluations),
        ("Spectrum commitment", size.spectrum_root),
        ("Opened main columns", size.opened_main_columns),
        ("Main Merkle multiproof", size.main_multiproof),
        ("Cubic sumcheck", size.cubic_sumcheck),
        ("Endpoint claims", size.endpoint_claims),
        ("FRI-Binius opening", size.fri_opening),
        ("Total", size.total_bytes()),
    ]
    .into_iter()
    .filter(|&(_, bytes)| bytes > 0)
    {
        println!(
            "  {label:<26} {bytes:>9} B  {:>9.3} KiB",
            bytes as f64 / 1024.0
        );
    }
}

fn report(
    iteration: usize,
    total: [Duration; 3],
    eval: EvalTimings,
    verify: VerifyTimings,
    size: ProofSizeBreakdown,
    input: [usize; 2],
) {
    let [commit, open, check] = total;
    let [values, bytes] = input;
    println!(
        "sample={iteration} commit_ms={:.3} open_ms={:.3} verify_ms={:.3} input_MElem_s={:.3} input_MB_s={:.3} proof_bytes={}",
        ms(commit),
        ms(open),
        ms(check),
        (values as f64 / 1e6) / commit.as_secs_f64(),
        (bytes as f64 / 1e6) / commit.as_secs_f64(),
        size.total_bytes()
    );
    println!(
        "  Eval ms  row_eval={:.3} row_combinations={:.3} spectrum_commit={:.3} selectors={:.3} cubic={:.3} main_open={:.3} FRI={:.3}",
        ms(eval.row_evaluations),
        ms(eval.row_combinations),
        ms(eval.spectrum_commit),
        ms(eval.selectors),
        ms(eval.sumcheck),
        ms(eval.main_opening),
        ms(eval.fri_opening)
    );
    println!(
        "  Verify ms  main_auth={:.3} selector_lookup={:.3} FRI={:.3}",
        ms(verify.main_authentication),
        ms(verify.selector_lookup),
        ms(verify.fri_verification)
    );
    if iteration == 1 {
        print_size(size);
    }
}

fn run<W: EmbedInto<F>>(args: &Args) -> Result<(), Box<dyn Error>> {
    let mut rng = StdRng::seed_from_u64(args.seed);
    let witness = samples::<W>(&mut rng, 1 << args.m);
    let point = samples::<F>(&mut rng, args.m);
    let transcript = || Transcript::new(b"castor/benchmark");
    let input = [witness.len(), witness.len() * W::NUM_BYTES];

    let (params, budget) = geometry(args)?;
    let fri = FriConfig {
        log_blowup: args.fri_log_blowup,
        fold_step: args.fri_fold_step,
        queries: args.fri_queries,
        cap_log: args.fri_cap_log,
    };
    print_config(args, params, budget);
    let fri_budget = fri.budget(params.log_cols())?;
    println!(
        "  FRI  B={} fold_step={} paths={} cap_log={} backend_bits={:.3}",
        1 << fri.log_blowup,
        fri.fold_step,
        fri.initial_queries(params.log_cols()),
        fri.cap_log,
        fri_budget.total_bits
    );
    let start = Instant::now();
    let pcs = QuasarQaPcs::setup(params, fri, &mut StdRng::seed_from_u64(args.seed ^ 1))?;
    println!("  setup_ms={:.3}", ms(start.elapsed()));
    let verifier = pcs.verifier();
    for i in 0..args.warmup + args.iters {
        let table = witness.clone();
        let start = Instant::now();
        let (root, data) = pcs.commit::<W>(table)?;
        let commit = start.elapsed();
        let start = Instant::now();
        let (value, proof, eval) = pcs.eval::<W>(&data, &point, &mut transcript())?;
        let open = start.elapsed();
        let start = Instant::now();
        let verify = verifier.verify(&root, &point, value, &proof, &mut transcript())?;
        let check = start.elapsed();
        if i >= args.warmup {
            report(
                i + 1 - args.warmup,
                [commit, open, check],
                eval,
                verify,
                proof.size(),
                input,
            );
        }
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    if !(2..=28).contains(&args.m)
        || !matches!(args.c, 2 | 4)
        || args.threads == 0
        || args.iters == 0
        || args.warmup.checked_add(args.iters).is_none()
    {
        return Err("expected m=2..28, c=2 or 4, and positive threads and iterations".into());
    }
    #[cfg(feature = "parallel")]
    rayon::ThreadPoolBuilder::new()
        .num_threads(args.threads)
        .build_global()?;
    #[cfg(not(feature = "parallel"))]
    if args.threads != 1 {
        return Err("set --threads 1 with --no-default-features".into());
    }
    match args.witness_bits {
        16 => run::<F4Poly16>(&args),
        32 => run::<F4Poly32>(&args),
        64 => run::<F4Poly64>(&args),
        128 => run::<F>(&args),
        _ => Err("expected witness bits 16/32/64/128".into()),
    }
}
