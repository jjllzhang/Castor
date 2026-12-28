//! Command-line runner: derive Castor parameters, commit, evaluate, verify, and report
//! per-phase timings and proof-size breakdown.

use std::{
    error::Error,
    time::{Duration, Instant},
};

use castor::{
    BinaryField, Blake3Hash, CastorCommitment, CastorConfig, ChallengeField as F, CommitTimings,
    EvalTimings, HashSpec, InnerSchedulePreset, JohnsonRadiusMode, Params, ProofSizeBreakdown,
    Sha256Hash, Transcript, VerifyTimings,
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

#[derive(Clone, Copy, Debug, ValueEnum)]
enum HashChoice {
    Blake3,
    Sha256,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum ScheduleChoice {
    Balanced,
    Fast,
    Asymptotic,
    FixedRate8,
}

impl From<ScheduleChoice> for InnerSchedulePreset {
    fn from(s: ScheduleChoice) -> Self {
        match s {
            ScheduleChoice::Balanced => Self::Balanced,
            ScheduleChoice::Fast => Self::Fast,
            ScheduleChoice::Asymptotic => Self::Asymptotic,
            ScheduleChoice::FixedRate8 => Self::FixedRate8,
        }
    }
}

#[derive(Parser, Debug)]
#[command(
    version,
    about = "Derive parameters and benchmark the Castor multilinear PCS"
)]
struct Args {
    /// Log2 total polynomial size (`N = 2^m`).
    #[arg(short = 'm', long, default_value_t = 20)]
    m: usize,
    /// Log2 outer matrix row count (`h = 2^r`).
    #[arg(short = 'r', long, default_value_t = 5)]
    r: usize,
    /// Outer inverse QA code rate (`2` or `4`).
    #[arg(short = 'c', long, default_value_t = 2)]
    c: usize,
    /// 256-bit hash primitive (`blake3` default, `sha256` optional).
    #[arg(long, value_enum, default_value = "blake3")]
    hash: HashChoice,
    /// Inner RS-BEEP rate-reducing schedule preset.
    #[arg(long, value_enum, default_value = "balanced")]
    schedule: ScheduleChoice,
    /// Optional explicit outer relative distance; auto-derived when omitted.
    #[arg(long)]
    delta: Option<f64>,
    /// Outer strict-Johnson radius mode.
    #[arg(long, value_enum, default_value = "endpoint")]
    radius_mode: RadiusMode,
    /// Target pure round-by-round (RBR) security level in bits (0-bit PoW).
    #[arg(short = 'l', long, default_value_t = 100)]
    rbr_bits: usize,
    /// Outer Merkle tree cap log-width.
    #[arg(long, default_value_t = 0)]
    main_cap_log: usize,
    /// Inner RS-BEEP Merkle tree cap log-width.
    #[arg(long, default_value_t = 0)]
    rs_cap_log: usize,
    /// Number of Rayon worker threads.
    #[arg(short = 't', long, default_value_t = 8)]
    threads: usize,
    /// Warmup iterations before timing.
    #[arg(long, default_value_t = 1)]
    warmup: usize,
    /// Timed iterations.
    #[arg(long, default_value_t = 3)]
    iters: usize,
    /// Deterministic RNG seed.
    #[arg(long, default_value_t = 20261119)]
    seed: u64,
}

fn samples(rng: &mut StdRng, count: usize) -> Vec<F> {
    (0..count).map(|_| F::random(rng)).collect()
}

fn ms(t: Duration) -> f64 {
    t.as_secs_f64() * 1000.0
}

fn print_size(commitment: &CastorCommitment, size: ProofSizeBreakdown) {
    println!(
        "  Commitment |cm|            {:>9} B  {:>9.3} KiB  (root 32 B + U {} B)",
        commitment.size_bytes(),
        commitment.size_bytes() as f64 / 1024.0,
        commitment.tags_bytes(),
    );
    for (label, bytes) in [
        ("Outer virtual row folds", size.outer_row_folds),
        ("Spectrum commitment", size.spectrum_root),
        ("Inner pre-locks", size.inner_prelocks),
        ("Opened main columns", size.opened_main_columns),
        ("Main Merkle multiproof", size.main_multiproof),
        ("Cubic sumcheck", size.cubic_sumcheck),
        ("Endpoint claims", size.endpoint_claims),
        ("Inner RS IOPP opening", size.inner_opening),
        ("Opening proof |pi| total", size.total_bytes()),
    ] {
        println!(
            "  {label:<26} {bytes:>9} B  {:>9.3} KiB",
            bytes as f64 / 1024.0
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn report(
    iteration: usize,
    total: [Duration; 3],
    commit_t: CommitTimings,
    eval: EvalTimings,
    verify: VerifyTimings,
    commitment: &CastorCommitment,
    size: ProofSizeBreakdown,
    values: usize,
) {
    let [commit, open, check] = total;
    println!(
        "sample={iteration} commit_ms={:.3} eval_ms={:.3} verify_ms={:.3} input_MElem_s={:.3} cm_bytes={} pi_bytes={}",
        ms(commit),
        ms(open),
        ms(check),
        (values as f64 / 1e6) / commit.as_secs_f64(),
        commitment.size_bytes(),
        size.total_bytes(),
    );
    println!(
        "  Commit ms  encode_merkle={:.3} outer_tags={:.3}",
        ms(commit_t.encode_and_merkle),
        ms(commit_t.outer_tags),
    );
    println!(
        "  Eval ms    row_folds={:.3} fft={:.3} spec_commit={:.3} prelocks={:.3} main_open={:.3} selectors={:.3} cubic={:.3} inner={:.3}",
        ms(eval.outer_row_folds),
        ms(eval.forward_fft),
        ms(eval.spectrum_commit),
        ms(eval.inner_prelocks),
        ms(eval.main_opening),
        ms(eval.selectors),
        ms(eval.sumcheck),
        ms(eval.inner_opening),
    );
    println!(
        "  Verify ms  row_folds={:.3} main_auth={:.3} selector_lookup={:.3} inner={:.3}",
        ms(verify.outer_row_folds),
        ms(verify.main_authentication),
        ms(verify.selector_lookup),
        ms(verify.inner_verification),
    );
    if iteration == 1 {
        print_size(commitment, size);
    }
}

fn run<H: HashSpec>(args: &Args) -> Result<(), Box<dyn Error>> {
    let config = CastorConfig::derive(Params {
        num_variables: args.m,
        log_rows: args.r,
        inv_rate: args.c,
        security_bits: args.rbr_bits,
        schedule: args.schedule.into(),
        radius_mode: args.radius_mode.into(),
        explicit_distance: args.delta,
        main_cap_log: args.main_cap_log,
        inner_cap_log: args.rs_cap_log,
    })?;
    let p = config.pcs();
    println!(
        "\nCastor ({}, schedule={}) | m={} N=2^{} h={} k=2^{} c={} n=2^{} | threads={} seed={}",
        H::NAME,
        config.request().schedule.name(),
        p.ell(),
        p.ell(),
        p.rows(),
        p.log_cols(),
        p.inv_rate(),
        p.log_encoded_cols(),
        p3_maybe_rayon::prelude::current_num_threads(),
        args.seed,
    );
    println!("{config}");

    let mut rng = StdRng::seed_from_u64(args.seed);
    let witness = samples(&mut rng, 1 << args.m);
    let point = samples(&mut rng, args.m);
    let transcript = || Transcript::<H>::new(b"castor/benchmark");

    let start = Instant::now();
    let pcs = config.setup::<H>(&mut StdRng::seed_from_u64(args.seed ^ 1))?;
    println!("  setup_ms={:.3}", ms(start.elapsed()));
    let verifier = pcs.verifier();

    for i in 0..args.warmup + args.iters {
        let table = witness.clone();
        let start = Instant::now();
        let (commitment, data, commit_t) = pcs.commit_with_timings(table)?;
        let commit = start.elapsed();
        let start = Instant::now();
        let (value, proof, eval) = pcs.eval(&data, &point, &mut transcript())?;
        let open = start.elapsed();
        let start = Instant::now();
        let verify = verifier.verify(&commitment, &point, value, &proof, &mut transcript())?;
        let check = start.elapsed();
        if i >= args.warmup {
            report(
                i + 1 - args.warmup,
                [commit, open, check],
                commit_t,
                eval,
                verify,
                &commitment,
                proof.size(),
                witness.len(),
            );
        }
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    if !(2..=30).contains(&args.m)
        || !matches!(args.c, 2 | 4)
        || args.threads == 0
        || args.iters == 0
        || args.warmup.checked_add(args.iters).is_none()
    {
        return Err("expected m=2..30, c=2 or 4, and positive threads and iterations".into());
    }
    #[cfg(feature = "parallel")]
    rayon::ThreadPoolBuilder::new()
        .num_threads(args.threads)
        .build_global()?;
    #[cfg(not(feature = "parallel"))]
    if args.threads != 1 {
        return Err("set --threads 1 with --no-default-features".into());
    }
    match args.hash {
        HashChoice::Blake3 => run::<Blake3Hash>(&args),
        HashChoice::Sha256 => run::<Sha256Hash>(&args),
    }
}
