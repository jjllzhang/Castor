//! Reproducible per-phase benchmark of Castor PCS (Protocols 1–2, Algorithm 1, configurable hash
//! and inner rate-reducing schedule presets).

use std::error::Error;
use std::time::{Duration, Instant};

use castor::{
    BinaryField, Blake3Hash, CastorCommitment, CastorPcs, CastorSecurityBudget,
    ChallengeField as F, CommitTimings, EvalTimings, HashSpec, InnerSchedulePreset,
    JohnsonRadiusMode, PcsParams, ProofSizeBreakdown, ProximityBudget, RsBeepSchedule, Sha256Hash,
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

#[derive(Clone, Copy, Debug, ValueEnum)]
enum HashChoice {
    Blake3,
    Sha256,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum ScheduleChoice {
    Balanced,
    Fast,
    Thm53,
    FixedRate8,
}

impl From<ScheduleChoice> for InnerSchedulePreset {
    fn from(s: ScheduleChoice) -> Self {
        match s {
            ScheduleChoice::Balanced => Self::Balanced,
            ScheduleChoice::Fast => Self::Fast,
            ScheduleChoice::Thm53 => Self::Thm53,
            ScheduleChoice::FixedRate8 => Self::FixedRate8,
        }
    }
}

#[derive(Parser)]
#[command(about = "Benchmark Castor binary QA (Algorithm 1) + rate-reducing RS IOPP PCS")]
struct Args {
    /// Log2 total polynomial size (`N = 2^m`).
    #[arg(long, default_value_t = 20)]
    m: usize,
    /// Log2 matrix row count (`h = 2^r`).
    #[arg(long, default_value_t = 5)]
    r: usize,
    /// Outer inverse rate (`2` or `4`).
    #[arg(long, default_value_t = 2)]
    c: usize,
    /// 256-bit hash primitive (`blake3` default, `sha256` optional).
    #[arg(long, value_enum, default_value = "blake3")]
    hash: HashChoice,
    /// Inner rate-reducing schedule preset (`balanced` Tier E, `fast` Tier C, `thm53`, `fixed-rate8`).
    #[arg(long, value_enum, default_value = "balanced")]
    schedule: ScheduleChoice,
    /// Optional explicit outer relative distance; auto-derived when omitted.
    #[arg(long)]
    delta: Option<f64>,
    #[arg(long, value_enum, default_value = "endpoint")]
    radius_mode: RadiusMode,
    /// Target pure RBR security bits (0-bit PoW).
    #[arg(long, default_value_t = 100)]
    rbr_bits: usize,
    #[arg(long, default_value_t = 0)]
    main_cap_log: usize,
    #[arg(long, default_value_t = 0)]
    rs_cap_log: usize,
    #[arg(long, default_value_t = 8)]
    threads: usize,
    #[arg(long, default_value_t = 1)]
    warmup: usize,
    #[arg(long, default_value_t = 3)]
    iters: usize,
    #[arg(long, default_value_t = 20261119)]
    seed: u64,
}

fn samples(rng: &mut StdRng, count: usize) -> Vec<F> {
    (0..count).map(|_| F::random(rng)).collect()
}

fn build_config(
    args: &Args,
) -> Result<(PcsParams, RsBeepSchedule, CastorSecurityBudget), Box<dyn Error>> {
    if args.r + 2 > args.m {
        return Err("at least two column variables are required".into());
    }
    let log_cols = args.m - args.r;
    let log_inv_rate = args.c.ilog2() as usize;
    let outer = ProximityBudget::derive(
        args.r,
        log_cols,
        args.c,
        args.radius_mode.into(),
        args.rbr_bits,
        args.delta,
    )?;
    let params = outer.to_pcs_params(args.main_cap_log)?;
    let preset: InnerSchedulePreset = args.schedule.into();
    let inner = RsBeepSchedule::from_preset(
        preset,
        args.m,
        log_cols,
        log_inv_rate,
        args.rbr_bits,
        args.rs_cap_log,
    )?;
    let budget = CastorSecurityBudget::compute(params, outer, &inner)?;
    let target = args.rbr_bits as f64;
    if budget.setup_bits < target || budget.commit_ood_bits < target || budget.rbr_bits < target {
        return Err(format!(
            "automatic configuration misses --rbr-bits {} (setup={:.2}b, ood={:.2}b, rbr={:.2}b; switch={:.2}b, inner={:.2}b)",
            args.rbr_bits,
            budget.setup_bits,
            budget.commit_ood_bits,
            budget.rbr_bits,
            budget.switch_rbr_bits,
            budget.inner.rbr_bits,
        )
        .into());
    }
    Ok((params, inner, budget))
}

fn print_config<H: HashSpec>(
    args: &Args,
    params: PcsParams,
    inner: &RsBeepSchedule,
    budget: &CastorSecurityBudget,
) {
    let preset: InnerSchedulePreset = args.schedule.into();
    println!(
        "\nCastor ({}, schedule={}) | m={} N=2^{} h={} k=2^{} c={} n=2^{} | threads={} seed={}",
        H::NAME,
        preset.name(),
        params.ell(),
        params.ell(),
        params.rows(),
        params.log_cols(),
        params.inv_rate(),
        params.log_encoded_cols(),
        p3_maybe_rayon::prelude::current_num_threads(),
        args.seed,
    );
    println!(
        "  outer  mode={:?} delta={:.5} d={} e={} L_out={} q={} t={} t_fold={}",
        args.radius_mode,
        budget.outer.distance(),
        budget.outer.abs_distance(),
        budget.outer.radius(),
        budget.outer.list_bound(),
        params.num_queries(),
        params.num_outer_tags(),
        params.outer_fold_tags(),
    );
    let stage_desc: Vec<String> = budget
        .inner
        .stages
        .iter()
        .map(|s| {
            format!(
                "(k={},r={},K=2^{},q={})",
                s.log_interleave, s.log_blowup, s.log_row_msg_len, s.queries
            )
        })
        .collect();
    println!(
        "  inner  S={} t'={} t_fold={} final_len={} stages=[{}]",
        inner.stages.len(),
        inner.prelock_points,
        inner.fold_tags,
        budget.inner.final_msg_len,
        stage_desc.join(", "),
    );
    println!(
        "  security (pure RBR, 0-bit PoW)  setup={:.2}b  ood={:.2}b  rbr={:.2}b  [switch={:.2}b (init={:.2}b fold={:.2}b samp={:.2}b) inner={:.2}b]",
        budget.setup_bits,
        budget.commit_ood_bits,
        budget.rbr_bits,
        budget.switch_rbr_bits,
        budget.init_comb_bits,
        budget.outer_fold_bits,
        budget.outer_sampling_bits,
        budget.inner.rbr_bits,
    );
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
    let mut rng = StdRng::seed_from_u64(args.seed);
    let witness = samples(&mut rng, 1 << args.m);
    let point = samples(&mut rng, args.m);
    let transcript = || Transcript::<H>::new(b"castor/benchmark");

    let (params, inner, budget) = build_config(args)?;
    print_config::<H>(args, params, &inner, &budget);

    let start = Instant::now();
    let pcs = CastorPcs::<H>::setup(params, inner, &mut StdRng::seed_from_u64(args.seed ^ 1))?;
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
