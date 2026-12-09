//! Reproducible per-phase benchmark of Castor PCS openings.

use std::error::Error;
use std::time::{Duration, Instant};

use castor::{
    BinaryField, CastorCommitment, CastorPcs, CastorSecurityBudget, ChallengeField as F,
    CommitTimings, Digest, EmbedInto, EvalTimings, F4Poly16, F4Poly32, F4Poly64, JohnsonRadiusMode,
    PcsParams, ProofSizeBreakdown, ProximityBudget, RsBeepConfig, Transcript, VerifyTimings,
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
#[command(about = "Benchmark Castor QA + RS-BEEP multilinear polynomial commitments")]
struct Args {
    #[arg(long, default_value_t = 20)]
    m: usize,
    #[arg(long, default_value_t = 5)]
    r: usize,
    #[arg(long, default_value_t = 2)]
    c: usize,
    #[arg(long, default_value_t = 32)]
    witness_bits: usize,
    /// Optional explicit outer relative distance; auto-derived when omitted.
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
    #[arg(long, default_value_t = 3)]
    rs_log_blowup: usize,
    #[arg(long, default_value_t = 3)]
    rs_log_interleave: usize,
    #[arg(long, default_value_t = 7)]
    rs_max_final_log: usize,
    #[arg(long, default_value_t = 2)]
    rs_prelock: usize,
    #[arg(long, default_value_t = 5)]
    rs_step_tags: usize,
    /// Optional explicit per-stage RS-BEEP query count; auto-derived from --rbr-bits when omitted.
    #[arg(long)]
    rs_queries: Option<usize>,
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

fn samples<W: BinaryField>(rng: &mut StdRng, count: usize) -> Vec<W> {
    (0..count).map(|_| W::random(rng)).collect()
}

fn build_config(
    args: &Args,
) -> Result<(PcsParams, RsBeepConfig, CastorSecurityBudget), Box<dyn Error>> {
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
    let params = PcsParams::new(
        args.m,
        args.r,
        log_inv_rate,
        args.queries.unwrap_or(outer.queries()),
        args.outer_tags.unwrap_or(outer.outer_tags()),
        args.main_cap_log,
    )?;
    let mut inner = RsBeepConfig {
        log_blowup: args.rs_log_blowup,
        log_interleave: args.rs_log_interleave,
        max_final_log_size: args.rs_max_final_log,
        prelock_points: args.rs_prelock,
        step_tags: args.rs_step_tags,
        queries: args.rs_queries.unwrap_or(1),
        cap_log: args.rs_cap_log,
    };
    if args.rs_queries.is_none() {
        inner.queries = inner.derive_queries(log_cols, log_inv_rate, args.rbr_bits)?;
    }
    let budget = CastorSecurityBudget::compute(params, outer, inner)?;
    let has_override =
        args.queries.is_some() || args.outer_tags.is_some() || args.rs_queries.is_some();
    let target = args.rbr_bits as f64;
    if !has_override && (budget.setup_bits < target || budget.rbr_bits < target) {
        return Err(format!(
            "automatic configuration misses --rbr-bits {} (setup={:.2}b, rbr={:.2}b; switch={:.2}b \
             [tag={:.2}b proj={:.2}b prelock={:.2}b samp={:.2}b tau={:.2}b cubic={:.2}b beta={:.2}b gamma={:.2}b], \
             inner={:.2}b); pass explicit query/tag overrides to benchmark below target",
            args.rbr_bits,
            budget.setup_bits,
            budget.rbr_bits,
            budget.switch_rbr_bits,
            budget.outer_tag_bits,
            budget.projection_bits,
            budget.inner_prelock_bits,
            budget.outer_sampling_bits,
            budget.tau_batch_bits,
            budget.cubic_round_bits,
            budget.beta_batch_bits,
            budget.gamma_agg_bits,
            budget.inner.rbr_bits,
        )
        .into());
    }
    Ok((params, inner, budget))
}

fn print_config(
    args: &Args,
    params: PcsParams,
    inner: RsBeepConfig,
    budget: &CastorSecurityBudget,
) {
    let delta_src = if args.delta.is_some() {
        "explicit"
    } else {
        "auto"
    };
    println!(
        "\nCastor | m={} N={} rows={} cols={} c={} L={} | threads={} seed={}",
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
        "  field bits  witness={} multiplier=128 challenge=128",
        args.witness_bits
    );
    println!(
        "  outer  mode={:?} delta={:.5} ({delta_src}) d={} e={} L_out={} outer_queries={} row_tags={} cap_log={}",
        args.radius_mode,
        budget.outer.distance(),
        budget.outer.abs_distance(),
        budget.outer.radius(),
        budget.outer.list_bound(),
        params.num_queries(),
        params.num_outer_tags(),
        params.cap_log(),
    );
    println!(
        "  RS-BEEP  stages={} blowup=2^{} interleave=2^{} prelocks={} step_tags={} inner_queries={} final_len={} cap_log={}",
        budget.inner.stages.len(),
        inner.log_blowup,
        inner.log_interleave,
        inner.prelock_points,
        inner.step_tags,
        inner.queries,
        budget.inner.final_msg_len,
        inner.cap_log,
    );
    println!(
        "  security (pure RBR)  setup={:.2}b  rbr={:.2}b  rbr_cons={:.2}b  [switch={:.2}b (tag={:.2}b proj={:.2}b samp={:.2}b) inner={:.2}b]",
        budget.setup_bits,
        budget.rbr_bits,
        budget.rbr_cons_bits,
        budget.switch_rbr_bits,
        budget.outer_tag_bits,
        budget.projection_bits,
        budget.outer_sampling_bits,
        budget.inner.rbr_bits,
    );
    if args.queries.is_some() || args.outer_tags.is_some() || args.rs_queries.is_some() {
        println!(
            "  overrides active (derived outer_queries={} row_tags={})",
            budget.outer.queries(),
            budget.outer.outer_tags()
        );
    }
}

fn ms(t: Duration) -> f64 {
    t.as_secs_f64() * 1000.0
}

fn print_size(commitment: &CastorCommitment, size: ProofSizeBreakdown) {
    let root_bytes = size_of::<Digest>();
    let tag_bytes = commitment.tags_bytes();
    let proof_bytes = size.total_bytes() + commitment.size_bytes();
    for (label, bytes) in [
        ("Outer commitment root", root_bytes),
        ("Outer row tags (B_0)", tag_bytes),
        ("Row evaluations", size.row_evaluations),
        ("Spectrum commitment", size.spectrum_root),
        ("Inner pre-locks", size.inner_prelocks),
        ("Opened main columns", size.opened_main_columns),
        ("Main Merkle multiproof", size.main_multiproof),
        ("Cubic sumcheck", size.cubic_sumcheck),
        ("Endpoint claims", size.endpoint_claims),
        ("RS-BEEP opening", size.inner_opening),
        ("Proof total", proof_bytes),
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

#[allow(clippy::too_many_arguments)]
fn report(
    iteration: usize,
    total: [Duration; 3],
    commit_t: CommitTimings,
    eval: EvalTimings,
    verify: VerifyTimings,
    commitment: &CastorCommitment,
    size: ProofSizeBreakdown,
    input: [usize; 2],
) {
    let [commit, open, check] = total;
    let [values, bytes] = input;
    let proof_bytes = size.total_bytes() + commitment.size_bytes();
    println!(
        "sample={iteration} commit_ms={:.3} open_ms={:.3} verify_ms={:.3} input_MElem_s={:.3} input_MB_s={:.3} proof_bytes={}",
        ms(commit),
        ms(open),
        ms(check),
        (values as f64 / 1e6) / commit.as_secs_f64(),
        (bytes as f64 / 1e6) / commit.as_secs_f64(),
        proof_bytes,
    );
    println!(
        "  Commit ms  encode_merkle={:.3} outer_tags={:.3}",
        ms(commit_t.encode_and_merkle),
        ms(commit_t.outer_tags),
    );
    println!(
        "  Eval ms  row_eval={:.3} row_comb={:.3} spec_commit={:.3} prelocks={:.3} main_open={:.3} selectors={:.3} cubic={:.3} rs_beep={:.3}",
        ms(eval.row_evaluations),
        ms(eval.row_combinations),
        ms(eval.spectrum_commit),
        ms(eval.inner_prelocks),
        ms(eval.main_opening),
        ms(eval.selectors),
        ms(eval.sumcheck),
        ms(eval.inner_opening),
    );
    println!(
        "  Verify ms  main_auth={:.3} selector_lookup={:.3} rs_beep={:.3}",
        ms(verify.main_authentication),
        ms(verify.selector_lookup),
        ms(verify.inner_verification),
    );
    if iteration == 1 {
        print_size(commitment, size);
    }
}

fn run<W: EmbedInto<F>>(args: &Args) -> Result<(), Box<dyn Error>> {
    let mut rng = StdRng::seed_from_u64(args.seed);
    let witness = samples::<W>(&mut rng, 1 << args.m);
    let point = samples::<F>(&mut rng, args.m);
    let transcript = || Transcript::new(b"castor/benchmark");
    let input = [witness.len(), witness.len() * W::NUM_BYTES];

    let (params, inner, budget) = build_config(args)?;
    print_config(args, params, inner, &budget);

    let start = Instant::now();
    let pcs = CastorPcs::setup(params, inner, &mut StdRng::seed_from_u64(args.seed ^ 1))?;
    println!("  setup_ms={:.3}", ms(start.elapsed()));
    let verifier = pcs.verifier();

    for i in 0..args.warmup + args.iters {
        let table = witness.clone();
        let start = Instant::now();
        let (commitment, data, commit_t) = pcs.commit_with_timings::<W>(table)?;
        let commit = start.elapsed();
        let start = Instant::now();
        let (value, proof, eval) = pcs.eval::<W>(&data, &point, &mut transcript())?;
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
                input,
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
    match args.witness_bits {
        16 => run::<F4Poly16>(&args),
        32 => run::<F4Poly32>(&args),
        64 => run::<F4Poly64>(&args),
        128 => run::<F>(&args),
        _ => Err("expected witness bits 16/32/64/128".into()),
    }
}
