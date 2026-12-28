use std::time::Instant;

use castor::{
    Blake3Hash, CastorCommitment, CastorPcs, CastorProof, CastorSecurityBudget, CastorVerifier,
    CommitmentData, HashSpec, JohnsonRadiusMode, PcsParams, Poly128, ProximityBudget,
    RsBeepSchedule, Sha256Hash, Transcript,
};
use rand::{SeedableRng, rngs::StdRng};

use crate::{
    common::HashChoice,
    pcs::{
        CastorInternalBreakdown, CommittedHandle, DensePcs, PcsBackendConfig, PcsProofBlob,
        PcsScheme, PcsSecurityAudit, PreparedWitness,
    },
};

enum CastorInner {
    Blake3 {
        prover: CastorPcs<Blake3Hash>,
        verifier: CastorVerifier<Blake3Hash>,
    },
    Sha256 {
        prover: CastorPcs<Sha256Hash>,
        verifier: CastorVerifier<Sha256Hash>,
    },
}

enum CastorCommittedInner {
    Blake3(CastorCommitment, CommitmentData<Blake3Hash>),
    Sha256(CastorCommitment, CommitmentData<Sha256Hash>),
}

pub struct CastorAdapterPcs {
    scheme: PcsScheme,
    log_n: usize,
    cfg: PcsBackendConfig,
    audit: PcsSecurityAudit,
    inner: CastorInner,
}

fn build_castor_config(
    log_n: usize,
    log_inv_rate: usize,
    cfg: PcsBackendConfig,
) -> Result<(PcsParams, RsBeepSchedule, CastorSecurityBudget), String> {
    let log_rows = cfg.castor_log_rows.min(log_n.saturating_sub(6));
    let log_cols = log_n - log_rows;
    let inv_rate = 1usize << log_inv_rate;
    let outer = ProximityBudget::derive(
        log_rows,
        log_cols,
        inv_rate,
        JohnsonRadiusMode::Endpoint,
        cfg.target_security_bits,
        None,
    )
    .map_err(|e| format!("{e}"))?;
    let params = outer.to_pcs_params(0).map_err(|e| format!("{e}"))?;
    let inner = RsBeepSchedule::from_preset(
        cfg.schedule,
        log_n,
        log_cols,
        log_inv_rate,
        cfg.target_security_bits,
        0,
    )
    .map_err(|e| format!("{e}"))?;
    let budget =
        CastorSecurityBudget::compute(params, outer, &inner).map_err(|e| format!("{e}"))?;
    let target = cfg.target_security_bits as f64;
    if budget.setup_bits < target || budget.commit_ood_bits < target || budget.rbr_bits < target {
        return Err(format!(
            "Castor missed target {}b (setup={:.2}b, ood={:.2}b, rbr={:.2}b)",
            cfg.target_security_bits, budget.setup_bits, budget.commit_ood_bits, budget.rbr_bits
        ));
    }
    Ok((params, inner, budget))
}

pub fn audit_castor(log_n: usize, log_inv_rate: usize, cfg: PcsBackendConfig) -> PcsSecurityAudit {
    let scheme = if log_inv_rate == 1 {
        PcsScheme::CastorHalf
    } else {
        PcsScheme::CastorQuarter
    };
    let rate = if log_inv_rate == 1 { "1/2" } else { "1/4" };
    match build_castor_config(log_n, log_inv_rate, cfg) {
        Ok((params, inner, budget)) => {
            let mut queries = vec![params.num_queries()];
            let mut rem_log = params.log_cols();
            for st in &inner.stages {
                queries.push(st.queries);
                rem_log = rem_log.saturating_sub(st.log_interleave);
            }
            let stages_desc: Vec<String> = inner
                .stages
                .iter()
                .map(|s| {
                    format!(
                        "(k={},r={},q={})",
                        s.log_interleave, s.log_blowup, s.queries
                    )
                })
                .collect();
            PcsSecurityAudit {
                scheme: scheme.id().to_string(),
                display_name: scheme.display_name().to_string(),
                hash: cfg.hash.as_str().to_string(),
                log_n,
                available: true,
                na_reason: None,
                code_rate: rate.to_string(),
                rows: params.rows(),
                cols: params.cols(),
                codeword_cols: params.encoded_cols(),
                pow_bits: 0,
                target_bits: cfg.target_security_bits,
                achieved_rbr_bits: budget.rbr_bits,
                setup_failure_bits: Some(budget.setup_bits),
                commit_ood_bits: Some(budget.commit_ood_bits),
                commit_binding_list_size: "1 (commit-time t=2 OOD unique binding)".to_string(),
                soundness_regime: format!(
                    "Strict integer Johnson eq.(5.1) + rate-reducing RS ({})",
                    cfg.schedule.name()
                ),
                query_counts: queries,
                notes: format!(
                    "t={}, t_fold={}, L_out={}, inner_stages=[{}], final_len={}",
                    params.num_outer_tags(),
                    params.outer_fold_tags(),
                    budget.outer.list_bound(),
                    stages_desc.join(", "),
                    1usize << rem_log
                ),
            }
        }
        Err(reason) => PcsSecurityAudit {
            scheme: scheme.id().to_string(),
            display_name: scheme.display_name().to_string(),
            hash: cfg.hash.as_str().to_string(),
            log_n,
            available: false,
            na_reason: Some(reason),
            code_rate: rate.to_string(),
            rows: 0,
            cols: 0,
            codeword_cols: 0,
            pow_bits: 0,
            target_bits: cfg.target_security_bits,
            achieved_rbr_bits: 0.0,
            setup_failure_bits: None,
            commit_ood_bits: None,
            commit_binding_list_size: "N/A".to_string(),
            soundness_regime: "Strict integer Johnson".to_string(),
            query_counts: vec![],
            notes: String::new(),
        },
    }
}

impl CastorAdapterPcs {
    pub fn try_new(
        log_n: usize,
        log_inv_rate: usize,
        cfg: PcsBackendConfig,
    ) -> Result<Self, PcsSecurityAudit> {
        let audit = audit_castor(log_n, log_inv_rate, cfg);
        if !audit.available {
            return Err(audit);
        }
        let (params, inner_sched, _budget) = build_castor_config(log_n, log_inv_rate, cfg).unwrap();
        let scheme = if log_inv_rate == 1 {
            PcsScheme::CastorHalf
        } else {
            PcsScheme::CastorQuarter
        };
        let mut rng =
            StdRng::seed_from_u64(cfg.seed ^ (log_n as u64) ^ ((log_inv_rate as u64) << 16));
        let inner = match cfg.hash {
            HashChoice::Blake3 => {
                let prover = CastorPcs::<Blake3Hash>::setup(params, inner_sched, &mut rng).unwrap();
                let verifier = prover.verifier();
                CastorInner::Blake3 { prover, verifier }
            }
            HashChoice::Sha256 => {
                let prover = CastorPcs::<Sha256Hash>::setup(params, inner_sched, &mut rng).unwrap();
                let verifier = prover.verifier();
                CastorInner::Sha256 { prover, verifier }
            }
        };
        Ok(Self {
            scheme,
            log_n,
            cfg,
            audit,
            inner,
        })
    }
}

fn new_transcript<H: HashSpec>(prefix: &[u8]) -> Transcript<H> {
    let mut tr = Transcript::<H>::new(b"castor-bench-pcs-v1");
    if !prefix.is_empty() {
        tr.absorb(b"prefix-transcript", prefix);
    }
    tr
}

fn commit_typed<H: HashSpec>(
    prover: &CastorPcs<H>,
    witness: Vec<Poly128>,
    wrap: impl FnOnce(CastorCommitment, CommitmentData<H>) -> CastorCommittedInner,
) -> Result<(CommittedHandle, f64, Option<(f64, f64)>), String> {
    let t0 = Instant::now();
    let (cm, data, timings) = prover
        .commit_with_timings(witness)
        .map_err(|e| format!("Castor commit failed: {e}"))?;
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    let cm_bytes = cm.size_bytes();
    let cm_digest = H::hash_bytes(&cm.to_bytes());
    let cm_ell0 = data.ell_0();
    Ok((
        CommittedHandle {
            inner: Box::new(wrap(cm, data)),
            cm_bytes,
            cm_digest,
            cm_ell0,
        },
        ms,
        Some((
            timings.encode_and_merkle.as_secs_f64() * 1e3,
            timings.outer_tags.as_secs_f64() * 1e3,
        )),
    ))
}

impl DensePcs for CastorAdapterPcs {
    fn scheme(&self) -> PcsScheme {
        self.scheme
    }

    fn log_n(&self) -> usize {
        self.log_n
    }

    fn audit(&self) -> PcsSecurityAudit {
        self.audit.clone()
    }

    fn commit(
        &self,
        evals: &[Poly128],
        _prepared: &PreparedWitness,
    ) -> Result<(CommittedHandle, f64, Option<(f64, f64)>), String> {
        let _ = self.cfg;
        // Clone witness outside timed `commit` (a single-use prover transfers Vec ownership in O(1)).
        let witness_owned = evals.to_vec();
        match &self.inner {
            CastorInner::Blake3 { prover, .. } => {
                commit_typed(prover, witness_owned, CastorCommittedInner::Blake3)
            }
            CastorInner::Sha256 { prover, .. } => {
                commit_typed(prover, witness_owned, CastorCommittedInner::Sha256)
            }
        }
    }

    fn eval(
        &self,
        committed: &CommittedHandle,
        _evals: &[Poly128],
        _prepared: &PreparedWitness,
        point: &[Poly128],
        prefix_transcript: &[u8],
    ) -> Result<(Poly128, PcsProofBlob, f64, Option<CastorInternalBreakdown>), String> {
        let c = committed
            .inner
            .downcast_ref::<CastorCommittedInner>()
            .ok_or("Castor handle type mismatch")?;
        let t0 = Instant::now();
        let (value, proof, timings) = match (&self.inner, c) {
            (CastorInner::Blake3 { prover, .. }, CastorCommittedInner::Blake3(_, data)) => {
                let mut tr = new_transcript::<Blake3Hash>(prefix_transcript);
                prover
                    .eval(data, point, &mut tr)
                    .map_err(|e| format!("Castor eval failed: {e}"))?
            }
            (CastorInner::Sha256 { prover, .. }, CastorCommittedInner::Sha256(_, data)) => {
                let mut tr = new_transcript::<Sha256Hash>(prefix_transcript);
                prover
                    .eval(data, point, &mut tr)
                    .map_err(|e| format!("Castor eval failed: {e}"))?
            }
            _ => return Err("Castor hash mismatch".to_string()),
        };
        let eval_ms = t0.elapsed().as_secs_f64() * 1e3;
        let sz = proof.size();
        let pi_bytes = sz.total_bytes();
        // Manuscript §7.2: outer row-folding & code-switching breakdown includes the Stage-1 static
        // multiplier table openings (`stage0_param_opening`); the inner folding IOPP bucket holds
        // the dynamic RS spectrum commitment, pre-locks, and all dynamic inner folding/openings.
        let static_param_open_bytes = proof.inner.stage0_param_opening.values_bytes()
            + proof.inner.stage0_param_opening.authentication_bytes();
        let inner_pi_bytes = (sz.inner_opening + sz.spectrum_root + sz.inner_prelocks)
            .saturating_sub(static_param_open_bytes);
        let outer_pi_bytes = pi_bytes.saturating_sub(inner_pi_bytes);
        let eval_row_folds_ms = timings.outer_row_folds.as_secs_f64() * 1e3;
        let eval_fft_ms = timings.forward_fft.as_secs_f64() * 1e3;
        let eval_spec_commit_ms = timings.spectrum_commit.as_secs_f64() * 1e3;
        let eval_cubic_ms = timings.sumcheck.as_secs_f64() * 1e3;
        let eval_inner_ms = timings.inner_opening.as_secs_f64() * 1e3;
        let eval_other_ms = (eval_ms
            - (eval_row_folds_ms
                + eval_fft_ms
                + eval_spec_commit_ms
                + eval_cubic_ms
                + eval_inner_ms))
            .max(0.0);
        let breakdown = CastorInternalBreakdown {
            commit_encode_merkle_ms: 0.0,
            commit_outer_tags_ms: 0.0,
            eval_row_folds_ms,
            eval_fft_ms,
            eval_spec_commit_ms,
            eval_cubic_ms,
            eval_inner_ms,
            eval_other_ms,
            pi_outer_bytes: outer_pi_bytes,
            pi_inner_bytes: inner_pi_bytes,
        };
        Ok((
            value,
            PcsProofBlob {
                inner: Box::new(proof),
                pi_bytes,
            },
            eval_ms,
            Some(breakdown),
        ))
    }

    fn verify(
        &self,
        committed: &CommittedHandle,
        point: &[Poly128],
        value: Poly128,
        proof: &PcsProofBlob,
        prefix_transcript: &[u8],
    ) -> Result<f64, String> {
        let c = committed
            .inner
            .downcast_ref::<CastorCommittedInner>()
            .ok_or("Castor handle type mismatch")?;
        let p = proof
            .inner
            .downcast_ref::<CastorProof>()
            .ok_or("Castor proof type mismatch")?;
        let t0 = Instant::now();
        match (&self.inner, c) {
            (CastorInner::Blake3 { verifier, .. }, CastorCommittedInner::Blake3(cm, _)) => {
                let mut tr = new_transcript::<Blake3Hash>(prefix_transcript);
                verifier
                    .verify(cm, point, value, p, &mut tr)
                    .map_err(|e| format!("Castor verify failed: {e}"))?;
            }
            (CastorInner::Sha256 { verifier, .. }, CastorCommittedInner::Sha256(cm, _)) => {
                let mut tr = new_transcript::<Sha256Hash>(prefix_transcript);
                verifier
                    .verify(cm, point, value, p, &mut tr)
                    .map_err(|e| format!("Castor verify failed: {e}"))?;
            }
            _ => return Err("Castor hash mismatch".to_string()),
        }
        Ok(t0.elapsed().as_secs_f64() * 1e3)
    }
}
