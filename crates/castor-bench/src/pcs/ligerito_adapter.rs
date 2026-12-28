//! Ligerito `[NA25]` dense `GF(2^128)` multilinear PCS adapter wrapping `succinctlabs/flock`
//! (`LigeritoProfile::Fast100`: 100-bit pure RBR, 0-bit PoW, Johnson + OOD, pluggable BLAKE3/SHA-256).

use std::time::Instant;

use castor::{
    algebra::fields::Poly128,
    hash::{Blake3Hash, HashSpec, Sha256Hash},
};
use flock_core::{
    merkle::cap_layer,
    pcs::{
        BatchOpeningProofLigerito, Commitment, DirectEqInd, LOG_PACKING, OpeningGrinding,
        PackedDirectClaim, PackedDirectClaimRef, PcsParams, ProverData, commit as flock_commit,
        ligerito::{LigeritoProfile, LigeritoSecurityConfig, ProverConfig, VerifierConfig},
        open_batch_mixed_ligerito_with_precomputed_s_hat_v_and_grinding,
        verify_opening_batch_ligerito_mixed_with_grinding,
    },
    zerocheck::PaddingSpec,
};
use flock_field::F128;
use flock_transcript::challenger::{Challenger, FsChallenger};

use crate::{
    common::{HashChoice, evaluate_multilinear_lsb, poly128_slice_as_f128, poly128_to_f128},
    pcs::{
        CastorInternalBreakdown, CommittedHandle, DensePcs, PcsBackendConfig, PcsProofBlob,
        PcsScheme, PcsSecurityAudit, PreparedWitness,
    },
};

struct LigeritoCommitted {
    commitment: Commitment,
    prover_data: ProverData,
}

pub struct LigeritoPcs {
    log_n: usize,
    cfg: PcsBackendConfig,
    pcs_params: PcsParams,
    prover_cfg: ProverConfig,
    verifier_cfg: VerifierConfig,
    audit: PcsSecurityAudit,
}

fn derive_ligerito_fast100(
    log_n: usize,
    cfg: PcsBackendConfig,
) -> Result<
    (
        PcsParams,
        ProverConfig,
        VerifierConfig,
        LigeritoSecurityConfig,
    ),
    String,
> {
    if cfg.target_security_bits != 100 {
        return Err(format!(
            "Ligerito Fast100 targets 100-bit pure RBR (requested {})",
            cfg.target_security_bits
        ));
    }
    let m_flock = log_n + LOG_PACKING;
    let sec = LigeritoSecurityConfig::derive_profile(m_flock, LigeritoProfile::Fast100)?;
    sec.validate()?;
    let (mut pv, mut vc) = sec.to_prover_verifier_configs()?;
    let hash_kind = cfg.hash.to_flock();
    pv.merkle_hash = hash_kind;
    vc.merkle_hash = hash_kind;
    let pcs_params = PcsParams {
        m: m_flock,
        log_inv_rate: pv.log_inv_rates[0],
        log_batch_size: pv.initial_k,
        profile: LigeritoProfile::Fast100,
        num_lanes: None,
        merkle_hash: hash_kind,
    };
    Ok((pcs_params, pv, vc, sec))
}

pub fn audit_ligerito(log_n: usize, cfg: PcsBackendConfig) -> PcsSecurityAudit {
    match derive_ligerito_fast100(log_n, cfg) {
        Ok((pcs_params, pv, _vc, sec)) => {
            let achieved = sec.target_security_bits as f64;
            let rates: Vec<String> = pv
                .log_inv_rates
                .iter()
                .map(|r| format!("1/{}", 1usize << r))
                .collect();
            PcsSecurityAudit {
                scheme: PcsScheme::Ligerito.id().to_string(),
                display_name: PcsScheme::Ligerito.display_name().to_string(),
                hash: cfg.hash.as_str().to_string(),
                log_n,
                available: true,
                na_reason: None,
                code_rate: format!(
                    "1/{} (ladder: {})",
                    1usize << pv.log_inv_rates[0],
                    rates.join("->")
                ),
                rows: 1usize << pv.initial_k,
                cols: 1usize << pv.initial_log_msg_cols,
                codeword_cols: pcs_params.n_positions(),
                pow_bits: pv.grinding_bits.iter().copied().max().unwrap_or(0),
                target_bits: cfg.target_security_bits,
                achieved_rbr_bits: achieved,
                setup_failure_bits: None,
                commit_ood_bits: None,
                commit_binding_list_size: "Johnson list (L0 OOD=0; recursive OOD=2)".to_string(),
                soundness_regime: "Johnson list decoding + OOD (flock Fast100, F256 fold)"
                    .to_string(),
                query_counts: pv.queries.clone(),
                notes: format!(
                    "m_flock={}, initial_k={}, recursive_ks={:?}, cap_depth={}, levels={}",
                    pcs_params.m,
                    pv.initial_k,
                    pv.recursive_ks,
                    pv.level_zero_cap_depth(),
                    pv.log_inv_rates.len()
                ),
            }
        }
        Err(reason) => PcsSecurityAudit {
            scheme: PcsScheme::Ligerito.id().to_string(),
            display_name: PcsScheme::Ligerito.display_name().to_string(),
            hash: cfg.hash.as_str().to_string(),
            log_n,
            available: false,
            na_reason: Some(reason),
            code_rate: "1/2".to_string(),
            rows: 0,
            cols: 0,
            codeword_cols: 0,
            pow_bits: 0,
            target_bits: cfg.target_security_bits,
            achieved_rbr_bits: 0.0,
            setup_failure_bits: None,
            commit_ood_bits: None,
            commit_binding_list_size: "N/A".to_string(),
            soundness_regime: "Johnson + OOD (flock Fast100)".to_string(),
            query_counts: vec![],
            notes: String::new(),
        },
    }
}

impl LigeritoPcs {
    pub fn try_new(log_n: usize, cfg: PcsBackendConfig) -> Result<Self, PcsSecurityAudit> {
        let audit = audit_ligerito(log_n, cfg);
        if !audit.available {
            return Err(audit);
        }
        let (pcs_params, prover_cfg, verifier_cfg, _sec) =
            derive_ligerito_fast100(log_n, cfg).unwrap();
        Ok(Self {
            log_n,
            cfg,
            pcs_params,
            prover_cfg,
            verifier_cfg,
            audit,
        })
    }

    fn new_challenger(&self, prefix_transcript: &[u8]) -> FsChallenger {
        let mut ch = FsChallenger::with_hash(b"castor-bench-ligerito-v1", self.cfg.hash.to_flock());
        if !prefix_transcript.is_empty() {
            ch.observe_bytes(prefix_transcript);
        }
        ch
    }
}

impl DensePcs for LigeritoPcs {
    fn scheme(&self) -> PcsScheme {
        PcsScheme::Ligerito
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
        let z_f128 = poly128_slice_as_f128(evals);
        let t0 = Instant::now();
        let (mut commitment, prover_data) = flock_commit(z_f128, &self.pcs_params);
        // Ensure cap depth matches our dynamically derived Fast100 config (needed when m_flock > 35
        // where `EMBEDDED_CONFIGS` does not carry a static entry and `flock_commit` falls back).
        let want_cap_depth = self.prover_cfg.level_zero_cap_depth();
        if commitment.cap.len() != (1usize << want_cap_depth) {
            commitment.cap = cap_layer(
                &prover_data.merkle_tree,
                self.pcs_params.n_leaves(),
                want_cap_depth,
            )
            .to_vec();
        }
        let commit_ms = t0.elapsed().as_secs_f64() * 1e3;
        let cm_bytes = commitment.cap.len() * 32;
        let mut cap_bytes = Vec::with_capacity(cm_bytes);
        for node in &commitment.cap {
            cap_bytes.extend_from_slice(node);
        }
        let cm_digest = match self.cfg.hash {
            HashChoice::Blake3 => Blake3Hash::hash_bytes(&cap_bytes),
            HashChoice::Sha256 => Sha256Hash::hash_bytes(&cap_bytes),
        };
        Ok((
            CommittedHandle {
                inner: Box::new(LigeritoCommitted {
                    commitment,
                    prover_data,
                }),
                cm_bytes,
                cm_digest,
                cm_ell0: [0u8; 32],
            },
            commit_ms,
            None,
        ))
    }

    fn eval(
        &self,
        committed: &CommittedHandle,
        evals: &[Poly128],
        _prepared: &PreparedWitness,
        point: &[Poly128],
        prefix_transcript: &[u8],
    ) -> Result<(Poly128, PcsProofBlob, f64, Option<CastorInternalBreakdown>), String> {
        let c = committed
            .inner
            .downcast_ref::<LigeritoCommitted>()
            .ok_or("Ligerito committed handle type mismatch")?;
        let point_f128: Vec<F128> = point.iter().copied().map(poly128_to_f128).collect();
        let value = evaluate_multilinear_lsb(evals, point);
        let val_f128 = poly128_to_f128(value);
        // `open_batch_mixed_ligerito...` takes `Vec<F128>` by value; clone outside or inside?
        // Wait: to keep the witness slice reusable across multiple timed iterations without charging
        // a spurious full-witness memcpy in `bench_pcs_suite`, prepare the owned Vec right before
        // starting the eval timer (the prover in a real single-use call moves ownership in O(1)).
        let z_owned: Vec<F128> = poly128_slice_as_f128(evals).to_vec();

        let t0 = Instant::now();
        let mut ch = self.new_challenger(prefix_transcript);
        ch.observe_bytes(c.commitment.cap.as_flattened());
        let pd = PackedDirectClaim {
            point: point_f128,
            value: val_f128,
            eq_ind: DirectEqInd::EqPoint(point.iter().copied().map(poly128_to_f128).collect()),
        };
        let padding = PaddingSpec::dense(self.pcs_params.m);
        let proof = open_batch_mixed_ligerito_with_precomputed_s_hat_v_and_grinding(
            z_owned,
            &c.prover_data,
            &c.commitment,
            &[],
            &[],
            &[pd],
            &padding,
            &self.prover_cfg,
            OpeningGrinding::disabled(),
            &mut ch,
        );
        let eval_ms = t0.elapsed().as_secs_f64() * 1e3;
        // Strictly exclude initial commitment cap (`|cm|`) from opening proof size `|pi|` (§7.1).
        let cap_bytes = proof.ligerito.initial_cap.len() * 32;
        let pi_bytes = proof.ligerito.size_bytes().saturating_sub(cap_bytes);
        Ok((
            value,
            PcsProofBlob {
                inner: Box::new(proof),
                pi_bytes,
            },
            eval_ms,
            None,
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
            .downcast_ref::<LigeritoCommitted>()
            .ok_or("Ligerito committed handle type mismatch")?;
        let p = proof
            .inner
            .downcast_ref::<BatchOpeningProofLigerito>()
            .ok_or("Ligerito proof type mismatch")?;
        let point_f128: Vec<F128> = point.iter().copied().map(poly128_to_f128).collect();
        let val_f128 = poly128_to_f128(value);

        let t0 = Instant::now();
        let mut ch = self.new_challenger(prefix_transcript);
        ch.observe_bytes(c.commitment.cap.as_flattened());
        let pd_ref = PackedDirectClaimRef {
            point: &point_f128,
            value: val_f128,
        };
        verify_opening_batch_ligerito_mixed_with_grinding(
            &c.commitment,
            &[],
            &[],
            &[],
            &[pd_ref],
            p,
            &self.verifier_cfg,
            OpeningGrinding::disabled(),
            &mut ch,
        )
        .map_err(|e| format!("Ligerito verify failed: {e:?}"))?;
        Ok(t0.elapsed().as_secs_f64() * 1e3)
    }
}
