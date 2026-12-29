//! Unified dense `GF(2^128)` multilinear PCS adapters for comparative PCS and SNARK benchmarks.
//!
//! Backends (all normalized to `target_security_bits = 100`, `0`-bit PoW, configurable 256-bit
//! hash `BLAKE3` / `SHA-256`, standard LSB-first hypercube evaluation order):
//! 1. `Binius` (`[DP25]`, square-root additive RS, optimal rectangular aspect ratio)
//! 2. `Blaze` (`[BCF+25]`, RAA code-switching + sumchecks + product-GKR + binary BaseFold, `N >= 2^25`)
//! 3. `Ligerito` (`[NA25]`, `succinctlabs/flock` `LigeritoProfile::Fast100`, 0-bit PoW)
//! 4. `FRI-Binius` (`[DP24b]`, `IrreducibleOSS/binius64` BaseFold + FRI over `Ghash128b`, 0-bit PoW)
//! 5. `Castor (rho=1/2)` (outer binary QA code + rate-reducing inner RS-BEEP IOPP)
//! 6. `Castor (rho=1/4)` (outer binary QA code + rate-reducing inner RS-BEEP IOPP)

pub mod binius_sqrt;
pub mod blaze;
pub mod castor_adapter;
pub mod fri_binius_adapter;
pub mod ligerito_adapter;

use std::any::Any;

use castor::{InnerSchedulePreset, algebra::fields::Poly128};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};

use crate::common::HashChoice;

/// All six dense multilinear PCS configurations supported by the benchmark suite.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PcsScheme {
    Binius,
    Blaze,
    Ligerito,
    FriBinius,
    CastorHalf,
    CastorQuarter,
}

impl PcsScheme {
    pub const ALL: [Self; 6] = [
        Self::Binius,
        Self::Blaze,
        Self::Ligerito,
        Self::FriBinius,
        Self::CastorHalf,
        Self::CastorQuarter,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Self::Binius => "binius",
            Self::Blaze => "blaze",
            Self::Ligerito => "ligerito",
            Self::FriBinius => "fri-binius",
            Self::CastorHalf => "castor-half",
            Self::CastorQuarter => "castor-quarter",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::Binius => "Binius [DP25]",
            Self::Blaze => "Blaze [BCF+25]",
            Self::Ligerito => "Ligerito [NA25]",
            Self::FriBinius => "FRI-Binius [DP24]",
            Self::CastorHalf => "Castor (rho=1/2)",
            Self::CastorQuarter => "Castor (rho=1/4)",
        }
    }

    pub fn parse_id(s: &str) -> Result<Self, String> {
        match s.trim() {
            "binius" => Ok(Self::Binius),
            "blaze" => Ok(Self::Blaze),
            "ligerito" => Ok(Self::Ligerito),
            "fri-binius" => Ok(Self::FriBinius),
            "castor-half" => Ok(Self::CastorHalf),
            "castor-quarter" => Ok(Self::CastorQuarter),
            other => Err(format!("unknown PCS scheme '{other}'")),
        }
    }

    pub fn parse_list(s: &str) -> Vec<Self> {
        if s.trim().eq_ignore_ascii_case("all") {
            return Self::ALL.to_vec();
        }
        s.split(',')
            .filter(|x| !x.trim().is_empty())
            .map(|x| Self::parse_id(x).unwrap())
            .collect()
    }
}

/// Shared benchmark configuration for instantiating any dense PCS backend.
#[derive(Clone, Copy, Debug)]
pub struct PcsBackendConfig {
    pub hash: HashChoice,
    pub schedule: InnerSchedulePreset,
    pub target_security_bits: usize,
    pub castor_log_rows: usize,
    pub seed: u64,
}

impl Default for PcsBackendConfig {
    fn default() -> Self {
        Self {
            hash: HashChoice::Blake3,
            schedule: InnerSchedulePreset::Balanced,
            target_security_bits: 100,
            castor_log_rows: 5,
            seed: 20261119,
        }
    }
}

/// Concrete per-scale security & parameter audit metadata exported by `dump_security_audit`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PcsSecurityAudit {
    pub scheme: String,
    pub display_name: String,
    pub hash: String,
    pub log_n: usize,
    pub available: bool,
    pub na_reason: Option<String>,
    pub code_rate: String,
    pub rows: usize,
    pub cols: usize,
    pub codeword_cols: usize,
    pub pow_bits: usize,
    pub target_bits: usize,
    pub achieved_rbr_bits: f64,
    pub setup_failure_bits: Option<f64>,
    pub commit_ood_bits: Option<f64>,
    pub commit_binding_list_size: String,
    pub soundness_regime: String,
    pub query_counts: Vec<usize>,
    pub notes: String,
}

/// Castor-only internal timing and proof-size breakdown.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CastorInternalBreakdown {
    pub commit_encode_merkle_ms: f64,
    pub commit_outer_tags_ms: f64,
    pub eval_row_folds_ms: f64,
    pub eval_fft_ms: f64,
    pub eval_spec_commit_ms: f64,
    pub eval_cubic_ms: f64,
    pub eval_inner_ms: f64,
    pub eval_other_ms: f64,
    pub pi_outer_bytes: usize,
    pub pi_inner_bytes: usize,
}

/// Opaque backend-specific prepared witness (no-op for `Poly128`-native backends; holds the
/// `OptimalPackedB128` packing for `FRI-Binius` so layout conversion is not charged
/// to `FRI-Binius`'s timed `Commit`).
pub struct PreparedWitness {
    pub inner: Box<dyn Any + Send + Sync>,
}

/// Opaque backend-specific commitment + prover state returned by `commit`.
pub struct CommittedHandle {
    pub inner: Box<dyn Any + Send + Sync>,
    pub cm_bytes: usize,
    /// 256-bit cryptographic digest of the public commitment (`rt`, cap, or `(rt, U)`),
    /// bound into outer SNARK Fiat-Shamir transcripts before PIOP challenges are sampled.
    pub cm_digest: [u8; 32],
    /// Commit-phase chained OOD transcript digest `ell_0` (Castor); `[0u8; 32]` for
    /// baselines without a commit-phase OOD digest.
    pub cm_ell0: [u8; 32],
}

/// Opaque backend-specific opening proof returned by `eval`.
pub struct PcsProofBlob {
    pub inner: Box<dyn Any + Send + Sync>,
    /// Opening proof size `|pi|` strictly excluding the public commitment `|cm|`.
    pub pi_bytes: usize,
}

/// Unified dense `GF(2^128)` multilinear PCS trait shared across PCS and SNARK benchmarks.
pub trait DensePcs: Send + Sync {
    fn scheme(&self) -> PcsScheme;
    fn log_n(&self) -> usize;
    fn audit(&self) -> PcsSecurityAudit;

    /// Prepare witness representation outside timed `commit` (no-op except `FRI-Binius` basis iso).
    fn prepare_witness(&self, evals: &[Poly128]) -> PreparedWitness {
        let _ = evals;
        PreparedWitness {
            inner: Box::new(()),
        }
    }

    /// Whether this backend exclusively reads its witness from [`PreparedWitness`] during
    /// `commit`/`eval`, allowing benchmark harnesses to drop the raw `Poly128` vector right after
    /// `prepare_witness` instead of holding two full witness copies in RSS.
    fn uses_prepared_witness_only(&self) -> bool {
        false
    }

    /// Commit to the dense polynomial `evals[0..2^m]` (LSB-first `Poly128`).
    /// Returns `(handle, commit_ms, optional_encode_merkle_ms, optional_outer_tags_ms)`.
    fn commit(
        &self,
        evals: &[Poly128],
        prepared: &PreparedWitness,
    ) -> Result<(CommittedHandle, f64, Option<(f64, f64)>), String>;

    /// Evaluate and prove `g(point) = value` binding `prefix_transcript` into Fiat-Shamir.
    /// Returns `(value, proof_blob, eval_ms, optional_castor_breakdown)`.
    fn eval(
        &self,
        committed: &CommittedHandle,
        evals: &[Poly128],
        prepared: &PreparedWitness,
        point: &[Poly128],
        prefix_transcript: &[u8],
    ) -> Result<(Poly128, PcsProofBlob, f64, Option<CastorInternalBreakdown>), String>;

    /// Verify opening proof for `g(point) = value` binding `prefix_transcript`.
    /// Returns `verify_ms`.
    fn verify(
        &self,
        committed: &CommittedHandle,
        point: &[Poly128],
        value: Poly128,
        proof: &PcsProofBlob,
        prefix_transcript: &[u8],
    ) -> Result<f64, String>;
}

/// Instantiate a dense PCS backend for `(scheme, log_n, config)`.
/// Returns `Ok(Err(audit))` cleanly when the backend is `N/A` at this scale (e.g., `Blaze` for
/// `log_n < 25` due to short-code RAA distance certification).
pub fn build_pcs(
    scheme: PcsScheme,
    log_n: usize,
    cfg: PcsBackendConfig,
) -> Result<Box<dyn DensePcs>, PcsSecurityAudit> {
    match scheme {
        PcsScheme::Binius => Ok(Box::new(binius_sqrt::BiniusSqrtPcs::new(log_n, cfg))),
        PcsScheme::Blaze => {
            blaze::BlazePcs::try_new(log_n, cfg).map(|p| Box::new(p) as Box<dyn DensePcs>)
        }
        PcsScheme::Ligerito => ligerito_adapter::LigeritoPcs::try_new(log_n, cfg)
            .map(|p| Box::new(p) as Box<dyn DensePcs>),
        PcsScheme::FriBinius => fri_binius_adapter::FriBiniusPcs::try_new(log_n, cfg)
            .map(|p| Box::new(p) as Box<dyn DensePcs>),
        PcsScheme::CastorHalf => castor_adapter::CastorAdapterPcs::try_new(log_n, 1, cfg)
            .map(|p| Box::new(p) as Box<dyn DensePcs>),
        PcsScheme::CastorQuarter => castor_adapter::CastorAdapterPcs::try_new(log_n, 2, cfg)
            .map(|p| Box::new(p) as Box<dyn DensePcs>),
    }
}

/// Query security audit metadata for `(scheme, log_n, cfg)` without running heavy setup tables
/// where avoidable.
pub fn audit_pcs(scheme: PcsScheme, log_n: usize, cfg: PcsBackendConfig) -> PcsSecurityAudit {
    match scheme {
        PcsScheme::Binius => binius_sqrt::audit_binius_sqrt(log_n, cfg),
        PcsScheme::Blaze => blaze::audit_blaze(log_n, cfg),
        PcsScheme::Ligerito => ligerito_adapter::audit_ligerito(log_n, cfg),
        PcsScheme::FriBinius => fri_binius_adapter::audit_fri_binius(log_n, cfg),
        PcsScheme::CastorHalf => castor_adapter::audit_castor(log_n, 1, cfg),
        PcsScheme::CastorQuarter => castor_adapter::audit_castor(log_n, 2, cfg),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::{evaluate_multilinear_lsb, random_point, random_poly128_vec};

    #[test]
    fn all_six_pcs_backends_agree_and_reject_tampering_for_blake3_and_sha256() {
        // log_n = 16 gives m_flock = 23 (valid for Ligerito Fast100, Castor, Binius, FRI-Binius);
        // Blaze is tested via `new_unchecked_for_test` here and its `N >= 2^25` guard is asserted separately.
        let log_n = 16usize;
        let n = 1usize << log_n;
        let evals = random_poly128_vec(n, 0x1111_2222);
        let point = random_point(log_n, 0x3333_4444);
        let expected_val = evaluate_multilinear_lsb(&evals, &point);
        let prefix = b"flock-ring-switch-digest-test";

        for hash in [HashChoice::Blake3, HashChoice::Sha256] {
            let cfg = PcsBackendConfig {
                hash,
                schedule: InnerSchedulePreset::Balanced,
                target_security_bits: 100,
                castor_log_rows: 5,
                seed: 20261119,
            };

            // Verify Blaze enforces N >= 2^25 guard.
            let blaze_na = build_pcs(PcsScheme::Blaze, 24, cfg);
            assert!(blaze_na.is_err(), "Blaze must be N/A below 2^25");
            assert!(!blaze_na.err().unwrap().available);

            let backends: Vec<Box<dyn DensePcs>> = vec![
                build_pcs(PcsScheme::Binius, log_n, cfg).expect("Binius init"),
                Box::new(blaze::BlazePcs::new_unchecked_for_test(log_n, cfg)),
                build_pcs(PcsScheme::Ligerito, log_n, cfg).expect("Ligerito init"),
                build_pcs(PcsScheme::FriBinius, log_n, cfg).expect("FRI-Binius init"),
                build_pcs(PcsScheme::CastorHalf, log_n, cfg).expect("Castor half init"),
                build_pcs(PcsScheme::CastorQuarter, log_n, cfg).expect("Castor quarter init"),
            ];

            for pcs in backends {
                let name = format!("{:?}/{:?}", pcs.scheme(), hash);
                let prep = pcs.prepare_witness(&evals);
                let (cm, _cms, _) = pcs.commit(&evals, &prep).expect(&name);
                let (val, proof, _ems, _) =
                    pcs.eval(&cm, &evals, &prep, &point, prefix).expect(&name);
                assert_eq!(val, expected_val, "evaluation mismatch for {name}");
                assert!(proof.pi_bytes > 0, "empty proof for {name}");

                // Honest verify passes.
                pcs.verify(&cm, &point, val, &proof, prefix)
                    .unwrap_or_else(|e| panic!("honest verify failed for {name}: {e}"));

                // Wrong evaluation value must reject.
                assert!(
                    pcs.verify(&cm, &point, val + Poly128::ONE, &proof, prefix)
                        .is_err(),
                    "wrong value accepted by {name}"
                );

                // Wrong prefix transcript must reject.
                assert!(
                    pcs.verify(&cm, &point, val, &proof, b"tampered-prefix")
                        .is_err(),
                    "wrong prefix accepted by {name}"
                );
            }
        }
    }
}
