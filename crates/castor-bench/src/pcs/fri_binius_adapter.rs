//! FRI-Binius `[DP24b]` dense `GF(2^128)` multilinear PCS adapter wrapping `IrreducibleOSS/binius64`
//! (`binius_iop::basefold` + `binius_iop_prover::fri` over `Ghash128b`, bit-for-bit identical to
//! `castor::Poly128`, 100-bit pure RBR, 0-bit PoW, pluggable `BLAKE3` / `SHA-256` Merkle tree &
//! Fiat-Shamir).

use std::time::Instant;

use binius_alloc::GlobalAllocator;
use binius_field::arch::OptimalPackedB128;
use binius_field::{Ghash128b, PackedField};
use binius_hash::{Blake3HashSuite, HashSuite, Sha256HashSuite};
use binius_hash_prover::{BinaryMerkleTree, ParallelHashSuite};
use binius_iop::basefold::verify_sumcheck_basefold;
use binius_iop::channel::OracleSpec;
use binius_iop::fri::{FRIParams, calculate_n_test_queries};
use binius_iop::merkle_channel::{TranscriptMerkleCommitment, VerifierMerkleTranscriptChannel};
use binius_iop::merkle_tree::{BinaryMerkleTreeScheme, Commitment};
use binius_iop_prover::basefold::index_rounds::IndexNode;
use binius_iop_prover::basefold::prove_sumcheck_basefold;
use binius_iop_prover::fri::{self, FRIFoldProver};
use binius_iop_prover::merkle_channel::{ProverMerkleCommitment, ProverMerkleTranscriptChannel};
use binius_iop_prover::merkle_tree::MerkleTreeProver;
use binius_iop_prover::merkle_tree::prover::BinaryMerkleTreeProver;
use binius_math::FieldBuffer;
use binius_math::multilinear::eq::{eq_ind, eq_ind_partial_eval};
use binius_math::ntt::NeighborsLastMultiThread;
use binius_math::ntt::domain_context::GaoMateerPreExpanded;
use binius_transcript::fiat_shamir::HasherChallenger;
use binius_transcript::{ProverTranscript, VerifierTranscript};
use castor::field::Poly128;
use rayon::prelude::*;

use crate::common::{HashChoice, evaluate_multilinear_lsb, poly128_to_ghash};
use crate::pcs::{
    CastorInternalBreakdown, CommittedHandle, DensePcs, PcsBackendConfig, PcsProofBlob, PcsScheme,
    PcsSecurityAudit, PreparedWitness,
};

const FRI_LOG_INV_RATE: usize = 1; // rate 1/2 (standard FRI-Binius configuration)

type BiniusP = OptimalPackedB128;

// Helper type alias so we don't need to depend directly on `digest` 0.11 in castor-bench.
mod digest_alias {
    use binius_iop::merkle_tree::{BinaryMerkleTreeScheme, MerkleTreeScheme};

    pub type SuiteDigest<H> =
        <BinaryMerkleTreeScheme<binius_field::Ghash128b, H> as MerkleTreeScheme<
            binius_field::Ghash128b,
        >>::Digest;
}
use digest_alias::SuiteDigest;

struct PreparedBiniusWitness {
    message: FieldBuffer<BiniusP, Vec<BiniusP>>,
}

enum FriCommittedInner {
    Blake3 {
        codeword: FieldBuffer<BiniusP, Vec<BiniusP>>,
        commitment: Commitment<SuiteDigest<Blake3HashSuite>>,
        tree: BinaryMerkleTree<SuiteDigest<Blake3HashSuite>, GlobalAllocator>,
        log_leaf_len: usize,
    },
    Sha256 {
        codeword: FieldBuffer<BiniusP, Vec<BiniusP>>,
        commitment: Commitment<SuiteDigest<Sha256HashSuite>>,
        tree: BinaryMerkleTree<SuiteDigest<Sha256HashSuite>, GlobalAllocator>,
        log_leaf_len: usize,
    },
}

pub struct FriBiniusPcs {
    log_n: usize,
    cfg: PcsBackendConfig,
    fri_params: FRIParams<Ghash128b>,
    ntt: NeighborsLastMultiThread<GaoMateerPreExpanded<Ghash128b>>,
    audit: PcsSecurityAudit,
}

fn build_fri_params(
    log_n: usize,
    cfg: PcsBackendConfig,
) -> Result<FRIParams<Ghash128b>, String> {
    if log_n < 2 {
        return Err(format!("FRI-Binius requires log_n >= 2 (got {log_n})"));
    }
    let n_test_queries = calculate_n_test_queries(cfg.target_security_bits, FRI_LOG_INV_RATE);
    let specs = [OracleSpec::new(1usize << log_n)];
    let (fri_params, _est_size) = match cfg.hash {
        HashChoice::Blake3 => {
            let scheme = BinaryMerkleTreeScheme::<Ghash128b, Blake3HashSuite>::new();
            FRIParams::optimal_for_batch(&scheme, &specs, FRI_LOG_INV_RATE, n_test_queries)
        }
        HashChoice::Sha256 => {
            let scheme = BinaryMerkleTreeScheme::<Ghash128b, Sha256HashSuite>::new();
            FRIParams::optimal_for_batch(&scheme, &specs, FRI_LOG_INV_RATE, n_test_queries)
        }
    };
    Ok(fri_params)
}

pub fn audit_fri_binius(log_n: usize, cfg: PcsBackendConfig) -> PcsSecurityAudit {
    match build_fri_params(log_n, cfg) {
        Ok(fp) => {
            let log_batch = fp.input_oracles()[0].log_batch_size();
            let rs_dim = 1usize << fp.rs_code().log_dim();
            let rs_len = 1usize << fp.rs_code().log_len();
            let q = fp.n_test_queries();
            let rate = 2.0f64.powi(-(FRI_LOG_INV_RATE as i32));
            let query_bits = -(q as f64) * (0.5 * (1.0 + rate)).log2();
            PcsSecurityAudit {
                scheme: PcsScheme::FriBinius.id().to_string(),
                display_name: PcsScheme::FriBinius.display_name().to_string(),
                hash: cfg.hash.as_str().to_string(),
                log_n,
                available: true,
                na_reason: None,
                code_rate: format!("1/{}", 1usize << FRI_LOG_INV_RATE),
                rows: 1usize << log_batch,
                cols: rs_dim,
                codeword_cols: rs_len,
                pow_bits: 0,
                target_bits: cfg.target_security_bits,
                achieved_rbr_bits: query_bits,
                setup_failure_bits: None,
                commit_ood_bits: None,
                commit_binding_list_size: "1 (provable UDR FRI)".to_string(),
                soundness_regime:
                    "Provable unique-decoding FRI + BaseFold (binius64 over Ghash128b, 0-bit PoW)"
                        .to_string(),
                query_counts: vec![q],
                notes: format!(
                    "fold_arities={:?}, log_batch_size={}, n_oracles={}, n_final_challenges={}",
                    fp.fold_arities(),
                    log_batch,
                    fp.n_oracles(),
                    fp.n_final_challenges()
                ),
            }
        }
        Err(reason) => PcsSecurityAudit {
            scheme: PcsScheme::FriBinius.id().to_string(),
            display_name: PcsScheme::FriBinius.display_name().to_string(),
            hash: cfg.hash.as_str().to_string(),
            log_n,
            available: false,
            na_reason: Some(reason),
            code_rate: format!("1/{}", 1usize << FRI_LOG_INV_RATE),
            rows: 0,
            cols: 0,
            codeword_cols: 0,
            pow_bits: 0,
            target_bits: cfg.target_security_bits,
            achieved_rbr_bits: 0.0,
            setup_failure_bits: None,
            commit_ood_bits: None,
            commit_binding_list_size: "N/A".to_string(),
            soundness_regime: "Provable UDR FRI + BaseFold".to_string(),
            query_counts: vec![],
            notes: String::new(),
        },
    }
}

impl FriBiniusPcs {
    pub fn try_new(log_n: usize, cfg: PcsBackendConfig) -> Result<Self, PcsSecurityAudit> {
        let audit = audit_fri_binius(log_n, cfg);
        if !audit.available {
            return Err(audit);
        }
        let fri_params = build_fri_params(log_n, cfg).unwrap();
        let domain_context = GaoMateerPreExpanded::generate(fri_params.rs_code().log_len());
        let log_num_shares = rayon::current_num_threads()
            .next_power_of_two()
            .trailing_zeros() as usize;
        let ntt = NeighborsLastMultiThread::new(domain_context, log_num_shares);
        Ok(Self {
            log_n,
            cfg,
            fri_params,
            ntt,
            audit,
        })
    }
}

fn run_basefold_prove<H>(
    fri_params: &FRIParams<Ghash128b>,
    ntt: &NeighborsLastMultiThread<GaoMateerPreExpanded<Ghash128b>>,
    codeword: &FieldBuffer<BiniusP, Vec<BiniusP>>,
    commitment: &Commitment<SuiteDigest<H>>,
    tree_clone: BinaryMerkleTree<SuiteDigest<H>, GlobalAllocator>,
    log_leaf_len: usize,
    msg_clone: FieldBuffer<BiniusP, Vec<BiniusP>>,
    point_g: &[Ghash128b],
    value_g: Ghash128b,
    log_n: usize,
    prefix_transcript: &[u8],
) -> Vec<u8>
where
    H: ParallelHashSuite,
    H::LeafHash: Default,
    SuiteDigest<H>: binius_utils::SerializeBytes,
{
    let mut transcript = ProverTranscript::<HasherChallenger<H::LeafHash>>::default();
    if !prefix_transcript.is_empty() {
        transcript.observe().write_bytes(prefix_transcript);
    }
    transcript.observe().write(&commitment.root);
    transcript.observe().write_scalar_slice(point_g);
    transcript.observe().write_scalar(value_g);

    let mut channel =
        ProverMerkleTranscriptChannel::<_, HasherChallenger<H::LeafHash>, Ghash128b, H>::new(
            &mut transcript,
        );
    let transparent = eq_ind_partial_eval::<BiniusP>(point_g);
    let fri_folder = FRIFoldProver::new(
        fri_params,
        ntt,
        codeword.as_view(),
        ProverMerkleCommitment::new(tree_clone, commitment.depth, log_leaf_len),
    );
    prove_sumcheck_basefold(
        vec![IndexNode {
            message: msg_clone,
            transparent,
            log_w: log_n,
            claim: value_g,
        }],
        None,
        fri_folder,
        &mut channel,
        &GlobalAllocator,
    );
    let _ = channel.into_transcript();
    transcript.finalize()
}

fn run_basefold_verify<H>(
    fri_params: &FRIParams<Ghash128b>,
    commitment: &Commitment<SuiteDigest<H>>,
    log_leaf_len: usize,
    point_g: &[Ghash128b],
    value_g: Ghash128b,
    log_n: usize,
    proof_bytes: &[u8],
    prefix_transcript: &[u8],
) -> Result<(), String>
where
    H: HashSuite,
    H::LeafHash: Default,
    SuiteDigest<H>: binius_utils::SerializeBytes + binius_utils::DeserializeBytes + Clone,
{
    let mut transcript = VerifierTranscript::new(
        HasherChallenger::<H::LeafHash>::default(),
        proof_bytes.to_vec(),
    );
    if !prefix_transcript.is_empty() {
        transcript.observe().write_bytes(prefix_transcript);
    }
    transcript.observe().write(&commitment.root);
    transcript.observe().write_scalar_slice(point_g);
    transcript.observe().write_scalar(value_g);

    let mut channel =
        VerifierMerkleTranscriptChannel::<_, HasherChallenger<H::LeafHash>, Ghash128b, H>::new(
            &mut transcript,
        );
    let cm_handle = TranscriptMerkleCommitment {
        commitment: commitment.clone(),
        leaf_size: 1usize << log_leaf_len,
    };
    verify_sumcheck_basefold(
        fri_params,
        &[cm_handle],
        value_g,
        log_n,
        None,
        |rho, _zeta| eq_ind(point_g, rho),
        &mut channel,
    )
    .map_err(|e| format!("FRI-Binius verify failed: {e}"))?;
    let _ = channel.into_transcript();
    transcript
        .finalize()
        .map_err(|e| format!("FRI-Binius transcript finalize failed: {e}"))
}

impl DensePcs for FriBiniusPcs {
    fn scheme(&self) -> PcsScheme {
        PcsScheme::FriBinius
    }

    fn log_n(&self) -> usize {
        self.log_n
    }

    fn audit(&self) -> PcsSecurityAudit {
        self.audit.clone()
    }

    fn prepare_witness(&self, evals: &[Poly128]) -> PreparedWitness {
        let w = BiniusP::WIDTH;
        let message = if self.log_n >= BiniusP::LOG_WIDTH {
            let values: Vec<BiniusP> = evals
                .par_chunks_exact(w)
                .map(|chunk| BiniusP::from_scalars(chunk.iter().map(|&v| poly128_to_ghash(v))))
                .collect();
            FieldBuffer::new(self.log_n, values)
        } else {
            let scalars: Vec<Ghash128b> = evals.iter().map(|&v| poly128_to_ghash(v)).collect();
            FieldBuffer::from_values(&scalars)
        };
        PreparedWitness {
            inner: Box::new(PreparedBiniusWitness { message }),
        }
    }

    fn commit(
        &self,
        _evals: &[Poly128],
        prepared: &PreparedWitness,
    ) -> Result<(CommittedHandle, f64, Option<(f64, f64)>), String> {
        let prep = prepared
            .inner
            .downcast_ref::<PreparedBiniusWitness>()
            .ok_or("FRI-Binius prepared witness missing")?;
        let log_leaf_len = self.fri_params.input_oracles()[0].log_batch_size();

        let t0 = Instant::now();
        let codeword = fri::encode_interleaved(
            &self.fri_params,
            0,
            &self.ntt,
            prep.message.as_view(),
            &GlobalAllocator,
        );
        let encode_ms = t0.elapsed().as_secs_f64() * 1e3;

        let t_mt = Instant::now();
        let (committed_inner, cm_digest) = match self.cfg.hash {
            HashChoice::Blake3 => {
                let mp = BinaryMerkleTreeProver::<Ghash128b, Blake3HashSuite>::new();
                let (commitment, tree) = mp.commit_field_buffer(codeword.as_view(), log_leaf_len);
                let mut root = [0u8; 32];
                root.copy_from_slice(commitment.root.as_slice());
                (
                    FriCommittedInner::Blake3 {
                        codeword,
                        commitment,
                        tree,
                        log_leaf_len,
                    },
                    root,
                )
            }
            HashChoice::Sha256 => {
                let mp = BinaryMerkleTreeProver::<Ghash128b, Sha256HashSuite>::new();
                let (commitment, tree) = mp.commit_field_buffer(codeword.as_view(), log_leaf_len);
                let mut root = [0u8; 32];
                root.copy_from_slice(commitment.root.as_slice());
                (
                    FriCommittedInner::Sha256 {
                        codeword,
                        commitment,
                        tree,
                        log_leaf_len,
                    },
                    root,
                )
            }
        };
        let merkle_ms = t_mt.elapsed().as_secs_f64() * 1e3;
        let commit_ms = encode_ms + merkle_ms;
        Ok((
            CommittedHandle {
                inner: Box::new(committed_inner),
                cm_bytes: 32,
                cm_digest,
                cm_ell0: [0u8; 32],
            },
            commit_ms,
            Some((encode_ms, merkle_ms)),
        ))
    }

    fn eval(
        &self,
        committed: &CommittedHandle,
        evals: &[Poly128],
        prepared: &PreparedWitness,
        point: &[Poly128],
        prefix_transcript: &[u8],
    ) -> Result<(Poly128, PcsProofBlob, f64, Option<CastorInternalBreakdown>), String> {
        let prep = prepared
            .inner
            .downcast_ref::<PreparedBiniusWitness>()
            .ok_or("FRI-Binius prepared witness missing")?;
        let c = committed
            .inner
            .downcast_ref::<FriCommittedInner>()
            .ok_or("FRI-Binius committed handle mismatch")?;
        let point_g: Vec<Ghash128b> = point.iter().map(|&r| poly128_to_ghash(r)).collect();
        let value_p = evaluate_multilinear_lsb(evals, point);
        let value_g = poly128_to_ghash(value_p);

        // Clone the owned witness buffer and Merkle tree outside timed `eval` because
        // `prove_sumcheck_basefold` consumes both by value (O(1) move in a single-use prover),
        // while `DensePcs::eval` borrows them for multi-iteration benchmarking.
        let msg_clone = prep.message.clone();

        let (proof_bytes, eval_ms) = match c {
            FriCommittedInner::Blake3 {
                codeword,
                commitment,
                tree,
                log_leaf_len,
            } => {
                let tree_clone = BinaryMerkleTree {
                    log_len: tree.log_len,
                    inner_nodes: tree.inner_nodes.clone(),
                };
                let t0 = Instant::now();
                let proof_bytes = run_basefold_prove::<Blake3HashSuite>(
                    &self.fri_params,
                    &self.ntt,
                    codeword,
                    commitment,
                    tree_clone,
                    *log_leaf_len,
                    msg_clone,
                    &point_g,
                    value_g,
                    self.log_n,
                    prefix_transcript,
                );
                (proof_bytes, t0.elapsed().as_secs_f64() * 1e3)
            }
            FriCommittedInner::Sha256 {
                codeword,
                commitment,
                tree,
                log_leaf_len,
            } => {
                let tree_clone = BinaryMerkleTree {
                    log_len: tree.log_len,
                    inner_nodes: tree.inner_nodes.clone(),
                };
                let t0 = Instant::now();
                let proof_bytes = run_basefold_prove::<Sha256HashSuite>(
                    &self.fri_params,
                    &self.ntt,
                    codeword,
                    commitment,
                    tree_clone,
                    *log_leaf_len,
                    msg_clone,
                    &point_g,
                    value_g,
                    self.log_n,
                    prefix_transcript,
                );
                (proof_bytes, t0.elapsed().as_secs_f64() * 1e3)
            }
        };

        let pi_bytes = proof_bytes.len();
        Ok((
            value_p,
            PcsProofBlob {
                inner: Box::new(proof_bytes),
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
            .downcast_ref::<FriCommittedInner>()
            .ok_or("FRI-Binius committed handle mismatch")?;
        let proof_bytes = proof
            .inner
            .downcast_ref::<Vec<u8>>()
            .ok_or("FRI-Binius proof type mismatch")?;
        let point_g: Vec<Ghash128b> = point.iter().map(|&r| poly128_to_ghash(r)).collect();
        let value_g = poly128_to_ghash(value);

        let t0 = Instant::now();
        match c {
            FriCommittedInner::Blake3 {
                commitment,
                log_leaf_len,
                ..
            } => run_basefold_verify::<Blake3HashSuite>(
                &self.fri_params,
                commitment,
                *log_leaf_len,
                &point_g,
                value_g,
                self.log_n,
                proof_bytes,
                prefix_transcript,
            )?,
            FriCommittedInner::Sha256 {
                commitment,
                log_leaf_len,
                ..
            } => run_basefold_verify::<Sha256HashSuite>(
                &self.fri_params,
                commitment,
                *log_leaf_len,
                &point_g,
                value_g,
                self.log_n,
                proof_bytes,
                prefix_transcript,
            )?,
        }
        Ok(t0.elapsed().as_secs_f64() * 1e3)
    }
}
