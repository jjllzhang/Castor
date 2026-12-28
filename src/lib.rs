//! Castor: a multilinear polynomial commitment scheme built from systematic binary
//! quasi-abelian (QA) codes (Algorithm 1) and a multi-stage rate-reducing interleaved
//! additive Reed–Solomon IOPP (Protocols 1–3).
//!
//! Start at [`CastorConfig::derive`] with a [`Params`] request, then call
//! [`CastorConfig::setup`], [`CastorPcs::commit`], [`CastorPcs::eval`], and
//! [`CastorVerifier::verify`]. Use [`CastorPcs::commit_joint`] and
//! [`CastorPcs::batch_eval_joint`] to open multiple committed tables with a single shared
//! outer Merkle multiproof, or [`protocols::ring_switch`] for narrow `GF(2)` witnesses.
//!
//! # Quick example
//!
//! ```
//! use castor::{
//!     CastorConfig, ChallengeField as F, InnerSchedulePreset, JohnsonRadiusMode, Params,
//!     algebra::fields::BinaryField,
//!     hash::Blake3Hash,
//!     transcript::Transcript,
//! };
//! use rand::{SeedableRng, rngs::StdRng};
//!
//! let config = CastorConfig::derive(Params {
//!     num_variables: 10,
//!     log_rows: 3,
//!     inv_rate: 2,
//!     security_bits: 100,
//!     schedule: InnerSchedulePreset::Balanced,
//!     radius_mode: JohnsonRadiusMode::Endpoint,
//!     ..Params::default()
//! })
//! .expect("valid Castor parameters");
//!
//! let mut rng = StdRng::seed_from_u64(42);
//! let pcs = config.setup::<Blake3Hash>(&mut rng).unwrap();
//! let verifier = pcs.verifier();
//!
//! let witness: Vec<F> = (0..1 << 10).map(|_| F::random(&mut rng)).collect();
//! let point: Vec<F> = (0..10).map(|_| F::random(&mut rng)).collect();
//!
//! let (commitment, data) = pcs.commit(witness).unwrap();
//! let mut pt = Transcript::<Blake3Hash>::new(b"castor/doc-example");
//! let (value, proof, _timings) = pcs.eval(&data, &point, &mut pt).unwrap();
//!
//! let mut vt = Transcript::<Blake3Hash>::new(b"castor/doc-example");
//! verifier
//!     .verify(&commitment, &point, value, &proof, &mut vt)
//!     .unwrap();
//! ```
//!
//! # Where things live
//!
//! ```text
//! castor/                  the main PCS protocol (Protocols 1 & 3)
//!   params/                Params -> CastorConfig, geometry, RBR security budgets
//!     mod.rs               Params, CastorConfig::derive, PcsParams, CastorError
//!     security.rs          ProximityBudget, CastorSecurityBudget, Johnson/RBR bounds
//!   commit.rs              outer QA commitment, single-tree joint commit, Open verify
//!   proof.rs               CastorProof, BatchCastorProof, EvalClaim, wire encoding
//!   prover.rs              CastorPcs::setup, commit, eval, batch_eval_{independent,joint}
//!   verifier.rs            CastorVerifier::verify, verify_batch_{independent,joint}
//! protocols/               reusable interactive sub-protocols
//!   rs_beep/               Protocol 2 rate-reducing interleaved additive RS IOPP
//!     params.rs            InnerSchedulePreset, RsBeepSchedule, stage RBR budgets
//!     proof.rs             BeepFoldStep, RsBeepStageProof, RsBeepProof
//!     prover.rs            InterleavedRsTable, RsBeepBackend
//!     verifier.rs          RsBeepVerifier (O(q_S * K_S) direct terminal evaluation)
//!   sumcheck.rs            cubic spectral sumcheck (Protocol 1 Step 5)
//!   ring_switch.rs         standalone Ring-Switching reduction for GF(2) witnesses
//!   merkle.rs              domain-separated Merkle trees and shared multiproofs
//! algebra/                 field arithmetic, codes, NTT, and multilinear operations
//!   fields/                BinaryField trait and Poly128 (GF(2^128) + AVX-512)
//!   qa/                    Algorithm 1 pure-XOR FFT/IFFT and L2-tiled QA encoder
//!   ntt.rs                 Cantor-basis additive LCH NTT and exact transpose
//!   multilinear.rs         equality tables, MLE evaluation, virtual row folding
//!   tensor_kernel.rs       tensor kernels and top-down selector table builder
//! hash/                    256-bit HashSpec (BLAKE3 + AVX-512 SIMD, SHA-256)
//! transcript/              chained Fiat-Shamir transcript, OOD & query samplers
//! buffer.rs                hugepage-advised aligned buffers and streaming copies
//! metrics.rs               commit/eval/verify timings and proof-size breakdown
//! bin/main.rs              command-line benchmark & parameter inspector
//! ```

pub mod algebra;
pub mod buffer;
mod castor;
pub mod hash;
pub mod metrics;
pub mod protocols;
pub mod transcript;

pub use algebra::{
    BinaryField, Poly128, Poly128 as ChallengeField, QaEncoder, forward_kernel, forward_transform,
    inverse_kernel, inverse_transform, transpose_inverse_transform,
};
pub use buffer::AlignedBuf;
pub use castor::{
    BatchCastorProof, BatchOuterOpenings, CastorCommitment, CastorConfig, CastorError, CastorPcs,
    CastorProof, CastorSecurityBudget, CastorVerifier, CommitmentData, EvalClaim,
    JohnsonRadiusMode, JointCommitment, JointCommitmentData, OpenAux, Params, PcsParams,
    ProximityBudget, fold_eps_bits, fold_round_bits, johnson_list_bound, johnson_max_radius,
    min_with_replacement_queries, min_without_replacement_queries, ood_collision_bits,
    qa_distance_failure_bits, qa_max_certified_distance, with_replacement_error_bits,
    without_replacement_error_bits,
};
pub use hash::{Blake3Hash, Digest, HashId, HashSpec, Sha256Hash, TreeDomain, TreeKind};
pub use metrics::{CommitTimings, EvalTimings, ProofSizeBreakdown, VerifyTimings};
pub use protocols::{
    merkle::{MainOpening, MultiOpening},
    ring_switch::{
        LOG_PACKING, PACKING_DEGREE, PrefixWeightedClaim, ReducedDenseClaim, RingSwitchProof,
        pack_bits_batch_major, ring_switch_prove, ring_switch_verify, unpack_bits_batch_major,
    },
    rs_beep::{
        BeepFoldStep, InnerSchedulePreset, RsBeepBudget, RsBeepProof, RsBeepSchedule,
        RsBeepStageBudget, RsBeepStageConfig, RsBeepStageProof,
    },
    sumcheck::CubicMessage,
};
pub use transcript::{Transcript, derive_joint_ood_points, derive_ood_points};
