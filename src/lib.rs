//! Multilinear polynomial commitments from binary QA codes (Algorithm 1) and rate-reducing
//! additive Reed–Solomon IOPPs (Protocols 1–3).

mod alloc_util;
mod blake3_simd;
pub mod cantor_ntt;
mod castor;
mod commit;
pub mod field;
pub mod hash;
pub mod merkle;
mod metrics;
mod params;
mod poly;
pub mod qa_encode;
pub mod ring_switch;
mod rs_beep;
mod sumcheck;
mod tensor_kernel;
mod transcript;

pub use alloc_util::AlignedBuf;
pub use castor::{
    BatchCastorProof, BatchOuterOpenings, CastorPcs, CastorProof, CastorSecurityBudget,
    CastorVerifier, EvalClaim,
};
pub use commit::{
    CastorCommitment, CommitmentData, JointCommitment, JointCommitmentData, OpenAux,
};
pub use field::Poly128 as ChallengeField;
pub use field::{BinaryField, Poly128};
pub use hash::{Blake3Hash, HashId, HashSpec, Sha256Hash, TreeDomain, TreeKind};
pub use merkle::{Digest, MainOpening, MultiOpening};
pub use metrics::{CommitTimings, EvalTimings, ProofSizeBreakdown, VerifyTimings};
pub use params::{
    CastorError, JohnsonRadiusMode, PcsParams, ProximityBudget, fold_eps_bits, fold_round_bits,
    johnson_list_bound, johnson_max_radius, min_with_replacement_queries,
    min_without_replacement_queries, ood_collision_bits, qa_distance_failure_bits,
    qa_max_certified_distance, with_replacement_error_bits, without_replacement_error_bits,
};
pub use qa_encode::{QaEncoder, forward_transform, inverse_transform, transpose_inverse_transform};
pub use ring_switch::{
    LOG_PACKING, PACKING_DEGREE, PrefixWeightedClaim, ReducedDenseClaim, RingSwitchProof,
    pack_bits_batch_major, ring_switch_prove, ring_switch_verify, unpack_bits_batch_major,
};
pub use rs_beep::{
    BeepFoldStep, InnerSchedulePreset, RsBeepBudget, RsBeepProof, RsBeepSchedule,
    RsBeepStageBudget, RsBeepStageConfig, RsBeepStageProof,
};
pub use sumcheck::CubicMessage;
pub use tensor_kernel::{forward_kernel, inverse_kernel};
pub use transcript::{Transcript, derive_joint_ood_points, derive_ood_points};
