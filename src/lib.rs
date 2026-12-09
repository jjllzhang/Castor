//! Multilinear polynomial commitments from binary QA codes and RS-BEEP code switching.

mod alloc_util;
mod blake3_simd;
mod cantor_ntt;
mod castor;
mod commit;
pub mod field;
mod merkle;
mod metrics;
mod params;
mod poly;
mod qa_encode;
mod rs_beep;
mod sumcheck;
mod tensor_kernel;
mod transcript;

pub use castor::{CastorPcs, CastorProof, CastorSecurityBudget, CastorVerifier};
pub use commit::{CastorCommitment, CommitmentData};
pub use field::F4Poly128 as ChallengeField;
pub use field::{BinaryField, EmbedInto, F4Poly16, F4Poly32, F4Poly64, F4Poly128};
pub use merkle::{Digest, MainOpening, MultiOpening};
pub use metrics::{CommitTimings, EvalTimings, ProofSizeBreakdown, VerifyTimings};
pub use params::{
    CastorError, JohnsonRadiusMode, PcsParams, ProximityBudget, beep_balanced_rbr_bits,
    beep_tag_round_bits, johnson_list_bound, johnson_max_radius, min_with_replacement_queries,
    min_without_replacement_queries, qa_distance_failure_bits, qa_max_certified_distance,
    with_replacement_error_bits, without_replacement_error_bits,
};
pub use rs_beep::{
    BeepFoldStep, RsBeepBudget, RsBeepConfig, RsBeepProof, RsBeepStageBudget, RsBeepStageProof,
};
pub use sumcheck::CubicMessage;
pub use tensor_kernel::{forward_kernel, inverse_kernel};
pub use transcript::Transcript;
