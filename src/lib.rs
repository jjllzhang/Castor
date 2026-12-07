//! Multilinear polynomial commitments built from binary QA codes.

mod alloc_util;
mod blake3_simd;
mod brakedown;
mod cantor_ntt;
mod commit;
pub mod field;
mod fri_binius;
mod merkle;
mod metrics;
mod params;
mod poly;
mod qa_encode;
mod quasar;
mod sumcheck;
mod tensor_kernel;
mod transcript;

pub use brakedown::{BrakedownProof, BrakedownQaPcs};
pub use commit::CommitmentData;
pub use field::F4Poly128 as ChallengeField;
pub use field::{BinaryField, EmbedInto, F4Poly16, F4Poly32, F4Poly64, F4Poly128};
pub use fri_binius::{FriBudget, FriConfig, FriProof, FriRound};
pub use merkle::{Digest, MainOpening, MultiOpening};
pub use metrics::{EvalTimings, ProofSizeBreakdown, VerifyTimings};
pub use params::{
    CastorError, PcsParams, ProximityBoundMode, ProximityBudget, qa_distance_failure_bits,
};
pub use quasar::{QuasarProof, QuasarQaPcs, QuasarVerifier};
pub use sumcheck::CubicMessage;
pub use tensor_kernel::{forward_kernel, inverse_kernel};
pub use transcript::Transcript;
