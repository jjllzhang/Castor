//! Multi-stage rate-reducing interleaved additive Reed–Solomon folding IOPP (Protocol 2, §5.3).
//!
//! Aligns with Protocol 2 and Theorem 5.3:
//! - Arbitrary per-stage schedules `(kappa_i, r_i, e_i, q_i)` with built-in presets
//!   (`Balanced`, `Fast`, `Thm53`, `FixedRate8`).
//! - Stage 0 (`i = 1` in the paper): joint `(c * h_1) × K_1` interleaved additive RS table via
//!   separate dynamic and static multiplier Merkle trees.
//! - Virtual row folding (`t_fold = 4` default) with half-table OOD tags and quadratic sumcheck.
//! - Independent uniform with-replacement queries deduplicated for Merkle openings while
//!   preserving original tuple order and multiplicity in algebraic batching.
//! - Terminal verifier evaluates `E_S(v_S)_x` directly at only the `q_S` queried points in
//!   `O(q_S * K_S)` time.

mod params;
mod proof;
mod prover;
#[cfg(test)]
mod tests;
mod verifier;

pub use params::{
    InnerSchedulePreset, RsBeepBudget, RsBeepSchedule, RsBeepStageBudget, RsBeepStageConfig,
};
pub use proof::{BeepFoldStep, RsBeepProof, RsBeepStageProof};
pub(crate) use prover::RsBeepBackend;
pub(crate) use verifier::RsBeepVerifier;
