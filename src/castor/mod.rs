//! Castor multilinear polynomial commitment scheme.
//!
//! - Outer `h × k` systematic-plus-parity binary QA code over `Poly128`
//!   with commit-phase `t = 2` OOD row tags (`|cm| = 32 + 32*h` bytes).
//! - Single-table (`eval`) and batch (`batch_eval_independent`, `batch_eval_joint`) opening:
//!   initial linear combination, `a = log(h * 2^ceil(log B))` virtual row folds, dynamic Stage-1
//!   RS commitment with joint OOD pre-locks, without-replacement outer column sampling, single
//!   `mu_2`-round cubic spectral sumcheck, and handoff to the inner rate-reducing RS IOPP (`rs_beep`).
//! - Commitment `Open` verifier for single-table and single-tree joint commitments.

mod commit;
pub mod params;
mod proof;
mod prover;
#[cfg(test)]
mod tests;
mod verifier;

pub use commit::{
    CastorCommitment, CommitmentData, DetachedCommitmentData, JointCommitment,
    JointCommitmentData, OpenAux,
};
use commit::{Code, ColumnVerifier};
pub use params::{
    CastorConfig, CastorError, CastorSecurityBudget, JohnsonRadiusMode, Params, PcsParams,
    ProximityBudget, fold_eps_bits, fold_round_bits, johnson_list_bound, johnson_max_radius,
    min_with_replacement_queries, min_without_replacement_queries, ood_collision_bits,
    qa_distance_failure_bits, qa_max_certified_distance, with_replacement_error_bits,
    without_replacement_error_bits,
};
pub use proof::{BatchCastorProof, BatchOuterOpenings, CastorProof, EvalClaim};

use crate::{
    ChallengeField as F, Transcript,
    hash::{Blake3Hash, Digest, HashSpec},
    protocols::rs_beep::{RsBeepBackend, RsBeepVerifier},
};

/// Prover key for Castor PCS generic over a 256-bit [`HashSpec`] (`Blake3Hash` default, `Sha256Hash` optional).
pub struct CastorPcs<H: HashSpec = Blake3Hash> {
    pub(crate) code: Code,
    pub(crate) backend: RsBeepBackend<H>,
}

/// Compact public verifier key for Castor PCS.
#[derive(Clone)]
pub struct CastorVerifier<H: HashSpec = Blake3Hash> {
    pub(crate) column: ColumnVerifier,
    pub(crate) inner: RsBeepVerifier,
    pub(crate) _hash: core::marker::PhantomData<H>,
}

#[derive(Clone, Copy)]
pub(super) enum ProofMode {
    Single,
    BatchIndependent,
    BatchJoint,
}

impl ProofMode {
    fn tag(self) -> &'static [u8] {
        match self {
            Self::Single => b"castor/v4/single",
            Self::BatchIndependent => b"castor/v4/batch-independent",
            Self::BatchJoint => b"castor/v4/batch-joint",
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn bind_header<H: HashSpec>(
    transcript: &mut Transcript<H>,
    param_id: &Digest,
    mode: ProofMode,
    b_count: usize,
    indep_roots: &[Digest],
    joint_root: Option<Digest>,
    row_tags: &[&[F]],
    ell_0s: &[Digest],
    claims: &[EvalClaim<'_>],
) {
    transcript.absorb(b"param-id", param_id);
    transcript.absorb(b"mode", mode.tag());
    transcript.absorb_u64(b"num-tables", b_count as u64);
    transcript.absorb_u64(b"num-claims", claims.len() as u64);
    if let Some(root) = joint_root {
        transcript.absorb(b"joint-root", &root);
    }
    for b in 0..b_count {
        if joint_root.is_none() {
            transcript.absorb(b"table-root", &indep_roots[b]);
        }
        transcript.absorb(b"table-ell0", &ell_0s[b]);
        transcript.absorb_fields(b"table-row-tags", row_tags[b]);
    }
    for cl in claims {
        transcript.absorb_u64(b"claim-table", cl.table_idx as u64);
        transcript.absorb_fields(b"claim-point", cl.point);
        transcript.absorb_fields(b"claim-value", &[cl.value]);
    }
}

pub(super) fn eval_beta_linear(endpoints: &[F], beta: F) -> F {
    let mut acc = endpoints[0];
    let mut pow = beta;
    for &ep in &endpoints[1..] {
        acc += pow * ep;
        pow *= beta;
    }
    acc
}
