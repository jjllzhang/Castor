//! Opening proof structures and canonical wire serialization for single and batch evaluations.

use crate::{
    ChallengeField as F, ProofSizeBreakdown,
    hash::Digest,
    protocols::{
        merkle::{MainOpening, write_fields},
        rs_beep::{BeepFoldStep, RsBeepProof},
        sumcheck::CubicMessage,
    },
};

/// Opening proof produced by `CastorPcs::eval` (outer QA opening + inner RS-BEEP proof).
///
/// Strictly excludes `CastorCommitment` (opening proof size `|pi|`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CastorProof {
    pub outer_folds: Vec<BeepFoldStep>,
    pub spectrum_root: Digest,
    pub inner_prelocks: Vec<F>,
    pub columns: MainOpening<F>,
    pub sumcheck: Vec<CubicMessage>,
    pub endpoints: Vec<F>,
    pub inner: RsBeepProof,
}

impl CastorProof {
    pub fn size(&self) -> ProofSizeBreakdown {
        ProofSizeBreakdown {
            outer_row_folds: self.outer_folds.iter().map(BeepFoldStep::size_bytes).sum(),
            spectrum_root: size_of::<Digest>(),
            inner_prelocks: self.inner_prelocks.len() * F::NUM_BYTES,
            opened_main_columns: self.columns.values_bytes(),
            main_multiproof: self.columns.authentication_bytes(),
            cubic_sumcheck: self.sumcheck.len() * 3 * F::NUM_BYTES,
            endpoint_claims: self.endpoints.len() * F::NUM_BYTES,
            inner_opening: self.inner.size_bytes(),
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.size().total_bytes());
        for step in &self.outer_folds {
            step.write_bytes(&mut out);
        }
        out.extend_from_slice(&self.spectrum_root);
        write_fields(&self.inner_prelocks, &mut out);
        self.columns.write_bytes(&mut out);
        for round in &self.sumcheck {
            write_fields(&round.fields(), &mut out);
        }
        write_fields(&self.endpoints, &mut out);
        self.inner.write_bytes(&mut out);
        out
    }
}

/// Evaluation claim `(table_idx, point, value)` for batched openings (`BatchEval`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EvalClaim<'a> {
    pub table_idx: usize,
    pub point: &'a [F],
    pub value: F,
}

/// Outer column openings for batched evaluation (`BatchEval`), distinguishing independent commitments
/// (`B` separate Merkle multiproofs) from single-tree joint commitment (`1` shared multiproof).
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BatchOuterOpenings {
    Independent(Vec<MainOpening<F>>),
    Joint(MainOpening<F>),
}

impl BatchOuterOpenings {
    pub fn values_bytes(&self) -> usize {
        match self {
            Self::Independent(v) => v.iter().map(MainOpening::values_bytes).sum(),
            Self::Joint(m) => m.values_bytes(),
        }
    }

    pub fn authentication_bytes(&self) -> usize {
        match self {
            Self::Independent(v) => v.iter().map(MainOpening::authentication_bytes).sum(),
            Self::Joint(m) => m.authentication_bytes(),
        }
    }

    pub fn write_bytes(&self, out: &mut Vec<u8>) {
        match self {
            Self::Independent(v) => {
                for o in v {
                    o.write_bytes(out);
                }
            }
            Self::Joint(m) => m.write_bytes(out),
        }
    }
}

/// Batch evaluation proof produced by `BatchEval` + single inner RS-BEEP opening.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BatchCastorProof {
    pub outer_folds: Vec<BeepFoldStep>,
    pub spectrum_root: Digest,
    pub inner_prelocks: Vec<F>,
    pub columns: BatchOuterOpenings,
    pub sumcheck: Vec<CubicMessage>,
    pub endpoints: Vec<F>,
    pub inner: RsBeepProof,
}

impl BatchCastorProof {
    pub fn size(&self) -> ProofSizeBreakdown {
        ProofSizeBreakdown {
            outer_row_folds: self.outer_folds.iter().map(BeepFoldStep::size_bytes).sum(),
            spectrum_root: size_of::<Digest>(),
            inner_prelocks: self.inner_prelocks.len() * F::NUM_BYTES,
            opened_main_columns: self.columns.values_bytes(),
            main_multiproof: self.columns.authentication_bytes(),
            cubic_sumcheck: self.sumcheck.len() * 3 * F::NUM_BYTES,
            endpoint_claims: self.endpoints.len() * F::NUM_BYTES,
            inner_opening: self.inner.size_bytes(),
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.size().total_bytes());
        for step in &self.outer_folds {
            step.write_bytes(&mut out);
        }
        out.extend_from_slice(&self.spectrum_root);
        write_fields(&self.inner_prelocks, &mut out);
        self.columns.write_bytes(&mut out);
        for round in &self.sumcheck {
            write_fields(&round.fields(), &mut out);
        }
        write_fields(&self.endpoints, &mut out);
        self.inner.write_bytes(&mut out);
        out
    }
}
