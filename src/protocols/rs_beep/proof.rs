//! Proof data structures and canonical wire serialization for Protocol 2.

use crate::{
    ChallengeField as F,
    hash::Digest,
    protocols::merkle::{MultiOpening, write_fields},
};

/// Messages sent in one binary virtual row folding step (Protocol 1 Step 2 and Protocol 2 Step 1).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BeepFoldStep {
    /// `t_fold` pairs `(b_{0, tau}, b_{1, tau})` on the two halves.
    pub half_tags: Vec<[F; 2]>,
    /// Quadratic sumcheck message `[g_0, g_2]`.
    pub sumcheck: [F; 2],
}

impl BeepFoldStep {
    pub fn size_bytes(&self) -> usize {
        32 * self.half_tags.len() + 32
    }

    pub(crate) fn write_bytes(&self, out: &mut Vec<u8>) {
        write_fields(self.half_tags.as_flattened(), out);
        write_fields(&self.sumcheck, out);
    }
}

/// Stage proof for each intermediate/final committed RS table (`stage_idx >= 1`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RsBeepStageProof {
    pub root: Digest,
    pub prelocks: Vec<F>,
    pub folds: Vec<BeepFoldStep>,
    pub opening: MultiOpening<F>,
}

impl RsBeepStageProof {
    pub fn size_bytes(&self) -> usize {
        32 + 16 * self.prelocks.len()
            + self
                .folds
                .iter()
                .map(BeepFoldStep::size_bytes)
                .sum::<usize>()
            + self.opening.values_bytes()
            + self.opening.authentication_bytes()
    }
}

/// Complete proof for Protocol 2 (rate-reducing additive RS IOPP).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RsBeepProof {
    pub stage0_folds: Vec<BeepFoldStep>,
    pub stage0_dyn_opening: MultiOpening<F>,
    pub stage0_param_opening: MultiOpening<F>,
    pub stages: Vec<RsBeepStageProof>,
    pub final_message: Vec<F>,
}

impl RsBeepProof {
    pub fn size_bytes(&self) -> usize {
        self.stage0_folds
            .iter()
            .map(BeepFoldStep::size_bytes)
            .sum::<usize>()
            + self.stage0_dyn_opening.values_bytes()
            + self.stage0_dyn_opening.authentication_bytes()
            + self.stage0_param_opening.values_bytes()
            + self.stage0_param_opening.authentication_bytes()
            + self
                .stages
                .iter()
                .map(RsBeepStageProof::size_bytes)
                .sum::<usize>()
            + 16 * self.final_message.len()
    }

    pub(crate) fn write_bytes(&self, out: &mut Vec<u8>) {
        for step in &self.stage0_folds {
            step.write_bytes(out);
        }
        if let Some(first) = self.stages.first() {
            out.extend_from_slice(&first.root);
            write_fields(&first.prelocks, out);
            self.stage0_dyn_opening.write_bytes(out);
            self.stage0_param_opening.write_bytes(out);
            for step in &first.folds {
                step.write_bytes(out);
            }
            for pair in self.stages.windows(2) {
                let prev = &pair[0];
                let next = &pair[1];
                out.extend_from_slice(&next.root);
                write_fields(&next.prelocks, out);
                prev.opening.write_bytes(out);
                for step in &next.folds {
                    step.write_bytes(out);
                }
            }
            write_fields(&self.final_message, out);
            self.stages.last().unwrap().opening.write_bytes(out);
        } else {
            write_fields(&self.final_message, out);
            self.stage0_dyn_opening.write_bytes(out);
            self.stage0_param_opening.write_bytes(out);
        }
    }
}
