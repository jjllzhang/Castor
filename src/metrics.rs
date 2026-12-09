use std::time::Duration;

/// Per-phase breakdown of `CastorPcs::commit_with_timings`.
#[derive(Clone, Copy, Debug, Default)]
pub struct CommitTimings {
    pub encode_and_merkle: Duration,
    pub outer_tags: Duration,
}

/// Component sizes in the fixed-geometry opening proof encoding (`CastorProof::to_bytes`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ProofSizeBreakdown {
    pub row_evaluations: usize,
    pub spectrum_root: usize,
    pub inner_prelocks: usize,
    pub opened_main_columns: usize,
    pub main_multiproof: usize,
    pub cubic_sumcheck: usize,
    pub endpoint_claims: usize,
    pub inner_opening: usize,
}

impl ProofSizeBreakdown {
    pub fn total_bytes(self) -> usize {
        self.row_evaluations
            + self.spectrum_root
            + self.inner_prelocks
            + self.opened_main_columns
            + self.main_multiproof
            + self.cubic_sumcheck
            + self.endpoint_claims
            + self.inner_opening
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct EvalTimings {
    pub row_evaluations: Duration,
    pub row_combinations: Duration,
    pub spectrum_commit: Duration,
    pub inner_prelocks: Duration,
    pub main_opening: Duration,
    pub selectors: Duration,
    pub sumcheck: Duration,
    pub inner_opening: Duration,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct VerifyTimings {
    pub main_authentication: Duration,
    pub selector_lookup: Duration,
    pub inner_verification: Duration,
}
