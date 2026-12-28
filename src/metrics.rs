use std::time::Duration;

/// Per-phase breakdown of `CastorPcs::commit_with_timings`.
#[derive(Clone, Copy, Debug, Default)]
pub struct CommitTimings {
    pub encode_and_merkle: Duration,
    pub outer_tags: Duration,
}

impl CommitTimings {
    pub fn total(self) -> Duration {
        self.encode_and_merkle + self.outer_tags
    }
}

/// Component sizes in the fixed-geometry opening proof encoding (`CastorProof::to_bytes`).
///
/// Strictly excludes the commitment `cm = (rt, U)` per §7.2 (opening proof size `|pi|`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ProofSizeBreakdown {
    /// Outer virtual row folding messages: `(2 * t_fold + 2) * a` field elements.
    pub outer_row_folds: usize,
    /// Dynamic Stage-1 RS Merkle root (`32 B`).
    pub spectrum_root: usize,
    /// Stage-1 joint OOD pre-lock evaluations (`t' = 2` field elements).
    pub inner_prelocks: usize,
    /// Opened deduplicated outer QA columns (`B * q * h` field elements).
    pub opened_main_columns: usize,
    /// Pruned Merkle authentication path(s) for outer QA columns.
    pub main_multiproof: usize,
    /// `mu_2`-round cubic spectral sumcheck (`3 * mu_2` field elements).
    pub cubic_sumcheck: usize,
    /// Cubic sumcheck endpoint claims `(y_hat, y_2..y_c)` (`c` field elements).
    pub endpoint_claims: usize,
    /// Inner rate-reducing RS IOPP proof (`Protocol 2`).
    pub inner_opening: usize,
}

impl ProofSizeBreakdown {
    pub fn total_bytes(self) -> usize {
        self.outer_row_folds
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
    pub outer_row_folds: Duration,
    pub forward_fft: Duration,
    pub spectrum_commit: Duration,
    pub inner_prelocks: Duration,
    pub main_opening: Duration,
    pub selectors: Duration,
    pub sumcheck: Duration,
    pub inner_opening: Duration,
}

impl EvalTimings {
    pub fn total(self) -> Duration {
        self.outer_row_folds
            + self.forward_fft
            + self.spectrum_commit
            + self.inner_prelocks
            + self.main_opening
            + self.selectors
            + self.sumcheck
            + self.inner_opening
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct VerifyTimings {
    pub outer_row_folds: Duration,
    pub main_authentication: Duration,
    pub selector_lookup: Duration,
    pub inner_verification: Duration,
}

impl VerifyTimings {
    pub fn total(self) -> Duration {
        self.outer_row_folds
            + self.main_authentication
            + self.selector_lookup
            + self.inner_verification
    }
}
