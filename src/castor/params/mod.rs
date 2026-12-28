//! Parameter selection, geometry validation, and pure round-by-round (RBR) security budgets (§4–§5).
//!
//! Start at [`CastorConfig::derive`] with a high-level [`Params`] request for validated outer QA
//! and inner RS-BEEP parameters, or construct [`PcsParams`] and [`ProximityBudget`] directly for
//! custom parameter studies.

mod security;
#[cfg(test)]
mod tests;

use core::fmt;

use rand::Rng;
pub use security::{
    CastorSecurityBudget, ProximityBudget, fold_eps_bits, fold_round_bits, johnson_list_bound,
    johnson_max_radius, min_with_replacement_queries, min_without_replacement_queries,
    ood_collision_bits, qa_distance_failure_bits, qa_max_certified_distance,
    with_replacement_error_bits, without_replacement_error_bits,
};

use super::CastorPcs;
use crate::{
    hash::HashSpec,
    protocols::rs_beep::{InnerSchedulePreset, RsBeepSchedule},
};

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CastorError {
    InvalidParameters(&'static str),
    InvalidInput(&'static str),
    InvalidProof(&'static str),
}

impl fmt::Display for CastorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (category, detail) = match self {
            Self::InvalidParameters(detail) => ("invalid parameters", detail),
            Self::InvalidInput(detail) => ("invalid input", detail),
            Self::InvalidProof(detail) => ("invalid proof", detail),
        };
        write!(f, "{category}: {detail}")
    }
}

impl std::error::Error for CastorError {}

/// High-level parameter request for deriving a validated [`CastorConfig`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    /// Total number of multilinear variables (`N = 2^num_variables`).
    pub num_variables: usize,
    /// Log2 outer matrix row count (`h = 2^log_rows`).
    pub log_rows: usize,
    /// Outer inverse QA code rate (`2` or `4`).
    pub inv_rate: usize,
    /// Target pure round-by-round (RBR) security level in bits (0-bit PoW).
    pub security_bits: usize,
    /// Inner Protocol 2 rate-reducing schedule preset.
    pub schedule: InnerSchedulePreset,
    /// Outer strict-Johnson radius selection strategy.
    pub radius_mode: JohnsonRadiusMode,
    /// Optional explicit outer relative distance `delta in (0, 1)`; auto-derived when `None`.
    pub explicit_distance: Option<f64>,
    /// Optional outer Merkle tree cap log-width.
    pub main_cap_log: usize,
    /// Optional inner RS-BEEP Merkle tree cap log-width.
    pub inner_cap_log: usize,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            num_variables: 20,
            log_rows: 5,
            inv_rate: 2,
            security_bits: 100,
            schedule: InnerSchedulePreset::Balanced,
            radius_mode: JohnsonRadiusMode::Endpoint,
            explicit_distance: None,
            main_cap_log: 0,
            inner_cap_log: 0,
        }
    }
}

/// Validated outer QA and inner RS-BEEP configuration derived from [`Params`].
#[derive(Clone, Debug, PartialEq)]
pub struct CastorConfig {
    request: Params,
    pcs: PcsParams,
    inner: RsBeepSchedule,
    budget: CastorSecurityBudget,
}

impl CastorConfig {
    /// Derive outer QA geometry, inner Protocol 2 schedule, and verify that setup, commit OOD,
    /// and all round-by-round soundness bounds meet `request.security_bits`.
    pub fn derive(request: Params) -> Result<Self, CastorError> {
        use CastorError::InvalidParameters;

        if request.log_rows.saturating_add(2) > request.num_variables {
            return Err(InvalidParameters(
                "at least two column variables are required",
            ));
        }
        if !matches!(request.inv_rate, 2 | 4) {
            return Err(InvalidParameters("outer inverse rate must be 2 or 4"));
        }

        let log_cols = request.num_variables - request.log_rows;
        let log_inv_rate = request.inv_rate.ilog2() as usize;
        let outer = ProximityBudget::derive(
            request.log_rows,
            log_cols,
            request.inv_rate,
            request.radius_mode,
            request.security_bits,
            request.explicit_distance,
        )?;
        let pcs = outer.to_pcs_params(request.main_cap_log)?;
        let inner = RsBeepSchedule::from_preset(
            request.schedule,
            request.num_variables,
            log_cols,
            log_inv_rate,
            request.security_bits,
            request.inner_cap_log,
        )?;
        let budget = CastorSecurityBudget::compute(pcs, outer, &inner)?;
        let target = request.security_bits as f64;
        if budget.setup_bits <= target
            || budget.commit_ood_bits < target
            || budget.rbr_bits < target
        {
            return Err(InvalidParameters(
                "derived configuration misses requested security_bits",
            ));
        }
        Ok(Self {
            request,
            pcs,
            inner,
            budget,
        })
    }

    pub const fn request(&self) -> &Params {
        &self.request
    }

    pub const fn pcs(&self) -> PcsParams {
        self.pcs
    }

    pub const fn inner(&self) -> &RsBeepSchedule {
        &self.inner
    }

    pub const fn budget(&self) -> &CastorSecurityBudget {
        &self.budget
    }

    /// Sample public QA spectral multipliers and build a [`CastorPcs`] prover key.
    pub fn setup<H: HashSpec>(&self, rng: &mut impl Rng) -> Result<CastorPcs<H>, CastorError> {
        CastorPcs::<H>::setup(self.pcs, self.inner.clone(), rng)
    }
}

impl fmt::Display for CastorConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let p = self.pcs;
        let b = &self.budget;
        writeln!(
            f,
            "  outer  mode={:?} delta={:.5} d={} e={} L_out={} q={} t={} t_fold={}",
            self.request.radius_mode,
            b.outer.distance(),
            b.outer.abs_distance(),
            b.outer.radius(),
            b.outer.list_bound(),
            p.num_queries(),
            p.num_outer_tags(),
            p.outer_fold_tags(),
        )?;
        let stage_desc: Vec<String> = b
            .inner
            .stages
            .iter()
            .map(|s| {
                format!(
                    "(k={},r={},K=2^{},q={})",
                    s.log_interleave, s.log_blowup, s.log_row_msg_len, s.queries
                )
            })
            .collect();
        writeln!(
            f,
            "  inner  S={} t'={} t_fold={} final_len={} stages=[{}]",
            self.inner.stages.len(),
            self.inner.prelock_points,
            self.inner.fold_tags,
            b.inner.final_msg_len,
            stage_desc.join(", "),
        )?;
        write!(
            f,
            "  security (pure RBR, 0-bit PoW)  setup={:.2}b  ood={:.2}b  rbr={:.2}b  [switch={:.2}b (init={:.2}b fold={:.2}b samp={:.2}b) inner={:.2}b]",
            b.setup_bits,
            b.commit_ood_bits,
            b.rbr_bits,
            b.switch_rbr_bits,
            b.init_comb_bits,
            b.outer_fold_bits,
            b.outer_sampling_bits,
            b.inner.rbr_bits,
        )
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PcsParams {
    ell: usize,
    log_rows: usize,
    log_inv_rate: usize,
    num_queries: usize,
    num_outer_tags: usize,
    outer_fold_tags: usize,
    cap_log: usize,
}

const MAX_FIELD_ELEMENTS: usize = isize::MAX as usize / size_of::<crate::ChallengeField>();

impl PcsParams {
    /// Construct outer PCS geometry with `num_outer_tags` (default `2`) commit-phase OOD points
    /// and `outer_fold_tags` (default `4`) virtual row folding OOD points per fold step.
    pub fn new(
        ell: usize,
        log_rows: usize,
        log_inv_rate: usize,
        num_queries: usize,
        num_outer_tags: usize,
        outer_fold_tags: usize,
        cap_log: usize,
    ) -> Result<Self, CastorError> {
        use CastorError::InvalidParameters;

        if ell.saturating_sub(log_rows) < 2 || !matches!(log_inv_rate, 1 | 2) {
            return Err(InvalidParameters(
                "at least two column bits and inverse rate 2 or 4 are required",
            ));
        }
        if ell
            .checked_add(log_inv_rate)
            .is_none_or(|bits| bits > MAX_FIELD_ELEMENTS.ilog2() as usize)
        {
            return Err(InvalidParameters("encoded matrix does not fit in a vector"));
        }
        let log_encoded_cols = ell - log_rows + log_inv_rate;
        if num_queries == 0 || num_queries > 1usize << log_encoded_cols {
            return Err(InvalidParameters(
                "query count must be in 1..=encoded columns",
            ));
        }
        if cap_log > log_encoded_cols {
            return Err(InvalidParameters("Merkle cap is wider than the tree"));
        }
        if num_outer_tags == 0 {
            return Err(InvalidParameters("num_outer_tags must be at least 1"));
        }
        if log_rows > 0 && outer_fold_tags == 0 {
            return Err(InvalidParameters(
                "outer_fold_tags must be at least 1 when log_rows > 0",
            ));
        }
        let params = Self {
            ell,
            log_rows,
            log_inv_rate,
            num_queries,
            num_outer_tags,
            outer_fold_tags,
            cap_log,
        };
        if params.encoded_cols() > isize::MAX as usize / (2 * size_of::<crate::Digest>()) {
            return Err(InvalidParameters("main Merkle tree is too large"));
        }
        if num_outer_tags > params.max_outer_tags() {
            return Err(InvalidParameters(
                "outer tag dimensions do not fit in a vector",
            ));
        }
        Ok(params)
    }

    fn max_outer_tags(self) -> usize {
        MAX_FIELD_ELEMENTS / self.log_cols().max(self.rows())
    }

    pub const fn ell(self) -> usize {
        self.ell
    }
    pub const fn log_rows(self) -> usize {
        self.log_rows
    }
    pub const fn log_cols(self) -> usize {
        self.ell - self.log_rows
    }
    pub const fn log_inv_rate(self) -> usize {
        self.log_inv_rate
    }
    pub const fn num_queries(self) -> usize {
        self.num_queries
    }
    pub const fn num_outer_tags(self) -> usize {
        self.num_outer_tags
    }
    pub const fn outer_fold_tags(self) -> usize {
        self.outer_fold_tags
    }
    pub const fn cap_log(self) -> usize {
        self.cap_log
    }
    pub const fn num_values(self) -> usize {
        1 << self.ell
    }
    pub const fn rows(self) -> usize {
        1 << self.log_rows
    }
    pub const fn cols(self) -> usize {
        1 << self.log_cols()
    }
    pub const fn inv_rate(self) -> usize {
        1 << self.log_inv_rate
    }
    pub const fn log_encoded_cols(self) -> usize {
        self.log_cols() + self.log_inv_rate
    }
    pub const fn encoded_cols(self) -> usize {
        1 << self.log_encoded_cols()
    }
}

/// Outer strict-Johnson radius selection strategy.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum JohnsonRadiusMode {
    /// Largest strict-Johnson radius `e <= n - 1 - floor(sqrt(n(n-d)))` whose list bound `L`
    /// satisfies the target RBR budget across commit OOD, initial combination, and virtual folds.
    Endpoint,
    /// Interior point `floor((J(delta) - 0.001) * n)` (clamped to the strict Johnson endpoint).
    Interior,
    /// Explicit integer radius `e` verified against strict `(n - e)^2 > n * (n - d)` and `e < d`.
    Explicit(usize),
}
